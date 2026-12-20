"""Replay outsider decisions against the frozen gallery and produce a local report."""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta

from mufr.adaptation.report import page, table
from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from run_outsiders import OUT, P, POSE, OLD, load, read


def upper(k,n):
    """Exact one-sided 95% binomial upper confidence limit."""
    if n == 0:
        return None
    return 1. if k == n else float(beta.ppf(.95,k+1,n-k))


def summary(rows,method):
    ok = [r for r in rows if r['status']=='ok']
    hits = [r for r in ok if r[method]['accepted']]
    return dict(n=len(rows),processed=len(ok),false_accepts=len(hits),far=len(hits)/len(ok) if ok else None,
                all_far=len(hits)/len(rows),coverage=len(ok)/len(rows),statuses=dict(Counter(r['status'] for r in rows)),
                ids=len({r['identity'] for r in rows}),affected=len({r['identity'] for r in hits}),
                matched_employees=dict(Counter(r[method]['employee'] for r in hits)))


def replay(rows, expected, gallery, thresholds):
    assert Counter((r['source'],r['view']) for r in rows)==Counter(expected.keys())
    ids = sorted({j['identity'] for j in gallery})
    assert len(ids)==30
    cache = {}
    usable = []
    for r in rows:
        source = r['source']
        assert expected[source,r['view']]==r['identity']
        if source not in cache:
            cache[source] = read(OUT/'cache'/(source+'.json'))
        v, = [v for v in cache[source] if v['view']==r['view']]
        assert r['status']==v['status']
        if v['path']:
            assert sha256(ROOT/v['path'])==v['digest']
        else:
            assert v['status']=='generation_failed'
        if r['status']=='ok':
            usable.append((r,v['embedding']))
        else:
            assert v['embedding'] is None and all(m not in r for m in thresholds)
    q = np.array([v for _,v in usable])
    assert np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-5)
    matrices = {m:[] for m in thresholds}
    for identity in ids:
        vectors = np.stack([j['vec'] for j in gallery if j['identity']==identity])
        s = q @ vectors.T
        matrices['top3'].append(np.partition(s,-3,axis=1)[:,-3:].mean(axis=1))
        matrices['max'].append(s.max(axis=1))
    for m,t in thresholds.items():
        scores = np.stack(matrices[m],axis=1)
        for (r,_),s in zip(usable,scores):
            assert r[m]['employee']==ids[s.argmax()] and abs(r[m]['score']-s.max())<1e-10
            assert r[m]['accepted']==bool(s.max()>=t)


def main():
    cfg = read(OUT/'config.json')
    for path,digest in cfg['hashes'].items():
        assert sha256(ROOT/path)==digest
    thresholds = cfg['thresholds']
    assert thresholds==dict(top3=read(POSE/'lock.json')['selected']['threshold'],
                            max=read(OLD/'operating_point.json')['selected']['threshold'])
    sources = read(OUT/'sources.json')
    assert len(sources)==len({r['sha256'] for r in sources})==P['random']+4*P['mining']
    labels = dict(line.split() for line in (ROOT/'data/celeba/identity_CelebA.txt').read_text().splitlines())
    for r in sources:
        assert int(labels[Path(r['path']).name])==r['identity'] and sha256(ROOT/r['path'])==r['sha256']
    random_ids = {r['identity'] for r in sources if r['pool']=='random'}
    mining = {r['identity'] for r in sources if r['pool']=='mining'}
    assert len(random_ids)==P['random'] and len(mining)==P['mining'] and not mining & random_ids
    excluded = set(read(ROOT/'results/dlib_baseline/reserved_celeba_validation_ids.json'))
    excluded.update(read(ROOT/'results/generalization/selection_audit.json')['heldout_identities'])
    assert not excluded & (random_ids | mining)
    assert sorted(excluded | mining | random_ids)==read(OUT/'exclude_from_training.json')
    gallery = [j for j in load('fresh') if j['role']=='gallery' and j['ok']]
    screen = read(OUT/'screen.json')
    expected = {(r['source_id'],'raw'):r['identity'] for r in sources if r['identity'] in mining and r['order']==0}
    replay(screen['results'],expected,[j for j in gallery if j['view']=='raw'],thresholds)
    valid = [r for r in screen['results'] if r['status']=='ok']
    ids = sorted(valid,key=lambda r:(-r['top3']['score'],r['identity']))[:P['hard']]
    assert screen['selected']==[r['identity'] for r in ids]
    summary_rows, metrics, errors, tails = [], {}, [], []
    for pool in ('random','hard'):
        rows = read(OUT/(pool+'.json'))
        expected = {}
        for r in sources:
            if pool=='random' and r['identity'] in random_ids or pool=='hard' and r['identity'] in screen['selected'] and r['order']>0:
                expected[r['source_id'],'masked'] = r['identity']
                if pool=='hard' or r['control']:
                    expected[r['source_id'],'tight'] = r['identity']
        assert len(rows)==(P['random']+P['tight_control'] if pool=='random' else P['hard']*6)
        replay(rows,expected,[j for j in gallery if j['view']=='tight'],thresholds)
        errors.extend(dict(pool=pool,**r) for r in rows if r['status']=='ok' and any(r[m]['accepted'] for m in thresholds))
        for view in ('masked','tight'):
            group = [r for r in rows if r['view']==view]
            for m in ('max','top3'):
                s = summary(group,m)
                scores = [r[m]['score'] for r in group if r['status']=='ok']
                s['score_quantiles'] = np.quantile(scores,[.5,.95,.99,1]).tolist()
                tails.append(['随机' if pool=='random' else '困难',
                              '口罩' if view=='masked' else '无口罩紧裁剪',
                              '最高分' if m=='max' else 'Top-3',
                              *[f'{value:.4f}' for value in s['score_quantiles']]])
                if pool=='random':
                    assert s['ids']==s['n']
                    s['upper95'] = upper(s['false_accepts'],s['processed'])
                metrics[f'{pool}_{view}_{m}'] = s
                summary_rows.append(['随机' if pool=='random' else '困难','口罩' if view=='masked' else '无口罩紧裁剪',
                   '最高分' if m=='max' else 'Top-3',f"{s['processed']}/{s['n']}",s['false_accepts'],
                   f"{s['far']:.3%}",f"{s['all_far']:.3%}",f"{s['affected']}/{s['ids']}",
                   f"{s['upper95']:.3%}" if pool=='random' else '—'])
    save_json(OUT/'metrics.json',metrics)
    save_json(OUT/'errors.json',errors)
    save_json(OUT/'verification.json',dict(status='passed',audit=sha256(Path(__file__)),
              hashes={n:sha256(OUT/n) for n in ['config.json','screen.json','random.json','hard.json','metrics.json','errors.json']}))
    s = metrics['random_masked_top3']
    body = f"""<section><h2>随机外人的口罩测试</h2>Top-3 在 {s['processed']} 次成功处理的探测中误接纳 {s['false_accepts']} 次，FAR 为 <b>{s['far']:.3%}</b>，单侧 95% 上限为 <b>{s['upper95']:.3%}</b>。
    每人只取一张照片，30 名员工的注册库固定。单侧上限以探测身份独立及当前图库为前提，不能外推到真实口罩或其他图库。
    <p>沿用最高分阈值 {thresholds['max']:.6f} 和 Top-3 阈值 {thresholds['top3']:.6f}。两种方法使用同一批特征，未用本轮结果调参。</p></section>"""
    body += '<section><h2>按测试组和输入类型比较</h2>'+table(['组别','输入','方法','成功处理 / 计划','误接纳','成功处理 FAR','全样本 FAR','至少通过一次的身份','FAR 单侧 95% 上限'],summary_rows)
    body += f"""<p>随机组从符合至少四张照片要求的 CelebA 身份中抽取。无口罩对照取其中前 {P['tight_control']} 人的同源照片。口罩使用合成医用口罩。生成和检测失败按拒绝计入全样本。</p></section>
    <section><h2>困难负样本如何筛选</h2>另抽 {P['mining']} 个身份，首图有 {len(valid)} 张成功处理。在原图注册库中按 Top-3 得分选前 {P['hard']} 人，每人换三张照片做口罩和紧裁剪测试。
    困难组刻意筛选过，不能纳入随机 FAR。每人多张照片有关联，因此另列至少一次通过的人数。筛选依据偏向 Top-3，方法间比较只适用于这组样本。
    <p>所有结果按原身份标签统计。<a href="errors.json">逐次误接纳与分数</a> · <a href="metrics.json">完整统计及失败原因</a> · <a href="verification.json">重算核查</a> · <a href="../../docs/outsider_protocol.json">抽样协议</a></p></section>"""
    body += '<section><h2>换照片后，困难组的得分仍偏高吗？</h2>'
    body += f"<p>入选者的首图得分范围为 {ids[-1]['top3']['score']:.4f} 至 {ids[0]['top3']['score']:.4f}。下表只使用后续独立照片。请在相同方法和输入类型下比较两组，最大值还受样本量影响。</p>"
    body += table(['组别','输入','方法','中位数','第 95 百分位','第 99 百分位','最大值'],tails)+'</section>'
    body += '<section><h2>Top-3 误接纳逐例核查</h2><p>左侧是探测图，右侧是支持该匹配的三张注册图。保留数据集原始标签和全部错误。</p>'
    for r in errors:
        if not r['top3']['accepted']:
            continue
        v, = [v for v in read(OUT/'cache'/(r['source']+'.json')) if v['view']==r['view']]
        identity = r['top3']['employee']
        templates = sorted([(float(j['vec'] @ v['embedding']),j['input_path']) for j in gallery
                            if j['view']=='tight' and j['identity']==identity],reverse=True)[:3]
        assert abs(np.mean([t[0] for t in templates])-r['top3']['score'])<1e-10
        body += f"<p>{r['pool']} · {r['view']} · 外人 {r['identity']} → {identity} · 均分 {r['top3']['score']:.4f}</p>"
        for label,path in [('探测图',v['path'])]+[(f'{score:.4f}',path) for score,path in templates]:
            body += f'<figure style="display:inline-block;margin:6px"><img width="145" src="../../{path}" alt="{label}"><figcaption>{label}</figcaption></figure>'
    body += '</section>'
    page(OUT/'report.html','外人误接纳评估',body)
    for row in summary_rows:
        print(*row)


if __name__=='__main__':
    main()
