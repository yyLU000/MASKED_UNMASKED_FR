"""Audit the E0–E3 replay and summarize paired performance."""
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from mufr.adaptation.report import page, table
from mufr.arcface import align_rgb
from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from mufr.upper_face import occlude, eye_descriptor
from run_upper import OUT, read, feature_batches
from verify_outsiders import upper

LABEL = {'E0':'E0 全脸严格统一','E1':'E1 统一遮挡','E2':'E2 眼周纹理',
         'E3':'E3 双路通过且一致','agree':'诊断 · 只加身份一致','hybrid':'参考 · 旧混合阈值'}
GROUP = dict(random='随机外人',repeat='重复探测外人',hard='困难外人',staff='员工')


def verify():
    records = read(OUT/'decisions.json')
    old = read(ROOT/'results/hybrid/metrics.json')
    stats = read(OUT/'metrics.json')
    lock = read(OUT/'thresholds.json')
    assert lock['inputs']==sha256(OUT/'config.json')
    assert lock['prior']==sha256(ROOT/'results/hybrid/lock.json')
    indices = {}
    for r in records:
        key = (r['source'],r['view'])
        by_method = indices.setdefault(key,{})
        assert r['method'] not in by_method
        by_method[r['method']] = r
    assert len(indices)==3860
    for group in indices.values():
        assert set(group)==set(LABEL)
        assert len({(r['identity'],r['processed'],r['group']) for r in group.values()})==1
        if not group['E0']['processed']:
            assert not any(r['accepted'] for r in group.values())
            continue
        for method,t in lock['thresholds'].items():
            assert group[method]['accepted']==(group[method]['score']>=t)
        a,b=group['E0'],group['E2']
        check = a['accepted'] and a['winner']==b['winner']
        assert group['agree']['accepted']==check
        assert group['E3']['accepted']==(check and b['accepted'])
        assert group['E3']['winner']==a['winner']
    for g in GROUP:
        for v in ('tight','masked'):
            for m,s in stats[g+'_'+v].items():
                rows = [r for r in records if r['group']==g and r['view']==v and r['method']==m]
                assert len(rows)==s['n'] and sum(r['processed'] for r in rows)==s['processed']
                assert sum(r['accepted'] and r['winner']==r['identity'] for r in rows)==s['correct']
                assert sum(r['accepted'] and r['winner']!=r['identity'] for r in rows)==s['wrong']
                if m in ('E0','hybrid'):
                    name = 'global_max' if m=='E0' else 'hybrid_tail'
                    p, = [a for a in old if a['group']==g and a['view']==v and a['method']==name and a['size']==90]
                    assert all(p[k]==s[k] for k in ('correct','wrong','affected','processed','n'))
    return stats,lock['thresholds']


def examples():
    items,_,eyes = feature_batches()
    cfg = read(OUT/'config.json')
    figures = ''
    for source in ('out_153896','out_085196'):
        i, = [i for i,j in enumerate(items) if j['source']==source and j['view']=='masked']
        with np.load(OUT/cfg['cache']/f'{i//200*200}.npz') as z:
            points = z['points'][i%200]
        crop,_ = align_rgb(np.asarray(Image.open(ROOT/items[i]['path']).convert('RGB')),points)
        np.testing.assert_allclose(eyes[i],eye_descriptor(crop),atol=1e-6)
        figures += f"<p>外人 {items[i]['identity']}</p><div style='display:flex;gap:20px;flex-wrap:wrap'>"
        for name,pixels in [('E0',crop),('E1',occlude(crop)),('E2',crop[24:64,8:104])]:
            path = f'{source}_{name}.png'
            Image.fromarray(pixels).save(OUT/path)
            figures += f'<figure style="margin:0"><img width="192" src="{path}"><figcaption>{name}</figcaption></figure>'
        figures += '</div>'
    return figures


def main():
    stats,limits = verify()
    body = '<section><p>90 人固定图库，每人计划注册 10 张。沿用历史校准与测试身份划分。E0 是严格统一阈值全脸基准。E1 在 112×112 对齐后将第 64 行起的像素置灰。E2 从第 24 至 63 行提取眼周梯度和局部纹理，使用 HOG 与 LBP，无专项训练。E3 要求 E0、E2 均通过并指向同一人。</p>'
    body += '<p>各分支对每名员工取最相似的三张注册照求平均。各自阈值均要求校准外人零误接纳。阈值为 '+ '，'.join(f'{m} {t:.6f}' for m,t in limits.items())+'。阈值不可跨分支套用。</p></section>'
    summary = []
    for method in ('E0','E1','E2','E3','agree'):
        x = stats['random_masked'][method]
        y = stats['staff_masked'][method]
        summary.append([LABEL[method], x['wrong'], f"{x['all_rate']:.3%}",y['correct'],
                        f"{y['rate']:.1%}",y['rejected']])
    body += '<section><h2>口罩条件的实际代价</h2>同一批 1,600 名随机外人和 450 次员工探测，以下统计包含前处理失败。'
    body += table(['方案','误放外人','全流程 FAR','正确放行员工','正确接受率','拒绝员工'],summary)+'</section>'
    records = read(OUT/'decisions.json')
    ranks = []
    for m in ('E0','E1','E2'):
        group = [r for r in records if r['group']=='staff' and r['view']=='masked'
                 and r['processed'] and r['method']==m]
        ranks.append([LABEL[m],sum(r['winner']==r['identity'] for r in group),len(group),
                      sum(r['winner']==r['identity'] and r['accepted'] for r in group)])
    body += '<section><h2>眼周分支的瓶颈</h2>'+table(['方案','阈值前首选正确','有效口罩探测','通过且正确'],ranks)
    body += '<p>眼周描述子在阈值之前就经常选错员工。E3 即使取消眼周分数门槛，仍要求身份一致，因此受到眼周排名限制。E1 提高口罩员工通过率，但随机外人误接纳增加。优先控制误接纳时，建议保留 E0 作基准。</p></section>'
    for v in ('masked','tight'):
        rows = []
        for m,label in LABEL.items():
            def item(g):
                return stats[g+'_'+v][m]
            def far(g):
                s=item(g)
                return f"{s['wrong']}/{s['processed']} ({s['rate']:.3%})"
            s=item('staff')
            random=item('random')
            rows.append([label,far('random'),f"{upper(random['wrong'],random['processed']):.3%}",far('hard'),far('repeat'),
                         f"{s['correct']}/{s['n']} ({s['rate']:.1%})",s['wrong'],s['rejected']])
        title = '合成医用口罩' if v=='masked' else '无遮挡紧裁剪'
        body += f'<section><h2>{title}</h2>'+table(['方案','随机 FAR','单侧 95% 上限','困难 FAR','重复探测 FAR','正确员工','员工误认','员工拒绝'],rows)
        body += '<p>外人分母为成功处理次数。员工分母包含所有失败。随机外人每人一次，单侧精确上限假设独立，固定当前图库。困难组和重复探测组单独报告。</p></section>'
    data=[]
    for m in ('E1','E2','E3','agree'):
        x=stats['random_masked'][m]
        y=stats['staff_masked'][m]
        data.append([LABEL[m],x['lost'],x['gained'],y['lost'],y['gained']])
    body += '<section><h2>口罩条件与 E0 逐张对照</h2>'+table(['方案','拦下原误接纳','新增误接纳','少认对的员工次数','新增认对的员工次数'],data)+'</section>'
    cases=read(OUT/'cases.json')
    body+='<section><h2>两例已知错误</h2>'+examples()
    body+='<p>E2 图示为灰度均衡化之前的取样区域。E3 依赖同一组检测和对齐结果，两路错误可能相关。</p>'
    data=[]
    for r in cases:
        if r['method']=='E3':
            score='两路联合判断'
        else:
            score=f"{r['score']:.4f}"
        data.append([r['identity'],LABEL[r['method']],r['winner'],score,'误接纳' if r['accepted'] else '正确拒绝'])
    body += table(['外人','方案','第一候选（联合行列全脸候选）','得分','结果'],data)+'</section>'
    body += """<section><h2>如何解读</h2>评估复用了已观察过的 CelebA 身份及合成口罩，无法据此证明真实门禁风险。困难集按最初 30 人图库筛过。眼周基线不代表经过训练的眼周模型。零误接纳需结合员工正确接受率和外人样本量判断。
    <p><a href="../../docs/upper_face_protocol.json">协议</a> · <a href="metrics.json">全部统计</a> · <a href="decisions.json">逐图决策</a> · <a href="verification.json">核查</a></p></section>"""
    page(OUT/'report.html','遮挡与眼周分支对照实验',body)
    save_json(OUT/'verification.json',dict(status='passed',groups=48,
              hashes={f:sha256(OUT/f) for f in ('thresholds.json','decisions.json','metrics.json','report.html')},
              scripts={p.name:sha256(p) for p in (ROOT/'run_upper.py',Path(__file__))}))
    print('Verified E0 and hybrid reproduction, branch decisions and paired examples')


if __name__=='__main__':
    main()
