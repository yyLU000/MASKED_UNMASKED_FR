"""Replay two previously observed false accepts with paired unmasked controls."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from mufr.adaptation.inference import AdaptedInference
from mufr.adaptation.report import page, table
from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from mufr.pose_matching import identity_scores, pose
from run_pose import load, read
import prepare_adaptation as gen

OUT = ROOT/'results/case_diagnostics'
BASE = ROOT/'results/outsiders'
HY = ROOT/'results/hybrid'


def main():
    OUT.mkdir(exist_ok=True)
    events = [r for r in read(HY/'errors.json') if r['method']=='hybrid_tail' and r['size']==90
              and r['view']=='masked' and r['identity'] in (3704,4231)]
    assert len(events)==2
    lock = read(HY/'lock.json')
    ids = lock['ids']
    rules = lock['configs'][0]['stages']['90']
    candidates = read(ROOT/'results/pose_matching/lock.json')['candidates']
    labels = dict(line.split() for line in (ROOT/'data/celeba/identity_CelebA.txt').read_text().splitlines())
    originals = set()
    def check(row,identity):
        path = ROOT/row['path']
        assert int(labels[path.name])==identity and sha256(path)==row['sha256']
        assert row['sha256'] not in originals
        originals.add(row['sha256'])
    gallery = defaultdict(list)
    for cohort in ('fresh','calibration','adaptation'):
        for j in load(cohort):
            if j['role']=='gallery' and j['view']=='tight':
                i = int(j['identity'].split(':')[-1])
                check(j,i)
                if j['ok']:
                    assert sha256(ROOT/j['input_path'])==j['input_sha256']
                    gallery[i].append(j)
    assert list(gallery)==ids and len(originals)==900
    engine = AdaptedInference('multi_target')
    gen.OUT = OUT
    (OUT/'images').mkdir(exist_ok=True)
    gen.initialize()
    cases = []
    body = '<p>同一源图的两种裁剪共用几何变换，分别重新检测并对齐。沿用 90 人注册库和已保存的阈值。无口罩照片是数据集原图的裁剪。以下外人均应拒绝。</p>'
    for e in sorted(events,key=lambda x:x['identity']):
        subject, target = e['identity'],e['winner']
        row, = [r for r in read(BASE/'sources.json') if r['source_id']==e['source']]
        check(row,subject)
        assert subject not in ids
        pairs = [BASE/'images'/f"{e['source']}_{v}.png" for v in ('masked','tight')]
        cached, = [v for v in read(BASE/'cache'/(e['source']+'.json')) if v['view']=='masked']
        assert sha256(pairs[0])==cached['digest']
        features = [engine.feature(np.asarray(Image.open(p).convert('RGB')),'multi_target','face_crop') for p in pairs]
        assert all(f['status']=='ok' for f in features)
        q = np.array([f['embedding'] for f in features])
        np.testing.assert_allclose(q[0],cached['embedding'],atol=1e-7,rtol=0)
        angles = np.array([pose(f['landmarks']) for f in features])
        scores = defaultdict(list)
        for i in ids:
            templates = np.stack([j['vec'] for j in gallery[i]])
            angles_i = np.array([j['angle'] for j in gallery[i]])
            for key,val in identity_scores(q,angles,templates,angles_i).items():
                scores[key].append(val)
        tests = []
        def replay(name,method,limits,margin=0):
            matrix = np.stack(scores[method],axis=1)
            for k,view in enumerate(('masked','tight')):
                best,second = np.argsort(-matrix[k],kind='stable')[:2]
                s = float(matrix[k,best])
                gap = float(s-matrix[k,second])
                tests.append(dict(rule=name,view=view,winner=ids[best],score=s,gap=gap,threshold=limits[best],
                                  accepted=bool(s>=limits[best] and gap>=margin)))
        for name,limits in rules.items():
            replay(name,'top3',limits)
        for c in candidates:
            replay(c['method']+' / '+str(c['margin']),c['method'],[c['threshold']]*90,c['margin'])
        m,u = [r for r in tests if r['rule']=='hybrid_tail']
        assert m['winner']==target and abs(m['score']-e['score'])<1e-7 and m['accepted']
        templates = np.stack([j['vec'] for j in gallery[target]])
        assert len(templates)==10
        sims = q @ templates.T
        consistency = (templates@templates.T).sum(axis=1)-np.diag(templates@templates.T)
        photos = []
        for idx in np.argsort(-sims[0]):
            j = gallery[target][idx]
            photos.append(dict(file=Path(j['path']).name,image=j['input_path'],masked=float(sims[0,idx]),
                               tight=float(sims[1,idx]),within=float(consistency[idx]/9)))
        drop = np.sort(sims[0])[-4:-1].mean()
        case = dict(event=e,controls=tests,photos=photos,without_best=float(drop),
                    threshold=rules['hybrid_tail'][ids.index(target)],paired_cosine=float(q[0]@q[1]))
        cases.append(case)
        print(subject,target,'masked',m,'unmasked',u,'drop best',drop,'paired',case['paired_cosine'])
        print([(t['rule'],round(t['score'],4),t['accepted']) for t in tests if t['view']=='masked' and not t['rule'].endswith(('.03','.06'))])
        print([(r['file'],round(r['masked'],3),round(r['tight'],3),round(r['within'],3)) for r in photos])
        body += f'<section><h2>外人 {subject} → 员工 {target}</h2>'
        for p,title in zip([ROOT/row['path']]+pairs,['源图','合成口罩','无遮挡对照']):
            body += f'<figure style="display:inline-block;margin:10px"><img height="170" src="../../{p.relative_to(ROOT)}"><figcaption>{title}</figcaption></figure>'
        body += f'<p>仅作敏感性检查，移除最高分模板后该员工的口罩 Top-3 得分为 {drop:.4f}，个人生效阈值为 {case["threshold"]:.4f}。此操作未写入注册库。</p>'
        body += '<h3>全部注册照，按戴口罩时的相似度排序</h3><p>同组均值为该注册照与其余九张注册照的平均相似度。</p>'
        for j in photos:
            body += f"""<figure style="display:inline-block;margin:8px"><img width="158" src="../../{j['image']}"><figcaption>{j['file']}<br>口罩 {j['masked']:.4f}<br>无遮挡 {j['tight']:.4f}<br>同组均值 {j['within']:.4f}</figcaption></figure>"""
        body += '<h3>完整图库重放</h3><p>hybrid_tail 是现行混合实验方案，global_max 是严格统一阈值。带斜杠的行是旧匹配方法和身份分差，沿用旧开发阈值，仅作探索。接受任一员工均计为错误。</p>'
        rows=[]
        for a,b in zip(tests[::2],tests[1::2]):
            def cell(x):
                return f"{x['winner']} · {x['score']:.4f} / {x['threshold']:.4f} · "+('误接纳' if x['accepted'] else '拒绝')
            rows.append([a['rule'],cell(a),cell(b)])
        body += table(['规则','口罩 · 第一名 · 得分 / 阈值','无遮挡 · 第一名 · 得分 / 阈值'],rows)
        extra = []
        for name,label in labels.items():
            if int(label)!=subject or name==Path(row['path']).name:
                continue
            src = ROOT/'data/celeba/img_align_celeba'/name
            digest = sha256(src)
            assert digest not in originals
            originals.add(digest)
            for j in gen.source_views(dict(source_id='case_'+src.stem,role='probe',sha256=digest,path=str(src.relative_to(ROOT))))[1:]:
                result = dict(file=name,view=j['view'],status=j['generation_status'],accepted=False)
                if j['input_path']:
                    f = engine.feature(np.asarray(Image.open(ROOT/j['input_path']).convert('RGB')),'multi_target','face_crop')
                    result['status']=f['status']
                    if f['status']=='ok':
                        s = [np.sort(np.stack([t['vec'] for t in gallery[i]]) @ f['embedding'])[-3:].mean() for i in ids]
                        k = int(np.argmax(s))
                        result.update(winner=ids[k],score=float(s[k]),accepted=bool(s[k]>=rules['hybrid_tail'][k]))
                extra.append(result)
        case['other_photos']=extra
        body += '<h3>同一标签下其余源照片的混合方案回测</h3>'
        for v in ('masked','tight'):
            group=[r for r in extra if r['view']==v]
            hits=[r['winner'] for r in group if r['accepted']]
            print(subject,v,len(group),sum(r['status']=='ok' for r in group),hits,flush=True)
            title='口罩' if v=='masked' else '无遮挡'
            body += f"<p>{title}共 {len(group)} 张，成功处理 {sum(r['status']=='ok' for r in group)} 张，误接纳 {len(hits)} 次，其中 {hits.count(target)} 次匹配到员工 {target}。</p>"
        body += '</section>'
    save_json(OUT/'cases.json',cases)
    body += '<p>已核对 900 张注册源照片及两张测试源照片的 CelebA 标签、SHA256 和字节重复。无法排除数据集原始错标或不同文件中的近重复。两个已知错误不能用于估计总体误接纳率。</p>'
    page(OUT/'report.html','两次口罩误接纳的配对诊断',body)


if __name__=='__main__':
    main()
