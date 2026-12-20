"""Restore saved employee thresholds by ID and independently replay all decisions."""
import numpy as np
from mufr.adaptation.report import page, table
from mufr.data import sha256
from mufr.frozen_data import save_json
from mufr.incremental import enroll, top3
from run_incremental import OUT, PLAN, FLOOR, collect, read


def main():
    lock = read(OUT/'thresholds.json')
    assert lock['protocol']==sha256(PLAN)
    gallery, rows = collect()
    ids = lock['order']
    assert list(gallery)==ids
    cal = np.stack([v for g,_,_,_,v in rows if g=='cal' and v is not None])
    records = read(OUT/'metrics.json')
    errors = read(OUT/'errors.json')
    assert len(records)==90
    restored = {}
    report = []
    for n in (30,60,90):
        for i in ids[n-30:n]:
            restored = enroll(restored,str(i),top3(cal,np.stack(gallery[i])),FLOOR)
        saved = lock['snapshots'][str(n)]
        assert restored==saved
        restored = saved.copy()
        report.append([n,sum(t>FLOOR for t in saved.values()),f'{max(saved.values()):.6f}',n-30])
    good = [r for r in rows if r[0]!='cal' and r[-1] is not None]
    q = np.stack([r[-1] for r in good])
    scores = np.stack([np.partition(q @ np.stack(gallery[i]).T,-3,axis=1)[:,-3:].mean(axis=1) for i in ids],axis=1)
    result = []
    for r in records:
        n = r['size']
        limits = restored if n==90 else lock['snapshots'][str(n)]
        method = r['method']
        staff = r['group'] in ('original30','staff')
        name = 'staff' if staff else r['group']
        members = ids[:30 if r['group']=='original30' else n]
        def included(row):
            return row[0]==name and row[2]==r['view'] and (not staff or row[1] in members)
        assert sum(map(included,rows))==r['n']
        correct = wrong = total = 0
        for row,s in zip(good,scores):
            if not included(row):
                continue
            total += 1
            winner = ids[np.argmax(s[:n])]
            threshold = {'personal':limits[str(winner)],'fixed':FLOOR,'global_max':max(limits.values())}[method]
            if max(s[:n])>=threshold:
                if winner==row[1]:
                    correct += 1
                else:
                    wrong += 1
        assert (correct,wrong,total)==(r['correct'],r['wrong'],r['processed'])
    for n in (30,60,90):
        for method,label in [('fixed','固定统一'),('global_max','重算统一'),('personal','独立')]:
            subset = {(r['group'],r['view']):r for r in records if r['size']==n and r['method']==method}
            def cell(g,v):
                r = subset[g,v]
                if g in ('staff','original30'):
                    return f"{r['correct']}/{r['n']} ({r['correct']/r['n']:.1%})"
                return f"{r['wrong']}/{r['processed']} ({r['wrong']/r['processed']:.3%})"
            result.append([n,label,cell('random','masked'),cell('random','tight'),cell('hard','masked'),
                           cell('hard','tight'),cell('staff','masked'),cell('original30','masked')])
    raised = {int(k) for k,t in restored.items() if t>FLOOR}
    events = [r for r in errors if r['method']=='personal' and r['size']==90]
    assert len(events)==sum(r['wrong'] for r in records if r['size']==90 and r['method']=='personal' and r['group']!='original30')
    hits = sum(r['winner'] in raised for r in events)
    save_json(OUT/'verification.json',dict(verified_groups=len(records),restored_sizes=[30,60,90],
        matched_raised=hits,thresholds_sha256=sha256(OUT/'thresholds.json'),metrics_sha256=sha256(OUT/'metrics.json')))
    body = f"""<section>使用历史 CelebA 数据模拟增员。每人计划注册 10 张，按同一人的最高三分均值排序。仅检查第一名的阈值，未通过即拒绝。
    固定阈值为 {FLOOR:.6f}。每名新员工与同一批 1,630 个校准外人比较，混合无口罩紧裁剪和合成口罩，共 {len(cal)} 张有效照片。
    独立阈值取略高于该员工最高外人分数的值，且不低于固定阈值。重算统一阈值取全库独立阈值的最大值。两种规则均要求校准集零误接纳。</section>"""
    body += '<section><h2>增员后的阈值</h2>'+table(['人数','高于原阈值人数','重算统一阈值','保持原值的旧员工数'],report)
    body += f'<p>恢复各阶段保存的阈值后仅追加新员工，结果与一次建库一致。90 人时，独立方案在所有外人评估组共发生 {len(events)} 次误接纳，其中 {hits} 次匹配到被提高阈值的员工。不同组不合并估计总体 FAR。</p></section>'
    body += '<section><h2>误接纳与员工正确接受</h2>'+table(['人数','方案','随机口罩 FAR','随机紧裁剪 FAR','困难口罩 FAR','困难紧裁剪 FAR','员工口罩正确','首批员工口罩正确'],result)
    body += """<p>外人以成功处理次数为分母，员工以全部计划探测次数为分母。随机测试 1,600 人，每人一张口罩照，其中 160 人有同源紧裁剪照。困难组按初始图库筛选，50 人每人三张。另有 30 个外人身份的重复探测，详见完整统计。</p>
    <p>库规模与新增身份组成同时变化，回测只覆盖一个顺序。既往已观察过这些数据，合成口罩结果不能代表真实门禁。当前策略对未出现在校准样本中的相似外人缺乏保护。</p>
    <a href="../../docs/incremental_thresholds.json">协议</a> · <a href="thresholds.json">阈值快照</a> · <a href="metrics.json">完整统计</a> · <a href="errors.json">错误明细</a> · <a href="verification.json">核查</a></section>"""
    page(OUT/'report.html','新增员工时，独立阈值能否降低误接纳？',body)
    print('PASS',len(records),'groups, restored snapshots, raised matches',hits)


if __name__=='__main__':
    main()
