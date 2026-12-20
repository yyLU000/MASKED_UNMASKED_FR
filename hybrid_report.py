"""Audit the frozen thresholds and render the historical comparison."""
import numpy as np
from mufr.adaptation.report import page, table
from mufr.frozen_data import save_json
from mufr.data import sha256
from run_hybrid import ROOT, OUT, read, P, FLOOR

names = dict(fixed='固定统一',personal='独立最高分',global_max='严格统一',
             global_budget='全局下限',hybrid_max='下限＋个人最高分',hybrid_tail='下限＋个人高分分布')


def main():
    lock = read(OUT/'lock.json')
    metrics = read(OUT/'metrics.json')
    runs = read(OUT/'sensitivity.json')
    for f,h in lock['hashes'].items():
        assert sha256(ROOT/f)==h
    assert len(runs)==P['shuffles']
    for order,cfg,run in zip(lock['orders'],lock['configs'],[metrics]+runs,strict=True):
        assert sorted(order)==list(range(90))
        assert len(run)==len({(r['size'],r['method'],r['group'],r['view']) for r in run})==180
        last = []
        for n in (30,60,90):
            rules = cfg['stages'][str(n)]
            assert rules['personal'][:len(last)]==last
            last = rules['personal']
            np.testing.assert_array_equal(np.maximum(last,rules['global_max']),rules['global_max'])
            np.testing.assert_array_equal(np.maximum(last,rules['global_budget']),rules['hybrid_max'])
            assert np.all(np.array(rules['hybrid_tail'])>=rules['hybrid_max'])
            if n>30:
                prior = cfg['stages'][str(n-30)]
                np.testing.assert_array_equal(np.maximum(prior['hybrid_tail'],rules['global_budget'][0]),
                                              rules['hybrid_tail'][:n-30])
        indexed = {(r['size'],r['method'],r['group'],r['view']):r for r in run}
        for r in run:
            assert r['correct']+r['wrong']+r['rejected']==r['n']
            if r['method']=='hybrid_tail':
                control=indexed[r['size'],'global_budget',r['group'],r['view']]
                assert r['wrong']<=control['wrong'] and r['correct']<=control['correct']
    data = []
    for n in (30,60,90):
        for method,label in names.items():
            subset = {(r['group'],r['view']):r for r in metrics if r['size']==n and r['method']==method}
            def cell(group,view='masked'):
                r=subset[group,view]
                if group in ('staff','initial'):
                    return f"{r['correct']}/{r['n']} ({r['correct']/r['n']:.1%})"
                return f"{r['wrong']}/{r['processed']} ({r['wrong']/r['processed']:.3%})"
            data.append([n,label,cell('random'),cell('random','tight'),cell('hard'),cell('hard','tight'),
                         cell('repeat','tight'),cell('staff'),cell('initial')])
    sensitivity=[]
    for n in (30,60,90):
        for method in ('global_budget','global_max','hybrid_tail'):
            def series(group,field):
                return np.array([r[field] for run in runs for r in run if r['size']==n and r['group']==group
                                 and r['view']=='masked' and r['method']==method])
            f=series('random','wrong')
            c=series('staff','correct')/(5*n)
            sensitivity.append([n,names[method],f'{f.min()}–{f.max()}',f'{c.min():.1%}–{c.max():.1%}'])
    body = """<section><h2>90 人图库下，严格统一阈值的误接纳次数最少</h2>
    随机口罩外人共 1,546 次有效探测。严格统一误接纳 1 次，混合高分分布方案误接纳 2 次，单用全局下限误接纳 4 次。
    混合方案比严格统一多正确接受 11 次员工口罩探测。优先控制外人误接纳时，建议保留严格统一作为对照。
    <p>先前提出的混合公式取全体个人阈值的最大值，再与个人阈值取较大值，结果必然等于严格统一。已逐阶段验证。</p></section>
    <section><h2>修正规则</h2>沿用 Top-3 及原最低阈值。按外人身份合并其照片和视图，对每名员工保留最高外人分数。全局下限允许最多 0.1% 的有效校准身份达到阈值，严格统一则要求零次。
    <p>混合方案在全局下限上叠加个人阈值。个人阈值至少高于该员工的校准外人最高分。高分分布方案还计算该员工外人分数第 99 百分位高出首批员工中位基准的部分，将正差加到原最低阈值上，取更严格者。首批基准固定。增员时只追加个人参数并更新全局下限，旧员工实际生效阈值仍可能上升。</p></section>
    <section><h2>固定增员顺序</h2>外人按有效探测统计误接纳，员工按全部计划探测统计正确接受。不同组不可相加估计总体风险。"""
    body += table(['人数','规则','随机口罩','随机无口罩','困难口罩','困难无口罩','重复探测无口罩','员工口罩','首批员工口罩'],data)
    body += '</section><section><h2>打乱顺序 30 次</h2>下表为最小值至最大值，使用相同的外人和员工，不能视为独立重复实验。首批参考值随顺序改变。'
    body += table(['人数','规则','随机口罩误接纳次数','员工口罩正确接受率'],sensitivity)
    body += """</section><section>本轮复用历史 CelebA 合成口罩和紧裁剪缓存。困难样本按原首批 30 人筛选。校准与评估身份分开，但此前已观察过评估结果。样本量不足以证明真实风险低于 0.1%。
    <p><a href="../../docs/hybrid_thresholds.json">实验协议</a> · <a href="lock.json">参数</a> · <a href="metrics.json">完整统计</a> · <a href="errors.json">逐例错误</a> · <a href="sensitivity.json">顺序实验</a></p></section>"""
    page(OUT/'report.html','增员与混合阈值回测',body)
    save_json(OUT/'verification.json',dict(orders=len(runs)+1,groups=sum(map(len,[metrics]+runs)),
              original_formula_equivalent=True,threshold_hash=sha256(OUT/'lock.json')))
    print('PASS',len(runs)+1,'orders')


if __name__=='__main__':
    main()
