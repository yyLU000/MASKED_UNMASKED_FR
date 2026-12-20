"""Render the historical CelebA fusion comparison and paired error audit."""
from run_fusion import OUT, read
from mufr.adaptation.report import page, table


def main():
    stats = read(OUT/'metrics.json')
    lock = read(OUT/'thresholds.json')
    thresholds = lock['thresholds']
    methods = {'E0':'E0 全脸','E1':'E1 上半脸','E4':'E4 双路通过',
               'agreement':'仅 E0 通过且同人','E5':'E5 等权',
               'E5_full25':'E5 全脸 25%','E5_full75':'E5 全脸 75%'}
    body = '''<p>以减少外人误接纳为首要目标，保留 E0 作为对照。E4 没有拦下 E0 的误接纳，E5 等权新增三次误接纳。</p>
    <p>历史 CelebA 数据，90 名注册员工。两路均用同一冻结 ArcFace，每名员工取最高三个模板相似度的均值。
    E1 对注册图和查询图都将对齐后第 64 行起的像素置灰（从 0 计）。E4 要求两路第一名相同且分别过线。
    E5 先对每名员工的两路分数加权，再选第一名。等权为主实验，另外两档仅检查敏感性。</p>
    <h2>合成口罩主测试</h2><p>外人按成功处理的随机查询计算，每人一张。上限为单侧 95% 精确二项上限。
    员工按全部尝试计算，处理失败计为拒绝。增减均相对 E0。</p>'''
    rows = []
    for m,label in methods.items():
        a, b = stats['random_masked'][m], stats['staff_masked'][m]
        rows.append([label, f"{a['wrong']}/{a['processed']}", f"{a['rate']:.3%}",
                     f"{a['upper95']:.3%}", f"{b['correct']}/{b['n']} ({b['rate']:.2%})",
                     f"+{b['gained']} / −{b['lost']}", b['wrong']])
    body += table(['方法','误接纳','误接纳率','95% 上限','员工正确通过','员工增 / 减','认错员工'],rows)
    d = {}
    for r in read(OUT/'decisions.json'):
        if r['group']=='random' and r['view']=='masked':
            d.setdefault(r['source'],{})[r['method']] = r
    rows = []
    for source, case in d.items():
        if any(case[m]['accepted'] for m in ('E0','E1','E4','E5')) or source=='out_085196':
            def describe(m):
                r = case[m]
                return f"{r['winner']} · {r['score']:.5f} " + ('通过' if r['accepted'] else '拒绝')
            rows.append([source,describe('E0'),describe('E1'),
                         '通过' if case['E4']['accepted'] else '拒绝',describe('E5')])
    body += '<h2>随机口罩组误接纳逐张复核</h2><p>各列显示候选员工编号、分数和判定。</p>'
    body += table(['外人查询','E0','E1','E4','E5 等权'],rows)
    body += f'''<p>out_153896 在两路都高分指向 4910，因此一致性检查无效。两路共享模型和可见眼周信息，不能假定错误彼此独立。</p>
    <p>out_085196、out_164104、out_107280 在两路各自都未过线，但等权后都通过。
    E5 在校准集上取融合分数最大值的下一个浮点数，得到 {thresholds['E5']:.5f}，
    低于两个单路阈值的均值 {(thresholds['E0']+thresholds['E1'])/2:.5f}。单路峰值出现在不同的查询与员工组合上，融合后门槛随之降低。</p>'''
    for source in ('out_153896','out_085196'):
        body += f'<h3>{source}</h3>'
        for m in ('E0','E1'):
            body += f'<img width="440" src="../upper_face/{source}_{m}.png" alt="{source} {m}">'
    body += '<h2>各组完整计数</h2><p>tight 为无遮挡紧裁剪。重复查询存在身份相关性，困难组经过筛选，各组单独报告。外人错放和员工错认均列在“错误通过”。</p>'
    for group,label in [('random','随机外人'),('hard','困难外人'),('repeat','重复外人'),('staff','员工')]:
        for view,title in [('masked','合成口罩'),('tight','tight')]:
            block = stats[group+'_'+view]
            rows = []
            for m,name in methods.items():
                r = block[m]
                rows.append([name,f"{r['processed']}/{r['n']}",r['correct'],r['wrong'],
                             r['affected'],r['rejected'],r['gained'],r['lost']])
            body += f'<h3>{label} · {title}</h3>' + table(
                ['方法','处理 / 总数','正确通过','错误通过','错误涉及人数','拒绝','新增通过¹','减少通过¹'],rows)
    body += f'''<p>¹ 外人统计误接纳，员工统计正确通过，均相对 E0。</p>
    <h2>校准与复现</h2><p>使用 {lock['calibration_processed']} 次有效外人校准查询，身份与测试隔离。E0、E1 沿用原阈值，逐张复核分数与判定。E4 和一致性诊断记录 E0 的候选及分数。</p>'''
    body += table(['方法','阈值'],[[methods[m],f'{t:.9f}'] for m,t in thresholds.items()])
    body += '''<p>这是历史回放，误接纳次数少，无法据此证明真实口罩场景下的安全性或方法差异的统计显著性。</p>
    <p><a href="../../docs/fusion_protocol.json">实验方案</a> · <a href="thresholds.json">阈值</a> · <a href="metrics.json">指标</a> · <a href="decisions.json">逐张记录</a> · <a href="../upper_face/report.html">E0–E3</a></p>'''
    page(OUT/'report.html','E4 双路一致性与 E5 分数融合',body)


if __name__ == '__main__':
    main()
