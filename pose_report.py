"""Report every predeclared comparison, including failed probes in overall rates."""
import numpy as np
from mufr.adaptation.report import page, table
from mufr.frozen_data import save_json
from prepare_pose import OUT

LABEL = dict(max='单张最高分', centroid='平均向量', top3='最高三分均值', top5='最高五分均值',
             vote3='至少三票', nearest3='朝向最近三张', weighted='朝向加权向量')


def report(groups, lock, output):
    selected = lock['selected']
    rows, diagnostics, details, matched = [], [], [], []
    for i, item in enumerate(output):
        method, margin, threshold = (item[k] for k in ('method','margin','threshold'))
        m = item['metrics']
        chosen = i and method==selected['method'] and margin==selected['margin']
        label = ('旧配置 · ' if not i else '锁定 · ' if chosen else '') + LABEL[method]
        rows.append([label,margin,f'{threshold:.6f}',*[f"{v['fa']}/{v['processed']} ({v['far']:.2%})" for v in m],
                     *[f"{v['correct']/150:.1%}" for v in m],sum(v['wrong'] for v in m)])
        for view,g in zip(('raw','tight','masked'),groups):
            idx, score, gap = g['ranked'][method]
            pred = g['ids'][idx]
            accept = (score>=threshold) & (gap>=margin)
            if chosen or not i:
                for j,identity,s,d,a in zip(g['good'],pred,score,gap,accept):
                    details.append(dict(setting='locked' if chosen else 'previous',job=j['job_id'],
                        predicted=str(identity),score=float(s),gap=float(d),accepted=bool(a)))
            if view=='masked' and i and not margin:
                counts = []
                for side in (False,True):
                    mask = (g['bins']!=1)==side
                    staff = mask & ~g['outside']
                    outsider = mask & g['outside']
                    counts.extend([f'{sum(staff & accept & (pred==g["truth"]))}/{sum(staff)}',
                                   f'{sum(outsider & accept)}/{sum(outsider)}'])
                diagnostics.append([LABEL[method],*counts])
                # True identity is used only for this post-decision subgroup analysis.
                covered = {identity for identity,s in zip(g['ids'],g['support']) if min(s)>0}
                full = np.isin(g['truth'],list(covered))
                subset = ~g['outside'] & (g['bins']!=1)
                matched.append([LABEL[method], *[
                    f'{sum(part & accept & (pred==g["truth"]))}/{sum(part)}'
                    for part in (subset & full,subset & ~full)]])
    save_json(OUT/'processed_decisions.json',details)
    support = np.array(groups[1]['support'])
    bins = [{j['source_id']:b for j,b in zip(g['good'],g['bins'])} for g in groups[1:]]
    common = bins[0].keys() & bins[1].keys()
    flips = int(sum(bins[0][k]!=bins[1][k] for k in common))
    pose_stats = dict(gallery_bins=support.tolist(),all_three=int((support.min(axis=1)>0).sum()),
                      paired=len(common),changed=flips)
    save_json(OUT/'pose_stats.json',pose_stats)
    print(pose_stats['all_three'],flips,len(common),diagnostics)
    body = f"""<section>开发集锁定 <b>{LABEL[selected['method']]}</b>，阈值 {selected['threshold']:.6f}，最低分差 {selected['margin']}。
    两批已观察的 CelebA 身份各用独立图库校准，另取 50 个身份确认。每人计划注册 10 张无口罩照片。
    每种方法按开发集三类输入、两个图库分别限制成功处理外人的误接纳率，取最严格的阈值。
    我们把开发集口罩正确接受率下限定为 75%，原图和紧裁剪各为 90%。在合格方案中优先降低最差误接纳率，再减少员工误认，再提高口罩正确接受率。
    <p><a href="../../docs/pose_matching.json">实验协议</a> · <a href="lock.json">开发集与锁定参数</a> · <a href="results.json">确认集统计</a> · <a href="processed_decisions.json">已处理样本的决策</a></p></section>"""
    body += '<section><h2>新身份确认</h2>每列 FAR 分母为成功处理的外人。正确接受率以每条件全部 150 次员工探测为分母。员工误认数合计三个视图。分差比较不同员工的前两名。'
    body += table(['方案','分差','阈值','原图 FAR','紧裁剪 FAR','口罩 FAR','原图正确','紧裁剪正确','口罩正确','员工误认'],rows)+'</section>'
    body += f"""<section><h2>按朝向匹配是否有帮助</h2>用鼻尖沿双眼连线相对眼中点的偏移量除以眼距，以 ±0.15 划分三个区间。仅 {pose_stats['all_three']}/30 名员工的紧裁剪注册图覆盖三个区间。
    同一来源的无口罩和口罩照片中，{flips}/{len(common)} 对的分区不同。此指标反映估计稳定性，缺少真实角度标注。
    <p>朝向最近三张按每名员工与探测图的偏转差选取，再平均相似度。朝向加权对所有模板保留至少 0.1 的权重，按偏转差高斯衰减后归一化向量。下表只统计成功处理的合成口罩探测，分差为零。</p>"""
    body += table(['方案','近正面正确','近正面误接纳','偏转正确','偏转误接纳'],diagnostics)
    body += '<h2>多角度注册能否帮助偏转探测</h2><p>下表只看成功处理且有偏转的口罩员工探测。根据该员工注册图是否覆盖三个区间分组，身份标签只用于统计。两组人员不同，结果只能用于探索。</p>'
    body += table(['方案','注册含三个区间','注册缺少区间'],matched)
    save_json(OUT/'subgroups.json',dict(masked=diagnostics,turned_by_gallery_coverage=matched))
    body += """</section><section>确认集只含 20 个外人身份，每条件最多 300 张外人照片。相同身份的错误可能重复出现。零次误接纳也无法证明总体 FAR 低于 0.1%。本轮沿用冻结模型，未验证真实口罩、多角度受控采集或部署延迟。</section>"""
    page(OUT/'report.html','多模板、身份分差与朝向匹配',body)
