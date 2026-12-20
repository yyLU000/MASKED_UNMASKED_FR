"""Readable operating-point confirmation and existing real-mask error diagnostics."""
import json
from html import escape
import numpy as np
from PIL import Image,ImageDraw

from mufr.adaptation.report import page,table
from mufr.arcface import align_rgb
from mufr.frozen_data import ROOT,save_json
from run_detection_adaptation import key


def mfr2_diagnostics(directory,threshold):
    prior=json.loads((ROOT/'results/detection_adaptation/config.json').read_text())
    cache=ROOT/'results/detection_adaptation/cache'/prior['feature_signature']
    jobs=[j for j in json.loads((ROOT/'results/generalization_inputs/index.json').read_text()) if j['dataset']=='mfr2']
    features={j['job_id']:json.loads((cache/(key(j['job_id'])+'.json')).read_text())['N2'] for j in jobs}
    gallery=[j for j in jobs if j['role']=='gallery' and features[j['job_id']]['status']=='ok']
    matrix=np.asarray([features[j['job_id']]['embedding'] for j in gallery])
    rejected=json.loads((ROOT/'results/detection_adaptation/remaining_rejections.json').read_text())
    canvas=Image.new('RGB',(940,len(rejected)*220),'white');draw=ImageDraw.Draw(canvas);records=[]
    for i,prediction in enumerate(rejected):
        job=next(j for j in jobs if j['job_id']==prediction['job_id']);f=features[job['job_id']]
        scores=matrix@np.asarray(f['embedding']);genuine=[k for k,g in enumerate(gallery) if g['identity']==job['identity']]
        other=[k for k,g in enumerate(gallery) if g['identity']!=job['identity']]
        best=int(np.argmax(scores));own=max(genuine,key=lambda k:scores[k])
        record={'job_id':job['job_id'],'identity':job['identity'],'nearest_identity':gallery[best]['identity'],
                'genuine_score':float(scores[own]),'highest_other_employee_score':float(max(scores[other])),
                'rank1_correct':gallery[best]['identity']==job['identity'],
                'old_threshold':prediction['threshold_score'],'new_development_threshold':threshold,
                'would_accept_with_new_threshold_one_shot':bool(scores[best]>=threshold),
                'note':'One-shot diagnostic only; the chosen ten-shot configuration cannot be reproduced on this fixed MFR2 gallery.'}
        records.append(record);y=i*220
        draw.text((8,y+4),job['identity'],fill='black')
        for col,(item,label) in enumerate([(gallery[own],'unmasked enrollment'),(job,'masked probe'),(job,'aligned probe 112px')]):
            im=Image.open(ROOT/item['input_path']).convert('RGB')
            if col==2:im=Image.fromarray(align_rgb(np.asarray(im),f['landmarks'])[0])
            im.thumbnail((170,170));canvas.paste(im,(8+col*190,y+40));draw.text((8+col*190,y+22),label,fill='black')
        x=585
        for n,line in enumerate([f"Genuine cosine: {record['genuine_score']:.3f}",
                                 f"Other employee max: {record['highest_other_employee_score']:.3f}",
                                 f"Rank-1 correct: {record['rank1_correct']}",
                                 'Status: processed but rejected',
                                 'Cause requires manual alignment review']):draw.text((x,y+48+n*22),line,fill='black')
    canvas.save(directory/'mfr2_rejections.png');save_json(directory/'mfr2_diagnostics.json',records)
    return records


def fresh_errors(directory,predictions,jobs,features,shots):
    errors=[p for p in predictions if p['setting']=='calibrated' and p['accepted'] and
            (not p['employee'] or p['nearest_identity']!=p['identity'])]
    save_json(directory/'confirmation_errors.json',errors)
    if not errors:return errors
    canvas=Image.new('RGB',(940,len(errors)*220),'white');draw=ImageDraw.Draw(canvas)
    for i,p in enumerate(errors):
        job=next(j for j in jobs if j['job_id']==p['job_id']);f=features[job['job_id']]['N2']
        gallery=[j for j in jobs if j['role']=='gallery' and j['view']==('raw' if p['condition']=='raw' else 'tight')
                 and j['gallery_order']<shots and j['identity']==p['nearest_identity'] and features[j['job_id']]['N2']['status']=='ok']
        match=max(gallery,key=lambda j:np.asarray(features[j['job_id']]['N2']['embedding'])@np.asarray(f['embedding']))
        y=i*220;draw.text((8,y+3),p['identity']+' -> '+p['nearest_identity'],fill='black')
        for c,(item,label) in enumerate([(match,'matched enrollment'),(job,'probe'),(job,'aligned probe 112px')]):
            im=Image.open(ROOT/item['input_path']).convert('RGB')
            if c==2:im=Image.fromarray(align_rgb(np.asarray(im),f['landmarks'])[0])
            im.thumbnail((170,170));canvas.paste(im,(8+c*190,y+40));draw.text((8+c*190,y+23),label,fill='black')
        for n,line in enumerate(['Wrong employee identity' if p['employee'] else 'Outsider falsely accepted',
                                 'Condition: '+p['condition'],f"Cosine: {p['score']:.3f}",
                                 'Keep labels and errors in denominators',
                                 'Do not retune on this confirmation set']):draw.text((585,y+48+n*22),line,fill='black')
    canvas.save(directory/'confirmation_errors.png')
    return errors


def report(directory,config,metrics,predictions,jobs,features):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen=config['lock']['selected'];target=config['protocol']['target_successful_outsider_far']
    fresh=[r for r in metrics if r['setting']=='calibrated']
    passed=all(r['successful_outsider_far'] is not None and r['successful_outsider_far']<=target for r in fresh)
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained');x=np.arange(3)
    for name,offset,color in [('original',-.18,'#64748b'),('calibrated',.18,'#157c94')]:
        group=[r for r in metrics if r['setting']==name]
        for ax,field in zip(axes,['correct_identity_accept_rate','successful_outsider_far']):
            ax.bar(x+offset,[r[field]*100 for r in group],.35,label=name,color=color)
    for ax,title in zip(axes,['Correct employee acceptance (%)','Successfully processed outsider FAR (%)']):
        ax.set(xticks=x,xticklabels=config['protocol']['conditions'],ylabel=title);ax.grid(axis='y',alpha=.2);ax.legend()
    axes[1].axhline(target*100,linestyle='--',color='#c35b28',label='development target');axes[1].legend()
    fig.savefig(directory/'confirmation.png',dpi=160);plt.close(fig)
    devrows=[]
    for c in config['lock']['candidates']:
        m=c['metrics'];devrows.append([c['shots'],f"{c['threshold']:.6f}",*[f"{m[v]['correct_identity_accept_rate']:.1%}" for v in ['raw','tight','masked']],f"{max(r['successful_outsider_far'] for r in m.values()):.2%}"])
    rows=[]
    for r in metrics:
        ci=r['successful_outsider_far_wilson95']
        rows.append([r['setting'],r['condition'],r['shots'],r['gallery']['successful_templates'],
                     f"{r['coverage']:.1%}",f"{r['correct_accepts']}/{r['employee_probes']} ({r['correct_identity_accept_rate']:.1%})",
                     r['wrong_employee_accepts'],
                     f"{r['false_accepts']}/{r['outsider_probes']} ({r['outsider_false_accept_rate']:.2%})",
                     f"{r['false_accepts']}/{r['successful_outsiders']} ({r['successful_outsider_far']:.2%})",
                     f"[{ci[0]:.2%}, {ci[1]:.2%}]"])
    diagnostics=mfr2_diagnostics(directory,chosen['threshold']);rank1=sum(d['rank1_correct'] for d in diagnostics)
    errors=fresh_errors(directory,predictions,jobs,features,chosen['shots'])
    intervals=json.loads((directory/'intervals.json').read_text())
    delta=intervals['calibrated-minus-original:masked']['correct_identity_accept_rate']
    body=f"<section><p>锁定配置：每人 <b>{chosen['shots']} 张无口罩注册图</b>，余弦相似度 ≥ <b>{chosen['threshold']:.6f}</b>。检测器与 ArcFace 保持冻结。</p>"
    body+=f"<p>新确认集三个条件的成功外人经验 FAR≤1%：<b>{'全部达到' if passed else '未全部达到'}</b>。配置没有根据确认结果修改。</p>"
    tight=next(r for r in fresh if r['condition']=='tight');masked=next(r for r in fresh if r['condition']=='masked')
    old_tight=next(r for r in metrics if r['setting']=='original' and r['condition']=='tight')
    old_masked=next(r for r in metrics if r['setting']=='original' and r['condition']=='masked')
    body+=f"<p>紧裁剪成功外人 FAR：{old_tight['successful_outsider_far']:.2%} → {tight['successful_outsider_far']:.2%}；口罩正确身份接受率：{old_masked['correct_identity_accept_rate']:.1%} → {masked['correct_identity_accept_rate']:.1%}。应同时看风险下降与正确接受损失。</p>"
    body+='<p><a href="../../docs/Joint_Calibration_Plan.html">预先计划</a> · <a href="operating_point.json">配置锁定记录</a> · <a href="predictions.csv">全部决策</a> · <a href="verification.json">审计</a></p></section>'
    body+='<section><h2>开发集选型</h2><p>上一轮已观察的 50 个 CelebA 身份明确转为开发用途。每个注册数量选取同时满足三条件成功外人经验 FAR≤1% 的最低阈值；然后优先最大化口罩正确身份接受率。'
    body+='阈值对分数并列做严格处理，探测失败仍留在端到端分母。</p>'
    body+=table(['注册图/人','阈值','原图正确接受','紧裁剪正确接受','口罩正确接受','最高成功外人 FAR'],devrows)+'</section>'
    body+='<section><h2>新身份确认</h2><p>另外 50 个未参与此前 CelebA 实验的保留身份，30 员工、20 外人，共 750 张源图。每条件 150 次员工和 300 次外人探测。'
    body+='raw 为原图；tight 为合成紧裁剪；masked 为合成医用口罩紧裁剪。此处是新身份的合成条件确认，不是新真实口罩盲测。</p>'
    body+='<p>original：10 张旧阈值；shot_only：所选数量旧阈值；calibrated：所选数量新阈值。若所选数量为 10，前两项相同，用于显示本轮收益来自阈值变化。</p>'
    body+=table(['设置','条件','注册数/人','成功模板','覆盖率','正确身份接受','员工误认数','全部外人 FAR','成功外人 FAR','Wilson 95%'],rows)
    body+='<img src="confirmation.png" alt="新身份上的正确接受和误接纳比较"></section>'
    body+='<section><h2>如何判断是否改善</h2><p>本轮经验目标的验收以各条件成功外人 FAR 为准，不能用失败造成的拒绝来稀释误接纳。'
    body+='开发集满足约束属于校准结果；只有新确认结果才检验这次选择能否迁移。</p>'
    body+=f'<p>新确认集口罩正确身份接受率相对原设置的配对身份 bootstrap 95% 差值区间：[{delta[0]:+.1%}, {delta[1]:+.1%}]。'
    body+='完整区间见 <a href="intervals.json">intervals.json</a>，以当前图库为条件；Wilson 区间只是描述性二项区间，不能消除同一身份多张照片的相关性。</p>'
    body+='<p>有限样本的经验 FAR≤1% 不能证明总体 FAR≤1%，即使零误接纳也需要报告区间。模型预训练身份重叠未知，合成遮挡有域偏差，部署设备延迟尚未验证。</p>'
    body+=('<p>下一步：冻结本配置，增加身份更多、来源独立的真实口罩数据，按事先固定的 FAR 与正确接受目标验收。</p>' if passed else '<p>下一步：本轮尚未通过全部经验 FAR 约束，保留失败结果。应扩充开发身份与真实口罩条件、采用更稳健的风险校准，再另设新确认数据；不能在本确认集反复调阈值并将它继续称作独立测试。</p>')
    body+='</section>'
    if errors:
        outside=[p for p in errors if not p['employee']]
        body+='<section><h2>确认集剩余误接纳与误认</h2>'
        body+=f'<p>校准后剩余 {len(outside)} 次外人误接纳，涉及 {len({p["identity"] for p in outside})} 个外人身份；另有 {sum(p["employee"] for p in errors)} 次员工身份误认。'
        body+='同一身份的多次错误不能当作彼此独立的风险证据。以下展示对应的最高分注册图与探测图，保持原标签计错；不能仅凭视觉相似就改标签或删除样本。</p>'
        body+='<img src="confirmation_errors.png" alt="确认集剩余误接纳及员工误认"><p><a href="confirmation_errors.json">错误明细</a></p></section>'
    body+='<section><h2>MFR2 五次拒绝的检查</h2>'
    body+=f'<p>5 次中有 {rank1} 次最近邻身份正确。图中列出真身份与其他已注册员工的最高相似度，用于诊断，未用于选择阈值。'
    body+='这里只具备每人 1 张注册图，不能验证本轮选出的多图完整配置。提高阈值也不是解决这些拒绝的方法。</p>'
    body+='<p>低分数本身不能证明原因是口罩或对齐。应结合低分辨率、侧脸、遮挡与预测点做人工核查；图中对齐结果不含人工关键点真值。</p>'
    body+='<img src="mfr2_rejections.png" alt="五次员工拒绝的注册图、探测图、对齐结果"><p><a href="mfr2_diagnostics.json">逐样本相似度诊断</a></p></section>'
    body+='<section><h2>复现边界</h2><p>源图、生成图、权重、代码、开发分数与锁定配置均记录 SHA256；失败不替换，探测图不参与注册。'
    body+='配置见 <a href="config.json">config.json</a>。本轮只校准阈值和注册数量，没有训练权重。</p></section>'
    page(directory/'report.html','注册数量与阈值：联合校准及新身份确认',body)
