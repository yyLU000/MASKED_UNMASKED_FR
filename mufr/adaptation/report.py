from html import escape
import json
from pathlib import Path

from PIL import Image,ImageDraw
import numpy as np

from mufr.frozen_data import ROOT,save_json


def development_preview(directory,jobs):
    directory.mkdir(parents=True,exist_ok=True)
    identities=list(dict.fromkeys(j['identity'] for j in jobs if j['split']=='tuning'))
    for page in range(4):
        canvas=Image.new('RGB',(1000,5*220),'white');draw=ImageDraw.Draw(canvas)
        for row,identity in enumerate(identities[page*5:(page+1)*5]):
            source=next(j['source_id'] for j in jobs if j['identity']==identity)
            for column,view in enumerate(('raw','tight','masked','decoy')):
                job=next(j for j in jobs if j['source_id']==source and j['view']==view)
                x=column*250;y=row*220
                draw.text((x+4,y+3),identity+' / '+view,fill='black')
                if job['input_path']:
                    image=Image.open(ROOT/job['input_path']).convert('RGB')
                    if job['target_xyxy']:
                        pen=ImageDraw.Draw(image);pen.rectangle(job['target_xyxy'],outline='green',width=2)
                    image.thumbnail((235,190));canvas.paste(image,(x+4,y+25))
                else:draw.text((x+4,y+35),'generation_failed',fill='red')
        canvas.save(directory/f'development_{page+1}.png')


STYLE='''body{font:16px/1.65 system-ui,sans-serif;color:#173042;background:#f3f6f8;margin:0}main{max-width:1160px;margin:auto;padding:36px}h1,h2{line-height:1.3}section{background:white;padding:24px;margin:24px 0;border-radius:12px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #d8e1e8;text-align:left;white-space:nowrap}th{background:#eaf1f5}img{max-width:100%;height:auto}a{color:#075f9a}.note{color:#526673}code{overflow-wrap:anywhere}'''


def page(path,title,body):
    path.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+escape(title)+'</title><style>'+STYLE+'</style><main><h1>'+escape(title)+'</h1>'+body+'</main></html>')


def table(headers,rows):
    return '<table><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'


def detection_sheet(path,jobs,results,profiles):
    canvas=Image.new('RGB',(len(profiles)*260,len(jobs)*220),'white');draw=ImageDraw.Draw(canvas)
    for row,job in enumerate(jobs):
        for col,profile in enumerate(profiles):
            result=results[job['job_id']][profile];x=col*260;y=row*220
            draw.text((x+4,y+2),profile+' / '+result['status'],fill='black')
            draw.text((x+4,y+18),job['identity']+' / '+job['view'],fill='black')
            if job['input_path']:
                im=Image.open(ROOT/job['input_path']).convert('RGB');pen=ImageDraw.Draw(im)
                if job.get('target_xyxy'):pen.rectangle(job['target_xyxy'],outline='green',width=2)
                if result['box']:
                    t,r,b,l=result['box'];pen.rectangle((l,t,r,b),outline='red',width=2)
                points=result.get('points',result.get('landmarks'))
                for px,py in points or []:pen.ellipse((px-1,py-1,px+1,py+1),fill='cyan')
                im.thumbnail((245,175));canvas.paste(im,(x+4,y+40))
    canvas.save(path)


def tuning_report(directory,jobs,results,selection):
    rows=[]
    for profile,record in selection['metrics'].items():
        views=record['by_view']
        rows.append([profile,*[f"{views[v]['target_success']:.1%}" for v in ('raw','tight','masked','decoy')],
                     f"{record['selection_macro_success']:.1%}",record['selection_wrong_targets']])
    # Audit improvements, wrong targets and unchanged cases; deterministic source order.
    chosen=selection['selected_profile'];examples=[]
    for j in jobs:
        if j['view']=='raw':continue
        a,b=results[j['job_id']]['legacy640'],results[j['job_id']][chosen]
        if a['status']!=b['status'] and len(examples)<12:examples.append(j)
    examples.extend(j for j in jobs if j['view']=='masked' and j not in examples)
    figures=''
    for index in range(3):
        name=f'tuning_examples_{index+1}.png'
        detection_sheet(directory/name,examples[index*6:(index+1)*6],results,['legacy640',chosen])
        figures+=f'<img src="{name}" alt="检测方案对比样例">'
    page(directory/'tuning.html','紧裁剪检测：开发集选择',
         '<section><p>使用 20 个未用于之前实验的 CelebA 身份、60 张原图，生成原图／紧裁剪／合成医用口罩／小脸干扰四种视图。'
         '按预先保存的规则，只用目标框几何效果选择方案；未使用识别分数、确认集或 MFR2。</p>'
         '<p>参考框来自 HOG 与已知仿射变换，属于伪标注。目标成功定义为检测成功且 IoU ≥ 0.3；生成失败保留在分母。'
         '这不是人工标注检测精度。</p>'+table(['方案','原图','紧裁剪','口罩','干扰','后三项平均','错误目标数'],rows)+
         f'<p>锁定方案：<b>{escape(chosen)}</b>。选择记录：<a href="selection.json">selection.json</a>。</p></section>'
         '<section><h2>几何核查</h2><p>绿色：伪参考框；红色：检测框；青色：预测五点。示例按状态变化优先，不能代替完整统计。</p>'+figures+'</section>')


def final_report(directory,config,metrics,predictions,jobs,features):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for view,color in [('raw','#64748b'),('tight','#147d92'),('masked','#c26a24')]:
        for method,style in [('N1','--'),('N2','-')]:
            group=[r for r in metrics if r['view']==view and r['method']==method]
            for ax,field in zip(axes,('correct_identity_accept_rate','outsider_false_accept_rate')):
                ax.plot([r['shots'] for r in group],[r[field]*100 for r in group],style,marker='o',color=color,label=method+' / '+view)
    for ax,title in zip(axes,('Correct employee acceptance (%)','Outsider false acceptance (%)')):
        ax.set(xlabel='Planned unmasked enrollment images / identity',ylabel=title,xticks=[1,3,5,10]);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=2);fig.savefig(directory/'enrollment.png',dpi=160);plt.close(fig)
    rows=[]
    for r in metrics:
        rows.append([r['dataset'],r['method'],r['view'],r['shots'],r['gallery']['successful_templates'],
                     len(r['gallery']['templates_per_identity'])-len(r['gallery']['unenrolled_identities']),
                     f"{r['coverage']:.1%}",f"{r['correct_identity_accept_rate']:.1%}",
                     f"{r['outsider_false_accept_rate']:.2%}",
                     '-' if r['successful_outsider_far'] is None else f"{r['successful_outsider_far']:.2%}"])
    real=[r for r in metrics if r['dataset']=='mfr2_regression'];diagnostics={}
    for r in real:
        group=[p for p in predictions if p['condition']=='real' and p['method']==r['method'] and p['employee']]
        missing=set(r['gallery']['unenrolled_identities'])
        diagnostics[r['method']]={'employee_processing_failed':sum(p['status']!='ok' for p in group),
              'processed_without_own_enrollment':sum(p['status']=='ok' and p['identity'] in missing for p in group),
              'processed_employee_rejected':sum(p['status']=='ok' and not p['accepted'] for p in group),
              'accepted_wrong_identity':sum(p['accepted'] and p['nearest_identity']!=p['identity'] for p in group),
              'correctly_accepted':sum(p['accepted'] and p['nearest_identity']==p['identity'] for p in group),
              'status_counts':r['status_counts']}
    save_json(directory/'error_analysis.json',diagnostics)
    real_jobs=[j for j in jobs if j['split']=='regression'];examples=[]
    known=next(j for j in real_jobs if 'FloydMayweather_0002' in j['job_id'])
    examples.append(known)
    rejected=[p for p in predictions if p['condition']=='real' and p['method']=='N2' and p['employee'] and not p['accepted']]
    save_json(directory/'remaining_rejections.json',rejected)
    for p in rejected:
        j=next(j for j in real_jobs if j['job_id']==p['job_id'])
        if j['job_id']!=known['job_id']:examples.append({**j,'view':f"N2 reject {p['score']:.3f}" if p['score'] is not None else p['status']})
    included={j['job_id'] for j in examples}
    examples.extend(j for j in real_jobs if j['job_id'] not in included and features[j['job_id']]['N1']['status']!='ok' and features[j['job_id']]['N2']['status']=='ok')
    for i in range(2):detection_sheet(directory/f'real_examples_{i+1}.png',examples[i*6:(i+1)*6],features,['N1','N2'])
    intervals=json.loads((directory/'intervals.json').read_text())
    delta=intervals['N2-minus-N1:real:1']['correct_identity_accept_rate']
    body='<section><p>先计划、后执行：保持 ArcFace 权重和余弦阈值不变，只改进明确标注为 face_crop 的检测流程，并比较固定前 1／3／5／10 张无口罩注册图。'
    body+=f"N1 为原始 SCRFD 640；N2 为开发集锁定的 <b>{escape(config['selection']['selected_profile'])}</b>。完整图像仍走原流程。</p>"
    body+='<p><a href="../../docs/Detection_Adaptation_Plan.html">预先计划</a> · <a href="tuning.html">开发集方案选择</a> · <a href="comparison.csv">结果 CSV</a> · <a href="intervals.json">区间估计</a></p></section>'
    body+='<section><h2>MFR2 主要结果</h2>'+table(['方案','成功注册 / 30','成功处理 / 157','正确身份接受 / 92','误接纳 / 65'],
          [[r['method'],r['gallery']['successful_templates'],round(r['coverage']*157),round(r['correct_identity_accept_rate']*92),round(r['outsider_false_accept_rate']*65)] for r in real])+'</section>'
    body+='<section><h2>确认集与真实口罩回归</h2><p>确认集：另外 50 个身份，30 名员工、20 名外人；150 次员工探测、300 次外人探测／条件。'
    body+='紧裁剪及口罩探测用紧裁剪的无口罩图注册。注册顺序固定，失败不补图。MFR2 沿用 30 张注册图、92 次员工和 65 次外人探测。</p>'
    body+=table(['数据','方案','视图','计划注册数/人','成功模板','注册身份','覆盖率','正确身份接受率','外人误接纳率','成功外人 FAR'],rows)+'</section>'
    body+='<section><h2>注册数量的收益与代价</h2><p>同一批探测图、同一个识别阈值；实线 N2，虚线 N1。图中失败仍留在分母。</p><img src="enrollment.png" alt="注册图数量与正确接受和误接纳的关系"></section>'
    masked=[r for r in metrics if r['method']=='N2' and r['view']=='masked']
    first,last=masked[0],masked[-1]
    body+='<section><h2>本轮结论与未解决问题</h2>'
    body+=f"<p>检测适配恢复了真实集的注册和处理能力，但原阈值不能自动沿用到部署。确认集戴口罩探测从每人 {first['shots']} 张注册图增加至 {last['shots']} 张时，正确身份接受率从 {first['correct_identity_accept_rate']:.1%} 增至 {last['correct_identity_accept_rate']:.1%}，外人误接纳率同时从 {first['outsider_false_accept_rate']:.2%} 增至 {last['outsider_false_accept_rate']:.2%}。"
    body+='因此不能把“更多注册图”直接判为更好的部署策略。下一轮需在开发集共同校准注册策略与阈值，并用独立测试集确认 FAR。</p>'
    body+='<p>多尺度方案每张裁剪图需要三次检测前向，增加计算量；尚未测量部署设备的延迟。候选过滤依赖已知紧裁剪输入，不能推广为一般多人人脸选择策略。</p></section>'
    body+='<section><p>确认集的紧裁剪是人为构造的受控压力条件。N1 在该条件下没有成功注册，因而全部拒绝，0% FAR 没有安全性意义。'
    body+='CelebA 原图条件两方案结果相同；不能将裁剪压力条件的失败解读为原图性能下降。</p></section>'
    body+='<section><h2>应如何理解结果</h2><p>覆盖率和正确接受率均包含失败样本。零误接纳不等于证明安全，特别是只有 65 次外人探测的 MFR2。'
    body+='增加模板会增加取最大相似度的比较次数，固定阈值下可能同时提高正确接受和误接纳。不要仅按正确率选择注册数量。</p>'
    body+=f'<p>MFR2 正确接受率差值的身份分层配对 bootstrap 95% 区间：[{delta[0]:+.1%}, {delta[1]:+.1%}]。'
    body+='区间以当前固定图库为条件，不包含重新抽图库的不确定性。</p>'
    body+='<p>MFR2 已被分析过，本轮是回归检查，不能称为全新盲测。确认集使用一种合成医用口罩，不能代表所有真实遮挡；'
    body+='模型预训练与测试身份重叠情况未知。伪标注与合成裁剪也有偏差，需要新真实数据及人工目标标注继续验证。</p></section>'
    body+='<section><h2>失败归因与下一步</h2><pre>'+escape(json.dumps(diagnostics,ensure_ascii=False,indent=2))+'</pre>'
    # Keep the follow-up explicit without making a training claim from a small regression set.
    body+='<p>下一步：独立真实口罩数据与人工目标／关键点标注；按既定 FAR 在开发集校准部署阈值和注册数量，再用新的封存测试集验收。'
    body+='MFR2 仍有 5 次员工探测在处理成功后被拒绝，应结合注册图和预测关键点检查低相似度原因，再决定是否需要口罩增广微调。'
    body+='<a href="remaining_rejections.json">剩余拒绝明细</a>。</p></section>'
    body+='<section><h2>真实样例</h2><p>第一行包含之前误选背景小脸的样本。红框和青色点仅为模型输出，没有人工真值；'
    body+='第一张图后五行是仍被拒绝的员工探测，reject 后为余弦分数；检测 ok 不代表身份通过。第二张图展示处理改善，完整结果见 CSV。</p><img src="real_examples_1.png"><img src="real_examples_2.png"></section>'
    body+='<section><h2>可追溯性</h2><p>固定阈值：<code>'+str(config['protocol']['fixed_cosine_threshold'])+'</code>。'
    body+='参数选择与推理配置：<a href="config.json">config.json</a>；自动核查：<a href="verification.json">verification.json</a>。</p></section>'
    page(directory/'report.html','紧裁剪检测与注册策略改进',body)
