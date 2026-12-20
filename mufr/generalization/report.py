"""Read-only plots and contact sheets for the frozen generalization experiment."""
from html import escape
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mufr.frozen_data import ROOT, save_json


def mask_preview(path, jobs):
    originals = [j for j in jobs if j['condition'] == 'unmasked' and j['role'] == 'probe']
    canvas = Image.new('RGB', (1000, max(1, len(originals)) * 240), 'white')
    draw = ImageDraw.Draw(canvas)
    lookup = {(j['source_id'], j['condition']): j for j in jobs}
    for row, original in enumerate(originals):
        y = row * 240
        draw.text((5, y + 3), original['source_id'], fill='black')
        for col, style in enumerate(('unmasked', 'polygon', 'surgical', 'n95', 'cloth')):
            job = lookup.get((original['source_id'], style))
            x = col * 200
            draw.text((x + 5, y + 22), style, fill='black')
            if job is None or not job['input_path']:
                draw.text((x + 5, y + 50), 'generation_failed', fill='red')
                continue
            image = Image.open(ROOT / job['input_path']).convert('RGB')
            image.thumbnail((190, 190))
            canvas.paste(image, (x + 5, y + 40))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def build_report(output, inputs, config, summaries, intervals, predictions, jobs, features):
    import csv
    import shutil
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mufr.arcface import align_rgb
    pooled = [s for s in summaries if s['episode'] == 'pooled']
    plots = output / 'plots'
    plots.mkdir(exist_ok=True)
    shutil.copyfile(inputs / 'mask_preview.png', output / 'mask_preview.png')
    conditions = config['protocol']['conditions']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, title in zip(axes,
            ('coverage', 'correct_identity_accept_rate', 'outsider_false_accept_rate'),
            ('Processing coverage', 'Correct identity accepted', 'Outsider accepted')):
        for method, colour in (('N1', 'tab:blue'), ('R0', 'tab:orange')):
            values = [next(s[metric] for s in pooled if s['dataset'] == 'celeba_holdout'
                           and s['method'] == method and s['condition'] == c) * 100 for c in conditions]
            ax.plot(conditions, values, 'o-', color=colour, label=method)
        ax.set_title(title); ax.tick_params(axis='x', rotation=30); ax.set_ylabel('Percent')
        ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(plots / 'heldout_conditions.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, dataset, condition in ((axes[0], 'celeba_holdout', 'n95'), (axes[1], 'mfr2', 'real_mask')):
        group = [r for r in predictions if r['method'] == 'N1' and r['dataset'] == dataset
                 and r['condition'] == condition and r['status'] == 'ok']
        for employee, label in ((True, 'Employee'), (False, 'Outsider')):
            values = [r['score'] for r in group if r['employee'] == employee]
            ax.hist(values, bins=20, alpha=.55, label=label)
        ax.axvline(config['thresholds']['N1'], color='black', linestyle='--', label='Frozen threshold')
        ax.set(title=dataset + ' / ' + condition, xlabel='Best-gallery cosine similarity', ylabel='Successful probes')
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(plots / 'score_distributions.png', dpi=160); plt.close(fig)

    def pct(value):
        return f'{value * 100:.1f}%' if value is not None else 'N/A'
    def interval(value):
        return f'[{value[0]*100:.1f}, {value[1]*100:.1f}]%' if value is not None else 'N/A'
    def row_html(record):
        key = record['dataset'] + ':' + record['method'] + ':' + record['condition']
        return '<tr><td>' + record['dataset'] + '</td><td>' + record['method'] + '</td><td>' + record['condition'] + '</td>' + ''.join(
            '<td>' + pct(record[m]) + '<br><small>' + interval(intervals[key][m]) + '</small></td>'
            for m in ('coverage', 'correct_identity_accept_rate', 'outsider_false_accept_rate', 'successful_outsider_far')) + \
            '<td>' + str(record['generation_failed_probes']) + '</td></tr>'
    table = ''.join(row_html(s) for s in pooled)
    episode_rows = ''.join('<tr>' + ''.join('<td>' + escape(str(s[k])) + '</td>' if k in ('episode','condition')
        else '<td>' + pct(s[k]) + '</td>' for k in ('episode','condition','coverage','correct_identity_accept_rate',
                                                   'outsider_false_accept_rate')) + '</tr>'
        for s in summaries if s['dataset']=='celeba_holdout' and s['method']=='N1' and s['episode']!='pooled')
    audit = config['selection']
    real_jobs = [j for j in jobs if j['dataset'] == 'mfr2' and j['role'] == 'probe']
    staff_count = sum(j['employee'] for j in real_jobs)
    outside_count = len(real_jobs) - staff_count
    errors = [r for r in predictions if r['status']!='ok' or r['accepted'] != r['employee']
              or (r['employee'] and r['accepted'] and r['nearest_identity'] != r['identity'])]
    with (output/'failure_cases.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(errors)
    examples = [r for r in errors if r['dataset']=='mfr2' and r['method']=='N1'][:12]
    if examples:
        canvas = Image.new('RGB',(800,len(examples)*180),'white');draw=ImageDraw.Draw(canvas)
        lookup={j['job_id']:j for j in jobs}
        for i,record in enumerate(examples):
            job=lookup[record['job_id']]; y=i*180
            rgb=np.asarray(Image.open(ROOT/job['input_path']).convert('RGB'))
            feature=features[record['job_id']]['N1']
            image=Image.fromarray(rgb)
            if feature['box'] is not None:
                overlay=ImageDraw.Draw(image)
                top,right,bottom,left=feature['box']
                overlay.rectangle((left,top,right,bottom),outline='red',width=2)
                for x,yy in feature['landmarks']:
                    overlay.ellipse((x-1,yy-1,x+1,yy+1),fill='yellow')
            image.thumbnail((160,150));canvas.paste(image,(5,y+24))
            if feature['status']=='ok':
                crop=Image.fromarray(align_rgb(rgb,feature['landmarks'])[0]);canvas.paste(crop,(180,y+35))
            draw.text((5,y+3),record['source_id'],fill='black')
            lines=[record['status'],'employee='+str(record['employee']),'accepted='+str(record['accepted']),
                   'score='+str(record['score']),'match='+str(record['nearest_identity'])]
            draw.multiline_text((320,y+30),'\n'.join(lines),fill='black',spacing=8)
        canvas.save(output/'real_mask_failures.png')
    failures_image='<img src="real_mask_failures.png">' if examples else '<p>本次N1真实口罩没有记录到失败；这不意味着总体风险为零。</p>'
    diagnostic_rows = []
    partitions = {}
    for method in ('N1', 'R0'):
        gallery = [j for j in jobs if j['dataset']=='mfr2' and j['role']=='gallery']
        enrolled = {j['identity'] for j in gallery if features[j['job_id']][method]['status']=='ok'}
        employee_probes = [r for r in predictions if r['dataset']=='mfr2' and r['method']==method and r['employee']]
        partition = {key: 0 for key in ('processing_failed','no_own_enrollment','threshold_rejected','wrong_identity','correct')}
        for record in employee_probes:
            if record['status']!='ok': key='processing_failed'
            elif record['identity'] not in enrolled: key='no_own_enrollment'
            elif not record['accepted']: key='threshold_rejected'
            elif record['nearest_identity']!=record['identity']: key='wrong_identity'
            else: key='correct'
            partition[key] += 1
        assert sum(partition.values())==len(employee_probes)
        partitions[method]={'successful_enrollment_identities':len(enrolled),'employee_probe_partition':partition}
        diagnostic_rows.append('<tr><td>'+method+'</td><td>'+str(len(enrolled))+'/30</td>'+''.join('<td>'+str(partition[k])+'</td>' for k in partition)+'</tr>')
    save_json(output/'real_mask_diagnostics.json',partitions)
    gallery_jobs=[j for j in jobs if j['dataset']=='mfr2' and j['role']=='gallery']
    sheet=Image.new('RGB',(1000,6*210),'white');pen=ImageDraw.Draw(sheet)
    for index,job in enumerate(gallery_jobs):
        x=(index%5)*200;y=(index//5)*210
        image=Image.open(ROOT/job['input_path']).convert('RGB');image.thumbnail((160,160));sheet.paste(image,(x+5,y+40))
        pen.text((x+5,y+2),job['identity'].split(':')[-1],fill='black')
        text='N1: '+features[job['job_id']]['N1']['status']+' / R0: '+features[job['job_id']]['R0']['status']
        pen.text((x+5,y+20),text,fill='black')
    sheet.save(output/'real_enrollment.png')
    diagnostics_table=''.join(diagnostic_rows)
    native_real=next(s for s in pooled if s['dataset']=='mfr2' and s['method']=='N1')
    native_polygon=next(s for s in pooled if s['dataset']=='celeba_holdout' and s['method']=='N1' and s['condition']=='polygon')
    native_n95=next(s for s in pooled if s['dataset']=='celeba_holdout' and s['method']=='N1' and s['condition']=='n95')
    document=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>独立身份与真实口罩泛化评估</title><style>
body{{font:15px/1.75 -apple-system,"PingFang SC",sans-serif;max-width:1200px;margin:36px auto;padding:0 22px;color:#182430}}h1,h2{{color:black}}h2{{margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{border:1px solid #d9d9d9;padding:9px}}th{{background:#e7eff5}}tr:nth-child(even){{background:#f7f9fb}}img{{max-width:100%;height:auto}}code{{word-break:break-all}}small{{color:#52616d}}details{{margin:14px 0}}a{{color:#215d8b}}
</style><h1>独立身份与真实口罩泛化评估</h1><p>2026年12月7日 · 预先固定协议和身份 · 全程不训练、不重新校准阈值</p>
<p>主流程N1为SCRFD原生五点＋冻结ArcFace；余弦阈值为{config['thresholds']['N1']}。R0为原HOG＋dlib五点，对应距离阈值{-config['thresholds']['R0']}。这两个阈值来自既有验证实验，不由本轮测试标签选择。</p>
<p><strong>本轮观察：</strong>新CelebA身份上，N1在原多边形口罩条件的正确身份接受率为{pct(native_polygon['correct_identity_accept_rate'])}，N95模板条件为{pct(native_n95['correct_identity_accept_rate'])}；真实口罩MFR2上为{pct(native_real['correct_identity_accept_rate'])}，外部误接受率为{pct(native_real['outsider_false_accept_rate'])}。不同数据集注册库规模及人物组成不同，不能把这些数字直接解释为口罩样式的因果差异。</p>
<h2>一 数据与输入审计</h2><p>新CelebA测试包含250个身份，与原保留的全部500个验证身份无交集；组成五个身份互不重叠的测试组。每组30员工、20外部人员，每员工10张无口罩注册图及5张探测图，每外部人员15张探测图。合计1,500张注册图和2,250张探测原图；每张探测图有五种条件。未来训练应排除原验证与新测试的共750个身份。</p>
<p>MFR2审计得到{audit['mfr2_all_identities']}个身份、{audit['mfr2_all_images']}张图。按口罩标注和固定随机顺序选择30员工、20外部人员；每员工仅1张无口罩注册图，真实探测图为员工{staff_count}张、外部人员{outside_count}张。另3个身份未使用。该注册库只有30张计划模板，与CelebA的300张不同。本轮按门禁注册与探测方式评估，没有采用原始848对验证协议，不能与论文的成对验证准确率直接比较。</p>
<p>身份选择依据标注及文件可用性，不依赖检测或识别分数。所有探测图保留，包括生成失败、漏检、多脸及注册失败；员工没有成功注册模板时，仍在原分母中，按实际剩余注册库匹配，不使用真实身份标签改变预测。</p>
<h2>二 固定条件下的主结果</h2><p>单元格为点估计及按测试组和身份角色分层的身份bootstrap 95%区间。注册库、阈值和测试组固定；区间不包含阈值估计不确定性。全成功或零错误时经验bootstrap可给出退化区间，不能解释为未来总体必然100%或零风险。</p>
<table><tr><th>数据</th><th>流程</th><th>条件</th><th>处理成功率</th><th>正确身份接受率</th><th>全分母外部误接受</th><th>成功外部误接受</th><th>生成失败</th></tr>{table}</table>
<img src="plots/heldout_conditions.png"><p>合成口罩生成使用原图SCRFD定位和dlib68点，因此仍有原图定位依赖；失败单列，不把它等同于戴口罩检测失败。真实口罩MFR2没有合成步骤。检测覆盖率也不能替代有人工框标注的检测准确率。</p>
<h2>三 口罩生成与跨域分数</h2><img src="mask_preview.png"><p>多边形口罩沿用既有几何规则。新样式使用MaskTheFace官方模板资产及本项目固定六点单应变换；cloth添加固定棋盘纹理。这是适配后的确定性渲染，不是完整MaskTheFace参考实现，也不等同于真实口罩。所有图片及哈希在身份匹配之前冻结，识别端不读取原图关键点。</p>
<img src="plots/score_distributions.png"><p>横轴为探测图对全部注册模板的最高余弦分数，非标准成对真匹配分数。虚线为冻结阈值，图只作错误分析，不用于重新选阈值。</p>
<h2>四 逐组结果与失败样例</h2><details><summary>展开五个新身份组的N1结果</summary><table><tr><th>组</th><th>条件</th><th>处理成功</th><th>正确身份接受</th><th>外部误接受</th></tr>{episode_rows}</table></details>
{failures_image}<p>完整失败记录见failure_cases.csv；逐图输入、分数、候选身份和决策见predictions.csv。生成、定位和对齐元数据保存在冻结索引和特征缓存中。每组实际成功注册模板数与未注册身份见metrics.json，不能只看计划模板数量。</p>
<h2>五 真实数据的定位与注册诊断</h2><p>下表将92张员工探测图按顺序归为互斥类别：先统计处理失败；在成功处理的图中，再统计本人没有注册模板、未达到阈值、接受但认错身份，以及正确接受。这些是按运行状态得到的互斥分组，不是经人工目标框标注的完整因果归因。分类仅用于事后分析，不参与预测；实际匹配不读取真实身份来强制拒绝。</p><table><tr><th>流程</th><th>成功注册身份</th><th>处理失败</th><th>已处理但无本人模板</th><th>阈值拒绝</th><th>接受但认错</th><th>正确接受</th></tr>{diagnostics_table}</table><details><summary>展开30张真实数据注册图及两种流程的状态</summary><img src="real_enrollment.png"></details><p>MFR2中无口罩注册图也有大量定位失败，因此不能把下降全部归因于口罩或ArcFace特征。160×160紧裁剪、姿态和图像质量是需要另行消融的原因假设，尚未证明各自的因果贡献。逐图检查还发现了仅检出背景小脸、漏掉前景目标的样例，运行状态仍为ok；失败样例图用红框和黄点展示实际框与关键点。因此有特征输出不等于找到正确目标。下一阶段需要目标框或人工定位核查。本轮保持预注册设置，不使用这些失败来更换注册图或调整检测阈值。</p><h2>六 结论边界与后续工作</h2><p>这些新身份仅相对本项目先前验证身份保持独立。CelebA、MFR2和公开预训练数据之间的身份或近重复照片重叠未完全核实，不宣称其绝对独立或无预训练污染。MFR2规模小且人脸已预处理到160×160，不能代表现场相机，也无法支持可信的0.1%外部误接受率。</p>
<p>若真实口罩或新样式覆盖率下降，先分析检测和对齐；若覆盖率高而正确匹配下降，再考虑在另外的训练身份上做口罩增强或局部微调；若分数分离好而固定阈值失效，另建独立开发集研究校准。不能在本轮封存测试上反复调阈值或挑选口罩样式。</p>
<p>运行签名：<code>{config['run_signature']}</code>。协议：<a href="../../docs/Generalization_Evaluation_Plan.html">预注册计划</a>。模型、源码、输入哈希、身份排除名单及依赖见config.json和selection_audit.json；配对区间见intervals.json。特征缓存按推理代码和输入签名区分，修改报告不必重新提取特征。</p>
<p>来源：<a href="https://github.com/aqeelanwar/MaskTheFace/tree/caf4d6ca2328f6f97c5f1947db4f03b3197fb62a">MaskTheFace固定源码与模板资产</a>及其官方MFR2下载。既有InsightFace模型文件在本轮开始和结束时均核验哈希。</p></html>'''
    (output/'report.html').write_text(document)
    save_json(output/'selection_audit.json', audit)
