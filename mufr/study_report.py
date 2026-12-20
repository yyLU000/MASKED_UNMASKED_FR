"""Static plots, enrollment/landmark previews, and a readable local experiment report."""
import csv
from html import escape
import json
from pathlib import Path

import cv2
import dlib
import numpy as np
from PIL import Image, ImageDraw

from .arcface import align_rgb
from .experiments import ARMS, ARC_ARMS
from .frozen_data import ROOT, save_json


def aligned_crop(rgb, feature, arm):
    if arm in ARC_ARMS:
        return align_rgb(rgb, feature['landmarks'])[0]
    top, right, bottom, left = feature['box']
    shape = dlib.full_object_detection(dlib.rectangle(left, top, right, bottom),
                                      [dlib.point(int(x), int(y)) for x, y in feature['landmarks']])
    return dlib.get_face_chip(rgb, shape, size=150, padding=0.25)


def previews(directory, rows, features):
    directory.mkdir(parents=True, exist_ok=True)
    for row in rows:
        modes = ('unmasked',) if row['role'] == 'gallery' else (
            'unmasked', 'masked_controlled', 'masked_redetected')
        canvas = Image.new('RGB', (1180, len(modes) * 235), 'white')
        draw = ImageDraw.Draw(canvas)
        for line, mode in enumerate(modes):
            y = line * 235
            draw.text((5, y + 3), row['source_id'] + ' / ' + mode, fill='black')
            path = row['path'] if mode == 'unmasked' else row['masked_path']
            if not path:
                draw.text((5, y + 30), 'mask_generation_failed', fill='red')
                continue
            rgb = np.asarray(Image.open(ROOT / path).convert('RGB'))
            annotated = rgb.copy()
            native = features[row['source_id']]['features']['N1'].get(mode)
            if native and native['status'] == 'ok':
                top, right, bottom, left = native['box']
                cv2.rectangle(annotated, (left, top), (right, bottom), (30, 190, 30), 2)
                for x, yy in native['landmarks']:
                    cv2.circle(annotated, (round(x), round(yy)), 2, (240, 60, 30), -1)
            thumb = Image.fromarray(annotated)
            thumb.thumbnail((300, 200))
            canvas.paste(thumb, (5, y + 26))
            for index, arm in enumerate(ARMS):
                x = 320 + index * 170
                feature = features[row['source_id']]['features'][arm].get(mode)
                draw.text((x, y + 27), arm, fill='black')
                if feature is None:
                    draw.text((x, y + 60), 'not applicable', fill='gray')
                elif feature['status'] != 'ok':
                    draw.text((x, y + 60), feature['status'], fill='red')
                else:
                    crop = Image.fromarray(aligned_crop(rgb, feature, arm)).resize((150, 150))
                    canvas.paste(crop, (x, y + 52))
        canvas.save(directory / (row['source_id'].replace(':', '_') + '.png'))


def enrollment_sheets(directory, rows, features):
    for dataset in ('gt_test', 'celeba_validation'):
        gallery = [r for r in rows if r['dataset'] == dataset and r['role'] == 'gallery']
        identities = sorted({r['identity'] for r in gallery})
        for page in range(3):
            selected = identities[page * 10:(page + 1) * 10]
            canvas = Image.new('RGB', (1250, len(selected) * 140), 'white')
            draw = ImageDraw.Draw(canvas)
            for index, identity in enumerate(selected):
                y = index * 140
                draw.text((4, y + 5), identity.split(':')[-1], fill='black')
                for column, row in enumerate(r for r in gallery if r['identity'] == identity):
                    x = 100 + column * 115
                    feature = features[row['source_id']]['features']['N1']['unmasked']
                    draw.text((x, y + 3), Path(row['path']).stem, fill='black')
                    if feature['status'] != 'ok':
                        draw.text((x, y + 25), feature['status'], fill='red')
                    else:
                        rgb = np.asarray(Image.open(ROOT / row['path']).convert('RGB'))
                        canvas.paste(Image.fromarray(aligned_crop(rgb, feature, 'N1')), (x, y + 22))
            canvas.save(directory / f'gallery_{dataset}_{page + 1}.png')


def old_predictions():
    with (ROOT / 'results/dlib_baseline/predictions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['employee'] = row['employee'] == 'True'
        row['accepted'] = row['accepted'] == 'True'
        row['distance'] = float(row['distance']) if row['distance'] else None
        row['score'] = -row['distance'] if row['distance'] is not None else None
        row['arm'] = 'R0'
    return rows


def build_report(output, rows, features, metrics, predictions, comparison, bootstrap):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score
    from .study import identity_bootstrap
    from .evaluate import summarize

    plots = output / 'plots'
    plots.mkdir(exist_ok=True)
    preview_dir = output / 'previews'
    selected = []
    for dataset in ('gt_test', 'celeba_validation'):
        subset = [r for r in rows if r['dataset'] == dataset and r['role'] == 'probe']
        selected.extend(subset[::75])
    previews(preview_dir, selected, features)
    enrollment_sheets(preview_dir, rows, features)
    old = old_predictions()
    baseline = json.loads((ROOT / 'results/dlib_baseline/metrics.json').read_text())
    gt = [r for r in predictions + old if r['dataset'] == 'gt_test' and r['mode'] == 'masked_redetected']
    grouped = {arm: [r for r in gt if r['arm'] == arm] for arm in ('R0',) + ARMS}
    bootstrap['N1-minus-R0'] = identity_bootstrap(grouped['N1'], grouped['R0'])
    save_json(output / 'bootstrap.json', bootstrap)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(6)
    for delta, key, label in [(-.22, 'coverage', 'Processing coverage'),
                               (0, 'correct_identity_accept_rate', 'Correct identity accepted'),
                               (.22, 'outsider_false_accept_rate', 'Outsider accepted')]:
        values = [summarize(grouped[arm])[key] * 100 for arm in grouped]
        ax.bar(positions + delta, values, width=.22, label=label)
    ax.set_xticks(positions, list(grouped)); ax.set_ylim(0, 105)
    ax.set_ylabel('Percent of all relevant GT probes')
    ax.set_title('Masked redetection: coverage and access decisions')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=9)
    fig.tight_layout(); fig.savefig(plots / 'end_to_end.png', dpi=160); plt.close(fig)

    common = set.intersection(*[{r['source_id'] for r in group if r['status'] == 'ok'}
                                for group in grouped.values()])
    save_json(output / 'common_success_probe_ids.json', sorted(common))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    common_metrics = {}
    for arm, group in grouped.items():
        successful = [r for r in group if r['source_id'] in common]
        if len({r['employee'] for r in successful}) < 2:
            continue
        fpr, tpr, _ = roc_curve([r['employee'] for r in successful], [r['score'] for r in successful])
        auc = roc_auc_score([r['employee'] for r in successful], [r['score'] for r in successful])
        ax.plot(fpr, tpr, label=f'{arm} AUC={auc:.3f}')
        common_metrics[arm] = {'probes': len(successful), 'membership_roc_auc': float(auc)}
    ax.set(xlabel='Outsider acceptance rate', ylabel='Employee acceptance rate',
           title=f'Membership ROC on common-success subset (n={len(common)})')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(plots / 'common_success_roc.png', dpi=160); plt.close(fig)
    save_json(output / 'common_success_metrics.json', common_metrics)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, dataset in zip(axes, ('celeba_validation', 'gt_test')):
        group = [r for r in predictions if r['arm'] == 'N1' and r['dataset'] == dataset
                 and r['mode'] == 'masked_redetected' and r['status'] == 'ok']
        for employee, label in ((True, 'Employee'), (False, 'Outsider')):
            ax.hist([r['score'] for r in group if r['employee'] == employee],
                    bins=20, alpha=.55, label=label)
        threshold = metrics['conditions']['N1']['threshold_score']
        ax.axvline(threshold, color='black', linestyle='--', label='Validation threshold')
        ax.set(xlabel='Best-gallery cosine similarity', title=dataset)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Number of successful probes')
    fig.tight_layout(); fig.savefig(plots / 'native_score_distributions.png', dpi=160); plt.close(fig)

    def pct(value):
        return f'{100 * value:.1f}%'

    def interval(value):
        return f'[{100 * value[0]:.1f}, {100 * value[1]:.1f}]%' if value else 'N/A'

    labels = {'R0': '原 dlib 五点基线', 'C00': 'HOG＋68点＋dlib', 'C01': 'HOG＋68点转五点＋ArcFace',
              'C10': 'SCRFD框＋68点＋dlib', 'C11': 'SCRFD框＋68点转五点＋ArcFace',
              'N1': 'SCRFD原生五点＋ArcFace'}
    table_rows = []
    for arm in grouped:
        summary = summarize(grouped[arm])
        ci = identity_bootstrap(grouped[arm])
        table_rows.append('<tr><td>' + arm + '<br>' + labels[arm] + '</td>' + ''.join(
            '<td>' + pct(summary[key]) + '<br><small>' + interval(ci[key]) + '</small></td>'
            for key in ('coverage', 'correct_identity_accept_rate', 'outsider_false_accept_rate',
                        'successful_outsider_far')) + '</tr>')
    detailed = ''.join('<tr>' + ''.join('<td>' + escape(str(record[k])) + '</td>' if k in ('arm', 'mode')
        else '<td>' + pct(record[k]) + '</td>' for k in
        ('arm', 'mode', 'coverage', 'employee_accept_rate', 'correct_identity_accept_rate',
         'outsider_false_accept_rate')) + '</tr>' for record in comparison)
    native = metrics['conditions']['N1']['modes']['masked_redetected']['gt_test']
    validation = metrics['conditions']['N1']['modes']['masked_redetected']['celeba_validation']
    native_group = grouped['N1']
    failures = [r for r in native_group if r['status'] != 'ok' or r['accepted'] != r['employee']
                or (r['employee'] and r['accepted'] and r['nearest_identity'] != r['identity'])]
    if failures:
        write_fields = list(failures[0])
        with (output / 'native_failure_cases.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=write_fields)
            writer.writeheader(); writer.writerows(failures)
    galleries = ''.join(f'<a href="previews/{p.name}">{p.stem}</a> ' for p in sorted(preview_dir.glob('gallery_*.png')))
    pairs = ''.join(f'<details><summary>{escape(p.stem)}</summary><img src="previews/{p.name}"></details>'
                    for p in sorted(preview_dir.glob('*_*.png')) if not p.name.startswith('gallery_'))
    differences = ''.join('<li>' + escape(key) + ' 正确身份接受率差值95%区间：' +
                           interval(value['correct_identity_accept_rate']) + '</li>'
                           for key, value in bootstrap.items() if '-minus-' in key)
    report = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>冻结 ArcFace 实测报告</title><style>
body{{font:15px/1.7 -apple-system,"PingFang SC",sans-serif;color:#17232e;max-width:1180px;margin:36px auto;padding:0 24px}}h1,h2{{color:#000}}h2{{margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #d9d9d9;padding:10px;vertical-align:middle}}th{{background:#e9f0f6}}tr:nth-child(even){{background:#f7f9fa}}small{{color:#53616c}}img{{max-width:100%;height:auto}}code{{word-break:break-all}}a{{color:#215f91}}details{{margin:12px 0}}@media print{{details{{display:none}}body{{margin:0}}tr{{break-inside:avoid}}}}
</style><h1>冻结 ArcFace 实测报告</h1><p>2026年12月7日 · M0 至 M3 · 模型权重未更新</p>
<p>本轮固定原baseline的1,500张原图和881张可生成的口罩图片，19张口罩生成失败保留在评估中。两种数据集各使用300张计划注册图、150张员工探测图和300张外部探测图。CelebA只用于验证选阈值，GT用于持续开发基准比较。未使用GT标签选择阈值。</p>
<p><strong>完整新流程N1：</strong>戴口罩重新检测时，GT处理成功率{pct(native['coverage'])}，正确身份接受率{pct(native['correct_identity_accept_rate'])}，外部误接受率{pct(native['outsider_false_accept_rate'])}；成功处理的外部样本误接受率为{pct(native['successful_outsider_far'])}。验证集成功外部样本的误接受率为{pct(validation['successful_outsider_far'])}。这些是实测结果，不是对新数据的性能保证。</p>
<h2>一 戴口罩完整流程对比</h2><p>每个单元格为点估计及按身份分层重采样的95%区间。区间条件于固定注册库和已选择阈值，不包括阈值估计本身的不确定性。共同成功子集的ROC只是诊断，不能替代下表的全分母结果。</p>
<table><tr><th>流程</th><th>处理成功率</th><th>正确身份接受率</th><th>全分母外部误接受</th><th>成功外部误接受</th></tr>{''.join(table_rows)}</table>
<img src="plots/end_to_end.png"><p>R0保留原五点基线。C00至C11共享可用注册照片交集，分别使用HOG或SCRFD框、同源68点及各模型原生对齐。N1使用SCRFD原生五点和自己的可用注册模板。因此N1与R0比较的是整条流程；不能把全部差异归于特征网络。</p>
<h2>二 成对差异与共同成功子集</h2><ul>{differences}</ul><img src="plots/common_success_roc.png">
<p>共同成功子集为{len(common)}张GT探测图。ROC描述“是否属于注册库”的最好模板分数，不是成对验证或纯正确身份识别率；曲线没有用于GT阈值选择。</p>
<h2>三 阈值及完整条件</h2><img src="plots/native_score_distributions.png">
<p>ArcFace使用单位向量余弦相似度，dlib使用负欧氏距离，统一为分数越大越相似。每个流程在成功编码的CelebA戴口罩重新检测外部样本上校准到经验误接受率不超过1%，然后固定该阈值用于自己的无口罩及戴口罩条件。分数分布是员工或外部人员对注册库的最大分数，不是标准真匹配对分数。</p>
<table><tr><th>流程</th><th>探测条件</th><th>处理成功</th><th>员工通过</th><th>正确身份接受</th><th>外部误接受</th></tr>{detailed}</table>
<p>N1没有固定原框条件：SCRFD原生五点依赖重新检测，不能把原图关键点偷偷用于戴口罩识别。C系列固定框条件均使用相同原HOG框，重新估计68点；注册仍采用各流程无口罩端的框和对齐。对齐模板不同，C00和C01比较的是识别及对齐流程，不是仅网络权重。</p>
<h2>四 注册图及对齐样例</h2><p>以下注册图总览按数据集分为每页10人，每人最多10张。显示N1原生对齐结果，未通过处理的模板明确标出。完整注册模板和每身份数量见metrics.json及common_gallery.csv。</p><p>{galleries}</p>{pairs}
<h2>五 可追溯性与解释边界</h2><p>运行签名：<code>{metrics['run_signature']}</code>。输入清单、模型来源、SHA256、官方源码提交、依赖版本、CPU提供器和代码哈希见config.json；每图框、关键点和变换见processing.csv。逐图分数和决策见predictions.csv；失败样本见native_failure_cases.csv。缓存只复用匹配运行签名的数据。</p>
<p>合成口罩仍是三色实色多边形，结果不能代表真实口罩。公开预训练数据与CelebA可能存在身份重叠；GT已经用于方法规划，最终泛化声明仍需另一个封存测试集。统计按身份重采样，不能把同一人的多张照片当作完全独立样本。</p>
<p>控制实验使用共同注册照片，但各自的对齐模板不同；覆盖率变化可能改变成功子集组成。需要同时看覆盖率、正确身份接受、外部误接受及配对区间，不能只挑最高准确率。</p>
<p>推理阶段时间见timings.json。冻结的HOG原框及固定框条件不重新计检测耗时；时间不含磁盘IO或模型加载，不作为完整门禁延迟。主实验固定CPU及每会话单线程，不启用CoreML。</p>
<p>方法来源：<a href="https://github.com/deepinsight/insightface/tree/3e6486942a1be2da0e5b475fac375ea73264bd21">InsightFace v0.7源码</a>；<a href="https://github.com/deepinsight/insightface/releases/tag/v0.7">官方buffalo_l权重发布</a>。代码MIT许可；官方权重限非商业研究。所有模型文件在运行结束时再次校验哈希。</p></html>'''
    (output / 'report.html').write_text(report)
