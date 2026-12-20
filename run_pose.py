"""Freeze a low-FAR matcher on two old galleries and replay on a third."""
import argparse
import json
from pathlib import Path
import numpy as np

from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from mufr.pose_matching import pose, identity_scores, rank, cutoff
from prepare_pose import OUT, PLAN, read
from run_detection_adaptation import key

VIEWS = ('raw', 'tight', 'masked')
plan = read(PLAN)


def load(name):
    if name == 'fresh':
        meta = read(OUT / 'features.json')
        assert meta['index'] == sha256(OUT / 'index.json')
        assert meta['sources'] == sha256(OUT / 'sources.json')
        jobs = read(OUT / 'index.json')
        cache = OUT / 'cache' / meta['cache']
    else:
        old = name == 'adaptation'
        folder = ROOT / 'results' / ('detection_adaptation' if old else 'joint_calibration')
        config = read(folder / 'config.json')
        index = ROOT / 'results' / (name + '_inputs') / 'index.json'
        assert sha256(index) == config['inputs']['index_sha256']
        jobs = [j for j in read(index) if j['split'] != 'tuning']
        cache = folder / 'cache' / config['feature_signature']
    assert len(jobs) == 1950
    for j in jobs:
        f = read(cache / (key(j['job_id']) + '.json'))
        if name == 'adaptation':
            f = f['N2']
        j['ok'] = f['status'] == 'ok'
        if j['ok']:
            j['vec'] = np.asarray(f['embedding'])
            assert j['vec'].shape == (512,) and abs(np.linalg.norm(j['vec']) - 1) < 1e-5
            j['angle'] = pose(f['landmarks'])
    return jobs


def group(jobs, view):
    gallery = [j for j in jobs if j['role']=='gallery' and j['view']==('raw' if view=='raw' else 'tight')]
    ids = sorted({j['identity'] for j in gallery})
    probes = [j for j in jobs if j['role']=='probe' and j['view']==view]
    good = [j for j in probes if j['ok']]
    assert len(ids)==30 and len(gallery)==300 and len(probes)==450 and sum(j['employee'] for j in probes)==150
    q = np.stack([j['vec'] for j in good])
    angles = np.array([j['angle'] for j in good])
    bins = np.digitize(angles, [-.15,.15])
    scores = []
    support = []
    for identity in ids:
        valid = [j for j in gallery if j['identity']==identity and j['ok']]
        if not valid:
            scores.append({m:np.full(len(q), -np.inf) for m in plan['methods']})
            support.append([0,0,0])
            continue
        poses = np.array([j['angle'] for j in valid])
        support.append(np.bincount(np.digitize(poses[np.isfinite(poses)], [-.15,.15]), minlength=3).tolist())
        scores.append(identity_scores(q, angles, np.stack([j['vec'] for j in valid]), poses))
    ranked = {m:rank(np.column_stack([s[m] for s in scores])) for m in plan['methods']}
    return dict(ranked=ranked, ids=np.array(ids), truth=np.array([j['identity'] for j in good]),
                outside=np.array([not j['employee'] for j in good]), good=good, bins=bins, support=support)


def measure(g, method, margin, threshold):
    index, best, gap = g['ranked'][method]
    outside = g['outside']
    accepted = (best >= threshold) & (gap >= margin)
    correct = g['ids'][index] == g['truth']
    fa = int(sum(accepted & outside))
    return dict(fa=fa, processed=int(outside.sum()), far=fa/float(outside.sum()),
                correct=int(sum(accepted & correct & ~outside)), wrong=int(sum(accepted & ~correct & ~outside)),
                coverage=len(best)/450, all_far=fa/300, affected=len(set(g['truth'][accepted & outside])))


def select(groups):
    rows = []
    for method in plan['methods']:
        for margin in plan['margins']:
            threshold = max(cutoff(*g['ranked'][method][1:], g['outside'], margin, plan['far']) for g in groups)
            metrics = [measure(g,method,margin,threshold) for g in groups]
            rates = [sum(m['correct'] for m in metrics[i::3])/300 for i in range(3)]
            rows.append(dict(method=method, margin=margin, threshold=threshold, rates=rates,
                             worst=max(m['far'] for m in metrics), wrong=sum(m['wrong'] for m in metrics),
                             eligible=min(rates[:2])>=.90 and rates[2]>=.75, metrics=metrics))
    candidates = [r for r in rows if r['eligible'] and r['worst']<=plan['far']]
    chosen = min(candidates, key=lambda r:(r['worst'],r['wrong'],-r['rates'][2]))
    return dict(selected=chosen, candidates=rows, protocol=sha256(PLAN),
                matcher=sha256(ROOT/'mufr/pose_matching.py'), runner=sha256(Path(__file__)),
                manifest=sha256(OUT/'sources.json'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    dev = [load(name) for name in ('adaptation','calibration')]
    sets = [{int(j['identity'].split(':')[-1]) for j in jobs} for jobs in dev+[read(OUT/'sources.json')]]
    assert all(len(s)==50 for s in sets) and len(set.union(*sets))==150
    groups = [group(jobs,v) for jobs in dev for v in VIEWS]
    lock = select(groups)
    path = OUT / 'lock.json'
    if path.exists():
        assert lock == read(path)
    elif not args.confirm:
        save_json(path,lock)
    else:
        raise ValueError('Run development first')
    print('Selected', {k:v for k,v in lock['selected'].items() if k!='metrics'})
    if not args.confirm:
        return
    fresh = load('fresh')
    groups = [group(fresh,v) for v in VIEWS]
    reference = read(ROOT/'results/joint_calibration/operating_point.json')['selected']
    settings = [dict(method='max',margin=0,threshold=reference['threshold'])] + lock['candidates']
    output = []
    for r in settings:
        method, margin, threshold = (r[k] for k in ('method','margin','threshold'))
        metrics = [measure(g,method,margin,threshold) for g in groups]
        output.append(dict(method=method,margin=margin,threshold=threshold,metrics=metrics))
    from pose_report import report
    save_json(OUT/'results.json',dict(lock_sha256=sha256(path),results=output))
    report(groups, lock, output)


if __name__ == '__main__':
    main()
