"""Check the locked comparison against prior predictions and fresh decision counts."""
import numpy as np
from mufr.calibration import read_predictions
from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from run_pose import OUT, PLAN, VIEWS, group, load, read


def main():
    lock = read(OUT/'lock.json')
    results = read(OUT/'results.json')
    assert results['lock_sha256'] == sha256(OUT/'lock.json')
    assert lock['protocol'] == sha256(PLAN)
    assert lock['matcher'] == sha256(ROOT/'mufr/pose_matching.py')
    assert lock['runner'] == sha256(ROOT/'run_pose.py')
    assert len(results['results']) == 22
    for r,c in zip(results['results'][1:], lock['candidates']):
        assert all(r[k]==c[k] for k in ('threshold','margin','method'))
        assert max(m['far'] for m in c['metrics']) <= .01
    old = read_predictions(ROOT/'results/joint_calibration/predictions.csv')
    reference = {r['job_id']:r for r in old if r['setting']=='calibrated'}
    dev = load('calibration')
    checked = 0
    for view in VIEWS:
        g = group(dev,view)
        idx,best,_ = g['ranked']['max']
        for j,pred,score in zip(g['good'],g['ids'][idx],best):
            r = reference[j['job_id']]
            assert pred==r['nearest_identity'] and abs(score-r['score']) < 1e-10
            checked += 1
    assert checked == sum(r['status']=='ok' for r in reference.values())
    jobs = read(OUT/'index.json')
    prior = read(ROOT/'results/calibration_inputs/selection.json')
    excluded = set(prior['selected_ids'] + prior['excluded_previously_used'] + prior['excluded_test_ids'])
    ids = {int(j['identity'].split(':')[-1]) for j in jobs}
    assert len(ids)==50 and not ids & excluded
    lookup = {j['job_id']:j for j in jobs if j['role']=='probe'}
    assert len(lookup)==1350
    decisions = read(OUT/'processed_decisions.json')
    assert len({(d['setting'],d['job']) for d in decisions})==len(decisions)
    for setting in ('previous','locked'):
        item = results['results'][0] if setting=='previous' else next(
            r for r in results['results'][1:] if all(r[k]==lock['selected'][k] for k in ('method','margin')))
        for view,m in zip(VIEWS,item['metrics']):
            rows = [r for r in decisions if r['setting']==setting and lookup[r['job']]['view']==view]
            assert all(r['accepted']==(r['score']>=item['threshold'] and r['gap']>=item['margin']) for r in rows)
            assert len(rows)/450 == m['coverage']
            outsider = [r for r in rows if not lookup[r['job']]['employee']]
            assert len(outsider)==m['processed'] and sum(r['accepted'] for r in outsider)==m['fa']
            employee = [r for r in rows if lookup[r['job']]['employee'] and r['accepted']]
            assert sum(r['predicted']==lookup[r['job']]['identity'] for r in employee)==m['correct']
            assert len(employee)==m['correct']+m['wrong']
    save_json(OUT/'verification.json',dict(status='passed',prior_max_scores=checked,
        fresh_identities=len(ids),verified_processed_decisions=len(decisions),results_sha256=sha256(OUT/'results.json')))
    print('Verified previous scores',checked,'and fresh processed decisions',len(decisions))


if __name__=='__main__':
    main()
