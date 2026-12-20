"""Replay calibration and fresh confirmation without changing the locked configuration."""
import json
from pathlib import Path
import numpy as np

from mufr.data import sha256
from mufr.frozen_data import ROOT,save_json
from mufr.calibration import read_predictions,select_operating_point,summarize
from run_detection_adaptation import key,evaluate_all
from run_joint_calibration import OUT,INPUTS,PRIOR,PROTOCOL


def main():
    config=json.loads((OUT/'config.json').read_text());lock=json.loads((OUT/'operating_point.json').read_text())
    metrics=json.loads((OUT/'metrics.json').read_text())
    assert metrics['run_signature']==config['run_signature']==key(json.dumps({k:v for k,v in config.items() if k!='run_signature'},sort_keys=True))
    assert config['lock']==lock and config['lock_sha256']==sha256(OUT/'operating_point.json')
    assert sha256(PROTOCOL)==config['protocol_sha256']==lock['protocol_sha256']
    assert not lock['used_fresh_confirmation_scores'] and not lock['used_mfr2']
    assert sha256(ROOT/'mufr/calibration.py')==lock['algorithm_sha256']
    for mapping in (config['code_hashes'],config['inputs']['code_hashes'],config['feature_profile']['frozen_profile']['code']):
        for filename,digest in mapping.items():assert sha256(ROOT/filename)==digest,filename
    for filename,digest in config['feature_profile']['frozen_profile']['models'].items():assert sha256(ROOT/'models/arcface/buffalo_l'/filename)==digest
    assert lock['calibration_predictions_sha256']==sha256(PRIOR/'predictions.csv')
    prior=json.loads((PRIOR/'config.json').read_text());assert lock['calibration_run_signature']==prior['run_signature']
    protocol=config['protocol']
    development=[r for r in read_predictions(PRIOR/'predictions.csv') if r['method']=='N2' and r['condition'] in protocol['conditions']]
    selected,candidates=select_operating_point(development,protocol['shots'],protocol['conditions'],protocol['target_successful_outsider_far'])
    assert selected==lock['selected'] and candidates==lock['candidates']
    assert all(m['successful_outsider_far']<=.01 for m in selected['metrics'].values())
    assert lock['confirmation_sources_sha256']==sha256(INPUTS/'sources.json')
    assert lock['confirmation_selection_sha256']==sha256(INPUTS/'selection.json')
    for filename,field in [('index.json','index_sha256'),('sources.json','sources_sha256'),('selection.json','selection_sha256')]:
        assert sha256(INPUTS/filename)==config['inputs'][field]
    sources=json.loads((INPUTS/'sources.json').read_text());selection=json.loads((INPUTS/'selection.json').read_text())
    reserved=set(json.loads((ROOT/'results/dlib_baseline/reserved_celeba_validation_ids.json').read_text()))
    earlier=json.loads((ROOT/'results/adaptation_inputs/selection.json').read_text())
    excluded=set(earlier['tuning_ids']+earlier['confirmation_ids']+earlier['prior_validation_ids']+earlier['excluded_test_ids'])
    chosen=set(selection['selected_ids']);assert len(chosen)==50 and chosen<=reserved and not chosen&excluded
    assert len(sources)==750 and len({s['source_id'] for s in sources})==750
    assert {int(s['identity'].rsplit(':',1)[1]) for s in sources}==chosen
    assert len({s['identity'] for s in sources if s['employee']})==30
    assert len({s['identity'] for s in sources if not s['employee']})==20
    gallery_hashes={s['sha256'] for s in sources if s['role']=='gallery'}
    probe_hashes={s['sha256'] for s in sources if s['role']=='probe'}
    assert not gallery_hashes&probe_hashes
    old_sources=json.loads((ROOT/'results/adaptation_inputs/sources.json').read_text())
    assert not {s['sha256'] for s in sources}&{s['sha256'] for s in old_sources}
    for identity in {s['identity'] for s in sources}:
        group=[s for s in sources if s['identity']==identity]
        assert len(group)==15
        assert sum(s['role']=='gallery' for s in group)==(10 if group[0]['employee'] else 0)
    for s in sources:assert sha256(ROOT/s['path'])==s['sha256']
    jobs=json.loads((INPUTS/'index.json').read_text());assert len(jobs)==1950
    assert len({j['job_id'] for j in jobs})==1950
    bysource={s['source_id']:s for s in sources};features={};cache=OUT/'cache'/config['feature_signature']
    assert len(list(cache.glob('*.json')))==1950
    assert config['feature_profile']['runner_sha256']==sha256(ROOT/'run_joint_calibration.py')
    for j in jobs:
        assert all(j[k]==bysource[j['source_id']][k] for k in ('identity','role','employee','path','sha256','gallery_order'))
        if j['input_path']:assert sha256(ROOT/j['input_path'])==j['input_sha256']
        f=json.loads((cache/(key(j['job_id'])+'.json')).read_text());features[j['job_id']]={'N2':f}
        if f['status']=='ok':
            vector=np.asarray(f['embedding']);assert vector.shape==(512,)
            assert np.isfinite(vector).all() and np.isclose(np.linalg.norm(vector),1,atol=1e-5)
        else:assert f['embedding'] is None
    predictions=read_predictions(OUT/'predictions.csv');assert len(predictions)==4050
    assert len({(r['setting'],r['job_id']) for r in predictions})==4050
    settings={'original':(10,protocol['old_threshold']),'shot_only':(selected['shots'],protocol['old_threshold']),
              'calibrated':(selected['shots'],selected['threshold'])}
    for record in metrics['results']:
        name=record['setting'];shots,threshold=settings[name]
        assert record['shots']==shots and record['threshold']==threshold
        rows,gallery=evaluate_all(jobs,features,'N2',record['condition'],shots,threshold)
        observed=[r for r in predictions if r['setting']==name and r['condition']==record['condition']]
        assert len(rows)==len(observed)==450 and sum(r['employee'] for r in observed)==150
        indexed={r['job_id']:r for r in observed}
        for r in rows:
            match=indexed[r['job_id']]
            for field in ('accepted','status','score','identity','nearest_identity','threshold_score','shots','employee'):
                assert match[field]==r[field],field
        assert gallery==record['gallery']
        actual=summarize(rows)
        for field in ('coverage','correct_identity_accept_rate','successful_outsider_far','outsider_false_accept_rate',
                      'generation_failed_probes','false_accepts','correct_accepts','successful_outsider_far_wilson95'):
            assert actual[field]==record[field],field
        assert actual['wrong_employee_accepts']==record['wrong_employee_accepts']
    passed=all(r['successful_outsider_far'] is not None and r['successful_outsider_far']<=.01 for r in metrics['results'] if r['setting']=='calibrated')
    assert metrics['fresh_empirical_target_met']==passed
    diagnostics=json.loads((OUT/'mfr2_diagnostics.json').read_text());assert len(diagnostics)==5
    assert all(d['new_development_threshold']==selected['threshold'] for d in diagnostics)
    errors=json.loads((OUT/'confirmation_errors.json').read_text())
    assert errors==[p for p in predictions if p['setting']=='calibrated' and p['accepted'] and
                   (not p['employee'] or p['nearest_identity']!=p['identity'])]
    save_json(OUT/'verification.json',{'status':'passed','run_signature':config['run_signature'],
        'calibration_scores':len(development),'fresh_identities':50,'fresh_feature_jobs':1950,'fresh_decisions':4050,
        'calibration_replayed':True,'fresh_predictions_replayed':True,'weights_and_detector_unchanged':True,
        'fresh_empirical_target_met':passed,'audit_code_sha256':sha256(Path(__file__))})
    print('PASS: calibration selection replayed; fresh identities disjoint; 4050 decisions replayed')
    print('Fresh empirical 1% target in every condition:',passed)


if __name__=='__main__':main()
