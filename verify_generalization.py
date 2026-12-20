"""Audit held-out splits, frozen thresholds, complete denominators and feature integrity."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from mufr.generalization.data import PROTOCOL, read_sources
from mufr.generalization.evaluation import summary


def main():
    output = ROOT / 'results/generalization'
    inputs = ROOT / 'results/generalization_inputs'
    config = json.loads((output / 'config.json').read_text())
    metrics = json.loads((output / 'metrics.json').read_text())
    assert config['run_signature'] == metrics['run_signature']
    assert sha256(PROTOCOL) == config['protocol_sha256']
    for code in (config['code_hashes'], config['inference_profile']['core_code_hashes']):
        for name, digest in code.items():
            assert sha256(ROOT / name) == digest, name
    sources, audit = read_sources(inputs)
    assert audit == config['selection']
    reserved = set(json.loads((ROOT / 'results/dlib_baseline/reserved_celeba_validation_ids.json').read_text()))
    assert len(reserved) == 500 and not reserved & set(audit['heldout_identities'])
    assert len(audit['heldout_identities']) == 250
    assert len(audit['exclude_from_future_training']) == 750
    episodes = {}
    for episode in ('e01','e02','e03','e04','e05'):
        group = [r for r in sources if r['dataset']=='celeba_holdout' and r['episode']==episode]
        identities = {r['identity'] for r in group}
        assert len(identities)==50
        assert not any(identities & previous for previous in episodes.values())
        episodes[episode]=identities
        assert sum(r['role']=='gallery' for r in group)==300
        assert sum(r['role']=='probe' and r['employee'] for r in group)==150
        assert sum(r['role']=='probe' and not r['employee'] for r in group)==300
    assert sha256(inputs/'index.json')==config['inputs']['index_sha256']
    assert sha256(inputs/'sources.json')==config['inputs']['sources']
    assert sha256(inputs/'selection_audit.json')==config['inputs']['selection_audit_sha256']
    jobs=json.loads((inputs/'index.json').read_text())
    assert len(jobs)==12937
    source_by_id={r['source_id']:r for r in sources}
    for job in jobs:
        source=source_by_id[job['source_id']]
        assert all(job[k]==source[k] for k in ('dataset','episode','identity','path','sha256','role','employee'))
        if job['dataset']=='celeba_holdout' and job['condition']!='unmasked':
            assert job['native_status'] is None and job['native_points'] is None and job['native_box'] is None
        if job['input_path']:
            assert sha256(ROOT/job['input_path'])==job['input_sha256']
    cache=output/'cache'/config['feature_signature']
    assert len(list(cache.glob('*.json')))==len(jobs)
    valid=0
    for job in jobs:
        path=cache/(hashlib.sha256(job['job_id'].encode()).hexdigest()+'.json')
        features=json.loads(path.read_text())
        for method,feature in features.items():
            if feature['status']=='ok':
                vector=np.asarray(feature['embedding'])
                assert np.isfinite(vector).all()
                assert len(vector)==(512 if method=='N1' else 128)
                if method=='N1':assert np.isclose(np.linalg.norm(vector),1,atol=1e-5)
                valid+=1
            else:
                assert feature['embedding'] is None
    with (output/'predictions.csv').open() as stream:
        predictions=list(csv.DictReader(stream))
    assert len(predictions)==22814
    assert len({(p['method'],p['job_id']) for p in predictions})==len(predictions)
    for row in predictions:
        row['employee']=row['employee']=='True';row['accepted']=row['accepted']=='True'
        for key in ('score','distance'):
            row[key]=float(row[key]) if row[key] else None
        row['threshold_score']=float(row['threshold_score'])
        assert row['threshold_score']==config['thresholds'][row['method']]
        if row['status']=='ok':
            assert row['accepted']==(row['score']>=row['threshold_score'])
            assert row['distance']==-row['score']
        else:assert not row['accepted'] and row['score'] is None
    for record in metrics['summaries']:
        chosen=[p for p in predictions if p['dataset']==record['dataset'] and p['method']==record['method']
                and p['condition']==record['condition'] and (record['episode']=='pooled' or p['episode']==record['episode'])]
        expected={j['job_id'] for j in jobs if j['role']=='probe' and j['dataset']==record['dataset']
                  and j['condition']==record['condition'] and (record['episode']=='pooled' or j['episode']==record['episode'])}
        assert {p['job_id'] for p in chosen}==expected
        recalculated=summary(chosen)
        for key in ('coverage','employee_accept_rate','correct_identity_accept_rate','outsider_false_accept_rate',
                    'successful_outsider_far','generation_failed_probes'):
            a,b=recalculated[key],record[key]
            assert a is None and b is None or a is not None and b is not None and np.isclose(a,b),key
    for name,digest in config['inference_profile']['models'].items():
        assert sha256(ROOT/'models/arcface/buffalo_l'/name)==digest
    import face_recognition_models
    assert sha256(Path(face_recognition_models.face_recognition_model_location()))==config['inference_profile']['dlib_embedding']
    assert sha256(Path(face_recognition_models.pose_predictor_five_point_model_location()))==config['inference_profile']['dlib_five_points']
    assert config['thresholds']['N1']==json.loads((ROOT/'results/arcface_study/metrics.json').read_text())['conditions']['N1']['threshold_score']
    assert -config['thresholds']['R0']==json.loads((ROOT/'results/dlib_baseline/metrics.json').read_text())['threshold']
    # Explain missing enrollment without using ground truth to change any prediction.
    attribution={}
    for record in metrics['summaries']:
        if record['dataset']=='mfr2' and record['episode']=='real':
            missing=set(record['gallery']['unenrolled_identities'])
            group=[p for p in predictions if p['dataset']=='mfr2' and p['method']==record['method'] and p['employee']]
            attribution[record['method']]={'unenrolled_identities':sorted(missing),
                'employee_probes_without_own_enrollment':sum(p['identity'] in missing for p in group),
                'employee_detection_or_processing_failures':sum(p['status']!='ok' for p in group),
                'successful_employee_probes_rejected':sum(p['status']=='ok' and not p['accepted'] for p in group),
                'accepted_wrong_employee_identity':sum(p['accepted'] and p['nearest_identity']!=p['identity'] for p in group)}
    save_json(output/'error_analysis.json',attribution)
    save_json(output/'verification.json',{'status':'passed','run_signature':config['run_signature'],
              'source_images':len(sources),'frozen_jobs':len(jobs),'probe_decisions':len(predictions),
              'valid_embeddings':valid,'reserved_training_exclusions':750,'audit_code_sha256':sha256(Path(__file__))})
    print('PASS: 250 unseen project-test identities, five disjoint episodes, 750 future-training exclusions')
    print('PASS:',len(jobs),'frozen inputs,',len(predictions),'decisions,',valid,'valid embeddings')
    print('PASS: frozen thresholds and weights; all failures retained; pooled and per-episode metrics')


if __name__=='__main__':
    main()
