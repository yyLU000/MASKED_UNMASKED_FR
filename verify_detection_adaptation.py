"""Audit the frozen development selection and every end-to-end decision."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from mufr.data import sha256
from mufr.frozen_data import ROOT,save_json
from mufr.generalization.evaluation import summary
from run_detection_adaptation import OUT,INPUTS,PROTOCOL,evaluate_all,key


def main():
    config=json.loads((OUT/'config.json').read_text());metrics=json.loads((OUT/'metrics.json').read_text())
    assert metrics['run_signature']==config['run_signature']
    payload={k:v for k,v in config.items() if k!='run_signature'}
    assert key(json.dumps(payload,sort_keys=True))==config['run_signature']
    assert config['selection']==json.loads((OUT/'selection.json').read_text())
    assert not config['selection']['selection_used_recognition_scores']
    assert not config['selection']['selection_used_mfr2']
    assert sha256(PROTOCOL)==config['selection']['protocol_sha256']
    for paths in (config['code_hashes'],config['feature_profile']['code'],config['inputs']['code_hashes']):
        for filename,digest in paths.items():assert sha256(ROOT/filename)==digest,filename
    for filename,digest in config['feature_profile']['models'].items():assert sha256(ROOT/'models/arcface/buffalo_l'/filename)==digest
    # The export annotates 640-sized outputs statically although its input is dynamic.
    # Verify actual anchor counts at all selected sizes rather than ignoring a shape warning.
    from mufr.arcface import cpu_session
    detector=cpu_session(ROOT/'models/arcface/buffalo_l/det_10g.onnx')
    runtime_shapes={}
    for size in (160,320,640):
        outputs=detector.run(None,{detector.get_inputs()[0].name:np.zeros((1,3,size,size),dtype=np.float32)})
        assert len(outputs)==9
        for i,stride in enumerate((8,16,32)):
            anchors=(size//stride)**2*2
            for offset,channels in ((0,1),(3,4),(6,10)):
                assert outputs[i+offset].shape==(anchors,channels)
                assert np.isfinite(outputs[i+offset]).all()
        runtime_shapes[str(size)]=[list(value.shape) for value in outputs]
    for filename,field in [('index.json','index_sha256'),('sources.json','sources_sha256'),('selection.json','selection_sha256')]:
        assert sha256(INPUTS/filename)==config['inputs'][field]
    selection=json.loads((INPUTS/'selection.json').read_text())
    a,b=map(set,(selection['tuning_ids'],selection['confirmation_ids']))
    old=set(selection['prior_validation_ids'])|set(selection['excluded_test_ids'])
    assert len(a)==20 and len(b)==50 and not a&b and not (a|b)&old
    reserved=set(json.loads((ROOT/'results/dlib_baseline/reserved_celeba_validation_ids.json').read_text()))
    assert a|b<=reserved
    sources=json.loads((INPUTS/'sources.json').read_text())
    assert len(sources)==810 and len({r['source_id'] for r in sources})==810
    assert not {r['sha256'] for r in sources if r['role']=='gallery'}&{r['sha256'] for r in sources if r['role']=='probe'}
    for r in sources:assert sha256(ROOT/r['path'])==r['sha256']
    jobs=json.loads((INPUTS/'index.json').read_text());assert len(jobs)==2190
    assert len({j['job_id'] for j in jobs})==2190
    for j in jobs:
        if j['input_path']:assert sha256(ROOT/j['input_path'])==j['input_sha256']
    cases=[j for j in jobs if j['split']=='confirmation']
    real=[{**j,'view':'real','input_kind':'face_crop','gallery_order':0,'split':'regression'}
          for j in json.loads((ROOT/'results/generalization_inputs/index.json').read_text()) if j['dataset']=='mfr2']
    all_jobs=cases+real;assert len(all_jobs)==2137
    cache=OUT/'cache'/config['feature_signature'];features={}
    prior=json.loads((ROOT/'results/generalization/config.json').read_text())
    assert prior['run_signature']==config['protocol']['prior_generalization_signature']
    assert sha256(ROOT/'results/generalization_inputs/index.json')==config['feature_profile']['real_index']
    oldcache=ROOT/'results/generalization/cache'/prior['feature_signature']
    prior_matches=0
    for j in all_jobs:
        value=json.loads((cache/(key(j['job_id'])+'.json')).read_text());features[j['job_id']]=value
        for name,feature in value.items():
            if feature['status']=='ok':
                vector=np.asarray(feature['embedding']);assert vector.shape==(512,)
                assert np.isfinite(vector).all() and np.isclose(np.linalg.norm(vector),1,atol=1e-5)
            else:assert feature['embedding'] is None
        if j['input_kind']=='frame':assert value['N1']==value['N2']
        if j['split']=='regression':
            old=json.loads((oldcache/(key(j['job_id'])+'.json')).read_text())['N1']
            assert old['status']==value['N1']['status']
            if old['status']=='ok':np.testing.assert_allclose(old['embedding'],value['N1']['embedding'],rtol=0,atol=1e-7)
            prior_matches+=1
    with (OUT/'predictions.csv').open() as stream:predictions=list(csv.DictReader(stream))
    assert len(predictions)==11114
    assert len({(p['method'],p['job_id'],p['shots']) for p in predictions})==11114
    for r in predictions:
        r['employee']=r['employee']=='True';r['accepted']=r['accepted']=='True';r['shots']=int(r['shots'])
        r['score']=float(r['score']) if r['score'] else None
        r['threshold_score']=float(r['threshold_score'])
        assert r['threshold_score']==config['protocol']['fixed_cosine_threshold']==prior['thresholds']['N1']
        if r['status']=='ok':assert r['accepted']==(r['score']>=r['threshold_score'])
        else:assert not r['accepted'] and r['score'] is None
    for record in metrics['results']:
        group=[r for r in predictions if r['method']==record['method'] and r['condition']==record['view'] and r['shots']==record['shots']]
        assert len(group)==(157 if record['view']=='real' else 450)
        assert sum(r['employee'] for r in group)==(92 if record['view']=='real' else 150)
        chosen=real if record['view']=='real' else cases
        recalculated,gallery=evaluate_all(chosen,features,record['method'],record['view'],record['shots'],config['protocol']['fixed_cosine_threshold'])
        assert gallery==record['gallery']
        indexed={p['job_id']:p for p in group}
        for r in recalculated:
            observed=indexed[r['job_id']]
            for field in ('accepted','status','identity','nearest_identity'):
                value=observed[field] or None if field=='nearest_identity' else observed[field]
                assert value==r[field],field
            assert observed['score']==r['score']
        actual=summary(recalculated)
        for field in ('coverage','correct_identity_accept_rate','outsider_false_accept_rate','successful_outsider_far'):
            assert actual[field]==record[field]
    save_json(OUT/'verification.json',{'status':'passed','run_signature':config['run_signature'],
          'development_identities':70,'tuning_jobs':240,'confirmation_feature_jobs':1950,'real_feature_jobs':187,
          'decisions':11114,'prior_mfr2_N1_matches':prior_matches,'threshold_and_weights_unchanged':True,
          'detector_runtime_output_shapes':runtime_shapes,
          'audit_code_sha256':sha256(Path(__file__))})
    print('PASS: disjoint development splits; frozen geometry selection; 11114 replayed decisions')
    print('PASS: all 187 MFR2 N1 features match prior run; full frames unchanged; weights and threshold fixed')


if __name__=='__main__':main()
