"""Lock a development operating point, then confirm it on fresh project identities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import importlib.metadata
from pathlib import Path

from mufr.data import sha256,write_csv
from mufr.frozen_data import ROOT,save_json
from mufr.calibration import read_predictions,select_operating_point,decide,summarize
from mufr.generalization.evaluation import clustered_interval
from run_detection_adaptation import evaluate_all,key

OUT=ROOT/'results/joint_calibration'
INPUTS=ROOT/'results/calibration_inputs'
PRIOR=ROOT/'results/detection_adaptation'
PROTOCOL=ROOT/'docs/joint_calibration_protocol.json'
_engine=None


def provenance():
    prior=json.loads((PRIOR/'config.json').read_text());verification=json.loads((PRIOR/'verification.json').read_text())
    assert verification['status']=='passed' and verification['run_signature']==prior['run_signature']
    for mapping in (prior['code_hashes'],prior['feature_profile']['code']):
        for filename,digest in mapping.items():assert sha256(ROOT/filename)==digest,filename
    for filename,digest in prior['feature_profile']['models'].items():assert sha256(ROOT/'models/arcface/buffalo_l'/filename)==digest
    selection=json.loads((INPUTS/'selection.json').read_text())
    assert selection['protocol_sha256']==sha256(PROTOCOL)
    assert selection['sources_sha256']==sha256(INPUTS/'sources.json')
    assert prior['selection']['selected_profile']=='multi_target'
    return prior


def calibrate(prior):
    protocol=json.loads(PROTOCOL.read_text())
    rows=[r for r in read_predictions(PRIOR/'predictions.csv') if r['method']=='N2' and r['condition'] in protocol['conditions']]
    assert len(rows)==5400
    selected,candidates=select_operating_point(rows,protocol['shots'],protocol['conditions'],protocol['target_successful_outsider_far'])
    lock={'protocol_sha256':sha256(PROTOCOL),'calibration_predictions_sha256':sha256(PRIOR/'predictions.csv'),
          'calibration_run_signature':prior['run_signature'],'confirmation_selection_sha256':sha256(INPUTS/'selection.json'),
          'confirmation_sources_sha256':sha256(INPUTS/'sources.json'),'algorithm_sha256':sha256(ROOT/'mufr/calibration.py'),
          'selected':selected,'candidates':candidates,'used_fresh_confirmation_scores':False,'used_mfr2':False}
    if (OUT/'operating_point.json').exists():assert json.loads((OUT/'operating_point.json').read_text())==lock
    else:save_json(OUT/'operating_point.json',lock)
    print('LOCKED:',selected['shots'],'enrollment images; cosine >=',selected['threshold'],flush=True)
    return lock


def initialize():
    global _engine
    from mufr.adaptation.inference import AdaptedInference
    _engine=AdaptedInference('multi_target')


def feature(job):
    import numpy as np
    from PIL import Image
    from mufr.adaptation.inference import failed
    if not job['input_path']:return job['job_id'],failed(job['generation_status'])
    rgb=np.asarray(Image.open(ROOT/job['input_path']).convert('RGB'))
    profile='multi_target' if job['input_kind']=='face_crop' else 'legacy640'
    return job['job_id'],_engine.feature(rgb,profile,job['input_kind'])


def infer(jobs,cache,workers):
    features={};pending=[]
    for job in jobs:
        path=cache/(key(job['job_id'])+'.json')
        if path.exists():features[job['job_id']]={'N2':json.loads(path.read_text())}
        else:pending.append(job)
    print('Cached',len(features),'pending',len(pending),flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for i,(job_id,value) in enumerate(pool.map(feature,pending,chunksize=2),1):
            features[job_id]={'N2':value};save_json(cache/(key(job_id)+'.json'),value)
            if i%150==0 or i==len(pending):print('Confirmation',i,'/',len(pending),flush=True)
    return features


def confirm(prior,lock,workers):
    from mufr.calibration_report import report
    protocol=json.loads(PROTOCOL.read_text())
    assert lock['protocol_sha256']==sha256(PROTOCOL)
    assert lock['algorithm_sha256']==sha256(ROOT/'mufr/calibration.py')
    assert lock['calibration_run_signature']==prior['run_signature']
    assert lock['calibration_predictions_sha256']==sha256(PRIOR/'predictions.csv')
    assert not lock['used_fresh_confirmation_scores'] and not lock['used_mfr2']
    assert lock['confirmation_selection_sha256']==sha256(INPUTS/'selection.json')
    assert lock['confirmation_sources_sha256']==sha256(INPUTS/'sources.json')
    metadata=json.loads((INPUTS/'metadata.json').read_text());assert metadata['protocol_sha256']==sha256(PROTOCOL)
    for name,field in [('index.json','index_sha256'),('sources.json','sources_sha256'),('selection.json','selection_sha256')]:
        assert sha256(INPUTS/name)==metadata[field]
    for name,digest in metadata['code_hashes'].items():assert sha256(ROOT/name)==digest
    jobs=json.loads((INPUTS/'index.json').read_text());assert len(jobs)==1950
    for j in jobs:
        if j['input_path']:assert sha256(ROOT/j['input_path'])==j['input_sha256']
    feature_profile={'inputs':metadata,'frozen_profile':prior['feature_profile'],'method':'N2_only',
                     'runner_sha256':sha256(Path(__file__)),
                     'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}}
    feature_signature=key(json.dumps(feature_profile,sort_keys=True));cache=OUT/'cache'/feature_signature;cache.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'mufr/calibration.py',ROOT/'mufr/calibration_report.py']
    config={'protocol':protocol,'protocol_sha256':sha256(PROTOCOL),'lock_sha256':sha256(OUT/'operating_point.json'),
            'lock':lock,'inputs':metadata,'feature_profile':feature_profile,'feature_signature':feature_signature,
            'code_hashes':{p.relative_to(ROOT).as_posix():sha256(p) for p in files}}
    config['run_signature']=key(json.dumps(config,sort_keys=True));save_json(OUT/'config.json',config)
    features=infer(jobs,cache,workers)
    selected=lock['selected'];settings=[('original',10,protocol['old_threshold']),
            ('shot_only',selected['shots'],protocol['old_threshold']),('calibrated',selected['shots'],selected['threshold'])]
    predictions=[];metrics=[];intervals={}
    for name,shots,threshold in settings:
        for condition in protocol['conditions']:
            rows,gallery=evaluate_all(jobs,features,'N2',condition,shots,threshold)
            for row in rows:row['setting']=name
            predictions.extend(rows);value=summarize(rows)
            metrics.append({'setting':name,'shots':shots,'threshold':threshold,'condition':condition,**value,'gallery':gallery})
            intervals[name+':'+condition]=clustered_interval(rows)
            print(name,condition,'correct',value['correct_identity_accept_rate'],'FAR',value['successful_outsider_far'],flush=True)
    for condition in protocol['conditions']:
        a=[p for p in predictions if p['setting']=='calibrated' and p['condition']==condition]
        b=[p for p in predictions if p['setting']=='original' and p['condition']==condition]
        intervals['calibrated-minus-original:'+condition]=clustered_interval(a,b)
    write_csv(OUT/'predictions.csv',predictions)
    save_json(OUT/'metrics.json',{'run_signature':config['run_signature'],'results':metrics,
             'fresh_empirical_target_met':all(r['successful_outsider_far'] is not None and r['successful_outsider_far']<=protocol['target_successful_outsider_far'] for r in metrics if r['setting']=='calibrated')})
    save_json(OUT/'intervals.json',intervals)
    report(OUT,config,metrics,predictions,jobs,features)
    print('Completed:',OUT/'report.html',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=('calibrate','confirm','all'),default='all');parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);prior=provenance()
    lock=calibrate(prior) if args.stage in ('calibrate','all') else json.loads((OUT/'operating_point.json').read_text())
    if args.stage in ('confirm','all'):confirm(prior,lock,args.workers)


if __name__=='__main__':main()
