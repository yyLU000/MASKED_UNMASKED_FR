"""Select crop handling on unused development identities, then confirm and regress."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path

from mufr.data import sha256,write_csv
from mufr.frozen_data import ROOT,save_json
from mufr.adaptation.detector import PROFILES,iou

OUT=ROOT/'results/detection_adaptation'
INPUTS=ROOT/'results/adaptation_inputs'
PROTOCOL=ROOT/'docs/detection_adaptation_protocol.json'
_detector=_engine=None


def key(value):return hashlib.sha256(value.encode()).hexdigest()


def init_detection():
    global _detector
    from mufr.adaptation.detector import CropAwareDetector
    _detector=CropAwareDetector()


def detect_job(job):
    import numpy as np
    from PIL import Image
    result={}
    if not job['input_path']:
        return job['job_id'],{p:{'status':'generation_failed','box':None,'points':None,'details':None} for p in PROFILES}
    rgb=np.asarray(Image.open(ROOT/job['input_path']).convert('RGB'))
    for profile in PROFILES:
        if job['input_kind']=='frame' and profile!='legacy640':
            result[profile]=result['legacy640'];continue
        box,points,status,details=_detector.detect(rgb,profile,job['input_kind'])
        result[profile]={'status':status,'box':list(box) if box else None,
                         'points':points.tolist() if points is not None else None,'details':details}
    return job['job_id'],result


def init_inference(profile):
    global _engine
    from mufr.adaptation.inference import AdaptedInference
    _engine=AdaptedInference(profile)


def infer_job(job):return job['job_id'],_engine.process(job)


def setup():
    metadata=json.loads((INPUTS/'metadata.json').read_text())
    assert sha256(PROTOCOL)==metadata['protocol_sha256']
    for filename,field in [('index.json','index_sha256'),('sources.json','sources_sha256'),('selection.json','selection_sha256')]:
        assert sha256(INPUTS/filename)==metadata[field]
    jobs=json.loads((INPUTS/'index.json').read_text())
    for job in jobs:
        if job['input_path']:assert sha256(ROOT/job['input_path'])==job['input_sha256']
    models=json.loads((ROOT/'models/arcface/buffalo_l/provenance.json').read_text())['sha256']
    prior=json.loads((ROOT/'results/generalization/config.json').read_text())
    assert models==prior['inference_profile']['models']
    for filename,digest in models.items():assert sha256(ROOT/'models/arcface/buffalo_l'/filename)==digest
    return jobs,metadata,models


def tune(jobs,metadata,models,workers):
    selected=[j for j in jobs if j['split']=='tuning']
    signature=key(json.dumps({'inputs':metadata,'model':models['det_10g.onnx'],
                             'detector_code':sha256(ROOT/'mufr/adaptation/detector.py')},sort_keys=True))
    cache=OUT/'tuning_cache'/signature;cache.mkdir(parents=True,exist_ok=True)
    results={};pending=[]
    for job in selected:
        path=cache/(key(job['job_id'])+'.json')
        if path.exists():results[job['job_id']]=json.loads(path.read_text())
        else:pending.append(job)
    with ProcessPoolExecutor(max_workers=workers,initializer=init_detection) as pool:
        for index,(job_id,result) in enumerate(pool.map(detect_job,pending,chunksize=2),1):
            results[job_id]=result;save_json(cache/(key(job_id)+'.json'),result)
            if index%40==0:print('Detection tuning',index,'/',len(pending),flush=True)
    metrics={}
    observations=[]
    for profile in PROFILES:
        cases=defaultdict(list)
        for job in selected:
            result=results[job['job_id']][profile]
            box=result['box'];target=job['target_xyxy']
            overlap=iou([box[3],box[0],box[1],box[2]],target) if box is not None and target else 0
            success=bool(result['status']=='ok' and target and overlap>=.3)
            wrong=bool(result['status']=='ok' and target and overlap<.3)
            record={'profile':profile,'job_id':job['job_id'],'view':job['view'],'status':result['status'],
                    'label_available':bool(target),'iou':overlap,'target_success':success,'wrong_target':wrong}
            observations.append(record);cases[job['view']].append(record)
        metrics[profile]={'by_view':{view:{'images':len(group),'labelled':sum(g['label_available'] for g in group),
                           'target_success':sum(g['target_success'] for g in group)/len(group),
                           'wrong_targets':sum(g['wrong_target'] for g in group)} for view,group in cases.items()}}
        metrics[profile]['selection_macro_success']=sum(metrics[profile]['by_view'][v]['target_success'] for v in ('tight','masked','decoy'))/3
        metrics[profile]['selection_wrong_targets']=sum(metrics[profile]['by_view'][v]['wrong_targets'] for v in ('tight','masked','decoy'))
    cost={'legacy640':1,'scale320':1,'pad640':1,'multi_target':3}
    chosen=max(PROFILES,key=lambda p:(metrics[p]['selection_macro_success'],-metrics[p]['selection_wrong_targets'],-cost[p],-PROFILES.index(p)))
    selection={'protocol_sha256':sha256(PROTOCOL),'input_index_sha256':metadata['index_sha256'],
               'detector_code_sha256':sha256(ROOT/'mufr/adaptation/detector.py'),
               'tuning_signature':signature,'selected_profile':chosen,'metrics':metrics,
               'selection_used_recognition_scores':False,'selection_used_mfr2':False}
    save_json(OUT/'selection.json',selection);write_csv(OUT/'tuning_observations.csv',observations)
    from mufr.adaptation.report import tuning_report
    tuning_report(OUT,selected,results,selection)
    print('PROFILE LOCKED:',chosen,json.dumps(metrics[chosen]),flush=True)
    return selection


def run_features(jobs,profile,cache,workers):
    features={};pending=[]
    for job in jobs:
        path=cache/(key(job['job_id'])+'.json')
        if path.exists():features[job['job_id']]=json.loads(path.read_text())
        else:pending.append(job)
    print('Cached',len(features),'pending',len(pending),flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=init_inference,initargs=(profile,)) as pool:
        for index,(job_id,result) in enumerate(pool.map(infer_job,pending,chunksize=2),1):
            features[job_id]=result;save_json(cache/(key(job_id)+'.json'),result)
            if index%100==0 or index==len(pending):print('Recognition',index,'/',len(pending),flush=True)
    return features


def evaluate_all(jobs,features,method,condition,shots,threshold):
    from mufr.generalization.evaluation import evaluate
    gallery_view=condition if condition in ('raw','real') else 'tight'
    selected=[{**j,'condition':j['view'],'mask_label':j['view']} for j in jobs
              if (j['role']=='gallery' and j['view']==gallery_view and j['gallery_order']<shots)
              or (j['role']=='probe' and j['view']==condition)]
    # Both N1 and N2 use normalized ArcFace vectors, so reuse the cosine branch only.
    adapted_features={j['job_id']:{'N1':features[j['job_id']][method]} for j in selected}
    predictions,gallery=evaluate(selected,adapted_features,'N1',condition,threshold)
    for row in predictions:row.update(method=method,shots=shots)
    return predictions,gallery


def confirm(jobs,metadata,models,selection,workers):
    import numpy as np
    from mufr.generalization.evaluation import summary,clustered_interval
    from mufr.adaptation.report import final_report
    assert selection['protocol_sha256']==sha256(PROTOCOL)
    assert selection['input_index_sha256']==metadata['index_sha256']
    assert selection['detector_code_sha256']==sha256(ROOT/'mufr/adaptation/detector.py')
    protocol=json.loads(PROTOCOL.read_text());profile=selection['selected_profile'];threshold=protocol['fixed_cosine_threshold']
    assert threshold==json.loads((ROOT/'results/generalization/config.json').read_text())['thresholds']['N1']
    cases=[j for j in jobs if j['split']=='confirmation']
    real=[j for j in json.loads((ROOT/'results/generalization_inputs/index.json').read_text()) if j['dataset']=='mfr2']
    real_jobs=[]
    for j in real:
        real_jobs.append({**j,'view':'real','input_kind':'face_crop','gallery_order':0,'split':'regression'})
    all_jobs=cases+real_jobs
    code=[ROOT/'mufr/adaptation/detector.py',ROOT/'mufr/adaptation/inference.py',ROOT/'mufr/arcface.py']
    feature_profile={'inputs':metadata['index_sha256'],'real_index':sha256(ROOT/'results/generalization_inputs/index.json'),
                     'selected_profile':profile,'models':models,'code':{p.relative_to(ROOT).as_posix():sha256(p) for p in code},
                     'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}}
    feature_signature=key(json.dumps(feature_profile,sort_keys=True));cache=OUT/'cache'/feature_signature;cache.mkdir(parents=True,exist_ok=True)
    config={'protocol':protocol,'inputs':metadata,'selection':selection,'feature_profile':feature_profile,
            'feature_signature':feature_signature,'code_hashes':{p.relative_to(ROOT).as_posix():sha256(p)
              for p in [Path(__file__)]+sorted((ROOT/'mufr/adaptation').glob('*.py'))}}
    signature=key(json.dumps(config,sort_keys=True));config['run_signature']=signature
    save_json(OUT/'config.json',config)
    features=run_features(all_jobs,profile,cache,workers)
    predictions=[];metrics=[];intervals={}
    for method in ('N1','N2'):
        for condition in ('raw','tight','masked'):
            for shots in protocol['shots']:
                current,gallery=evaluate_all(cases,features,method,condition,shots,threshold)
                value=summary(current);value['generation_failed_probes']=sum(r['generation_status']=='generation_failed' for r in current);predictions.extend(current)
                record={'dataset':'development_confirmation','method':method,'view':condition,'shots':shots,**value,'gallery':gallery}
                metrics.append(record);intervals[f'confirmation:{method}:{condition}:{shots}']=clustered_interval(current)
                print(method,condition,shots,{k:value[k] for k in ('coverage','correct_identity_accept_rate','outsider_false_accept_rate')},flush=True)
        current,gallery=evaluate_all(real_jobs,features,method,'real',1,threshold)
        value=summary(current);predictions.extend(current)
        metrics.append({'dataset':'mfr2_regression','method':method,'view':'real','shots':1,**value,'gallery':gallery})
        intervals[f'mfr2:{method}:real:1']=clustered_interval(current)
        print('MFR2 regression',method,{k:value[k] for k in ('coverage','correct_identity_accept_rate','outsider_false_accept_rate')},'registered',gallery['successful_templates'],flush=True)
    for condition in ('raw','tight','masked','real'):
        for shots in ([1] if condition=='real' else protocol['shots']):
            group=[r for r in predictions if r['condition']==condition and r['shots']==shots]
            intervals[f'N2-minus-N1:{condition}:{shots}']=clustered_interval([r for r in group if r['method']=='N2'],[r for r in group if r['method']=='N1'])
    write_csv(OUT/'predictions.csv',predictions)
    save_json(OUT/'metrics.json',{'run_signature':signature,'results':metrics})
    save_json(OUT/'intervals.json',intervals)
    write_csv(OUT/'comparison.csv',[{k:r[k] for k in ('dataset','method','view','shots','coverage','correct_identity_accept_rate','outsider_false_accept_rate','successful_outsider_far')}|{'registered_templates':r['gallery']['successful_templates']} for r in metrics])
    final_report(OUT,config,metrics,predictions,all_jobs,features)
    for name,digest in models.items():assert sha256(ROOT/'models/arcface/buffalo_l'/name)==digest
    print('Completed, weights and threshold unchanged:',OUT/'report.html',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=('tune','evaluate','all'),default='all');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    jobs,metadata,models=setup()
    if args.stage in ('tune','all'):selection=tune(jobs,metadata,models,args.workers)
    else:selection=json.loads((OUT/'selection.json').read_text())
    if args.stage in ('evaluate','all'):confirm(jobs,metadata,models,selection,args.workers)


if __name__=='__main__':main()
