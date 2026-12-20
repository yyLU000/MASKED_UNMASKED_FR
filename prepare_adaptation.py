"""Freeze unused validation identities and synthetic tight-crop development inputs."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

from mufr.data import sha256
from mufr.frozen_data import ROOT,save_json

OUT=ROOT/'results/adaptation_inputs'
PROTOCOL=ROOT/'docs/detection_adaptation_protocol.json'
_predictor=_renderer=None


def initialize():
    global _predictor,_renderer
    import dlib
    from mufr.generalization.masks import MaskRenderer
    _predictor=dlib.shape_predictor(str(ROOT/'models/shape_predictor_68_face_landmarks.dat'))
    _renderer=MaskRenderer(ROOT/'data/mask_templates')


def source_views(row):
    import cv2,dlib,face_recognition
    import numpy as np
    from PIL import Image
    from mufr.arcface import align_rgb,standard_five
    from mufr.preprocess import Preprocessor
    rgb=np.asarray(Image.open(ROOT/row['path']).convert('RGB'))
    box,status=Preprocessor.detect(rgb)
    base={**row,'view':'raw','job_id':row['source_id']+':raw','input_path':row['path'],
          'input_sha256':row['sha256'],'input_kind':'frame','generation_status':'not_applicable',
          'target_xyxy':[box[3],box[0],box[1],box[2]] if box else None}
    jobs=[base]
    if box:
        top,right,bottom,left=box
        shape=_predictor(rgb,dlib.rectangle(left,top,right,bottom))
        points=np.array([(shape.part(i).x,shape.part(i).y) for i in range(68)],dtype=np.float32)
        _,matrix=align_rgb(rgb,standard_five(shape));matrix=matrix*(160/112)
        corners=np.array([[[left,top],[right,top],[right,bottom],[left,bottom]]],dtype=np.float32)
        transformed=cv2.transform(corners,matrix)[0]
        target=[float(max(0,transformed[:,0].min())),float(max(0,transformed[:,1].min())),
                float(min(159,transformed[:,0].max())),float(min(159,transformed[:,1].max()))]
        tight=cv2.warpAffine(rgb,matrix,(160,160),borderValue=0)
        masked=_renderer.render(rgb,points,'surgical',row['source_id'])
        masked=cv2.warpAffine(masked,matrix,(160,160),borderValue=0)
    else:
        tight=masked=target=None
    for view,image in [('tight',tight),('masked',masked)]:
        if row['role']=='gallery' and view=='masked':continue
        path=OUT/'images'/(row['source_id'].replace(':','_')+'_'+view+'.png')
        job={**row,'view':view,'job_id':row['source_id']+':'+view,'input_kind':'face_crop',
             'generation_status':'ok' if image is not None else 'generation_failed',
             'input_path':None,'input_sha256':None,'target_xyxy':target}
        if image is not None:
            Image.fromarray(image).save(path)
            job.update(input_path=path.relative_to(ROOT).as_posix(),input_sha256=sha256(path))
        jobs.append(job)
    return jobs


def main():
    if (OUT/'metadata.json').exists():
        m=json.loads((OUT/'metadata.json').read_text())
        assert sha256(PROTOCOL)==m['protocol_sha256']
        assert sha256(OUT/'index.json')==m['index_sha256']
        print('Verified existing adaptation inputs',m['jobs']);return
    protocol=json.loads(PROTOCOL.read_text())
    reserved=set(json.loads((ROOT/'results/dlib_baseline/reserved_celeba_validation_ids.json').read_text()))
    old=json.loads((ROOT/'results/arcface_inputs/index.json').read_text())
    used={int(r['identity'].split(':')[1]) for r in old if r['dataset']=='celeba_validation'}
    test=set(json.loads((ROOT/'results/generalization/selection_audit.json').read_text())['heldout_identities'])
    identities=defaultdict(list)
    for line in (ROOT/'data/celeba/identity_CelebA.txt').read_text().splitlines():
        filename,identity=line.split();identities[int(identity)].append(filename)
    candidates=sorted(i for i in reserved-used if len(identities[i])>=15)
    rng=random.Random(protocol['seed']);rng.shuffle(candidates)
    chosen=candidates[:70];assert len(chosen)==70 and not set(chosen)&(used|test)
    rows=[]
    for index,identity in enumerate(chosen):
        filenames=sorted(identities[identity]);rng.shuffle(filenames)
        split='tuning' if index<20 else 'confirmation'
        employee=index-20<30 if split=='confirmation' else True
        for number,filename in enumerate(filenames[:3 if split=='tuning' else 15]):
            path=ROOT/'data/celeba/img_align_celeba'/filename
            rows.append({'dataset':'adaptation_'+split,'episode':split,'identity':f'dev:{identity}',
                         'source_id':f'dev:{identity}:{path.stem}','path':path.relative_to(ROOT).as_posix(),
                         'sha256':sha256(path),'split':split,'employee':employee,
                         'role':'gallery' if split=='confirmation' and employee and number<10 else 'probe',
                         'gallery_order':number})
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
    save_json(OUT/'sources.json',rows)
    save_json(OUT/'selection.json',{'tuning_ids':chosen[:20],'confirmation_ids':chosen[20:],
                                  'prior_validation_ids':sorted(used),'excluded_test_ids':sorted(test),
                                  'seed':protocol['seed'],'selected_before_inference':True})
    jobs=[]
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:
        for index,result in enumerate(pool.map(source_views,rows,chunksize=3),1):
            jobs.extend(result)
            if index%100==0:print('Prepared',index,'/',len(rows),flush=True)
    from PIL import Image
    import numpy as np
    tuning_tight=[j for j in jobs if j['split']=='tuning' and j['view']=='tight']
    for index,job in enumerate(tuning_tight):
        row={**job,'view':'decoy','job_id':job['source_id']+':decoy','target_xyxy':None}
        if job['input_path']:
            other=next(j for j in tuning_tight[index+1:]+tuning_tight[:index]
                       if j['identity']!=job['identity'] and j['input_path'])
            image=Image.new('RGB',(192,192),(90,90,90))
            image.paste(Image.open(ROOT/job['input_path']).convert('RGB'),(16,16))
            image.paste(Image.open(ROOT/other['input_path']).convert('RGB').resize((20,20)),(0,172))
            path=OUT/'images'/(job['source_id'].replace(':','_')+'_decoy.png');image.save(path)
            box=np.array(job['target_xyxy'])+16
            row.update(input_path=path.relative_to(ROOT).as_posix(),input_sha256=sha256(path),
                       target_xyxy=box.tolist(),decoy_identity=other['identity'])
        jobs.append(row)
    save_json(OUT/'index.json',jobs)
    paths=[Path(__file__),ROOT/'mufr/arcface.py',ROOT/'mufr/generalization/masks.py']
    save_json(OUT/'metadata.json',{'protocol_sha256':sha256(PROTOCOL),'index_sha256':sha256(OUT/'index.json'),
          'sources_sha256':sha256(OUT/'sources.json'),'selection_sha256':sha256(OUT/'selection.json'),
          'jobs':len(jobs),'code_hashes':{p.relative_to(ROOT).as_posix():sha256(p) for p in paths},
          'geometry_labels':'HOG/68-point pseudo boxes projected through known transforms, not human ground truth',
          'generation':dict(Counter(j['generation_status'] for j in jobs))})
    from mufr.adaptation.report import development_preview
    development_preview(OUT/'preview',jobs)
    print('Prepared all',len(jobs),'jobs; no recognition scores used',flush=True)


if __name__=='__main__':main()
