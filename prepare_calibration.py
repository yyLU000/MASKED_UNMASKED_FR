"""Reserve fresh identities before calibration, then reproduce the frozen image views."""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

from mufr.data import sha256
from mufr.frozen_data import ROOT,save_json
import prepare_adaptation as generation

OUT=ROOT/'results/calibration_inputs'
PROTOCOL=ROOT/'docs/joint_calibration_protocol.json'


def initialize():
    # Configure the existing generator in each worker; its algorithm stays unchanged.
    generation.OUT=OUT
    generation.initialize()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest-only',action='store_true');args=parser.parse_args()
    protocol=json.loads(PROTOCOL.read_text());OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'sources.json').exists():
        reserved=set(json.loads((ROOT/'results/dlib_baseline/reserved_celeba_validation_ids.json').read_text()))
        prior=json.loads((ROOT/'results/adaptation_inputs/selection.json').read_text())
        excluded=set(prior['tuning_ids']+prior['confirmation_ids']+prior['prior_validation_ids'])
        test=set(prior['excluded_test_ids']);assert not reserved&test
        images=defaultdict(list)
        for line in (ROOT/'data/celeba/identity_CelebA.txt').read_text().splitlines():
            filename,identity=line.split();images[int(identity)].append(filename)
        candidates=sorted(i for i in reserved-excluded if len(images[i])>=15)
        rng=random.Random(protocol['seed']);rng.shuffle(candidates);chosen=candidates[:50];assert len(chosen)==50
        rows=[]
        for i,identity in enumerate(chosen):
            filenames=sorted(images[identity]);rng.shuffle(filenames)
            for order,filename in enumerate(filenames[:15]):
                path=ROOT/'data/celeba/img_align_celeba'/filename
                rows.append({'dataset':'calibration_confirmation','episode':'fresh01','split':'fresh_confirmation',
                     'identity':f'calib_confirm:{identity}','source_id':f'calib_confirm:{identity}:{path.stem}',
                     'path':path.relative_to(ROOT).as_posix(),'sha256':sha256(path),'employee':i<30,
                     'role':'gallery' if i<30 and order<10 else 'probe','gallery_order':order})
        save_json(OUT/'sources.json',rows)
        save_json(OUT/'selection.json',{'selected_ids':chosen,'excluded_previously_used':sorted(excluded),
                  'excluded_test_ids':sorted(test),'protocol_sha256':sha256(PROTOCOL),'seed':protocol['seed'],
                  'sources_sha256':sha256(OUT/'sources.json')})
    rows=json.loads((OUT/'sources.json').read_text());selection=json.loads((OUT/'selection.json').read_text())
    assert selection['protocol_sha256']==sha256(PROTOCOL) and selection['sources_sha256']==sha256(OUT/'sources.json')
    for row in rows:assert sha256(ROOT/row['path'])==row['sha256']
    if args.manifest_only:print('Reserved 50 fresh identities /750 source images; no recognition scores used');return
    if (OUT/'metadata.json').exists():
        metadata=json.loads((OUT/'metadata.json').read_text());assert metadata['protocol_sha256']==sha256(PROTOCOL)
        assert metadata['index_sha256']==sha256(OUT/'index.json');print('Verified existing confirmation inputs');return
    (OUT/'images').mkdir(exist_ok=True);jobs=[]
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:
        for index,result in enumerate(pool.map(generation.source_views,rows,chunksize=3),1):
            jobs.extend(result)
            if index%150==0:print('Prepared',index,'/',len(rows),flush=True)
    save_json(OUT/'index.json',jobs)
    files=[Path(__file__),ROOT/'prepare_adaptation.py',ROOT/'mufr/arcface.py',ROOT/'mufr/generalization/masks.py']
    save_json(OUT/'metadata.json',{'protocol_sha256':sha256(PROTOCOL),'sources_sha256':sha256(OUT/'sources.json'),
             'selection_sha256':sha256(OUT/'selection.json'),'index_sha256':sha256(OUT/'index.json'),
             'code_hashes':{p.relative_to(ROOT).as_posix():sha256(p) for p in files},'jobs':len(jobs),
             'generation':dict(Counter(j['generation_status'] for j in jobs))})
    print('Prepared',len(jobs),'fixed confirmation views',flush=True)


if __name__=='__main__':main()
