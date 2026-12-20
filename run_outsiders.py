"""Evaluate a locked gallery on independent random and similarity-mined outsiders."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import prepare_adaptation as gen
from mufr.adaptation.inference import AdaptedInference
from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from run_pose import load, read

OUT = ROOT / 'results/outsiders'
PLAN = ROOT / 'docs/outsider_protocol.json'
P = read(PLAN)
POSE = ROOT / 'results/pose_matching'
OLD = ROOT / 'results/joint_calibration'
ENGINE = None


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Frozen inputs changed: {path}')
    else:
        save_json(path, value)


def sample():
    excluded = set(read(ROOT/'results/dlib_baseline/reserved_celeba_validation_ids.json'))
    excluded.update(read(ROOT/'results/generalization/selection_audit.json')['heldout_identities'])
    assert len(excluded) == 750
    files = defaultdict(list)
    for line in (ROOT/'data/celeba/identity_CelebA.txt').read_text().splitlines():
        filename, identity = line.split()
        files[int(identity)].append(filename)
    ids = sorted(i for i in files if i not in excluded and len(files[i]) >= 4)
    rng = random.Random(P['seed'])
    rng.shuffle(ids)
    rows = []
    for n, identity in enumerate(ids[:P['random'] + P['mining']]):
        names = sorted(files[identity])
        rng.shuffle(names)
        for k, filename in enumerate(names[:1 if n < P['random'] else 4]):
            path = ROOT/'data/celeba/img_align_celeba'/filename
            rows.append(dict(identity=identity, source_id='out_'+path.stem, role='probe',
                             pool='random' if n < P['random'] else 'mining', order=k,
                             control=n < P['tight_control'], path=str(path.relative_to(ROOT)), sha256=sha256(path)))
    hashes = {r['sha256'] for r in rows}
    assert len(hashes) == len(rows) == P['random'] + 4*P['mining']
    assert not hashes.intersection(r['sha256'] for r in read(POSE/'sources.json'))
    freeze(OUT/'sources.json', rows)
    freeze(OUT/'exclude_from_training.json', sorted(excluded | {r['identity'] for r in rows}))
    return rows


def initialize():
    global ENGINE
    gen.OUT = OUT
    gen.initialize()
    ENGINE = AdaptedInference('multi_target')


def extract(row):
    if row['pool']=='mining' and row['order']==0:
        views = [dict(view='raw', input_path=row['path'], input_sha256=row['sha256'])]
    else:
        views = [j for j in gen.source_views(row) if j['view']=='masked' or
                 (j['view']=='tight' and (row['control'] or row['pool']=='mining'))]
    results = []
    for v in views:
        status, vector = 'generation_failed', None
        if v['input_path']:
            rgb = np.asarray(Image.open(ROOT/v['input_path']).convert('RGB'))
            kind = 'frame' if v['view']=='raw' else 'face_crop'
            f = ENGINE.feature(rgb,'multi_target',kind)
            status, vector = f['status'], f['embedding']
        results.append(dict(view=v['view'], status=status, embedding=vector,
                            path=v['input_path'], digest=v['input_sha256']))
    save_json(OUT/'cache'/(row['source_id']+'.json'), results)


def run(pool, rows):
    def path(row):
        return OUT/'cache'/(row['source_id']+'.json')
    pending = [r for r in rows if not path(r).exists()]
    for n,_ in enumerate(pool.map(extract,pending,chunksize=3),1):
        if n%200==0 or n==len(pending):
            print('Extracted',n,'/',len(pending),flush=True)
    return [(r,v) for r in rows for v in read(path(r))]


def score(pairs, gallery, thresholds):
    output = []
    for row,v in pairs:
        record = dict(identity=row['identity'],source=row['source_id'],view=v['view'],status=v['status'])
        if v['status']=='ok':
            q = np.asarray(v['embedding'])
            assert q.shape==(512,) and abs(np.linalg.norm(q)-1)<1e-5
            scores = {i:np.sort(matrix @ q)[-3:] for i,matrix in gallery.items()}
            for method, threshold in thresholds.items():
                values = {i:float(s.mean() if method=='top3' else s[-1]) for i,s in scores.items()}
                best = max(values,key=values.get)
                record[method] = dict(employee=best, score=values[best], accepted=values[best]>=threshold)
        output.append(record)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    for d in ('cache','images'):
        (OUT/d).mkdir(parents=True,exist_ok=True)
    rows = sample()
    locked = read(POSE/'lock.json')['selected']
    assert locked['method']=='top3' and locked['margin']==0
    thresholds = dict(top3=locked['threshold'],max=read(OLD/'operating_point.json')['selected']['threshold'])
    config = read(OLD/'config.json')['feature_profile']['frozen_profile']
    for file,digest in config['models'].items():
        assert sha256(ROOT/'models/arcface/buffalo_l'/file)==digest
    for file,digest in config['code'].items():
        assert sha256(ROOT/file)==digest
    jobs = load('fresh')
    galleries = {}
    for view in ('tight','raw'):
        gallery = defaultdict(list)
        for j in jobs:
            if j['role']=='gallery' and j['view']==view and j['ok']:
                gallery[j['identity']].append(j['vec'])
        assert len(gallery)==30 and min(map(len,gallery.values()))>=3
        galleries[view] = {i:np.stack(gallery[i]) for i in sorted(gallery)}
    paths = [PLAN,Path(__file__),ROOT/'prepare_adaptation.py',POSE/'lock.json',OUT/'sources.json',
             ROOT/'mufr/generalization/masks.py',ROOT/'models/shape_predictor_68_face_landmarks.dat']
    freeze(OUT/'config.json',dict(thresholds=thresholds,models=config['models'],
           hashes={str(p.relative_to(ROOT)):sha256(p) for p in paths}))
    with ProcessPoolExecutor(args.workers,initializer=initialize) as pool:
        screening = run(pool,[r for r in rows if r['pool']=='mining' and not r['order']])
        ranked = score(screening,galleries['raw'],thresholds)
        valid = sorted((r for r in ranked if r['status']=='ok'),key=lambda r:(-r['top3']['score'],r['identity']))
        selected = [r['identity'] for r in valid[:P['hard']]]
        assert len(selected)==P['hard']
        freeze(OUT/'screen.json',dict(selected=selected,results=ranked))
        for name,subset in [('hard',[r for r in rows if r['identity'] in selected and r['order']]),
                            ('random',[r for r in rows if r['pool']=='random'])]:
            decisions = score(run(pool,subset),galleries['tight'],thresholds)
            save_json(OUT/(name+'.json'),decisions)
            print(name,len(decisions),flush=True)


if __name__=='__main__':
    main()
