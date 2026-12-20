"""Recompute aligned crops from the frozen study, caching E1 and E2 together."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image
from mufr.adaptation.inference import AdaptedInference
from mufr.arcface import align_rgb
from mufr.data import sha256
from mufr.frozen_data import ROOT,save_json
from mufr.upper_face import occlude,eye_descriptor
from run_pose import read,load
from run_incremental import collect,BASE,PLAN
from run_detection_adaptation import key

OUT = ROOT/'results/upper_face'
PROTOCOL = ROOT/'docs/upper_face_protocol.json'


def init():
    global engine
    cv2.setNumThreads(1)
    engine = AdaptedInference('multi_target')


def manifest():
    gallery, rows = collect()
    groups = {(source,v):g for g,_,v,source,_ in rows}
    items = []
    for cohort in read(PLAN)['order']:
        for j in load(cohort):
            if j['view'] not in ('tight','masked') or not j['ok']:
                continue
            source,v = j['source_id'],j['view']
            items.append(dict(source=source,view=v,identity=int(j['identity'].split(':')[-1]),
                              group='gallery' if j['role']=='gallery' else groups[source,v],
                              path=j['input_path'],digest=j['input_sha256']))
    for r in read(BASE/'sources.json'):
        source = r['source_id']
        if (source,'masked') not in groups:
            continue
        for v in read(BASE/'cache'/(source+'.json')):
            if v['status']=='ok':
                items.append(dict(source=source,view=v['view'],identity=r['identity'],
                                  group=groups[source,v['view']],path=v['path'],digest=v['digest']))
    assert len(items)==sum(map(len,gallery.values()))+sum(r[-1] is not None for r in rows)
    assert len({j['path'] for j in items})==len(items)
    return items


def extract(j):
    image = np.asarray(Image.open(ROOT/j['path']).convert('RGB'))
    _,points,status,_ = engine.detector.detect(image,'multi_target','face_crop')
    if status!='ok':
        raise ValueError((j['path'],status))
    crop,_ = align_rgb(image,points)
    return engine.encoder.encode_crop(occlude(crop)),eye_descriptor(crop),points


def main():
    OUT.mkdir(exist_ok=True)
    models = read(BASE/'config.json')['models']
    for name,digest in models.items():
        assert sha256(ROOT/'models/arcface/buffalo_l'/name)==digest
    items = manifest()
    for j in items:
        assert sha256(ROOT/j['path'])==j['digest']
    save_json(OUT/'manifest.json',items)
    files = [PROTOCOL,Path(__file__),ROOT/'mufr/upper_face.py',ROOT/'mufr/arcface.py',
             ROOT/'mufr/adaptation/detector.py',OUT/'manifest.json']
    config = dict(models=models,hashes={str(f.relative_to(ROOT)):sha256(f) for f in files})
    cache = OUT/key(json.dumps(config,sort_keys=True))
    cache.mkdir(exist_ok=True)
    print('Inputs',len(items),flush=True)
    with ProcessPoolExecutor(5,initializer=init) as pool:
        for start in range(0,len(items),200):
            path = cache/f'{start}.npz'
            if not path.exists():
                values = list(pool.map(extract,items[start:start+200],chunksize=4))
                upper,eye,points = map(np.stack,zip(*values))
                np.savez(cache/'tmp.npz',upper=upper,eye=eye,points=points)
                (cache/'tmp.npz').replace(path)
            print(min(start+200,len(items)),flush=True)
    save_json(OUT/'config.json',dict(**config,cache=cache.name))


if __name__=='__main__':
    main()
