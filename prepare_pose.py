"""Build a separate, fixed CelebA cohort using the same crop and mask generator."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import random

import prepare_adaptation as generator
from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json

OUT = ROOT / 'results/pose_matching'
PLAN = ROOT / 'docs/pose_matching.json'


def read(path):
    return json.loads(path.read_text())


def init():
    generator.OUT = OUT
    generator.initialize()


def main():
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    prior = read(ROOT / 'results/calibration_inputs/selection.json')
    reserved = set(read(ROOT / 'results/dlib_baseline/reserved_celeba_validation_ids.json'))
    excluded = set(prior['selected_ids'] + prior['excluded_previously_used'] + prior['excluded_test_ids'])
    files = defaultdict(list)
    for line in (ROOT / 'data/celeba/identity_CelebA.txt').read_text().splitlines():
        name, identity = line.split()
        files[int(identity)].append(name)
    ids = sorted(i for i in reserved - excluded if len(files[i]) >= 15)
    rng = random.Random(read(PLAN)['seed'])
    rng.shuffle(ids)
    assert len(ids) >= 50
    rows = []
    for i, identity in enumerate(ids[:50]):
        names = sorted(files[identity])
        rng.shuffle(names)
        for k, name in enumerate(names[:15]):
            path = ROOT / 'data/celeba/img_align_celeba' / name
            rows.append(dict(identity=f'pose:{identity}', source_id=f'pose:{identity}:{path.stem}',
                             employee=i < 30, role='gallery' if i < 30 and k < 10 else 'probe',
                             path=str(path.relative_to(ROOT)), sha256=sha256(path), gallery_order=k,
                             dataset='celeba_pose', episode='fresh', split='fresh'))
    assert len({r['sha256'] for r in rows}) == 750
    manifest = OUT / 'sources.json'
    if manifest.exists():
        assert read(manifest) == rows
    save_json(manifest, rows)
    if (OUT / 'index.json').exists():
        return
    with ProcessPoolExecutor(4, initializer=init) as pool:
        jobs = [j for group in pool.map(generator.source_views, rows, chunksize=4) for j in group]
    assert len(jobs) == 1950
    save_json(OUT / 'index.json', jobs)
    print('Prepared', len(jobs))


if __name__ == '__main__':
    main()
