"""Select held-out identities first; freeze all synthetic mask inputs before scoring."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json
from mufr.generalization.data import PROTOCOL, read_sources, select_sources

_detector = _predictor = _renderer = _output = None


def initialize(directory):
    global _detector, _predictor, _renderer, _output
    import dlib
    from mufr.arcface import ScrfdDetector
    from mufr.generalization.masks import MaskRenderer
    _detector = ScrfdDetector(ROOT / 'models/arcface/buffalo_l/det_10g.onnx')
    _predictor = dlib.shape_predictor(str(ROOT / 'models/shape_predictor_68_face_landmarks.dat'))
    _renderer = MaskRenderer(ROOT / 'data/mask_templates')
    _output = directory


def prepare_row(row):
    import dlib
    import numpy as np
    from PIL import Image
    from mufr.generalization.masks import STYLES
    rgb = np.asarray(Image.open(ROOT / row['path']).convert('RGB'))
    box, five, status = _detector.detect(rgb)
    original = {**row, 'condition': 'real_mask' if row['dataset'] == 'mfr2' and row['role'] == 'probe' else 'unmasked',
                'job_id': row['source_id'] + ':unmasked', 'input_path': row['path'],
                'input_sha256': row['sha256'], 'generation_status': 'not_applicable',
                'native_box': list(box) if box else None,
                'native_points': five.tolist() if five is not None else None, 'native_status': status}
    if original['condition'] == 'real_mask':
        original['job_id'] = row['source_id'] + ':real_mask'
    jobs = [original]
    if row['dataset'] != 'celeba_holdout' or row['role'] != 'probe':
        return jobs
    points = None
    if box is not None:
        top, right, bottom, left = box
        shape = _predictor(rgb, dlib.rectangle(left, top, right, bottom))
        points = [(shape.part(i).x, shape.part(i).y) for i in range(68)]
    for style in STYLES:
        job = {**original, 'condition': style, 'job_id': row['source_id'] + ':' + style,
               'input_path': None, 'input_sha256': None, 'generation_status': 'mask_generation_failed',
               'native_box': None, 'native_points': None, 'native_status': None}
        if points is not None:
            try:
                masked = _renderer.render(rgb, points, style, row['source_id'])
            except ValueError:
                job['generation_status'] = 'mask_geometry_failed'
            else:
                path = _output / 'masks' / (row['source_id'].replace(':', '_') + '_' + style + '.png')
                Image.fromarray(masked).save(path)
                job.update(input_path=path.relative_to(ROOT).as_posix(), input_sha256=sha256(path),
                           generation_status='ok')
        jobs.append(job)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/generalization_inputs')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--select-only', action='store_true')
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    directory = args.output.resolve()
    if (directory / 'sources.json').exists():
        rows, audit = read_sources(directory)
    else:
        rows, audit = select_sources(directory)
    print('Selection fixed:', dict(Counter((r['dataset'], r['role']) for r in rows)), flush=True)
    if args.select_only:
        return
    if (directory / 'metadata.json').exists() and not args.preview_only:
        metadata = json.loads((directory / 'metadata.json').read_text())
        if sha256(directory / 'index.json') != metadata['index_sha256']:
            raise ValueError('Frozen input index changed')
        print('Inputs already frozen:', metadata['jobs'], flush=True)
        return
    from mufr.generalization.masks import STYLES
    provenance = json.loads((ROOT / 'data/mask_templates/provenance.json').read_text())
    for name, digest in provenance['template_sha256'].items():
        if sha256(ROOT / 'data/mask_templates' / name) != digest:
            raise ValueError('Mask template changed')
    (directory / 'masks').mkdir(parents=True, exist_ok=True)
    cache = directory / 'preparation_cache'
    cache.mkdir(exist_ok=True)
    preparation = {'protocol': sha256(PROTOCOL), 'sources': sha256(directory / 'sources.json'),
                   'mask_assets': provenance, 'detector': sha256(ROOT / 'models/arcface/buffalo_l/det_10g.onnx'),
                   'landmarks': sha256(ROOT / 'models/shape_predictor_68_face_landmarks.dat'),
                   'code': {str(p.relative_to(ROOT)): sha256(p) for p in
                            [Path(__file__), ROOT / 'mufr/arcface.py', ROOT / 'mufr/generalization/masks.py']}}
    import hashlib
    signature = hashlib.sha256(json.dumps(preparation, sort_keys=True).encode()).hexdigest()
    cache = cache / signature
    cache.mkdir(exist_ok=True)
    if args.preview_only:
        selected = [r for r in rows if r['dataset'] == 'celeba_holdout' and r['role'] == 'probe'][::375][:6]
    else:
        selected = rows
    jobs, pending = [], []
    for row in selected:
        path = cache / (row['source_id'].replace(':', '_') + '.json')
        if path.exists():
            jobs.extend(json.loads(path.read_text()))
        else:
            pending.append(row)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(directory,)) as pool:
        for index, result in enumerate(pool.map(prepare_row, pending, chunksize=2), 1):
            save_json(cache / (result[0]['source_id'].replace(':', '_') + '.json'), result)
            jobs.extend(result)
            if index % 100 == 0:
                print(f'Prepared {index}/{len(pending)} sources', flush=True)
    order = {r['source_id']: i for i, r in enumerate(rows)}
    conditions = ['unmasked'] + list(STYLES) + ['real_mask']
    jobs.sort(key=lambda j: (order[j['source_id']], conditions.index(j['condition'])))
    if args.preview_only:
        from mufr.generalization.report import mask_preview
        mask_preview(directory / 'mask_preview.png', jobs)
        print('Preview:', directory / 'mask_preview.png', flush=True)
        return
    save_json(directory / 'index.json', jobs)
    metadata = {**preparation, 'preparation_signature': signature, 'jobs': len(jobs),
                'index_sha256': sha256(directory / 'index.json'),
                'selection_audit_sha256': sha256(directory / 'selection_audit.json'),
                'generation_status_counts': dict(Counter(j['generation_status'] for j in jobs)),
                'no_recognition_scores_used_for_selection_or_generation': True}
    save_json(directory / 'metadata.json', metadata)
    print(json.dumps({'jobs': len(jobs), 'generation': metadata['generation_status_counts']}), flush=True)


if __name__ == '__main__':
    main()
