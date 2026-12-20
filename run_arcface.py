"""Frozen ArcFace study on immutable baseline inputs; --smoke runs M1 only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter
import sys

from mufr.data import sha256, write_csv
from mufr.frozen_data import ROOT, load_frozen, save_json

_processor = None


def initialize(model_dir):
    global _processor
    from mufr.experiments import ExperimentProcessor
    _processor = ExperimentProcessor(model_dir)


def process_row(row):
    return row['source_id'], _processor.process(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'results/arcface_inputs')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/arcface_study')
    parser.add_argument('--models', type=Path, default=ROOT / 'models/arcface/buffalo_l')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--target-far', type=float, default=0.01)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.target_far < 1:
        parser.error('Require workers >= 1 and 0 <= target-far < 1')
    rows, inputs = load_frozen(args.inputs)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_dir = args.models.resolve()
    provenance = json.loads((model_dir / 'provenance.json').read_text())
    for name, digest in provenance['sha256'].items():
        if sha256(model_dir / name) != digest:
            raise ValueError('Model file changed: ' + name)
    vendor = ROOT / 'mufr/vendor/insightface'
    notice = json.loads((vendor / 'NOTICE.json').read_text())
    for name, digest in notice['sha256'].items():
        if sha256(vendor / name) != digest:
            raise ValueError('Pinned upstream source changed: ' + name)
    from mufr.experiments import ARMS, CONTROLLED_ARMS
    from mufr.evaluate import select_threshold, summarize
    from mufr.study import apply_threshold, identity_bootstrap, match
    from mufr.preprocess import MODES
    code = [Path(__file__)] + sorted((ROOT / 'mufr').glob('*.py'))
    code += sorted((ROOT / 'mufr/vendor/insightface').glob('*'))
    config = {'inputs': inputs, 'models': provenance, 'target_validation_far': args.target_far,
              'runtime': 'CPUExecutionProvider; sequential ONNX, one thread per worker',
              'detector': {'input_size': [640, 640], 'threshold': 0.5, 'nms': 0.4,
                           'selection': 'exactly one face; native N1 has no controlled-box mode'},
              'score': 'higher is better; cosine for ArcFace, negative Euclidean for dlib',
              'calibration': 'successful masked_redetected validation outsiders; shared within each arm',
              'gallery': 'intersection across C00,C01,C10,C11 for controlled arms; native own for N1',
              'code_hashes': {p.relative_to(ROOT).as_posix(): sha256(p) for p in code if p.is_file()},
              'requirements_sha256': sha256(ROOT / 'requirements-arcface.txt'),
              'dependency_lock_sha256': sha256(ROOT / 'requirements-arcface-lock.txt'),
              'versions': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
              'python': sys.version}
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config['run_signature'] = signature
    cache = output / 'cache' / signature
    cache.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        initialize(model_dir)
        selected = [next(r for r in rows if r['dataset'] == dataset and r['role'] == role)
                    for dataset in ('gt_test', 'celeba_validation') for role in ('gallery', 'probe')]
        import numpy as np
        features = {}
        for row in selected:
            source_id, result = process_row(row)
            repeated = _processor.process(row)
            for arm in ARMS:
                for mode, feature in result['features'][arm].items():
                    if feature['status'] == 'ok':
                        vector = feature['embedding']
                        assert np.allclose(vector, repeated['features'][arm][mode]['embedding'], atol=1e-6)
                        if arm in ('C01', 'C11', 'N1'):
                            assert np.isclose(np.linalg.norm(vector), 1, atol=1e-5)
            features[source_id] = result
            save_json(cache / (source_id.replace(':', '_') + '.json'), result)
            print(source_id, {arm: {mode: f['status'] for mode, f in value.items()}
                              for arm, value in result['features'].items()}, flush=True)
        save_json(output / 'smoke.json', {'signature': signature,
                                         'model_contract': _processor.arcface.contract,
                                         'model_load_seconds': _processor.model_load_seconds,
                                         'repeat_inference_equal': True})
        from mufr.study_report import previews
        previews(output / 'smoke_previews', selected, features)
        for name, digest in provenance['sha256'].items():
            assert sha256(model_dir / name) == digest
        print('M1 passed: finite normalized embeddings, repeat inference, unchanged weights', flush=True)
        return

    save_json(output / 'config.json', config)
    features, pending = {}, []
    for row in rows:
        path = cache / (row['source_id'].replace(':', '_') + '.json')
        if path.exists():
            features[row['source_id']] = json.loads(path.read_text())
        else:
            pending.append(row)
    print(f'Cached {len(features)}; processing {len(pending)} sources', flush=True)
    start = perf_counter()

    def consume(results):
        for index, (source_id, result) in enumerate(results, 1):
            features[source_id] = result
            save_json(cache / (source_id.replace(':', '_') + '.json'), result)
            if index % 50 == 0 or index == len(pending):
                print(f'Processed {index}/{len(pending)}', flush=True)
    if pending:
        if args.workers == 1:
            initialize(model_dir)
            consume(map(process_row, pending))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                     initargs=(model_dir,)) as executor:
                consume(executor.map(process_row, pending, chunksize=2))
    extraction_seconds = perf_counter() - start
    common_gallery = {r['source_id'] for r in rows if r['role'] == 'gallery'
                      and all(features[r['source_id']]['features'][arm]['unmasked']['status'] == 'ok'
                              for arm in CONTROLLED_ARMS)}
    write_csv(output / 'common_gallery.csv', [r for r in rows if r['source_id'] in common_gallery])
    metrics = {'run_signature': signature, 'conditions': {}, 'notes': [
        'All probes retained; failed probes reject. Gallery fixed per arm and shared across modes.',
        'N1 has no controlled-box mode; no oracle landmarks used for masked inference.',
        'Membership ROC/EER are successful-probe diagnostics, not pairwise verification.',
        'Identity bootstrap conditions on fixed galleries and validation thresholds.',
        'GT has already informed development; this is a development benchmark, not a fresh sealed test.']}
    all_predictions, table, bootstrap = [], [], {}
    for arm in ARMS:
        arm_metrics, arm_predictions = {}, {}
        gallery = common_gallery if arm in CONTROLLED_ARMS else None
        validation_rows = [r for r in rows if r['dataset'] == 'celeba_validation']
        calibration, _ = match(validation_rows, features, arm, 'masked_redetected', gallery)
        threshold = -select_threshold(calibration, args.target_far)
        for mode in (('unmasked', 'masked_redetected') if arm == 'N1' else MODES):
            arm_metrics[mode] = {}
            for dataset in ('celeba_validation', 'gt_test'):
                predictions, enrollment = match([r for r in rows if r['dataset'] == dataset],
                                                 features, arm, mode, gallery)
                predictions = apply_threshold(predictions, threshold)
                summary = summarize(predictions)
                employees = [r for r in predictions if r['employee']]
                outsiders = [r for r in predictions if not r['employee']]
                summary.update(employee_coverage=sum(r['status'] == 'ok' for r in employees) / len(employees),
                               outsider_coverage=sum(r['status'] == 'ok' for r in outsiders) / len(outsiders),
                               gallery=enrollment)
                arm_metrics[mode][dataset] = summary
                all_predictions.extend(predictions)
                if dataset == 'gt_test':
                    arm_predictions[mode] = predictions
                    bootstrap[arm + ':' + mode] = identity_bootstrap(predictions)
                    table.append({'arm': arm, 'mode': mode, 'threshold_score': threshold,
                                  **{k: summary[k] for k in ('coverage', 'employee_coverage', 'outsider_coverage',
                                      'employee_accept_rate', 'correct_identity_accept_rate',
                                      'outsider_false_accept_rate', 'successful_outsider_far')}})
            print(arm, mode, {k: arm_metrics[mode]['gt_test'][k] for k in
                               ('coverage', 'correct_identity_accept_rate', 'outsider_false_accept_rate')}, flush=True)
        metrics['conditions'][arm] = {'threshold_score': threshold, 'modes': arm_metrics}
    write_csv(output / 'predictions.csv', all_predictions)
    write_csv(output / 'comparison.csv', table)
    processing = [{key: row[key] for key in ('source_id', 'dataset', 'identity', 'role', 'path')} |
                  {'arm': arm, 'mode': mode, 'status': feature['status'],
                   'box': json.dumps(feature['box']), 'landmarks': json.dumps(feature['landmarks']),
                   'transform': json.dumps(feature['transform'])}
                  for row in rows for arm in ARMS
                  for mode, feature in sorted(features[row['source_id']]['features'][arm].items())]
    write_csv(output / 'processing.csv', processing)
    for candidate, reference in [('C01', 'C00'), ('C10', 'C00'), ('C11', 'C00'), ('N1', 'C11')]:
        chosen = [r for r in all_predictions if r['dataset'] == 'gt_test' and r['mode'] == 'masked_redetected']
        bootstrap[candidate + '-minus-' + reference] = identity_bootstrap(
            [r for r in chosen if r['arm'] == candidate], [r for r in chosen if r['arm'] == reference])
    save_json(output / 'metrics.json', metrics)
    save_json(output / 'bootstrap.json', bootstrap)
    timings = {'feature_extraction_wall_seconds_this_invocation': extraction_seconds,
               'pending_images_this_invocation': len(pending),
               'worker_model_load_seconds': sorted({r['worker_model_load_seconds'] for r in features.values()}),
               'per_image_stages_ms': {key: result['timings_ms'] for key, result in features.items()},
               'note': 'HOG unmasked boxes are frozen; controlled modes reuse boxes. Stage times exclude model loading and disk IO.'}
    save_json(output / 'timings.json', timings)
    from mufr.study_report import build_report
    build_report(output, rows, features, metrics, all_predictions, table, bootstrap)
    for name, digest in provenance['sha256'].items():
        if sha256(model_dir / name) != digest:
            raise ValueError('Model weights changed during inference')
    print('M2/M3 finished; weights unchanged. Report:', output / 'report.html', flush=True)


if __name__ == '__main__':
    main()
