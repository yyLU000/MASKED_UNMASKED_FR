"""Run the preregistered held-out and real-mask evaluation with frozen thresholds."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path

from mufr.data import sha256, write_csv
from mufr.frozen_data import ROOT, save_json
from mufr.generalization.data import PROTOCOL, read_sources

_engine = None


def initialize():
    global _engine
    from mufr.generalization.inference import Inference
    _engine = Inference()


def process_job(job):
    return job['job_id'], _engine.process(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'results/generalization_inputs')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/generalization')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    inputs = args.inputs.resolve()
    sources, audit = read_sources(inputs)
    metadata = json.loads((inputs / 'metadata.json').read_text())
    if sha256(inputs / 'sources.json') != metadata['sources']:
        raise ValueError('Selected source manifest changed after input freezing')
    if sha256(inputs / 'selection_audit.json') != metadata['selection_audit_sha256']:
        raise ValueError('Selection audit changed after input freezing')
    if sha256(PROTOCOL) != metadata['protocol']:
        raise ValueError('Protocol changed after input freezing')
    for path in ('mufr/arcface.py', 'mufr/generalization/masks.py'):
        if sha256(ROOT / path) != metadata['code'][path]:
            raise ValueError('Input preparation or detector contract changed: ' + path)
    if sha256(inputs / 'index.json') != metadata['index_sha256']:
        raise ValueError('Frozen inputs were changed')
    jobs = json.loads((inputs / 'index.json').read_text())
    for job in jobs:
        if job['input_path'] and sha256(ROOT / job['input_path']) != job['input_sha256']:
            raise ValueError('Input image changed: ' + job['job_id'])
    protocol = json.loads(PROTOCOL.read_text())
    prior_metrics = json.loads((ROOT / 'results/arcface_study/metrics.json').read_text())
    baseline = json.loads((ROOT / 'results/dlib_baseline/config.json').read_text())
    assert prior_metrics['run_signature'] == protocol['prior_arcface_signature']
    assert prior_metrics['conditions']['N1']['threshold_score'] == protocol['n1_cosine_threshold']
    assert baseline['run_signature'] == json.loads((ROOT / 'results/dlib_baseline/metrics.json').read_text())['run_signature']
    assert json.loads((ROOT / 'results/dlib_baseline/metrics.json').read_text())['threshold'] == protocol['r0_distance_threshold']
    import face_recognition_models
    model_dir = ROOT / 'models/arcface/buffalo_l'
    model_hashes = json.loads((model_dir / 'provenance.json').read_text())['sha256']
    prior_config = json.loads((ROOT / 'results/arcface_study/config.json').read_text())
    assert model_hashes == prior_config['models']['sha256']
    assert metadata['detector'] == model_hashes['det_10g.onnx']
    for name, digest in model_hashes.items():
        if sha256(model_dir / name) != digest:
            raise ValueError('Model changed: ' + name)
    dlib_path = Path(face_recognition_models.face_recognition_model_location())
    assert sha256(dlib_path) == baseline['model_hashes']['embedding']
    five_path = Path(face_recognition_models.pose_predictor_five_point_model_location())
    assert sha256(five_path) == baseline['model_hashes']['alignment']
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    core_paths = [ROOT / 'mufr/generalization/inference.py', ROOT / 'mufr/arcface.py', ROOT / 'mufr/preprocess.py',
                  ROOT / 'mufr/vendor/insightface/scrfd.py']
    profile = {'input_index_sha256': metadata['index_sha256'], 'models': model_hashes,
               'dlib_embedding': sha256(dlib_path), 'dlib_five_points': sha256(five_path), 'packages': packages,
               'core_code_hashes': {p.relative_to(ROOT).as_posix(): sha256(p) for p in core_paths},
               'runtime': 'CPUExecutionProvider; one ONNX thread per worker; frozen native boxes cached only for the same exact image'}
    feature_signature = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    all_code = [Path(__file__)] + sorted((ROOT / 'mufr/generalization').glob('*.py'))
    config = {'protocol': protocol, 'protocol_sha256': sha256(PROTOCOL), 'inputs': metadata,
              'selection': audit, 'inference_profile': profile, 'feature_signature': feature_signature,
              'code_hashes': {p.relative_to(ROOT).as_posix(): sha256(p) for p in all_code},
              'thresholds': {'N1': protocol['n1_cosine_threshold'], 'R0': -protocol['r0_distance_threshold']}}
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config['run_signature'] = signature
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = output / 'cache' / feature_signature
    cache.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        initialize()
        import numpy as np
        selected = [next(j for j in jobs if j['dataset'] == 'celeba_holdout' and j['role'] == 'probe'
                         and j['condition'] == condition and j['input_path'])
                    for condition in protocol['conditions']]
        selected += [next(j for j in jobs if j['dataset'] == 'mfr2' and j['role'] == role)
                     for role in ('gallery', 'probe')]
        for job in selected:
            key, feature = process_job(job)
            repeated = _engine.process(job)
            for method in ('N1', 'R0'):
                a, b = feature[method], repeated[method]
                assert a['status'] == b['status']
                if a['status'] == 'ok':
                    assert np.allclose(a['embedding'], b['embedding'], atol=1e-6)
                    if method == 'N1':
                        assert np.isclose(np.linalg.norm(a['embedding']), 1, atol=1e-5)
            save_json(cache / (hashlib.sha256(key.encode()).hexdigest() + '.json'), feature)
            print(key, {k: v['status'] for k, v in feature.items()}, flush=True)
        save_json(output / 'smoke.json', {'run_signature': signature, 'feature_signature': feature_signature,
                                         'repeated_inference_equal': True, 'tested_inputs': [j['job_id'] for j in selected]})
        return
    save_json(output / 'config.json', config)
    features, pending = {}, []
    for job in jobs:
        path = cache / (hashlib.sha256(job['job_id'].encode()).hexdigest() + '.json')
        if path.exists():
            features[job['job_id']] = json.loads(path.read_text())
        else:
            pending.append(job)
    print(f'Frozen jobs {len(jobs)}; cached {len(features)}; pending {len(pending)}', flush=True)
    def consume(results):
        for index, (key, feature) in enumerate(results, 1):
            features[key] = feature
            save_json(cache / (hashlib.sha256(key.encode()).hexdigest() + '.json'), feature)
            if index % 200 == 0 or index == len(pending):
                print(f'Processed {index}/{len(pending)}', flush=True)
    if pending:
        if args.workers == 1:
            initialize(); consume(map(process_job, pending))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
                consume(pool.map(process_job, pending, chunksize=2))
    from mufr.generalization.evaluation import evaluate, summary, clustered_interval
    predictions, summaries, intervals = [], [], {}
    for dataset in ('celeba_holdout', 'mfr2'):
        dataset_jobs = [j for j in jobs if j['dataset'] == dataset]
        conditions = protocol['conditions'] if dataset == 'celeba_holdout' else ['real_mask']
        for method in ('N1', 'R0'):
            for condition in conditions:
                combined, enrollment = [], {}
                for episode in sorted({j['episode'] for j in dataset_jobs}):
                    current, gallery = evaluate([j for j in dataset_jobs if j['episode'] == episode], features,
                                                method, condition, config['thresholds'][method])
                    combined.extend(current); enrollment[episode] = gallery
                    summaries.append({'dataset': dataset, 'episode': episode, 'method': method,
                                      'condition': condition, **summary(current), 'gallery': gallery})
                value = summary(combined)
                key = dataset + ':' + method + ':' + condition
                intervals[key] = clustered_interval(combined)
                summaries.append({'dataset': dataset, 'episode': 'pooled', 'method': method,
                                  'condition': condition, **value, 'gallery': enrollment})
                predictions.extend(combined)
                print(key, {k: value[k] for k in ('coverage', 'correct_identity_accept_rate',
                                                'outsider_false_accept_rate')}, flush=True)
    for dataset in ('celeba_holdout', 'mfr2'):
        conditions = protocol['conditions'] if dataset == 'celeba_holdout' else ['real_mask']
        for condition in conditions:
            group = [r for r in predictions if r['dataset'] == dataset and r['condition'] == condition]
            intervals[dataset + ':N1-minus-R0:' + condition] = clustered_interval(
                [r for r in group if r['method'] == 'N1'], [r for r in group if r['method'] == 'R0'])
        if dataset == 'celeba_holdout':
            for condition in conditions[1:]:
                base = [r for r in predictions if r['dataset'] == dataset and r['method'] == 'N1'
                        and r['condition'] == 'unmasked']
                current = [r for r in predictions if r['dataset'] == dataset and r['method'] == 'N1'
                           and r['condition'] == condition]
                intervals[dataset + ':N1:' + condition + '-minus-unmasked'] = clustered_interval(current, base)
    write_csv(output / 'predictions.csv', predictions)
    save_json(output / 'metrics.json', {'run_signature': signature, 'summaries': summaries})
    save_json(output / 'intervals.json', intervals)
    records = [{key: s[key] for key in ('dataset', 'episode', 'method', 'condition', 'coverage',
               'employee_accept_rate', 'correct_identity_accept_rate', 'outsider_false_accept_rate',
               'successful_outsider_far', 'generation_failed_probes')} for s in summaries]
    write_csv(output / 'comparison.csv', records)
    from mufr.generalization.report import build_report
    build_report(output, inputs, config, summaries, intervals, predictions, jobs, features)
    for name, digest in model_hashes.items():
        assert sha256(model_dir / name) == digest
    assert sha256(dlib_path) == profile['dlib_embedding']
    print('Completed, weights unchanged:', output / 'report.html', flush=True)


if __name__ == '__main__':
    main()
