"""Audit the frozen study artifacts, scores, calibration, and model integrity."""
import csv
import json
import os
import platform
from pathlib import Path

import numpy as np

from mufr.data import sha256
from mufr.evaluate import select_threshold, summarize
from mufr.frozen_data import ROOT, load_frozen, save_json


def main():
    output = ROOT / 'results/arcface_study'
    config = json.loads((output / 'config.json').read_text())
    metrics = json.loads((output / 'metrics.json').read_text())
    assert metrics['run_signature'] == config['run_signature']
    for filename, digest in config['code_hashes'].items():
        assert sha256(ROOT / filename) == digest, filename
    rows, frozen = load_frozen(ROOT / 'results/arcface_inputs')
    assert frozen == config['inputs']
    for name, digest in config['models']['sha256'].items():
        assert sha256(ROOT / 'models/arcface/buffalo_l' / name) == digest, name
    with (output / 'predictions.csv').open() as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == 12600
    assert len({(r['arm'], r['mode'], r['source_id']) for r in predictions}) == len(predictions)
    for row in predictions:
        row['employee'] = row['employee'] == 'True'
        row['accepted'] = row['accepted'] == 'True'
        for key in ('score', 'distance'):
            row[key] = float(row[key]) if row[key] else None
        row['threshold_score'] = float(row['threshold_score'])
        if row['status'] == 'ok':
            assert row['accepted'] == (row['score'] >= row['threshold_score'])
            assert row['distance'] == -row['score']
        else:
            assert not row['accepted'] and row['score'] is None
    for arm, conditions in metrics['conditions'].items():
        calibration = [r for r in predictions if r['arm'] == arm
                       and r['dataset'] == 'celeba_validation' and r['mode'] == 'masked_redetected']
        assert len(calibration) == 450
        threshold = -select_threshold(calibration, config['target_validation_far'])
        assert threshold == conditions['threshold_score']
        outsiders = [r for r in calibration if not r['employee'] and r['status'] == 'ok']
        assert sum(r['accepted'] for r in outsiders) / len(outsiders) <= config['target_validation_far']
        for mode, datasets in conditions['modes'].items():
            for dataset, expected in datasets.items():
                selected = [r for r in predictions if r['arm'] == arm and r['mode'] == mode
                            and r['dataset'] == dataset]
                assert len(selected) == 450
                actual = summarize(selected)
                for key in ('coverage', 'employee_accept_rate', 'correct_identity_accept_rate',
                            'outsider_false_accept_rate', 'successful_outsider_far'):
                    assert np.isclose(actual[key], expected[key]), (arm, mode, dataset, key)
    assert not any(r['arm'] == 'N1' and r['mode'] == 'masked_controlled' for r in predictions)
    cache = output / 'cache' / config['run_signature']
    assert len(list(cache.glob('*.json'))) == 1500
    count = 0
    for path in cache.glob('*.json'):
        result = json.loads(path.read_text())
        for arm, modes in result['features'].items():
            for feature in modes.values():
                if feature['status'] == 'ok':
                    vector = np.asarray(feature['embedding'])
                    assert np.isfinite(vector).all()
                    assert vector.size == (512 if arm in ('C01', 'C11', 'N1') else 128)
                    if vector.size == 512:
                        assert np.isclose(np.linalg.norm(vector), 1, atol=1e-5)
                    count += 1
    print('PASS: original sources, frozen masks, code provenance and unchanged weights')
    print('PASS: 12,600 decisions, 1,500 cached sources,', count, 'valid embeddings')
    print('PASS: validation-only thresholds, score direction, all failure denominators and metrics')
    timings = json.loads((output / 'timings.json').read_text())
    stages = {}
    for record in timings['per_image_stages_ms'].values():
        for key, value in record.items():
            stages.setdefault(key, []).append(value)
    stage_summary = {key: {'samples': len(values), 'median_ms': float(np.median(values)),
                           'p95_ms': float(np.percentile(values, 95))}
                     for key, values in stages.items()}
    save_json(output / 'verification.json', {
        'status': 'passed', 'run_signature': config['run_signature'],
        'audit_code_sha256': sha256(Path(__file__)), 'cached_sources': 1500,
        'probe_decisions': len(predictions), 'valid_embeddings': count,
        'hardware': {'architecture': platform.machine(), 'platform': platform.platform(),
                     'logical_cpus': os.cpu_count()},
        'stage_timing_summary': stage_summary,
        'timing_note': 'Parallel-run wall times, not an idle latency benchmark; frozen boxes have no fresh detection cost.'})


if __name__ == '__main__':
    main()
