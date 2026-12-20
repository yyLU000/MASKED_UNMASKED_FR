"""Score adapters and identity-clustered uncertainty for the frozen comparison."""
from collections import defaultdict

import numpy as np

from .experiments import ARC_ARMS


def match(rows, features, arm, mode, gallery_ids=None):
    gallery = [r for r in rows if r['role'] == 'gallery'
               and (gallery_ids is None or r['source_id'] in gallery_ids)
               and features[r['source_id']]['features'][arm]['unmasked']['status'] == 'ok']
    expected = {r['identity'] for r in rows if r['role'] == 'gallery'}
    missing = expected - {r['identity'] for r in gallery}
    if missing:
        raise ValueError(f'{arm}: no enrollment templates for {sorted(missing)}')
    matrix = np.array([features[r['source_id']]['features'][arm]['unmasked']['embedding']
                       for r in gallery], dtype=np.float64)
    if arm in ARC_ARMS:
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
            raise ValueError('ArcFace gallery vectors must be normalized')
    predictions = []
    for row in rows:
        if row['role'] != 'probe':
            continue
        feature = features[row['source_id']]['features'][arm][mode]
        prediction = {**{key: row[key] for key in ('dataset', 'identity', 'source_id', 'path', 'employee')},
                      'arm': arm, 'mode': mode, 'status': feature['status'],
                      'score': None, 'distance': None, 'nearest_identity': None,
                      'score_kind': 'cosine' if arm in ARC_ARMS else 'negative_euclidean'}
        if feature['status'] == 'ok':
            vector = np.asarray(feature['embedding'], dtype=np.float64)
            scores = matrix @ vector if arm in ARC_ARMS else -np.linalg.norm(matrix - vector, axis=1)
            index = int(np.argmax(scores))
            prediction.update(score=float(scores[index]), distance=float(-scores[index]),
                              nearest_identity=gallery[index]['identity'])
        predictions.append(prediction)
    counts = defaultdict(int)
    for row in gallery:
        counts[row['identity']] += 1
    return predictions, {'requested_templates': sum(r['role'] == 'gallery' for r in rows),
                         'successful_templates': len(gallery), 'enrolled_identities': len(expected),
                         'templates_per_identity': dict(counts)}


def apply_threshold(rows, threshold_score):
    return [{**row, 'threshold_score': threshold_score,
             'accepted': row['status'] == 'ok' and row['score'] >= threshold_score}
            for row in rows]


def identity_bootstrap(rows, reference=None, samples=1000, seed=2026):
    """Stratified, paired identity bootstrap, conditional on fixed galleries/thresholds."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['identity']].append(row)
    ids = sorted(groups)
    employee = np.array([groups[identity][0]['employee'] for identity in ids])
    if reference is not None:
        if {r['source_id'] for r in rows} != {r['source_id'] for r in reference}:
            raise ValueError('Paired bootstrap requires identical source probes')
        reference_groups = defaultdict(list)
        for row in reference:
            reference_groups[row['identity']].append(row)
    rng = np.random.default_rng(seed)
    employee_indices = np.flatnonzero(employee)
    outsider_indices = np.flatnonzero(~employee)
    indices = np.concatenate([
        employee_indices[rng.integers(len(employee_indices), size=(samples, len(employee_indices)))],
        outsider_indices[rng.integers(len(outsider_indices), size=(samples, len(outsider_indices)))],
    ], axis=1)

    def distribution(grouped):
        # [employee count, accepted, correct accepted, processed; outsider count, accepted, processed]
        aggregate = []
        for identity in ids:
            group = grouped[identity]
            e = bool(group[0]['employee'])
            accepted = sum(r['accepted'] for r in group)
            correct = sum(r['accepted'] and r['nearest_identity'] == r['identity'] for r in group)
            valid = sum(r['status'] == 'ok' for r in group)
            aggregate.append([len(group) if e else 0, accepted if e else 0,
                              correct if e else 0, valid if e else 0,
                              0 if e else len(group), 0 if e else accepted, 0 if e else valid])
        totals = np.asarray(aggregate)[indices].sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return {'employee_accept_rate': totals[:, 1] / totals[:, 0],
                    'correct_identity_accept_rate': totals[:, 2] / totals[:, 0],
                    'outsider_false_accept_rate': totals[:, 5] / totals[:, 4],
                    'coverage': (totals[:, 3] + totals[:, 6]) / (totals[:, 0] + totals[:, 4]),
                    'employee_coverage': totals[:, 3] / totals[:, 0],
                    'outsider_coverage': totals[:, 6] / totals[:, 4],
                    'successful_outsider_far': totals[:, 5] / totals[:, 6]}
    values = distribution(groups)
    if reference is not None:
        baseline = distribution(reference_groups)
        values = {key: values[key] - baseline[key] for key in values}
    return {key: np.nanpercentile(value, [2.5, 97.5]).tolist() if np.isfinite(value).any() else None
            for key, value in values.items()}
