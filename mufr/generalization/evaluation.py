"""Frozen-score access decisions and episode-stratified identity uncertainty."""
from collections import defaultdict
import numpy as np

from mufr.evaluate import summarize


def evaluate(jobs, features, method, condition, threshold):
    gallery = [j for j in jobs if j['role'] == 'gallery' and features[j['job_id']][method]['status'] == 'ok']
    expected = sorted({j['identity'] for j in jobs if j['role'] == 'gallery'})
    counts = {identity: sum(j['identity'] == identity for j in gallery) for identity in expected}
    matrix = np.asarray([features[j['job_id']][method]['embedding'] for j in gallery], dtype=np.float64)
    selected = [j for j in jobs if j['role'] == 'probe' and j['condition'] == condition]
    predictions = []
    for job in selected:
        feature = features[job['job_id']][method]
        prediction = {key: job[key] for key in ('dataset', 'episode', 'identity', 'source_id', 'job_id',
                      'employee', 'condition', 'input_path', 'generation_status', 'mask_label')}
        prediction.update(method=method, status=feature['status'], score=None, distance=None,
                          nearest_identity=None, threshold_score=threshold, accepted=False)
        if feature['status'] == 'ok' and len(gallery):
            vector = np.asarray(feature['embedding'], dtype=np.float64)
            scores = matrix @ vector if method == 'N1' else -np.linalg.norm(matrix - vector, axis=1)
            index = int(np.argmax(scores))
            prediction.update(score=float(scores[index]), distance=float(-scores[index]),
                              nearest_identity=gallery[index]['identity'], accepted=bool(scores[index] >= threshold))
        elif feature['status'] == 'ok':
            prediction['status'] = 'no_gallery'
        predictions.append(prediction)
    enrollment = {'planned_templates': sum(j['role'] == 'gallery' for j in jobs),
                  'successful_templates': len(gallery), 'templates_per_identity': counts,
                  'unenrolled_identities': [identity for identity, count in counts.items() if not count]}
    return predictions, enrollment


def summary(predictions):
    result = summarize(predictions)
    for employee, key in ((True, 'employee_coverage'), (False, 'outsider_coverage')):
        group = [r for r in predictions if r['employee'] == employee]
        result[key] = sum(r['status'] == 'ok' for r in group) / len(group) if group else None
    result['generation_failed_probes'] = sum(r['generation_status'] in
                                             ('mask_generation_failed', 'mask_geometry_failed') for r in predictions)
    generated = [r for r in predictions if r['generation_status'] in ('ok', 'not_applicable')]
    result['coverage_given_input_available'] = sum(r['status'] == 'ok' for r in generated) / len(generated) if generated else None
    return result


def clustered_interval(rows, reference=None, seed=20261207, samples=1000):
    """Keep each gallery episode fixed; resample identities within episode and role."""
    def groups(data):
        grouped = defaultdict(list)
        for row in data:
            grouped[(row['episode'], row['employee'], row['identity'])].append(row)
        return grouped
    grouped = groups(rows)
    keys = sorted(grouped)
    if reference is not None:
        if {r['source_id'] for r in rows} != {r['source_id'] for r in reference}:
            raise ValueError('Paired comparisons require the same source probes')
        other = groups(reference)
        if set(other) != set(grouped):
            raise ValueError('Paired identity strata differ')
    strata = defaultdict(list)
    for index, key in enumerate(keys):
        strata[key[:2]].append(index)
    rng = np.random.default_rng(seed)
    sampled = np.concatenate([np.asarray(indices)[rng.integers(len(indices), size=(samples, len(indices)))]
                              for indices in strata.values()], axis=1)

    def distribution(group):
        values = []
        for key in keys:
            records = group[key]
            employee = key[1]
            count = len(records)
            valid = sum(r['status'] == 'ok' for r in records)
            accept = sum(r['accepted'] for r in records)
            correct = sum(r['accepted'] and r['nearest_identity'] == r['identity'] for r in records)
            values.append([count, valid, count if employee else 0, accept if employee else 0,
                           correct if employee else 0, 0 if employee else count,
                           0 if employee else accept, 0 if employee else valid])
        total = np.asarray(values)[sampled].sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return {'coverage': total[:, 1] / total[:, 0],
                    'employee_accept_rate': total[:, 3] / total[:, 2],
                    'correct_identity_accept_rate': total[:, 4] / total[:, 2],
                    'outsider_false_accept_rate': total[:, 6] / total[:, 5],
                    'successful_outsider_far': total[:, 6] / total[:, 7]}
    distributions = distribution(grouped)
    if reference is not None:
        ref = distribution(other)
        distributions = {key: value - ref[key] for key, value in distributions.items()}
    return {key: np.nanpercentile(value, [2.5, 97.5]).tolist() if np.isfinite(value).any() else None
            for key, value in distributions.items()}
