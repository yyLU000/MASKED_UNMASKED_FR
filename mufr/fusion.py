"""Fuse employee-level Top-3 scores, keeping gallery columns aligned."""
import numpy as np

from mufr.upper_face import both


def combine(full, upper, weight):
    if full.shape != upper.shape or full.ndim != 2 or not 0 <= weight <= 1:
        raise ValueError('Expected matching probe by employee matrices and a convex weight')
    return weight * full + (1 - weight) * upper


def strict_limit(scores):
    if not scores.size or not np.isfinite(scores).all():
        raise ValueError('Need finite calibration scores')
    return float(np.nextafter(scores.max(), np.inf))


def decide(full, upper, ids, limits, weights):
    def rank(scores, limit):
        best = scores.max(axis=1)
        return ids[scores.argmax(axis=1)], best >= limit, best

    a, b = rank(full, limits['E0']), rank(upper, limits['E1'])
    results = {'E0': a, 'E1': b,
               'E4': (a[0], both(*a[:2], *b[:2]), a[2]),
               'agreement': (a[0], a[1] & (a[0] == b[0]), a[2])}
    for name, weight in weights.items():
        results[name] = rank(combine(full, upper, weight), limits[name])
    return results
