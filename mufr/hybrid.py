"""Calibrate on one worst score per outsider identity, not per photograph."""
import numpy as np


def identity_maxima(scores, identities):
    if not len(scores) or len(scores) != len(identities) or not np.isfinite(scores).all():
        raise ValueError('Valid calibration rows and identities required')
    ids, inverse = np.unique(identities, return_inverse=True)
    result = np.full((len(ids), scores.shape[1]), -np.inf)
    np.maximum.at(result, inverse, scores)
    return result


def budget_limit(maxima, floor, target=.001):
    if not len(maxima) or not 0 <= target < 1 or not np.isfinite(maxima).all():
        raise ValueError('Invalid calibration maxima or risk target')
    allowed = int(len(maxima)*target)
    return max(floor, float(np.nextafter(np.sort(maxima)[::-1][allowed], np.inf)))


def register(column, reference, floor):
    tail = np.quantile(column, .99, method='higher')
    personal = max(floor, float(np.nextafter(column.max(), np.inf)))
    return personal, max(personal, floor + max(0., tail-reference))
