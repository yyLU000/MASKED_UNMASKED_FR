"""Score each identity once, then compare the best two distinct identities."""
import numpy as np


def pose(points):
    if points is None:
        return np.nan
    left, right, nose = np.asarray(points, float)[:3]
    axis = right - left
    if not np.isfinite([left, right, nose]).all() or axis @ axis < 1:
        return np.nan
    return float((nose - (left + right) / 2) @ axis / (axis @ axis))


def identity_scores(q, angles, gallery, poses):
    """All embeddings are normalized. Vote3 is the third-largest similarity."""
    sim = q @ gallery.T
    ordered = np.sort(sim, axis=1)[:, ::-1]
    mean = gallery.mean(axis=0)
    norm = np.linalg.norm(mean)
    centroid = q @ (mean / norm) if norm > 1e-10 else np.full(len(q), -np.inf)
    scores = dict(max=ordered[:, 0], centroid=centroid)
    missing = np.full(len(q), -np.inf)
    for k in (3, 5):
        scores[f'top{k}'] = ordered[:, :k].mean(axis=1) if len(gallery) >= k else missing
    scores['vote3'] = ordered[:, 2] if len(gallery) >= 3 else missing
    distance = abs(angles[:, None] - poses)
    valid = np.isfinite(distance).all(axis=1)
    distance[~valid] = 0
    if len(gallery) >= 3:
        nearest = np.argsort(distance, axis=1, kind='stable')[:, :3]
        local = np.take_along_axis(sim, nearest, axis=1).mean(axis=1)
        scores['nearest3'] = np.where(valid, local, centroid)
    else:
        scores['nearest3'] = missing
    weights = .1 + .9 * np.exp(-.5 * (distance / .20)**2)
    length = np.linalg.norm(weights @ gallery, axis=1)
    scores['weighted'] = np.divide((weights * sim).sum(axis=1), length,
                                   out=centroid.copy(), where=valid & (length > 1e-10))
    return scores


def rank(matrix):
    if matrix.shape[1] < 2:
        raise ValueError('Two eligible identities required')
    order = np.argsort(-matrix, axis=1, kind='stable')[:, :2]
    best, second = np.take_along_axis(matrix, order, axis=1).T
    if not np.isfinite(second).all():
        raise ValueError('Two eligible identities required')
    return order[:, 0], best, best - second


def cutoff(values, gaps, outsiders, margin, target):
    n = outsiders.sum()
    if not n:
        raise ValueError('Missing processed outsiders')
    allowed = int(np.floor(n * target))
    eligible = np.sort(values[outsiders & (gaps >= margin)])[::-1]
    return max(0., float(np.nextafter(eligible[allowed], np.inf))) if len(eligible) > allowed else 0.
