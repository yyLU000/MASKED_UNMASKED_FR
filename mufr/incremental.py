"""Append-only employee thresholds for a fixed Top-3 scoring rule."""
import numpy as np


def top3(probes, templates):
    if len(templates) < 3:
        raise ValueError('Three successful templates required')
    scores = probes @ templates.T
    return np.sort(scores, axis=1)[:, -3:].mean(axis=1)


def enroll(previous, employee, scores, floor):
    if employee in previous:
        raise ValueError('Existing employee requires explicit re-enrollment')
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Missing or invalid calibration scores')
    threshold = max(floor, float(np.nextafter(np.max(scores), np.inf)))
    return {**previous, employee: threshold}


def decide(scores, thresholds):
    if scores.shape[1] != len(thresholds) or not np.isfinite(thresholds).all():
        raise ValueError('Every employee needs a finite threshold')
    winners = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), winners]
    return winners, best >= np.asarray(thresholds)[winners]
