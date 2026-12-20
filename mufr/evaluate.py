"""Calibrate on validation outsiders; score every test probe, including failures."""

from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def wilson_interval(successes, count):
    if not count:
        return None
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    centre = (p + z * z / (2 * count)) / denominator
    radius = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, float(centre - radius)), min(1.0, float(centre + radius))]


def select_threshold(validation, target_far):
    distances = sorted(r["distance"] for r in validation
                       if not r["employee"] and r["status"] == "ok")
    if not distances:
        raise ValueError("No successfully encoded validation outsiders")
    # Largest representable threshold below the first disallowed outsider distance.
    # Ties can make the achieved FAR lower than the requested FAR.
    allowed = int(np.floor(target_far * len(distances)))
    return float(np.nextafter(distances[allowed], -np.inf))


def decide(predictions, threshold):
    return [{**r, "threshold": threshold,
             "accepted": r["status"] == "ok" and r["distance"] <= threshold}
            for r in predictions]


def summarize(predictions):
    employees = [r for r in predictions if r["employee"]]
    outsiders = [r for r in predictions if not r["employee"]]
    valid = [r for r in predictions if r["status"] == "ok"]

    def rate(rows, condition):
        return sum(condition(r) for r in rows) / len(rows) if rows else None

    metrics = {
        "probes": len(predictions), "employee_probes": len(employees),
        "outsider_probes": len(outsiders),
        "coverage": len(valid) / len(predictions),
        "status_counts": dict(Counter(r["status"] for r in predictions)),
        "employee_accept_rate": rate(employees, lambda r: r["accepted"]),
        "employee_reject_rate": rate(employees, lambda r: not r["accepted"]),
        "outsider_false_accept_rate": rate(outsiders, lambda r: r["accepted"]),
        "correct_identity_accept_rate": rate(employees, lambda r: r["accepted"] and
                                             r["nearest_identity"] == r["identity"]),
        "end_to_end_rank1": rate(employees, lambda r: r["nearest_identity"] == r["identity"]),
        "binary_accuracy": rate(predictions, lambda r: r["accepted"] == r["employee"]),
        "all_reject_accuracy": len(outsiders) / len(predictions),
        "successful_outsider_far": rate([r for r in outsiders if r["status"] == "ok"],
                                        lambda r: r["accepted"]),
        "outsider_far_wilson95": wilson_interval(sum(r["accepted"] for r in outsiders),
                                                len(outsiders)),
        "employee_accept_wilson95": wilson_interval(sum(r["accepted"] for r in employees),
                                                    len(employees)),
    }
    # These are probe-to-gallery membership ROC metrics, NOT pairwise verification.
    if len({r["employee"] for r in valid}) == 2:
        labels = [r["employee"] for r in valid]
        scores = [-r["distance"] for r in valid]
        fpr, tpr, _ = roc_curve(labels, scores)
        fnr = 1 - tpr
        i = int(np.argmin(np.abs(fpr - fnr)))
        metrics["successful_probe_membership_roc_auc"] = float(roc_auc_score(labels, scores))
        metrics["successful_probe_membership_eer_discrete"] = float((fpr[i] + fnr[i]) / 2)
        metrics["membership_roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    return metrics
