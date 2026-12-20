import unittest

from mufr.baseline import match_probes
from mufr.data import validate_manifest
from mufr.evaluate import decide, select_threshold, summarize


def probe(employee, distance, identity="employee", nearest="employee"):
    return {"employee": employee, "distance": distance,
            "status": "ok" if distance is not None else "no_face",
            "identity": identity, "nearest_identity": nearest if distance is not None else None}


class EvaluationTests(unittest.TestCase):
    def test_threshold_ties_and_failed_outsiders(self):
        rows = [probe(False, d) for d in [0.1, 0.1, 0.3, 0.4, None]]
        threshold = select_threshold(rows, 0.25)
        self.assertLess(threshold, 0.1)
        self.assertEqual(sum(r["accepted"] for r in decide(rows, threshold)), 0)
        # Employee scores cannot affect the operating threshold.
        self.assertEqual(threshold, select_threshold(rows + [probe(True, 0.001)], 0.25))

    def test_failures_stay_in_denominators_and_identity_is_separate(self):
        rows = [probe(True, 0.1, nearest="wrong_employee"), probe(True, None),
                probe(False, 0.1, identity="outsider"), probe(False, None, identity="outsider")]
        metrics = summarize(decide(rows, 0.2))
        self.assertEqual(metrics["employee_accept_rate"], 0.5)
        self.assertEqual(metrics["correct_identity_accept_rate"], 0)
        self.assertEqual(metrics["outsider_false_accept_rate"], 0.5)
        self.assertEqual(metrics["successful_outsider_far"], 1)
        self.assertEqual(metrics["coverage"], 0.5)

    def test_missing_enrolled_identity_fails_explicitly(self):
        rows = [{"source_id": "a", "identity": "a", "role": "gallery"}]
        features = {"a": {"unmasked": {"status": "no_face", "embedding": None}}}
        with self.assertRaisesRegex(ValueError, "No successful enrollment"):
            match_probes(rows, features, "unmasked")

    def test_source_photo_leakage_is_rejected(self):
        rows = [{"source_id": "a", "role": "gallery", "sha256": "same"},
                {"source_id": "b", "role": "probe", "sha256": "same"}]
        with self.assertRaisesRegex(ValueError, "enrollment image"):
            validate_manifest(rows)


if __name__ == "__main__":
    unittest.main()
