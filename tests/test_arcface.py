import importlib.util
import unittest

AVAILABLE = importlib.util.find_spec('onnxruntime') is not None
if AVAILABLE:
    import dlib
    import numpy as np
    from mufr.arcface import ARCFACE_TEMPLATE, align_rgb, standard_five
    from mufr.evaluate import select_threshold
    from mufr.study import apply_threshold, identity_bootstrap, match


@unittest.skipUnless(AVAILABLE, 'Use .venv-arcface for the optional ArcFace tests')
class ArcFaceTests(unittest.TestCase):
    def test_canonical_landmarks_preserve_aligned_pixels(self):
        image = np.arange(112 * 112 * 3, dtype=np.uint8).reshape(112, 112, 3)
        crop, matrix = align_rgb(image, ARCFACE_TEMPLATE)
        np.testing.assert_allclose(matrix, [[1, 0, 0], [0, 1, 0]], atol=1e-5)
        np.testing.assert_array_equal(crop, image)
        with self.assertRaisesRegex(ValueError, 'five finite'):
            align_rgb(image, np.zeros((68, 2)))

    def test_five_points_include_eye_centres_and_mouth_corners(self):
        points = [dlib.point(i * 2, i * 3) for i in range(68)]
        shape = dlib.full_object_detection(dlib.rectangle(0, 0, 200, 200), points)
        five = standard_five(shape)
        np.testing.assert_allclose(five[0], [77, 115.5])
        np.testing.assert_allclose(five[1], [89, 133.5])
        np.testing.assert_array_equal(five[3], [96, 144])
        np.testing.assert_array_equal(five[4], [108, 162])

    def test_cosine_matching_selects_highest_score_and_keeps_failure(self):
        rows = [{'source_id': 'g1', 'identity': 'e1', 'role': 'gallery'},
                {'source_id': 'g2', 'identity': 'e2', 'role': 'gallery'},
                {'source_id': 'p', 'identity': 'e1', 'role': 'probe', 'dataset': 'gt_test',
                 'path': 'p.jpg', 'employee': True},
                {'source_id': 'f', 'identity': 'outsider', 'role': 'probe', 'dataset': 'gt_test',
                 'path': 'f.jpg', 'employee': False}]
        def feature(vector, mode='unmasked'):
            return {'features': {'N1': {mode: {'status': 'ok' if vector else 'no_face',
                                              'embedding': vector}}}}
        features = {'g1': feature([1, 0]), 'g2': feature([0, 1]),
                    'p': feature([1, 0], 'masked_redetected'),
                    'f': feature(None, 'masked_redetected')}
        predictions, enrollment = match(rows, features, 'N1', 'masked_redetected')
        self.assertEqual(enrollment['enrolled_identities'], 2)
        self.assertEqual(predictions[0]['nearest_identity'], 'e1')
        self.assertEqual(predictions[0]['score'], 1)
        decisions = apply_threshold(predictions, 0.5)
        self.assertTrue(decisions[0]['accepted'])
        self.assertFalse(decisions[1]['accepted'])
        self.assertEqual(len(decisions), 2)

    def test_cosine_threshold_ties_do_not_exceed_validation_target(self):
        rows = [{'employee': False, 'status': 'ok', 'score': s, 'distance': -s}
                for s in (.2, .3, .3, .9)]
        threshold = -select_threshold(rows, .25)
        self.assertGreater(threshold, .3)
        self.assertEqual(sum(r['accepted'] for r in apply_threshold(rows, threshold)), 1)

    def test_paired_identity_bootstrap_identical_methods_have_zero_difference(self):
        rows = [{'source_id': str(i), 'identity': ('e' if i < 3 else 'o') + str(i // 2),
                 'employee': i < 3, 'status': 'ok', 'accepted': i < 3,
                 'nearest_identity': ('e' if i < 3 else 'o') + str(i // 2)} for i in range(6)]
        intervals = identity_bootstrap(rows, rows, samples=100)
        for interval in intervals.values():
            self.assertEqual(interval, [0, 0])


if __name__ == '__main__':
    unittest.main()
