import importlib.util
import unittest
import numpy as np

AVAILABLE = importlib.util.find_spec('onnxruntime') is not None
if AVAILABLE:
    from mufr.upper_face import occlude, eye_descriptor, both


@unittest.skipUnless(AVAILABLE,'Use ArcFace environment')
class UpperFaceTests(unittest.TestCase):
    def test_lower_pixels_cannot_change_either_branch_after_alignment(self):
        crop = np.random.default_rng(42).integers(0,256,(112,112,3),dtype=np.uint8)
        changed = crop.copy()
        changed[64:] = 0
        np.testing.assert_array_equal(occlude(crop),occlude(changed))
        np.testing.assert_array_equal(eye_descriptor(crop),eye_descriptor(changed))
        self.assertFalse(np.all(crop[64:]==127))
        self.assertAlmostEqual(np.linalg.norm(eye_descriptor(crop)),1.,places=5)

    def test_eye_descriptor_uses_visible_texture(self):
        crop = np.random.default_rng(7).integers(0,256,(112,112,3),dtype=np.uint8)
        changed = crop.copy()
        changed[24:64] = changed[24:64,::-1]
        self.assertFalse(np.allclose(eye_descriptor(crop),eye_descriptor(changed)))

    def test_double_gate_rejects_disagreement_or_one_weak_match(self):
        result = both(np.array([1,1,1,1]),np.array([True,True,False,True]),
                      np.array([1,2,1,1]),np.array([True,True,True,False]))
        self.assertEqual(result.tolist(),[True,False,False,False])
