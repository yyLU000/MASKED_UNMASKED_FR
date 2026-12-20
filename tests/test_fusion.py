import unittest
import numpy as np

from mufr.fusion import combine, decide, strict_limit


class FusionTest(unittest.TestCase):
    def test_agreement_and_both_cutoffs(self):
        full = np.array([[.8,.2],[.8,.2],[.8,.2],[.4,.2]])
        upper = np.array([[.6,.2],[.1,.9],[.5,.2],[.8,.2]])
        result = decide(full, upper, np.array([10,20]), {'E0':.5,'E1':.6}, {})
        self.assertEqual(result['E4'][1].tolist(), [True,False,False,False])
        self.assertEqual(result['agreement'][1].tolist(), [True,False,True,False])

    def test_fuse_before_ranking(self):
        a = np.array([[.9,.7,.1]])
        b = np.array([[.1,.7,.9]])
        winner, ok, score = decide(a,b,np.array([10,20,30]),
            {'E0':.6,'E1':.6,'E5':.8}, {'E5':.5})['E5']
        self.assertEqual(winner.item(),20)
        self.assertFalse(ok.item())
        self.assertAlmostEqual(score.item(),.7)

    def test_strict_calibration(self):
        scores = np.array([[.5,.1],[.2,.5]])
        self.assertTrue((scores < strict_limit(scores)).all())
        with self.assertRaises(ValueError):
            strict_limit(np.array([np.nan]))
        with self.assertRaises(ValueError):
            combine(scores,scores[:1],.5)
