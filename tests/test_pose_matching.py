import unittest
import numpy as np
from mufr.pose_matching import pose, identity_scores, rank, cutoff


class PoseMatchingTests(unittest.TestCase):
    def test_projection_is_invariant_to_roll_and_scale(self):
        self.assertAlmostEqual(pose([[0,0],[10,0],[7,5]]), .2)
        self.assertAlmostEqual(pose([[5,5],[5,25],[-5,19]]), .2)
        self.assertTrue(np.isnan(pose([[0,0]]*3)))

    def test_angle_selection_and_three_votes(self):
        q = np.array([[1.,0.]])
        gallery = np.array([[1.,0.],[.8,.6],[0.,1.],[0.,-1.]])
        scores = identity_scores(q,np.array([0.]),gallery,np.array([.5,.1,0.,-.1]))
        self.assertAlmostEqual(scores['nearest3'][0],.8/3)
        self.assertAlmostEqual(scores['top3'][0],.6)
        self.assertEqual(scores['vote3'][0],0.)
        self.assertLess(scores['weighted'][0],scores['centroid'][0])

    def test_no_fake_votes_or_pose_when_missing(self):
        q = np.array([[1.,0.]])
        scores = identity_scores(q,np.array([np.nan]),np.eye(2),np.array([0.,.5]))
        self.assertEqual(scores['weighted'][0],scores['centroid'][0])
        for method in ('vote3','top3','nearest3'):
            self.assertEqual(scores[method][0],-np.inf)

    def test_rank_and_margin_calibration(self):
        idx,best,gap = rank(np.array([[.6,.59],[.7,.3],[.4,.4],[.3,.6]]))
        np.testing.assert_allclose(gap,[.01,.4,0.,.3])
        threshold = cutoff(best,gap,np.ones(4,bool),.03,.25)
        self.assertEqual(threshold,np.nextafter(.6,np.inf))
        self.assertEqual(sum((best>=threshold)&(gap>=.03)),1)
