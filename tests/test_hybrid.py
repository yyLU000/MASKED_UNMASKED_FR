import unittest
import numpy as np
from mufr.hybrid import identity_maxima, budget_limit, register


class HybridTests(unittest.TestCase):
    def test_repeated_images_do_not_multiply_identities(self):
        values = identity_maxima(np.array([[.1,.7],[.8,.2],[.3,.4]]),[3,3,5])
        np.testing.assert_allclose(values,[[.8,.7],[.3,.4]])

    def test_budget_ties_fail_closed(self):
        self.assertGreater(budget_limit(np.array([.4,.4,.1]),.2,1/3),.4)
        self.assertEqual(budget_limit(np.array([.1,.2]),.3),.3)

    def test_tail_risk_can_raise_threshold_without_extreme_outlier(self):
        ordinary, adjusted = register(np.array([.1,.25,.26]),.2,.33)
        self.assertEqual(ordinary,.33)
        self.assertAlmostEqual(adjusted,.39)
