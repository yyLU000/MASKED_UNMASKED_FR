import unittest
import numpy as np
from mufr.incremental import decide, enroll, top3


class IncrementalTests(unittest.TestCase):
    def test_append_does_not_change_previous_mapping(self):
        previous = {'9': .4}
        updated = enroll(previous,'1',[.45,.45],.35)
        self.assertEqual(previous,{'9': .4})
        self.assertGreater(updated['1'],.45)
        self.assertEqual(enroll(updated,'3',[.2],.35)['3'],.35)
        with self.assertRaises(ValueError):
            enroll(updated,'1',[.8],.35)

    def test_no_fallback_after_winner_fails(self):
        winners, accepted = decide(np.array([[.39,.38],[.35,.42]]),[.4,.36])
        self.assertEqual(winners.tolist(),[0,1])
        self.assertEqual(accepted.tolist(),[False,True])

    def test_incomplete_registration(self):
        with self.assertRaises(ValueError):
            top3(np.eye(2),np.eye(2))
        with self.assertRaises(ValueError):
            enroll({},'1',[],.35)
