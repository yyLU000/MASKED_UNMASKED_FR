import unittest
import importlib.util

AVAILABLE = importlib.util.find_spec('onnxruntime') is not None
if AVAILABLE:
    import numpy as np
    from run_outsiders import score
    from verify_outsiders import summary, upper


@unittest.skipUnless(AVAILABLE, 'Use the ArcFace environment')
class OutsiderTests(unittest.TestCase):
    def test_repeat_and_failed_attempts(self):
        rows = [dict(status='ok',identity=1,top3=dict(accepted=True,employee='a')) for _ in range(2)]
        rows.append(dict(status='generation_failed',identity=2))
        value = summary(rows,'top3')
        self.assertEqual(value['affected'],1)
        self.assertEqual(value['ids'],2)
        self.assertEqual(value['far'],1)
        self.assertAlmostEqual(value['all_far'],2/3)

    def test_exact_bound_needs_enough_independent_trials(self):
        self.assertGreater(upper(0,2994),.001)
        self.assertLess(upper(0,2995),.001)
        self.assertEqual(upper(5,5),1)
        self.assertIsNone(upper(0,0))

    def test_isolated_high_score_cannot_borrow_support_from_other_employees(self):
        q = np.eye(1,512)[0]
        def vectors(values):
            result = np.zeros((len(values),512))
            result[:,0] = values
            result[:,1] = np.sqrt(1-result[:,0]**2)
            return result
        gallery = dict(a=vectors([.9,0.,0.]), b=vectors([.8,.1,.1]))
        pairs = [(dict(identity=1,source_id='p'),dict(view='masked',status='ok',embedding=q))]
        r, = score(pairs,gallery,dict(max=.8,top3=.4))
        self.assertTrue(r['max']['accepted'])
        self.assertEqual(r['top3']['employee'],'b')
        self.assertFalse(r['top3']['accepted'])
