import importlib.util
import unittest

AVAILABLE=importlib.util.find_spec('onnxruntime') is not None
if AVAILABLE:
    from mufr.calibration import threshold_for_far,decide,summarize,select_operating_point


def row(score,employee=False,status='ok',identity='person'):
    return dict(score=score,distance=-score if score is not None else None,employee=employee,status=status,
                identity=identity,nearest_identity=identity if status=='ok' else None,accepted=False,
                generation_status='not_applicable')


@unittest.skipUnless(AVAILABLE,'Use the ArcFace environment')
class CalibrationTests(unittest.TestCase):
    def test_inclusive_acceptance_does_not_admit_tied_disallowed_scores(self):
        rows=[row(s) for s in (.9,.8,.8,.1)]
        threshold=threshold_for_far(rows,.25)
        self.assertGreater(threshold,.8)
        self.assertEqual(sum(r['accepted'] for r in decide(rows,threshold)),1)

    def test_failed_outsiders_do_not_relax_calibration_but_remain_in_metrics(self):
        rows=[row(s) for s in (.9,.8,.7,.1)]+[row(None,status='no_face')]
        threshold=threshold_for_far(rows,.2)
        self.assertGreater(threshold,.9)
        result=summarize(decide(rows,threshold))
        self.assertEqual(result['probes'],5)
        self.assertEqual(result['successful_outsiders'],4)
        self.assertEqual(result['coverage'],.8)
        self.assertEqual(result['false_accepts'],0)
        with self.assertRaises(ValueError):threshold_for_far([row(None,status='no_face')],.01)
        with self.assertRaises(ValueError):threshold_for_far([row(float('nan'))],.01)

    def test_single_threshold_obeys_worst_condition_and_prefers_fewer_templates_on_tie(self):
        rows=[]
        for shots in (1,10):
            for condition,outsider in [('raw',.2),('tight',.8),('masked',.1)]:
                for r in [row(outsider),row(.9,True)]:
                    rows.append(dict(r,shots=shots,condition=condition))
        selected,candidates=select_operating_point(rows,[1,10],['raw','tight','masked'],0)
        self.assertEqual(selected['shots'],1)
        self.assertGreater(selected['threshold'],.8)
        self.assertEqual(selected['metrics']['masked']['correct_identity_accept_rate'],1)
        self.assertTrue(all(m['successful_outsider_far']==0 for c in candidates for m in c['metrics'].values()))


if __name__=='__main__':unittest.main()
