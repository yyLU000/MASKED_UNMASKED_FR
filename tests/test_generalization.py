import importlib.util
from pathlib import Path
import tempfile
import unittest

AVAILABLE = importlib.util.find_spec('onnxruntime') is not None
if AVAILABLE:
    import numpy as np
    from PIL import Image
    from mufr.generalization.inference import Inference
    from mufr.generalization.masks import MaskRenderer
    from mufr.generalization.evaluation import evaluate, clustered_interval


@unittest.skipUnless(AVAILABLE, 'Use the ArcFace environment')
class GeneralizationTests(unittest.TestCase):
    def test_mask_alpha_preserves_background_and_rgb_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rgba = np.zeros((50, 50, 4), dtype=np.uint8)
            rgba[20:31, 20:31] = [255, 0, 0, 255]
            Image.fromarray(rgba).save(directory / 'mask.png')
            section = '\ntemplate: masks/templates/mask.png\nmask_a:10,10\nmask_b:25,5\nmask_c:40,10\nmask_f:40,35\nmask_e:25,45\nmask_d:10,35\n'
            (directory / 'masks.cfg').write_text(''.join('[' + s + ']' + section for s in ('surgical_blue','N95','cloth')))
            renderer = MaskRenderer(directory)
            points = np.zeros((68,2), dtype=np.float32)
            points[[1,29,15,12,8,4]] = [[10,10],[25,5],[40,10],[40,35],[25,45],[10,35]]
            rgb = np.full((50,50,3), 100, dtype=np.uint8)
            result = renderer.render(rgb,points,'surgical','test')
            np.testing.assert_array_equal(result[0,0],rgb[0,0])
            np.testing.assert_array_equal(result[25,25],[255,0,0])
            np.testing.assert_array_equal(rgb,np.full((50,50,3),100,dtype=np.uint8))

    def test_generation_failure_does_not_attempt_recognition(self):
        engine = Inference.__new__(Inference)
        result = engine.process({'input_path':None,'generation_status':'mask_generation_failed'})
        self.assertEqual(set(result),{'N1','R0'})
        self.assertTrue(all(f['status']=='mask_generation_failed' and f['embedding'] is None for f in result.values()))

    def test_missing_enrollment_is_not_resolved_using_probe_ground_truth(self):
        def row(source, identity, role):
            return {'job_id':source,'source_id':source,'identity':identity,'role':role,
                    'dataset':'test','episode':'e1','employee':True,'condition':'unmasked',
                    'input_path':'x','generation_status':'not_applicable','mask_label':'no-mask'}
        jobs = [row('g1','e1','gallery'),row('g2','e2','gallery'),row('p','e2','probe')]
        features = {'g1':{'N1':{'status':'ok','embedding':[1,0]}},
                    'g2':{'N1':{'status':'no_face','embedding':None}},
                    'p':{'N1':{'status':'ok','embedding':[1,0]}}}
        predictions, gallery = evaluate(jobs, features, 'N1', 'unmasked', .5)
        self.assertEqual(gallery['unenrolled_identities'],['e2'])
        self.assertEqual(len(predictions),1)
        self.assertTrue(predictions[0]['accepted'])
        self.assertEqual(predictions[0]['nearest_identity'],'e1')
        self.assertNotEqual(predictions[0]['identity'],predictions[0]['nearest_identity'])
        features['g1']['N1']={'status':'no_face','embedding':None}
        predictions,_ = evaluate(jobs,features,'N1','unmasked',.5)
        self.assertEqual(predictions[0]['status'],'no_gallery')
        self.assertFalse(predictions[0]['accepted'])

    def test_episode_stratified_paired_bootstrap_zero_for_identical_methods(self):
        rows=[]
        for episode in ('e1','e2'):
            for employee in (False,True):
                for i in range(3):
                    identity=f'{episode}:{employee}:{i}'
                    rows.append({'episode':episode,'employee':employee,'identity':identity,
                                 'source_id':identity,'status':'ok','accepted':employee,
                                 'nearest_identity':identity})
        intervals=clustered_interval(rows,rows,samples=100)
        self.assertTrue(all(value==[0,0] for value in intervals.values()))


if __name__ == '__main__':
    unittest.main()
