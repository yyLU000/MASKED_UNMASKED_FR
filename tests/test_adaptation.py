import importlib.util
import unittest
from unittest.mock import Mock

AVAILABLE=importlib.util.find_spec('onnxruntime') is not None
if AVAILABLE:
    import numpy as np
    from mufr.adaptation.detector import CropAwareDetector,restore_candidate,select_target
    from run_detection_adaptation import evaluate_all


@unittest.skipUnless(AVAILABLE,'Use the ArcFace environment')
class AdaptationTests(unittest.TestCase):
    def candidate(self,box,width=160,height=160,confidence=.9):
        return restore_candidate([*box,confidence],np.zeros((5,2)),0,width,height,320)

    def test_padding_coordinates_restore_to_original_pixels(self):
        c=restore_candidate([30,40,130,140,.9],[[40,50]]*5,20,160,160,320)
        self.assertEqual(c['xyxy'],[10,20,110,120])
        self.assertEqual(c['points'][0],[20,30])
        self.assertAlmostEqual(c['inside_fraction'],1)
        c=restore_candidate([0,0,100,100,.9],np.zeros((5,2)),40,160,160,320)
        self.assertEqual(c['xyxy'],[0,0,60,60])
        self.assertAlmostEqual(c['inside_fraction'],.36)

    def test_small_background_face_never_becomes_target_by_itself(self):
        small=self.candidate([0,110,12,124])
        self.assertEqual(select_target([small],160,160),(None,'no_valid_target'))
        main=self.candidate([20,15,145,150],confidence=.8)
        chosen,status=select_target([small,main],160,160)
        self.assertEqual(status,'ok');self.assertEqual(chosen,main)

    def test_ambiguous_faces_are_rejected_and_duplicates_merged(self):
        a=self.candidate([5,25,75,135]);b=self.candidate([85,25,155,135])
        self.assertEqual(select_target([a,b],160,160),(None,'ambiguous_target'))
        duplicate=self.candidate([6,26,76,136],confidence=.8)
        self.assertEqual(select_target([a,duplicate],160,160),(a,'ok'))

    def test_full_frame_delegates_to_legacy_for_every_profile(self):
        detector=CropAwareDetector.__new__(CropAwareDetector)
        detector.legacy=Mock();points=np.zeros((5,2))
        detector.legacy.detect.return_value=((0,100,100,0),points,'ok')
        rgb=np.zeros((160,160,3),dtype=np.uint8)
        for profile in ('legacy640','scale320','pad640','multi_target'):
            box,kps,status,info=detector.detect(rgb,profile,'frame')
            self.assertEqual(status,'ok');self.assertIs(kps,points)
            self.assertEqual(info['path'],'legacy640')
        detector.legacy.detector.detect.assert_not_called()
        with self.assertRaises(ValueError):detector.detect(rgb,'multi_target','unknown')

    def test_real_gallery_and_cosine_branch_survive_adapter(self):
        jobs=[]
        for role in ('gallery','probe'):
            jobs.append(dict(job_id=role,source_id=role,identity='staff',role=role,view='real',
                             dataset='mfr2',episode='real',employee=True,gallery_order=0,
                             input_path='x',generation_status='not_applicable'))
        features={j['job_id']:{'N2':{'status':'ok','embedding':[1.,0.]}} for j in jobs}
        rows,gallery=evaluate_all(jobs,features,'N2','real',1,.5)
        self.assertEqual(gallery['successful_templates'],1)
        self.assertEqual(rows[0]['score'],1)
        self.assertTrue(rows[0]['accepted'])
        self.assertEqual(rows[0]['method'],'N2')

    def test_failed_first_registration_is_not_replaced_by_a_later_photo(self):
        base=dict(identity='staff',dataset='test',episode='e1',employee=True,
                  input_path='x',generation_status='ok')
        jobs=[dict(base,job_id='g1',source_id='g1',role='gallery',view='tight',gallery_order=0),
              dict(base,job_id='g2',source_id='g2',role='gallery',view='tight',gallery_order=1),
              dict(base,job_id='p',source_id='p',role='probe',view='masked',gallery_order=10)]
        features={j['job_id']:{'N2':{'status':'ok','embedding':[1.,0.]}} for j in jobs}
        features['g1']['N2']={'status':'no_face','embedding':None}
        one,gallery=evaluate_all(jobs,features,'N2','masked',1,.5)
        self.assertEqual(gallery['planned_templates'],1)
        self.assertEqual(gallery['successful_templates'],0)
        self.assertEqual(one[0]['status'],'no_gallery')
        self.assertFalse(one[0]['accepted'])
        three,gallery=evaluate_all(jobs,features,'N2','masked',3,.5)
        self.assertEqual(gallery['successful_templates'],1)
        self.assertTrue(three[0]['accepted'])


if __name__=='__main__':unittest.main()
