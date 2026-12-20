import numpy as np
from PIL import Image

from mufr.arcface import ArcFace
from mufr.frozen_data import ROOT
from .detector import CropAwareDetector


def failed(status):
    return {'status':status,'embedding':None,'box':None,'landmarks':None,'transform':None,'details':None}


class AdaptedInference:
    def __init__(self,profile):
        self.profile=profile
        self.detector=CropAwareDetector()
        self.encoder=ArcFace(ROOT/'models/arcface/buffalo_l/w600k_r50.onnx')

    def feature(self,rgb,profile,kind):
        box,points,status,details=self.detector.detect(rgb,profile,kind)
        if status!='ok':
            result=failed(status);result['details']=details;return result
        vector,matrix=self.encoder.encode(rgb,points)
        return {'status':'ok','embedding':vector.tolist(),'box':list(box),'landmarks':points.tolist(),
                'transform':matrix.tolist(),'details':details}

    def process(self,job):
        if not job['input_path']:
            return {'N1':failed(job['generation_status']),'N2':failed(job['generation_status'])}
        rgb=np.asarray(Image.open(ROOT/job['input_path']).convert('RGB'))
        legacy=self.feature(rgb,'legacy640',job['input_kind'])
        adapted=legacy if job['input_kind']=='frame' or self.profile=='legacy640' else self.feature(rgb,self.profile,job['input_kind'])
        return {'N1':legacy,'N2':adapted}
