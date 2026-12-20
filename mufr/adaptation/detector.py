import cv2
import numpy as np

from mufr.arcface import ScrfdDetector
from mufr.frozen_data import ROOT

PROFILES = ('legacy640', 'scale320', 'pad640', 'multi_target')


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return intersection / max(area_a+area_b-intersection, 1e-12)


def restore_candidate(box, points, padding, width, height, scale):
    raw = np.asarray(box[:4], dtype=float) - padding
    clipped = raw.copy()
    clipped[[0,2]] = np.clip(clipped[[0,2]],0,width-1)
    clipped[[1,3]] = np.clip(clipped[[1,3]],0,height-1)
    raw_area = max(0,raw[2]-raw[0])*max(0,raw[3]-raw[1])
    area = max(0,clipped[2]-clipped[0])*max(0,clipped[3]-clipped[1])
    return {'xyxy':clipped.tolist(),'points':(np.asarray(points,dtype=float)-padding).tolist(),
            'confidence':float(box[4]),'scale':scale,'area_fraction':area/(width*height),
            'inside_fraction':area/max(raw_area,1e-12)}


def select_target(candidates, width, height):
    filtered = [c for c in candidates if c['area_fraction']>=.10 and c['inside_fraction']>=.6]
    if not filtered:
        return None,'no_valid_target'
    # Keep the most confident coordinates for duplicate detections of the same face.
    merged = []
    for candidate in sorted(filtered,key=lambda c:-c['confidence']):
        if all(iou(candidate['xyxy'],c['xyxy'])<.4 for c in merged):
            merged.append(candidate)
    def rank(c):
        x1,y1,x2,y2=c['xyxy']
        distance=((x1+x2-width)/width)**2+((y1+y2-height)/height)**2
        return c['area_fraction']*max(0,1-min(distance,1))
    merged.sort(key=lambda c:(-rank(c),-c['confidence']))
    if len(merged)>1 and iou(merged[0]['xyxy'],merged[1]['xyxy'])<.3 and rank(merged[1])>=.8*rank(merged[0]):
        return None,'ambiguous_target'
    return merged[0],'ok'


class CropAwareDetector:
    def __init__(self):
        self.legacy = ScrfdDetector(ROOT/'models/arcface/buffalo_l/det_10g.onnx')

    def detect(self, rgb, profile='legacy640', input_kind='frame'):
        if profile not in PROFILES or input_kind not in ('frame','face_crop'):
            raise ValueError('Explicit supported detection profile and input kind required')
        if input_kind=='frame' or profile=='legacy640':
            box,points,status=self.legacy.detect(rgb)
            return box,points,status,{'forwards':1,'candidates':None,'path':'legacy640'}
        height,width=rgb.shape[:2]
        padding=round(.25*max(height,width)) if profile in ('pad640','multi_target') else 0
        image=cv2.copyMakeBorder(rgb,padding,padding,padding,padding,cv2.BORDER_CONSTANT,value=(0,0,0)) if padding else rgb
        scales=(160,320,640) if profile=='multi_target' else ((320,) if profile=='scale320' else (640,))
        candidates=[]
        for scale in scales:
            boxes,points=self.legacy.detector.detect(np.ascontiguousarray(image[:,:,::-1]),
                                                   input_size=(scale,scale),max_num=0)
            candidates.extend(restore_candidate(box,kps,padding,width,height,scale)
                              for box,kps in zip(boxes,points))
        info={'forwards':len(scales),'candidates':candidates,'padding':padding,'path':profile}
        if profile=='multi_target':
            selected,status=select_target(candidates,width,height)
        else:
            status='ok' if len(candidates)==1 else ('no_face' if not candidates else 'multiple_faces')
            selected=candidates[0] if status=='ok' else None
        if selected is None:
            return None,None,status,info
        left,top,right,bottom=selected['xyxy']
        box=(int(np.floor(top)),int(np.ceil(right)),int(np.ceil(bottom)),int(np.floor(left)))
        info['selected']=selected
        return box,np.asarray(selected['points'],dtype=np.float32),status,info
