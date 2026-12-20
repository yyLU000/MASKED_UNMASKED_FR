"""Only frozen forward passes; no identity labels are used to produce features."""
from time import perf_counter

import face_recognition
import numpy as np
from PIL import Image

from mufr.arcface import ArcFace, ScrfdDetector
from mufr.frozen_data import ROOT
from mufr.preprocess import Preprocessor


def failed(status):
    return {'status': status, 'embedding': None, 'box': None, 'landmarks': None, 'transform': None}


class Inference:
    def __init__(self):
        model_dir = ROOT / 'models/arcface/buffalo_l'
        self.arcface = ArcFace(model_dir / 'w600k_r50.onnx')
        self.detector = ScrfdDetector(model_dir / 'det_10g.onnx')

    def process(self, job):
        if not job['input_path']:
            return {'N1': failed(job['generation_status']), 'R0': failed(job['generation_status'])}
        rgb = np.asarray(Image.open(ROOT / job['input_path']).convert('RGB'))
        start = perf_counter()
        reused = job['native_status'] is not None
        if reused:
            box, points, status = job['native_box'], job['native_points'], job['native_status']
        else:
            box, points, status = self.detector.detect(rgb)
        if status != 'ok':
            native = failed(status)
        else:
            try:
                vector, matrix = self.arcface.encode(rgb, points)
            except ValueError as error:
                if 'alignment' not in str(error):
                    raise
                native = failed('alignment_failed')
            else:
                native = {'status': 'ok', 'embedding': vector.tolist(), 'box': list(box),
                          'landmarks': np.asarray(points).tolist(), 'transform': matrix.tolist()}
        native['elapsed_ms'] = (perf_counter() - start) * 1000
        native['cached_detection'] = reused
        start = perf_counter()
        box, status = Preprocessor.detect(rgb)
        if box is None:
            classical = failed(status)
        else:
            vector = face_recognition.face_encodings(rgb, known_face_locations=[box],
                                                     num_jitters=1, model='small')[0]
            if not np.isfinite(vector).all():
                raise ValueError('Non-finite dlib encoding')
            classical = {'status': 'ok', 'embedding': vector.tolist(), 'box': list(box),
                         'landmarks': None, 'transform': None}
        classical['elapsed_ms'] = (perf_counter() - start) * 1000
        return {'N1': native, 'R0': classical}
