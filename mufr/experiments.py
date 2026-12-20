"""Factorial detector/recognizer comparisons and the native SCRFD+ArcFace pipeline."""
from time import perf_counter

import dlib
import face_recognition
import face_recognition_models
import numpy as np

from .arcface import ArcFace, ScrfdDetector, standard_five
from .frozen_data import ROOT
from .preprocess import MODES, Preprocessor

CONTROLLED_ARMS = ('C00', 'C01', 'C10', 'C11')
ARMS = CONTROLLED_ARMS + ('N1',)
ARC_ARMS = ('C01', 'C11', 'N1')


def failure(status):
    return {'status': status, 'embedding': None, 'box': None,
            'landmarks': None, 'transform': None}


class ExperimentProcessor:
    def __init__(self, model_dir):
        start = perf_counter()
        self.arcface = ArcFace(model_dir / 'w600k_r50.onnx')
        self.scrfd = ScrfdDetector(model_dir / 'det_10g.onnx')
        self.predictor = dlib.shape_predictor(str(ROOT / 'models/shape_predictor_68_face_landmarks.dat'))
        self.dlib = dlib.face_recognition_model_v1(face_recognition_models.face_recognition_model_location())
        self.model_load_seconds = perf_counter() - start

    def encode_shared(self, image, box):
        top, right, bottom, left = box
        shape = self.predictor(image, dlib.rectangle(left, top, right, bottom))
        points = [(shape.part(i).x, shape.part(i).y) for i in range(68)]
        vector = np.asarray(self.dlib.compute_face_descriptor(image, shape, 1, 0.25))
        common = {'status': 'ok', 'box': list(box), 'landmarks': points, 'transform': None}
        if not np.isfinite(vector).all():
            raise ValueError('Non-finite dlib descriptor')
        dlib_feature = {**common, 'embedding': vector.tolist()}
        five = standard_five(shape)
        try:
            vector, matrix = self.arcface.encode(image, five)
        except ValueError as error:
            if 'alignment' not in str(error):
                raise
            return dlib_feature, failure('alignment_failed')
        arc_feature = {**common, 'landmarks': five.tolist(), 'transform': matrix.tolist(),
                       'embedding': vector.tolist()}
        return dlib_feature, arc_feature

    def process(self, row):
        image = face_recognition.load_image_file(str(ROOT / row['path']))
        inputs = {'unmasked': image}
        if row['role'] == 'probe' and row['masked_path']:
            masked = face_recognition.load_image_file(str(ROOT / row['masked_path']))
            inputs.update(masked_controlled=masked, masked_redetected=masked)
        modes = MODES if row['role'] == 'probe' else ('unmasked',)
        results = {arm: {} for arm in ARMS}
        timings = {}
        for mode in modes:
            if mode == 'masked_controlled':
                active = CONTROLLED_ARMS  # Native SCRFD has no oracle-box-only landmark path.
            else:
                active = ARMS
            if mode not in inputs:
                for arm in active:
                    results[arm][mode] = failure('mask_generation_failed')
                continue
            rgb = inputs[mode]
            start = perf_counter()
            if mode in ('unmasked', 'masked_controlled'):
                hog_box = row['original_box']
                hog_status = row['original_detection_status']
            else:
                hog_box, hog_status = Preprocessor.detect(rgb)
            timings[mode + ':hog_detection'] = (perf_counter() - start) * 1000
            start = perf_counter()
            if mode == 'masked_controlled':
                scrfd_box, scrfd_points, scrfd_status = hog_box, None, hog_status
            else:
                scrfd_box, scrfd_points, scrfd_status = self.scrfd.detect(rgb)
            timings[mode + ':scrfd_detection'] = (perf_counter() - start) * 1000
            for box, status, dlib_arm, arc_arm in (
                    (hog_box, hog_status, 'C00', 'C01'),
                    (scrfd_box, scrfd_status, 'C10', 'C11')):
                if box is None:
                    results[dlib_arm][mode] = failure(status)
                    results[arc_arm][mode] = failure(status)
                    continue
                if mode == 'masked_controlled' and dlib_arm == 'C10':
                    results['C10'][mode] = results['C00'][mode]
                    results['C11'][mode] = results['C01'][mode]
                    continue
                start = perf_counter()
                dlib_feature, arc_feature = self.encode_shared(rgb, box)
                results[dlib_arm][mode], results[arc_arm][mode] = dlib_feature, arc_feature
                timings[mode + ':' + dlib_arm + '+' + arc_arm] = (perf_counter() - start) * 1000
            if 'N1' in active:
                if scrfd_box is None:
                    results['N1'][mode] = failure(scrfd_status)
                else:
                    start = perf_counter()
                    try:
                        vector, matrix = self.arcface.encode(rgb, scrfd_points)
                        results['N1'][mode] = {'status': 'ok', 'embedding': vector.tolist(),
                                               'box': list(scrfd_box), 'landmarks': scrfd_points.tolist(),
                                               'transform': matrix.tolist()}
                    except ValueError as error:
                        if 'alignment' not in str(error):
                            raise
                        results['N1'][mode] = failure('alignment_failed')
                    timings[mode + ':N1_encoding'] = (perf_counter() - start) * 1000
        return {'features': results, 'timings_ms': timings,
                'worker_model_load_seconds': self.model_load_seconds}
