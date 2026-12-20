"""Frozen CPU ArcFace inference with an explicit RGB/shape/normalization contract."""
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from skimage.transform import SimilarityTransform

ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                             [56.0252, 71.7366], [41.5493, 92.3655],
                             [70.7299, 92.2041]], dtype=np.float32)


def cpu_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=['CPUExecutionProvider'])


def standard_five(shape):
    """iBUG68 -> image-left eye, image-right eye, nose, left mouth, right mouth."""
    points = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)], dtype=np.float32)
    return np.array([points[36:42].mean(axis=0), points[42:48].mean(axis=0),
                     points[30], points[48], points[54]], dtype=np.float32)


def align_rgb(image, landmarks):
    landmarks = np.asarray(landmarks, dtype=np.float32)
    if landmarks.shape != (5, 2) or not np.isfinite(landmarks).all():
        raise ValueError('Expected five finite, ordered standard landmarks')
    transform = SimilarityTransform()
    if not transform.estimate(landmarks, ARCFACE_TEMPLATE):
        raise ValueError('Degenerate alignment landmarks')
    matrix = transform.params[:2].astype(np.float64)
    crop = cv2.warpAffine(image, matrix, (112, 112), borderValue=0)
    return crop, matrix


class ArcFace:
    def __init__(self, path):
        graph = onnx.load(str(path))
        operations = {node.op_type for node in graph.graph.node[:8]}
        if {'Sub', 'Mul'} <= operations:
            raise ValueError('This adapter requires the external-normalization w600k_r50 model')
        self.session = cpu_session(path)
        self.input = self.session.get_inputs()[0]
        self.output = self.session.get_outputs()[0]
        if self.input.shape[1:] != [3, 112, 112] or self.output.shape[-1] != 512:
            raise ValueError(f'Unexpected ArcFace contract: {self.input.shape}, {self.output.shape}')
        self.contract = {'input': self.input.shape, 'output': self.output.shape,
                         'channels': 'RGB', 'normalization': '(x-127.5)/127.5',
                         'providers': self.session.get_providers(), 'threads': 1}

    def encode_crop(self, crop):
        if crop.shape != (112, 112, 3) or crop.dtype != np.uint8:
            raise ValueError('Expected a 112x112 RGB uint8 aligned crop')
        tensor = np.ascontiguousarray(((crop.astype(np.float32) - 127.5) / 127.5)
                                     .transpose(2, 0, 1)[None])
        vector = self.session.run([self.output.name], {self.input.name: tensor})[0].reshape(-1)
        norm = np.linalg.norm(vector)
        if vector.size != 512 or not np.isfinite(vector).all() or norm <= 0:
            raise ValueError('Invalid ArcFace embedding')
        return vector / norm

    def encode(self, image, landmarks):
        crop, matrix = align_rgb(image, landmarks)
        return self.encode_crop(crop), matrix


class ScrfdDetector:
    def __init__(self, path):
        from .vendor.insightface.scrfd import SCRFD
        self.session = cpu_session(path)
        self.detector = SCRFD(model_file=str(path), session=self.session)
        self.detector.prepare(0, input_size=(640, 640), det_thresh=0.5)

    def detect(self, rgb):
        boxes, points = self.detector.detect(np.ascontiguousarray(rgb[:, :, ::-1]),
                                            input_size=(640, 640), max_num=0)
        if len(boxes) != 1:
            return None, None, 'no_face' if len(boxes) == 0 else 'multiple_faces'
        left, top, right, bottom = boxes[0, :4]
        height, width = rgb.shape[:2]
        box = (max(0, int(np.floor(top))), min(width - 1, int(np.ceil(right))),
               min(height - 1, int(np.ceil(bottom))), max(0, int(np.floor(left))))
        return box, points[0].astype(np.float32), 'ok'
