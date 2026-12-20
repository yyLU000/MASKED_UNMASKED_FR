"""Controlled synthetic occlusion and independent masked-face detection."""

import hashlib

import cv2
import dlib
import face_recognition
import numpy as np

MODES = ("unmasked", "masked_controlled", "masked_redetected")
MASK_COLOURS = ((220, 230, 235), (100, 175, 205), (50, 50, 55))  # RGB


class Preprocessor:
    def __init__(self, predictor_path):
        self.predictor = dlib.shape_predictor(str(predictor_path))

    @staticmethod
    def detect(image):
        locations = face_recognition.face_locations(image, number_of_times_to_upsample=1,
                                                    model="hog")
        if len(locations) != 1:
            return None, "no_face" if not locations else "multiple_faces"
        return locations[0], "ok"

    def mask(self, image, box, source_id):
        top, right, bottom, left = box
        shape = self.predictor(image, dlib.rectangle(left, top, right, bottom))
        indices = list(range(1, 16)) + [29]
        polygon = np.array([(shape.part(i).x, shape.part(i).y) for i in indices],
                           dtype=np.int32)
        style = int(hashlib.sha256(source_id.encode()).hexdigest()[:8], 16) % len(MASK_COLOURS)
        masked = image.copy()
        cv2.fillPoly(masked, [polygon], MASK_COLOURS[style])
        return masked, style

    @staticmethod
    def encode(image, box):
        # Re-estimate the five alignment landmarks from the actual input pixels.
        encodings = face_recognition.face_encodings(
            image, known_face_locations=[box], num_jitters=1, model="small")
        return {"status": "ok", "embedding": encodings[0].tolist()} if encodings else {
            "status": "encoding_failed", "embedding": None}

    def process(self, path, source_id, probe):
        modes = MODES if probe else ("unmasked",)
        try:
            image = face_recognition.load_image_file(str(path))
        except (OSError, ValueError):
            return {mode: {"status": "image_read_failed", "embedding": None}
                    for mode in modes}, None
        box, status = self.detect(image)
        if box is None:
            return {mode: {"status": status, "embedding": None} for mode in modes}, None
        result = {"unmasked": self.encode(image, box)}
        if not probe:
            return result, None
        masked, style = self.mask(image, box, source_id)
        result["masked_controlled"] = self.encode(masked, box)
        masked_box, masked_status = self.detect(masked)
        result["masked_redetected"] = self.encode(masked, masked_box) if masked_box else {
            "status": masked_status, "embedding": None}
        for mode in modes:
            result[mode]["mask_style"] = style if mode != "unmasked" else None
        # Oracle location in controlled mode; no original-image landmarks are used in encoding.
        return result, np.concatenate([image, masked], axis=1)
