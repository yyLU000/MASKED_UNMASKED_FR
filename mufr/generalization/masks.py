"""Official MaskTheFace template assets, with a documented deterministic renderer."""
import configparser
import hashlib

import cv2
import numpy as np
from PIL import Image

from mufr.preprocess import MASK_COLOURS

STYLES = ('polygon', 'surgical', 'n95', 'cloth')


class MaskRenderer:
    def __init__(self, assets):
        config = configparser.ConfigParser()
        config.read(assets / 'masks.cfg')
        self.templates = {}
        for style, section in [('surgical', 'surgical_blue'), ('n95', 'N95'), ('cloth', 'cloth')]:
            record = config[section]
            image = np.asarray(Image.open(assets / record['template'].split('/')[-1]).convert('RGBA')).copy()
            if style == 'cloth':
                yy, xx = np.indices(image.shape[:2])
                gain = np.where(((xx // 24 + yy // 24) % 2)[..., None], .7, 1.15)
                image[:, :, :3] = np.clip(image[:, :, :3].astype(float) * gain, 0, 255).astype(np.uint8)
            anchors = np.array([[float(v) for v in record['mask_' + key].split(',')]
                                for key in ('a', 'b', 'c', 'f', 'e', 'd')], dtype=np.float32)
            self.templates[style] = image, anchors

    def render(self, rgb, points, style, source_id):
        points = np.asarray(points, dtype=np.float32)
        if points.shape != (68, 2) or not np.isfinite(points).all():
            raise ValueError('Invalid original-image mask landmarks')
        if style == 'polygon':
            image = rgb.copy()
            colour = int(hashlib.sha256(source_id.encode()).hexdigest()[:8], 16) % 3
            cv2.fillPoly(image, [points[list(range(1, 16)) + [29]].astype(np.int32)], MASK_COLOURS[colour])
            return image
        template, anchors = self.templates[style]
        # a,b,c,f,e,d -> upper cheeks, nose bridge, lower jaw and chin; no inference-time oracle.
        target = points[[1, 29, 15, 12, 8, 4]]
        matrix, _ = cv2.findHomography(anchors, target, method=0)
        if matrix is None or not np.isfinite(matrix).all():
            raise ValueError('Mask homography failed')
        warped = cv2.warpPerspective(template, matrix, (rgb.shape[1], rgb.shape[0]))
        alpha = warped[:, :, 3:4].astype(np.float32) / 255
        if np.count_nonzero(alpha > .5) < 16:
            raise ValueError('Mask projection is empty')
        return np.rint(rgb * (1 - alpha) + warped[:, :, :3] * alpha).clip(0, 255).astype(np.uint8)
