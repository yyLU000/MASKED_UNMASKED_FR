"""Matched occlusion and an independent, hand-crafted periocular descriptor."""
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

HOG = cv2.HOGDescriptor((96,40),(16,16),(8,8),(8,8),9)
CLAHE = cv2.createCLAHE(clipLimit=2., tileGridSize=(6,3))


def occlude(crop):
    image = crop.copy()
    image[64:] = 127
    return image


def unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('Degenerate eye descriptor')
    return vector/norm


def eye_descriptor(crop):
    gray = cv2.cvtColor(crop[24:64,8:104],cv2.COLOR_RGB2GRAY)
    band = CLAHE.apply(gray)
    hog = HOG.compute(band).ravel()
    lbp = local_binary_pattern(band,8,1,'uniform').astype(np.int32)
    cells = lbp.reshape(5,8,12,8).transpose(0,2,1,3).reshape(60,64)
    hist = np.bincount((cells+10*np.arange(60)[:,None]).ravel(),minlength=600)
    return unit(np.concatenate([unit(hog),unit(np.sqrt(hist))])).astype(np.float32)


def both(full_id, full_ok, eye_id, eye_ok):
    return full_ok & eye_ok & (full_id==eye_id)
