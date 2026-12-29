"""
Reference perturbation ("pose augmentation") for the two-stream head.

In Angelo's synthetic set the image and the reference are two renders from the SAME camera,
so outside the defect they are pixel-identical. At test time the reference is a render at the
pose ESTIMATED by SplatPose, with small pose and rendering errors. Without a perturbation the
two-stream head would learn the shortcut "any difference = defect", which fails on the test
set and gives exactly the false alarms we want to beat.

Only the reference is perturbed: the image and its mask stay aligned, so the mask is still
exact.

composite() is the other half of the same problem: it moves Angelo's rendered defect onto the
real MAD training photo of the same view, so the inspected image has MAD's style while the
reference stays a render, as at test time.
"""

from __future__ import annotations

import cv2
import numpy as np

from .common import SPLATPOSE_INPUT_SIZE

SIZE = SPLATPOSE_INPUT_SIZE


def background_color(img: np.ndarray) -> np.ndarray:
    """MAD-Sim backgrounds are uniform: the median of the image border is the background."""
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return np.median(border, axis=0)


def object_mask(img: np.ndarray, alpha: np.ndarray | None = None, thr: float = 30.0) -> np.ndarray:
    """Boolean mask of the object.

    With alpha, it is just alpha > 0. Without it, pixels far enough from the background color
    are the object; a small morphological open/close removes speckles and fills tiny holes.
    """
    if alpha is not None:
        return alpha > 127
    dist = np.linalg.norm(img.astype(np.float32) - background_color(img), axis=2)
    mask = (dist > thr).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool)


def jitter_reference(img: np.ndarray, obj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small perturbation of the reference (1-2 px shift, up to 2 deg rotation, blur, color).

    It imitates the errors of a render at an estimated pose. The color change touches only the
    object: renders and test images share the same plain background, and a uniformly shifted
    background would be an error that never happens.
    """
    gain, bias = rng.uniform(0.95, 1.05), rng.uniform(-6, 6)
    img = img.astype(np.float32)
    img[obj] = np.clip(img[obj] * gain + bias, 0, 255)
    img = img.astype(np.uint8)
    angle = rng.uniform(-2, 2)
    tx, ty = rng.uniform(-2, 2, size=2)
    m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, 1.0)
    m[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:                       # renders are often a bit softer than the photo
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.9))
    return out


def composite(real: np.ndarray, image: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Moves a rendered defect onto the real training photo of the same view: real + (image - clean).

    image and clean are renders of the edited and of the defect-free splat from the same camera,
    so their difference is the defect alone and zero elsewhere. The splat was fitted to these
    training photos, so it stays aligned with them and the defect lands in the right place.
    The result has MAD's image style everywhere outside the defect, like the test images.
    """
    out = real.astype(np.int16) + image.astype(np.int16) - clean.astype(np.int16)
    return np.clip(out, 0, 255).astype(np.uint8)
