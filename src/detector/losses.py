"""
Focal + Dice loss (as in DRAEM) and the post-processing from logits to scores (step 5 of the guide).

A defect often covers less than 1% of the pixels: with plain cross-entropy the head learns
to say "all normal" and still gets a low loss. Focal down-weights the easy pixels, Dice
measures overlap and does not care how small the defect is. Focal comes from torchvision;
Dice is not in torch/torchvision and would need an extra dependency for five lines.

Post-processing copies SplatPose (third_party/SplatPose/train_and_render.py): the map is
smoothed with a gaussian (sigma=4) at 224x224, and that smoothed map is used both for the
pixel metrics and, through its max, for the image score. Using the same rule keeps Table 2
fair: a gain must come from the head, not from the scoring. SplatPose's global min-max
normalization is left out: it does not change the ranking, so AUROC and AUPRO stay the same.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torchvision.ops import sigmoid_focal_loss

from .common import SPLATPOSE_GAUSSIAN_SIGMA

FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75   # weight of defect pixels (background gets 1 - alpha): defects are rare


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-pixel binary focal loss (torchvision's), averaged over all pixels. gamma silences
    the pixels that are already right (almost all the background); alpha weighs defect pixels,
    1 - alpha the rest."""
    return sigmoid_focal_loss(logits, target, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, reduction="mean")


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - soft Dice between sigmoid(logits) and the mask, computed per image, then averaged.

    eps keeps it finite on normal samples (empty mask): there the loss is sum(p) / (sum(p) + eps),
    so it pushes the whole map towards zero.
    """
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    dice = (2 * inter + eps) / (p.sum(1) + t.sum(1) + eps)
    return (1 - dice).mean()


def detector_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Total loss = focal + Dice."""
    return focal_loss(logits, target) + dice_loss(logits, target)


def anomaly_maps(logits: torch.Tensor) -> np.ndarray:
    """From the detector's logits (N, 1, 224, 224) to the anomaly maps used for evaluation:
    sigmoid, then the same gaussian smoothing as SplatPose. Returns (N, 224, 224) float32."""
    probs = torch.sigmoid(logits.detach()).squeeze(1).float().cpu().numpy()
    return np.stack([gaussian_filter(m, sigma=SPLATPOSE_GAUSSIAN_SIGMA) for m in probs])


def image_score(anomaly_map: np.ndarray) -> float:
    """Image score with SplatPose's rule: the max of the (already smoothed) anomaly map."""
    return float(anomaly_map.max())
