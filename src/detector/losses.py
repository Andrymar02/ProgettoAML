"""
Focal + Dice loss (as in DRAEM) and the image-level score (step 5 of the guide).

A defect often covers less than 1% of the pixels: with plain cross-entropy the head learns
to say "all normal" and still gets a low loss. Focal down-weights the easy pixels, Dice
measures overlap and does not care how small the defect is.
"""

from __future__ import annotations

import numpy as np
import torch


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0,
               alpha: float = 0.25) -> torch.Tensor:
    """Per-pixel binary focal loss."""
    raise NotImplementedError("step 5")


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - Dice between sigmoid(logits) and the mask."""
    raise NotImplementedError("step 5")


def detector_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Total loss = focal + Dice."""
    raise NotImplementedError("step 5")


def image_score(anomaly_map: np.ndarray) -> float:
    """Image score with SplatPose's rule: gaussian smoothing (sigma=4), then max. Using the
    same rule keeps Table 2 fair: a gain must come from the head, not from the scoring."""
    raise NotImplementedError("step 5")
