"""
Frozen backbone + single/two-stream heads (step 4 of the guide).

The backbone is the SAME one SplatPose uses: EfficientNet-B4 from the implementation
bundled in the official repo (third_party/SplatPose/models/backbones/efficientnet, lukemelas
weights efficientnet-b4-6ed6700e.pth), blocks (1, 5, 9, 21). We import it from there and
leave third_party untouched, like src/splatpose does. Not timm: timm's B4 weights are
different, so the features would not be the ones of the fixed comparison.

The two heads differ ONLY in their input:
- single-stream ("Image only"):  F(x)
- two-stream    ("Image + ref."): [F(x), F(r), |F(x) - F(r)|]
"""

from __future__ import annotations

import torch
from torch import nn


def load_splatpose_backbone() -> nn.Module:
    """SplatPose's EfficientNet-B4, frozen and in eval(). Returns the features of the 4 blocks."""
    raise NotImplementedError("step 4")


class Detector(nn.Module):
    """Shared frozen backbone + light head that predicts the defect-mask logits.

    Args:
        two_stream: False = "Image only", True = "Image + ref.".
    """

    def __init__(self, two_stream: bool):
        super().__init__()
        raise NotImplementedError("step 4")

    def train(self, mode: bool = True):
        """Keeps the backbone in eval() even while the head trains, otherwise EfficientNet's
        BatchNorm statistics drift on our data and the features stop matching SplatPose's."""
        raise NotImplementedError("step 4")

    def forward(self, x: torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
        """x, ref: (B, 3, 224, 224), ImageNet-normalized. Returns logits (B, 1, 224, 224)."""
        raise NotImplementedError("step 4")
