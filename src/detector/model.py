"""
Frozen backbone + learned head for the two detector variants (step 4 of the guide).

The backbone is the SAME one SplatPose uses for its fixed comparison: EfficientNet-B4 from
the implementation bundled in the official repo (third_party/SplatPose/models/backbones/
efficientnet, lukemelas weights efficientnet-b4-6ed6700e.pth), blocks (1, 5, 9, 21). We
import it from there and leave third_party untouched, like src/splatpose does. Not timm:
timm's B4 weights are different, so the features would not be the ones SplatPose compares.

The two variants share one Head class and differ ONLY in what the head receives:
- single-stream ("Image only"):   F(x)
- two-stream    ("Image + ref."): [F(x), F(r), |F(x) - F(r)|]
|F(x) - F(r)| is exactly what SplatPose thresholds with a fixed rule; here the head learns
which of those differences are real defects.

Usage:

    model = Detector(two_stream=True).to(DEVICE)
    logits = model(batch["image"], batch["ref"])      # (B, 1, 224, 224)
"""

from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F
from torch import nn

from .common import (SPLATPOSE_DIR, SPLATPOSE_EFFNET_BLOCKS, SPLATPOSE_EFFNET_PLANES,
                     SPLATPOSE_EFFNET_STRIDES, SPLATPOSE_INPUT_SIZE)


def load_splatpose_backbone() -> nn.Module:
    """SplatPose's EfficientNet-B4, frozen and in eval().

    Called with the same arguments SplatPose's own config ends up passing (outlayers
    [1,2,3,4] -> blocks [1,5,9,21], strides [2,4,8,16]). Its forward returns
    {"features": [4 tensors], "strides": [...]}. The pretrained weights are looked up at a
    path relative to SplatPose's folder and, if missing, downloaded from the official
    lukemelas release (then cached by torch).

    This is the only function that depends on third_party: if the import ever breaks, the
    same weights can be loaded with the efficientnet_pytorch package instead, here only.
    """
    if not SPLATPOSE_DIR.is_dir():
        raise FileNotFoundError(
            f"{SPLATPOSE_DIR} not found. Run notebooks/00_setup_colab.ipynb first "
            "(it clones the official SplatPose repo there)."
        )
    if str(SPLATPOSE_DIR) not in sys.path:
        sys.path.insert(0, str(SPLATPOSE_DIR))
    from models.backbones.efficientnet import efficientnet_b4  # SplatPose's own code

    backbone = efficientnet_b4(
        pretrained=True,
        outblocks=list(SPLATPOSE_EFFNET_BLOCKS),
        outstrides=list(SPLATPOSE_EFFNET_STRIDES),
        pretrained_model=str(SPLATPOSE_DIR / "retrieval" / "model" / "efficientnet-b4-6ed6700e.pth"),
    )
    backbone.requires_grad_(False)
    return backbone.eval()


class Head(nn.Module):
    """Light head: a list of 4 feature maps in, defect logits at 56x56 out.

    It knows nothing about the backbone or the variant: it only receives `in_channels`, one
    number per scale. Single- and two-stream use this same class, so they cannot differ in
    anything but their input.

    Args:
        in_channels: channels of each input feature map, e.g. [24, 32, 56, 160] for
            single-stream or three times that for two-stream.
        width: channels each scale is reduced to before fusing.
        prior: defect probability the head predicts everywhere at initialization (RetinaNet's
            trick, set through the bias of the last conv). Starting from "almost all normal"
            instead of p=0.5 everywhere makes focal + Dice converge much faster: on a batch of 16,
            loss 0.28 instead of 0.96 after 60 steps.
    """

    def __init__(self, in_channels: list[int], width: int = 64, prior: float = 0.01):
        super().__init__()
        # 1) one 1x1 conv per scale: brings every scale to the same number of channels
        self.reduce = nn.ModuleList(nn.Conv2d(c, width, kernel_size=1) for c in in_channels)
        # 2) fuse all scales together (after resizing them to the same grid) into one map
        self.fuse = nn.Sequential(
            nn.Conv2d(len(in_channels) * width, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),        # one channel: the defect logit
        )
        nn.init.constant_(self.fuse[-1].bias, -math.log((1 - prior) / prior))   # sigmoid = prior

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        # common grid = the stride-4 scale (56x56 for a 224 input): fine enough for small
        # defects, 4x cheaper than working at the stride-2 scale (112x112)
        size = feats[1].shape[-2:]
        reduced = [
            F.interpolate(conv(f), size=size, mode="bilinear", align_corners=False)
            for conv, f in zip(self.reduce, feats)
        ]
        return self.fuse(torch.cat(reduced, dim=1))


class Detector(nn.Module):
    """Frozen SplatPose backbone + learned Head. The only model class the rest of the code uses.

    Args:
        two_stream: False = "Image only" (the head sees F(x)),
                    True  = "Image + ref." (the head sees [F(x), F(r), |F(x) - F(r)|]).
    """

    def __init__(self, two_stream: bool):
        super().__init__()
        self.two_stream = two_stream
        self.backbone = load_splatpose_backbone()
        k = 3 if two_stream else 1
        self.head = Head([k * c for c in SPLATPOSE_EFFNET_PLANES])

    def train(self, mode: bool = True):
        """Keeps the backbone in eval() even while the head trains, otherwise EfficientNet's
        BatchNorm statistics drift on our data and the features stop matching SplatPose's."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image: torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
        """image, ref: (B, 3, 224, 224), ImageNet-normalized. Returns logits (B, 1, 224, 224)."""
        if self.two_stream and ref is None:
            raise ValueError("the two-stream detector needs the reference image")
        with torch.no_grad():                       # frozen: no gradients, less memory
            fx = self.backbone(image)["features"]
            fr = self.backbone(ref)["features"] if self.two_stream else None
        if self.two_stream:
            feats = [torch.cat([a, b, (a - b).abs()], dim=1) for a, b in zip(fx, fr)]
        else:
            feats = fx
        logits = self.head(feats)
        return F.interpolate(logits, size=SPLATPOSE_INPUT_SIZE, mode="bilinear", align_corners=False)
