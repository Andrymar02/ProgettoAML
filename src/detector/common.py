"""
Shared constants and helpers for Part 3 (learned detector, owner: Francesco).

Why this file exists: every other module in src/detector needs the same paths, the same
class names and, above all, the same image preprocessing as SplatPose. If the detector saw
the images differently from SplatPose's fixed comparison (other resolution, other backbone
weights, other image score), Table 2 would not be an apples-to-apples comparison. So the
numbers below are copied from the official code in third_party/SplatPose (we read it, we
don't touch it), and live in one place.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

# --- Paths ------------------------------------------------------------------------------------

# repo root = two levels up from this file (src/detector/common.py -> src -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]
SPLATPOSE_DIR = REPO_ROOT / "third_party" / "SplatPose"
METRICS_CSV = REPO_ROOT / "results" / "metrics.csv"

# Shared Drive folder as mounted by notebooks/00_setup_colab.ipynb. Override with the
# AML_DRIVE_ROOT env var when running outside Colab.
DRIVE_ROOT = Path(os.environ.get("AML_DRIVE_ROOT", "/content/drive/MyDrive/AML_project"))
MAD_SIM_DIR = DRIVE_ROOT / "data" / "MAD-Sim"      # same folder Andrea links into SplatPose
SYNTHETIC_DIR = DRIVE_ROOT / "synthetic"            # Angelo: <class>/<edit_id>/{image,ref,mask}/
RENDERS_DIR = DRIVE_ROOT / "renders"                # Andrea: <class>/default/<img_name>.png
ANOMALY_MAPS_DIR = DRIVE_ROOT / "anomaly_maps"      # Andrea: <class>/default/<img_name>.npy
CHECKPOINTS_DIR = DRIVE_ROOT / "checkpoints" / "detector"

# GPU on Colab, CPU on a laptop without one: the same code runs in both places
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Dataset ----------------------------------------------------------------------------------

# MAD class codes, the same strings Andrea passes to run_class.py --class
CLASSES = ["02Unicorn", "03Mallard", "07Owl", "16Cat"]
# subfolders of <class>/test/ and <class>/ground_truth/ in MAD-Sim (plus test/good)
DEFECT_TYPES = ["Stains", "Missing", "Burrs"]

# --- How SplatPose preprocesses images and builds its anomaly map ---------------------------
# (third_party/SplatPose/train_and_render.py and PAD_utils/config_effnet.yaml)

SPLATPOSE_INPUT_SIZE = 224                     # transforms.Resize(224) before the backbone
SPLATPOSE_MEAN = (0.485, 0.456, 0.406)         # ImageNet normalization
SPLATPOSE_STD = (0.229, 0.224, 0.225)
# EfficientNet-B4 from the implementation bundled with SplatPose (lukemelas weights
# efficientnet-b4-6ed6700e.pth): outlayers [1,2,3,4] -> blocks [1,5,9,21],
# channels [24,32,56,160], strides [2,4,8,16].
SPLATPOSE_EFFNET_BLOCKS = (1, 5, 9, 21)
SPLATPOSE_EFFNET_PLANES = (24, 32, 56, 160)
SPLATPOSE_EFFNET_STRIDES = (2, 4, 8, 16)
SPLATPOSE_GAUSSIAN_SIGMA = 4                   # gaussian_filter on the 224x224 map
# Image score = max of the smoothed map. SplatPose then min-max normalizes all maps of a
# class together: that changes the scale, not the AUROCs.

# --- Image preprocessing shared by every dataset -----------------------------------------------

def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> float 3xHxW, ImageNet-normalized like SplatPose's tf_img."""
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(SPLATPOSE_MEAN)[:, None, None]
    std = torch.tensor(SPLATPOSE_STD)[:, None, None]
    return (t - mean) / std


def denormalize(t: torch.Tensor) -> np.ndarray:
    """Inverse of to_tensor, for plotting."""
    mean = torch.tensor(SPLATPOSE_MEAN)[:, None, None]
    std = torch.tensor(SPLATPOSE_STD)[:, None, None]
    return ((t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


# --- metrics.csv labels -----------------------------------------------------------------------
# Same convention as Andrea's run_class.py: the 'parte' column says which experiment the
# row belongs to (he uses "parte1_riproduzione"), the 'config' column says which variant.

PARTE_TABLE2 = "parte3_tabella2"
PARTE_TYPES = "parte3_tipi"            # per-type + unseen types (3x3 matrix)
PARTE_SCALING = "parte3_scaling"
PARTE_CROSS_OBJECT = "parte3_crossobject"


# --- Reproducibility --------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seeds python, numpy and torch so that a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class RunConfig:
    """Everything that identifies one training run. Saved next to the checkpoint."""

    variant: str                      # "single" | "two"
    classname: str                    # training class, e.g. "02Unicorn"
    data: str = "synthetic"           # "mock" | "synthetic" | "composite" (synthetic defects
                                      # moved onto the real MAD training photos)
    types: list[str] | None = None    # keep only these defect types (None = all)
    max_samples: int | None = None    # cap on training samples, for the scaling curve
    seed: int = 0
    lr: float = 1e-3
    lr_schedule: str = "cosine"       # "cosine" (from lr down to 0 at the last iteration) | "constant"
    batch_size: int = 8
    iters: int = 3000
    extra: dict = field(default_factory=dict)

    @property
    def config_label(self) -> str:
        """Short label for the 'config' column of metrics.csv, in the spirit of Andrea's
        'default' / 'iters_15k'. The class is not in here: it has its own column."""
        types = "all" if not self.types else "+".join(t.lower() for t in self.types)
        n = "full" if self.max_samples is None else str(self.max_samples)
        return f"{self.variant}_stream_{self.data}_{types}_{n}_s{self.seed}"

    @property
    def run_name(self) -> str:
        """Folder name under checkpoints/detector/ (needs the class, unlike the CSV label)."""
        return f"{self.classname}_{self.config_label}"


def save_config(cfg: RunConfig, out_dir: Path) -> Path:
    """Writes config.json into the run folder and returns its path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "config.json"
    payload = asdict(cfg) | {"config_label": cfg.config_label, "run_name": cfg.run_name}
    path.write_text(json.dumps(payload, indent=2))
    return path
