"""
Training loop for one detector head (step 6 of the guide).

Each run saves to Drive, in checkpoints/detector/<run_name>/: weights, config.json and the
loss curves, as soon as they are produced (Colab can disconnect any time). The best
checkpoint is picked on the SYNTHETIC validation split, never on the MAD test set.

Usage (once implemented):

    python -m src.detector.train --class 02Unicorn --variant two --data synthetic
"""

from __future__ import annotations

from pathlib import Path

from .common import RunConfig


def train(cfg: RunConfig) -> Path:
    """Trains the variant described by `cfg` and returns the folder of the best checkpoint."""
    raise NotImplementedError("step 6")
