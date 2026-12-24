"""
Evaluation of the learned detector on the MAD-Sim test set, and the matching SplatPose
baseline, for Table 2 and the four analyses (step 7 of the guide).

Metrics come from src/metrics.py (Germana's evaluate()), computed on 224x224 maps like
SplatPose does. SplatPose maps are not recomputed here: they are read from Andrea's
anomaly_maps/<class>/default/. Every number ends up as one row of results/metrics.csv,
written exactly like Andrea's run_class.py does.

Usage (once implemented):

    python -m src.detector.evaluate --checkpoint <run_dir> --class 02Unicorn
"""

from __future__ import annotations

import csv
import datetime
from pathlib import Path

from .common import METRICS_CSV


def predict(checkpoint_dir: Path, test_class: str):
    """Runs the saved detector on the test images of `test_class` (no grad). -> (maps, scores)"""
    raise NotImplementedError("step 7")


def evaluate_checkpoint(checkpoint_dir: Path, test_class: str) -> dict:
    """Metrics of the detector in `checkpoint_dir` on the test set of `test_class`."""
    raise NotImplementedError("step 7")


def evaluate_splatpose(test_class: str) -> dict:
    """Metrics of Andrea's SplatPose maps on the same test set (the comparison column)."""
    raise NotImplementedError("step 7")


def append_to_metrics_csv(classname: str, parte: str, config: str, image_auroc: float,
                          pixel_auroc: float, aupro: float, autore: str = "Francesco") -> None:
    """Appends one row to results/metrics.csv, matching the columns everyone agreed on.

    Same column order and date format as append_to_metrics_csv in
    src/splatpose/run_class.py, so Germana's table script reads both parts the same way.
    """
    today = datetime.date.today().isoformat()
    with open(METRICS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([classname, parte, config, image_auroc, pixel_auroc, aupro, today, autore])
    print(f"[detector] appended row to {METRICS_CSV}")
