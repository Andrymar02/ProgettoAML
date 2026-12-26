"""
Evaluation on the MAD-Sim test set: the learned detector and the SplatPose baseline, for
Table 2 and the four analyses (step 7 of the guide).

Only measurement happens here: no training, and nothing in the model or its training may be
changed after looking at these numbers (project rule).

Both methods go through exactly the same steps, so the comparison is fair:
    the same test images (matched by image id, e.g. "Burrs_0"),
    the same 224x224 masks, the same metric code (Germana's evaluate() in src/metrics.py),
    per type as well: "all" = every test image, "Stains" = good + Stains images, and so on.

The detector's maps are post-processed like SplatPose's (losses.anomaly_maps: sigmoid +
gaussian sigma 4) and saved to <run_dir>/maps_<test class>/<image id>.npy for the figures and
the false-positive analysis. SplatPose's maps are not recomputed: they are read from Andrea's
anomaly_maps/<class>/default/ and brought to 224x224.

Usage:

    python -m src.detector.evaluate --run <run_dir>                        # its own class
    python -m src.detector.evaluate --run <run_dir> --class 07Owl          # cross-object
    python -m src.detector.evaluate --splatpose --class 02Unicorn          # baseline column
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..metrics import evaluate
from .common import (ANOMALY_MAPS_DIR, DEFECT_TYPES, DEVICE, MAD_SIM_DIR, METRICS_CSV,
                     PARTE_CROSS_OBJECT, PARTE_SCALING, PARTE_TABLE2, PARTE_TYPES, RENDERS_DIR,
                     SPLATPOSE_INPUT_SIZE)
from .data import MadTestDataset, empty_mask, load_mask
from .losses import anomaly_maps, image_score
from .train import load_trained

SIZE = SPLATPOSE_INPUT_SIZE
SPLATPOSE_CONFIG = "splatpose_default"   # label of the baseline rows in metrics.csv
CSV_COLUMNS = ["classe", "parte", "config", "image_auroc", "pixel_auroc", "aupro", "data", "autore"]


# --------------------------------------------------------------------------- predictions

@torch.no_grad()
def predict(model, dataset: MadTestDataset, batch_size: int = 16, num_workers: int = 2) -> dict:
    """Runs the detector on every test image. Returns one entry per image, in dataset order:
    maps (N, 224, 224), scores (N,), masks (N, 224, 224), labels (N,), types, names."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    maps, masks, labels, types, names = [], [], [], [], []
    for b in loader:
        ref = b["ref"].to(DEVICE) if "ref" in b else None      # single-stream ignores it
        maps.append(anomaly_maps(model(b["image"].to(DEVICE), ref)))
        masks.append(b["mask"][:, 0].numpy())
        labels += b["label"].tolist()
        types += b["type"]
        names += b["name"]
    maps = np.concatenate(maps)
    return {"maps": maps, "scores": np.array([image_score(m) for m in maps]),
            "masks": np.concatenate(masks), "labels": np.array(labels),
            "types": np.array(types), "names": names}


def load_splatpose(dataset: MadTestDataset, maps_dir: Path) -> dict:
    """Andrea's SplatPose maps and scores for the same images, in the same format as predict().

    Maps: <maps_dir>/<image id>.npy, resized to 224x224 if they were saved at another
    resolution (still to be agreed with Andrea). Scores: <maps_dir>/scores.csv (id_img,score).
    """
    with open(maps_dir / "scores.csv", newline="") as f:
        score_of = {row["id_img"]: float(row["score"]) for row in csv.DictReader(f)}
    maps, masks = [], []
    for it in dataset.items:                       # metadata only: no need to load the images
        m = np.load(maps_dir / f"{it['name']}.npy").astype(np.float32)
        if m.shape != (SIZE, SIZE):
            m = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        maps.append(m)
        mask = empty_mask() if it["mask_path"] is None else load_mask(it["mask_path"])
        masks.append(mask[0].numpy())
    names = [it["name"] for it in dataset.items]
    return {"maps": np.stack(maps), "scores": np.array([score_of[n] for n in names]),
            "masks": np.stack(masks), "labels": np.array([it["label"] for it in dataset.items]),
            "types": np.array([it["type"] for it in dataset.items]), "names": names}


def save_maps(pred: dict, out_dir: Path) -> None:
    """One <image id>.npy per test image, float16 (about 25 MB per class)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, m in zip(pred["names"], pred["maps"]):
        np.save(out_dir / f"{name}.npy", m.astype(np.float16))


# --------------------------------------------------------------------------- metrics

def metrics_by_type(pred: dict) -> dict[str, dict]:
    """{"all": metrics on every test image, "Stains": metrics on good + Stains, ...}.

    Each type is judged against the same normal images, as in the per-type tables of MAD.
    """
    groups = {"all": np.ones(len(pred["types"]), dtype=bool)}
    for t in DEFECT_TYPES:
        if t in pred["types"]:
            groups[t] = np.isin(pred["types"], ["good", t])
    return {name: evaluate(list(pred["maps"][keep]), list(pred["scores"][keep]),
                           list(pred["masks"][keep]), list(pred["labels"][keep]))
            for name, keep in groups.items()}


# --------------------------------------------------------------------------- metrics.csv

def rows_for_run(cfg: dict, test_class: str, results: dict) -> list[tuple[str, str, dict]]:
    """Which (parte, config, metrics) rows a run produces, following the naming conventions.

    - trained on another class                 -> parte3_crossobject, config + "_train<class>"
    - trained on a subset (max_samples)        -> parte3_scaling
    - trained on some types only               -> parte3_tipi, one row per test type
    - trained on everything (types=all, full)  -> parte3_tabella2, plus its per-type rows
    """
    label = cfg["config_label"]
    per_type = [(PARTE_TYPES, f"{label}_eval{t}", results[t]) for t in DEFECT_TYPES if t in results]
    if cfg["classname"] != test_class:
        return [(PARTE_CROSS_OBJECT, f"{label}_train{cfg['classname']}", results["all"])]
    if cfg["max_samples"] is not None:
        return [(PARTE_SCALING, label, results["all"])]
    if cfg["types"]:
        return per_type
    return [(PARTE_TABLE2, label, results["all"])] + per_type


def rows_for_splatpose(results: dict) -> list[tuple[str, str, dict]]:
    """The baseline column of Table 2 and of the per-type analysis."""
    return [(PARTE_TABLE2, SPLATPOSE_CONFIG, results["all"])] + [
        (PARTE_TYPES, f"{SPLATPOSE_CONFIG}_eval{t}", results[t]) for t in DEFECT_TYPES if t in results]


def append_to_metrics_csv(classname: str, parte: str, config: str, image_auroc: float,
                          pixel_auroc: float, aupro: float, autore: str = "Francesco",
                          csv_path: Path = METRICS_CSV) -> None:
    """Appends one row to results/metrics.csv, matching the columns everyone agreed on.

    Same column order and date format as append_to_metrics_csv in
    src/splatpose/run_class.py, so Germana's table script reads both parts the same way.
    """
    today = datetime.date.today().isoformat()
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([classname, parte, config, image_auroc, pixel_auroc, aupro, today, autore])


def write_rows(classname: str, rows: list[tuple[str, str, dict]], overwrite: bool = False,
               csv_path: Path = METRICS_CSV) -> None:
    """Writes the rows, skipping those whose (classe, parte, config) is already in the file:
    re-running an evaluation must not leave duplicates. overwrite=True replaces them instead."""
    with open(csv_path, newline="") as f:
        existing = list(csv.DictReader(f))
    key = lambda r: (r["classe"], r["parte"], r["config"])
    if overwrite:                                  # drop the old rows, keep everything else
        new_keys = {(classname, parte, config) for parte, config, _ in rows}
        existing = [r for r in existing if key(r) not in new_keys]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(existing)
    done = {key(r) for r in existing}
    for parte, config, m in rows:
        if (classname, parte, config) in done:
            print(f"  skip (already in metrics.csv): {classname} {parte} {config}")
            continue
        append_to_metrics_csv(classname, parte, config, m["image_auroc"], m["pixel_auroc"],
                              m["aupro"], csv_path=csv_path)
        print(f"  row written: {classname} {parte} {config}")


def print_results(title: str, results: dict) -> None:
    print(title)
    for name, m in results.items():
        print(f"  {name:8s} image AUROC {m['image_auroc']:.3f} | pixel AUROC {m['pixel_auroc']:.3f}"
              f" | AUPRO {m['aupro']:.3f}")


# --------------------------------------------------------------------------- entry points

def evaluate_checkpoint(run_dir: Path | str, test_class: str | None = None,
                        write_csv: bool = True, overwrite: bool = False,
                        mad_root: Path | str = MAD_SIM_DIR, renders_root: Path | str = RENDERS_DIR,
                        csv_path: Path = METRICS_CSV) -> dict:
    """Metrics of a trained run on the test set of `test_class` (default: its training class).

    The two-stream head needs Andrea's renders: a missing one is an error, never a silent
    evaluation without reference.
    """
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    test_class = test_class or cfg["classname"]
    dataset = MadTestDataset(test_class, root=mad_root, renders_root=renders_root,
                             require_ref=cfg["variant"] == "two")
    pred = predict(load_trained(run_dir), dataset)
    save_maps(pred, run_dir / f"maps_{test_class}")
    results = metrics_by_type(pred)
    print_results(f"{cfg['run_name']} on {test_class}", results)
    if write_csv:
        write_rows(test_class, rows_for_run(cfg, test_class, results), overwrite, csv_path)
    return results


def evaluate_splatpose(test_class: str, write_csv: bool = True, overwrite: bool = False,
                       mad_root: Path | str = MAD_SIM_DIR,
                       maps_root: Path | str = ANOMALY_MAPS_DIR, config: str = "default",
                       csv_path: Path = METRICS_CSV) -> dict:
    """Metrics of Andrea's SplatPose maps on the same test set. The "all" row must match his
    parte1_riproduzione row: if it does not, the two evaluations differ somewhere."""
    dataset = MadTestDataset(test_class, root=mad_root)
    pred = load_splatpose(dataset, Path(maps_root) / test_class / config)
    results = metrics_by_type(pred)
    print_results(f"SplatPose ({config}) on {test_class}", results)
    if write_csv:
        write_rows(test_class, rows_for_splatpose(results), overwrite, csv_path)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate on the MAD-Sim test set (Part 3).")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", help="run folder under checkpoints/detector/")
    what.add_argument("--splatpose", action="store_true", help="evaluate Andrea's SplatPose maps")
    p.add_argument("--class", dest="test_class", default=None,
                   help="test class (default for --run: its training class)")
    p.add_argument("--overwrite", action="store_true", help="replace rows already in metrics.csv")
    p.add_argument("--no-csv", action="store_true", help="print only, write nothing")
    a = p.parse_args()
    if a.splatpose:
        if not a.test_class:
            p.error("--splatpose needs --class")
        evaluate_splatpose(a.test_class, write_csv=not a.no_csv, overwrite=a.overwrite)
    else:
        evaluate_checkpoint(a.run, a.test_class, write_csv=not a.no_csv, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
