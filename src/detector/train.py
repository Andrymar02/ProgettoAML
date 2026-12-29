"""
Training loop for one detector head (step 6 of the guide).

Each run saves to Drive, in checkpoints/detector/<run_name>/:
    config.json   what the run is (variant, class, data, types, samples, seed, ...)
    best.pt       weights of the head with the best validation score (the backbone is
                  frozen and reloaded from SplatPose's weights, so it is not saved)
    last.pt       head + optimizer + LR scheduler + iteration + RNG state, to resume after a
                  disconnection
    log.csv       train loss and validation metrics, one row per validation
    val_preview.png   a few validation samples with the predicted map, to eyeball at the end

On Colab, pass work_root="/content/runs": the run is then written to the local disk and the
whole folder is copied to Drive after every validation (the same approach as Andrea's
run_class.py). Writing straight to the Drive mount is fragile: a folder created there can
vanish for a while, and a training step must never fail because of it.

The best checkpoint is picked on the SYNTHETIC validation split, never on the MAD test set.
The learning rate follows a cosine from cfg.lr down to 0 at the last iteration (default), so
the last validations are taken on a model that has stopped moving.
The loop counts iterations, not epochs: every run does the same number of steps whatever the
dataset size, so the scaling curve measures the amount of data, not the training time.

Usage:

    python -m src.detector.train --class 02Unicorn --variant two --data synthetic
    python -m src.detector.train --class 02Unicorn --variant two --data composite
    python -m src.detector.train --class 02Unicorn --variant single --data mock --iters 500
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..metrics import compute_image_auroc
from .common import CHECKPOINTS_DIR, DEVICE, RunConfig, denormalize, save_config, set_seed
from .data import TripletDataset
from .losses import anomaly_maps, detector_loss, image_score
from .mock import MockDataset
from .model import Detector

VAL_EVERY = 250          # iterations between two validations (and two saves of last.pt)
MOCK_TRAIN_SIZE = 2000   # mock "epoch" length: mocks are generated on the fly, any size works
MOCK_VAL_SIZE = 200
LOG_FIELDS = ["iter", "lr", "train_loss", "val_loss", "image_auroc", "pixel_auroc", "val_score", "minutes"]


# --------------------------------------------------------------------------- data

def build_datasets(cfg: RunConfig, data_root: Path | str | None = None):
    """Train and validation sets for cfg.data: "mock" (MAD-Sim training images with 2D
    defects), "synthetic" (Angelo's triplets) or "composite" (Angelo's defects moved onto the
    real MAD training photos, same references). data_root overrides the Drive folder."""
    if cfg.data == "mock":
        if cfg.types or cfg.max_samples:
            raise ValueError("types and max_samples only apply to synthetic data")
        kw = {} if data_root is None else {"root": data_root}
        return (MockDataset(cfg.classname, n=MOCK_TRAIN_SIZE, **kw),
                MockDataset(cfg.classname, n=MOCK_VAL_SIZE, fixed=True, seed=cfg.seed + 1, **kw))
    if cfg.data in ("synthetic", "composite"):
        kw = ({"types": cfg.types, "seed": cfg.seed, "preload": True, "real_images": cfg.data == "composite"}
              | ({} if data_root is None else {"root": data_root}))
        return (TripletDataset(cfg.classname, "train", max_samples=cfg.max_samples, **kw),
                TripletDataset(cfg.classname, "val", **kw))
    raise ValueError(f"unknown data {cfg.data!r}: use 'mock', 'synthetic' or 'composite'")


def forever(loader: DataLoader):
    """Cycles over the loader without end: the loop stops on the iteration count."""
    while True:
        yield from loader


def random_hflip(image, ref, mask):
    """Flips half of the batch horizontally, the same way for image, reference and mask."""
    flip = (torch.rand(image.shape[0], device=image.device) < 0.5)[:, None, None, None]
    return [torch.where(flip, t.flip(-1), t) for t in (image, ref, mask)]


# --------------------------------------------------------------------------- validation

def fast_pixel_auroc(maps: np.ndarray, masks: np.ndarray) -> float:
    """Same value as metrics.compute_pixel_auroc, computed on DEVICE. AUROC is the probability
    that a defect pixel scores higher than a normal one (ties count half), so sorting the normal
    pixels once is enough. sklearn takes several seconds on the 15M validation pixels, at every
    validation; the test set is still evaluated with src/metrics.py only."""
    scores = torch.from_numpy(maps).to(DEVICE).flatten()
    defect = torch.from_numpy(masks).to(DEVICE).flatten() > 0
    pos, neg = scores[defect], scores[~defect].sort().values
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    below = torch.searchsorted(neg, pos) + torch.searchsorted(neg, pos, right=True)
    return below.sum().item() / (2 * len(pos) * len(neg))


@torch.no_grad()
def validate(model: Detector, loader: DataLoader) -> dict:
    """Loss, image AUROC and pixel AUROC on the validation set, with the same maps and score
    used on the test set (losses.anomaly_maps / image_score) and the same metrics."""
    model.eval()
    loss_sum, n, maps, masks, labels = 0.0, 0, [], [], []
    for b in loader:
        logits = model(b["image"].to(DEVICE), b["ref"].to(DEVICE))
        mask = b["mask"].to(DEVICE)
        loss_sum += detector_loss(logits, mask).item() * len(mask)
        n += len(mask)
        maps.append(anomaly_maps(logits))
        masks.append(b["mask"][:, 0].numpy())
        labels += [t != "good" for t in b["type"]]
    model.train()
    maps, masks = np.concatenate(maps), np.concatenate(masks)
    image_auroc = compute_image_auroc(np.array([image_score(m) for m in maps]), np.array(labels))
    pixel_auroc = fast_pixel_auroc(maps, masks)
    # image AUROC alone reaches 1.0 early and then cannot tell checkpoints apart
    return {"val_loss": loss_sum / n, "image_auroc": image_auroc, "pixel_auroc": pixel_auroc,
            "val_score": float(np.nanmean([image_auroc, pixel_auroc]))}


# --------------------------------------------------------------------------- checkpoints

def _save(obj, path: Path) -> None:
    """Writes to a temporary file, then renames: a disconnection mid-write cannot leave a
    broken checkpoint behind."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _append_log(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in row.items()})


def sync_run(src: Path, dst: Path) -> None:
    """Copies the files of a run folder from src to dst (local disk <-> Drive). A failure is
    only a warning: the copy is retried at the next validation, the training goes on."""
    if src.resolve() == dst.resolve() or not src.is_dir():
        return
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and f.suffix != ".tmp":
                shutil.copyfile(f, dst / f.name)
    except OSError as e:
        print(f"warning: could not copy {src} to {dst} ({e}); will retry")


def load_trained(run_dir: Path | str, which: str = "best.pt") -> Detector:
    """Rebuilds a trained detector from its run folder (config.json + head weights), in eval."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    model = Detector(two_stream=cfg["variant"] == "two").to(DEVICE)
    state = torch.load(run_dir / which, map_location=DEVICE)
    model.head.load_state_dict(state["head"] if "head" in state else state)
    return model.eval()


# --------------------------------------------------------------------------- training

def train(cfg: RunConfig, out_root: Path | str = CHECKPOINTS_DIR,
          data_root: Path | str | None = None, num_workers: int = 2,
          work_root: Path | str | None = None) -> Path:
    """Trains the variant described by `cfg` and returns its run folder (under out_root).
    If the folder already has a last.pt for the same config, training resumes from there.

    work_root: where the files are written during training (e.g. "/content/runs" on Colab);
    the folder is copied to out_root after every validation. None = write to out_root.
    """
    if cfg.variant not in ("single", "two"):
        raise ValueError("variant must be 'single' or 'two'")
    if cfg.lr_schedule not in ("cosine", "constant"):
        raise ValueError("lr_schedule must be 'cosine' or 'constant'")
    out_dir = Path(out_root) / cfg.run_name
    work_dir = out_dir if work_root is None else Path(work_root) / cfg.run_name
    if not (work_dir / "last.pt").exists():
        sync_run(out_dir, work_dir)            # resuming in a new Colab session: fetch from Drive
    last_path, best_path, log_path = work_dir / "last.pt", work_dir / "best.pt", work_dir / "log.csv"

    set_seed(cfg.seed)
    train_set, val_set = build_datasets(cfg, data_root)
    loader_kw = {"batch_size": cfg.batch_size, "num_workers": num_workers,
                 "pin_memory": DEVICE == "cuda", "persistent_workers": num_workers > 0}
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kw)

    model = Detector(two_stream=cfg.variant == "two").to(DEVICE)
    opt = torch.optim.Adam(model.head.parameters(), lr=cfg.lr)   # only the head is trained
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.iters) if cfg.lr_schedule == "cosine" else None
    start, best_key = 0, (-1.0, float("-inf"))

    if last_path.exists():                                        # resume after a disconnection
        saved = json.loads((work_dir / "config.json").read_text())
        # runs saved before lr_schedule existed used a constant learning rate
        if (saved["config_label"], saved.get("lr_schedule", "constant")) != (cfg.config_label, cfg.lr_schedule):
            raise ValueError(f"{work_dir} holds a different run ({saved['config_label']}, "
                             f"lr_schedule {saved.get('lr_schedule', 'constant')})")
        state = torch.load(last_path, map_location=DEVICE, weights_only=False)
        model.head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
        if sched is not None:
            sched.load_state_dict(state["sched"])
        start, best_key = state["iter"], tuple(state["best_key"])
        torch.set_rng_state(state["rng"].cpu())   # map_location moved it to the GPU; it must be on CPU
        print(f"resuming {cfg.run_name} from iteration {start}")
    else:
        save_config(cfg, work_dir)
    if start >= cfg.iters:
        print(f"{cfg.run_name} already finished")
        sync_run(work_dir, out_dir)            # in case the last copy to Drive had failed
        return out_dir

    print(f"{cfg.run_name}: {len(train_set)} train / {len(val_set)} val samples on {DEVICE}")
    model.train()
    batches, t0, running = forever(train_loader), time.time(), []
    for it in range(start + 1, cfg.iters + 1):
        b = next(batches)
        image, ref, mask = random_hflip(b["image"].to(DEVICE), b["ref"].to(DEVICE), b["mask"].to(DEVICE))
        loss = detector_loss(model(image, ref), mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        running.append(loss.item())

        if it % VAL_EVERY == 0 or it == cfg.iters:
            metrics = validate(model, val_loader)
            row = {"iter": it, "lr": opt.param_groups[0]["lr"], "train_loss": float(np.mean(running)), **metrics,
                   "minutes": (time.time() - t0) / 60}
            _append_log(log_path, row)
            running = []
            # best = highest val_score; on ties (easy data saturates AUROC at 1.0), lowest val loss
            key = (round(metrics["val_score"], 4), -metrics["val_loss"])
            improved = key > best_key
            if improved:
                best_key = key
                _save({"head": model.head.state_dict(), "iter": it, **metrics}, best_path)
            _save({"head": model.head.state_dict(), "opt": opt.state_dict(), "iter": it,
                   "sched": None if sched is None else sched.state_dict(),
                   "best_key": best_key, "rng": torch.get_rng_state()}, last_path)
            sync_run(work_dir, out_dir)
            print(f"[{it}/{cfg.iters}] train {row['train_loss']:.3f} | val loss {metrics['val_loss']:.3f} "
                  f"img {metrics['image_auroc']:.3f} pix {metrics['pixel_auroc']:.3f}"
                  f"{'  * best' if improved else ''}")

    preview_predictions(load_trained(work_dir), val_set, path=work_dir / "val_preview.png")
    sync_run(work_dir, out_dir)
    return out_dir


# --------------------------------------------------------------------------- visual check

@torch.no_grad()
def preview_predictions(model: Detector, dataset, n: int = 6, path: Path | str | None = None):
    """Grid of n validation samples: reference, image, true mask, predicted map (smoothed,
    as evaluated) with its image score. The maps should light up on the defects."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(n, 4, figsize=(8, 2 * n))
    for row in range(n):
        s = dataset[row * max(1, len(dataset) // n)]
        logits = model(s["image"][None].to(DEVICE), s["ref"][None].to(DEVICE))
        amap = anomaly_maps(logits)[0]
        panels = [denormalize(s["ref"]), denormalize(s["image"]), s["mask"][0].numpy(), amap]
        titles = ["reference", f"image ({s['type']})", "mask", f"map, score {image_score(amap):.2f}"]
        for ax, im, title in zip(axes[row], panels, titles):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0 if im.ndim == 2 else None,
                      vmax=1 if im.ndim == 2 else None)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=100)
        plt.close(fig)
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description="Train one detector head (Part 3).")
    p.add_argument("--class", dest="classname", required=True, help="MAD class, e.g. 02Unicorn")
    p.add_argument("--variant", choices=["single", "two"], required=True)
    p.add_argument("--data", choices=["mock", "synthetic", "composite"], default="synthetic")
    p.add_argument("--types", nargs="+", default=None, help="e.g. Stains Burrs (default: all)")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=RunConfig.iters)
    p.add_argument("--lr", type=float, default=RunConfig.lr)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default=RunConfig.lr_schedule)
    p.add_argument("--batch-size", type=int, default=RunConfig.batch_size)
    p.add_argument("--out", default=str(CHECKPOINTS_DIR), help="checkpoints/detector folder")
    p.add_argument("--data-root", default=None, help="override MAD-Sim / synthetic folder")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--work-root", default=None, help="local folder to train in, e.g. /content/runs")
    a = p.parse_args()
    cfg = RunConfig(variant=a.variant, classname=a.classname, data=a.data, types=a.types,
                    max_samples=a.max_samples, seed=a.seed, lr=a.lr, lr_schedule=a.lr_schedule,
                    batch_size=a.batch_size, iters=a.iters)
    print("run folder:", train(cfg, out_root=a.out, data_root=a.data_root, num_workers=a.workers,
                               work_root=a.work_root))


if __name__ == "__main__":
    main()
