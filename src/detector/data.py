"""
Datasets for Part 3 (step 3 of the guide).

- TripletDataset reads Angelo's synthetic set in the data-contract format,
  synthetic/<class>/<edit_id>/{image,ref,mask}/<view>.png + meta.json.
- MadTestDataset reads the MAD-Sim test set (same folder layout SplatPose's DefectDataset
  reads: <class>/test/{good,Stains,Missing,Burrs}, <class>/ground_truth/<type>/<name>_mask.png)
  with Andrea's rendered references. Ground-truth masks are only for the metrics: this
  dataset never goes into training.

Both return the same keys as MockDataset ({"image", "ref", "mask", "type"}), so model,
training and evaluation code never need to know where a batch comes from. Images are
prepared exactly like SplatPose does: RGB, resized to 224, ImageNet-normalized; masks are
resized with nearest neighbour and stored as {0, 1}.

Defect types are always MAD's names (Stains / Missing / Burrs, as in the test folders):
mocks use them, and Angelo writes them in meta.json as {"type": "Stains"}. Per-image files of the
test set (Andrea's renders, maps, poses) are keyed by image_id: <type>_<name>, e.g. Burrs_0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .augment import jitter_reference, object_mask
from .common import (DEFECT_TYPES, MAD_SIM_DIR, RENDERS_DIR, SPLATPOSE_INPUT_SIZE,
                     SYNTHETIC_DIR, to_tensor)

SIZE = SPLATPOSE_INPUT_SIZE

def check_type(name: str, where: str = "") -> str:
    """Defect types must be MAD's names, so "trained on synthetic X, tested on real X" lines up
    directly. Fails loudly on anything else (e.g. "stain"), instead of silently skipping data."""
    if name not in DEFECT_TYPES:
        raise ValueError(f"unknown defect type {name!r}{where}: expected one of {DEFECT_TYPES}")
    return name


def image_id(defect_type: str, stem: str) -> str:
    """Unique id of a MAD-Sim test image, the key shared by every per-image file of the data
    contract (renders, anomaly maps, poses, scores.csv). MAD-Sim reuses file names across
    folders (test/Burrs/0.png, test/Missing/0.png, test/good/0.png), so the type must be in
    it: <type>_<name>, e.g. "Burrs_0", "good_12". See "Convenzioni sui nomi" in
    docs/divisione_lavoro.md."""
    return f"{defect_type}_{stem}"


def render_name(defect_type: str, stem: str) -> str:
    """File name of Andrea's render for a test image: <image_id>.png, e.g. Burrs_0.png."""
    return f"{image_id(defect_type, stem)}.png"


# --- Loading at SplatPose's resolution --------------------------------------------------------

def load_rgb(path: Path) -> np.ndarray:
    """RGB uint8 224x224x3, read like SplatPose reads test images (convert('RGB'), bilinear)."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))


def load_mask(path: Path) -> torch.Tensor:
    """Binary mask as float 1x224x224 in {0, 1}; nearest resize keeps it binary."""
    with Image.open(path) as img:
        m = np.array(img.convert("L").resize((SIZE, SIZE), Image.NEAREST))
    return torch.from_numpy(m > 127).float()[None]


def empty_mask() -> torch.Tensor:
    return torch.zeros(1, SIZE, SIZE)


def _numeric_sort(paths):
    """0.png, 1.png, ..., 10.png instead of 0, 1, 10, 100, ... (purely cosmetic, but it keeps
    indices aligned with the file names when you look at a sample)."""
    return sorted(paths, key=lambda p: (int(p.stem) if p.stem.isdigit() else float("inf"), p.stem))


# --- Synthetic set (training / validation) ----------------------------------------------------

class TripletDataset(Dataset):
    """(image, reference, mask) triplets of Angelo's synthetic set, one per (edit, view).

    The train/val split is done by edit_id, not by view: two nearby views of the same edit
    look almost the same, so splitting by view would leak and make validation optimistic.

    Args:
        classname: MAD class code, e.g. "02Unicorn".
        split: "train" | "val".
        types: keep only these defect types (per-type analysis). Applied to BOTH splits:
            a head trained on Stains only must also pick its checkpoint on Stains only,
            otherwise the "unseen types" analysis would not be unseen any more.
        max_samples: subsample the training split to this many triplets (scaling curve).
            Never applied to validation, so all scaling runs are judged on the same set.
        p_normal: fraction of defect-free samples. Angelo's set only has defects, but the
            head must also see normal images: a normal sample is the defect-free render
            (the reference) shown as the image, with an empty mask.
        val_frac: fraction of edits held out for validation.
        jitter_ref: perturb the reference (small shift, rotation, blur, color) like a render
            at an estimated pose. Angelo's image and ref come from the same camera and are
            pixel-identical outside the defect: without this the two-stream head learns
            "any difference = defect". Only the ref is touched, so image and mask stay
            aligned. Random at every epoch in train, fixed (seed + index) in val.
        seed: seed for the split, the subsampling, the validation normals and the
            validation jitter.
        root: synthetic/ folder (default: the one on the shared Drive).
    """

    def __init__(self, classname: str, split: str, types=None, max_samples=None,
                 p_normal: float = 0.25, val_frac: float = 0.15, jitter_ref: bool = True,
                 seed: int = 0, root: Path | str = SYNTHETIC_DIR):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        class_dir = Path(root) / classname
        edits = sorted(d for d in class_dir.iterdir() if d.is_dir()) if class_dir.is_dir() else []
        if not edits:
            raise FileNotFoundError(f"no edits in {class_dir}")

        # split by edit: shuffle the edit ids with the seed, the first val_frac go to val
        order = np.random.default_rng(seed).permutation(len(edits))
        n_val = max(1, round(val_frac * len(edits)))
        chosen = order[:n_val] if split == "val" else order[n_val:]
        self.edit_ids = sorted(edits[i].name for i in chosen)

        wanted = None if types is None else {check_type(t) for t in types}
        self.items: list[tuple[Path, str, str]] = []   # (edit_dir, view file name, type)
        for name in self.edit_ids:
            edit = class_dir / name
            meta = json.loads((edit / "meta.json").read_text())
            dtype = check_type(meta["type"], f" in {edit}/meta.json")
            if wanted is not None and dtype not in wanted:
                continue
            for view in sorted(p.name for p in (edit / "image").glob("*.png")):
                self.items.append((edit, view, dtype))

        if split == "train" and max_samples is not None and max_samples < len(self.items):
            keep = np.random.default_rng(seed + 1).choice(len(self.items), max_samples, replace=False)
            self.items = [self.items[i] for i in sorted(keep)]
        if not self.items:
            raise ValueError(f"no samples left for {classname}/{split} with types={types}")

        self.split, self.p_normal, self.jitter_ref, self.seed = split, p_normal, jitter_ref, seed

    def __len__(self) -> int:
        return len(self.items)

    def _is_normal(self, i: int) -> bool:
        if self.split == "val":       # fixed: the same validation samples are normal every run
            return np.random.default_rng(self.seed + 10_000 + i).random() < self.p_normal
        return torch.rand(1).item() < self.p_normal   # torch RNG: differs across workers

    def _jitter_rng(self, i: int) -> np.random.Generator:
        if self.split == "val":       # fixed: the same perturbation every run
            return np.random.default_rng(self.seed + 20_000 + i)
        # torch-seeded: different across workers, reproducible with torch.manual_seed
        return np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))

    def _reference(self, clean: np.ndarray, i: int) -> np.ndarray:
        if not self.jitter_ref:
            return clean
        return jitter_reference(clean, object_mask(clean), self._jitter_rng(i))

    def __getitem__(self, i: int) -> dict:
        edit, view, dtype = self.items[i]
        clean = load_rgb(edit / "ref" / view)       # defect-free render, same camera as image
        ref = self._reference(clean, i)
        if self._is_normal(i):
            # normal sample: the clean render is the image, its perturbed copy the reference
            return {"image": to_tensor(clean), "ref": to_tensor(ref), "mask": empty_mask(), "type": "good"}
        return {
            "image": to_tensor(load_rgb(edit / "image" / view)),
            "ref": to_tensor(ref),
            "mask": load_mask(edit / "mask" / view),
            "type": dtype,
        }


# --- MAD-Sim test set (evaluation only) -------------------------------------------------------

class MadTestDataset(Dataset):
    """MAD-Sim test images (good + Stains/Missing/Burrs) for evaluation only.

    Each sample: image, mask (empty for good), label (0 normal, 1 defective), type, name
    (the image id, e.g. "Burrs_0") and, when Andrea's renders exist, ref. Until they do, the dataset still
    loads without "ref" (enough for the single-stream head); require_ref=True makes a missing
    render an error instead, for the two-stream evaluation.
    """

    def __init__(self, classname: str, root: Path | str = MAD_SIM_DIR,
                 renders_root: Path | str = RENDERS_DIR, config: str = "default",
                 require_ref: bool = False):
        class_dir = Path(root) / classname
        renders_dir = Path(renders_root) / classname / config
        self.items: list[dict] = []
        for dtype in ["good"] + DEFECT_TYPES:
            folder = class_dir / "test" / dtype
            if not folder.is_dir():
                continue
            for p in _numeric_sort(folder.glob("*.png")):
                self.items.append({
                    "path": p,
                    "type": dtype,
                    "label": int(dtype != "good"),
                    "mask_path": None if dtype == "good" else class_dir / "ground_truth" / dtype / f"{p.stem}_mask.png",
                    "ref_path": renders_dir / render_name(dtype, p.stem),
                    "name": image_id(dtype, p.stem),
                })
        if not self.items:
            raise FileNotFoundError(f"no test images in {class_dir / 'test'}")

        missing = [it["name"] for it in self.items if not it["ref_path"].is_file()]
        self.has_ref = not missing
        if require_ref and missing:
            raise FileNotFoundError(f"{len(missing)} renders missing in {renders_dir}, e.g. {missing[:3]}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        it = self.items[i]
        sample = {
            "image": to_tensor(load_rgb(it["path"])),
            "mask": empty_mask() if it["mask_path"] is None else load_mask(it["mask_path"]),
            "label": it["label"],
            "type": it["type"],
            "name": it["name"],
        }
        if self.has_ref:
            sample["ref"] = to_tensor(load_rgb(it["ref_path"]))
        return sample
