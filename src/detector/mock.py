"""
Fake 2D defects (CutPaste/DRAEM style) to build and debug training and evaluation before
Angelo's synthetic dataset is ready (step 2 of the guide).

Mocks are generated on the fly and never saved anywhere: not on Drive (they are not part of
the data contract, only Part 3 uses them, and only until the synthetic set arrives) and not
in the repo. They only use MAD-Sim TRAINING images (defect-free), never the test set.

Everything happens directly at 224x224, the resolution SplatPose feeds to its backbone and
computes its metrics at, so the masks are exact at the resolution we evaluate on.

Usage:

    from src.detector.mock import MockDataset, preview
    ds = MockDataset("02Unicorn", n=2000)                  # training: new defects every time
    val = MockDataset("02Unicorn", n=200, fixed=True)      # validation: same set on every run
    preview(val, n=8)                                      # eyeball check
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .common import DEFECT_TYPES, MAD_SIM_DIR, SPLATPOSE_INPUT_SIZE, denormalize, to_tensor

# 2D stand-ins for MAD's three defect types, named exactly like MAD's test folders so mocks,
# synthetic set and test set all speak the same language; "good" = no defect.
# Stains = recolored spot, Missing = piece replaced by background, Burrs = pasted bit sticking out
MOCK_TYPES = DEFECT_TYPES

SIZE = SPLATPOSE_INPUT_SIZE
# defect radii in pixels at 224x224 (an object fills roughly 100-150 px): MAD defects are small
STAIN_RADIUS = (4, 12)
HOLE_RADIUS = (7, 16)
PASTE_RADIUS = (4, 9)


# --- Loading ----------------------------------------------------------------------------------

def load_train_image(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Loads one training image at 224x224. Returns (rgb uint8 HxWx3, alpha HxW or None).

    RGB goes through PIL's convert('RGB'), exactly like SplatPose's DefectDataset reads the
    test images, so mocks look like what the detector will see at test time. If the PNG has
    an alpha channel we keep it: it is the cleanest possible object mask.
    """
    with Image.open(path) as img:
        alpha = None
        if img.mode in ("RGBA", "LA"):
            alpha = np.array(img.getchannel("A").resize((SIZE, SIZE), Image.NEAREST))
        rgb = np.array(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
    return rgb, alpha


def background_color(img: np.ndarray) -> np.ndarray:
    """MAD-Sim backgrounds are uniform: the median of the image border is the background."""
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return np.median(border, axis=0)


def object_mask(img: np.ndarray, alpha: np.ndarray | None = None, thr: float = 30.0) -> np.ndarray:
    """Boolean mask of the object.

    With alpha, it is just alpha > 0. Without it, pixels far enough from the background color
    are the object; a small morphological open/close removes speckles and fills tiny holes.
    """
    if alpha is not None:
        return alpha > 127
    dist = np.linalg.norm(img.astype(np.float32) - background_color(img), axis=2)
    mask = (dist > thr).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool)


# --- Defect shapes ----------------------------------------------------------------------------

def random_blob(center: tuple[int, int], radius: float, rng: np.random.Generator) -> np.ndarray:
    """Irregular blob: union of 3-5 random ellipses around `center`.

    A single ellipse looks too regular; a few overlapping ones give a shape closer to a
    real stain or chipped-off piece, and it is still easy to explain.
    """
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cy, cx = center
    for _ in range(rng.integers(3, 6)):
        oy, ox = rng.normal(0, radius * 0.35, size=2)
        axes = (max(1, int(radius * rng.uniform(0.4, 1.0))), max(1, int(radius * rng.uniform(0.4, 1.0))))
        cv2.ellipse(mask, (int(cx + ox), int(cy + oy)), axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    return mask.astype(bool)


def pick_point(region: np.ndarray, rng: np.random.Generator) -> tuple[int, int] | None:
    """Random (y, x) inside a boolean region, or None if the region is empty."""
    ys, xs = np.nonzero(region)
    if len(ys) == 0:
        return None
    k = rng.integers(len(ys))
    return int(ys[k]), int(xs[k])


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    kernel = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel).astype(bool)


# --- The three defect types -------------------------------------------------------------------

def _random_paint(base: np.ndarray, rng: np.random.Generator, min_dist: float = 80.0) -> np.ndarray:
    """A random saturated RGB color clearly different from `base` (the stained area's mean)."""
    for _ in range(20):
        hsv = np.array([[[rng.uniform(0, 180), rng.uniform(120, 255), rng.uniform(120, 255)]]], np.uint8)
        paint = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)
        if np.linalg.norm(paint - base) >= min_dist:
            return paint
    return paint


def _stain(img, obj, rng):
    """Spot of the wrong color: paint a blob on the object with a random color, keeping the
    object's shading so it still looks like part of the surface. A hue shift is not enough:
    MAD bricks are often grey or black, where changing the hue changes almost nothing.
    Edges are slightly soft (like paint), but the mask is the binary blob."""
    center = pick_point(erode(obj, 4), rng)
    if center is None:
        return None
    blob = random_blob(center, rng.uniform(*STAIN_RADIUS), rng) & obj
    if not blob.any():
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    shade = np.clip(gray / max(gray[blob].mean(), 1.0), 0.6, 1.4)[..., None]   # keep light/shadow
    paint = _random_paint(img[blob].mean(0), rng)
    recolored = np.clip(paint[None, None] * shade, 0, 255)
    soft = cv2.GaussianBlur(blob.astype(np.float32), (0, 0), 1.0)[..., None] * blob[..., None]
    soft *= rng.uniform(0.75, 1.0)                                  # some stains are semi-transparent
    out = img.astype(np.float32) * (1 - soft) + recolored * soft
    return out.astype(np.uint8), blob


def _hole(img, obj, rng):
    """Missing piece: a blob of the object, near its border, replaced by the background."""
    # near the border, like a chipped-off piece, but still mostly on the object
    rim = obj & ~erode(obj, 10)
    center = pick_point(rim, rng) or pick_point(obj, rng)
    if center is None:
        return None
    blob = random_blob(center, rng.uniform(*HOLE_RADIUS), rng) & obj
    out = img.copy()
    out[blob] = background_color(img).astype(np.uint8)
    return out, blob


def _paste(img, obj, rng):
    """Extra material (CutPaste): copy a blob-shaped piece of the object elsewhere on the object
    and paste it on the object's border, so that part of it sticks out like a burr."""
    edge = obj & ~erode(obj, 1)
    target = pick_point(edge, rng)
    source = pick_point(erode(obj, 10), rng)
    if target is None or source is None:
        return None
    blob = random_blob(target, rng.uniform(*PASTE_RADIUS), rng)
    dy, dx = source[0] - target[0], source[1] - target[1]
    ys, xs = np.nonzero(blob)
    sy, sx = np.clip(ys + dy, 0, SIZE - 1), np.clip(xs + dx, 0, SIZE - 1)
    out = img.copy()
    out[ys, xs] = img[sy, sx]
    # only the pixels that actually changed are defect (pasting object onto same-colored object
    # can leave some pixels identical)
    changed = np.zeros_like(blob)
    changed[ys, xs] = np.abs(out[ys, xs].astype(int) - img[ys, xs].astype(int)).sum(1) > 15
    return out, changed


_DEFECTS = {"Stains": _stain, "Missing": _hole, "Burrs": _paste}


def apply_defect(img: np.ndarray, obj: np.ndarray, kind: str, rng: np.random.Generator,
                 min_pixels: int = 12, tries: int = 10):
    """Puts a defect of type `kind` on the object. Returns (image, uint8 mask 0/255).

    Retries a few times if the defect came out too small (e.g. a blob that fell mostly off the
    object), so every defective sample has a visible defect and a non-empty mask.
    """
    for _ in range(tries):
        res = _DEFECTS[kind](img, obj, rng)
        if res is not None and res[1].sum() >= min_pixels:
            out, mask = res
            return out, mask.astype(np.uint8) * 255
    raise RuntimeError(f"could not place a '{kind}' defect: is the object mask empty?")


def jitter_reference(img: np.ndarray, obj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small perturbation of the reference (1-2 px shift, up to 2 deg rotation, blur, color).

    Without it the mock reference is pixel-identical outside the defect, and the two-stream
    head would just learn "wherever the difference is non-zero". The real reference is a
    render at an estimated pose, with small pose and rendering errors: this imitates them.
    The color change touches only the object: renders and photos share the same plain
    background, and a uniformly shifted background would be an error that never happens.
    """
    gain, bias = rng.uniform(0.95, 1.05), rng.uniform(-6, 6)
    img = img.astype(np.float32)
    img[obj] = np.clip(img[obj] * gain + bias, 0, 255)
    img = img.astype(np.uint8)
    angle = rng.uniform(-2, 2)
    tx, ty = rng.uniform(-2, 2, size=2)
    m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, 1.0)
    m[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:                       # renders are often a bit softer than the photo
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.9))
    return out


def make_mock(img: np.ndarray, alpha: np.ndarray | None, rng: np.random.Generator,
              p_normal: float = 0.25):
    """One mock triplet: (image, jittered reference, mask 0/255, type).

    A fraction `p_normal` of the samples has no defect ("good", empty mask): the head must
    also see normal images, otherwise it learns to always fire somewhere, which is exactly
    the false-alarm behaviour we want to beat.
    """
    obj = object_mask(img, alpha)
    ref = jitter_reference(img, obj, rng)
    if rng.random() < p_normal:
        return img.copy(), ref, np.zeros((SIZE, SIZE), np.uint8), "good"
    kind = str(rng.choice(MOCK_TYPES))
    defective, mask = apply_defect(img, obj, kind, rng)
    return defective, ref, mask, kind


# --- Dataset ----------------------------------------------------------------------------------

class MockDataset(Dataset):
    """Mock triplets with the same keys as TripletDataset: {"image", "ref", "mask", "type"}.

    - image, ref: float 3x224x224, ImageNet-normalized
    - mask: float 1x224x224 in {0, 1}
    - type: "Stains" | "Missing" | "Burrs" | "good"

    Args:
        classname: MAD class code, e.g. "02Unicorn"; reads <root>/<class>/train/good/*.png.
        n: number of samples per epoch (images are reused cyclically).
        fixed: if True, sample i is always the same (seed + i): use it for validation.
        seed: base seed for fixed mode.
        p_normal: fraction of defect-free samples.
        root: MAD-Sim folder (default: the one on the shared Drive).
    """

    def __init__(self, classname: str, n: int, fixed: bool = False, seed: int = 0,
                 p_normal: float = 0.25, root: Path | str = MAD_SIM_DIR):
        train_dir = Path(root) / classname / "train" / "good"
        self.paths = sorted(p for p in train_dir.iterdir() if p.suffix.lower() in (".png", ".jpg"))
        if not self.paths:
            raise FileNotFoundError(f"no training images in {train_dir}")
        self.n, self.fixed, self.seed, self.p_normal = n, fixed, seed, p_normal
        if fixed:
            # validation and training draw from the same pool of training images, but with
            # fixed defects; different images per index to avoid an all-same validation set
            self.paths = [self.paths[i] for i in np.random.default_rng(seed).permutation(len(self.paths))]

    def __len__(self) -> int:
        return self.n

    def _rng(self, i: int) -> np.random.Generator:
        if self.fixed:
            return np.random.default_rng(self.seed + i)
        # one fresh generator per sample, seeded from torch: DataLoader workers get different
        # torch seeds, so they don't all produce the same defects, and torch.manual_seed
        # still makes the whole run reproducible
        return np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))

    def __getitem__(self, i: int) -> dict:
        rng = self._rng(i)
        img, alpha = load_train_image(self.paths[i % len(self.paths)])
        image, ref, mask, kind = make_mock(img, alpha, rng, self.p_normal)
        return {
            "image": to_tensor(image),
            "ref": to_tensor(ref),
            "mask": torch.from_numpy(mask > 0).float()[None],
            "type": kind,
        }


def preview(ds: Dataset, n: int = 8, path: str | Path | None = None):
    """Grid of n samples (reference / image / mask / image with mask contour) to eyeball that
    the defects sit on the object and the masks match them."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(n, 4, figsize=(8, 2 * n))
    for row in range(n):
        s = ds[row]
        img, ref, mask = denormalize(s["image"]), denormalize(s["ref"]), s["mask"][0].numpy()
        overlay = img.copy()
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, (255, 0, 0), 1)
        for ax, im, title in zip(axes[row], [ref, img, mask, overlay],
                                 ["reference", f"image ({s['type']})", "mask", "contour"]):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=100)
    return fig


def export_mock_triplets(classname: str, out_root: Path | str, n_edits: int = 60,
                         views_per_edit: int = 3, seed: int = 0, root: Path | str = MAD_SIM_DIR) -> Path:
    """Writes mocks in the data-contract format <out_root>/<class>/<edit_id>/{image,ref,mask}/
    <view>.png + meta.json, ONLY to test TripletDataset before Angelo's set exists.

    Write it to a temporary folder outside the repo (it is ignored anyway), never to the shared
    Drive. A mock "edit" is a defect type shared by `views_per_edit` different training images:
    not real views of one edit, but enough to exercise the split-by-edit logic.
    """
    rng = np.random.default_rng(seed)
    train_dir = Path(root) / classname / "train" / "good"
    paths = sorted(p for p in train_dir.iterdir() if p.suffix.lower() in (".png", ".jpg"))
    out_class = Path(out_root) / classname
    for e in range(n_edits):
        edit = out_class / f"mock_{e:04d}"
        for sub in ("image", "ref", "mask"):
            (edit / sub).mkdir(parents=True, exist_ok=True)
        kind = str(rng.choice(MOCK_TYPES))
        (edit / "meta.json").write_text(json.dumps({"type": kind, "source": "mock"}))
        for v in range(views_per_edit):
            img, alpha = load_train_image(paths[int(rng.integers(len(paths)))])
            obj = object_mask(img, alpha)
            image, mask = apply_defect(img, obj, kind, rng)
            Image.fromarray(image).save(edit / "image" / f"{v:03d}.png")
            Image.fromarray(img).save(edit / "ref" / f"{v:03d}.png")   # clean render, no jitter
            Image.fromarray(mask).save(edit / "mask" / f"{v:03d}.png")
    return out_class
