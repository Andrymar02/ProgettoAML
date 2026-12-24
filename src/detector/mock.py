"""
Fake 2D defects (CutPaste/DRAEM style) to build and debug training and evaluation before
Angelo's synthetic dataset is ready (step 2 of the guide).

Mocks are generated on the fly and never saved anywhere: not on Drive (they are not part of
the data contract, only Part 3 uses them, and only until the synthetic set arrives) and not
in the repo. They only use MAD-Sim TRAINING images (defect-free), never the test set.
"""

from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset

# rough 2D stand-ins for MAD's Stains, Missing, Burrs
MOCK_TYPES = ["stain", "hole", "paste"]


def object_mask(img: np.ndarray) -> np.ndarray:
    """Boolean mask of the object, from a threshold on MAD-Sim's uniform background."""
    raise NotImplementedError("step 2")


def apply_defect(img: np.ndarray, obj: np.ndarray, kind: str, rng: np.random.Generator):
    """Puts a defect of type `kind` on the object. Returns (image, 0/255 mask)."""
    raise NotImplementedError("step 2")


def jitter_reference(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small perturbation of the reference (1-3 px shift, 1-2 deg rotation, blur, color).

    Without it the mock reference is pixel-identical outside the defect, and the two-stream
    head would just learn "wherever the difference is non-zero". The real reference is a
    render at an estimated pose, with small pose and rendering errors: this imitates them.
    """
    raise NotImplementedError("step 2")


def make_mock(img: np.ndarray, rng: np.random.Generator):
    """One mock triplet: (defective image, jittered reference, mask, defect type)."""
    raise NotImplementedError("step 2")


class MockDataset(Dataset):
    """Same keys as TripletDataset: {"image", "ref", "mask", "type"}.

    fixed=True seeds the generator with the item index, so the validation set is the
    same on every run and choices made on it stay comparable.
    """

    def __init__(self, classname: str, n: int, fixed: bool = False, seed: int = 0):
        raise NotImplementedError("step 2")

    def __len__(self) -> int:
        raise NotImplementedError("step 2")

    def __getitem__(self, i: int) -> dict:
        raise NotImplementedError("step 2")
