"""
Datasets for Part 3 (step 3 of the guide).

- TripletDataset reads Angelo's synthetic set in the data-contract format,
  synthetic/<class>/<edit_id>/{image,ref,mask}/<view>.png + meta.json.
- MadTestDataset reads the MAD-Sim test set (same folder layout SplatPose's DefectDataset
  reads: <class>/test/{good,Stains,Missing,Burrs}, <class>/ground_truth/<type>/<name>_mask.png)
  with Andrea's rendered references (renders/<class>/default/<img_name>.png).
  Ground-truth masks are only for the metrics: this dataset never goes into training.
"""

from __future__ import annotations

from torch.utils.data import Dataset


class TripletDataset(Dataset):
    """(image, reference, mask) triplets plus the defect type read from meta.json.

    The train/val split is done by edit_id, not by view: two nearby views of the same edit
    look almost the same, so splitting by view would leak and make validation optimistic.

    Args:
        classname: MAD class code, e.g. "02Unicorn".
        split: "train" | "val".
        types: keep only these defect types (per-type analysis).
        max_samples: subsample the training split (scaling curve).
        val_frac: fraction of edits held out for validation.
        seed: seed for the split and the subsampling.
    """

    def __init__(self, classname: str, split: str, types=None, max_samples=None,
                 val_frac: float = 0.15, seed: int = 0):
        raise NotImplementedError("step 3")

    def __len__(self) -> int:
        raise NotImplementedError("step 3")

    def __getitem__(self, i: int) -> dict:
        raise NotImplementedError("step 3")


class MadTestDataset(Dataset):
    """MAD-Sim test images (good + defective) with reference, GT mask, label (0 normal,
    1 defective) and defect type. Evaluation only."""

    def __init__(self, classname: str):
        raise NotImplementedError("step 3")

    def __len__(self) -> int:
        raise NotImplementedError("step 3")

    def __getitem__(self, i: int) -> dict:
        raise NotImplementedError("step 3")
