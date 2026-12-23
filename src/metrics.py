"""Modulo metriche comune — owner: Germana. Usato da Parte 1, Parte 3 ed Estensioni.

Contratto (vedi docs/divisione_lavoro.md):
    evaluate(maps, scores, gt_masks, labels) -> dict

Deve riprodurre gli stessi numeri del codice ufficiale SplatPose su almeno una classe
prima di essere usato dagli altri.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import auc, roc_auc_score


def compute_image_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Calcola Image-level AUROC (0/1: normale/anomalo)."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = (np.asarray(labels) > 0).astype(np.int32).ravel()

    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def compute_pixel_auroc(maps: np.ndarray, gt_masks: np.ndarray) -> float:
    """Calcola Pixel-level AUROC appiattendo tutte le mappe e le maschere."""
    maps_flat = np.asarray(maps, dtype=np.float64).ravel()
    masks_flat = (np.asarray(gt_masks) > 0).astype(np.int32).ravel()

    if len(np.unique(masks_flat)) < 2:
        return float("nan")
    return float(roc_auc_score(masks_flat, maps_flat))


def compute_aupro(
    maps: np.ndarray,
    gt_masks: np.ndarray,
    num_thresholds: int = 200,
    fpr_limit: float = 0.3,
) -> float:
    """Calcola AUPRO (Area Under the Per-Region Overlap curve) fino a FPR = fpr_limit."""
    maps = np.asarray(maps, dtype=np.float64)
    gt_masks = (np.asarray(gt_masks) > 0).astype(np.int32)

    if maps.shape != gt_masks.shape:
        raise ValueError(
            f"Shape mismatch: maps {maps.shape} vs gt_masks {gt_masks.shape}"
        )

    regions = []
    for i in range(gt_masks.shape[0]):
        labeled_mask, num_features = connected_components(gt_masks[i])
        for region_id in range(1, num_features + 1):
            region_mask = labeled_mask == region_id
            regions.append((i, region_mask, region_mask.sum()))

    if len(regions) == 0:
        return float("nan")

    min_val, max_val = maps.min(), maps.max()
    if max_val <= min_val:
        return 0.0
    thresholds = np.linspace(min_val, max_val, num_thresholds)

    negative_mask = gt_masks == 0
    num_negatives = negative_mask.sum()
    if num_negatives == 0:
        return float("nan")

    fprs = [] #False Positive Rates
    pros = [] #Per-Region Overlaps
    for thr in thresholds:
        pred = maps >= thr
        fp = (pred & negative_mask).sum()
        fpr = fp / num_negatives

        overlaps = [
            (pred[idx] & r_mask).sum() / r_area
            for idx, r_mask, r_area in regions
        ]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    fprs = np.array(fprs)
    pros = np.array(pros)
    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    valid = fprs <= fpr_limit
    fprs_cut = fprs[valid]
    pros_cut = pros[valid]

    if len(fprs_cut) < 2:
        return 0.0

    pro_auc = auc(fprs_cut, pros_cut) / fpr_limit
    return float(np.clip(pro_auc, 0.0, 1.0))


def evaluate(
    maps: list[np.ndarray],
    scores: list[float],
    gt_masks: list[np.ndarray],
    labels: list[int],
) -> dict:
    """Calcola le metriche standard del benchmark MAD/PAD.

    Args:
        maps: mappe di anomalia per immagine di test, float32 H×W.
        scores: score di anomalia a livello immagine (es. max o top-k della mappa).
        gt_masks: maschere binarie di ground truth, 0/255 o 0/1, H×W (vuote per le immagini normali).
        labels: 1 se l'immagine è difettosa, 0 se è normale.

    Returns:
        dict con almeno le chiavi "image_auroc", "pixel_auroc", "aupro".
    """
    maps_arr = np.stack([np.asarray(m, dtype=np.float64) for m in maps], axis=0)
    gt_masks_arr = np.stack([(np.asarray(g) > 0).astype(np.int32) for g in gt_masks], axis=0)
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int32)

    return {
        "image_auroc": compute_image_auroc(scores_arr, labels_arr),
        "pixel_auroc": compute_pixel_auroc(maps_arr, gt_masks_arr),
        "aupro": compute_aupro(maps_arr, gt_masks_arr),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N, H, W = 10, 64, 64

    fake_labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    fake_masks = []
    fake_maps = []
    fake_scores = []

    for lbl in fake_labels:
        m = np.zeros((H, W), dtype=np.uint8)
        amap = rng.normal(0.0, 0.2, size=(H, W)).astype(np.float32)
        if lbl == 1:
            m[20:35, 20:35] = 255
            amap[m > 0] += 1.5
        fake_masks.append(m)
        fake_maps.append(amap)
        fake_scores.append(float(amap.max()))

    print("Test mock superato! Risultati:", evaluate(fake_maps, fake_scores, fake_masks, fake_labels))