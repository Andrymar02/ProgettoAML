"""Modulo metriche comune — owner: Germana. Usato da Parte 1, Parte 3 ed Estensioni.

Contratto (vedi docs/divisione_lavoro.md):
    evaluate(maps, scores, gt_masks, labels) -> dict

Deve riprodurre gli stessi numeri del codice ufficiale SplatPose su almeno una classe
prima di essere usato dagli altri.
"""

from __future__ import annotations

import numpy as np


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
    raise NotImplementedError("TODO (Germana): Image AUROC, Pixel AUROC, AUPRO")
