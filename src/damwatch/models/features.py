"""Entrées du modèle de segmentation, communes à Sen1Floods11 (L1C) et à nos scènes marocaines (L2A).

Canaux : 6 réflectances (B02, B03, B04, B08, B11, B12) + 2 indices (MNDWI, NDWI) = 8 canaux.
Les indices sont des rapports : ils atténuent l'écart entre réflectance au sommet de l'atmosphère (L1C,
Sen1Floods11) et réflectance de surface (L2A, nos données), ce qui facilite le transfert de domaine.
"""
from __future__ import annotations

import numpy as np

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
CHANNELS = BANDS + ["MNDWI", "NDWI"]


def build_features(refl: np.ndarray) -> np.ndarray:
    """refl : (6, H, W) réflectances en [0, 1] dans l'ordre BANDS -> (8, H, W) float32, NaN remplacés par 0."""
    refl = np.clip(np.nan_to_num(refl.astype("float32"), nan=0.0), 0, 1)
    b03, b08, b11 = refl[1], refl[3], refl[4]
    with np.errstate(invalid="ignore", divide="ignore"):
        mndwi = np.nan_to_num((b03 - b11) / (b03 + b11), nan=0.0, posinf=0.0, neginf=0.0)
        ndwi = np.nan_to_num((b03 - b08) / (b03 + b08), nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([refl, mndwi[None], ndwi[None]]).astype("float32")


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean[:, None, None]) / std[:, None, None]).astype("float32")
