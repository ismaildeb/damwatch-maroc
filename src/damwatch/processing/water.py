"""Indices spectraux et détection d'eau (baseline sans apprentissage)."""
from __future__ import annotations

import numpy as np
import xarray as xr
from skimage.filters import threshold_otsu

from damwatch.ingestion.sentinel2 import SCL_VALID


def ndwi(ds: xr.Dataset) -> xr.DataArray:
    """NDWI (McFeeters) = (Vert - PIR) / (Vert + PIR)."""
    return (ds["B03"] - ds["B08"]) / (ds["B03"] + ds["B08"])


def mndwi(ds: xr.Dataset) -> xr.DataArray:
    """MNDWI (Xu) = (Vert - SWIR1) / (Vert + SWIR1) : plus robuste aux zones bâties et au sol sec."""
    return (ds["B03"] - ds["B11"]) / (ds["B03"] + ds["B11"])


def water_mask(index: xr.DataArray, valid: xr.DataArray | None = None, method: str = "otsu") -> tuple[xr.DataArray, float]:
    """Masque d'eau par seuillage de l'indice : seuil fixe 0 ou seuil d'Otsu calculé sur les pixels valides."""
    values = index.where(valid) if valid is not None else index
    finite = values.values[np.isfinite(values.values)]
    threshold = float(threshold_otsu(finite)) if method == "otsu" and finite.size else 0.0
    return (values > threshold) & np.isfinite(values), threshold


def water_area_km2(mask: xr.DataArray, resolution_m: float) -> float:
    return float(mask.sum()) * resolution_m**2 / 1e6


def valid_pixels(ds: xr.Dataset) -> xr.DataArray:
    return ds["SCL"].isin(SCL_VALID) & ds["B03"].notnull()
