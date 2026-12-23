"""Accès aux données produites par le pipeline, partagé par l'API et le dashboard.

Sources : AOI des retenues (GeoJSON), série mensuelle (CSV issu de `pipeline.monthly.aggregate`),
masques d'eau mensuels (GeoTIFF 0 = terre, 1 = eau, 255 = non observé).
"""
from __future__ import annotations

import io
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from damwatch.config import ROOT
from damwatch.ingestion.aoi import AOI_PATH

SERIES_CSV = ROOT / "data" / "processed" / "water_monthly.csv"
MASKS = ROOT / "data" / "interim" / "masks"


@lru_cache
def dams() -> gpd.GeoDataFrame:
    gdf = gpd.read_file(AOI_PATH)
    c = gdf.to_crs("EPSG:32629").centroid.to_crs("EPSG:4326")
    gdf["lat"], gdf["lon"] = c.y.round(5), c.x.round(5)
    return gdf


def dam_ids() -> list[str]:
    return list(dams()["dam_id"])


def series(dam_id: str | None = None, reliable_only: bool = False) -> pd.DataFrame:
    """Série mensuelle ; `usable` = observation suffisante (≥ 85 % de l'AOI) et mois cohérent avec ses voisins."""
    if not SERIES_CSV.exists():
        return pd.DataFrame(columns=["dam_id", "month", "water_km2", "pct_of_max", "usable"])
    df = pd.read_csv(SERIES_CSV)
    if "error" in df:
        df = df[df["error"].isna()].drop(columns="error")
    df = df.dropna(subset=["water_km2"])
    outlier = df["outlier"].astype(bool) if "outlier" in df else False
    df["usable"] = df["reliable"].astype(bool) & ~outlier
    if dam_id:
        df = df[df["dam_id"] == dam_id]
    if reliable_only:
        df = df[df["usable"]]
    return df.sort_values(["dam_id", "month"]).reset_index(drop=True)


def latest(dam_id: str) -> dict | None:
    s = series(dam_id, reliable_only=True)
    return None if s.empty else s.iloc[-1].to_dict()


def mask_months(dam_id: str) -> list[str]:
    return sorted(p.stem for p in (MASKS / dam_id).glob("*.tif"))


def read_mask(dam_id: str, month: str) -> tuple[np.ndarray, dict]:
    path = MASKS / dam_id / f"{month}.tif"
    if not path.exists():
        raise FileNotFoundError(path)
    with rasterio.open(path) as src:
        return src.read(1), {"crs": str(src.crs), "transform": list(src.transform)[:6],
                             "bounds": list(src.bounds), "path": str(path)}


# couleurs du rendu PNG : eau, terre, non observé (transparent)
PALETTE = {1: (37, 125, 224, 255), 0: (236, 228, 212, 255), 255: (0, 0, 0, 0)}


def mask_png(dam_id: str, month: str) -> bytes:
    from PIL import Image

    arr, _ = read_mask(dam_id, month)
    rgba = np.zeros((*arr.shape, 4), "uint8")
    for value, color in PALETTE.items():
        rgba[arr == value] = color
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def change_png(dam_id: str, before: str, after: str) -> tuple[bytes, dict]:
    """Carte de changement : eau perdue (rouge), gagnée (vert), stable (bleu) entre deux mois."""
    from PIL import Image

    a, _ = read_mask(dam_id, before)
    b, _ = read_mask(dam_id, after)
    seen = (a != 255) & (b != 255)
    lost, gained, kept = seen & (a == 1) & (b == 0), seen & (a == 0) & (b == 1), seen & (a == 1) & (b == 1)
    rgba = np.zeros((*a.shape, 4), "uint8")
    rgba[seen] = (236, 228, 212, 255)
    rgba[kept] = (37, 125, 224, 255)   # bleu  #257de0
    rgba[lost] = (236, 70, 71, 255)    # rouge #ec4647
    rgba[gained] = (0, 138, 23, 255)   # vert  #008a17
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    px = 20 * 20 / 1e6
    return buf.getvalue(), {"lost_km2": round(lost.sum() * px, 4), "gained_km2": round(gained.sum() * px, 4),
                            "stable_km2": round(kept.sum() * px, 4)}


def national(reliable_only: bool = True) -> pd.DataFrame:
    """Surface totale des retenues, uniquement pour les mois où tous les barrages ont une mesure exploitable."""
    s = series(reliable_only=reliable_only)
    n = len(dam_ids())
    g = s.groupby("month").agg(water_km2=("water_km2", "sum"), dams=("dam_id", "nunique")).reset_index()
    g = g[g["dams"] == n]
    g["max_km2"] = float(dams()["jrc_max_km2"].sum())
    g["pct_of_max"] = (100 * g["water_km2"] / g["max_km2"]).round(2)
    return g
