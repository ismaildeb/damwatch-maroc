"""Série mensuelle de surface en eau par barrage (composites Sentinel-2 + seuillage SWIR), en parallèle.

Pour chaque couple (barrage, mois) :
  1. recherche STAC des scènes du mois (couverture nuageuse de tuile < `max_cloud`), une version par tuile ;
  2. chargement des `max_days` dates les moins nuageuses sur une grille fixe propre au barrage (20 m, UTM natif) ;
  3. par date, pixels nuageux/ombres masqués via SCL ; composites médians du mois (SWIR B11 et MNDWI) ;
  4. seuil d'Otsu borné sur le SWIR dans l'AOI -> masque d'eau -> surface en km² (méthode validée contre les
     réserves officielles, docs/VALIDATION.md), complété par le MNDWI si l'eau est éclaircie par le soleil ;
     la surface MNDWI + Otsu est conservée pour comparaison ;
  5. sauvegarde : masque GeoTIFF + ligne JSON (reprise possible : les mois déjà traités sont sautés).

Agrégation finale : dataset Parquet partitionné par barrage et année + CSV.

Usage :
    python -m damwatch.pipeline.monthly --dams al_massira --start 2024-01 --end 2024-06
    python -m damwatch.pipeline.monthly                       # 10 barrages, 2017-01 -> dernier mois complet
"""
from __future__ import annotations

import argparse
import json
import logging
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import geopandas as gpd
import numpy as np
import odc.stac
import pandas as pd
import rasterio
import xarray as xr
from odc.geo.geobox import GeoBox
from rasterio.features import geometry_mask
from shapely.geometry import mapping

from damwatch.config import ROOT, load_settings, use_system_certificates
from damwatch.ingestion.aoi import AOI_PATH
from damwatch.ingestion.sentinel2 import SCL_VALID, _baseline_offset, group_by_day, search_items
from damwatch.processing.water import water_area_km2

log = logging.getLogger("damwatch.monthly")

RESOLUTION = 20
THRESHOLD_BOUNDS = (-0.15, 0.15)  # garde-fou : si l'histogramme n'est pas bimodal (retenue presque vide), Otsu dérive
MIN_VALID_RELIABLE = 0.85         # en dessous, le mois est marqué peu fiable (trop de pixels jamais observés)
SWIR_BOUNDS = (0.04, 0.12)        # bornes du seuil sur la réflectance B11
BRIGHT_WATER_RATIO = 1.1          # MNDWI > 1,1 x SWIR : eau éclaircie (reflet du soleil, brume), voir water_mask
# 1 : MNDWI + Otsu ; 2 : SWIR + Otsu (principal) et MNDWI conservé ; 3 : 2 + correction de l'eau éclaircie.
# Les résultats d'une version antérieure sont recalculés à la reprise, sauf si la correction n'y change rien.
METHOD_VERSION = 3

INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"


# --------------------------------------------------------------------------- grille et masques par barrage
def utm_crs(geom_wgs84) -> str:
    """Zone UTM nord du centroïde (le Maroc est à cheval sur les zones 29 et 30)."""
    zone = int((geom_wgs84.centroid.x + 180) // 6) + 1
    return f"EPSG:326{zone:02d}"


class DamGrid:
    """Grille fixe (UTM natif du barrage, 20 m) et masque AOI : tous les mois sont alignés pixel à pixel.

    On travaille dans la zone UTM des tuiles Sentinel-2 du barrage : reprojeter de la zone 30 vers la 29
    empêche GDAL d'utiliser les aperçus (overviews) et multiplie par ~4 le volume lu (mesuré sur Al Wahda :
    38 s contre 163 s par date, avec des lectures tronquées par le réseau).
    """

    def __init__(self, dam_id: str, aoi_wgs84, jrc_max_km2: float):
        self.dam_id = dam_id
        self.aoi_wgs84 = aoi_wgs84
        self.jrc_max_km2 = jrc_max_km2
        self.crs = utm_crs(aoi_wgs84)
        aoi_m = gpd.GeoSeries([aoi_wgs84], crs="EPSG:4326").to_crs(self.crs).iloc[0]
        self.geobox = GeoBox.from_bbox(aoi_m.bounds, crs=self.crs, resolution=RESOLUTION)
        self.inside = geometry_mask([mapping(aoi_m)], out_shape=self.geobox.shape,
                                    transform=self.geobox.transform, invert=True)


def load_grids(dam_ids: list[str] | None = None) -> dict[str, DamGrid]:
    aois = gpd.read_file(AOI_PATH)
    if dam_ids:
        aois = aois[aois["dam_id"].isin(dam_ids)]
    return {r.dam_id: DamGrid(r.dam_id, r.geometry, r.jrc_max_km2) for r in aois.itertuples()}


# --------------------------------------------------------------------------- traitement d'un mois
def month_bounds(month: str) -> tuple[str, str]:
    start = pd.Period(month, "M")
    return start.start_time.strftime("%Y-%m-%d"), start.end_time.strftime("%Y-%m-%d")


def otsu_bounded(values: np.ndarray) -> float:
    from skimage.filters import threshold_otsu

    if values.size < 100:
        return 0.0
    return float(np.clip(threshold_otsu(values), *THRESHOLD_BOUNDS))


def swir_threshold(values: np.ndarray) -> float:
    """Seuil d'Otsu sur la réflectance SWIR (B11, 0-1), borné : l'eau est sous ~0,05, le sol sec au-dessus de 0,15.

    Validé contre les réserves officielles (docs/VALIDATION.md) : contrairement au MNDWI, reste fiable sur les eaux
    sombres ou eutrophisées, où vert et SWIR sont tous deux faibles.
    """
    from skimage.filters import threshold_otsu

    if values.size < 100:
        return 0.08
    return float(np.clip(threshold_otsu(np.clip(values, 0, 0.5)), *SWIR_BOUNDS))


def water_mask(mndwi: np.ndarray, swir: np.ndarray, observed: np.ndarray, thr: float, s_thr: float
               ) -> tuple[np.ndarray, bool]:
    """Masque d'eau : SWIR seuillé, complété par le MNDWI si l'eau est éclaircie. Renvoie (masque, correction).

    De mai à août (soleil haut), le reflet du soleil sur l'eau remonte B11 au-dessus du seuil (0,14 - 0,20 mesurés)
    et le SWIR perd la retenue ; le MNDWI, rapport de bandes, y résiste. Même effet sous une brume. L'erreur inverse
    du MNDWI (eau sombre) le fait voir moins d'eau que le SWIR : elle ne déclenche donc pas la correction.
    """
    by_swir, by_mndwi = (swir < s_thr) & observed, (mndwi > thr) & observed
    if by_mndwi.sum() > BRIGHT_WATER_RATIO * by_swir.sum():
        return by_swir | by_mndwi, True
    return by_swir, False


def cache_valid(cached: dict, crs: str) -> bool:
    # les premiers résultats n'avaient pas de champ crs : ils étaient tous en UTM 29N
    if cached.get("crs", "EPSG:32629") != crs:
        return False
    version = cached.get("method_version", 1)
    if version == 2:  # identique à la version 3 tant que la correction de l'eau éclaircie ne se déclenche pas
        swir, mndwi = cached.get("water_km2"), cached.get("water_km2_mndwi")
        return pd.isna(swir) or pd.isna(mndwi) or mndwi <= BRIGHT_WATER_RATIO * swir
    return version >= METHOD_VERSION


def composite_mndwi(grid: DamGrid, month: str, max_cloud: float, max_days: int,
                    target_valid: float = 0.97) -> tuple[np.ndarray | None, list[str]]:
    """Composite médian du MNDWI sur le mois (NaN = pixel jamais observé sans nuage)."""
    comp, _, used = composite(grid, month, max_cloud, max_days, target_valid)
    return comp, used


def composite(grid: DamGrid, month: str, max_cloud: float, max_days: int, target_valid: float = 0.97
              ) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    """Composites médians du mois : MNDWI et réflectance SWIR B11 (NaN = pixel jamais observé sans nuage)."""
    start, end = month_bounds(month)
    days = group_by_day(search_items(grid.aoi_wgs84, start, end, max_cloud=max_cloud))
    if not days:
        return None, None, []
    ranked = sorted(days.items(), key=lambda kv: max(i.properties["eo:cloud_cover"] for i in kv[1]))[:max_days]
    # Chargement adaptatif : la bande passante est le facteur limitant (~5-8 s par date). On ajoute des dates,
    # de la moins nuageuse à la plus nuageuse, jusqu'à ce que l'AOI soit observée à `target_valid`.
    found = []
    seen = np.zeros(grid.geobox.shape, bool)
    for day, items in ranked:
        ds = odc.stac.load(items, bands=["B03", "B11", "SCL"], geobox=grid.geobox, groupby="solar_day",
                           resampling={"SCL": "nearest", "*": "bilinear"}).isel(time=0)
        off = _baseline_offset(items[0])
        g = ds["B03"].values.astype("float32") - off
        s = ds["B11"].values.astype("float32") - off
        ok = np.isin(ds["SCL"].values, SCL_VALID) & (ds["B03"].values > 0) & (ds["B11"].values > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            idx = np.where(ok, (g - s) / (g + s), np.nan)
        swir = np.where(ok, s / 10000, np.nan)
        if np.isfinite(idx[grid.inside]).mean() > 0.05:  # ignore une date quasi entièrement nuageuse
            found.append((day, idx, swir))
            seen |= np.isfinite(idx)
            if seen[grid.inside].mean() >= target_valid:
                break
    if not found:
        return None, None, []
    found.sort(key=lambda t: t[0])
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mndwi = np.nanmedian(np.stack([f[1] for f in found]), axis=0)
        swir = np.nanmedian(np.stack([f[2] for f in found]), axis=0)
    return mndwi, swir, [f[0] for f in found]


def process_month(grid: DamGrid, month: str, max_cloud: float = 60, max_days: int = 4) -> dict:
    """Surface en eau du mois. Méthode principale : SWIR (B11) + Otsu ; MNDWI + Otsu conservé pour comparaison."""
    mndwi, swir, used = composite(grid, month, max_cloud, max_days)
    row = {"dam_id": grid.dam_id, "month": month, "crs": grid.crs, "method_version": METHOD_VERSION,
           "n_dates": len(used), "dates": ",".join(used)}
    if mndwi is None:
        return row | {"valid_fraction": 0.0, "threshold": np.nan, "water_km2": np.nan, "swir_threshold": np.nan,
                      "water_km2_mndwi": np.nan, "pct_of_max": np.nan, "reliable": False}
    observed = np.isfinite(mndwi) & np.isfinite(swir) & grid.inside
    valid_fraction = float(observed.sum() / grid.inside.sum())
    thr = otsu_bounded(mndwi[observed])
    area_mndwi = water_area_km2(xr.DataArray((mndwi > thr) & observed), RESOLUTION)
    s_thr = swir_threshold(swir[observed])
    water, bright = water_mask(mndwi, swir, observed, thr, s_thr)
    area = water_area_km2(xr.DataArray(water), RESOLUTION)
    save_mask(grid, month, water, observed)
    return row | {
        "valid_fraction": round(valid_fraction, 4), "swir_threshold": round(s_thr, 4), "water_km2": round(area, 3),
        "threshold": round(thr, 4), "water_km2_mndwi": round(area_mndwi, 3),
        "bright_water": bright,
        "pct_of_max": round(100 * area / grid.jrc_max_km2, 2) if grid.jrc_max_km2 else np.nan,
        "reliable": valid_fraction >= MIN_VALID_RELIABLE,
    }


def save_mask(grid: DamGrid, month: str, water: np.ndarray, observed: np.ndarray) -> None:
    """Masque 0 = terre, 1 = eau, 255 = non observé / hors AOI (GeoTIFF compressé)."""
    out = INTERIM / "masks" / grid.dam_id / f"{month}.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full(water.shape, 255, "uint8")
    arr[observed] = water[observed].astype("uint8")
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="uint8",
                   crs=grid.crs, transform=grid.geobox.transform, nodata=255, compress="deflate")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(arr, 1)


# --------------------------------------------------------------------------- orchestration
def row_path(dam_id: str, month: str):
    return INTERIM / "monthly" / dam_id / f"{month}.json"


STAC_HOST = "planetarycomputer.microsoft.com"


def network_up(host: str = STAC_HOST) -> bool:
    try:
        socket.create_connection((host, 443), timeout=10).close()
        return True
    except OSError:
        return False


def wait_for_network(max_wait_s: int = 6 * 3600, every_s: int = 60) -> None:
    """Bloque pendant une coupure réseau (DNS ou connexion), pour ne pas épuiser les tâches en échec."""
    waited = 0
    while not network_up() and waited < max_wait_s:
        if waited % 600 == 0:
            log.warning("réseau indisponible, attente (%d min)", waited // 60)
        time.sleep(every_s)
        waited += every_s


def run_task(grid: DamGrid, month: str, retries: int = 2) -> dict:
    path = row_path(grid.dam_id, month)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cache_valid(cached, grid.crs):
            return cached
    attempt, outages = 0, 0
    while True:
        try:
            row = process_month(grid, month)
            break
        except Exception as exc:  # réseau, jeton SAS expiré, tuile corrompue...
            if not network_up() and outages < 5:
                # coupure de connexion : on attend son retour sans consommer d'essai
                outages += 1
                wait_for_network()
                continue
            if attempt == retries:
                log.warning("%s %s : échec (%s)", grid.dam_id, month, exc)
                return {"dam_id": grid.dam_id, "month": month, "error": str(exc)[:300]}
            attempt += 1
            time.sleep(10 * attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, default=float), encoding="utf-8")
    return row


def last_complete_month() -> str:
    return (pd.Period(date.today(), "M") - 1).strftime("%Y-%m")


def flag_outliers(df: pd.DataFrame, window: int = 5, low: float = 0.5, high: float = 2.0) -> pd.Series:
    """Contrôle de cohérence temporelle : une retenue ne perd ni ne double sa surface en un mois isolé.

    Un mois dont la surface s'écarte d'un facteur > 2 de la médiane glissante de ses voisins est signalé
    (voile nuageux ou brume non détectés par la SCL, scène défectueuse...). C'est un filet de sécurité : la chute
    d'Al Massira en 2021-12 qui l'a motivé venait en fait de tuiles en double, corrigé dans `group_by_day`.
    """
    med = df.groupby("dam_id")["water_km2"].transform(
        lambda s: s.rolling(window, center=True, min_periods=3).median())
    ratio = df["water_km2"] / med
    return ((ratio < low) | (ratio > high)).fillna(False)


def aggregate() -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in (INTERIM / "monthly").glob("*/*.json")]
    df = pd.DataFrame(rows).sort_values(["dam_id", "month"]).reset_index(drop=True)
    df["year"] = df["month"].str[:4].astype(int)
    df["crs"] = df["crs"].fillna("EPSG:32629") if "crs" in df else "EPSG:32629"
    df["outlier"] = flag_outliers(df)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "water_monthly", partition_cols=["dam_id", "year"], index=False,
                  existing_data_behavior="delete_matching")
    df.to_csv(PROCESSED / "water_monthly.csv", index=False)
    return df


def run_all(tasks: list[tuple[DamGrid, str]], workers: int) -> list[tuple[DamGrid, str]]:
    """Exécute les tâches en parallèle (threads : le travail est dominé par les lectures réseau)."""
    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_task, g, m): (g, m) for g, m in tasks}
        for fut in as_completed(futures):
            done += 1
            r = fut.result()
            if "error" in r:
                failed.append(futures[fut])
            if done % 20 == 0 or done == len(tasks):
                rate = done / (time.time() - t0)
                log.info("%d/%d  (%.1f tâches/min, reste ~%.0f min)  dernier : %s %s -> %s km²",
                         done, len(tasks), rate * 60, (len(tasks) - done) / rate / 60,
                         r["dam_id"], r["month"], r.get("water_km2", "erreur"))
    return failed


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("--dams", nargs="*", help="identifiants (défaut : tous)")
    p.add_argument("--start", default=load_settings()["period"]["start"][:7])
    p.add_argument("--end", default=last_complete_month())
    # Mesuré : au-delà de 2-3 lectures simultanées, le débit total baisse (réseau saturé).
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    use_system_certificates()
    # Délais et reprises HTTP : sans eux, une requête bloquée peut figer un worker indéfiniment.
    odc.stac.configure_rio(cloud_defaults=True, GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2", VSI_CACHE="TRUE",
                           GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20",
                           GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="5")
    grids = load_grids(args.dams)
    months = [m.strftime("%Y-%m") for m in pd.period_range(args.start, args.end, freq="M")]
    tasks = [(g, m) for g in grids.values() for m in months]
    log.info("%d barrages x %d mois = %d tâches (%d workers)", len(grids), len(months), len(tasks), args.workers)

    for attempt in range(1, 3):  # 2e passe : uniquement les mois en échec
        failed = run_all(tasks, args.workers)
        if not failed:
            break
        log.info("passe %d : %d mois en échec, nouvelle tentative", attempt, len(failed))
        tasks = failed
    df = aggregate()
    errors = df["error"].notna().sum() if "error" in df else 0
    log.info("Terminé : %d lignes, %d erreurs -> %s", len(df), errors, PROCESSED / "water_monthly")


if __name__ == "__main__":
    main()
