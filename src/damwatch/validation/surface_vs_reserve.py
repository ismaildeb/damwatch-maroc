"""Validation indépendante : surface en eau Sentinel-2 vs réserve officielle journalière (ABH Tensift).

Pour chaque date Sentinel-2 dégagée (août → novembre 2026), on mesure la surface en eau de la retenue
(MNDWI + Otsu borné, 10 m) et on la compare à la réserve publiée le même jour. Une retenue qui se vide perd
de la surface : la corrélation surface ↔ réserve mesure la fiabilité de la chaîne satellite, sans aucune
donnée d'entraînement commune.

Barrages : ceux du jeu Tensift dont le contour OSM est identifié sans ambiguïté par son nom.

    python -m damwatch.validation.surface_vs_reserve
"""
from __future__ import annotations

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import odc.stac
import pandas as pd
from odc.geo.geobox import GeoBox
from rasterio.features import geometry_mask
from scipy import stats
from shapely.geometry import mapping
from shapely.ops import unary_union

from damwatch.config import ROOT, use_system_certificates
from damwatch.ingestion.aoi import jrc_max_extent
from damwatch.ingestion.osm import query_overpass, relation_polygon
from damwatch.ingestion.sentinel2 import SCL_VALID, _baseline_offset, group_by_day, search_items
from damwatch.pipeline.monthly import otsu_bounded, swir_threshold, utm_crs
from damwatch.validation import tensift
from damwatch.viz import FIGURES

DAMS = {"lalla_takerkoust": ("Lalla Takerkoust", 2816716), "yacoub_el_mansour": ("Yacoub El Mansour", 2815662)}
PERIOD = ("2026-08-01", "2026-11-30")
RES = 10  # petites retenues (2-5 km²) : la pleine résolution compte
MIN_VALID = 0.95
CACHE = ROOT / "data" / "interim" / "validation"
AOI_PATH = ROOT / "data" / "raw" / "validation" / "tensift_aoi.geojson"


def build_aois(search_m: float = 3000, margin_m: float = 200) -> gpd.GeoDataFrame:
    if AOI_PATH.exists():
        return gpd.read_file(AOI_PATH)
    ids = ",".join(str(rel) for _, rel in DAMS.values())
    js = query_overpass(f"[out:json][timeout:120];relation(id:{ids});out body geom;")
    by_id = {el["id"]: relation_polygon(el) for el in js["elements"]}
    rows = []
    for dam_id, (name, rel) in DAMS.items():
        crs = utm_crs(by_id[rel])
        osm_m = gpd.GeoSeries([by_id[rel]], crs=4326).to_crs(crs).iloc[0]
        jrc = jrc_max_extent(_to_29(by_id[rel]), search_m)
        jrc = gpd.GeoSeries([jrc], crs="EPSG:32629").to_crs(crs).iloc[0] if jrc is not None else None
        aoi = (unary_union([osm_m, jrc]) if jrc is not None else osm_m).buffer(margin_m)
        rows.append({"dam_id": dam_id, "name": name, "crs": crs, "osm_km2": osm_m.area / 1e6,
                     "jrc_max_km2": jrc.area / 1e6 if jrc is not None else np.nan,
                     "geometry": gpd.GeoSeries([aoi], crs=crs).to_crs(4326).iloc[0]})
    gdf = gpd.GeoDataFrame(rows, crs=4326)
    AOI_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(AOI_PATH, driver="GeoJSON")
    return gdf


def _to_29(geom_wgs84):
    # jrc_max_extent travaille en UTM 29N (les deux retenues du Tensift y sont)
    return gpd.GeoSeries([geom_wgs84], crs=4326).to_crs("EPSG:32629").iloc[0]


BANDS = ["B03", "B04", "B08", "B11"]


def surface_on_day(aoi_wgs84, crs: str, items) -> dict:
    """Réflectances (0-1, float16) et masques d'une date sur l'AOI : mises en cache pour comparer les méthodes."""
    aoi_m = gpd.GeoSeries([aoi_wgs84], crs=4326).to_crs(crs).iloc[0]
    gbox = GeoBox.from_bbox(aoi_m.bounds, crs=crs, resolution=RES)
    inside = geometry_mask([mapping(aoi_m)], out_shape=gbox.shape, transform=gbox.transform, invert=True)
    ds = odc.stac.load(items, bands=[*BANDS, "SCL"], geobox=gbox, groupby="solar_day",
                       resampling={"SCL": "nearest", "*": "bilinear"}).isel(time=0)
    off = _baseline_offset(items[0])
    refl = {b: ((ds[b].values.astype("float32") - off) / 10000).astype("float16") for b in BANDS}
    ok = np.isin(ds["SCL"].values, SCL_VALID) & (ds["B03"].values > 0) & inside
    return {"ok": ok, "inside": inside, **refl}


# --------------------------------------------------------------------------- méthodes de détection de l'eau
def _mndwi(b):
    g, s = b["B03"].astype("float32"), b["B11"].astype("float32")
    with np.errstate(invalid="ignore", divide="ignore"):
        return (g - s) / (g + s)


def mndwi_otsu(b) -> np.ndarray:
    m = _mndwi(b)
    return m > otsu_bounded(m[b["ok"] & np.isfinite(m)])


def swir_otsu(b) -> np.ndarray:
    """L'eau absorbe le SWIR (B11 < ~0,05) qu'elle soit claire, turbide ou chargée d'algues ; le sol sec le réfléchit
    fortement (0,2 – 0,4). Plus robuste que le MNDWI sur les eaux sombres, où vert et SWIR sont tous deux faibles."""
    s = b["B11"].astype("float32")
    return s < swir_threshold(s[b["ok"]])


METHODS = {"MNDWI + Otsu": mndwi_otsu, "SWIR (B11) + Otsu": swir_otsu}


def bands_on_day(a, day: str, items) -> dict:
    path = CACHE / a.dam_id / f"{day}.npz"
    if not path.exists():
        # les URL signées par Planetary Computer expirent (~45 min) : on recherche la date juste avant de la lire
        items = group_by_day(search_items(a.geometry, day, day, max_cloud=100)).get(day, items)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **surface_on_day(a.geometry, a.crs, items))
    return dict(np.load(path))


def measure(aois: gpd.GeoDataFrame) -> pd.DataFrame:
    rows = []
    for a in aois.itertuples():
        days = group_by_day(search_items(a.geometry, *PERIOD, max_cloud=60))
        print(f"{a.name} : {len(days)} dates Sentinel-2")
        for day, items in sorted(days.items()):
            try:
                b = bands_on_day(a, day, items)
            except Exception as exc:  # réseau : la date sera retentée au prochain lancement
                print(f"  {day} échec ({exc.__class__.__name__})")
                continue
            valid = b["ok"].sum() / b["inside"].sum()
            row = {"dam_id": a.dam_id, "date": day, "valid_fraction": round(float(valid), 4)}
            for name, fn in METHODS.items():
                row[name] = round(float((fn(b) & b["ok"]).sum()) * RES * RES / 1e6, 4) if valid >= MIN_VALID else np.nan
            rows.append(row)
            print("  " + "  ".join(f"{k} {v}" for k, v in row.items() if k != "dam_id"))
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.melt(id_vars=["dam_id", "date", "valid_fraction"], value_vars=list(METHODS),
                   var_name="method", value_name="water_km2")


def compare(sat: pd.DataFrame, off: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = sat.dropna(subset=["water_km2"]).merge(off, on=["dam_id", "date"], how="inner")
    res = []
    for (dam_id, method), g in m.groupby(["dam_id", "method"]):
        r = stats.pearsonr(g["water_km2"], g["reserve_mm3"])
        rho = stats.spearmanr(g["water_km2"], g["reserve_mm3"])
        slope, intercept = np.polyfit(g["reserve_mm3"], g["water_km2"], 1)
        res.append({"dam_id": dam_id, "method": method, "dates": len(g), "pearson_r": round(r.statistic, 3),
                    "p_value": float(f"{r.pvalue:.2g}"), "spearman_rho": round(rho.statistic, 3),
                    "km2_par_mm3": round(slope, 4), "intercept_km2": round(intercept, 3),
                    "reserve_min": g["reserve_mm3"].min(), "reserve_max": g["reserve_mm3"].max(),
                    "surface_min": g["water_km2"].min(), "surface_max": g["water_km2"].max()})
    return m, pd.DataFrame(res)


COLORS = {"SWIR (B11) + Otsu": "#257de0", "MNDWI + Otsu": "#f47230"}  # palette catégorielle, ordre fixe
INK2 = "#666666"


def figure(m: pd.DataFrame, res: pd.DataFrame, off: pd.DataFrame, out) -> None:
    """Par barrage : réserve officielle et surface satellite en deux panneaux superposés (même axe du temps,
    pas de double axe), puis nuage surface ↔ réserve."""
    dams = list(dict.fromkeys(res["dam_id"]))
    fig = plt.figure(figsize=(13, 5.2 * len(dams)))
    import matplotlib.dates as mdates

    grid = fig.add_gridspec(2 * len(dams), 2, height_ratios=[1, 1.3] * len(dams), hspace=0.55, wspace=0.25)
    for i, dam_id in enumerate(dams):
        o, rs = off[off.dam_id == dam_id], res[res.dam_id == dam_id]
        top = fig.add_subplot(grid[2 * i, 0])
        top.plot(o["date"], o["reserve_mm3"], color="#191919", lw=2)
        top.set_ylabel("réserve (Mm³)", color=INK2)
        top.set_title(f"{DAMS[dam_id][0]} — réserve officielle (ABH Tensift)", loc="left", fontsize=10)
        top.tick_params(labelbottom=False)
        bot = fig.add_subplot(grid[2 * i + 1, 0], sharex=top)
        for method, g in m[m.dam_id == dam_id].groupby("method"):
            bot.plot(g["date"], g["water_km2"], "o-", ms=5, lw=2, color=COLORS[method], label=method)
        bot.set_ylabel("surface (km²)", color=INK2)
        bot.set_title("surface en eau Sentinel-2, dates sans nuage", loc="left", fontsize=10)
        bot.legend(fontsize=8, frameon=False)
        bot.xaxis.set_major_locator(mdates.MonthLocator())
        bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        for a in (top, bot):
            a.grid(axis="y", color="#e7e7e7", lw=0.8)
            a.spines[["top", "right"]].set_visible(False)
        ax = fig.add_subplot(grid[2 * i:2 * i + 2, 1])
        ax.grid(color="#e7e7e7", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        for r in rs.itertuples():
            g = m[(m.dam_id == dam_id) & (m.method == r.method)]
            ax.scatter(g["reserve_mm3"], g["water_km2"], color=COLORS[r.method], s=45, edgecolor="white", lw=1,
                       label=f"{r.method} : r = {r.pearson_r:.2f}, ρ = {r.spearman_rho:.2f}")
            x = np.linspace(g["reserve_mm3"].min(), g["reserve_mm3"].max(), 10)
            ax.plot(x, r.km2_par_mm3 * x + r.intercept_km2, "--", color=COLORS[r.method], lw=1)
        ax.set_xlabel("réserve officielle le même jour (Mm³)")
        ax.set_ylabel("surface Sentinel-2 (km²)")
        ax.set_title(f"{DAMS[dam_id][0]} — surface vs réserve, {int(rs['dates'].max())} dates sans nuage",
                     loc="left", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    use_system_certificates()
    odc.stac.configure_rio(cloud_defaults=True, GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20",
                           GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="5")
    off = pd.read_csv(tensift.OUT, parse_dates=["date"]) if tensift.OUT.exists() else None
    if off is None:
        tensift.main()
        off = pd.read_csv(tensift.OUT, parse_dates=["date"])
    aois = build_aois()
    print(aois.drop(columns="geometry").to_string())
    sat = measure(aois)
    m, res = compare(sat, off)
    m.to_csv(ROOT / "data" / "processed" / "validation_tensift.csv", index=False)
    print(res.to_string())
    figure(m, res, off, FIGURES / "validation_tensift.png")
    (ROOT / "models").mkdir(exist_ok=True)
    res.to_csv(ROOT / "models" / "validation_tensift_scores.csv", index=False)
    print(f"-> {FIGURES / 'validation_tensift.png'}")


if __name__ == "__main__":
    main()
