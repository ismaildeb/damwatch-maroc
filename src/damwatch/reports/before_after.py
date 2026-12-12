"""Livrable semaine 1 : comparaison avant/après et surface en eau printanière année par année.

Usage :
    python -m damwatch.reports.before_after --dam al_massira --before 2018 --after 2024
"""
from __future__ import annotations

import argparse

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from damwatch.config import ROOT, load_settings
from damwatch.ingestion.sentinel2 import aoi_mask, clearest_day, dam_aoi, load_day
from damwatch.processing.water import mndwi, valid_pixels, water_area_km2, water_mask
from damwatch.viz import FIGURES

SEASON = ("04-01", "06-30")  # fin de saison des pluies, peu de nuages : comparaison d'une année à l'autre


def rgb(ds: xr.Dataset, vmax: float = 0.3) -> np.ndarray:
    img = np.dstack([ds["B04"].values, ds["B03"].values, ds["B02"].values])
    img = np.nan_to_num(np.clip(img / vmax, 0, 1)) ** (1 / 1.2)
    return img


def analyse_year(dams: gpd.GeoDataFrame, dam_id: str, year: int, resolution: int, buffer_m: float) -> dict:
    aoi = dam_aoi(dams, dam_id, buffer_m)
    day, items, frac = clearest_day(aoi, f"{year}-{SEASON[0]}", f"{year}-{SEASON[1]}")
    ds = load_day(items, aoi, resolution=resolution)
    inside = aoi_mask(ds, aoi)
    valid = valid_pixels(ds) & inside
    index = mndwi(ds)
    mask, threshold = water_mask(index, valid, method="otsu")
    return {"dam_id": dam_id, "year": year, "date": day, "valid_fraction": round(frac, 4),
            "otsu_threshold": round(threshold, 3), "water_km2": round(water_area_km2(mask, resolution), 2),
            "ds": ds, "mask": mask, "inside": inside}


def before_after_figure(name: str, a: dict, b: dict, out) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), constrained_layout=True)
    for ax, r in zip(axes[:2], (a, b)):
        ax.imshow(rgb(r["ds"]))
        ax.set_title(f"{r['date']} — eau : {r['water_km2']:.1f} km²", fontsize=13)
    # Carte des changements : 1 = eau aux deux dates, 2 = eau perdue, 3 = eau gagnée
    wa, wb = a["mask"].values, b["mask"].values
    change = np.zeros(wa.shape, dtype="uint8")
    change[wa & wb] = 1
    change[wa & ~wb] = 2
    change[~wa & wb] = 3
    cmap = ListedColormap(["#f2efe9", "#2b7bba", "#d7301f", "#1a9850"])
    axes[2].imshow(change, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    axes[2].set_title("Évolution de la surface en eau", fontsize=13)
    axes[2].legend(handles=[Patch(color="#2b7bba", label="eau aux deux dates"),
                            Patch(color="#d7301f", label=f"eau perdue depuis {a['date'][:4]}"),
                            Patch(color="#1a9850", label=f"eau gagnée depuis {a['date'][:4]}")],
                   loc="lower left", fontsize=10, framealpha=0.9)
    for ax in axes:
        ax.set_axis_off()
    delta = (b["water_km2"] - a["water_km2"]) / a["water_km2"] * 100 if a["water_km2"] else float("nan")
    fig.suptitle(f"Barrage {name} — Sentinel-2 L2A, MNDWI + seuil d'Otsu  ({delta:+.0f} % de surface en eau)",
                 fontsize=15, fontweight="bold")
    fig.savefig(out, dpi=110)
    plt.close(fig)


def yearly_figure(name: str, df: pd.DataFrame, out) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    bars = ax.bar(df["year"].astype(str), df["water_km2"], color="#2b7bba")
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_ylabel("Surface en eau (km²)")
    ax.set_title(f"Barrage {name} — surface en eau au printemps (scène la plus dégagée, avril–juin)",
                 fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dam", default="al_massira")
    p.add_argument("--before", type=int, default=2018)
    p.add_argument("--after", type=int, default=2024)
    p.add_argument("--first-year", type=int, default=2017)
    p.add_argument("--last-year", type=int, default=2026)
    p.add_argument("--no-yearly", action="store_true", help="ne produire que la comparaison avant/après")
    args = p.parse_args()

    settings = load_settings()
    dams = gpd.read_file(ROOT / "data" / "raw" / "dams.geojson")
    name = dams.loc[dams["dam_id"] == args.dam, "name"].iloc[0]
    buffer_m = settings["aoi_buffer_m"]
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1) Avant / après à 10 m
    a = analyse_year(dams, args.dam, args.before, 10, buffer_m)
    b = analyse_year(dams, args.dam, args.after, 10, buffer_m)
    fig1 = FIGURES / f"{args.dam}_{args.before}_vs_{args.after}.png"
    before_after_figure(name, a, b, fig1)
    print(f"[avant/après] {a['date']} : {a['water_km2']} km²  |  {b['date']} : {b['water_km2']} km²  -> {fig1}")

    if args.no_yearly:
        return

    # 2) Série annuelle à 20 m
    rows = []
    for year in range(args.first_year, args.last_year + 1):
        try:
            r = analyse_year(dams, args.dam, year, 20, buffer_m)
        except LookupError as exc:
            print(f"[{year}] {exc}")
            continue
        rows.append({k: v for k, v in r.items() if k not in ("ds", "mask", "inside")})
        print(f"[{year}] {r['date']}  valide={r['valid_fraction']:.0%}  seuil={r['otsu_threshold']}  "
              f"eau={r['water_km2']} km²")
    df = pd.DataFrame(rows)
    csv = ROOT / "data" / "processed" / f"{args.dam}_spring_water.csv"
    df.to_csv(csv, index=False)
    fig2 = FIGURES / f"{args.dam}_spring_water.png"
    yearly_figure(name, df, fig2)
    print(f"-> {csv}\n-> {fig2}")


if __name__ == "__main__":
    main()
