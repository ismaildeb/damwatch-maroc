"""Application du U-Net (entraîné sur Sen1Floods11) aux retenues marocaines, comparée à la baseline Otsu.

Pour chaque barrage, on prend la scène printanière la plus dégagée de quelques années contrastées, puis on compare
les surfaces en eau et l'accord entre les deux masques (IoU U-Net vs Otsu).

Usage :
    python -m damwatch.models.morocco --dams al_massira bin_el_ouidane --years 2018 2024 2026
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from damwatch.config import ROOT, use_system_certificates
from damwatch.ingestion.aoi import load_aoi
from damwatch.ingestion.sentinel2 import aoi_mask, clearest_day, load_day
from damwatch.models.evaluate import load_model, predict
from damwatch.models.features import BANDS, build_features
from damwatch.pipeline.monthly import otsu_bounded
from damwatch.processing.water import mndwi, valid_pixels
from damwatch.reports.before_after import rgb
from damwatch.viz import FIGURES

RES = 20


def compare(dam_id: str, year: int, model, ckpt) -> dict:
    aoi = load_aoi(dam_id)
    day, items, _ = clearest_day(aoi, f"{year}-04-01", f"{year}-06-30")
    ds = load_day(items, aoi, resolution=RES)
    inside = aoi_mask(ds, aoi).values
    valid = valid_pixels(ds).values & inside
    feats = build_features(np.stack([ds[b].values for b in BANDS]))
    unet, _ = predict(model, ckpt, feats)
    m = mndwi(ds).values
    otsu = m > otsu_bounded(m[valid & np.isfinite(m)])
    unet &= valid
    otsu &= valid
    inter, union = (unet & otsu).sum(), (unet | otsu).sum()
    px = RES * RES / 1e6
    return {"dam_id": dam_id, "year": year, "date": day, "otsu_km2": round(otsu.sum() * px, 2),
            "unet_km2": round(unet.sum() * px, 2), "iou_unet_vs_otsu": round(inter / max(union, 1), 3),
            "_rgb": rgb(ds), "_otsu": otsu, "_unet": unet}


def figure(rows: list[dict], out) -> None:
    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 4.2 * len(rows)), constrained_layout=True)
    for ax_row, r in zip(np.atleast_2d(axes), rows):
        diff = np.zeros(r["_otsu"].shape + (3,))
        diff[r["_otsu"] & r["_unet"]] = (0.17, 0.48, 0.73)   # accord
        diff[r["_otsu"] & ~r["_unet"]] = (0.84, 0.19, 0.12)  # Otsu seul
        diff[~r["_otsu"] & r["_unet"]] = (0.10, 0.60, 0.31)  # U-Net seul
        diff[~r["_otsu"] & ~r["_unet"]] = (0.95, 0.94, 0.91)
        ax_row[0].imshow(r["_rgb"])
        ax_row[0].set_title(f"{r['dam_id']} — {r['date']}")
        ax_row[1].imshow(diff, interpolation="nearest")
        ax_row[1].set_title(f"bleu = accord, rouge = Otsu seul, vert = U-Net seul (IoU {r['iou_unet_vs_otsu']:.2f})",
                            fontsize=9)
        ax_row[2].bar(["Otsu", "U-Net"], [r["otsu_km2"], r["unet_km2"]], color=["#888", "#2b7bba"])
        ax_row[2].set_ylabel("km²")
        ax_row[2].set_title("Surface en eau")
        for ax in ax_row[:2]:
            ax.set_axis_off()
    fig.savefig(out, dpi=85)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dams", nargs="+", default=["al_massira", "bin_el_ouidane", "mansour_eddahbi"])
    p.add_argument("--years", nargs="+", type=int, default=[2018, 2024, 2026])
    args = p.parse_args()
    use_system_certificates()
    model, ckpt = load_model()
    rows = [compare(d, y, model, ckpt) for d in args.dams for y in args.years]
    table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    print(table.to_string(index=False))
    table.to_csv(ROOT / "models" / "morocco_unet_vs_otsu.csv", index=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    picks = [r for r in rows if r["year"] in (min(args.years), max(args.years))][:4]
    figure(picks, FIGURES / "morocco_unet_vs_otsu.png")
    print(f"-> {FIGURES / 'morocco_unet_vs_otsu.png'}")


if __name__ == "__main__":
    main()
