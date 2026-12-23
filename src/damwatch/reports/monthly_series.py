"""Figures de la série mensuelle (10 barrages, 2017 -> aujourd'hui).

Usage :
    python -m damwatch.reports.monthly_series
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from damwatch.config import ROOT
from damwatch.viz import FIGURES

CSV = ROOT / "data" / "processed" / "water_monthly.csv"


def load_series() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    if "error" in df:
        df = df[df["error"].isna()]
    df = df.dropna(subset=["water_km2"]).copy()
    df["date"] = pd.to_datetime(df["month"] + "-15")
    df["reliable"] = df["reliable"].astype(bool)
    if "outlier" in df:  # incohérence temporelle (voile nuageux non masqué...) : traité comme non fiable
        df["reliable"] &= ~df["outlier"].astype(bool)
    return df


def dam_names() -> dict[str, str]:
    import geopandas as gpd

    aois = gpd.read_file(ROOT / "data" / "raw" / "dams_aoi.geojson")
    return dict(zip(aois["dam_id"], aois["name"]))


def small_multiples(df: pd.DataFrame, out) -> None:
    names = dam_names()
    dams = df.groupby("dam_id")["water_km2"].max().sort_values(ascending=False).index.tolist()
    ncols = 2
    nrows = int(np.ceil(len(dams) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 2.6 * nrows), sharex=True, constrained_layout=True)
    for ax, dam in zip(axes.flat, dams):
        d = df[df.dam_id == dam].sort_values("date")
        ok = d[d["reliable"]]
        ax.fill_between(d["date"], d["pct_of_max"], color="#2b7bba", alpha=0.15, step="mid")
        ax.plot(ok["date"], ok["pct_of_max"], color="#2b7bba", lw=1.4)
        bad = d[~d["reliable"]]
        ax.scatter(bad["date"], bad["pct_of_max"], s=10, facecolors="none", edgecolors="#d7301f",
                   label="mois peu fiable (nuages)")
        ax.set_title(f"{names.get(dam, dam)}  (maximum mesuré : {ok['water_km2'].max():.0f} km²)", fontsize=10)
        ax.set_ylim(0, 125)  # une crue peut dépasser l'étendue maximale JRC (1984-2021)
        ax.set_ylabel("% de l'étendue max")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(dams):]:
        ax.set_visible(False)
    axes.flat[0].xaxis.set_major_locator(mdates.YearLocator())
    axes.flat[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Surface en eau mensuelle des 10 grandes retenues marocaines — Sentinel-2, 2017–2026\n"
                 "(en % de l'étendue maximale historique JRC 1984-2021)", fontsize=13, fontweight="bold")
    fig.savefig(out, dpi=110)
    plt.close(fig)


def heatmap(df: pd.DataFrame, out) -> None:
    names = dam_names()
    pivot = df[df["reliable"]].pivot_table(index="dam_id", columns="month", values="pct_of_max")
    pivot = pivot.reindex(columns=sorted(df["month"].unique()))
    # les mois non fiables restent en gris : une retenue sous les nuages n'est pas une retenue vide
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(16, 4.8), constrained_layout=True)
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlBu", vmin=0, vmax=100, interpolation="nearest")
    ax.set_facecolor("#c4c4c4")
    ax.set_yticks(range(len(pivot)), [names.get(d, d) for d in pivot.index])
    years = [i for i, m in enumerate(pivot.columns) if m.endswith("-01")]
    ax.set_xticks(years, [pivot.columns[i][:4] for i in years])
    fig.colorbar(im, ax=ax, label="% de l'étendue max", shrink=0.9)
    ax.set_title("Remplissage apparent des retenues, mois par mois (bleu = plein, rouge = vide, gris = non mesuré)", fontsize=13)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def total_surface(df: pd.DataFrame, out) -> None:
    """Surface cumulée des 10 retenues : mois complets uniquement (10 barrages fiables)."""
    ok = df[df["reliable"]]
    counts = ok.groupby("month")["dam_id"].nunique()
    full = counts[counts == df["dam_id"].nunique()].index
    total = ok[ok["month"].isin(full)].groupby("date")["water_km2"].sum()
    fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    ax.plot(total.index, total.values, color="#2b7bba", lw=1.6)
    ax.fill_between(total.index, total.values, color="#2b7bba", alpha=0.15)
    ax.set_ylabel("km²")
    ax.set_title("Surface en eau cumulée des 10 retenues suivies (mois où les 10 sont observées sans nuages)",
                 fontsize=12)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    df = load_series()
    FIGURES.mkdir(parents=True, exist_ok=True)
    small_multiples(df, FIGURES / "monthly_small_multiples.png")
    heatmap(df, FIGURES / "monthly_heatmap.png")
    total_surface(df, FIGURES / "monthly_total.png")
    summary = (df.groupby("dam_id")
                 .agg(mois=("month", "count"), fiables=("reliable", "mean"),
                      min_pct=("pct_of_max", "min"), max_pct=("pct_of_max", "max"))
                 .round(2))
    print(summary.to_string())
    print(f"-> {FIGURES}")


if __name__ == "__main__":
    main()
