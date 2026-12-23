"""API REST DamWatch : barrages, séries mensuelles de surface en eau, masques d'eau.

    uvicorn damwatch.api.main:app --reload        # documentation interactive : http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import re

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response

from damwatch.api import data

app = FastAPI(
    title="DamWatch Maroc",
    description="Surface en eau des grands barrages marocains mesurée chaque mois par Sentinel-2 (2017 → aujourd'hui).",
    version="0.1.0",
)

MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _dam_or_404(dam_id: str):
    d = data.dams()
    row = d[d["dam_id"] == dam_id]
    if row.empty:
        raise HTTPException(404, f"barrage inconnu : {dam_id}")
    return row.iloc[0]


def _month_or_422(month: str) -> str:
    if not MONTH.match(month):
        raise HTTPException(422, "mois attendu au format AAAA-MM")
    return month


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "dams": len(data.dam_ids()), "series_rows": len(data.series())}


@app.get("/dams")
def list_dams() -> list[dict]:
    out = []
    for r in data.dams().itertuples():
        last = data.latest(r.dam_id)
        out.append({
            "id": r.dam_id, "name": r.name, "lat": r.lat, "lon": r.lon,
            "max_water_km2": round(r.jrc_max_km2, 2),
            "latest_month": last and last["month"],
            "latest_water_km2": last and last["water_km2"],
            "latest_pct_of_max": last and last["pct_of_max"],
        })
    return out


@app.get("/dams/{dam_id}")
def get_dam(dam_id: str) -> dict:
    r = _dam_or_404(dam_id)
    s = data.series(dam_id, reliable_only=True)
    return {
        "id": dam_id, "name": r["name"], "lat": r["lat"], "lon": r["lon"],
        "osm_area_km2": round(r["osm_area_km2"], 2), "max_water_km2": round(r["jrc_max_km2"], 2),
        "months_measured": int(len(s)),
        "min": None if s.empty else s.loc[s["water_km2"].idxmin(), ["month", "water_km2"]].to_dict(),
        "max": None if s.empty else s.loc[s["water_km2"].idxmax(), ["month", "water_km2"]].to_dict(),
        "latest": data.latest(dam_id),
        "masks_available": len(data.mask_months(dam_id)),
    }


@app.get("/dams/{dam_id}/timeseries")
def timeseries(dam_id: str, start: str | None = None, end: str | None = None,
               reliable_only: bool = Query(True, description="exclut les mois trop nuageux ou incohérents")) -> list[dict]:
    _dam_or_404(dam_id)
    s = data.series(dam_id, reliable_only=reliable_only)
    if start:
        s = s[s["month"] >= _month_or_422(start)]
    if end:
        s = s[s["month"] <= _month_or_422(end)]
    cols = ["month", "water_km2", "pct_of_max", "valid_fraction", "n_dates", "usable"]
    return s[[c for c in cols if c in s]].to_dict(orient="records")


@app.get("/dams/{dam_id}/mask", response_class=Response,
         responses={200: {"content": {"image/png": {}, "image/tiff": {}}}})
def mask(dam_id: str, month: str, format: str = Query("png", pattern="^(png|tif)$")):
    _dam_or_404(dam_id)
    _month_or_422(month)
    try:
        if format == "tif":
            _, meta = data.read_mask(dam_id, month)
            return FileResponse(meta["path"], media_type="image/tiff", filename=f"{dam_id}_{month}.tif")
        return Response(data.mask_png(dam_id, month), media_type="image/png")
    except FileNotFoundError:
        raise HTTPException(404, f"pas de masque pour {dam_id} en {month}") from None


@app.get("/dams/{dam_id}/change", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def change(dam_id: str, before: str, after: str):
    """Carte de changement entre deux mois : rouge = eau perdue, vert = eau gagnée, bleu = eau stable."""
    _dam_or_404(dam_id)
    try:
        png, stats = data.change_png(dam_id, _month_or_422(before), _month_or_422(after))
    except FileNotFoundError:
        raise HTTPException(404, "masque manquant pour l'un des deux mois") from None
    return Response(png, media_type="image/png", headers={f"X-{k.replace('_', '-')}": str(v) for k, v in stats.items()})


@app.get("/national")
def national() -> list[dict]:
    """Surface totale des 10 retenues, pour les mois où toutes sont mesurées de façon fiable."""
    return data.national().to_dict(orient="records")
