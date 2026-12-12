"""Récupère les contours des retenues ciblées depuis OpenStreetMap (Overpass API).

Usage :
    python -m damwatch.ingestion.osm      # -> data/raw/dams.geojson
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, polygonize, unary_union

from damwatch.config import ROOT, load_settings, use_system_certificates

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
METRIC_CRS = "EPSG:32629"  # UTM 29N : couvre l'essentiel du Maroc, sert aux calculs de surface


def query_overpass(query: str, attempts_per_server: int = 2) -> dict:
    """Interroge Overpass en basculant sur des miroirs en cas d'échec (502/504 fréquents)."""
    use_system_certificates()
    errors = []
    for url in OVERPASS_URLS:
        for attempt in range(attempts_per_server):
            try:
                r = requests.post(url, data={"data": query}, timeout=240,
                                  headers={"User-Agent": "damwatch-maroc/0.1 (student project)"})
                r.raise_for_status()
                return r.json()
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"{url} [{attempt + 1}] : {exc}")
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("Overpass indisponible :\n" + "\n".join(errors))


def way_polygon(el: dict) -> Polygon | None:
    coords = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
    if len(coords) >= 4 and coords[0] == coords[-1]:
        return Polygon(coords)
    return None


def relation_polygon(el: dict):
    """Reconstruit un multipolygone OSM (anneaux 'outer' moins anneaux 'inner' = îles)."""
    outers, inners = [], []
    for m in el.get("members", []):
        if m.get("type") != "way" or "geometry" not in m:
            continue
        line = LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
        (inners if m.get("role") == "inner" else outers).append(line)
    if not outers:
        return None
    shape = unary_union(list(polygonize(linemerge(outers))))
    if inners:
        shape = shape.difference(unary_union(list(polygonize(linemerge(inners)))))
    return None if shape.is_empty else shape


def fetch_dams(settings: dict | None = None) -> gpd.GeoDataFrame:
    settings = settings or load_settings()
    dams = settings["dams"]
    ids = ",".join(str(d["osm_relation"]) for d in dams)
    # "out body geom" : tags + membres avec leur géométrie (indispensable pour les relations)
    elements = query_overpass(f"[out:json][timeout:180];relation(id:{ids});out body geom;")["elements"]
    by_id = {el["id"]: el for el in elements}

    rows = []
    for d in dams:
        el = by_id.get(d["osm_relation"])
        geom = relation_polygon(el) if el else None
        if geom is None:
            raise ValueError(f"Contour introuvable pour {d['name']} (relation {d['osm_relation']})")
        rows.append({"dam_id": d["id"], "name": d["name"], "osm_relation": d["osm_relation"],
                     "osm_name": el.get("tags", {}).get("name"), "geometry": geom})

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    gdf["osm_area_km2"] = gdf.to_crs(METRIC_CRS).area / 1e6
    return gdf


def main() -> None:
    gdf = fetch_dams()
    out = ROOT / "data" / "raw" / "dams.geojson"
    gdf.to_file(out, driver="GeoJSON")
    print(f"{len(gdf)} barrages -> {out}")
    print(gdf[["dam_id", "osm_name", "osm_area_km2"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
