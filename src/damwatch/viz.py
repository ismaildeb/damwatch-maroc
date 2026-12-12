"""Visualisations rapides (carte des barrages, images avant/après)."""
from __future__ import annotations

from pathlib import Path

import folium
import geopandas as gpd

from damwatch.config import ROOT

FIGURES = ROOT / "docs" / "figures"


def dams_map(gdf: gpd.GeoDataFrame, out: Path | None = None) -> Path:
    """Carte interactive des retenues ciblées sur fond satellite."""
    out = out or FIGURES / "dams_map.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    m = folium.Map(location=[32.3, -6.3], zoom_start=6, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite").add_to(m)
    folium.TileLayer("OpenStreetMap", name="OSM").add_to(m)
    folium.GeoJson(
        gdf[["dam_id", "name", "osm_area_km2", "geometry"]],
        style_function=lambda _: {"color": "#00e5ff", "weight": 2, "fillOpacity": 0.15},
        tooltip=folium.GeoJsonTooltip(["name", "osm_area_km2"], aliases=["Barrage", "Surface OSM (km²)"],
                                      localize=True),
    ).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(out)
    return out


if __name__ == "__main__":
    dams = gpd.read_file(ROOT / "data" / "raw" / "dams.geojson")
    print(dams_map(dams))
    c = dams.to_crs("EPSG:32629").centroid.to_crs("EPSG:4326")
    for name, pt in zip(dams["name"], c):
        print(f"{name:28s} {pt.y:7.3f} N {pt.x:8.3f} E")
