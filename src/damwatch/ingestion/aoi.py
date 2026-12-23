"""Zones d'intérêt (AOI) des retenues : contour OSM + étendue maximale historique de l'eau (JRC GSW).

Pourquoi : le contour OSM est souvent tracé à un niveau intermédiaire ; quand la retenue est pleine, l'eau
remonte dans les bras amont et sort du contour. L'étendue maximale JRC (eau observée au moins une fois
sur 1984-2021, Landsat 30 m) donne la limite physique de la retenue.

AOI = (composantes connexes de l'étendue JRC qui touchent la retenue OSM, limitées à OSM + `search_m`)
      ∪ contour OSM, le tout élargi de `margin_m`.

Usage :
    python -m damwatch.ingestion.aoi      # -> data/raw/dams_aoi.geojson
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import odc.stac
import planetary_computer
import pystac_client
from rasterio.features import geometry_mask, shapes
from scipy import ndimage
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from damwatch.config import ROOT, load_settings, use_system_certificates

METRIC_CRS = "EPSG:32629"
AOI_PATH = ROOT / "data" / "raw" / "dams_aoi.geojson"


def jrc_max_extent(osm_geom_m, search_m: float, resolution: int = 30):
    """Étendue maximale JRC autour d'une retenue (géométrie en UTM 29N), restreinte aux zones connectées à OSM."""
    use_system_certificates()
    s = load_settings()["sentinel2"]
    zone = osm_geom_m.buffer(search_m)
    zone_wgs = gpd.GeoSeries([zone], crs=METRIC_CRS).to_crs("EPSG:4326").iloc[0]
    catalog = pystac_client.Client.open(s["stac_url"], modifier=planetary_computer.sign_inplace)
    items = list(catalog.search(collections=["jrc-gsw"], intersects=mapping(zone_wgs)).items())
    ds = odc.stac.load(items, bands=["extent"], geopolygon=zone_wgs, crs=METRIC_CRS,
                       resolution=resolution, resampling="nearest", groupby="id").max("time")
    gbox = ds.odc.geobox
    water = ds["extent"].values == 1
    in_zone = geometry_mask([mapping(zone)], out_shape=gbox.shape, transform=gbox.transform, invert=True)
    in_osm = geometry_mask([mapping(osm_geom_m)], out_shape=gbox.shape, transform=gbox.transform, invert=True)
    labels, _ = ndimage.label(water & in_zone, structure=np.ones((3, 3)))
    keep = np.setdiff1d(np.unique(labels[in_osm]), [0])
    connected = np.isin(labels, keep)
    polys = [shape(g) for g, v in shapes(connected.astype("uint8"), mask=connected, transform=gbox.transform) if v == 1]
    return unary_union(polys) if polys else None


def build_aois(search_m: float = 5000, margin_m: float = 300) -> gpd.GeoDataFrame:
    dams = gpd.read_file(ROOT / "data" / "raw" / "dams.geojson").to_crs(METRIC_CRS)
    rows = []
    for _, d in dams.iterrows():
        jrc = jrc_max_extent(d.geometry, search_m)
        core = unary_union([d.geometry, jrc]) if jrc is not None else d.geometry
        aoi = core.buffer(margin_m).simplify(30)
        rows.append({
            "dam_id": d["dam_id"], "name": d["name"],
            "osm_area_km2": d.geometry.area / 1e6,
            "jrc_max_km2": (jrc.area / 1e6) if jrc is not None else np.nan,
            "aoi_area_km2": aoi.area / 1e6,
            "geometry": aoi,
        })
        print(f"{d['name']:28s} OSM {rows[-1]['osm_area_km2']:6.1f} km²  JRC max {rows[-1]['jrc_max_km2']:6.1f} km²  "
              f"AOI {rows[-1]['aoi_area_km2']:6.1f} km²")
    return gpd.GeoDataFrame(rows, crs=METRIC_CRS).to_crs("EPSG:4326")


def load_aoi(dam_id: str):
    """AOI d'une retenue en WGS84 (construite par `build_aois`)."""
    aois = gpd.read_file(AOI_PATH)
    row = aois.loc[aois["dam_id"] == dam_id]
    if row.empty:
        raise KeyError(dam_id)
    return row.geometry.iloc[0]


def main() -> None:
    gdf = build_aois()
    gdf.to_file(AOI_PATH, driver="GeoJSON")
    print(f"-> {AOI_PATH}")


if __name__ == "__main__":
    main()
