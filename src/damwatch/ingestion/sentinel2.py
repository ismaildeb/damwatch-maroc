"""Recherche et chargement d'images Sentinel-2 L2A (Microsoft Planetary Computer, catalogue STAC)."""
from __future__ import annotations

import geopandas as gpd
import odc.geo.xr  # noqa: F401  (active l'accesseur .odc sur xarray)
import odc.stac
import planetary_computer
import pystac
import pystac_client
import xarray as xr
from shapely.geometry import mapping

from damwatch.config import load_settings, use_system_certificates

REFLECTANCE_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
# Classes SCL considérées comme valides (végétation, sol nu, eau, non classé) ; le reste = nuages, ombres, neige, défauts.
SCL_VALID = [4, 5, 6, 7]


def dam_aoi(dams: gpd.GeoDataFrame, dam_id: str, buffer_m: float = 1000):
    """Zone d'intérêt = contour OSM de la retenue élargi de `buffer_m` mètres (en WGS84)."""
    row = dams.loc[dams["dam_id"] == dam_id]
    if row.empty:
        raise KeyError(dam_id)
    return row.to_crs("EPSG:32629").buffer(buffer_m).to_crs("EPSG:4326").iloc[0]


def search_items(aoi, start: str, end: str, max_cloud: float = 40) -> list[pystac.Item]:
    use_system_certificates()
    s = load_settings()["sentinel2"]
    catalog = pystac_client.Client.open(s["stac_url"], modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=[s["collection"]],
        intersects=mapping(aoi),
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = list(search.items())
    return sorted(items, key=lambda it: it.datetime)


def _baseline_offset(item: pystac.Item) -> int:
    """Depuis la baseline 04.00 (25/01/2022), les réflectances L2A portent un décalage de +1000."""
    baseline = item.properties.get("s2:processing_baseline", "0")
    try:
        return 1000 if float(baseline) >= 4.0 else 0
    except ValueError:
        return 0


def _tile(item: pystac.Item) -> str:
    return item.properties.get("s2:mgrs_tile") or item.id.split("_")[4]


def dedupe_reprocessed(items: list[pystac.Item]) -> list[pystac.Item]:
    """Une seule version par tuile et par date : la plus récemment traitée.

    L'archive Sentinel-2 a été retraitée (baseline 04.00+, avec décalage +1000) : certaines dates antérieures à 2022
    existent en double dans le catalogue, en 03.00 et en 04.00. Les mosaïquer ensemble mélange des pixels avec et
    sans décalage alors qu'un seul offset est appliqué — ex. Al Massira 2021-12-12, scène entière faussée.
    """
    best: dict[tuple[str, str], pystac.Item] = {}
    for it in items:
        key = (it.datetime.strftime("%Y-%m-%d"), _tile(it))
        version = (it.properties.get("s2:processing_baseline", "0"), it.id.rsplit("_", 1)[-1])
        if key not in best or version > (best[key].properties.get("s2:processing_baseline", "0"),
                                         best[key].id.rsplit("_", 1)[-1]):
            best[key] = it
    return list(best.values())


def group_by_day(items: list[pystac.Item]) -> dict[str, list[pystac.Item]]:
    """Regroupe les tuiles d'une même acquisition : une retenue peut chevaucher plusieurs tuiles MGRS."""
    days: dict[str, list[pystac.Item]] = {}
    for it in dedupe_reprocessed(items):
        days.setdefault(it.datetime.strftime("%Y-%m-%d"), []).append(it)
    return days


def load_day(items: list[pystac.Item], aoi, resolution: int = 20, crs: str = "EPSG:32629") -> xr.Dataset:
    """Charge et mosaïque les tuiles d'une même date sur l'AOI : réflectances [0, 1] (float32) + SCL."""
    ds = odc.stac.load(
        items, bands=REFLECTANCE_BANDS + ["SCL"], geopolygon=aoi, resolution=resolution,
        crs=crs, groupby="solar_day", resampling={"SCL": "nearest", "*": "bilinear"},
    ).isel(time=0)
    offset = _baseline_offset(items[0])
    out = xr.Dataset(coords=ds.coords)
    for b in REFLECTANCE_BANDS:
        out[b] = ((ds[b].astype("float32") - offset) / 10000).where(ds[b] > 0).clip(0, 1)
    out["SCL"] = ds["SCL"]
    out.attrs.update(date=items[0].datetime.strftime("%Y-%m-%d"), items=",".join(i.id for i in items),
                     offset=offset, resolution=resolution)
    return out


def aoi_mask(ds: xr.Dataset, aoi) -> xr.DataArray:
    """Masque booléen des pixels de la grille situés dans l'AOI."""
    from rasterio.features import geometry_mask

    geom = gpd.GeoSeries([aoi], crs="EPSG:4326").to_crs(ds.odc.crs).iloc[0]
    inside = geometry_mask([mapping(geom)], out_shape=ds.odc.geobox.shape,
                           transform=ds.odc.geobox.transform, invert=True)
    return xr.DataArray(inside, dims=("y", "x"), coords={"y": ds.y, "x": ds.x})


def valid_fraction(ds: xr.Dataset, mask: xr.DataArray | None = None) -> float:
    """Part des pixels exploitables (ni nuage, ni ombre, ni no-data) dans l'AOI."""
    valid = (ds["SCL"].isin(SCL_VALID) & ds["B03"].notnull()).values
    if mask is not None:
        valid = valid[mask.values]
    return float(valid.mean()) if valid.size else 0.0


def clearest_day(aoi, start: str, end: str, max_cloud: float = 20, max_candidates: int = 6,
                 min_valid: float = 0.98) -> tuple[str, list[pystac.Item], float]:
    """Choisit la date la plus exploitable sur la retenue elle-même (pas seulement sur la tuile entière).

    Les candidats sont classés par couverture nuageuse de la tuile, puis vérifiés au niveau de l'AOI
    à basse résolution (60 m) via la bande SCL.
    """
    days = group_by_day(search_items(aoi, start, end, max_cloud=max_cloud))
    ranked = sorted(days.items(), key=lambda kv: max(i.properties["eo:cloud_cover"] for i in kv[1]))
    best = (None, [], -1.0)
    for day, its in ranked[:max_candidates]:
        preview = load_day(its, aoi, resolution=60)
        frac = valid_fraction(preview, aoi_mask(preview, aoi))
        if frac > best[2]:
            best = (day, its, frac)
        if frac >= min_valid:
            break
    if best[0] is None:
        raise LookupError(f"Aucune scène exploitable entre {start} et {end}")
    return best
