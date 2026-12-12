"""Tests de la détection d'eau et de la reconstruction des contours OSM (données synthétiques, sans réseau)."""
import numpy as np
import xarray as xr

from damwatch.ingestion.osm import relation_polygon
from damwatch.processing.water import mndwi, valid_pixels, water_area_km2, water_mask


def _scene(water: np.ndarray, noise: float = 0.0) -> xr.Dataset:
    """Scène synthétique : l'eau réfléchit le vert et absorbe le SWIR, la terre l'inverse."""
    rng = np.random.default_rng(0)
    green = (np.where(water, 0.08, 0.10) + rng.normal(0, noise, water.shape)).astype("float32")
    swir = (np.where(water, 0.01, 0.25) + rng.normal(0, noise, water.shape)).clip(0.001).astype("float32")
    dims = ("y", "x")
    return xr.Dataset({
        "B03": (dims, green), "B11": (dims, swir), "B08": (dims, swir),
        "SCL": (dims, np.where(water, 6, 5).astype("uint8")),
    })


def test_mndwi_separates_water_and_land():
    water = np.zeros((20, 20), bool)
    water[5:15, 5:15] = True
    idx = mndwi(_scene(water))
    assert float(idx.where(xr.DataArray(water, dims=("y", "x"))).min()) > 0.5
    assert float(idx.where(xr.DataArray(~water, dims=("y", "x"))).max()) < -0.3


def test_otsu_mask_recovers_water_area():
    water = np.zeros((50, 50), bool)
    water[10:30, 10:40] = True  # 600 pixels
    ds = _scene(water, noise=0.005)
    idx = mndwi(ds)
    mask, threshold = water_mask(idx, valid_pixels(ds), method="otsu")
    # le seuil tombe entre la valeur de terre la plus haute et la valeur d'eau la plus basse
    assert float(idx.values[~water].max()) < threshold < float(idx.values[water].min())
    assert np.array_equal(mask.values, water)
    assert abs(water_area_km2(mask, 10) - 0.06) < 1e-9  # 600 pixels de 10 m x 10 m


def test_invalid_pixels_are_never_water():
    water = np.ones((10, 10), bool)
    ds = _scene(water)
    ds["SCL"][:] = 9  # nuage
    mask, _ = water_mask(mndwi(ds), valid_pixels(ds), method="fixed")
    assert not mask.values.any()


def _ring(coords, role):
    return {"type": "way", "role": role, "geometry": [{"lon": x, "lat": y} for x, y in coords]}


def test_relation_polygon_handles_split_outer_ring_and_islands():
    # anneau extérieur 10x10 découpé en deux chemins OSM + une île 2x2
    rel = {"members": [
        _ring([(0, 0), (10, 0), (10, 10)], "outer"),
        _ring([(10, 10), (0, 10), (0, 0)], "outer"),
        _ring([(4, 4), (6, 4), (6, 6), (4, 6), (4, 4)], "inner"),
    ]}
    poly = relation_polygon(rel)
    assert abs(poly.area - 96) < 1e-9
