"""Tests des fonctions utilitaires du pipeline mensuel (sans réseau)."""
import numpy as np

from shapely.geometry import Point

from damwatch.pipeline.monthly import THRESHOLD_BOUNDS, month_bounds, otsu_bounded, utm_crs


def test_isolated_drop_is_flagged_as_outlier():
    import pandas as pd

    from damwatch.pipeline.monthly import flag_outliers

    areas = [28.8, 26.7, 1.2, 24.1, 23.6, 22.0, 30.0]  # chute isolée au 3e mois
    df = pd.DataFrame({"dam_id": "x", "month": [f"2021-{m:02d}" for m in range(1, 8)], "water_km2": areas})
    assert flag_outliers(df).tolist() == [False, False, True, False, False, False, False]


def test_swir_threshold_separates_dark_water_from_dry_land():
    from damwatch.pipeline.monthly import SWIR_BOUNDS, swir_threshold

    rng = np.random.default_rng(0)
    water = rng.normal(0.02, 0.005, 3000)   # eau, même très sombre : SWIR absorbé
    land = rng.normal(0.28, 0.04, 7000)     # sol sec
    thr = swir_threshold(np.concatenate([water, land]))
    assert SWIR_BOUNDS[0] <= thr <= SWIR_BOUNDS[1]
    assert (water < thr).mean() > 0.99 and (land >= thr).mean() > 0.99


def test_utm_zone_follows_dam_longitude():
    assert utm_crs(Point(-7.56, 32.45)) == "EPSG:32629"  # Al Massira
    assert utm_crs(Point(-5.09, 34.58)) == "EPSG:32630"  # Al Wahda


def test_month_bounds_handles_leap_years():
    assert month_bounds("2024-02") == ("2024-02-01", "2024-02-29")
    assert month_bounds("2023-02") == ("2023-02-01", "2023-02-28")
    assert month_bounds("2026-12") == ("2026-12-01", "2026-12-31")


def test_otsu_bounded_finds_valley_of_bimodal_histogram():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(-0.4, 0.05, 5000), rng.normal(0.3, 0.05, 2000)])
    thr = otsu_bounded(values)
    assert -0.15 <= thr <= 0.15


def test_otsu_bounded_is_clamped_when_histogram_is_not_bimodal():
    # retenue presque vide : uniquement de la terre, Otsu couperait au milieu des sols
    rng = np.random.default_rng(1)
    land_only = np.concatenate([rng.normal(-0.5, 0.05, 5000), rng.normal(-0.3, 0.05, 5000)])
    assert otsu_bounded(land_only) == THRESHOLD_BOUNDS[0]


def test_otsu_bounded_falls_back_to_zero_with_too_few_pixels():
    assert otsu_bounded(np.array([0.1, -0.2, 0.3])) == 0.0


def test_bright_water_is_recovered_by_mndwi_but_dark_water_is_not_altered():
    from damwatch.pipeline.monthly import water_mask

    observed = np.ones((10, 10), bool)
    lake = np.zeros((10, 10), bool)
    lake[:, :5] = True
    # reflet du soleil : B11 au-dessus du seuil sur l'eau, MNDWI encore positif -> corrigé
    water, bright = water_mask(np.where(lake, 0.1, -0.4), np.where(lake, 0.16, 0.3), observed, 0.0, 0.12)
    assert bright and (water == lake).all()
    # eau sombre : le MNDWI rate la retenue, le SWIR la voit -> le SWIR seul décide
    water, bright = water_mask(np.where(lake, -0.2, -0.4), np.where(lake, 0.02, 0.3), observed, 0.0, 0.12)
    assert not bright and (water == lake).all()


def test_cached_v2_rows_are_recomputed_only_when_correction_applies():
    from damwatch.pipeline.monthly import cache_valid

    row = {"crs": "EPSG:32630", "method_version": 2, "water_km2": 10.0, "water_km2_mndwi": 9.5}
    assert cache_valid(row, "EPSG:32630")
    assert not cache_valid(row | {"water_km2_mndwi": 19.0}, "EPSG:32630")
    assert not cache_valid(row, "EPSG:32629")
    assert cache_valid(row | {"method_version": 3, "water_km2_mndwi": 19.0}, "EPSG:32630")
