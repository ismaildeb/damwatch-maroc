"""Tests de l'API sur un petit jeu de données synthétique (indépendant du pipeline réel)."""
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from shapely.geometry import box

from damwatch.api import data
from damwatch.api.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    aoi = tmp_path / "aoi.geojson"
    gpd.GeoDataFrame({"dam_id": ["a", "b"], "name": ["Barrage A", "Barrage B"], "osm_area_km2": [1.0, 2.0],
                      "jrc_max_km2": [2.0, 4.0]},
                     geometry=[box(-7.6, 32.4, -7.5, 32.5), box(-6.5, 32.0, -6.4, 32.1)], crs=4326).to_file(aoi)
    csv = tmp_path / "series.csv"
    pd.DataFrame({
        "dam_id": ["a", "a", "a", "b", "b", "b"],
        "month": ["2024-01", "2024-02", "2024-03"] * 2,
        "water_km2": [1.0, 0.8, 1.2, 3.0, 2.0, np.nan],
        "pct_of_max": [50, 40, 60, 75, 50, np.nan],
        "valid_fraction": [0.99, 0.5, 0.95, 0.99, 0.9, 0.0],
        "n_dates": [1, 2, 1, 1, 1, 0],
        "reliable": [True, False, True, True, True, False],
        "outlier": [False, False, False, False, False, False],
    }).to_csv(csv, index=False)
    masks = tmp_path / "masks"
    for month, arr in {"2024-01": [[1, 1], [0, 255]], "2024-03": [[1, 0], [0, 255]]}.items():
        p = masks / "a" / f"{month}.tif"
        p.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(p, "w", driver="GTiff", height=2, width=2, count=1, dtype="uint8", crs="EPSG:32629",
                           transform=from_origin(0, 40, 20, 20), nodata=255) as dst:
            dst.write(np.array(arr, "uint8"), 1)
    monkeypatch.setattr(data, "AOI_PATH", aoi)
    monkeypatch.setattr(data, "SERIES_CSV", csv)
    monkeypatch.setattr(data, "MASKS", masks)
    data.dams.cache_clear()
    yield TestClient(app)
    data.dams.cache_clear()


def test_list_dams_reports_latest_reliable_month(client):
    body = {d["id"]: d for d in client.get("/dams").json()}
    assert set(body) == {"a", "b"}
    assert body["a"]["latest_month"] == "2024-03"  # 2024-02 trop nuageux
    assert body["b"]["latest_month"] == "2024-02"  # 2024-03 sans mesure


def test_timeseries_filters_unreliable_months(client):
    assert [r["month"] for r in client.get("/dams/a/timeseries").json()] == ["2024-01", "2024-03"]
    assert len(client.get("/dams/a/timeseries", params={"reliable_only": False}).json()) == 3
    assert [r["month"] for r in client.get("/dams/a/timeseries", params={"start": "2024-02"}).json()] == ["2024-03"]


def test_errors(client):
    assert client.get("/dams/zzz").status_code == 404
    assert client.get("/dams/a/timeseries", params={"start": "2024-13"}).status_code == 422
    assert client.get("/dams/a/mask", params={"month": "2020-01"}).status_code == 404


def test_mask_png_and_change_map(client):
    r = client.get("/dams/a/mask", params={"month": "2024-01"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    r = client.get("/dams/a/change", params={"before": "2024-01", "after": "2024-03"})
    assert r.status_code == 200
    assert float(r.headers["x-lost-km2"]) == pytest.approx(0.0004)  # un pixel de 20 m perdu
    assert float(r.headers["x-stable-km2"]) == pytest.approx(0.0004)


def test_national_total_only_when_all_dams_measured(client):
    rows = client.get("/national").json()
    assert [r["month"] for r in rows] == ["2024-01"]
    assert rows[0]["water_km2"] == 4.0
