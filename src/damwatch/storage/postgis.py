"""Chargement des résultats dans PostgreSQL / PostGIS (étape finale du DAG mensuel).

Tables :
  dams           une ligne par retenue, emprise (MultiPolygon, WGS84) et étendue maximale historique
  water_monthly  une ligne par (retenue, mois) — chargement idempotent (INSERT ... ON CONFLICT DO UPDATE)
Vue :
  v_latest       dernier mois exploitable de chaque retenue

    python -m damwatch.storage.postgis        # DATABASE_URL=postgresql+psycopg2://user:mdp@hote:5432/base
"""
from __future__ import annotations

import os

import geopandas as gpd
import pandas as pd
from shapely.geometry import MultiPolygon
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from damwatch.ingestion.aoi import AOI_PATH
from damwatch.pipeline.monthly import PROCESSED

DEFAULT_URL = "postgresql+psycopg2://damwatch:damwatch@localhost:5432/damwatch"

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS dams (
    dam_id        text PRIMARY KEY,
    name          text NOT NULL,
    osm_area_km2  double precision,
    jrc_max_km2   double precision,
    geom          geometry(MultiPolygon, 4326) NOT NULL
);
CREATE INDEX IF NOT EXISTS dams_geom_idx ON dams USING gist (geom);

CREATE TABLE IF NOT EXISTS water_monthly (
    dam_id           text REFERENCES dams (dam_id),
    month            date,
    n_dates          integer,
    dates            text,
    valid_fraction   double precision,
    water_km2        double precision,          -- SWIR + Otsu (méthode principale)
    water_km2_mndwi  double precision,          -- MNDWI + Otsu (comparaison)
    pct_of_max       double precision,
    reliable         boolean,
    outlier          boolean,
    method_version   integer,
    loaded_at        timestamptz DEFAULT now(),
    PRIMARY KEY (dam_id, month)
);

CREATE OR REPLACE VIEW v_latest AS
SELECT DISTINCT ON (w.dam_id) w.dam_id, d.name, w.month, w.water_km2, w.pct_of_max, d.geom
FROM water_monthly w JOIN dams d USING (dam_id)
WHERE w.reliable AND NOT coalesce(w.outlier, false) AND w.water_km2 IS NOT NULL
ORDER BY w.dam_id, w.month DESC;
"""

COLUMNS = ["dam_id", "month", "n_dates", "dates", "valid_fraction", "water_km2", "water_km2_mndwi", "pct_of_max",
           "reliable", "outlier", "method_version"]


def engine(url: str | None = None) -> Engine:
    return create_engine(url or os.environ.get("DATABASE_URL", DEFAULT_URL), pool_pre_ping=True)


def init_schema(eng: Engine) -> None:
    with eng.begin() as con:
        con.execute(text(SCHEMA))


def load_dams(eng: Engine) -> int:
    gdf = gpd.read_file(AOI_PATH)[["dam_id", "name", "osm_area_km2", "jrc_max_km2", "geometry"]]
    gdf["geometry"] = gdf.geometry.apply(lambda g: g if g.geom_type == "MultiPolygon" else MultiPolygon([g]))
    gdf = gdf.rename_geometry("geom").to_crs(4326)
    with eng.begin() as con:
        gdf.to_postgis("_dams_stage", con, if_exists="replace", index=False)
        con.execute(text("""
            INSERT INTO dams (dam_id, name, osm_area_km2, jrc_max_km2, geom)
            SELECT dam_id, name, osm_area_km2, jrc_max_km2, ST_Multi(geom) FROM _dams_stage
            ON CONFLICT (dam_id) DO UPDATE SET name = EXCLUDED.name, osm_area_km2 = EXCLUDED.osm_area_km2,
                jrc_max_km2 = EXCLUDED.jrc_max_km2, geom = EXCLUDED.geom;
            DROP TABLE _dams_stage;"""))
    return len(gdf)


def prepare_series(df: pd.DataFrame) -> pd.DataFrame:
    """Met la série agrégée au format de la table (colonnes absentes des anciennes versions -> NULL)."""
    if "error" in df:
        df = df[df["error"].isna()]
    out = df.reindex(columns=COLUMNS).copy()
    out["month"] = pd.to_datetime(out["month"] + "-01").dt.date
    for col in ("reliable", "outlier"):
        out[col] = out[col].astype("boolean")
    for col in ("n_dates", "method_version"):
        out[col] = out[col].astype("Int64")
    return out


def load_series(eng: Engine, df: pd.DataFrame | None = None) -> int:
    if df is None:
        df = pd.read_csv(PROCESSED / "water_monthly.csv")
    rows = prepare_series(df)
    cols = ", ".join(COLUMNS)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS[2:])
    with eng.begin() as con:
        rows.to_sql("_water_stage", con, if_exists="replace", index=False)
        con.execute(text(f"""
            INSERT INTO water_monthly ({cols}) SELECT {cols} FROM _water_stage
            ON CONFLICT (dam_id, month) DO UPDATE SET {updates}, loaded_at = now();
            DROP TABLE _water_stage;"""))
    return len(rows)


def main() -> None:
    eng = engine()
    init_schema(eng)
    n_dams = load_dams(eng)
    n_rows = load_series(eng)
    with eng.connect() as con:
        latest = pd.read_sql("SELECT dam_id, month, water_km2, pct_of_max FROM v_latest ORDER BY dam_id", con)
    print(f"{n_dams} barrages, {n_rows} lignes chargées\n{latest.to_string(index=False)}")


if __name__ == "__main__":
    main()
