"""DAG Airflow mensuel de DamWatch Maroc.

Chaque 5 du mois (les dernières scènes du mois précédent sont alors publiées sur Planetary Computer) :

    months ─► check_stac ─► water_<barrage> (x10, 2 à la fois) ─► aggregate ─► load_postgis ─► report

- `water_<barrage>` traite le mois écoulé ET les 2 précédents : un mois trop nuageux à la première passe est
  retenté plus tard ; le cache par (barrage, mois) évite de refaire ce qui est déjà calculé.
- Backfill depuis l'interface : « Trigger DAG w/ config » avec {"start": "2017-01", "end": "2026-11"}.
- Le code métier tourne dans un environnement Python séparé (DAMWATCH_PYTHON), avec ses propres versions
  (pandas 3, SQLAlchemy 2...) : aucun conflit avec les dépendances d'Airflow. Le DAG ne fait qu'orchestrer.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.models.param import Param

from damwatch.config import load_settings  # n'importe que PyYAML : chargeable par l'interpréteur d'Airflow

PYTHON = os.environ.get("DAMWATCH_PYTHON", "/opt/damwatch-venv/bin/python")
DAMS = [d["id"] for d in load_settings()["dams"]]


@dag(
    dag_id="damwatch_monthly",
    schedule="0 6 5 * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=int(os.environ.get("DAMWATCH_PARALLEL", "2")),  # au-delà, le débit réseau total baisse
    default_args={"retries": 3, "retry_delay": timedelta(minutes=15), "retry_exponential_backoff": True},
    params={"start": Param(None, type=["null", "string"], description="AAAA-MM (backfill)"),
            "end": Param(None, type=["null", "string"], description="AAAA-MM (backfill)")},
    tags=["damwatch", "sentinel-2"],
    doc_md=__doc__,
)
def damwatch_monthly():

    @task
    def months(params: dict | None = None, data_interval_end=None) -> list[str]:
        """Plage demandée en paramètre, sinon les 3 mois qui précèdent la date du run."""
        import pandas as pd

        if params and params.get("start") and params.get("end"):
            return [p.strftime("%Y-%m") for p in pd.period_range(params["start"], params["end"], freq="M")]
        last = pd.Period(data_interval_end.strftime("%Y-%m"), "M") - 1
        return [str(last - k) for k in range(2, -1, -1)]

    @task.external_python(python=PYTHON, expect_airflow=False)
    def check_stac() -> None:
        """Échoue vite (et sera retentée) si Planetary Computer est injoignable."""
        from damwatch.pipeline.monthly import network_up

        if not network_up():
            raise RuntimeError("Planetary Computer injoignable")

    @task.external_python(python=PYTHON, expect_airflow=False, execution_timeout=timedelta(hours=6))
    def water(dam_id: str, month_list: list[str]) -> dict:
        import odc.stac

        from damwatch.config import use_system_certificates
        from damwatch.pipeline.monthly import load_grids, run_task

        use_system_certificates()
        odc.stac.configure_rio(cloud_defaults=True, GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20",
                               GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="5")
        grid = load_grids([dam_id])[dam_id]
        rows = [run_task(grid, m) for m in month_list]
        failed = [r["month"] for r in rows if "error" in r]
        if failed:  # Airflow retente la tâche ; les mois réussis sont en cache
            raise RuntimeError(f"{dam_id} : échec sur {failed}")
        return {r["month"]: r.get("water_km2") for r in rows}

    @task.external_python(python=PYTHON, expect_airflow=False)
    def aggregate() -> int:
        from damwatch.pipeline.monthly import aggregate as agg

        return len(agg())

    @task.external_python(python=PYTHON, expect_airflow=False)
    def load_postgis() -> int:
        from damwatch.storage import postgis

        eng = postgis.engine()
        postgis.init_schema(eng)
        postgis.load_dams(eng)
        return postgis.load_series(eng)

    @task.external_python(python=PYTHON, expect_airflow=False)
    def report() -> None:
        from damwatch.reports.monthly_series import main as figures

        figures()

    month_list = months()
    per_dam = [water.override(task_id=f"water_{d}")(d, month_list) for d in DAMS]
    month_list >> check_stac() >> per_dam >> aggregate() >> load_postgis() >> report()


damwatch_monthly()
