"""Mise en forme de la série avant chargement PostGIS (sans base de données)."""
import datetime as dt

import numpy as np
import pandas as pd

from damwatch.storage.postgis import COLUMNS, prepare_series


def test_prepare_series_handles_old_rows_and_errors():
    df = pd.DataFrame({
        "dam_id": ["a", "a", "b"], "month": ["2024-01", "2024-02", "2024-01"],
        "water_km2": [1.0, np.nan, 2.0], "reliable": [True, False, True],
        "error": [np.nan, np.nan, "timeout"],                 # ligne en erreur : exclue
        "method_version": [2, np.nan, 2],                      # ancienne ligne sans version : NULL
    })
    out = prepare_series(df)
    assert list(out.columns) == COLUMNS
    assert len(out) == 2
    assert out["month"].tolist() == [dt.date(2024, 1, 1), dt.date(2024, 2, 1)]
    assert out["method_version"].isna().tolist() == [False, True]
    assert out["water_km2_mndwi"].isna().all()                # colonne absente -> NULL
