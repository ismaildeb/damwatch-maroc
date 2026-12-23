"""Tests du lecteur des fichiers officiels ABH Tensift (mise en page variable d'un mois à l'autre)."""
import pandas as pd

from damwatch.validation.tensift import month_from_name, parse_month

HEADER = ["RESERVE (Mm3)", "TAUX DE REMPLISSAGE\n(%)"]


def _write(path, rows):
    pd.DataFrame(rows).to_excel(path, header=False, index=False)


def test_month_from_file_name():
    assert month_from_name("data_barrages_tensift_aout_2026.xlsx") == pd.Timestamp("2026-08-01")
    assert month_from_name("Data_Barrages_Tensift_Sept_2026.xlsx") == pd.Timestamp("2026-09-01")


def test_parse_layout_starting_in_first_column(tmp_path):
    # mise en page d'août / septembre : « JOUR » en colonne A, nom répété au-dessus des deux colonnes
    rows = [["Bassin", "Yacoub El Mansour", "Yacoub El Mansour", "Lalla Takerkoust", "Lalla Takerkoust"],
            ["CAPACITE", 57.45, 57.45, 50.82, 50.82],
            ["JOUR", *HEADER, *HEADER],
            [1, 49.2, 85.6, 42.1, 82.9],
            [2, 49.1, 85.5, 42.0, 82.7]]
    p = tmp_path / "data_barrages_tensift_aout_2026.xlsx"
    _write(p, rows)
    df = parse_month(p)
    lt = df[df.dam_id == "lalla_takerkoust"].set_index("date")
    assert lt.loc[pd.Timestamp("2026-08-02"), "reserve_mm3"] == 42.0
    assert len(df) == 4


def test_parse_layout_shifted_with_date_cell(tmp_path):
    # mise en page de novembre : colonne vide à gauche, date du mois en tête, nom sur la colonne RESERVE seulement
    rows = [[None] * 6,
            [None, "2026-11-01", "Yacoub El Mansour", None, "Lalla Takerkoust", None],
            [None] * 6,
            [None, "CAPACITE", 57.45, None, 50.82, None],
            [None, "JOUR", *HEADER, *HEADER],
            [None, 1, 45.8, 79.7, 30.2, 59.5]]
    p = tmp_path / "Data_Barrages_Tensift_Nov_2026.xlsx"
    _write(p, rows)
    df = parse_month(p)
    assert set(df.dam_id) == {"yacoub_el_mansour", "lalla_takerkoust"}
    assert (df.date == pd.Timestamp("2026-11-01")).all()
    assert df.set_index("dam_id").loc["yacoub_el_mansour", "fill_pct"] == 79.7
