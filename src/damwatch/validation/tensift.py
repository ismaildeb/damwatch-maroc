"""Données officielles de l'Agence du Bassin Hydraulique du Tensift (data.gov.ma, licence ODbL).

Réserve (Mm³) et taux de remplissage journaliers de 5 barrages, un fichier Excel par mois depuis août 2026.
C'est la seule série officielle journalière par barrage en open data au Maroc (voir docs/VALIDATION.md) :
elle sert de vérité terrain indépendante pour la surface mesurée par Sentinel-2.

    python -m damwatch.validation.tensift      # télécharge et met en forme -> data/processed/tensift_daily.csv
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from damwatch.config import ROOT, use_system_certificates

API = "https://data.gov.ma/data/api/3/action/package_show"
DATASET = "situation-journaliere-des-barrages-dans-le-bassin-du-tensift"
RAW = ROOT / "data" / "raw" / "validation" / "tensift"
OUT = ROOT / "data" / "processed" / "tensift_daily.csv"

# en-têtes du fichier -> identifiants DamWatch
DAMS = {
    "yacoub el mansour": "yacoub_el_mansour",
    "lalla takerkoust": "lalla_takerkoust",
    "sd mohamed ben sliman": "sidi_mohamed_ben_slimane",
    "abou el abess sebti": "abou_el_abbas_sebti",
    "my abdrhmane": "moulay_abderrahmane",
}


def _fetch(url: str, out: Path, retries: int = 6) -> None:
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            expected = int(r.headers.get("Content-Length", len(r.content)))
            if len(r.content) != expected:
                raise IOError(f"{len(r.content)} octets reçus sur {expected}")
            out.write_bytes(r.content)
            return
        except (requests.RequestException, IOError) as exc:
            if attempt == retries:
                raise
            print(f"nouvel essai {attempt + 1} pour {out.name} ({exc.__class__.__name__})")
            time.sleep(5 * (attempt + 1))


def download() -> list[Path]:
    use_system_certificates()
    meta = requests.get(API, params={"id": DATASET}, timeout=60).json()["result"]
    RAW.mkdir(parents=True, exist_ok=True)
    paths = []
    for res in meta["resources"]:
        if res.get("format", "").upper() != "XLSX":
            continue
        out = RAW / res["url"].rsplit("/", 1)[-1]
        if not out.exists():
            _fetch(res["url"], out)
        paths.append(out)
    return paths


def _dam_id(header) -> str | None:
    h = str(header).strip().lower()
    return next((v for k, v in DAMS.items() if k in h), None)


MONTHS = {"janv": 1, "fev": 2, "fév": 2, "mars": 3, "avr": 4, "mai": 5, "juin": 6, "juil": 7, "aout": 8,
          "août": 8, "sept": 9, "oct": 10, "nov": 11, "dec": 12, "déc": 12}


def month_from_name(name: str) -> pd.Timestamp:
    """data_barrages_tensift_aout_2026.xlsx -> 2026-08-01 (la mise en page des feuilles varie d'un mois à l'autre)."""
    parts = Path(name).stem.lower().split("_")
    year = int(next(p for p in parts if p.isdigit() and len(p) == 4))
    month = next(MONTHS[p] for p in parts if p in MONTHS)
    return pd.Timestamp(year=year, month=month, day=1)


def parse_month(path: Path) -> pd.DataFrame:
    """Une feuille = un mois : une cellule « JOUR », puis pour chaque barrage une colonne RESERVE suivie du taux.

    Les colonnes se décalent selon les mois : on repère tout par le contenu des cellules, pas par la position.
    """
    raw = pd.read_excel(path, header=None)
    text = raw.astype(str).apply(lambda c: c.str.strip().str.upper())
    day_row, day_col = next((r, c) for r in range(min(10, len(raw))) for c in range(raw.shape[1])
                            if text.iat[r, c] == "JOUR")
    names_row = next(r for r in range(day_row) if text.iloc[r].str.contains("TAKERKOUST").any())
    month_start = month_from_name(path.name)
    rows = []
    for col in range(day_col + 1, raw.shape[1] - 1):
        if not text.iat[day_row, col].startswith("RESERVE"):
            continue
        dam = _dam_id(raw.iat[names_row, col])
        if dam is None:
            continue
        for i in range(day_row + 1, raw.shape[0]):
            day, reserve, rate = raw.iat[i, day_col], raw.iat[i, col], raw.iat[i, col + 1]
            if pd.isna(day) or not str(day).strip().split(".")[0].isdigit():
                continue
            rows.append({"dam_id": dam, "date": month_start + pd.Timedelta(days=int(float(day)) - 1),
                         "reserve_mm3": pd.to_numeric(reserve, errors="coerce"),
                         "fill_pct": pd.to_numeric(rate, errors="coerce")})
    return pd.DataFrame(rows)


def load() -> pd.DataFrame:
    df = pd.concat([parse_month(p) for p in sorted(RAW.glob("*.xlsx"))], ignore_index=True)
    return df.dropna(subset=["reserve_mm3"]).drop_duplicates(["dam_id", "date"]).sort_values(["dam_id", "date"])


def main() -> None:
    download()
    df = load()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.groupby("dam_id").agg(debut=("date", "min"), fin=("date", "max"), jours=("date", "count"),
                                   reserve_min=("reserve_mm3", "min"), reserve_max=("reserve_mm3", "max"),
                                   taux_min=("fill_pct", "min"), taux_max=("fill_pct", "max")).to_string())
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
