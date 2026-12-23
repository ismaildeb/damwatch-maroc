"""Jeu Sen1Floods11 (Bonafilia et al., 2020, CC BY 4.0) : tuiles Sentinel-2 512x512 annotées à la main.

Seule la partie « HandLabeled » est utilisée : S2Hand (13 bandes L1C) + LabelHand (-1 = pas de donnée,
0 = pas d'eau, 1 = eau), avec les découpages officiels train / valid / test / bolivia (Bolivie = pays
jamais vu à l'entraînement, test de généralisation).

Usage :
    python -m damwatch.models.sen1floods11      # télécharge ~1 Go dans data/raw/sen1floods11
"""
from __future__ import annotations

import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests

from damwatch.config import ROOT, use_system_certificates
from damwatch.models.features import build_features

BUCKET = "https://storage.googleapis.com/sen1floods11/"
PREFIX = "v1.1/data/flood_events/HandLabeled/"
SPLITS = {"train": "flood_train_data.csv", "valid": "flood_valid_data.csv",
          "test": "flood_test_data.csv", "bolivia": "flood_bolivia_data.csv"}
DATA_DIR = ROOT / "data" / "raw" / "sen1floods11"
# Ordre des 13 bandes S2Hand : B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B10 B11 B12 -> on garde B2 B3 B4 B8 B11 B12
S2_INDEX = [1, 2, 3, 7, 11, 12]


def _list(prefix: str) -> list[dict]:
    items, token = [], None
    while True:
        params = {"prefix": prefix, "maxResults": 1000}
        if token:
            params["pageToken"] = token
        r = requests.get("https://storage.googleapis.com/storage/v1/b/sen1floods11/o", params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        items += js.get("items", [])
        token = js.get("nextPageToken")
        if not token:
            return items


def _fetch(name: str, size: int, retries: int = 5) -> None:
    out = DATA_DIR / Path(name).relative_to(Path("v1.1"))
    if out.exists() and out.stat().st_size == size:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    for attempt in range(retries + 1):
        try:
            with requests.get(BUCKET + name, timeout=120, stream=True) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"taille {tmp.stat().st_size} != {size}")
            tmp.replace(out)
            return
        except (requests.RequestException, IOError) as exc:
            # connexions coupées par l'antivirus / le proxy local : on réessaie
            if attempt == retries:
                raise
            print(f"nouvel essai {attempt + 1} pour {Path(name).name} ({exc.__class__.__name__})")
            time.sleep(5 * (attempt + 1))


def download(workers: int = 4) -> None:
    use_system_certificates()
    items = [i for sub in ("S2Hand/", "LabelHand/") for i in _list(PREFIX + sub)]
    items += _list("v1.1/splits/flood_handlabeled/")
    print(f"{len(items)} fichiers, {sum(int(i['size']) for i in items) / 1e6:.0f} Mo")
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda i: _fetch(i["name"], int(i["size"])), items))
    print(f"-> {DATA_DIR}")


def chip_ids(split: str) -> list[str]:
    """Identifiants de tuiles d'un découpage officiel (ex. 'Bolivia_103757')."""
    path = DATA_DIR / "splits" / "flood_handlabeled" / SPLITS[split]
    with open(path, newline="") as f:
        return [row[0].replace("_S1Hand.tif", "") for row in csv.reader(f) if row]


def load_chip(chip_id: str) -> tuple[np.ndarray, np.ndarray]:
    """-> (features (8, 512, 512), label (512, 512) int8 dans {-1, 0, 1})."""
    with rasterio.open(DATA_DIR / "data/flood_events/HandLabeled/S2Hand" / f"{chip_id}_S2Hand.tif") as src:
        s2 = src.read([i + 1 for i in S2_INDEX]).astype("float32")
    with rasterio.open(DATA_DIR / "data/flood_events/HandLabeled/LabelHand" / f"{chip_id}_LabelHand.tif") as src:
        label = src.read(1).astype("int8")
    return build_features(s2 / 10000.0), label


if __name__ == "__main__":
    download()
