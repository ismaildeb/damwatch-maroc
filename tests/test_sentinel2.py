"""Tests du regroupement des tuiles Sentinel-2 (sans réseau)."""
from datetime import datetime, timezone

import pystac

from damwatch.ingestion.sentinel2 import _baseline_offset, group_by_day


def _item(item_id: str, baseline: str) -> pystac.Item:
    tile = item_id.split("_")[4][1:]
    return pystac.Item(item_id, geometry=None, bbox=None, datetime=datetime(2021, 12, 12, 11, 13, tzinfo=timezone.utc),
                       properties={"s2:processing_baseline": baseline, "s2:mgrs_tile": tile})


def test_reprocessed_duplicates_keep_latest_version_per_tile():
    # identifiants réels d'Al Massira, 12/12/2021 : chaque tuile existe en 03.00 (2021) et en 04.00 (retraitement 2023)
    items = [_item("S2B_MSIL2A_20211212T111349_R137_T29SPS_20230125T204851", "04.00"),
             _item("S2B_MSIL2A_20211212T111349_R137_T29SPS_20211213T050422", "03.00"),
             _item("S2B_MSIL2A_20211212T111349_R137_T29SPR_20230125T200249", "04.00"),
             _item("S2B_MSIL2A_20211212T111349_R137_T29SPR_20211213T060529", "03.00")]
    day = group_by_day(items)["2021-12-12"]
    assert len(day) == 2                                      # une version par tuile
    assert {it.properties["s2:mgrs_tile"] for it in day} == {"29SPS", "29SPR"}
    assert {_baseline_offset(it) for it in day} == {1000}     # un seul décalage pour toute la mosaïque
