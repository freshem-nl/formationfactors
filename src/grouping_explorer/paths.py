"""Where the explorer finds its data.

Development: the files of the formationfactors repository (data/1-external, data/2-interim, data/4-output).
Distributed package (bundle.py): everything in a data/ folder next to the code, marked by data/bundle.json.
FFECS_EXPLORER_DATA points to another package data folder.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE_DATA = Path(os.environ.get("FFECS_EXPLORER_DATA", HERE.parent / "data"))
BUNDLE = (BUNDLE_DATA / "bundle.json").exists()
REPO = HERE.parents[1]  # formationfactors (development only)

if BUNDLE:
    FRAME_DIR = BUNDLE_DATA / "frames"
    LAB_TABLE = BUNDLE_DATA / "lab_table.xlsx"
    GEOTOP_CODES = BUNDLE_DATA / "geotop_units_facies.csv"
    REGIS_CODES = BUNDLE_DATA / "regis_units_facies.csv"
    SIDE = BUNDLE_DATA / "side_avenue_distributions.json"
    PRESETS = BUNDLE_DATA / "presets.json"
    NOMENCLATOR = BUNDLE_DATA / "dinoloket_nomenclator_NU.json"
else:
    FRAME_DIR = REPO / "data/2-interim/grouping_explorer"
    LAB_TABLE = Path(os.environ.get("FRESHEM_LAB_FILE", REPO / "data/1-external/20261113_tbl20_WPchloride_FFdata.xlsx"))
    GEOTOP_CODES = REPO / "data/1-external/GeoTOP_formaties_afzettingsmilieus _JanG_final.csv"
    REGIS_CODES = REPO / "data/1-external/regis_formaties_afzettingsmilieus _JanG_final.csv"
    SIDE = REPO / "data/4-output/ff_ecs_uncertainty_20261113_tests/side_avenues/side_avenue_distributions.json"
    PRESETS = None  # computed from the run outputs in data/4-output (lab.presets)
    NOMENCLATOR = FRAME_DIR / "dinoloket_nomenclator_NU.json"

CL_RELATIONS = FRAME_DIR / "cl_relations.json"  # EC25-Cl relations of the areas (written by frames.py)


def bundle_info() -> dict | None:
    """Contents of data/bundle.json (version, date, sources) in a package, else None."""
    return json.loads((BUNDLE_DATA / "bundle.json").read_text(encoding="utf-8")) if BUNDLE else None
