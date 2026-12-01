"""FF / ECs look-up tables (GeoTOP and REGIS) from a grouping, as src/4-analyze/look_up_table_monte_carlo.py
does for FRESHEM_LUT_VERSION=v5 and FRESHEM_LUT_INSITU=0 (the v5g / v5n runs):

    1   unit groups: (lithoclass, units) -> look-up rows of that lithoclass whose unit code starts with a member
        and whose facies is a facies of that member in the unit tables
    1b  Boom Clay (REGIS NMRUBO, k and kz): derived distribution (side_avenue_distributions.json)
    2   facies groups: (lithoclass, facies) -> remaining rows of that lithoclass and facies
    3   lithoclass statistics -> remaining rows of the lithoclass
    Merged lithoclasses ("zm+zg", lab.rows) apply every step to the look-up rows of all their lithoclasses.
    4   gravel and shells: F derived (phi^-m), ECs of the generic zg statistics; anthropogenic: generic zm
    +   open water (unit 8000): F = 1, ECs = 0
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import lab

ROOT = lab.ROOT
PATH_GEOTOP_CODES = ROOT / "data/1-external/GeoTOP_formaties_afzettingsmilieus _JanG_final.csv"
PATH_REGIS_CODES = ROOT / "data/1-external/regis_formaties_afzettingsmilieus _JanG_final.csv"
FN_SIDE = ROOT / "data/4-output/ff_ecs_uncertainty_20261113_tests/side_avenues/side_avenue_distributions.json"
LITHO_INDEX = {"a": 0, "v": 1, "k": 2, "kz": 3, "zf": 5, "zm": 6, "zg": 7, "g": 8, "sch": 9}
WATER_CODE = 8000
COLS = ["unit_cd", "unit_nr", "facies", "LITHOKLASSE_CD", "lithoclass_id", "strat_short_name", "strat_match",
        "mean_dist_ff", "std_dist_ff", "mean_dist_surfcond", "std_dist_surfcond", "dist_type",
        "statistiek_literatuur", "groepering_statistiek", "n"]
_SKEL = {}


def skeleton() -> pd.DataFrame:
    """Unit codes (GeoTOP + REGIS) x lithoclasses, with strat_match as in look_up_table_monte_carlo.py."""
    if "t" in _SKEL:
        return _SKEL["t"].copy()
    g = pd.read_csv(PATH_GEOTOP_CODES).rename(columns={"STR_UNIT_CD": "unit_cd", "VOXEL_NR": "unit_nr"})
    r = pd.read_csv(PATH_REGIS_CODES).rename(columns={"formation": "unit_cd", "user_nr": "unit_nr"})
    codes = pd.concat([g[["unit_cd", "unit_nr", "facies"]], r[["unit_cd", "unit_nr", "facies"]]], ignore_index=True)
    lit = pd.DataFrame({"LITHOKLASSE_CD": list(LITHO_INDEX), "lithoclass_id": list(LITHO_INDEX.values())})
    t = codes.merge(lit, how="cross")
    t["strat_short_name"] = t["unit_cd"].map(lambda s: s[2:] if isinstance(s, str) and s.startswith("NU") else s)
    t["strat_match"] = t["strat_short_name"].map(
        lambda s: re.sub(r"[a-z]+$", "", re.sub(r"\d+$", "", str(s))) if isinstance(s, str) else np.nan)
    _SKEL["t"] = t
    return t.copy()


def _fill(t, mask, mf, sf, me, se, n, group, source="statistiek", dist="lognorm"):
    t.loc[mask, ["mean_dist_ff", "std_dist_ff", "mean_dist_surfcond", "std_dist_surfcond", "n"]] = [mf, sf, me, se, n]
    t.loc[mask, "dist_type"] = dist
    t.loc[mask, "statistiek_literatuur"] = source
    t.loc[mask, "groepering_statistiek"] = group


def build(ev: dict, boom: bool = True, side_file=FN_SIDE) -> pd.DataFrame:
    """Look-up table (all units) from lab.evaluate(...) output."""
    t = skeleton()
    for c in ["mean_dist_ff", "std_dist_ff", "mean_dist_surfcond", "std_dist_surfcond", "n"]:
        t[c] = np.nan
    t["dist_type"] = t["statistiek_literatuur"] = t["groepering_statistiek"] = "NaN"
    groups = ev["groups"]
    empty = lambda: t["mean_dist_ff"].isna()  # noqa: E731

    def stats_of(g):
        return g["mean_log_ff"], g["std_log_ff"], g["mean_log_surfcond"], g["std_log_surfcond"], g["n"]

    # 1 unit groups (overwrite, in order, as special_stats)
    for g in (g for g in groups if g["level"] == "unit"):
        if g["n"] == 0:
            continue
        for strat in g["members"]:
            allowed = t.loc[t["strat_match"] == strat, "facies"].dropna().unique()
            m = (t["LITHOKLASSE_CD"].isin(g["lithos"]) & t["facies"].isin(allowed)
                 & t["strat_match"].astype(str).str.startswith(strat))
            _fill(t, m, *stats_of(g), f"{g['litho']}-[{'+'.join(g['members'])}]")
    side = json.loads(side_file.read_text()) if side_file and side_file.exists() else None
    # 1b Boom Clay
    if boom and side:
        b = side["boom"]
        m = t["unit_cd"].astype(str).str.startswith("NMRUBO") & t["LITHOKLASSE_CD"].isin(["k", "kz"])
        _fill(t, m, b["F_mu_ln"], b["F_sigma_ln"], b["ECs_mu_ln"], b["ECs_sigma_ln"], np.nan, "k-[RUBO HEM]",
              "afgeleid")
    # 2 facies groups
    for g in (g for g in groups if g["level"] == "facies"):
        if g["n"] == 0:
            continue
        m = empty() & t["LITHOKLASSE_CD"].isin(g["lithos"]) & t["facies"].isin(g["members"])
        _fill(t, m, *stats_of(g), f"{g['litho']}-[{'+'.join(g['members'])}]")
    # 3 lithoclass
    for g in (g for g in groups if g["level"] == "litho"):
        if g["n"] == 0:
            continue
        m = empty() & t["LITHOKLASSE_CD"].isin(g["lithos"])
        _fill(t, m, *stats_of(g), g["litho"])
    # 4 gravel, shells, anthropogenic
    def generic(litho):  # lithoclass statistics of the row that holds `litho` (zm+zg when merged)
        return next(g for g in groups if g["level"] == "litho" and litho in g["lithos"])

    zg = generic("zg")
    if side:
        for litho, key in (("g", "gravel"), ("sch", "shells")):
            m = empty() & (t["LITHOKLASSE_CD"] == litho)
            _fill(t, m, side[key]["F_mu_ln"], side[key]["F_sigma_ln"], zg["mean_log_surfcond"],
                  zg["std_log_surfcond"], np.nan, f"{litho}-[phi^-m]", "afgeleid")
    else:  # literature values of v4
        for litho, f in (("g", 6.5), ("sch", 5.0)):
            m = empty() & (t["LITHOKLASSE_CD"] == litho)
            _fill(t, m, f, 0.0, 0.0, 0.0, np.nan, "", "literatuur", "norm")
    zm = generic("zm")
    m = empty() & (t["LITHOKLASSE_CD"] == "a")
    _fill(t, m, *stats_of(zm), zm["litho"])
    t = t[COLS]
    water = pd.DataFrame({"LITHOKLASSE_CD": list(LITHO_INDEX), "lithoclass_id": list(LITHO_INDEX.values())}).assign(
        unit_cd="WATER", unit_nr=WATER_CODE, facies="water", strat_short_name="WATER", strat_match="WATER",
        mean_dist_ff=1.0, std_dist_ff=0.0, mean_dist_surfcond=0.0, std_dist_surfcond=0.0, dist_type="norm",
        statistiek_literatuur="literatuur", groepering_statistiek="water", n=np.nan)
    return pd.concat([t, water[COLS]], ignore_index=True)


def split(t: pd.DataFrame) -> dict:
    """{"g": GeoTOP rows, "r": REGIS rows} as look_up_table_monte_carlo.py writes them."""
    return {"g": t[(t["unit_nr"] == 0) | (t["unit_nr"] >= 1000)].reset_index(drop=True),
            "r": t[(t["unit_nr"] > 0) & (t["unit_nr"] < 1000)].reset_index(drop=True)}
