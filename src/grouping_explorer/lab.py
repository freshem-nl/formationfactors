"""Lab samples, sample options, FF / ECs group statistics, tests and preset groupings.

Mirrors the sample handling of src/4-analyze/stat_analysis_ff_surfcond_{lithofacies,lithostrat}.py:
FF_Disturbed samples (optionally other sample types), SIP5 values where SIP3 ECs is missing, lithoclass from
StratLithoklasse where missing, AAOM left out, -MG/-WG removed from the stratigraphy, and ECs at the reporting
floor (1e-4 S/m, a failed 3W fit) used as a value, treated as missing (sample kept for F) or left out.

A grouping is, per lithoclass, a list of unit groups (stratigraphy codes of the lab table) and a list of facies
groups; facies without a group get the statistics of the lithoclass (look_up_table_monte_carlo.py priority:
unit group > facies group > lithoclass).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
FN_LAB = Path(os.environ.get("FRESHEM_LAB_FILE", ROOT / "data/1-external/20261113_tbl20_WPchloride_FFdata.xlsx"))
FF, ECS = "SIP3_FormationFactor_F_3W_unitless", "SIP3_SurfCond_Sigmas_3W_S/m"
ECS_FLOOR = 1.01e-4
LITHOS = ["v", "k", "kz", "zf", "zm", "zg"]
LITHO_NAME = {"v": "veen", "k": "klei", "kz": "kleiig zand, zandige klei en leem", "zf": "zand fijn",
              "zm": "zand midden", "zg": "zand grof"}
FACIES_ORDER = ["marien", "fluviatiel", "glaciaal", "eolisch", "organisch"]
FACIES_CODES = {  # stat_analysis_ff_surfcond_lithofacies.py / src/5-visualize/ff_ecs_groups.py
    "marien": ["NAWA", "NAWO", "NAZA", "NAWOBE", "EE", "OO", "MS", "OOSP", "BR", "WAWO"],
    "fluviatiel": ["URTY", "URVE", "AP", "BXSI", "UR", "PZ", "EC", "ST", "WA", "KK", "KW", "KR", "SY"],
    "glaciaal": ["DRGI", "DRGIGA", "PENI", "PE", "DRUI"],
    "eolisch": ["BX", "DN", "BXWI", "BXKO", "NASC"],
    "organisch": ["NIHO", "NIBA", "NI"],
}
FACIES_OF = {c: f for f, codes in FACIES_CODES.items() for c in codes}
TYPES = {  # sample type -> label
    "disturbed": "disturbed (FF_Disturbed)",
    "disturbed_h": "disturbed, horizontal (FF_Disturbed_h)",
    "insitu_unpaired": "in situ, vertical, no disturbed twin",
    "insitu_paired": "in situ, vertical, with a disturbed twin",
    "insitu_h": "in situ, horizontal (FF_inSitu_h)",
}
DEFAULT_OPTIONS = {
    "types": ["disturbed", "insitu_unpaired"],
    "sip5": True,
    "ecs_floor": "missing",  # value | missing | exclude
    "min_n": 5,
    "alpha": 0.1,
    "excluded": [],  # sample ids
}
_LAB: dict = {}


def load_lab(fn: Path = FN_LAB) -> pd.DataFrame:
    """All samples of the lab table with the derived columns (cached)."""
    key = str(fn)
    if key in _LAB:
        return _LAB[key]
    df = pd.read_excel(fn, keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    df = df.reset_index(drop=True)
    df["id"] = np.arange(len(df))
    twin_key = df["Boornummer"] + "_" + df["Sample_Nr"].str[2:]
    insitu = df["Type_name"].str.contains("inSitu")
    twins = set(twin_key[~insitu])
    t = df["Type_name"]
    df["type"] = np.select(
        [t == "FF_Disturbed", t == "FF_Disturbed_h", (t == "FF_inSitu") & ~twin_key.isin(twins),
         t == "FF_inSitu", t == "FF_inSitu_h"],
        ["disturbed", "disturbed_h", "insitu_unpaired", "insitu_paired", "insitu_h"], "other")
    df["F3"], df["E3"] = df[FF], df[ECS]
    df["sip5_used"] = df[ECS].isna() & (df["FF_SIP5"] == "Yes")
    df["F5"] = np.where(df["sip5_used"], df["SIP5_FormationFactor_F5_unitless"], np.nan)
    df["E5"] = np.where(df["sip5_used"], df["SIP5_SurfCond_Sigmas_S/m"], np.nan)
    df["litho"] = df["LITHOKLASSE_CD"].fillna(df["StratLithoklasse"].str[-2:])
    df["strat"] = df["Stratigrafie"].str.replace("-(MG|WG)", "", regex=True)
    df["facies"] = df["strat"].str.strip().str.upper().map(FACIES_OF)
    _LAB[key] = df
    return df


def samples(options: dict | None = None) -> pd.DataFrame:
    """Samples used for the statistics under `options`, with F, ECs [S/m] and flags.

    Columns: id, borehole, sample, type, litho, strat, facies, F, ECs (NaN when the floor is treated as
    missing), floor, sip5, depth, strat_ok (StratLithoklasse known: used for unit groups, as the lithostrat
    script), excluded (manual)."""
    o = {**DEFAULT_OPTIONS, **(options or {})}
    lab = load_lab()
    d = lab[lab["type"].isin(o["types"])].copy()
    use5 = d["sip5_used"] & bool(o["sip5"])
    d["F"] = np.where(use5, d["F5"], d["F3"])
    d["ECs"] = np.where(use5, d["E5"], d["E3"])
    d["sip5"] = use5
    d = d[d["F"].notna() & d["ECs"].notna() & d["litho"].notna() & d["strat"].notna() & (d["strat"] != "AAOM")]
    d["floor"] = d["ECs"] <= ECS_FLOOR
    if o["ecs_floor"] == "missing":
        d.loc[d["floor"], "ECs"] = np.nan
    elif o["ecs_floor"] == "exclude":
        d = d[~d["floor"]]
    elif o["ecs_floor"] != "value":
        raise ValueError(f"ecs_floor must be value, missing or exclude, not {o['ecs_floor']!r}")
    d["excluded"] = d["id"].isin(set(o.get("excluded") or []))
    d["strat_ok"] = d["StratLithoklasse"].notna()
    d = d.rename(columns={"Boornummer": "borehole", "Sample_Nr": "sample", "SampleTop_m": "depth",
                          "Plaats": "place"})
    cols = ["id", "borehole", "place", "sample", "type", "litho", "strat", "facies", "F", "ECs", "floor", "sip5",
            "depth", "strat_ok", "excluded", "X_RD_m", "Y_RD_m"]
    return d[cols].reset_index(drop=True)


def used(s: pd.DataFrame) -> pd.DataFrame:
    """Samples that enter the statistics (not manually excluded, facies known)."""
    return s[~s["excluded"] & s["facies"].notna()]


# ---------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------

def group_stats(sub: pd.DataFrame) -> dict:
    lf = np.log(sub["F"].to_numpy(dtype=float))
    le = np.log(sub["ECs"].to_numpy(dtype=float))
    le = le[np.isfinite(le)]

    def sd(v):
        return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
    return {"n": int(len(sub)), "n_ecs": int(len(le)),
            "mean_log_ff": float(np.mean(lf)) if len(lf) else float("nan"), "std_log_ff": sd(lf),
            "mean_log_surfcond": float(np.mean(le)) if len(le) else float("nan"), "std_log_surfcond": sd(le),
            "ids": sub["id"].astype(int).tolist()}


def unit_members(s: pd.DataFrame, litho: str, strats: list[str]) -> pd.DataFrame:
    """Samples of a unit group (lithostrat script: StratLithoklasse known, facies not required)."""
    return s[~s["excluded"] & s["strat_ok"] & (s["litho"] == litho) & s["strat"].isin(strats)]


def facies_members(s: pd.DataFrame, litho: str, facies: list[str]) -> pd.DataFrame:
    u = used(s)
    return u[(u["litho"] == litho) & u["facies"].isin(facies)]


def evaluate(grouping: dict, options: dict | None = None) -> dict:
    """Statistics of every group of `grouping` (see presets()) under `options`, with tests.

    Returns {"groups": [...], "litho": {litho: stats}, "tests": {...}}; each group has an id
    "<litho>|unit|A+B" or "<litho>|facies|a+b", its members and its statistics."""
    o = {**DEFAULT_OPTIONS, **(options or {})}
    s = samples(o)
    u = used(s)
    out, lit = [], {}
    for litho in LITHOS:
        g = grouping.get(litho, {})
        sub_l = u[u["litho"] == litho]
        lit[litho] = group_stats(sub_l)
        fac_groups = [list(f) for f in g.get("facies", [])]
        rest_l = [f for f in FACIES_ORDER if not any(f in fg for fg in fac_groups)]
        for strats in g.get("unit", []):
            st = group_stats(unit_members(s, litho, strats))
            fac = sorted({FACIES_OF.get(x, "?") for x in strats})
            # the statistics these units fall back to without their own group: their facies group(s), else the
            # lithoclass (tested against the rest of that set)
            fb = sorted({f for x in fac for f in next((fg for fg in fac_groups if x in fg), rest_l)},
                        key=lambda f: FACIES_ORDER.index(f) if f in FACIES_ORDER else 99)
            st.update(id=f"{litho}|unit|{'+'.join(strats)}", litho=litho, level="unit", members=list(strats),
                      facies=fac, fallback=fb)
            out.append(st)
        in_group = set()
        for fac in g.get("facies", []):
            st = group_stats(facies_members(s, litho, fac))
            st.update(id=f"{litho}|facies|{'+'.join(fac)}", litho=litho, level="facies", members=list(fac))
            out.append(st)
            in_group |= set(fac)
        rest = [f for f in FACIES_ORDER if f not in in_group]
        st = dict(lit[litho])
        st.update(id=f"{litho}|litho", litho=litho, level="litho", members=rest,
                  ids_rest=facies_members(s, litho, rest)["id"].astype(int).tolist())
        out.append(st)
    tests = group_tests(out, s, o)
    for gr in out:
        gr.update(tests.get(gr["id"], {}))
    return {"groups": out, "litho": lit, "n_samples": int(len(u)), "options": o}


# ---------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------

def _mwu(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def _fdr(p: dict) -> dict:
    keys = [k for k, v in p.items() if np.isfinite(v)]
    if not keys:
        return {k: float("nan") for k in p}
    v = np.array([p[k] for k in keys])
    o = np.argsort(v)
    m = len(v)
    adj = np.minimum.accumulate((v[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    res = dict.fromkeys(p, float("nan"))
    for i, a in zip(o, np.minimum(adj, 1.0)):
        res[keys[i]] = float(a)
    return res


def group_tests(groups: list[dict], s: pd.DataFrame, o: dict) -> dict:
    """Per group: Mann-Whitney p (F and ECs, FDR over all groups of the level) against the rest it would
    otherwise belong to - a unit group against the other samples of its facies group (or of the facies that fall
    back to the lithoclass), a facies group
    against the other samples of the lithoclass - and per lithoclass the Kruskal-Wallis p over its facies
    groups + rest."""
    u = used(s)
    pf, pe, res = {}, {}, {}
    for g in groups:
        if g["level"] == "litho":
            continue
        ids = set(g["ids"])
        if g["level"] == "unit":
            base = u[(u["litho"] == g["litho"]) & u["facies"].isin(g["fallback"])]
        else:
            base = u[u["litho"] == g["litho"]]
        rest = base[~base["id"].isin(ids)]
        mem = s[s["id"].isin(ids)]
        pf[g["id"]] = _mwu(np.log(mem["F"].to_numpy(float)), np.log(rest["F"].to_numpy(float)))
        pe[g["id"]] = _mwu(np.log(mem["ECs"].to_numpy(float)), np.log(rest["ECs"].to_numpy(float)))
    for level in ("unit", "facies"):
        ids = [g["id"] for g in groups if g["level"] == level]
        af, ae = _fdr({k: pf[k] for k in ids}), _fdr({k: pe[k] for k in ids})
        for k in ids:
            res[k] = {"p_ff": af[k], "p_ecs": ae[k], "p_ff_raw": pf[k], "p_ecs_raw": pe[k]}
    for litho in LITHOS:
        sets = [g for g in groups if g["litho"] == litho and g["level"] == "facies"]
        rest = next(g for g in groups if g["id"] == f"{litho}|litho")
        parts = [set(g["ids"]) for g in sets] + [set(rest["ids_rest"])]
        parts = [p for p in parts if len(p) >= 2]
        kw = {}
        for col, name in (("F", "kw_ff"), ("ECs", "kw_ecs")):
            vals = [np.log(u.loc[u["id"].isin(p), col].to_numpy(float)) for p in parts]
            vals = [v[np.isfinite(v)] for v in vals]
            vals = [v for v in vals if len(v) >= 2]
            kw[name] = float(stats.kruskal(*vals).pvalue) if len(vals) >= 2 else float("nan")
        res[f"{litho}|litho"] = kw
    return res


def dunn(values: list[np.ndarray]) -> np.ndarray:
    """Dunn's test (two-sided, tie-corrected) between groups; raw p-values (k x k)."""
    allv = np.concatenate(values)
    ranks = stats.rankdata(allv)
    n = len(allv)
    sizes = [len(v) for v in values]
    idx = np.cumsum([0] + sizes)
    mr = [ranks[idx[i]:idx[i + 1]].mean() for i in range(len(values))]
    _, cnt = np.unique(allv, return_counts=True)
    tie = (cnt ** 3 - cnt).sum() / (12.0 * (n - 1))
    var = n * (n + 1) / 12.0 - tie
    k = len(values)
    p = np.ones((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            z = abs(mr[i] - mr[j]) / np.sqrt(var * (1.0 / sizes[i] + 1.0 / sizes[j]))
            p[i, j] = p[j, i] = 2 * stats.norm.sf(z)
    return p


def suggest(options: dict | None = None, litho_list=None) -> dict:
    """Test-based grouping for the current samples (a starting point, not a decision):

    facies   start with every facies with n >= min_n in the lithoclass; merge the pair with the largest Dunn p
             (min over F and ECs, FDR within the lithoclass) while that p >= alpha; facies with n < min_n stay
             with the lithoclass.
    units    a unit with n >= min_n in the lithoclass becomes a unit group when it differs from the rest of the
             facies group it would otherwise get (Mann-Whitney, F or ECs, FDR over all candidate units, p < alpha)."""
    o = {**DEFAULT_OPTIONS, **(options or {})}
    s = samples(o)
    u = used(s)
    alpha, min_n = float(o["alpha"]), int(o["min_n"])
    out, cand = {}, {}
    for litho in litho_list or LITHOS:
        ul = u[u["litho"] == litho]
        cnt = ul["facies"].value_counts()
        groups = [[f] for f in FACIES_ORDER if cnt.get(f, 0) >= min_n]
        while len(groups) > 1:
            vf = [np.log(ul.loc[ul["facies"].isin(g), "F"].to_numpy(float)) for g in groups]
            ve = [np.log(ul.loc[ul["facies"].isin(g), "ECs"].to_numpy(float)) for g in groups]
            ve = [v[np.isfinite(v)] for v in ve]
            pf, pe = dunn(vf), dunn(ve) if all(len(v) >= 2 for v in ve) else np.ones((len(groups),) * 2)
            k = len(groups)
            iu = np.triu_indices(k, 1)
            pfa = _fdr({i: pf[a, b] for i, (a, b) in enumerate(zip(*iu))})
            pea = _fdr({i: pe[a, b] for i, (a, b) in enumerate(zip(*iu))})
            pm = np.array([min(pfa[i], pea[i]) for i in range(len(iu[0]))])
            best = int(np.nanargmax(pm))
            if not pm[best] >= alpha:
                break
            a, b = iu[0][best], iu[1][best]
            groups = [g for i, g in enumerate(groups) if i not in (a, b)] + [sorted(groups[a] + groups[b],
                                                                                    key=FACIES_ORDER.index)]
        # one group alone is the lithoclass itself unless other facies remain
        if len(groups) == 1 and set(groups[0]) >= set(ul["facies"].unique()):
            groups = []
        out[litho] = {"unit": [], "facies": sorted(groups, key=lambda g: FACIES_ORDER.index(g[0]))}
        us = s[~s["excluded"] & s["strat_ok"] & (s["litho"] == litho)]
        for strat, n in us["strat"].value_counts().items():
            fac = FACIES_OF.get(strat)
            if n < min_n or fac is None:
                continue
            mem = us[us["strat"] == strat]
            fb = next((fg for fg in groups if fac in fg), [f for f in FACIES_ORDER if not any(f in fg for fg in groups)])
            rest = ul[ul["facies"].isin(fb) & ~ul["id"].isin(mem["id"])]
            cand[(litho, strat)] = (_mwu(np.log(mem["F"].to_numpy(float)), np.log(rest["F"].to_numpy(float))),
                                    _mwu(np.log(mem["ECs"].to_numpy(float)), np.log(rest["ECs"].to_numpy(float))))
    af = _fdr({k: v[0] for k, v in cand.items()})
    ae = _fdr({k: v[1] for k, v in cand.items()})
    for (litho, strat) in cand:
        if min(af[(litho, strat)], ae[(litho, strat)]) < alpha:
            out[litho]["unit"].append([strat])
    return out


# ---------------------------------------------------------------------
# presets
# ---------------------------------------------------------------------

OUT = ROOT / "data/4-output"
SPECIAL_V4 = [("v", "NIHO"), ("v", "NIBA"), ("kz", "EC"), ("kz", "WA"), ("kz", "NAWA+NAWO"), ("kz", "BX+DRGI")]
SPECIAL_TESTS = [("v", "NIHO"), ("v", "NIBA"), ("k", "NAWA"), ("k", "NAWO"), ("kz", "EC"), ("kz", "WA"),
                 ("kz", "DRGI"), ("kz", "NAWO"), ("zf", "NAWO"), ("zm", "NASC"), ("zm", "URVE"), ("zm", "NAZA"),
                 ("zg", "PZ"), ("zg", "URVE")]
PRESET_RUNS = {  # name -> (run folder, unit groups, options, label); keep in sync with look_up_table_monte_carlo.py
    "v5g": ("ff_ecs_uncertainty_20261113_tests", SPECIAL_TESTS,
            {"types": ["disturbed", "insitu_unpaired"], "sip5": True, "ecs_floor": "missing"},
            "v5g: test-based groups (Kruskal-Wallis / Dunn), disturbed + unpaired in-situ samples"),
    "v5n": ("ff_ecs_uncertainty_20261113_nofloor", SPECIAL_V4,
            {"types": ["disturbed"], "sip5": True, "ecs_floor": "missing"},
            "v5n: v4 groups, disturbed samples only, ECs floor missing"),
}


def presets() -> dict:
    """Groupings of the published runs: unit groups from SPECIAL_*, facies groups from the run's
    lithofacies_for_monte_carlo.csv. {name: {"label", "options", "grouping"}}."""
    res = {}
    for name, (run, special, opts, label) in PRESET_RUNS.items():
        fn = OUT / run / "SIP3_SIP5_combined/for_monte_carlo/lithofacies_for_monte_carlo.csv"
        if not fn.exists():
            continue
        fac = pd.read_csv(fn)
        g = {l: {"unit": [], "facies": []} for l in LITHOS}
        for litho, grp in special:
            g[litho]["unit"].append(grp.split("+"))
        for r in fac.itertuples():
            if r.LITHOKLASSE_CD in g:
                g[r.LITHOKLASSE_CD]["facies"].append(r.facies_group.split("+"))
        res[name] = {"label": label, "options": {**DEFAULT_OPTIONS, **opts}, "grouping": g}
    return res
