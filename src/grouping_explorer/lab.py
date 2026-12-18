"""Lab samples, sample options, FF / ECs group statistics, tests and preset groupings.

Mirrors the sample handling of src/4-analyze/stat_analysis_ff_surfcond_{lithofacies,lithostrat}.py:
FF_Disturbed samples (optionally other sample types), SIP5 values where SIP3 ECs is missing, lithoclass from
StratLithoklasse where missing, AAOM left out, -MG/-WG removed from the stratigraphy, and ECs at the reporting
floor (1e-4 S/m, a failed 3W fit) used as a value, treated as missing (sample kept for F) or left out.

A grouping is, per lithoclass, a list of unit groups (stratigraphy codes of the lab table) and a list of facies
groups; facies without a group get the statistics of the lithoclass (look_up_table_monte_carlo.py priority:
unit group > facies group > lithoclass). Lithoclasses can be merged: the key "zm+zg" pools the samples of zm and zg
at every level, and all look-up rows of both lithoclasses get the pooled statistics.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import paths  # noqa: E402

ROOT = paths.REPO
FN_LAB = paths.LAB_TABLE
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
    "prefer_insitu": False,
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
    df["twin_key"] = twin_key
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
    types = list(o["types"])
    if o["prefer_insitu"] and "disturbed" in types and "insitu_paired" not in types:
        types.append("insitu_paired")
    d = lab[lab["type"].isin(types)].copy()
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
    if o["prefer_insitu"]:
        insitu_pairs = set(d.loc[(d["type"] == "insitu_paired") & ~d["excluded"], "twin_key"].dropna())
        d = d[~((d["type"] == "disturbed") & d["twin_key"].isin(insitu_pairs))]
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


def rows(grouping: dict) -> list[tuple[str, list[str], dict]]:
    """Lithoclass rows of a grouping: (row key, lithoclasses, groups). Keys are lithoclasses or merged
    lithoclasses joined by '+' ("zm+zg"); every lithoclass of LITHOS is in exactly one row (missing ones get a row
    of their own without groups). Sorted by the first lithoclass."""
    seen, out = set(), []
    for key, g in (grouping or {}).items():
        members = [m for m in LITHOS if m in key.split("+") and m not in seen]
        if not members:
            continue
        seen |= set(members)
        out.append(("+".join(members), members, g or {}))
    out += [(l, [l], {}) for l in LITHOS if l not in seen]
    return sorted(out, key=lambda r: LITHOS.index(r[1][0]))


def row_of(grouping: dict, litho: str) -> str:
    return next(k for k, m, _ in rows(grouping) if litho in m)


def unit_members(s: pd.DataFrame, lithos: list[str], strats: list[str]) -> pd.DataFrame:
    """Samples of a unit group (lithostrat script: StratLithoklasse known, facies not required)."""
    return s[~s["excluded"] & s["strat_ok"] & s["litho"].isin(lithos) & s["strat"].isin(strats)]


def facies_members(s: pd.DataFrame, lithos: list[str], facies: list[str]) -> pd.DataFrame:
    u = used(s)
    return u[u["litho"].isin(lithos) & u["facies"].isin(facies)]


def evaluate(grouping: dict, options: dict | None = None) -> dict:
    """Statistics of every group of `grouping` (see presets()) under `options`, with tests.

    Returns {"groups": [...], "litho": {row: stats}, "litho_tests": {...}}; each group has an id
    "<row>|unit|A+B", "<row>|facies|a+b" or "<row>|litho", the lithoclasses of its row, its members and its
    statistics. A row is a lithoclass or merged lithoclasses ("zm+zg")."""
    o = {**DEFAULT_OPTIONS, **(options or {})}
    s = samples(o)
    u = used(s)
    out, lit = [], {}
    rr = rows(grouping)
    for row, lithos, g in rr:
        sub_l = u[u["litho"].isin(lithos)]
        lit[row] = group_stats(sub_l)
        fac_groups = [list(f) for f in g.get("facies", [])]
        rest_l = [f for f in FACIES_ORDER if not any(f in fg for fg in fac_groups)]
        base = {"litho": row, "lithos": lithos}
        for strats in g.get("unit", []):
            st = group_stats(unit_members(s, lithos, strats))
            fac = sorted({FACIES_OF.get(x, "?") for x in strats})
            # the statistics these units fall back to without their own group: their facies group(s), else the
            # lithoclass (tested against the rest of that set)
            fb = sorted({f for x in fac for f in next((fg for fg in fac_groups if x in fg), rest_l)},
                        key=lambda f: FACIES_ORDER.index(f) if f in FACIES_ORDER else 99)
            st.update(base, id=f"{row}|unit|{'+'.join(strats)}", level="unit", members=list(strats),
                      facies=fac, fallback=fb)
            out.append(st)
        in_group = set()
        for fac in fac_groups:
            st = group_stats(facies_members(s, lithos, fac))
            st.update(base, id=f"{row}|facies|{'+'.join(fac)}", level="facies", members=list(fac))
            out.append(st)
            in_group |= set(fac)
        rest = [f for f in FACIES_ORDER if f not in in_group]
        st = dict(lit[row])
        st.update(base, id=f"{row}|litho", level="litho", members=rest,
                  ids_rest=facies_members(s, lithos, rest)["id"].astype(int).tolist(),
                  n_by_litho={l: int((sub_l["litho"] == l).sum()) for l in lithos})
        out.append(st)
    tests = group_tests(out, s, o)
    for gr in out:
        gr.update(tests.get(gr["id"], {}))
    return {"groups": out, "litho": lit, "n_samples": int(len(u)), "options": o,
            "rows": [{"key": k, "lithos": m} for k, m, _ in rr], "litho_tests": litho_tests(u, rr)}


# ---------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------

def _mwu(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def _fdr(p: dict) -> dict:
    """Benjamini-Hochberg adjusted p-values (NaN stays NaN)."""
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


def _kw(vals):
    vals = [v[np.isfinite(v)] for v in vals]
    vals = [v for v in vals if len(v) >= 2]
    return float(stats.kruskal(*vals).pvalue) if len(vals) >= 2 else float("nan")


def group_tests(groups: list[dict], s: pd.DataFrame, o: dict) -> dict:
    """Per group: Mann-Whitney p (F and ECs, FDR over all groups of the level) against the rest it would
    otherwise belong to - a unit group against the other samples of its facies group (or of the facies that fall
    back to the lithoclass), a facies group against the other samples of the lithoclass - and per lithoclass row
    the Kruskal-Wallis p over its facies groups + rest."""
    u = used(s)
    pf, pe, res = {}, {}, {}
    for g in groups:
        if g["level"] == "litho":
            continue
        ids = set(g["ids"])
        base = u[u["litho"].isin(g["lithos"])]
        if g["level"] == "unit":
            base = base[base["facies"].isin(g["fallback"])]
        rest = base[~base["id"].isin(ids)]
        mem = s[s["id"].isin(ids)]
        pf[g["id"]] = _mwu(np.log(mem["F"].to_numpy(float)), np.log(rest["F"].to_numpy(float)))
        pe[g["id"]] = _mwu(np.log(mem["ECs"].to_numpy(float)), np.log(rest["ECs"].to_numpy(float)))
    for level in ("unit", "facies"):
        ids = [g["id"] for g in groups if g["level"] == level]
        af, ae = _fdr({k: pf[k] for k in ids}), _fdr({k: pe[k] for k in ids})
        for k in ids:
            res[k] = {"p_ff": af[k], "p_ecs": ae[k], "p_ff_raw": pf[k], "p_ecs_raw": pe[k]}
    for g in (g for g in groups if g["level"] == "litho"):
        sets = [x for x in groups if x["litho"] == g["litho"] and x["level"] == "facies"]
        parts = [set(x["ids"]) for x in sets] + [set(g["ids_rest"])]
        parts = [p for p in parts if len(p) >= 2]
        res[g["id"]] = {name: _kw([np.log(u.loc[u["id"].isin(p), col].to_numpy(float)) for p in parts])
                        for col, name in (("F", "kw_ff"), ("ECs", "kw_ecs"))}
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


def dunn_fdr(values: list[np.ndarray]) -> np.ndarray:
    """Dunn p-values, Benjamini-Hochberg over all pairs (as scikit-posthocs posthoc_dunn(p_adjust='fdr_bh'),
    used by the statistics scripts). Groups with fewer than 2 values get NaN."""
    k = len(values)
    out = np.full((k, k), np.nan)
    ok = [i for i, v in enumerate(values) if len(v) >= 2]
    if len(ok) < 2:
        return out
    p = dunn([values[i] for i in ok])
    iu = np.triu_indices(len(ok), 1)
    adj = _fdr({t: p[a, b] for t, (a, b) in enumerate(zip(*iu))})
    for t, (a, b) in enumerate(zip(*iu)):
        out[ok[a], ok[b]] = out[ok[b], ok[a]] = adj[t]
    return out


def _vals(u, lithos, col):
    v = np.log(u.loc[u["litho"].isin(lithos), col].to_numpy(float))
    return v[np.isfinite(v)]


def litho_tests(u: pd.DataFrame, rr) -> dict:
    """Kruskal-Wallis and Dunn (FDR) between the single lithoclasses and between the current rows (merged
    lithoclasses pooled), for ln F and ln ECs."""
    out = {"lithos": LITHOS, "n": {l: int((u["litho"] == l).sum()) for l in LITHOS},
           "rows": [k for k, _, _ in rr]}
    for col, nm in (("F", "ff"), ("ECs", "ecs")):
        single = [_vals(u, [l], col) for l in LITHOS]
        out[f"kw_{nm}"] = _kw(single)
        out[f"dunn_{nm}"] = dunn_fdr(single).tolist()
        pooled = [_vals(u, m, col) for _, m, _ in rr]
        out[f"rows_kw_{nm}"] = _kw(pooled)
        out[f"rows_dunn_{nm}"] = dunn_fdr(pooled).tolist()
    return out


def suggest_lithos(u: pd.DataFrame, alpha: float) -> list[list[str]]:
    """Merge neighbouring lithoclasses (in the order v, k, kz, zf, zm, zg) that do not differ: repeatedly the
    neighbouring pair with the largest Dunn p (min over F and ECs, FDR over the neighbouring pairs) while that
    p >= alpha."""
    groups = [[l] for l in LITHOS if (u["litho"] == l).sum() >= 2]
    while len(groups) > 1:
        pf = dunn([_vals(u, g, "F") for g in groups])
        pe = dunn([_vals(u, g, "ECs") for g in groups])
        pairs = range(len(groups) - 1)
        af = _fdr({i: pf[i, i + 1] for i in pairs})
        ae = _fdr({i: pe[i, i + 1] for i in pairs})
        pm = np.array([min(af[i], ae[i]) for i in pairs])
        best = int(np.nanargmax(pm))
        if not pm[best] >= alpha:
            break
        groups = groups[:best] + [groups[best] + groups[best + 1]] + groups[best + 2:]
    return groups


def suggest_facies(ul: pd.DataFrame, alpha: float, min_n: int) -> list[list[str]]:
    """Facies groups of one (merged) lithoclass from Dunn's test: start with every facies with n >= min_n, merge the
    pair with the largest Dunn p (min over F and ECs, FDR within the lithoclass) while that p >= alpha. Facies with
    n < min_n stay with the lithoclass; a single group that holds all facies is the lithoclass itself (no group)."""
    cnt = ul["facies"].value_counts()
    groups = [[f] for f in FACIES_ORDER if cnt.get(f, 0) >= min_n]
    while len(groups) > 1:
        vf = [np.log(ul.loc[ul["facies"].isin(g), "F"].to_numpy(float)) for g in groups]
        ve = [np.log(ul.loc[ul["facies"].isin(g), "ECs"].to_numpy(float)) for g in groups]
        ve = [v[np.isfinite(v)] for v in ve]
        pf = dunn(vf)
        pe = dunn(ve) if all(len(v) >= 2 for v in ve) else np.ones((len(groups),) * 2)
        iu = np.triu_indices(len(groups), 1)
        pfa = _fdr({i: pf[a, b] for i, (a, b) in enumerate(zip(*iu))})
        pea = _fdr({i: pe[a, b] for i, (a, b) in enumerate(zip(*iu))})
        pm = np.array([min(pfa[i], pea[i]) for i in range(len(iu[0]))])
        best = int(np.nanargmax(pm))
        if not pm[best] >= alpha:
            break
        a, b = iu[0][best], iu[1][best]
        groups = [g for i, g in enumerate(groups) if i not in (a, b)] + [sorted(groups[a] + groups[b],
                                                                                key=FACIES_ORDER.index)]
    if len(groups) == 1 and set(groups[0]) >= set(ul["facies"].unique()):
        groups = []
    return sorted(groups, key=lambda g: FACIES_ORDER.index(g[0]))


def unit_candidates(s: pd.DataFrame, u: pd.DataFrame, row: str, lithos: list[str], facies_groups, min_n: int) -> dict:
    """Mann-Whitney p (F, ECs) of every unit with n >= min_n in the row against the rest of the facies group it
    would otherwise get (or of the facies that fall back to the lithoclass): {(row, unit): (p_F, p_ECs)}."""
    ul = u[u["litho"].isin(lithos)]
    us = s[~s["excluded"] & s["strat_ok"] & s["litho"].isin(lithos)]
    rest_l = [f for f in FACIES_ORDER if not any(f in fg for fg in facies_groups)]
    cand = {}
    for strat, n in us["strat"].value_counts().items():
        fac = FACIES_OF.get(strat)
        if n < min_n or fac is None:
            continue
        mem = us[us["strat"] == strat]
        fb = next((fg for fg in facies_groups if fac in fg), rest_l)
        rest = ul[ul["facies"].isin(fb) & ~ul["id"].isin(mem["id"])]
        cand[(row, strat)] = (_mwu(np.log(mem["F"].to_numpy(float)), np.log(rest["F"].to_numpy(float))),
                              _mwu(np.log(mem["ECs"].to_numpy(float)), np.log(rest["ECs"].to_numpy(float))))
    return cand


def select_units(cand: dict, alpha: float) -> dict:
    """{row: [[unit], ...]}: candidates that differ in F or ECs (FDR over all candidates, p < alpha)."""
    af = _fdr({k: v[0] for k, v in cand.items()})
    ae = _fdr({k: v[1] for k, v in cand.items()})
    out = {}
    for (row, strat) in cand:
        if min(af[(row, strat)], ae[(row, strat)]) < alpha:
            out.setdefault(row, []).append([strat])
    return out


def suggest(options: dict | None = None, merge_lithos: bool = True) -> dict:
    """Test-based grouping for the current samples (a starting point, not a decision):

    lithos   (merge_lithos) neighbouring lithoclasses that do not differ are merged, see suggest_lithos.
    facies   per (merged) lithoclass, see suggest_facies.
    units    a unit with n >= min_n in the lithoclass becomes a unit group when it differs from the rest of the
             facies group it would otherwise get (Mann-Whitney, F or ECs, FDR over all candidate units, p < alpha)."""
    o = {**DEFAULT_OPTIONS, **(options or {})}
    s = samples(o)
    u = used(s)
    alpha, min_n = float(o["alpha"]), int(o["min_n"])
    litho_groups = suggest_lithos(u, alpha) if merge_lithos else [[l] for l in LITHOS]
    litho_groups += [[l] for l in LITHOS if not any(l in g for g in litho_groups)]
    out, cand = {}, {}
    for lithos in litho_groups:
        row = "+".join(lithos)
        fg = suggest_facies(u[u["litho"].isin(lithos)], alpha, min_n)
        out[row] = {"unit": [], "facies": fg}
        cand.update(unit_candidates(s, u, row, lithos, fg, min_n))
    for row, units in select_units(cand, alpha).items():
        out[row]["unit"] = units
    return out


def regroup(grouping: dict, options: dict | None, changed: list[str], level: str) -> dict:
    """Re-derive the levels below a change from the tests, for the rows in `changed` only:

    level "litho"   the rows were merged or split: facies groups (suggest_facies) and unit groups of these rows
                    follow from the tests on their (pooled) samples
    level "facies"  the facies groups of these rows were changed by hand: their unit groups are re-tested against
                    the new facies groups

    Unit candidates are FDR-adjusted over all rows (as in suggest), so a row's units do not depend on which rows
    were changed. Other rows keep their groups. Returns {"grouping", "notes"}."""
    if level not in ("litho", "facies"):
        raise ValueError(f"level must be litho or facies, not {level!r}")
    o = {**DEFAULT_OPTIONS, **(options or {})}
    s = samples(o)
    u = used(s)
    alpha, min_n = float(o["alpha"]), int(o["min_n"])
    rr = rows(grouping)
    changed = {k for k, m, _ in rr if k in set(changed) or "+".join(m) in set(changed)}
    out = {k: {"unit": [list(x) for x in g.get("unit", [])], "facies": [list(x) for x in g.get("facies", [])]}
           for k, _, g in rr}
    notes = []
    cand = {}
    for k, lithos, _ in rr:
        if k in changed and level == "litho":
            out[k]["facies"] = suggest_facies(u[u["litho"].isin(lithos)], alpha, min_n)
            fg = " | ".join("+".join(f) for f in out[k]["facies"]) or "none (all facies with the lithoclass)"
            notes.append(f"{k}: facies groups from Dunn: {fg}")
        cand.update(unit_candidates(s, u, k, lithos, out[k]["facies"], min_n))
    sel = select_units(cand, alpha)
    for k in changed:
        before = sorted("+".join(x) for x in out[k]["unit"])
        out[k]["unit"] = sel.get(k, [])
        after = sorted(x[0] for x in out[k]["unit"])
        notes.append(f"{k}: unit groups from Mann-Whitney: {', '.join(after) or 'none'}"
                     + ("" if before == after else f" (were {', '.join(before) or 'none'})"))
    return {"grouping": out, "notes": notes}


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
    lithofacies_for_monte_carlo.csv. {name: {"label", "options", "grouping"}}. A package reads them from
    presets.json (written by bundle.py)."""
    if paths.PRESETS is not None:
        import json
        return json.loads(paths.PRESETS.read_text(encoding="utf-8")) if paths.PRESETS.exists() else {}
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
