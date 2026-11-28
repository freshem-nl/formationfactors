"""Compare two versions of the lab table (tbl20) behind the FF / ECs look-up tables.

Old: 20260304_tbl20_WPchloride_FFdata.xlsx (basis of the published v4 tables)
New: 20261113_tbl20_WPchloride_FFdata.xlsx (basis of v5)

What is compared:
- the rows: added, removed (duplicates) and relabelled samples, and changed F / ECs values of the same sample;
- the samples behind the tables (disturbed, SIP3 + SIP5, with a facies): numbers and F / ECs per lithoclass;
- the measurement checks of write_ff_ecs_lookup_report.py on each table: disturbed against in situ,
  horizontal against vertical plugs, the ECs floor values and SIP5 against SIP3;
- the statistical groups of the v4 method on each table (published v4 against v4 rebuilt on the new table),
  and the groups v5 adds.

The checks of each table are computed in a subprocess (the lab file is a module-level setting of the
report and statistics scripts) and need the outputs of write_ff_ecs_lookup_report.py for both tables
(reports/ff_ecs_lookup_table[_20261113]/insitu_pairs.csv and insitu_vs_disturbed.json).

Outputs: reports/lab_table_comparison/ (lab_comparison.json, csv tables, fig_lab_*.png)
Run from the repository root:  python src/4-analyze/compare_lab_tables.py
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats as st  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/5-visualize"))
from style_colors import FACIES_COLOR, LITHO_COLOR, MARKER_EDGE  # noqa: E402

TABLES = {
    "old": {"lab": ROOT / "data/3-input/lab_results/20260304_tbl20_WPchloride_FFdata.xlsx", "tag": ""},
    "new": {"lab": ROOT / "data/1-external/20261113_tbl20_WPchloride_FFdata.xlsx", "tag": "20261113"},
}
PUBLISHED_DIR = Path(os.environ.get(
    "FRESHEM_LUT_PUBLISHED",
    "C:/Users/delsman/Nextcloud/FreshEM (Projectfolder)/Team4-Chloride/FormatieFactor/ff_ecs_uncertainty/for_monte_carlo"))
NEW_LUT_DIR = ROOT / "data/4-output/ff_ecs_uncertainty_20261113/SIP3_SIP5_combined/for_monte_carlo"
OUT = ROOT / "reports/lab_table_comparison"
FF, ECS = "SIP3_FormationFactor_F_3W_unitless", "SIP3_SurfCond_Sigmas_3W_S/m"
FLOOR = 1.01e-4
KW = dict(keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
LITHO_ORDER = ["v", "k", "kz", "zf", "zm", "zg", "z"]
INK, INK2, GRID = "#191919", "#666666", "#e6e5e0"
OLD_COL, NEW_COL = "#9a9890", "#2a78d6"
SEED = 20261128


def rep_dir(tag):
    return ROOT / ("reports/ff_ecs_lookup_table" + (f"_{tag}" if tag else ""))


# ---------------------------------------------------------------------------------------------
# per table (subprocess): the checks of the report script
# ---------------------------------------------------------------------------------------------

def dump(key):
    import write_ff_ecs_lookup_report as W
    from ff_ecs_groups import LITHO, STRAT
    c = W.sample_counts()
    sm = W.samples_info()
    luts = {r: W.read_lut(W.LUT_DIR / f"look_up_table_ff_ECs_{r}_v4_ln_SIP3_SIP5.csv") for r in ["geotop", "regis"]}
    sip5 = W.sip5_check(sm, luts)
    df = sm["df"]
    lit = []
    for l_ in LITHO_ORDER:
        g = df[df[LITHO] == l_]
        ok = g[~g.floor]
        lit.append({"litho": l_, "n": len(g), "n_floor": int(g.floor.sum()),
                    "F_gm": float(np.exp(np.log(g[FF]).mean())), "F_sd": float(np.log(g[FF]).std()),
                    "ECs_gm": float(np.exp(np.log(g[ECS]).mean())), "ECs_sd": float(np.log(g[ECS]).std()),
                    "ECs_gm_nofloor": float(np.exp(np.log(ok[ECS]).mean())),
                    "ECs_sd_nofloor": float(np.log(ok[ECS]).std())})
    out = {"counts": c, "floor_effect": W.floor_effect(sm), "litho": lit,
           "crosstab": sm["crosstab"], "n_boreholes": sm["n_boreholes"], "n_places": sm["n_places"],
           "n_deep": sm["n_deep"], "top_median": sm["top_median"], "share_sand": sm["share_sand"],
           "sip5": {k: v for k, v in sip5.items()},
           "df": df[["LocSampleDepth_ID", "Boornummer", "Plaats", "SampleTop_m", LITHO, STRAT, "facies", FF, ECS,
                     "sip5", "floor"]].rename(columns={LITHO: "litho", STRAT: "strat"})}
    fn = OUT / f"_dump_{key}.pkl"
    fn.write_bytes(pickle.dumps(out))


def run_dumps():
    for key, t in TABLES.items():
        env = dict(os.environ, FRESHEM_LAB_FILE=str(t["lab"]), FRESHEM_RUN_TAG=t["tag"], FRESHEM_SIP5="1")
        subprocess.run([sys.executable, __file__, "dump", key], env=env, cwd=ROOT, check=True)
    return {k: pickle.loads((OUT / f"_dump_{k}.pkl").read_bytes()) for k in TABLES}


# ---------------------------------------------------------------------------------------------
# rows of the lab table
# ---------------------------------------------------------------------------------------------

def row_changes():
    o, n_ = (pd.read_excel(TABLES[k]["lab"], **KW) for k in ("old", "new"))
    k = "LocSampleDepth_ID"
    for d in (o, n_):
        d["insitu"] = d["Type_name"].str.contains("inSitu")
        d["key"] = d["Boornummer"] + "_" + d["Sample_Nr"].str[2:]
    added = n_[~n_[k].isin(o[k])].copy()
    twins_new = set(n_.loc[~n_.insitu, "key"])
    added["kind"] = np.where(~added.insitu, "disturbed",
                             np.where(added["key"].isin(twins_new), "in situ with twin", "in situ without twin"))
    dup = o[o[k].duplicated(keep=False)]
    od = o.drop_duplicates(k)
    m = od.merge(n_, on=k, suffixes=("_o", "_n"))
    rel = m[m["StratLithoklasse_o"] != m["StratLithoklasse_n"]]
    val = []
    for col, name in [(FF, "F"), (ECS, "ECs")]:
        a, b = m[f"{col}_o"].astype(float), m[f"{col}_n"].astype(float)
        both = a.notna() & b.notna()
        d = ~np.isclose(a[both], b[both], rtol=1e-6)
        val.append({"value": name, "n_both": int(both.sum()), "n_changed": int(d.sum()),
                    "n_filled": int((a.isna() & b.notna()).sum()), "n_emptied": int((a.notna() & b.isna()).sum()),
                    "max_abs_ln_change": float(np.abs(np.log(b[both] / a[both])).max()) if both.any() else 0.0})
    # did the duplicated rows have identical values (then they only doubled the weight of a sample)?
    dsame = dup.groupby(k)[[FF, ECS]].nunique(dropna=False).le(1).all(axis=1)
    a_ = added
    return {
        "rows_old": len(o), "rows_new": len(n_), "added": len(a_),
        "added_types": a_["Type_name"].value_counts().to_dict(),
        "added_kind": a_["kind"].value_counts().to_dict(),
        "added_places": sorted(a_["Plaats"].unique().tolist()),
        "added_boreholes": int(a_["Boornummer"].nunique()),
        "added_boreholes_new": int((~a_["Boornummer"].drop_duplicates().isin(o["Boornummer"])).sum()),
        "added_depth_median": float(a_["SampleTop_m"].median()),
        "added_depth_range": [float(a_["SampleTop_m"].min()), float(a_["SampleTop_m"].max())],
        "added_strat": a_["Stratigrafie"].str.replace("-(MG|WG)", "", regex=True).value_counts().to_dict(),
        "added_litho": a_["LITHOKLASSE_CD"].fillna(a_["StratLithoklasse"].str[-2:]).value_counts().to_dict(),
        "added_disturbed": a_.loc[~a_.insitu, [k, "Type_name", "Plaats", "SampleTop_m", "StratLithoklasse", FF, ECS]]
        .to_dict("records"),
        "removed": int((~o[k].isin(n_[k])).sum()),
        "dup_ids": int(dup[k].nunique()), "dup_rows_extra": int(o[k].duplicated().sum()),
        "dup_identical": int(dsame.sum()), "dup_list": sorted(dup[k].unique().tolist()),
        "dup_types": dup.drop_duplicates(k)["Type_name"].value_counts().to_dict(),
        "relabels": [{"id": r[k], "type": r["Type_name_o"], "old": r["StratLithoklasse_o"],
                      "new": r["StratLithoklasse_n"], "depth": float(r["SampleTop_m_o"])} for _, r in rel.iterrows()],
        "values": val,
    }, o, n_, added


# ---------------------------------------------------------------------------------------------
# statistical groups
# ---------------------------------------------------------------------------------------------

def read_lut(path):
    t = pd.read_csv(path, header=[0, 1])
    t.columns = [c[0] for c in t.columns]
    return t


def group_stats(t):
    k = ["LITHOKLASSE_CD", "groepering_statistiek"]
    s = t[t.statistiek_literatuur.isin(["statistiek", "afgeleid"]) & (t.LITHOKLASSE_CD != "a")]
    cnt = t.groupby(k).size()
    s = s.drop_duplicates(k).set_index(k)
    s["rows"] = [int(cnt.get(i, 0)) for i in s.index]
    return s[["n", "mean_dist_ff", "std_dist_ff", "mean_dist_surfcond", "std_dist_surfcond", "statistiek_literatuur",
              "rows"]]


def groups():
    luts = {}
    for v, d, name in [("v4_pub", PUBLISHED_DIR, "v4"), ("v4_new", NEW_LUT_DIR, "v4"), ("v5", NEW_LUT_DIR, "v5"),
                       ("v5n", NEW_LUT_DIR, "v5_noinsitu")]:
        luts[v] = pd.concat([read_lut(d / f"look_up_table_ff_ECs_{r}_{name}_ln_SIP3_SIP5.csv").assign(model=r)
                             for r in ["geotop", "regis"]], ignore_index=True)
    o, n_ = group_stats(luts["v4_pub"]), group_stats(luts["v4_new"])
    j = o.join(n_, lsuffix="_old", rsuffix="_new", how="outer")
    rows = []
    for (lit, g), r in j.iterrows():
        rows.append({"litho": lit, "group": g, "n_old": r.n_old, "n_new": r.n_new,
                     "F_old": float(np.exp(r.mean_dist_ff_old)), "F_new": float(np.exp(r.mean_dist_ff_new)),
                     "sF_old": float(r.std_dist_ff_old), "sF_new": float(r.std_dist_ff_new),
                     "ECs_old": float(np.exp(r.mean_dist_surfcond_old)),
                     "ECs_new": float(np.exp(r.mean_dist_surfcond_new)),
                     "sE_old": float(r.std_dist_surfcond_old), "sE_new": float(r.std_dist_surfcond_new),
                     "rows": int(r.rows_new) if np.isfinite(r.rows_new) else int(r.rows_old)})
    gt = pd.DataFrame(rows)
    gt["o"] = gt.litho.map({k: i for i, k in enumerate(LITHO_ORDER)})
    gt = gt.sort_values(["o", "group"]).drop(columns="o").reset_index(drop=True)
    gt["dlnF"] = np.log(gt.F_new / gt.F_old)
    gt["dlnECs"] = np.log(gt.ECs_new / gt.ECs_old)
    gt["changed"] = (gt.n_old != gt.n_new) | (gt.dlnF.abs() > 1e-9) | (gt.dlnECs.abs() > 1e-9)
    # assignment of the look-up rows to groups: published v4 against v4 on the new table
    a, b = luts["v4_pub"], luts["v4_new"]
    assign = int((a.groepering_statistiek.fillna("-").values != b.groepering_statistiek.fillna("-").values).sum())
    # what v5 adds on top of v4 (new table)
    s5 = group_stats(luts["v5"])
    add = s5[~s5.index.isin(n_.index)]
    v5_add = [{"litho": i[0], "group": i[1], "n": r.n, "F": float(np.exp(r.mean_dist_ff)), "sF": float(r.std_dist_ff),
               "ECs": float(np.exp(r.mean_dist_surfcond)), "sE": float(r.std_dist_surfcond),
               "source": r.statistiek_literatuur, "rows": int(r.rows),
               "in_v5n": bool(i in group_stats(luts["v5n"]).index)} for i, r in add.iterrows()]
    k5 = ["model", "unit_cd", "LITHOKLASSE_CD"]
    m5 = b.merge(luts["v5"], on=k5, suffixes=("", "_5"))
    m5n = b.merge(luts["v5n"], on=k5, suffixes=("", "_5"))
    v5_rows = {"v5": int((m5.groepering_statistiek.fillna("-") != m5.groepering_statistiek_5.fillna("-")).sum()),
               "v5n": int((m5n.groepering_statistiek.fillna("-") != m5n.groepering_statistiek_5.fillna("-")).sum()),
               "water": int((luts["v5"].unit_cd == "WATER").sum())}
    return gt, {"assignment_changes": assign, "v5_added": v5_add, "v5_rows_changed": v5_rows,
                "rows": {k: len(v) for k, v in luts.items()}}


# ---------------------------------------------------------------------------------------------
# in situ, h/v, floors: both tables
# ---------------------------------------------------------------------------------------------

def boot_median(x, n=4000, rng=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return [np.nan, np.nan]
    b = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def insitu_compare():
    rng = np.random.default_rng(SEED)
    res, pairs = {}, {}
    for key, t in TABLES.items():
        d = rep_dir(t["tag"])
        js = json.loads((d / "insitu_vs_disturbed.json").read_text(encoding="utf8"))
        p = pd.read_csv(d / "insitu_pairs.csv")
        pairs[key] = p
        sand = p.litho.isin(["zf", "zm", "zg", "z"]) & ~p.h
        sel = {"all": p.index == p.index, "vertical": ~p.h, "sand (vertical)": sand,
               "clay": p.litho == "k", "clayey sand": p.litho == "kz", "horizontal": p.h}
        rows = []
        for name, msk in sel.items():
            for col, v in [("lnF_ratio", "F"), ("lnECs_ratio", "ECs")]:
                x = p.loc[msk, col].dropna()
                rows.append({"subset": name, "value": v, "n": len(x),
                             "median": float(x.median()) if len(x) else np.nan,
                             "ci": boot_median(x, rng=rng),
                             "p": float(st.wilcoxon(x).pvalue) if len(x) >= 6 else np.nan})
        res[key] = {"json": js, "subsets": rows}
    old_keys, new_keys = set(pairs["old"].key), set(pairs["new"].key)
    added_pairs = pairs["new"][~pairs["new"].key.isin(old_keys)]
    common = pairs["old"].merge(pairs["new"], on="key", suffixes=("_o", "_n"))
    same = np.isclose(common.lnF_ratio_o, common.lnF_ratio_n, equal_nan=True).all()
    return res, {"added_pairs": added_pairs[["key", "place", "top_m", "strat", "litho", "h", "lnF_ratio",
                                             "lnECs_ratio"]].to_dict("records"),
                 "removed_pairs": sorted(old_keys - new_keys), "common_pairs_unchanged": bool(same)}


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------

def _plain(ax, axis="x"):
    import matplotlib.ticker as mt
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(mt.NullFormatter())


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


KIND_STYLE = {"disturbed": ("#1baf7a", "s"), "in situ with twin": ("#2a78d6", "D"),
              "in situ without twin": ("#eb6834", "o")}


def fig_samples(o, n_, added, path):
    """F and ECs against depth: all rows of the old table in grey, the added rows coloured by kind."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
    for ax, (col, lab) in zip(axes, [(FF, "F [-]"), (ECS, "ECs [S/m]")]):
        x = o[col].astype(float)
        ax.scatter(x, o["SampleTop_m"].clip(lower=0.2), s=12, color=OLD_COL, alpha=0.55, lw=0,
                   label=f"in the old table (n = {int(x.notna().sum())})")
        for kind, (c, m) in KIND_STYLE.items():
            a = added[added.kind == kind]
            if len(a):
                ax.scatter(a[col].astype(float), a["SampleTop_m"].clip(lower=0.2), s=30, color=c, marker=m,
                           edgecolor=MARKER_EDGE, lw=0.4, zorder=3,
                           label=f"added: {kind} (n = {int(a[col].notna().sum())})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(lab, fontsize=9, color=INK)
        _style(ax)
        if col == ECS:
            ax.axvline(1e-4, color=INK2, lw=0.8, ls=":")
            ax.text(1.1e-4, 0.25, "floor", fontsize=7, color=INK2)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("sample depth below surface [m]", fontsize=9, color=INK)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    for ax, t in zip(axes, ["(a) formation factor", "(b) surface conductivity"]):
        ax.set_title(t, loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_groups(gt, v5_add, path):
    """Median F and ECs per statistical group: published v4 (old table) against v4 on the new table,
    and the groups v5 adds."""
    g = gt.copy()
    add = pd.DataFrame(v5_add)
    if len(add):
        lit = add.groupby("group", sort=False)["litho"].apply(lambda x: "/".join(x))
        add = add.drop_duplicates("group").assign(litho=lambda t: t.group.map(lit))
        add["group"] = add.group + " (" + add.litho + ")"
    labels = list(g.group) + list(add.group)
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.24 * len(labels) + 1.4), sharey=True)
    for ax, (vo, vn, s5, lab) in zip(axes, [("F_old", "F_new", "F", "median F [-]"),
                                           ("ECs_old", "ECs_new", "ECs", "median ECs [S/m]")]):
        yy = y[:len(g)]
        for yi, a, b, ch in zip(yy, g[vo], g[vn], g.changed):
            ax.plot([a, b], [yi, yi], color=NEW_COL if ch else OLD_COL, lw=1.2)
        ax.scatter(g[vo], yy, s=22, color=OLD_COL, zorder=3, label="v4 published (old table)")
        ax.scatter(g[vn], yy, s=22, color=NEW_COL, zorder=3, edgecolor="white", lw=0.4,
                   label="v4 method, new table")
        if len(add):
            ya = y[len(g):]
            cols = ["#eb6834" if r.in_v5n else "#7a3fb0" for r in add.itertuples()]
            ax.scatter(add[s5], ya, s=26, color=cols, marker="D", zorder=3, edgecolor="white", lw=0.4)
        ax.set_xscale("log")
        if s5 == "F":
            ax.set_xticks([2, 3, 4, 5, 6, 8, 10])
            _plain(ax)
        ax.set_xlabel(lab, fontsize=9, color=INK)
        _style(ax)
    if len(add):
        axes[0].axhline(y[len(g)] + 0.5, color=INK2, lw=0.6, ls="--")
        axes[0].scatter([], [], s=26, color="#eb6834", marker="D", label="added in v5 and v5n")
        axes[0].scatter([], [], s=26, color="#7a3fb0", marker="D", label="added in v5 only (in situ)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.08 * 14 / len(labels)),
                   ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_insitu(ins, path):
    """Median ln(in situ / disturbed) with a bootstrap 95 % interval, old and new table."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    subsets = [r["subset"] for r in ins["old"]["subsets"] if r["value"] == "F"]
    y = np.arange(len(subsets))[::-1]
    for ax, v in zip(axes, ["F", "ECs"]):
        for k, (key, c, dy) in enumerate([("old", OLD_COL, 0.15), ("new", NEW_COL, -0.15)]):
            rs = {r["subset"]: r for r in ins[key]["subsets"] if r["value"] == v}
            for yi, s in zip(y, subsets):
                r = rs[s]
                if r["n"] == 0:
                    continue
                m = r["median"]
                lo, hi = r["ci"] if np.isfinite(r["ci"][0]) else (m, m)
                ax.plot([lo, hi], [yi + dy] * 2, color=c, lw=1.6)
                ax.scatter([m], [yi + dy], s=24, color=c, zorder=3, edgecolor="white", lw=0.4,
                           label=f"{'20260304' if key == 'old' else '20261113'} table" if yi == y[0] else None)
                ax.text(hi if np.isfinite(hi) else m, yi + dy, f"  n={r['n']}", fontsize=6.5, va="center", color=INK2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel(f"{v} in situ / disturbed − 1 [%] (median, bootstrap 95 %)", fontsize=8.5, color=INK)
        tk = [-50, -25, 0, 25, 50, 100, 200]
        ax.set_xticks(np.log1p(np.array(tk) / 100))
        ax.set_xticklabels([f"{t:+d}" if t else "0" for t in tk])
        _style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(subsets, fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="upper right", ncol=2)
    axes[0].set_title("(a) formation factor", loc="left", fontsize=9.5, color=INK)
    axes[1].set_title("(b) surface conductivity", loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_litho(d, path):
    """F and ECs per lithoclass of the table samples, old against new."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    for ax, (k, s, lab) in zip(axes, [("F_gm", "F_sd", "F [-]"), ("ECs_gm", "ECs_sd", "ECs [S/m]")]):
        for key, c, dx in [("old", OLD_COL, -0.15), ("new", NEW_COL, 0.15)]:
            t = pd.DataFrame(d[key]["litho"])
            x = np.arange(len(t)) + dx
            lo, hi = t[k] * np.exp(-t[s]), t[k] * np.exp(t[s])
            ax.errorbar(x, t[k], yerr=[t[k] - lo, hi - t[k]], fmt="o", color=c, ms=5, lw=1.2, capsize=0,
                        label=f"{'20260304' if key == 'old' else '20261113'}")
        ax.set_xticks(np.arange(len(t)))
        ax.set_xticklabels([f"{l_}\n{a}→{b}" for l_, a, b in zip(t.litho, pd.DataFrame(d["old"]["litho"]).n,
                                                                   pd.DataFrame(d["new"]["litho"]).n)], fontsize=7.5)
        ax.set_yscale("log")
        if k == "F_gm":
            ax.set_yticks([1.5, 2, 3, 4, 6, 8])
            _plain(ax, "y")
        ax.set_ylabel(lab, fontsize=9, color=INK)
        _style(ax)
    axes[0].legend(fontsize=7.5, frameon=False)
    axes[0].set_title("(a) formation factor: geometric mean ± 1 σ (ln)", loc="left", fontsize=9, color=INK)
    axes[1].set_title("(b) surface conductivity (floors included)", loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------

def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.DataFrame):
        return x.to_dict()
    return x


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    d = run_dumps()
    rc, o, n_, added = row_changes()
    gt, ginfo = groups()
    ins, pinfo = insitu_compare()
    gt.to_csv(OUT / "groups_old_new.csv", index=False)
    added.drop(columns=["key"]).to_csv(OUT / "added_rows.csv", index=False)
    fig_samples(o, n_, added, OUT / "fig_lab_samples.png")
    fig_litho(d, OUT / "fig_lab_litho.png")
    fig_groups(gt, ginfo["v5_added"], OUT / "fig_lab_groups.png")
    fig_insitu(ins, OUT / "fig_lab_insitu.png")
    summ = {"tables": {k: v["lab"].name for k, v in TABLES.items()}, "rows": rc, "groups_info": ginfo,
            "groups": gt.to_dict("records"), "insitu": ins, "pairs": pinfo,
            "per_table": {k: {kk: (vv.to_dict() if isinstance(vv, pd.DataFrame) else vv)
                              for kk, vv in v.items() if kk != "df"} for k, v in d.items()}}
    (OUT / "lab_comparison.json").write_text(json.dumps(_clean(summ), indent=1, default=str), encoding="utf8")
    for k in TABLES:
        (OUT / f"_dump_{k}.pkl").unlink()
    print(f"written {OUT}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        dump(sys.argv[2])
    else:
        main()
