"""Write the technical report on the FF / ECs look-up tables for the Monte Carlo (Word, optional PDF).

Reads the regenerated SIP3+SIP5 look-up tables (look_up_table_monte_carlo.py with SIP5 = True), the lab
data (via ff_ecs_groups.py) and the side-avenue results (shells, gravel, Boom Clay; computed once and
cached in reports/ff_ecs_lookup_table/side_avenues.json). Requires python-docx; the PDF export
(--pdf) uses Microsoft Word through pywin32 and also updates the table of contents.

Run from the repository root:
    python src/5-visualize/write_ff_ecs_lookup_report.py [--pdf] [--recompute-side]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats as st  # noqa: E402
from scipy.integrate import quad  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_report import ACCENT, Report, add_field, fmt, n  # noqa: E402
from ff_ecs_groups import ECS_COL, FF_COL, FN_LAB, LITHO, load_samples  # noqa: E402
import plot_ff_ecs_groups  # noqa: E402

from docx.shared import Pt  # noqa: E402

# run settings (see look_up_table_monte_carlo.py): FRESHEM_LAB_FILE, FRESHEM_RUN_TAG; FRESHEM_LAB_FULL = tbl05 file
RUN_TAG = os.environ.get("FRESHEM_RUN_TAG", "")
_SFX = f"_{RUN_TAG}" if RUN_TAG else ""
REP = ROOT / f"reports/ff_ecs_lookup_table{_SFX}"
OUT = REP / f"ff_ecs_lookup_table_report{_SFX}.docx"
OUT_ROOT = ROOT / f"data/4-output/ff_ecs_uncertainty{_SFX}"
LUT_DIR = OUT_ROOT / "SIP3_SIP5_combined/for_monte_carlo"
LUT_DIR_SIP3 = OUT_ROOT / "for_monte_carlo"
PUBLISHED_DIR = Path(os.environ.get(
    "FRESHEM_LUT_PUBLISHED",
    "C:/Users/delsman/Nextcloud/FreshEM (Projectfolder)/Team4-Chloride/FormatieFactor/ff_ecs_uncertainty/for_monte_carlo"))
FN_LAB_FULL = Path(os.environ.get("FRESHEM_LAB_FULL",
                                  ROOT / "data/3-input/lab_results/20260126_tbl05_Measurementdata_Full.xlsx"))
FN_LAB_PREVIOUS = ROOT / "data/3-input/lab_results/20260304_tbl20_WPchloride_FFdata.xlsx"  # basis of the v4 tables
BOOM_MC = Path(os.environ.get(
    "FRESHEM_BOOM_MC",
    "C:/Users/delsman/Nextcloud/FreshEM (Projectfolder)/Team4-Chloride/Results_Monte_Carlo/ZLZ-C3_28-08-26"))
BOOM_CACHE = ROOT / "data/4-output/boomseklei/rubo_regis_xy.parquet"

LITHO_ORDER = ["v", "k", "kz", "zf", "zm", "zg", "g", "sch", "a"]
LEVEL_COLOR = {"stratigraphy": "#257de0", "facies": "#f47230", "lithoclass": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e5e0"
STRAT_KEYS = ("NIHO", "NIBA", "EC]", "WA]", "NAWA", "BX+")


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------

def read_lut(path):
    t = pd.read_csv(path, header=[0, 1])
    t.columns = [c[0] for c in t.columns]
    return t


def level(row):
    if row.statistiek_literatuur == "literatuur":
        return "literature"
    if row.LITHOKLASSE_CD == "a":
        return "proxy"
    g = str(row.groepering_statistiek)
    if any(k in g for k in STRAT_KEYS):
        return "stratigraphy"
    return "facies" if "[" in g else "lithoclass"


def group_table(luts):
    a = pd.concat(luts.values(), ignore_index=True)
    a["g"] = a.groepering_statistiek.fillna("(literature)")
    a.loc[a.LITHOKLASSE_CD == "a", "g"] = "proxy = " + a.loc[a.LITHOKLASSE_CD == "a", "groepering_statistiek"]
    u = a.drop_duplicates(["LITHOKLASSE_CD", "g"]).copy()
    u["level"] = [level(r) for r in u.itertuples()]
    for reg, t in luts.items():
        t = t.assign(g=t.groepering_statistiek.fillna("(literature)"))
        t.loc[t.LITHOKLASSE_CD == "a", "g"] = "proxy = " + t.loc[t.LITHOKLASSE_CD == "a", "groepering_statistiek"]
        cnt = t.groupby(["LITHOKLASSE_CD", "g"]).size()
        u[f"rows_{reg}"] = [int(cnt.get((r.LITHOKLASSE_CD, r.g), 0)) for r in u.itertuples()]
    u["o"] = u.LITHOKLASSE_CD.map({k: i for i, k in enumerate(LITHO_ORDER)})
    lev_o = {"stratigraphy": 0, "facies": 1, "lithoclass": 2, "literature": 3, "proxy": 4}
    u["lo"] = u.level.map(lev_o)
    return u.sort_values(["o", "lo", "g"]).reset_index(drop=True)


def compare_published(luts):
    """Cell-by-cell comparison with the published v4 tables, if reachable."""
    out = {}
    for reg, new in luts.items():
        fn = PUBLISHED_DIR / f"look_up_table_ff_ECs_{reg}_v4_ln_SIP3_SIP5.csv"
        if not fn.exists():
            return None
        old = read_lut(fn)
        diff = {}
        for c in new.columns:
            a, b = old[c], new[c]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                d = ~(np.isclose(a, b, rtol=0, atol=1e-12) | (a.isna() & b.isna()))
            else:
                d = ~((a.astype(str) == b.astype(str)) | (a.isna() & b.isna()))
            if d.any():
                diff[c] = {"cells": int(d.sum()), "litho": sorted(new.loc[d, "LITHOKLASSE_CD"].unique().tolist()),
                           "old": sorted(old.loc[d, c].astype(str).unique().tolist()),
                           "new": sorted(new.loc[d, c].astype(str).unique().tolist())}
        out[reg] = {"rows": len(new), "diff": diff}
    return out


def sample_counts():
    raw = pd.read_excel(FN_LAB, keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    dist = raw[raw.Type_name == "FF_Disturbed"]
    c = {"rows": len(raw), "disturbed": len(dist),
         "sip5_fill": int((dist[ECS_COL].isna() & (dist["FF_SIP5"] == "Yes")).sum())}
    from ff_ecs_groups import FACIES_OF, STRAT
    for key, sip5 in [("sip3", False), ("sip35", True)]:
        df = load_samples(sip5)
        fac = df[STRAT].map(FACIES_OF).notna()
        c[key] = {"n": len(df), "n_facies": int(fac.sum()),
                  "litho": df[LITHO].value_counts().to_dict()}
        if sip5:
            c["floor"] = int((df[ECS_COL] <= 1.01e-4).sum())
            c["floor_litho"] = df.loc[df[ECS_COL] <= 1.01e-4, LITHO].value_counts().to_dict()
            sch = df.loc[df[LITHO] == "sch"]
            c["sch"] = {"F": float(sch[FF_COL].iloc[0]), "ECs": float(sch[ECS_COL].iloc[0])} if len(sch) else None
    return c


# --- side avenues ------------------------------------------------------------------------------

def d_n(nn):
    """Expected range of nn draws from N(0, 1)."""
    f = lambda z: z * nn * st.norm.pdf(z) * st.norm.cdf(z) ** (nn - 1)  # noqa: E731
    return 2 * quad(f, -np.inf, np.inf, epsabs=1e-10, epsrel=1e-10)[0]


def side_shells_gravel(rng, N=1_000_000):
    """New method of mc_propagation_shellsgravel.py: measured sand m, porosity range -> F = phi^-m."""
    df = pd.read_excel(FN_LAB_FULL, keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    df = df[df.Type_name == "FF_Disturbed"].copy()
    m5 = df[ECS_COL].isna() & (df["FF_SIP5"] == "Yes")
    df.loc[m5, [ECS_COL, FF_COL]] = df.loc[m5, ["SIP5_SurfCond_Sigmas_S/m", "SIP5_FormationFactor_F5_unitless"]].values
    df = df[df[FF_COL].notna() & df[ECS_COL].notna() & df[LITHO].notna() & df["Stratigrafie"].notna()
            & (df["Stratigrafie"] != "AAOM")]
    m = df.loc[df[LITHO].isin(["zf", "zm", "zg"]), "CementationExponent_m_unitless"].dropna()
    s, _, sc = st.lognorm.fit(m, floc=0)
    mdist = st.lognorm(s=s, scale=sc)
    out = {"m": {"n": int(len(m)), "median": float(m.median()), "min": float(m.min()), "max": float(m.max()),
                 "mu_ln": float(np.log(sc)), "sigma_ln": float(s)}}
    for lit, (lo, hi), nn in [("shells", (0.36, 0.502), 14), ("gravel", (0.245, 0.346), 16)]:
        mu, sg = 0.5 * (np.log(lo) + np.log(hi)), (np.log(hi) - np.log(lo)) / d_n(nn)
        F = st.lognorm(s=sg, scale=np.exp(mu)).rvs(N, random_state=rng) ** -mdist.rvs(N, random_state=rng)
        fs, _, fsc = st.lognorm.fit(F, floc=0)
        out[lit] = {"poros_range": [lo, hi], "poros_n": nn, "poros_median": float(np.exp(mu)),
                    "poros_sigma_ln": float(sg), "F_median": float(fsc), "F_mu_ln": float(np.log(fsc)),
                    "F_sigma_ln": float(fs), "F_p5": float(np.percentile(F, 5)), "F_p95": float(np.percentile(F, 95))}
    return out


def side_boom_clay(rng, N=1_000_000):
    """boomseklei.py with the z-rounding fix: F from HEM resistivity of REGIS NMRUBOk1 in Zeeland Zuid C3."""
    import geopandas as gpd
    res = gpd.read_parquet(BOOM_MC / "ZLZ-C3-3D-sharp_nmc500_hem_sharp_rho_mean.parquet")
    res["z"] = res["z"].round(1)
    rubo = gpd.read_parquet(BOOM_CACHE)
    mg = pd.merge(rubo.reset_index().set_index(["x", "y", "z"]), res.set_index(["x", "y", "z"]),
                  left_index=True, right_index=True)
    r = mg["sharp_rho_mean"]
    fact = 1.39
    ecw11 = (16 + .45) / .36 / fact
    p50c = 10 / r.median()
    zl, zu = st.norm.ppf(.05), st.norm.ppf(.95)
    sig = (np.log(.05) - np.log(.01)) / (zu - zl)
    mu = np.log(.01) - zl * sig
    rd = st.lognorm(*st.lognorm.fit(r))
    Fd = ecw11 / (10 / rd.rvs(N, random_state=rng)
                  - 10 * st.lognorm(s=sig, scale=np.exp(mu)).rvs(N, random_state=rng) / fact)
    keep = (Fd > 0) & (Fd < 50)
    Fd = Fd[keep]
    fs, _, fsc = st.lognorm.fit(Fd, floc=0)
    return {"n_voxels": int(len(r)), "rho_median": float(r.median()), "ecw11": float(ecw11),
            "F_app": float(ecw11 / p50c), "F_int": float(ecw11 / (p50c - 10 * 0.025 / fact)),
            "ECs_mu_ln": float(mu), "ECs_sigma_ln": float(sig), "keep": float(keep.mean()),
            "F_median": float(np.median(Fd)), "F_p5": float(np.percentile(Fd, 5)),
            "F_p95": float(np.percentile(Fd, 95)), "F_mu_ln": float(np.log(fsc)), "F_sigma_ln": float(fs)}


def data_changes():
    """What changed between the lab table of the v4 tables and the one of this run (None if the same)."""
    if Path(FN_LAB).resolve() == FN_LAB_PREVIOUS.resolve():
        return None
    kw = dict(keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    o, n_ = pd.read_excel(FN_LAB_PREVIOUS, **kw), pd.read_excel(FN_LAB, **kw)
    k = "LocSampleDepth_ID"
    new = n_[~n_[k].isin(o[k])]
    dup = o[o[k].duplicated(keep=False)]
    m = o.drop_duplicates(k).merge(n_, on=k, suffixes=("_o", "_n"))
    rel = m[(m["StratLithoklasse_o"] != m["StratLithoklasse_n"])]
    return {"prev": FN_LAB_PREVIOUS.name, "rows_prev": len(o), "rows_new": len(n_),
            "added": int(len(new)), "added_types": new["Type_name"].value_counts().to_dict(),
            "added_boreholes": int(new["Boornummer"].nunique()),
            "added_places": sorted(new["Plaats"].unique().tolist()),
            "added_boreholes_new": int((~new["Boornummer"].isin(o["Boornummer"])).groupby(new["Boornummer"]).first().sum()),
            "removed": int((~o[k].isin(n_[k])).sum()),
            "dup_ids": int(dup[k].nunique()), "dup_rows_extra": int(o[k].duplicated().sum()),
            "relabels": [(r[k], r["StratLithoklasse_o"], r["StratLithoklasse_n"]) for _, r in rel.iterrows()]}


def compare_groups(luts):
    """Statistical groups of this run against the published v4 SIP3 + SIP5 tables."""
    try:
        pub = pd.concat([read_lut(PUBLISHED_DIR / f"look_up_table_ff_ECs_{r}_v4_ln_SIP3_SIP5.csv")
                         for r in ["geotop", "regis"]])
    except FileNotFoundError:
        return None
    new = pd.concat(luts.values())
    k = ["LITHOKLASSE_CD", "groepering_statistiek"]
    cols = ["n", "mean_dist_ff", "mean_dist_surfcond"]
    sel = lambda t: t[t.statistiek_literatuur == "statistiek"].drop_duplicates(k).set_index(k)[cols]  # noqa: E731
    j = sel(pub).join(sel(new), lsuffix="_old", rsuffix="_new", how="outer")
    j = j[j.index.get_level_values(0) != "a"]
    changed = j[(j.n_old != j.n_new) | ~np.isclose(j.mean_dist_ff_old, j.mean_dist_ff_new)
                | ~np.isclose(j.mean_dist_surfcond_old, j.mean_dist_surfcond_new)]
    rows = [{"litho": i[0], "group": i[1], "n_old": r.n_old, "n_new": r.n_new,
             "F_old": float(np.exp(r.mean_dist_ff_old)), "F_new": float(np.exp(r.mean_dist_ff_new)),
             "ECs_old": float(np.exp(r.mean_dist_surfcond_old)), "ECs_new": float(np.exp(r.mean_dist_surfcond_new))}
            for i, r in changed.iterrows()]
    assign = (pub.groepering_statistiek.fillna("-").values != new.groepering_statistiek.fillna("-").values).sum()
    return {"n_groups": int(len(j)), "changed": rows, "assignment_changes": int(assign)}


def floor_effect(sm):
    """Lithoclass ECs statistics with the floor values included and treated as missing."""
    df_ = sm["df"]
    fl_ = df_[ECS_COL] <= 1.01e-4
    rows = []
    for lit in [l for l in ["v", "k", "kz", "zf", "zm", "zg", "z"] if fl_[df_[LITHO] == l].any()]:
        g = df_[df_[LITHO] == lit]
        a_, b_ = np.log(g[ECS_COL]), np.log(g.loc[~fl_[g.index], ECS_COL])
        rows.append({"litho": lit, "n_floor": int(fl_[g.index].sum()), "n": len(g), "gm_all": float(np.exp(a_.mean())),
                     "gm_without": float(np.exp(b_.mean())), "sd_all": float(a_.std()), "sd_without": float(b_.std())})
    return rows


def samples_info():
    """The SIP3 + SIP5 samples with facies (basis of the tables), with SIP5 and floor flags."""
    from ff_ecs_groups import FACIES_OF, STRAT
    raw = pd.read_excel(FN_LAB, keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    sip5_idx = raw.index[raw[ECS_COL].isna() & (raw["FF_SIP5"] == "Yes")]
    df = load_samples(True)
    df["facies"] = df[STRAT].map(FACIES_OF)
    unmapped = df.loc[df["facies"].isna(), STRAT].value_counts().to_dict()
    df = df.dropna(subset=["facies"]).copy()
    df["sip5"] = df.index.isin(sip5_idx)
    df["floor"] = df[ECS_COL] <= 1.01e-4
    sand = df[LITHO].isin(["zf", "zm", "zg", "z"])
    return {"df": df, "n_boreholes": int(df["Boornummer"].nunique()), "n_places": int(df["Plaats"].nunique()),
            "top_min": float(df["SampleTop_m"].min()), "top_max": float(df["SampleTop_m"].max()),
            "top_median": float(df["SampleTop_m"].median()), "share_sand": float(sand.mean()),
            "bh_max_median": float(df.groupby("Boornummer")["SampleTop_m"].max().median()),
            "n_deep": int((df.groupby("Boornummer")["SampleTop_m"].max() > 20).sum()),
            "crosstab": pd.crosstab(df[LITHO], df["facies"]), "unmapped": unmapped,
            "sip5_strat": df.loc[df.sip5, STRAT].value_counts().to_dict()}


def sip5_check(sm, luts35):
    """SIP5 against SIP3 ECs in the same lithoclass and facies, and the effect on the table groups."""
    df = sm["df"]
    cells = []
    for (lit, fac), g in df.groupby([LITHO, "facies"]):
        a, b = g[~g.sip5], g[g.sip5]
        if len(a) >= 3 and len(b) >= 3:
            cells.append({"litho": lit, "facies": fac, "n3": len(a), "n5": len(b),
                          "ecs3": float(np.exp(np.log(a[ECS_COL]).mean())),
                          "ecs5": float(np.exp(np.log(b[ECS_COL]).mean()))})
    ratios = [c_["ecs5"] / c_["ecs3"] for c_ in cells]
    k = ["LITHOKLASSE_CD", "groepering_statistiek"]
    d3 = LUT_DIR_SIP3 if (LUT_DIR_SIP3 / "look_up_table_ff_ECs_geotop_v4_ln_SIP3.csv").exists() else PUBLISHED_DIR
    t3 = pd.concat([read_lut(d3 / f"look_up_table_ff_ECs_{r}_v4_ln_SIP3.csv") for r in ["geotop", "regis"]])
    t35 = pd.concat(luts35.values())
    u3 = t3[t3.statistiek_literatuur == "statistiek"].drop_duplicates(k).set_index(k)
    u35 = t35[t35.statistiek_literatuur == "statistiek"].drop_duplicates(k).set_index(k)
    j = u3.join(u35, lsuffix="3", rsuffix="35", how="inner")
    j = j[j.index.get_level_values(0) != "a"]
    j["x"] = np.exp(j.mean_dist_surfcond35 - j.mean_dist_surfcond3)
    groups = [{"group": idx[1], "n3": int(r.n3), "n35": int(r.n35), "F3": float(np.exp(r.mean_dist_ff3)),
               "F35": float(np.exp(r.mean_dist_ff35)), "ECs3": float(np.exp(r.mean_dist_surfcond3)),
               "ECs35": float(np.exp(r.mean_dist_surfcond35))}
              for idx, r in j.sort_values("x", ascending=False).head(6).iterrows()]
    km3, km35 = (u3.loc[("k", "k-[marien]")], u35.loc[("k", "k-[marien]")])

    def cl(F, ecs, ecb, fact=1.39):
        ecw = F * (ecb - 10 * ecs / fact)
        return max(0.0, 0.36 * ecw * fact - 0.45) if ecw > 0 else 0.0
    p3 = (float(np.exp(km3.mean_dist_ff)), float(np.exp(km3.mean_dist_surfcond)))
    p35 = (float(np.exp(km35.mean_dist_ff)), float(np.exp(km35.mean_dist_surfcond)))
    example = [{"ecb": e, "cl3": f"{cl(*p3, e):.1f}", "cl35": f"{cl(*p35, e):.1f}", "cl3_v": cl(*p3, e),
                "cl35_v": cl(*p35, e)} for e in [1, 1.5, 2, 3, 4, 6]]
    return {"cells": cells, "ratio_min": min(ratios), "ratio_max": max(ratios), "groups": groups,
            "example": example, "fresh_up_to": 10 * p35[1] / 1.39 + 0.45 / (0.36 * 1.39 * p35[0]),
            "n_boreholes": int(df.loc[df.sip5, "Boornummer"].nunique())}


def run_insitu():
    """Run the disturbed-versus-in-situ analysis (src/4-analyze) and return its summary."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("analyze_insitu_vs_disturbed",
                                                  ROOT / "src/4-analyze/analyze_insitu_vs_disturbed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
    return json.loads((REP / "insitu_vs_disturbed.json").read_text())


def side_avenues(recompute=False):
    fn = REP / "side_avenues.json"
    if fn.exists() and not recompute:
        return json.loads(fn.read_text())
    rng = np.random.default_rng(20261127)
    out = side_shells_gravel(rng)
    out["boom"] = side_boom_clay(rng)
    fn.write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------

def _style(ax):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK2, length=0)
    ax.xaxis.label.set_color(INK2)


from style_colors import LITHO_COLOR, MARKER_EDGE  # noqa: E402


def fig_samples(sm, path):
    """F against ECs of the samples, coloured by lithoclass (a) and facies (b)."""
    df = sm["df"]
    fac_color = plot_ff_ecs_groups.FACIES_COLOR
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True, constrained_layout=True)
    for ax, col, colors, title in [(axes[0], LITHO, LITHO_COLOR, "a  by lithoclass"),
                                   (axes[1], "facies", fac_color, "b  by facies")]:
        order = [k for k in colors if k in set(df[col])]
        for k in order:
            g = df[df[col] == k]
            for sip5, mk in [(False, "o"), (True, "^")]:
                gg = g[(g.sip5 == sip5) & ~g.floor]
                ax.scatter(gg[FF_COL], gg[ECS_COL], s=18 if mk == "o" else 22, marker=mk, c=colors[k],
                           edgecolors=MARKER_EDGE, linewidths=0.4, zorder=3, label=k if not sip5 else None)
                gf = g[(g.sip5 == sip5) & g.floor]
                ax.scatter(gf[FF_COL], gf[ECS_COL], s=18 if mk == "o" else 22, marker=mk, facecolors=colors[k],
                           edgecolors=MARKER_EDGE, linewidths=0.4, alpha=0.45, zorder=3)
        ax.axhline(1e-4, color=GRID, lw=0.8, zorder=1)
        ax.text(14.5, 1.15e-4, "ECs floor", fontsize=7, color=INK2, ha="right", va="bottom")
        ax.set(xscale="log", yscale="log", xlim=(1, 15), ylim=(5e-5, 1.5))
        ticks = [1, 2, 3, 5, 10]
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("formation factor F [-]", fontsize=8.5)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK2)
        ax.xaxis.label.set_color(INK2)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=8,
                  handletextpad=0.1, columnspacing=0.7, markerscale=1.1)
    axes[0].set_ylabel("surface conductivity ECs [S/m]", fontsize=8.5, color=INK2)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def fig_distributions(gt, path):
    """Dot (median) and whisker (5-95%) of F and ECs per statistical group."""
    g = gt[gt.level.isin(LEVEL_COLOR)].reset_index(drop=True)
    y = np.arange(len(g))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 6.2), sharey=True, constrained_layout=True)
    z = 1.645
    for ax, mu_c, sd_c, lab, xl in [
            (axes[0], "mean_dist_ff", "std_dist_ff", "formation factor F [-]", (1, 20)),
            (axes[1], "mean_dist_surfcond", "std_dist_surfcond", "surface conductivity ECs [S/m]", (1e-5, 3))]:
        for yi, r in zip(y, g.itertuples()):
            mu, sd = getattr(r, mu_c), getattr(r, sd_c)
            c = LEVEL_COLOR[r.level]
            ax.plot([np.exp(mu - z * sd), np.exp(mu + z * sd)], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(np.exp(mu), yi, "o", ms=6, mfc=c, mec="white", mew=1.5, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(*xl)
        ax.set_xlabel(lab, fontsize=9)
        _style(ax)
    # lithoclass separators
    for yi, (prev, cur) in zip(y[1:], zip(g.LITHOKLASSE_CD[:-1], g.LITHOKLASSE_CD[1:])):
        if prev != cur:
            for ax in axes:
                ax.axhline(yi + 0.5, color=GRID, lw=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r.g}  (n = {int(r.n)})" for r in g.itertuples()], fontsize=8, color=INK)
    handles = [plt.Line2D([], [], color=c, marker="o", mec="white", lw=2, ms=6, label=k)
               for k, c in LEVEL_COLOR.items()]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=8.5,
               title="statistic level (dot = median, line = 5–95 %)", title_fontsize=8.5)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def fig_side(side, gt, path):
    """Side-avenue F distributions against the value the v4 tables use now."""
    kmar = gt[(gt.g == "k-[marien]")].iloc[0]
    cases = [("Shells (sch)", side["shells"], 5.0, "table 5.0, no spread"),
             ("Gravel (g)", side["gravel"], 6.5, "table 6.5, no spread"),
             ("Boom Clay (NMRUBOk1 × k)", side["boom"], float(np.exp(kmar.mean_dist_ff)),
              f"table k-[marien], median {np.exp(kmar.mean_dist_ff):.1f}")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    x = np.linspace(0.5, 30, 600)
    for ax, (title, s, tab, tlab) in zip(axes, cases):
        pdf = st.lognorm(s=s["F_sigma_ln"], scale=np.exp(s["F_mu_ln"])).pdf(x)
        ax.fill_between(x, pdf, color="#257de0", alpha=0.18, lw=0)
        ax.plot(x, pdf, color="#257de0", lw=2)
        ax.axvline(np.exp(s["F_mu_ln"]), ymax=0.74, color="#257de0", lw=1, ls=":")
        ax.axvline(tab, ymax=0.74, color="#f47230", lw=2)
        ymax = pdf.max()
        ax.text(0.98, 0.97, f"fit median {np.exp(s['F_mu_ln']):.1f}, σ_ln {s['F_sigma_ln']:.2f}\n{tlab}",
                transform=ax.transAxes, color=INK2, fontsize=7, ha="right", va="top", linespacing=1.4)
        ax.set_ylim(0, ymax * 1.45)
        ax.set_xlim(0, 25 if "Boom" in title else 15)
        ax.set_yticks([])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("F [-]", fontsize=8.5)
        _style(ax)
        ax.spines["bottom"].set_color(GRID)
    handles = [plt.Line2D([], [], color="#257de0", lw=2, label="side-avenue distribution (lognormal fit)"),
               plt.Line2D([], [], color="#257de0", lw=1, ls=":", label="its median"),
               plt.Line2D([], [], color="#f47230", lw=2, label="value in the v4 tables")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# document
# ---------------------------------------------------------------------------------------------

def build(c, gt, luts, cmp_, side, samples, insitu, sip5, dv=None, cg=None):
    R = Report()
    s35, s3 = c["sip35"], c["sip3"]
    sg, gr, bo = side["shells"], side["gravel"], side["boom"]
    kmar = gt[gt.g == "k-[marien]"].iloc[0]
    ng, nr = luts["geotop"].unit_cd.nunique(), luts["regis"].unit_cd.nunique()
    iv = insitu
    fr, er = iv["lnF_ratio"], iv["lnECs_ratio"]
    up = iv.get("unpaired_insitu", {"n": 0})
    pct = lambda x: f"{100 * (np.exp(x) - 1):+.0f} %"  # noqa: E731
    fe = floor_effect(samples)
    fe_x = [r["gm_without"] / r["gm_all"] for r in fe]
    fe_sd_all, fe_sd_wo = [r["sd_all"] for r in fe], [r["sd_without"] for r in fe]
    prs = pd.read_csv(REP / "insitu_pairs.csv")
    clay = prs[(prs.litho == "k") & prs.lnF_ratio.notna()]
    clay_h, clay_v = clay[clay.h], clay[~clay.h]
    from datetime import date
    today = date.today().isoformat()

    # --- title ------------------------------------------------------------------------------
    t = R.doc.add_paragraph()
    t.paragraph_format.space_before = Pt(60)
    r = t.add_run("Formation factor and surface conductivity look-up tables for the Monte Carlo")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(22), ACCENT
    R.p("How look_up_table_ff_ECs_{geotop,regis}_v4_ln_SIP3_SIP5.csv were made, the side avenues and "
        "the open issues", size=13)
    R.p("FRESHEM-NL — formation factors — technical note", size=11, italic=True)
    R.p(f"Lab data: {Path(FN_LAB).name}" + (f" (version {RUN_TAG})" if RUN_TAG else ""), size=11, italic=True)
    R.p("")
    R.box("Summary", [
        ["Every combination of stratigraphic unit (GeoTOP or REGIS) and GeoTOP lithoclass gets a "
         "lognormal distribution for the intrinsic formation factor F and the surface conductivity ECs. "
         "hem2chloride samples from these when it converts HEM resistivity to pore-water EC and chloride."],
        [f"The statistics come from {s35['n']} disturbed lab samples (SIP3, with SIP5 filling "
         f"{c['sip5_fill']} gaps), in ln-space. Kruskal–Wallis and Dunn tests decide whether a "
         "lithoclass is split by depositional facies or stratigraphy; each cell gets the most specific "
         "statistic: stratigraphy → facies → lithoclass → literature value or proxy."],
        ([("Reproduced: ", "b"), "the whole chain was rerun from the lab data on 27 November 2026. "
          "The result equals the published v4 tables except for the intended fix of the anthropogenic "
          "rows."] if dv is None else
         [("New lab data: ", "b"), f"this version uses {Path(FN_LAB).name}: {dv['added']} rows more than "
          f"{dv['prev']}, nearly all in-situ samples, {dv['dup_rows_extra']} duplicated rows removed and "
          f"{len(dv['relabels'])} samples relabelled. "
          + (f"Of the {cg['n_groups']} statistical groups, {len(cg['changed'])} change, all slightly, and no "
             "unit is assigned to another group." if cg else "")]),
        [("Side avenues: ", "b"), f"shells (median F {sg['F_median']:.1f}), gravel "
         f"({gr['F_median']:.1f}) and Boom Clay ({bo['F_median']:.1f}, from HEM resistivity) now have "
         "distributions, but the "
         "tables still use fixed values for shells and gravel and the generic marine clay "
         f"(F ≈ {np.exp(kmar.mean_dist_ff):.1f}) for Boom Clay."],
        [("SIP5: ", "b"), "SIP5 ECs is several times SIP3 ECs in the same lithoclass and facies, and doubles "
         "ECs in the marine groups of the SIP3 + SIP5 tables. At low to moderate bulk EC this lowers chloride "
         "in marine clay; check with the lab before relying on it."],
        [("Disturbed versus in situ: ", "b"), f"the tables use disturbed samples. In-situ twins at "
         f"{len(iv['boreholes'])} boreholes show F {pct(fr['sand_not_h']['median'])} in sand and no ECs offset. "
         "No correction is proposed yet; clay may differ by a factor of about two and needs more pairs. "
         "Horizontal and vertical plugs agree."
         + (f" The {up['n']} in-situ samples without a disturbed twin come from deep Pleistocene units "
            f"(median {up['depth_median_insitu']:.0f} m against {up['depth_median_disturbed']:.0f} m) and have a "
            "much higher F; these units are hardly represented in the tables." if up["n"] >= 10 else "")],
        [("ECs floor values: ", "b"), "the 10⁻⁴ S/m values mark a failed ECs measurement, not a very low ECs. "
         f"Treating them as missing raises the lithoclass ECs by {min(fe_x):.1f}–{max(fe_x):.1f} times and "
         "narrows the spreads."],
        [("Fixed: ", "b"), "anthropogenic rows were labelled norm while holding ln-space values, and "
         "deterministic hem2chloride runs used ln F as F. Both are fixed in the code; the published "
         "CSV files still carry the first error."],
    ])
    R.page_break()
    R.p(("Contents", "b"), size=13)
    add_field(R.doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
    R.page_break()

    # --- 1 introduction ---------------------------------------------------------------------
    R.h("1  Introduction")
    R.p("hem2chloride converts the bulk EC of each HEM layer to the EC of the pore water with the "
        "formation factor F and the surface conductivity ECs of the lithology in that layer:")
    R.eq("ECbulk = ECw / F + ECs   →   ECw = F·(ECbulk − ECs)")
    R.p("F and ECs are drawn per stratigraphic unit and lithoclass from two look-up tables, one for "
        f"GeoTOP ({ng} units × 9 lithoclasses = {len(luts['geotop'])} rows) and one for REGIS "
        f"({nr} × 9 = {len(luts['regis'])} rows). This note documents how those tables were made "
        "(Chapters 2–5), including checks of the measurements (Chapter 3), the side "
        "avenues for lithologies without enough samples (Chapter 6), how to rebuild the tables "
        "(Chapter 7) and the issues that matter for the Monte Carlo (Chapter 8).")

    # --- 2 data ---------------------------------------------------------------------------
    R.h("2  Input data and samples")
    R.h("2.1  Sources and selection", 2)
    R.table(["Item", "Source"], [
        ["F, ECs, lithoclass, stratigraphy", str(Path(FN_LAB).as_posix())],
        ["Cementation exponent m, grain size", Path(FN_LAB_FULL).name],
        ["GeoTOP unit → facies", "data/1-external/GeoTOP_formaties_afzettingsmilieus _JanG_final.csv"],
        ["REGIS unit → facies", "data/1-external/regis_formaties_afzettingsmilieus _JanG_final.csv"],
    ], "Input files.", widths=[5.0, 11.4], align="ll")
    R.p("All statistics scripts select the samples in the same way:")
    R.bullets([
        f"keep the disturbed samples (Type_name = FF_Disturbed: {c['disturbed']} of {c['rows']} rows), so "
        "that disturbed and in-situ measurements of one location are not mixed;",
        f"with SIP5 enabled: where the SIP3 ECs is missing and FF_SIP5 = Yes, use the SIP5 F and ECs "
        f"({c['sip5_fill']} samples);",
        "fill a missing lithoclass from the last two characters of StratLithoklasse;",
        "drop rows without F, ECs, lithoclass or stratigraphy, drop the anthropogenic unit AAOM and remove "
        "the -MG/-WG suffixes;",
        "facies statistics only: drop samples whose stratigraphy has no facies.",
    ])
    order = ["zm", "kz", "k", "zg", "zf", "v", "z", "sch"]
    R.table(["", "SIP3 only", "SIP3 + SIP5"], [
        ["Samples after filtering", str(s3["n"]), str(s35["n"])],
        ["… with a facies (basis of the tables)", str(s3["n_facies"]), str(s35["n_facies"])],
        [" / ".join(order), " / ".join(str(s3["litho"].get(k, 0)) for k in order),
         " / ".join(str(s35["litho"].get(k, 0)) for k in order)],
    ], "Number of lab samples.", widths=[6.4, 5.0, 5.0], align="lrr")
    R.table(["Facies", "Stratigraphy codes of the lab samples"], [
        ["marien", "NAWA, NAWO, NAZA, NAWOBE, EE, OO, MS, OOSP, BR, WAWO"],
        ["fluviatiel", "URTY, URVE, AP, BXSI, UR, PZ, EC, ST, WA, KK, KW"],
        ["glaciaal", "DRGI, DRGIGA, PENI, PE, DRUI"],
        ["eolisch", "BX, DN, BXWI, BXKO, NASC"],
        ["organisch", "NIHO, NIBA, NI"],
    ], "Facies of the lab samples (hard-coded in stat_analysis_ff_surfcond_lithofacies.py).",
        widths=[3.0, 13.4], align="ll")
    R.p("The facies of the GeoTOP and REGIS units comes from the two unit → facies tables, not from "
        "this mapping, so both must agree. Units without a facies there are labelled overig and get "
        "the lithoclass statistics.")
    if samples["unmapped"]:
        R.p("Stratigraphy codes of disturbed samples without a facies in this mapping, which therefore drop out "
            "of the statistics: " + ", ".join(f"{k} ({v})" for k, v in samples["unmapped"].items()) + ".")
    if dv is not None:
        R.p((f"Changes compared with {dv['prev']}. ", "b"),
            f"The new table has {dv['rows_new']} rows against {dv['rows_prev']}:")
        R.bullets([
            f"{dv['added']} rows added (" + ", ".join(f"{v} {k}" for k, v in dv["added_types"].items())
            + f") from {dv['added_boreholes']} boreholes ({', '.join(dv['added_places'])});",
            f"{dv['dup_rows_extra']} duplicated rows removed: in the old table {dv['dup_ids']} disturbed sample IDs "
            "occurred twice and were counted twice in the v4 statistics;",
            f"{len(dv['relabels'])} samples relabelled: " + "; ".join(f"{a} {b} → {c_}" for a, b, c_ in dv["relabels"])
            + ".",
        ])

    # --- 2.2 the samples --------------------------------------------------------------------
    sm = samples
    R.h("2.2  The samples", 2)
    R.p(f"The {s35['n_facies']} samples behind the tables come from {sm['n_boreholes']} boreholes at "
        f"{sm['n_places']} places. Most boreholes are shallow: half of them reach no deeper than "
        f"{sm['bh_max_median']:.0f} m, and the median sample depth is {sm['top_median']:.0f} m below the surface. "
        f"{sm['n_deep']} boreholes go deeper than 20 m, the deepest to {sm['top_max']:.0f} m. Sand dominates: {sm['share_sand']:.0%} of the samples are zf, zm, "
        f"zg or unspecified sand. Table {R.tab_no + 1} gives the numbers per lithoclass and facies.")
    fac_cols = ["marien", "fluviatiel", "glaciaal", "eolisch", "organisch"]
    ct = sm["crosstab"]
    rows = []
    for lit in [l for l in ["v", "k", "kz", "zf", "zm", "zg", "z", "sch"] if l in ct.index]:
        rows.append([lit] + [str(int(ct.loc[lit].get(f, 0))) or "0" for f in fac_cols] + [(str(int(ct.loc[lit].sum())), "b")])
    rows.append([("total", "b")] + [(str(int(ct[f].sum())) if f in ct else "0", "b") for f in fac_cols]
                + [(str(int(ct.values.sum())), "b")])
    R.table(["Lithoclass"] + fac_cols + ["total"], rows,
            "Samples per lithoclass and facies (SIP3 + SIP5, basis of the tables).",
            widths=[2.4, 2.2, 2.2, 2.2, 2.2, 2.2, 2.0], align="lrrrrrr")
    fig_samples_no = R.figure(REP / "fig_samples.png",
             "The samples in F–ECs space, coloured by lithoclass (a; GeoTOP colours, unspecified sand z lighter than "
             "zm) and by facies (b). Triangles: SIP5 "
             f"values used where SIP3 is missing. Faded symbols at the bottom: the {c['floor']} samples whose ECs "
             "could not be determined (\"too slow σs_3W\") and are set to the reporting floor of 10⁻⁴ S/m.",
             width=16.2)
    R.bullets([
        f"Peat (v) has the lowest F (median about {np.exp(gt[gt.g == 'v'].iloc[0].mean_dist_ff):.1f}), clay (k) "
        f"follows (about {np.exp(gt[gt.g == 'k'].iloc[0].mean_dist_ff):.1f}); the sands cluster at F ≈ 4–6.",
        "ECs spans almost three orders of magnitude within each lithoclass. Facies sorts it better than "
        "lithoclass: marine samples sit high, eolian and glacial samples low (panel b).",
        f"The ECs floor values ({c['floor']} samples) lie well below the rest. In ln-space they pull the "
        "means down and widen the spreads.",
    ])

    # --- 3 disturbed vs in situ ---------------------------------------------------------------
    R.h("3  Measurement checks")
    R.p("Three checks on the measurements behind the tables: disturbed against in-situ samples (Section 3.1), "
        "the SIP5 values that fill the gaps in SIP3 (Section 3.2) and the ECs floor values (Section 3.3).")
    R.h("3.1  Disturbed versus in-situ samples", 2)
    R.p(f"The tables use only disturbed samples. At {len(iv['boreholes'])} of the {sm['n_boreholes']} "
        f"boreholes ({', '.join(iv['places'])}) the lab also measured {iv['insitu_samples']} in-situ "
        "samples: intact cores, the closest to the sediment as it lies in the ground. Every in-situ sample "
        f"(Fi###) has a disturbed twin from the same interval (Fd###), giving {iv['pairs']} pairs, "
        f"{iv['pairs_F']} with F and {iv['pairs_ECs']} with ECs for both (pairs with an ECs floor value "
        f"left out). {iv['pairs_h']} pairs are horizontal plugs (_h: cut horizontally from the core instead of "
        "vertically); they are reported separately.")
    rows = []

    def row(label, key_f, key_e=None):
        a, b = key_f, key_e if key_e is not None else key_f
        fp = f"{a['p_wilcoxon']:.3f}" if "p_wilcoxon" in a else "–"
        ep = f"{b['p_wilcoxon']:.2f}" if "p_wilcoxon" in b else "–"
        return [label, str(a["n"]), pct(a["median"]) if a["n"] else "–", fp,
                str(b["n"]), pct(b["median"]) if b["n"] else "–", ep]
    rows.append(row(("all pairs", "b"), fr["all"], er["all"]))
    rows.append(row("vertical plugs", fr["not_h"], er["not_h"]))
    rows.append(row("sand, vertical plugs", fr["sand_not_h"], er["sand_not_h"]))
    rows.append(row("horizontal plugs (_h)", fr["h"], er["h"]))
    for lit in ["k", "kz", "zf", "zm", "zg"]:
        rows.append(row(f"lithoclass {lit}", fr["by_litho"].get(lit, {"n": 0}), er["by_litho"].get(lit, {"n": 0})))
    R.table(["Pairs", "n (F)", "F in situ vs disturbed", "p", "n (ECs)", "ECs in situ vs disturbed", "p"], rows,
            "Difference between in-situ and disturbed samples: median of ln(in situ / disturbed), shown as a "
            "percentage, with the p-value of a Wilcoxon signed-rank test.",
            widths=[4.2, 1.4, 2.6, 1.4, 1.6, 2.8, 1.4], align="lrrrrrr")
    R.figure(REP / "fig_insitu_pairs.png",
             "In-situ against disturbed F (a) and ECs (b), and ln(F in situ / F disturbed) per borehole (c). "
             "Diamonds: horizontal plugs (_h).", width=16.2)
    bh = fr["by_borehole_sand_not_h"]
    bh = {b: d for b, d in bh.items() if d["n"] >= 3}  # boreholes with at least three sand pairs
    pos = [b for b, d in bh.items() if d["median"] > 0]
    neg = [b for b, d in bh.items() if d["median"] <= 0]
    R.p(("What the pairs show", "b"))
    R.bullets([
        [("F is slightly higher in situ. ", "b"), f"For sand the median difference is "
         f"{pct(fr['sand_not_h']['median'])} (p = {fr['sand_not_h']['p_wilcoxon']:.3f}). That fits the physics: "
         "repacking a sample loosens it, so the porosity rises and F falls."],
        [("The offset is not the same everywhere. ", "b"), "Of the boreholes with at least three sand pairs, "
         f"it is positive at {len(pos)} ("
         + ", ".join(f"{b} {pct(bh[b]['median'])}" for b in pos) + f") and slightly negative at {len(neg)} ("
         + ", ".join(f"{b} {pct(bh[b]['median'])}" for b in neg) + f"). With {len(iv['boreholes'])} boreholes the cause cannot be "
         "separated from the sediment, the sampling or the lab batch."],
        [("ECs shows no offset, but a large scatter. ", "b"), f"Median difference {pct(er['all']['median'])} "
         f"(p = {er['all']['p_wilcoxon']:.2f}), yet a standard deviation of {er['all']['sd']:.2f} in ln ECs between "
         f"twins, about σ_ln {iv['single_sd_lnECs']:.2f} per measurement. That is a sizeable part of the ECs "
         "spread within the groups (σ_ln 1–3). For F the twins agree to about σ_ln "
         f"{iv['single_sd_lnF_not_h']:.2f} per measurement, against σ_ln 0.2–0.4 within the groups."],
        [("Clay may be the exception. ", "b"), f"The {len(clay_h)} horizontal clay pairs ("
         + ", ".join(sorted(set(clay_h.strat))) + f"; {', '.join(sorted(set(clay_h.borehole)))}) have disturbed F of "
         f"{clay_h.F_disturbed.min():.1f}–{clay_h.F_disturbed.max():.1f} against "
         f"{clay_h.F_insitu.min():.1f}–{clay_h.F_insitu.max():.1f} in situ, a factor of about two. The "
         f"{len(clay_v)} other clay pairs differ by " + " and ".join(pct(x) for x in clay_v.lnF_ratio)
         + ". Disturbing a clay destroys its structure, so a larger effect is plausible, "
         f"but {len(clay)} pairs are too few to quantify it."],
    ])
    hv = iv["horizontal_vs_vertical"]
    R.p(("Horizontal versus vertical plugs. ", "b"), f"In {hv['twins']} cases a horizontal and a vertical plug "
        f"of the same kind were cut from the same core, at most {hv['max_dz_m']:.1f} m apart. F does not differ "
        f"between them: {pct(hv['insitu']['lnF']['median'])} in situ (n = {hv['insitu']['lnF']['n']}, "
        f"p = {hv['insitu']['lnF']['p_wilcoxon']:.2f}) and {pct(hv['disturbed']['lnF']['median'])} disturbed "
        f"(n = {hv['disturbed']['lnF']['n']}, p = {hv['disturbed']['lnF']['p_wilcoxon']:.2f}), and neither does "
        "ECs. These twins are all sand or clayey sand. The horizontal clay plugs have no vertical twin, so "
        "anisotropy of the clay cannot be tested; in a layered clay a horizontal plug would be expected to give "
        "a lower F in situ, not the higher F seen here, so orientation does not explain the clay result.")
    if up["n"] >= 10:
        R.p(("In-situ samples without a disturbed twin. ", "b"),
            f"{up['n']} in-situ samples ({up['n_vertical']} vertical plugs) have no disturbed twin, from "
            f"{len(up['boreholes'])} boreholes ({', '.join(up['places'])}). They are new information rather than "
            f"repeats, and they are deep: median {up['depth_median_insitu']:.0f} m below the surface, against "
            f"{up['depth_median_disturbed']:.0f} m for the disturbed samples behind the tables. Most come from "
            "Pleistocene units that are barely sampled otherwise: "
            + ", ".join(f"{k} {v['n_insitu']}" for k, v in sorted(up["by_strat"].items(), key=lambda kv: -kv[1]["n_insitu"]))
            + f". Table {R.tab_no + 1} compares them with the disturbed samples of the same unit.")
        R.table(["Unit", "n in situ", "F in situ", "depth (m)", "n disturbed", "F disturbed", "depth (m)"],
                [[k, str(v["n_insitu"]), f"{v['F_insitu']:.1f}", f"{v['depth_insitu']:.0f}", str(v["n_disturbed"]),
                  "–" if v["F_disturbed"] is None else f"{v['F_disturbed']:.1f}",
                  "–" if v["depth_disturbed"] is None else f"{v['depth_disturbed']:.0f}"]
                 for k, v in sorted(up["by_strat"].items(), key=lambda kv: -kv[1]["n_insitu"])],
                "In-situ samples without a disturbed twin against the disturbed samples of the same unit "
                "(geometric mean F, median depth).", widths=[2.0, 2.0, 2.2, 2.2, 2.4, 2.4, 2.2], align="lrrrrrr")
        bl = up["by_litho"]
        dt, da = up["depth_trend_disturbed"], up["depth_trend_all"]
        R.p("Within the same unit the in-situ F is mostly higher, often much higher (Table "
            f"{R.tab_no}). This is not the disturbance: the twins differ by only {pct(fr['sand_not_h']['median'])}, "
            "and the difference between twins does not grow with depth. Nor is it a clear depth trend: disturbed "
            f"sand shows none (Spearman {dt['spearman']:+.2f}, p = {dt['p']:.2f}, down to {dt['depth_max']:.0f} m). "
            "It reflects the sites and units sampled. Adding these samples to the lithoclass statistics would "
            "raise F by " + ", ".join(f"{k} {100 * (v['F_combined'] / v['F_disturbed'] - 1):+.0f} %"
                                      for k, v in bl.items()) + ".")
    R.p(("Include, correct or leave as is?", "b"))
    R.bullets([
        [("Do not add the twinned in-situ samples to the statistics. ", "b"), "They repeat intervals that are "
         f"already in the data set, so they would count {len(iv['boreholes'])} boreholes twice, and they measure "
         "a slightly different thing. Replacing the disturbed twin by the in-situ value would mix two "
         f"populations for {iv['pairs_F'] / samples['df'].shape[0]:.0%} of the samples, for very little gain."],
        *([[("Do consider the unpaired in-situ samples. ", "b"), f"The {up['n']} in-situ samples without a twin "
            "are the only data for several deep Pleistocene units. Because in-situ and disturbed F agree within "
            "about 5 %, they can be used. Add them as stratigraphy-specific statistics for the units they "
            "represent (rather than mixing them into the lithoclass groups, which describe shallow samples), "
            "or at least run the Monte Carlo once with them included to see the effect on deep layers."]]
          if up["n"] >= 10 else []),
        [("Do not correct the disturbed F for now. ", "b"), f"An offset of {pct(fr['sand_not_h']['median'])} in "
         "sand is small next to the spread within the groups (σ_ln 0.2–0.3, i.e. about a fifth of one standard "
         "deviation). It would shift the median chloride by roughly the same 5 %. It is also not consistent "
         "between boreholes, so a single factor would claim a precision the data do not have."],
        [("Do test it. ", "b"), "Run the Monte Carlo once with F of the sand groups raised by 5 % "
         "(mean_dist_ff + 0.05) to see whether it matters for the chloride classes. If it does, the "
         "correction is cheap to add."],
        [("Extend the clay pairs. ", "b"), "If disturbed clay F really is "
         "about half of the in-situ value, the clay F in the tables is too low and clay chloride too low by a "
         "similar factor, which would matter more than the sand offset. A handful of extra in-situ clay pairs "
         "from different formations, vertical and horizontal, would settle it."],
        [("Use the twins as a measurement-error estimate. ", "b"), "The scatter between twins shows that the "
         "spreads in the tables are partly measurement noise. The tables are therefore conservative (too wide "
         "rather than too narrow), which is acceptable for the Monte Carlo."],
    ])

    # --- 3.2 SIP5 versus SIP3 ---------------------------------------------------------------
    s5 = sip5
    R.h("3.2  SIP5 versus SIP3", 2)
    R.p(f"The SIP3 + SIP5 tables use SIP5 F and ECs for the {c['sip5_fill']} samples without a SIP3 result. "
        f"These come from {s5['n_boreholes']} boreholes, mostly the units "
        + ", ".join(list(samples["sip5_strat"])[:2]) + ". No sample "
        "was measured with both methods, so the two cannot be compared on the same material. Within the same "
        f"lithoclass and facies, however, the SIP5 ECs is {s5['ratio_min']:.0f} to {s5['ratio_max']:.0f} times "
        f"the SIP3 ECs (Table {R.tab_no + 1}; the triangles in Figure {fig_samples_no})."
        + "".join(f" Eolian {r['litho']} with an SIP5 ECs of about {r['ecs5']:.1f} S/m is physically implausible, "
                  "which points to a difference between the methods rather than in the sediment."
                  for r in s5["cells"] if r["facies"] == "eolisch")[:400])
    R.table(["Lithoclass", "Facies", "n SIP3", "n SIP5", "ECs SIP3 (S/m)", "ECs SIP5 (S/m)", "ratio"],
            [[r["litho"], r["facies"], str(r["n3"]), str(r["n5"]), f"{r['ecs3']:.4f}", f"{r['ecs5']:.3f}",
              f"{r['ecs5'] / r['ecs3']:.0f}×"] for r in s5["cells"]],
            "Geometric mean ECs of SIP3 and SIP5 samples in the same lithoclass and facies (disturbed samples "
            "of the table set).", widths=[2.2, 2.4, 1.6, 1.6, 2.8, 2.8, 1.6], align="llrrrrr")
    g = s5["groups"]
    R.p("Adding SIP5 therefore doubles ECs in the marine groups and raises their F (Table "
        f"{R.tab_no + 1}). The two act in opposite directions, and at a low or moderate bulk EC the higher "
        f"ECs wins: Table {R.tab_no + 2} works this out for marine clay.")
    R.table(["Group", "n SIP3 → SIP3+SIP5", "F", "ECs (S/m)"],
            [[r["group"], f"{r['n3']} → {r['n35']}", f"{r['F3']:.2f} → {r['F35']:.2f}",
              f"{r['ECs3']:.3f} → {r['ECs35']:.3f} ({r['ECs35'] / r['ECs3']:.1f}×)"] for r in g],
            "Groups of the look-up tables that change most when SIP5 is added (medians; SIP3 and SIP3 + SIP5 "
            "tables of this run).", widths=[5.0, 3.4, 3.4, 4.6], align="lrrr")
    R.table(["Bulk EC (mS/cm)", "Cl with SIP3 table (g/L)", "Cl with SIP3+SIP5 table (g/L)"],
            [[f"{e['ecb']:g}", e["cl3"], e["cl35"]] for e in s5["example"]],
            "Chloride of marine clay (k-[marien], medians) at a few bulk EC values (11 °C), with "
            "ECw = F·(ECbulk − ECs), EC25 = 1.39·ECw and Cl = 0.36·EC25 − 0.45; a negative ECw is shown as "
            "fresh (≈ 0).", widths=[4.0, 5.0, 5.0], align="rrr")
    e2 = {e["ecb"]: e for e in s5["example"]}
    R.p("With the SIP3 + SIP5 table, marine clay is fresh up to a bulk EC of about "
        f"{s5['fresh_up_to']:.1f} mS/cm; at 2 mS/cm it gives {e2[2]['cl35_v']:.1f} against "
        f"{e2[2]['cl3_v']:.1f} g/L with the SIP3 table, at 4 mS/cm {e2[4]['cl35_v']:.1f} against "
        f"{e2[4]['cl3_v']:.1f} g/L. This may be part of "
        "the low chloride seen in the HEM results in marine clay, next to the Boom Clay case of Section 6.2.")
    R.p(("Recommendation. ", "b"), "Ask the lab whether SIP5 and SIP3 surface conductivities are comparable "
        "(salinity steps, frequency, fit). Until that is settled, run the Monte Carlo with the SIP3-only "
        "tables as well. The look_up_table_ff_ECs_*_v4_ln_SIP3.csv files exist for that, and "
        "comparing the two runs shows how much the choice matters.")

    # --- 3.3 ECs floor values ---------------------------------------------------------------
    fc = iv["floor"]
    R.h("3.3  ECs floor values", 2)
    R.p(f"{fc['rows']} lab measurements carry an ECs of exactly 10⁻⁴ S/m, {c['floor']} of them in the samples behind "
        "the tables. All have the remark 'too slow σs_3W' or 'too low σs_3W': the three-salinity fit did not "
        "give a usable surface conductivity, and the value was set to a floor. Two independent checks show that "
        "this marks a failed measurement rather than a very low ECs:")
    tp = fc["twin_percentiles"]
    sq = fc["sip1q_by_litho"]
    R.bullets([
        [("The twins are ordinary. ", "b"), f"Of the {iv['pairs']} in-situ/disturbed pairs, {fc['pairs']['insitu_only']} have a "
         f"floor only in situ, {fc['pairs']['disturbed_only']} only in the disturbed sample and {fc['pairs']['both']} "
         f"in both. Where only one twin is at the floor, the other has an ECs at the {min(tp):.0%}–{max(tp):.0%} "
         f"percentile of its lithoclass (median {np.median(tp):.0%}): somewhat low, but "
         f"{min(fc['twin_ecs']) / 1e-4:.0f}–{max(fc['twin_ecs']) / 1e-4:.0f} times above the floor."],
        [("The SIP1 surface conductivity is ordinary. ", "b"), "The lab also derives a surface conductivity from the "
         f"single-salinity SIP1 measurement (correlation with SIP3 ECs in ln-space {fc['corr_ln_sip3_sip1q']:.2f}). "
         "For floored samples it is not consistently low: it is higher than in the other samples of the same "
         "lithoclass for peat and coarse sand, similar for medium sand and lower for clayey and fine sand, "
         "but still far above the floor (" + "; ".join(
             f"{k} {v['sip1q_floor']:.3f} vs {v['sip1q_other']:.3f} S/m" for k, v in sq.items()) + ")."],
    ])
    rows = [[r["litho"], f"{r['n_floor']} of {r['n']}", f"{r['gm_all']:.4f} → {r['gm_without']:.4f}",
             f"{r['gm_without'] / r['gm_all']:.1f}×", f"{r['sd_all']:.2f} → {r['sd_without']:.2f}"] for r in fe]
    R.p(f"Treated as values, the floors pull the ln-mean of ECs down and widen its spread. Table {R.tab_no + 1} "
        "shows what changes per lithoclass when they are treated as missing instead.")
    R.table(["Lithoclass", "floor values", "ECs geometric mean (S/m)", "change", "σ_ln ECs"], rows,
            "Lithoclass ECs statistics with the floor values included → treated as missing (SIP3 + SIP5).",
            widths=[2.4, 2.8, 4.6, 2.0, 3.0], align="lrrrr")
    R.p(("Recommendation. ", "b"), "Treat an ECs at the floor as missing: keep the sample for F, leave it out of "
        f"the ECs statistics, and rebuild the tables. The ECs spreads then shrink from σ_ln ≈ "
        f"{min(fe_sd_all):.1f}–{max(fe_sd_all):.1f} to ≈ {min(fe_sd_wo):.1f}–{max(fe_sd_wo):.1f} "
        "and the medians rise, which lowers chloride somewhat where ECs matters (fresh and brackish clayey "
        "layers).")

    # --- 4 pipeline ------------------------------------------------------------------------
    R.h("4  Pipeline")
    R.p("Three scripts make the tables (Sections 4.2 and 4.3); Section 4.1 covers the checks and "
        "explorations that shaped the choices. The scripts run from the repository root and write to "
        "data/4-output/ff_ecs_uncertainty/, or to its SIP3_SIP5_combined/ folder when SIP5 = True.")
    R.h("4.1  Checks and exploration", 2)
    R.bullets([
        [("Lab results. ", "b"), "check_calculation_FormationFactor_SurfaceCond.py refits F and ECs "
         "per sample from the three SIP3 measurements (ln σ′ = ln(a σw + b): F = 1/a, ECs = b). "
         "check_revil_results_20172026.py and the Revil_4point_6point notebooks compare the 2017 Revil "
         "data with the 2026 data and test the choice of salinity points."],
        [("Relevance. ", "b"), "analyze_geology_flightlines.py sums the thickness of every lithostrat "
         "combination along the HEM flight lines in GeoTOP 2026 and REGIS v2.2, overall and in the "
         "saline zone, and sets it against the number of lab samples."],
        [("Exploration. ", "b"), "boxplots and t-tests (analyze_unc_ff_ecs.py), scatter plots and KMeans "
         "clusters (cluster_analysis_*.py), and Shapiro–Wilk tests with Q–Q plots. The log values are much "
         "closer to normal, so all statistics are computed on ln F and ln ECs (natural log since "
         "26 August 2026; log10 before)."],
    ])
    R.h("4.2  Statistics per lithoclass, facies and stratigraphy", 2)
    R.p("stat_analysis_ff_surfcond_lithofacies.py tests F and ECs with Kruskal–Wallis and Dunn post-hoc "
        "tests (Benjamini–Hochberg, α = 0.1, groups with n ≥ 5) per lithoclass, per facies within a "
        "lithoclass and per lithoclass within a facies. Facies that do not differ significantly were "
        "merged by hand (Table " + str(R.tab_no + 1) + "). The SIP3 grouping was kept on purpose for SIP3+SIP5. "
        "stat_analysis_ff_surfcond_lithostrat.py does the same for stratigraphy within a lithoclass, "
        "with the merges zg AP+PZ, kz BX+DRGI, kz NAWA+NAWO, zm NAWA+NAWO+NAZA+OO and zm BX+BXWI.")
    R.table(["Lithoclass", "Facies groups"], [
        ["kz", "eolisch + glaciaal; fluviatiel + marien"],
        ["zf", "eolisch + fluviatiel; glaciaal + marien"],
        ["zm", "eolisch + fluviatiel + glaciaal; marien"],
        ["k, v, zg", "one facies each with n ≥ 5 (marien, organisch, fluviatiel)"],
    ], "Facies groups per lithoclass.", widths=[3.0, 13.4], align="ll")
    R.h("4.3  Assembly of the look-up table", 2)
    R.p("look_up_table_monte_carlo.py combines every GeoTOP and REGIS unit with the 9 lithoclasses "
        "(a 0, v 1, k 2, kz 3, zf 5, zm 6, zg 7, g 8, sch 9). A unit code is matched to the sample codes "
        "by stripping a leading NU, then trailing digits and lower-case letters (NUNAWA1 → NAWA, "
        "NUECge → EC, NUBXz1 → BX). Each cell is then filled in priority order, and a filled cell is "
        "never overwritten:")
    R.bullets([
        [("Stratigraphy-specific: ", "b"), "v-[NIHO], v-[NIBA], kz-[EC], kz-[WA], kz-[NAWA+NAWO], "
         "kz-[BX+DRGI], for units whose code starts with the stratigraphy code and whose facies matches."],
        [("Facies within the lithoclass.", "b")],
        [("Lithoclass: ", "b"), "for facies overig and facies without their own group."],
        [("Literature or proxy: ", "b"), "gravel F = 6.5 and shells F = 5.0 (ECs = 0, no spread, "
         "normal); anthropogenic (a) copies the generic zm row, distribution type included."],
    ], style="List Number")
    R.p("The table is split into GeoTOP (unit_nr 0 or ≥ 1000) and REGIS (1–999) and written with a "
        f"second header row holding the units. Figure {R.fig_no + 1} shows the resulting groups.")
    R.figure(REP / "fig_groups.png",
             "Statistical groups per lithoclass in the order of priority: stratigraphy-specific groups, "
             "facies groups and the remaining facies that get the lithoclass statistics (SIP3 + SIP5). "
             "One box is one distribution; several chips in a box were merged. Labels in Dutch.", width=16.2)
    R.table(["File suffix", "Date", "Change"], [
        ["_v4_ln_SIP3, _v4_ln_SIP3_SIP5", "2026-08-26", "natural log instead of log10 (v4 = v3 × ln 10)"],
        ["_v3, _v3_with_SIP5", "2026-08-25", "final facies grouping; first SIP5 gap filling"],
        ["_v2", "2026-08-24", "adds kz-[EC], kz-[WA], kz-[NAWA+NAWO], kz-[BX+DRGI]"],
        ["_FF_ECS_FRESHEM_Zeeland", "2026-08-20", "same skeleton with the FRESHEM-Zeeland values"],
        ["(none)", "2026-08-19", "first table; log10; SIP3; only v-[NIHO] and v-[NIBA] stratigraphy-specific"],
    ], "Versions of the look-up tables (newest first).", widths=[5.0, 2.4, 9.0], align="lll")

    # --- 4 contents ------------------------------------------------------------------------
    R.h("5  Contents of the tables")
    R.p("Columns: unit_cd, unit_nr, facies, LITHOKLASSE_CD, Lithoklasse_naam, lithoclass_id, "
        "strat_short_name, strat_match, mean_dist_ff, std_dist_ff, mean_dist_surfcond, "
        "std_dist_surfcond, dist_type, statistiek_literatuur, groepering_statistiek, n. The second row "
        "holds the units. For lognorm rows the values are drawn as")
    R.eq("F = exp(N(μ_F, σ_F)),   ECs = exp(N(μ_ECs, σ_ECs))")
    R.p("with μ_F, σ_F = mean_dist_ff, std_dist_ff and μ_ECs, σ_ECs = mean_dist_surfcond, std_dist_surfcond; "
        "ECs is in S/m.")
    R.p("hem2chloride uses rng.lognormal for lognorm rows and rng.normal for norm rows, multiplies ECs by "
        "10 for mS/cm and treats it as EC25. F and ECs are drawn independently; the covariances computed "
        "in the statistics scripts are not in the table.")
    rows = []
    for r_ in gt.itertuples():
        lit = r_.level == "literature"
        rows.append([r_.LITHOKLASSE_CD, r_.g, r_.level, "–" if lit else str(int(r_.n)),
                     f"{r_.mean_dist_ff:g} (linear)" if lit else f"{r_.mean_dist_ff:.3f}",
                     "0" if lit else f"{r_.std_dist_ff:.3f}",
                     f"{r_.mean_dist_ff:.1f}" if lit else f"{np.exp(r_.mean_dist_ff):.2f}",
                     "–" if lit else f"{r_.mean_dist_surfcond:.2f}", "–" if lit else f"{r_.std_dist_surfcond:.2f}",
                     "0" if lit else f"{np.exp(r_.mean_dist_surfcond):.4f}", r_.dist_type,
                     str(r_.rows_geotop), str(r_.rows_regis)])
    R.table(["Litho", "Group", "Level", "n", "mean ln F", "sd ln F", "F", "mean ln ECs", "sd ln ECs",
             "ECs (S/m)", "dist", "GeoTOP rows", "REGIS rows"], rows,
            "All distinct distributions in the SIP3 + SIP5 tables (ln-space; F and ECs are medians, "
            "exp of the mean).",
            widths=[1.0, 3.9, 1.8, 0.8, 1.2, 1.1, 0.9, 1.3, 1.2, 1.3, 1.3, 1.1, 1.1],
            align="lllrrrrrrrlrr", size=7)
    R.figure(REP / "fig_distributions.png",
             "Median and 5–95 % range of F and ECs per statistical group. Literature values and the "
             "anthropogenic proxy are not shown.", width=15.5)
    fl = c["floor_litho"]
    R.bullets([
        "Marine sediments have ECs 5–10 times higher than eolian and glacial sediments of the same "
        "lithoclass; this is the main reason for the facies split.",
        "F differs much less between groups. The exception is fluvial Echteld clayey sand, kz-[EC], with "
        f"F ≈ {np.exp(gt[gt.g == 'kz-[EC]'].iloc[0].mean_dist_ff):.1f}.",
        f"The ln ECs spreads are wide (σ ≈ 2–3 for several groups), partly because {c['floor']} of the "
        f"{s35['n']} samples sit at the ECs reporting floor of 10⁻⁴ S/m ("
        + ", ".join(f"{k} {v}" for k, v in sorted(fl.items(), key=lambda kv: -kv[1])) + ").",
        "v-[NIHO], v-[NIBA], kz-[EC] and kz-[NAWA+NAWO] occur only in GeoTOP: REGIS has no Holocene peat, "
        "EC or NAWA units.",
    ])

    # --- 5 side avenues -------------------------------------------------------------------
    R.h("6  Side avenues")
    R.p("For shells, gravel and Boom Clay there are too few or no lab samples. Their distributions were "
        "derived separately (Figure 3) but are not yet in the v4 tables.")
    R.figure(REP / "fig_side.png",
             "Formation factor distributions of the side avenues (blue, lognormal fit) against the value "
             "the v4 tables use now (orange).", width=16.2)
    R.h("6.1  Shells and gravel", 2)
    m = side["m"]
    R.p("mc_propagation_shellsgravel.py propagates the uncertainty of porosity φ and cementation exponent "
        "m through Archie's law:")
    R.eq("F = φ^(−m)")
    R.bullets([
        [("Porosity: ", "b"), f"measured ranges, shells {sg['poros_range'][0]}–{sg['poros_range'][1]} "
         f"(n = {sg['poros_n']}) and gravel {gr['poros_range'][0]}–{gr['poros_range'][1]} "
         f"(n = {gr['poros_n']}). Each becomes a lognormal with the geometric midpoint as median and "
         "σ = ln(max/min) / dₙ, where dₙ is the expected range of n standard-normal draws."],
        [("Cementation exponent: ", "b"), f"a lognormal fitted to the {m['n']} measured m values of the "
         f"zf, zm and zg samples (median {m['median']:.2f}, range {m['min']:.2f}–{m['max']:.2f}), used "
         "for both. The earlier version used literature ranges (shells 1.7–3.0, gravel 1.4–1.8)."],
        [("Monte Carlo: ", "b"), "10⁶ draws, lognormal fit with loc = 0."],
    ])
    R.table(["", "Old method (14 Sep 2026)", "New method (current code)"], [
        ["Shells", "median F 5.0, σ_ln 0.6",
         f"median F {sg['F_median']:.2f}, σ_ln {sg['F_sigma_ln']:.2f} (5–95 %: {sg['F_p5']:.1f}–{sg['F_p95']:.1f})"],
        ["Gravel", "median F 5.3, σ_ln 0.3",
         f"median F {gr['F_median']:.2f}, σ_ln {gr['F_sigma_ln']:.2f} (5–95 %: {gr['F_p5']:.1f}–{gr['F_p95']:.1f})"],
    ], "Formation factor of shells and gravel.", widths=[2.2, 5.0, 9.2], align="lll")
    sch = c.get("sch")
    R.p("Using sand m for shells and gravel is an assumption; shells may have a higher m. "
        + (f"The only shell sample (OOSP) has F = {sch['F']:.2f} and ECs = {sch['ECs']:.3f} S/m." if sch else ""))
    R.h("6.2  Boom Clay", 2)
    R.p("There are no Boom Clay samples. boomseklei.py infers F from the HEM resistivity of the "
        f"{n(bo['n_voxels'])} Monte Carlo voxels in REGIS NMRUBOk1 in pilot area Zeeland Zuid C3 "
        f"(median ρ = {bo['rho_median']:.2f} Ωm), assuming saline pore water of 16 g/L Cl. With "
        f"Cl = 0.36·EC25 − 0.45 that is EC25 = 45.7 mS/cm, or {bo['ecw11']:.1f} mS/cm at 11 °C:")
    R.eq("F = ECw / (ECbulk − ECs)")
    R.p("ECs is taken from literature: the clay is rich in smectite with a CEC of about 15–30 meq/100 g "
        "(Zeelmaekers et al., 2015), so 0.01–0.05 S/m as the 5th–95th percentile of a lognormal "
        f"(μ_ln {bo['ECs_mu_ln']:.2f}, σ_ln {bo['ECs_sigma_ln']:.2f}). A porosity of about 0.4 (Deltares "
        "report 11211277-003-GEO-0001) with F ≈ 9 implies m ≈ 2.5, a normal value for clay.")
    R.table(["Result", "Value"], [
        ["F apparent (ECs = 0)", f"{bo['F_app']:.1f}"],
        ["F with ECs = 0.025 S/m", f"{bo['F_int']:.1f}"],
        ["Monte Carlo F (10⁶ draws, 0 < F < 50)",
         f"median {bo['F_median']:.1f}, 5–95 %: {bo['F_p5']:.1f}–{bo['F_p95']:.1f}"],
        ["Lognormal fit (loc = 0)",
         f"μ_ln {bo['F_mu_ln']:.2f}, σ_ln {bo['F_sigma_ln']:.2f} (median {np.exp(bo['F_mu_ln']):.1f})"],
    ], "Formation factor of Boom Clay.", widths=[6.0, 10.4], align="ll")
    fact = 1.39
    ecb = 10 / bo["rho_median"]
    f_t, ecs_t = float(np.exp(kmar.mean_dist_ff)), float(np.exp(kmar.mean_dist_surfcond))
    ecw_t = f_t * (ecb - 10 * ecs_t / fact)
    cl_t = 0.36 * ecw_t * fact - 0.45
    R.p(f"The REGIS table gives NMRUBOk1 × k the generic k-[marien] statistics (F ≈ {f_t:.1f}, ECs ≈ "
        f"{ecs_t:.2f} S/m). At the median Boom Clay resistivity these give ECw ≈ {ecw_t:.1f} mS/cm at "
        f"11 °C, about {cl_t:.0f} g/L Cl, against the 16 g/L of this estimate: the low F and the high ECs "
        f"both lower the pore-water EC, so the table underestimates chloride in Boom Clay by about a "
        f"factor {16 / cl_t:.0f}. This matches the low chloride in the HEM results. The estimate is "
        "circular, however: F was derived by assuming 16 g/L, so it removes the low bias by construction. "
        "Whether the pore water is that saline, or why the resistivity is this low otherwise (HEM "
        "smoothing over thin layers, genuinely low porosity), is still open. Table "
        f"{R.tab_no + 1} works this out step by step.")
    f_e, ecs_e = bo["F_int"], 0.025
    steps = []
    for lab_, f_, ecs_ in [("table", f_t, ecs_t), ("estimate", f_e, ecs_e)]:
        ecs11 = 10 * ecs_ / fact
        ecw11 = f_ * (ecb - ecs11)
        ec25 = ecw11 * fact
        steps.append({"F": f_, "ECs": ecs_, "ECs11": ecs11, "ECb-ECs": ecb - ecs11, "ECw11": ecw11,
                      "EC25": ec25, "Cl": 0.36 * ec25 - 0.45})
    T, E = steps
    R.table(["Step", "Formula", "Table (k-[marien])", "Boom Clay estimate"], [
        ["Bulk EC", "ECbulk = 10 / ρ", f"10 / {bo['rho_median']:.2f} = {ecb:.2f} mS/cm", "same"],
        ["Formation factor", "F", f"{T['F']:.2f}", f"{E['F']:.2f}"],
        ["Surface conductivity", "ECs (25 °C)", f"{T['ECs']:.3f} S/m", f"{E['ECs']:.3f} S/m"],
        ["… at 11 °C in mS/cm", "10 · ECs / 1.39", f"{T['ECs11']:.2f} mS/cm", f"{E['ECs11']:.2f} mS/cm"],
        ["Bulk EC minus ECs", "ECbulk − ECs", f"{T['ECb-ECs']:.2f} mS/cm", f"{E['ECb-ECs']:.2f} mS/cm"],
        ["Pore-water EC (11 °C)", "ECw = F · (ECbulk − ECs)", f"{T['ECw11']:.1f} mS/cm", f"{E['ECw11']:.1f} mS/cm"],
        ["Pore-water EC25", "EC25 = 1.39 · ECw", f"{T['EC25']:.1f} mS/cm", f"{E['EC25']:.1f} mS/cm"],
        [("Chloride", "b"), "Cl = 0.36 · EC25 − 0.45", (f"{T['Cl']:.1f} g/L", "b"), (f"{E['Cl']:.1f} g/L", "b")],
    ], f"Example calculation for Boom Clay at the median resistivity ({bo['rho_median']:.2f} Ωm), with the "
       "table values and with the estimate (ECs = 0.025 S/m). The chloride relation is the one used in "
       "boomseklei.py; hem2chloride uses the area relations, which give somewhat different values.",
        widths=[3.6, 4.6, 4.1, 4.1], align="llrr")
    R.p("boomseklei.py itself writes no output, fails on unpacking dist_ecs, and "
        "with its cache present merges only 12 voxels because the HEM depths are not rounded; the values "
        "here were computed with that fixed.")
    R.h("6.3  Other avenues", 2)
    R.bullets([
        [("FRESHEM-Zeeland table ", "b"), "(look_up_table_monte_carlo_FF_ECs_FRESHEM_zeeland.py): the same "
         "skeleton with the old Zeeland lithoclass values, as a reference run."],
        [("Copulas ", "b"), "(fit_bivariate_copulas_three_marginals_ff_surfcond_lithofacies.py): bivariate "
         "copulas for F and ECs per lithoclass and facies group. Not used; F and ECs are drawn "
         "independently."],
        [("1/F statistics ", "b"), "(stat_analysis_inverse_ff_surfcond_*.py): the same tests on 1/F. "
         "Rank-based tests give the same grouping."],
        [("Direct bulk EC → chloride ", "b"), "(src/formationfactor_from_xyzdata/): skips F and ECs "
         "altogether; reported separately."],
    ])

    # --- 6 reproducibility ------------------------------------------------------------------
    R.h("7  Reproducibility")
    R.table(["Step", "Script", "Output"], [
        ["1", "src/4-analyze/stat_analysis_ff_surfcond_lithofacies.py", "litho_ and lithofacies_for_monte_carlo.csv"],
        ["2", "src/4-analyze/stat_analysis_ff_surfcond_lithostrat.py", "median_mean_std_stratlitho_manual_groups.csv"],
        ["3", "src/4-analyze/look_up_table_monte_carlo.py", "look_up_table_ff_ECs*_v4_ln_SIP3_SIP5.csv"],
    ], "Run order (repository root, SIP5 = True in each script).", widths=[1.0, 8.4, 7.0], align="lll")
    R.p("To run the chain on another lab table without touching the published outputs, set the environment "
        "variables FRESHEM_LAB_FILE (the lab table), FRESHEM_RUN_TAG (suffix of the output and report folders) "
        "and FRESHEM_SIP5 (1 or 0)." + (f" This version: FRESHEM_LAB_FILE = {Path(FN_LAB).as_posix()}, "
                                        f"FRESHEM_RUN_TAG = {RUN_TAG}." if RUN_TAG else ""))
    if cg is not None and dv is not None:
        R.p(f"Compared with the published v4 tables, {len(cg['changed'])} of the {cg['n_groups']} statistical groups "
            f"change and {cg['assignment_changes']} table cells get another group (Table {R.tab_no + 1}).")
        R.table(["Group", "n", "F (median)", "ECs (median, S/m)"],
                [[r["group"], f"{r['n_old']:.0f} → {r['n_new']:.0f}", f"{r['F_old']:.2f} → {r['F_new']:.2f}",
                  f"{r['ECs_old']:.4f} → {r['ECs_new']:.4f}"] for r in cg["changed"]],
                "Statistical groups that change against the published v4 SIP3 + SIP5 tables.",
                widths=[5.4, 2.6, 3.6, 4.8], align="lrrr")
    if cmp_ and dv is None:
        dg, dr = cmp_["geotop"]["diff"], cmp_["regis"]["diff"]
        only_dt = set(dg) <= {"dist_type"} and set(dr) <= {"dist_type"}
        txt = (f"only dist_type differs, in {dg.get('dist_type', {}).get('cells', 0)} GeoTOP and "
               f"{dr.get('dist_type', {}).get('cells', 0)} REGIS rows, all of lithoclass a (norm → lognorm)"
               if only_dt else "differences: " + ", ".join(sorted(set(dg) | set(dr))))
        R.p(f"The chain was rerun on 27 November 2026 and compared cell by cell with the published v4 "
            f"tables: {txt}. Every value and every other label is identical.")
    R.p("Two inputs were rebuilt for that run. The GeoTOP unit → facies table was reconstructed from the "
        "unit codes, numbers and facies of the published GeoTOP table, because the original file was "
        "not available; all unit numbers found in a subsample of geotop_2026.nc are in it. The REGIS "
        "table was numbered 1–131 in its row order, which reproduces the published unit numbers. If the "
        "original JanG GeoTOP file turns up, it should replace the reconstruction.")
    R.bullets([
        "Without FRESHEM_SIP5 the SIP5 switch defaults differ: on in the two statistics scripts, off in "
        "look_up_table_monte_carlo.py.",
        "Several scripts contain personal paths (OneDrive, Nextcloud, os.chdir).",
        "The SIP3 + SIP5 intermediate files are not on Nextcloud; they now exist locally after the rerun.",
    ])

    # --- 7 issues --------------------------------------------------------------------------
    R.h("8  Issues and recommendations")
    R.bullets([
        [("Anthropogenic rows — fixed in the code. ", "b"), "They hold the ln-space zm statistics but were "
         "labelled norm, so hem2chloride drew F ≈ 1.6 instead of about 4.9 and mostly negative ECs. The "
         "script now copies the generic zm row including its distribution type. The published CSV files "
         "still carry the error until they are replaced by regenerated ones."],
        [("Deterministic hem2chloride runs — fixed. ", "b"), "Without random sampling the mean column "
         "was used as is, so ln F was used as F. The deterministic branch now follows dist_type: norm rows "
         "use the mean, lognorm rows the median exp(mean_ln)."],
        [("Gravel and shells: ", "b"), f"replace the fixed values by the lognormals of Section 6.1 (shells "
         f"μ_ln {sg['F_mu_ln']:.2f}, σ_ln {sg['F_sigma_ln']:.2f}; gravel μ_ln {gr['F_mu_ln']:.2f}, "
         f"σ_ln {gr['F_sigma_ln']:.2f})."],
        [("Boom Clay: ", "b"), f"add a REGIS row for NMRUBOk1 × k (F μ_ln {bo['F_mu_ln']:.2f}, σ_ln "
         f"{bo['F_sigma_ln']:.2f}; ECs μ_ln {bo['ECs_mu_ln']:.2f}, σ_ln {bo['ECs_sigma_ln']:.2f}) once the "
         "high apparent F is understood, and fix boomseklei.py."],
        [("Disturbed versus in situ: ", "b"), "test a 5 % higher sand F in the Monte Carlo and measure more "
         "in-situ clay pairs (Section 3.1)."
         + (f" Use the {up['n']} unpaired in-situ samples for the deep Pleistocene units they represent."
            if up["n"] >= 10 else "")],
        [("SIP5 surface conductivity: ", "b"), "SIP5 ECs is several times SIP3 ECs for the same lithoclass "
         "and facies; check with the lab and run the Monte Carlo with the SIP3-only tables as well "
         "(Section 3.2)."],
        [("ECs floor values: ", "b"), "treat the samples at 10⁻⁴ S/m as missing ECs (keep their F) and rebuild "
         "the tables (Section 3.3)."],
        [("Independent F and ECs: ", "b"), "acceptable for now; the copulas and covariances allow joint "
         "sampling later."],
        [("Manual grouping: ", "b"), "record the Dunn p-values behind each merge next to the table; some "
         "groups are small (kz-[WA] n = 5, kz-[EC] n = 6)."],
        [("Housekeeping: ", "b"), "one SIP5 switch, no personal paths, and the intermediate and facies "
         "files stored next to the final tables."],
    ])

    R.h("Appendix A  Scripts and outputs")
    R.table(["Item", "Script / output"], [
        ["Lab checks", "src/4-analyze/check_calculation_FormationFactor_SurfaceCond.py, "
                       "check_revil_results_20172026.py, notebooks/Revil_4point_6point_*.ipynb"],
        ["Relevance along flight lines", "src/1-prepare/analyze_geology_flightlines.py"],
        ["Disturbed versus in situ", "src/4-analyze/analyze_insitu_vs_disturbed.py"],
        ["Statistics", "src/4-analyze/stat_analysis_ff_surfcond_{lithofacies,lithostrat}.py"],
        ["Look-up table", "src/4-analyze/look_up_table_monte_carlo.py"],
        ["Shells and gravel", "src/1-prepare/mc_propagation_shellsgravel.py"],
        ["Boom Clay", "src/1-prepare/boomseklei.py"],
        ["Groups figure", "src/5-visualize/plot_ff_ecs_groups.py (ff_ecs_groups.py)"],
        ["This document", f"src/5-visualize/write_ff_ecs_lookup_report.py → {REP.relative_to(ROOT).as_posix()}/"],
        ["Look-up tables (regenerated)", f"{LUT_DIR.relative_to(ROOT).as_posix()}/"],
    ], "Scripts and outputs (repository formationfactors).", widths=[5.0, 11.4], align="ll")
    return R


def export_pdf(docx_path):
    """Update fields (table of contents) and save a PDF with Microsoft Word."""
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    try:
        doc = word.Documents.Open(str(docx_path.resolve()))
        doc.TablesOfContents(1).Update()
        doc.Fields.Update()
        doc.Save()
        doc.SaveAs2(str(docx_path.with_suffix(".pdf").resolve()), FileFormat=17)
        doc.Close(False)
    finally:
        word.Quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="also write a PDF (Microsoft Word)")
    ap.add_argument("--recompute-side", action="store_true", help="recompute shells, gravel and Boom Clay")
    a = ap.parse_args()
    os.chdir(ROOT)
    REP.mkdir(parents=True, exist_ok=True)
    luts = {r: read_lut(LUT_DIR / f"look_up_table_ff_ECs_{r}_v4_ln_SIP3_SIP5.csv") for r in ["geotop", "regis"]}
    gt = group_table(luts)
    c = sample_counts()
    side = side_avenues(a.recompute_side)
    cmp_ = compare_published(luts)
    plot_ff_ecs_groups.main(sip5=True, out=REP / "fig_groups.png")
    fig_distributions(gt, REP / "fig_distributions.png")
    fig_side(side, gt, REP / "fig_side.png")
    samples = samples_info()
    fig_samples(samples, REP / "fig_samples.png")
    insitu = run_insitu()
    sip5 = sip5_check(samples, luts)
    dv = data_changes()
    cg = compare_groups(luts) if dv is not None else None
    R = build(c, gt, luts, cmp_, side, samples, insitu, sip5, dv, cg)
    R.save(OUT)
    print(f"written {OUT}")
    if a.pdf:
        export_pdf(OUT)
        print(f"written {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
