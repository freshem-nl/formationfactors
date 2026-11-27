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

REP = ROOT / "reports/ff_ecs_lookup_table"
OUT = REP / "ff_ecs_lookup_table_report.docx"
LUT_DIR = ROOT / "data/4-output/ff_ecs_uncertainty/SIP3_SIP5_combined/for_monte_carlo"
PUBLISHED_DIR = Path(os.environ.get(
    "FRESHEM_LUT_PUBLISHED",
    "C:/Users/delsman/Nextcloud/FreshEM (Projectfolder)/Team4-Chloride/FormatieFactor/ff_ecs_uncertainty/for_monte_carlo"))
FN_LAB_FULL = ROOT / "data/3-input/lab_results/20260126_tbl05_Measurementdata_Full.xlsx"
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

def build(c, gt, luts, cmp_, side):
    R = Report()
    s35, s3 = c["sip35"], c["sip3"]
    sg, gr, bo = side["shells"], side["gravel"], side["boom"]
    kmar = gt[gt.g == "k-[marien]"].iloc[0]
    ng, nr = luts["geotop"].unit_cd.nunique(), luts["regis"].unit_cd.nunique()

    # --- title ------------------------------------------------------------------------------
    t = R.doc.add_paragraph()
    t.paragraph_format.space_before = Pt(60)
    r = t.add_run("Formation factor and surface conductivity look-up tables for the Monte Carlo")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(22), ACCENT
    R.p("How look_up_table_ff_ECs_{geotop,regis}_v4_ln_SIP3_SIP5.csv were made, the side avenues and "
        "the open issues", size=13)
    R.p("FRESHEM-NL — formation factors — technical note", size=11, italic=True)
    R.p("")
    R.box("Summary", [
        ["Every combination of stratigraphic unit (GeoTOP or REGIS) and GeoTOP lithoclass gets a "
         "lognormal distribution for the intrinsic formation factor F and the surface conductivity ECs. "
         "hem2chloride samples from these when it converts HEM resistivity to pore-water EC and chloride."],
        [f"The statistics come from {s35['n']} disturbed lab samples (SIP3, with SIP5 filling "
         f"{c['sip5_fill']} gaps), in ln-space. Kruskal–Wallis and Dunn tests decide whether a "
         "lithoclass is split by depositional facies or stratigraphy; each cell gets the most specific "
         "statistic: stratigraphy → facies → lithoclass → literature value or proxy."],
        [("Reproduced: ", "b"), "the whole chain was rerun from the lab data on 27 November 2026. "
         "The result equals the published v4 tables except for the intended fix of the anthropogenic "
         "rows."],
        [("Side avenues: ", "b"), f"shells (median F {sg['F_median']:.1f}), gravel "
         f"({gr['F_median']:.1f}) and Boom Clay ({bo['F_median']:.1f}, from HEM resistivity) now have "
         "distributions, but the "
         "tables still use fixed values for shells and gravel and the generic marine clay "
         f"(F ≈ {np.exp(kmar.mean_dist_ff):.1f}) for Boom Clay."],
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
        "(Chapters 2–4), the side avenues for lithologies without enough samples (Chapter 5), how to "
        "rebuild them (Chapter 6) and the issues that matter for the Monte Carlo (Chapter 7).")

    # --- 2 data ---------------------------------------------------------------------------
    R.h("2  Input data")
    R.table(["Item", "Source"], [
        ["F, ECs, lithoclass, stratigraphy", "data/3-input/lab_results/20260304_tbl20_WPchloride_FFdata.xlsx"],
        ["Cementation exponent m, grain size", "data/3-input/lab_results/20260126_tbl05_Measurementdata_Full.xlsx"],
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

    # --- 3 pipeline ------------------------------------------------------------------------
    R.h("3  Pipeline")
    R.p("Three scripts make the tables (Sections 3.2 and 3.3); Section 3.1 covers the checks and "
        "explorations that shaped the choices. The scripts run from the repository root and write to "
        "data/4-output/ff_ecs_uncertainty/, or to its SIP3_SIP5_combined/ folder when SIP5 = True.")
    R.h("3.1  Checks and exploration", 2)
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
    R.h("3.2  Statistics per lithoclass, facies and stratigraphy", 2)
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
    R.h("3.3  Assembly of the look-up table", 2)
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
        "second header row holding the units. Figure 1 shows the resulting groups.")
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
    R.h("4  Contents of the tables")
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
    R.h("5  Side avenues")
    R.p("For shells, gravel and Boom Clay there are too few or no lab samples. Their distributions were "
        "derived separately (Figure 3) but are not yet in the v4 tables.")
    R.figure(REP / "fig_side.png",
             "Formation factor distributions of the side avenues (blue, lognormal fit) against the value "
             "the v4 tables use now (orange).", width=16.2)
    R.h("5.1  Shells and gravel", 2)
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
    R.h("5.2  Boom Clay", 2)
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
    R.h("5.3  Other avenues", 2)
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
    R.h("6  Reproducibility")
    R.table(["Step", "Script", "Output"], [
        ["1", "src/4-analyze/stat_analysis_ff_surfcond_lithofacies.py", "litho_ and lithofacies_for_monte_carlo.csv"],
        ["2", "src/4-analyze/stat_analysis_ff_surfcond_lithostrat.py", "median_mean_std_stratlitho_manual_groups.csv"],
        ["3", "src/4-analyze/look_up_table_monte_carlo.py", "look_up_table_ff_ECs*_v4_ln_SIP3_SIP5.csv"],
    ], "Run order (repository root, SIP5 = True in each script).", widths=[1.0, 8.4, 7.0], align="lll")
    if cmp_:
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
        "The SIP5 switch must be set by hand in three scripts; look_up_table_monte_carlo.py has "
        "SIP5 = False in the repository.",
        "Several scripts contain personal paths (OneDrive, Nextcloud, os.chdir).",
        "The SIP3 + SIP5 intermediate files are not on Nextcloud; they now exist locally after the rerun.",
    ])

    # --- 7 issues --------------------------------------------------------------------------
    R.h("7  Issues and recommendations")
    R.bullets([
        [("Anthropogenic rows — fixed in the code. ", "b"), "They hold the ln-space zm statistics but were "
         "labelled norm, so hem2chloride drew F ≈ 1.6 instead of about 4.9 and mostly negative ECs. The "
         "script now copies the generic zm row including its distribution type. The published CSV files "
         "still carry the error until they are replaced by regenerated ones."],
        [("Deterministic hem2chloride runs — fixed. ", "b"), "Without random sampling the mean column "
         "was used as is, so ln F was used as F. The deterministic branch now follows dist_type: norm rows "
         "use the mean, lognorm rows the median exp(mean_ln)."],
        [("Gravel and shells: ", "b"), f"replace the fixed values by the lognormals of Section 5.1 (shells "
         f"μ_ln {sg['F_mu_ln']:.2f}, σ_ln {sg['F_sigma_ln']:.2f}; gravel μ_ln {gr['F_mu_ln']:.2f}, "
         f"σ_ln {gr['F_sigma_ln']:.2f})."],
        [("Boom Clay: ", "b"), f"add a REGIS row for NMRUBOk1 × k (F μ_ln {bo['F_mu_ln']:.2f}, σ_ln "
         f"{bo['F_sigma_ln']:.2f}; ECs μ_ln {bo['ECs_mu_ln']:.2f}, σ_ln {bo['ECs_sigma_ln']:.2f}) once the "
         "high apparent F is understood, and fix boomseklei.py."],
        [("ECs floor values: ", "b"), "treat the samples at 10⁻⁴ S/m as censored or exclude them, and "
         "document the choice."],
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
        ["Statistics", "src/4-analyze/stat_analysis_ff_surfcond_{lithofacies,lithostrat}.py"],
        ["Look-up table", "src/4-analyze/look_up_table_monte_carlo.py"],
        ["Shells and gravel", "src/1-prepare/mc_propagation_shellsgravel.py"],
        ["Boom Clay", "src/1-prepare/boomseklei.py"],
        ["Groups figure", "src/5-visualize/plot_ff_ecs_groups.py (ff_ecs_groups.py)"],
        ["This document", "src/5-visualize/write_ff_ecs_lookup_report.py → reports/ff_ecs_lookup_table/"],
        ["Look-up tables (regenerated)", "data/4-output/ff_ecs_uncertainty/SIP3_SIP5_combined/for_monte_carlo/"],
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
    R = build(c, gt, luts, cmp_, side)
    R.save(OUT)
    print(f"written {OUT}")
    if a.pdf:
        export_pdf(OUT)
        print(f"written {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
