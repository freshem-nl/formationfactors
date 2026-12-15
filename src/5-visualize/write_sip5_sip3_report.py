"""Technical note: SIP5 (Revil 2016/2017) against SIP3 (2023) formation factor and surface conductivity.

Covers near-duplicate SIP5 samples and measurement error, the salinity steps and sample preparation of both data sets
(from the lab reports and papers in docs/), the raw in-phase conductivities at equal pore-water conductivity, and
refits with varying fit types and with suspect salinity steps left out.

Uses src/4-analyze/sip5_duplicates_measurement_error.py and src/4-analyze/sip5_refit_sip3_salinities.py. Writes
reports/sip5_sip3_comparison/sip5_sip3_report.docx and the figures; --pdf also writes the PDF with Microsoft Word.

    python src/5-visualize/write_sip5_sip3_report.py [--pdf]
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "5-visualize"))
sys.path.insert(0, str(ROOT / "src" / "4-analyze"))
from docx.shared import Pt  # noqa: E402
from docx_report import ACCENT, Report, add_field, fmt  # noqa: E402
from style_colors import LITHO_COLOR, MARKER_EDGE  # noqa: E402

dup = importlib.import_module("sip5_duplicates_measurement_error")
ref = importlib.import_module("sip5_refit_sip3_salinities")

REP = ROOT / "reports" / "sip5_sip3_comparison"
OUT = REP / "sip5_sip3_report.docx"
LITHOS = ["k", "kz", "v", "zf", "zm"]
LITHO_NAME = {"k": "clay", "kz": "sandy clay / clayey sand", "v": "peat", "zf": "fine sand", "zm": "medium sand",
              "z": "sand", "zg": "coarse sand"}
# variants shown in the comparison: (data, set, fit, label)
VARIANTS = [
    ("SIP3", "published", "published", "SIP3 published (log fit, 3 steps)"),
    ("SIP3", "all", "lin", "SIP3 linear fit, 3 steps"),
    ("SIP3", "no_first", "log", "SIP3 without the lowest step"),
    ("SIP3", "no_first_hi", "log", "SIP3 0.9 + 9 only (1/10 S/m set)"),
    ("SIP5", "published", "published", "SIP5 published"),
    ("SIP5", "all", "lin", "SIP5 linear, all 6 steps"),
    ("SIP5", "all", "log", "SIP5 log, all 6 steps"),
    ("SIP5", "report4", "lin", "SIP5 linear, 0.031–4.17"),
    ("SIP5", "no_mid", "log", "SIP5 log, without intermediate"),
    ("SIP5", "sip3like", "log", "SIP5 log, steps closest to SIP3"),
    ("SIP5", "no_low", "lin", "SIP5 linear, 1.04–14.0"),
    ("SIP5", "no_low", "log", "SIP5 log, 1.04–14.0"),
    ("SIP5", "p1_10", "log", "SIP5 1.04 + 9.78 only"),
    ("SIP5", "p4_14", "log", "SIP5 log, 4.17–14.0"),
]
DOCS = {
    "rep16": "Revil, A. (2016). Final report on the electrical conductivity and induced polarization of 72 core "
             "samples for Deltares (docs/Report Revil final.docx), section 3.2.",
    "mail16": "Questions to and answers by A. Revil, October–December 2016 (docs/questions_revil.docx).",
    "wrr17": "Revil, A., et al. (2017). Complex conductivity of soils. Water Resources Research, "
             "doi:10.1002/2017WR020655 (docs/Reviletal___2017___Water_Resources_Research.pdf), p. 10.",
    "sl23": "Richard, J., Ghorbani, A., Revil, A., Vaudelet, P. (2023). Spectral induced polarization analysis of "
            "core samples, meeting of 12 July 2023 (docs/2023-07-12-RICHARD-et-al-DELTARES-V5.pdf), slides 3–5.",
    "geo24": "Induced polarization of clay-rich materials. 6. The case of soils and unconsolidated sediments. "
             "Geophysics manuscript GEO-2024-0846, proof (docs/GEO-2024-0846_Proof_hi.pdf), pp. 16–18.",
}


# ---------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------

def _style(ax):
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def fig_raw(pts, path):
    """sigma' against sigma_w per lithoclass: SIP3 points and SIP5 sample curves."""
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 8.2), sharex=True, sharey=True)
    for ax, li in zip(axs.flat, ["k", "kz", "zf", "zm"]):
        p3 = pts[(pts["data"] == "SIP3") & (pts["litho"] == li)]
        for sset, mk in [("0.13/0.9/9", "o"), ("0.03/0.1/1", "s")]:
            q = p3[p3["salinity_set"] == sset]
            ax.scatter(q["w"], q["b"], s=10, marker=mk, color="#9a9a9a", alpha=0.55, lw=0,
                       label=f"SIP3, steps {sset} S/m")
        p5 = pts[(pts["data"] == "SIP5") & (pts["litho"] == li)]
        for _, g in p5.groupby("id"):
            g = g.sort_values("step")
            ax.plot(g["w"], g["b"], color=LITHO_COLOR[li], lw=0.8, alpha=0.8, zorder=3)
            ax.scatter(g.loc[g["step"] != 1, "w"], g.loc[g["step"] != 1, "b"], s=16, color=LITHO_COLOR[li],
                       edgecolor=MARKER_EDGE, lw=0.4, zorder=4)
            ax.scatter(g.loc[g["step"] == 1, "w"], g.loc[g["step"] == 1, "b"], s=22, facecolor="white",
                       edgecolor="k", lw=0.8, zorder=5)
        x = np.array([0.02, 20])
        ax.plot(x, x, "--", color="#555555", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{li} ({LITHO_NAME[li]}): SIP5 n = {p5['id'].nunique()}, SIP3 n = {p3['id'].nunique()}",
                     fontsize=10)
        _style(ax)
    for ax in axs[1]:
        ax.set_xlabel("pore-water conductivity σw (S/m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("in-phase conductivity σ′ at 1 Hz (S/m)")
    h = [plt.Line2D([], [], marker="o", ls="", color="#9a9a9a", label="SIP3, steps ≈0.13 / 0.9 / 9 S/m"),
         plt.Line2D([], [], marker="s", ls="", color="#9a9a9a", label="SIP3, steps ≈0.03 / 0.1 / 1 S/m"),
         plt.Line2D([], [], marker="o", color="#c8a000", mec=MARKER_EDGE, label="SIP5 sample (colour: lithoclass)"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec="k", label="SIP5 intermediate (vacuum) step"),
         plt.Line2D([], [], ls="--", color="#555555", label="σ′ = σw")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_ratio(bulk, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for li in ["k", "kz", "v", "zf", "zm"]:
        b = bulk[(bulk["litho"] == li) & bulk["ratio"].notna()]
        w = np.sqrt(b["w_SIP3"] * b["w_SIP5"])
        ax.plot(w, b["ratio"], "-o", color=LITHO_COLOR[li], mec=MARKER_EDGE, lw=1.6, ms=6, label=li)
    ax.axhline(1, color="#555555", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 8])
    ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_xlabel("pore-water conductivity σw (S/m, geometric mean of the two bin medians)")
    ax.set_ylabel("median σ′ SIP5 / median σ′ SIP3")
    ax.legend(title="lithoclass", fontsize=8.5, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def pick_examples(s5, fits):
    """One SIP5 sample per lithoclass with a published ECs near the lithoclass median."""
    pub = fits[(fits["data"] == "SIP5") & (fits["set"] == "published")].set_index("id")
    out = []
    for li in ["k", "kz", "zf", "zm"]:
        s = s5[(s5["litho"] == li) & s5["raw"].notna()]
        e = pub.loc[s["id"], "ECs"]
        out.append(s.loc[s["id"].isin([(e - e.median()).abs().idxmin()])].iloc[0])
    return out


def fig_examples(examples, path):
    lines = [("all", "lin", "linear, all 6", "#1c5cab", "-"), ("all", "log", "log, all 6", "#d62728", "-"),
             ("no_low", "log", "log, 1.04–14.0", "#2ca02c", "--"), ("p1_10", "log", "1.04 + 9.78", "#9467bd", ":")]
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.2))
    for j, r in enumerate(examples):
        w, b = r["raw"][:, 0], r["raw"][:, 1]
        for i, (ax, xmax) in enumerate(zip(axs[:, j], [15, 1.2])):
            x = np.linspace(0, xmax, 200)
            for s, fit, lab_, col, ls in lines:
                idx = ref.SIP5_SETS[s][0]
                F, E = ref.FITS[fit](w[idx], b[idx])
                ax.plot(x, x / F + E, ls=ls, color=col, lw=1.3, label=f"{lab_}: F {F:.1f}, ECs {E:.3f}")
            k = np.arange(len(w)) != 1
            ax.scatter(w[k], b[k], color=LITHO_COLOR[r["litho"]], edgecolor=MARKER_EDGE, s=30, zorder=5)
            ax.scatter(w[~k], b[~k], facecolor="white", edgecolor="k", s=34, zorder=5)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, (x / 1).max() / 2.5 if i == 0 else max(b[w <= xmax].max() * 1.3, 0.1))
            ax.set_ylim(bottom=0)
            _style(ax)
            if i == 0:
                ax.set_title(f"{r['code']} ({r['litho']})\n{r['tag_2017']}", fontsize=9)
                ax.legend(fontsize=6.3, frameon=False, loc="upper left")
            ax.set_xlabel("σw (S/m)", fontsize=9)
        axs[0, j].set_ylim(0, b.max() * 1.15)
    axs[0, 0].set_ylabel("σ′ (S/m), full range")
    axs[1, 0].set_ylabel("σ′ (S/m), σw ≤ 1.2 S/m")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_variants(summary, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True)
    ys = np.arange(len(VARIANTS))[::-1]
    for ax, col, xl in [(axs[0], "ECs_gm", "geometric mean ECs (S/m)"), (axs[1], "F_gm", "geometric mean F (–)")]:
        for y, (data, s, fit, _) in zip(ys, VARIANTS):
            if data == "SIP3":
                ax.axhspan(y - 0.5, y + 0.5, color="#eef2f8", lw=0)
            for k, li in enumerate(LITHOS):
                q = summary[(summary["data"] == data) & (summary["set"] == s) & (summary["fit"] == fit)
                            & (summary["litho"] == li)]
                if len(q):
                    ax.scatter(q[col], y + (k - 2) * 0.12, color=LITHO_COLOR[li], edgecolor=MARKER_EDGE, s=38,
                               zorder=3, label=li if y == ys[0] else None)
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        _style(ax)
    axs[0].set_yticks(ys)
    axs[0].set_yticklabels([v[3] for v in VARIANTS], fontsize=8.5)
    axs[0].set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    axs[0].set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    axs[1].set_xticks([2, 3, 4, 5, 6, 8])
    axs[1].set_xticklabels(["2", "3", "4", "5", "6", "8"])
    h, lab_ = axs[0].get_legend_handles_labels()
    fig.legend(h, lab_, title="lithoclass", fontsize=8.5, frameon=False, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_pairs(d, path):
    adj = d["adjacent"]
    lf, le = d["litho_pairs"]
    sets = [("twins\n(SIP3, same core)", np.abs(d["twin_dlnF"]), np.abs(d["twin_dlnE"])),
            ("adjacent SIP5\n(≤0.5 m, same unit)", adj["dlnF"], adj["dlnE"]),
            ("SIP5, same litho,\nother borehole", lf, le)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    rng = np.random.default_rng(1)
    for ax, k, title in [(axs[0], 1, "|Δ ln F|"), (axs[1], 2, "|Δ ln ECs|")]:
        data = [s[k] for s in sets]
        ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": "k"})
        for i, v in enumerate(data):
            v = np.asarray(v)
            if len(v) > 300:
                v = rng.choice(v, 300, replace=False)
            ax.scatter(i + 1 + rng.uniform(-0.15, 0.15, len(v)), v, s=7, alpha=0.45, color="#1c5cab", lw=0)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([s[0] for s in sets], fontsize=8)
        ax.set_title(title, fontsize=10)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------
# report
# ---------------------------------------------------------------------

def val(summary, data, s, fit, li, col):
    q = summary[(summary["data"] == data) & (summary["set"] == s) & (summary["fit"] == fit) & (summary["litho"] == li)]
    return q[col].iloc[0] if len(q) else np.nan


def build(d, r, figs):
    R = Report()
    S = r["summary"]
    bulk = r["bulk"]
    err = d["error"].set_index("var")
    adj = d["adjacent"]

    def ratio(li, lo, hi):
        b = bulk[(bulk["litho"] == li) & bulk["ratio"].notna()]
        b = b[(b["w_SIP5"] > lo) & (b["w_SIP5"] < hi)]
        return b["ratio"].iloc[0] if len(b) else np.nan

    def ecs(data, s, fit, li):
        return val(S, data, s, fit, li, "ECs_gm")

    def F(data, s, fit, li):
        return val(S, data, s, fit, li, "F_gm")

    # --- title -------------------------------------------------------------------------------
    t = R.doc.add_paragraph()
    t.paragraph_format.space_before = Pt(60)
    run = t.add_run("SIP5 against SIP3: duplicates, salinity steps and fits")
    run.bold, run.font.size, run.font.color.rgb = True, Pt(22), ACCENT
    R.p("Why the 2016 SIP5 surface conductivity is several times the 2023 SIP3 value, and what to use in the "
        "look-up tables", size=13)
    R.p("FRESHEM-NL — formation factors — technical note", size=11, italic=True)
    R.p(f"{date.today().isoformat()}", size=11, italic=True)
    R.p("")
    k5, k3 = ecs("SIP5", "published", "published", "k"), ecs("SIP3", "published", "published", "k")
    m5, m3 = ecs("SIP5", "published", "published", "zm"), ecs("SIP3", "published", "published", "zm")
    main4 = ["k", "kz", "zf", "zm"]
    same_steps = [ecs("SIP5", "p1_10", "log", li) / ecs("SIP3", "no_first_hi", "log", li) for li in main4]
    nolow_pub = [ecs("SIP5", "no_low", "log", li) / ecs("SIP5", "published", "published", li) for li in main4]
    nolow_ecs = [ecs("SIP5", "no_low", "log", li) for li in main4]
    f_hi = {li: [F("SIP5", s, fit, li) for s, fit in [("no_low", "lin"), ("no_low", "log"), ("p1_10", "log"),
                                                         ("p1_4_10", "lin"), ("p1_4_10", "log"), ("p4_14", "lin"),
                                                         ("p4_14", "log")]] for li in main4}
    f_spread = max(max(v) / min(v) - 1 for v in f_hi.values())
    f_vs3 = {li: F("SIP5", "no_low", "log", li) / F("SIP3", "published", "published", li) - 1 for li in main4}
    n3_floor = S[(S["data"] == "SIP3") & (S["set"] == "no_first_hi") & S["litho"].isin(LITHOS)]
    n3_floor = (int(n3_floor["n_floor"].sum()), int(n3_floor["n"].sum()))
    f_text = (f"close to SIP3 in sandy clay and fine sand ({100 * f_vs3['kz']:+.0f} and {100 * f_vs3['zf']:+.0f} %) "
              f"but higher in clay ({100 * f_vs3['k']:+.0f} %) and medium sand ({100 * f_vs3['zm']:+.0f} %)")
    R.box("Summary", [
        [("Question: ", "b"), "the 72 SIP5 samples (Revil, measured in 2016) fill gaps in the SIP3 data (2023) of "
         "the look-up tables. Their surface conductivity ECs is several times that of SIP3 in the same lithoclass "
         f"(clay {k5:.2f} against {k3:.3f} S/m, medium sand {m5:.2f} against {m3:.3f} S/m). Are the SIP5 samples "
         "duplicates, and is the gap a matter of fit or of measurement?"],
        [("Duplicates: ", "b"), "no two SIP5 samples share a depth interval, but 17 pairs are adjacent samples of the "
         "same unit and lithoclass. Their ECs differs as much as a repeated measurement "
         f"(σ ln {err.loc['lnE', 'sd_adjacent_sip5']:.2f} against {err.loc['lnE', 'sd_meas']:.2f}). Measurement error "
         "is small next to the spread within a lithoclass, so duplication is a minor issue. One sample "
         "(B48B9742, 2.6 m) is physically impossible (F below 1/porosity) and should be excluded."],
        [("Raw data: ", "b"), "at the same pore-water conductivity, SIP5 samples conduct "
         f"{ratio('k', 0.02, 0.045):.0f}–{ratio('kz', 0.02, 0.045):.0f} times more than SIP3 at 0.03 S/m, "
         "1.5–2 times more at 1 S/m and about the same at 9–10 S/m. The gap is in the measurements, not in the fit."],
        [("Fits: ", "b"), "leaving out the low and intermediate SIP5 steps, or fitting in log space as SIP3 does, "
         f"does not close the gap: without the suspect steps SIP5 ECs is {min(nolow_ecs):.2f}–{max(nolow_ecs):.2f} "
         f"S/m in clay, sandy clay and sand, at least {min(same_steps):.0f}–{max(same_steps):.0f} times SIP3 fitted on "
         f"the same two steps. SIP5 F is then stable within about {100 * f_spread:.0f} % between fits, and {f_text}."],
        [("Cause: ", "b"), "the lab procedures differ. SIP5 was first saturated at 0.53 S/m and taken down to "
         "0.031 S/m by diffusion only, and the later steps had 2–6 weeks; SIP3 went upward only, with 4 weeks per "
         "step, and its lowest step is the measured water in equilibrium with the sample. Residual salt explains the "
         "high SIP5 conductivity at low salinity (interpretation, not stated by the lab)."],
        [("Advice: ", "b"), "do not use SIP5 ECs. Use SIP5 for F only, refitted on 1.04–14.0 S/m, or leave SIP5 "
         "out; exclude B48B9742 2.6 m. Ask the lab the questions in section 7."],
    ])
    R.page_break()
    R.p(("Contents", "b"), size=13)
    add_field(R.doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
    R.page_break()

    # --- 1 introduction -------------------------------------------------------------------
    R.h("1  Introduction")
    R.p("The look-up tables of formation factor F and surface conductivity ECs used by hem2chloride are based on the "
        "SIP3 lab measurements of the 2023 sampling campaign (three salinities, Revil and co-workers, lab table "
        "20260304_tbl20_WPchloride_FFdata.xlsx). Where a sample has no SIP3 result, the SIP5 result is used: these are "
        "72 samples from 9 boreholes in Zeeland measured by Revil in 2016 (data_sampling_surface_conductance_"
        "results2JD.xlsx). The look-up table report already noted that SIP5 ECs is 3 to 67 times SIP3 ECs in the "
        "same lithoclass and facies. This note examines three questions:")
    R.bullets(["Are SIP5 samples so close in location and geology that they are duplicates, and is the measurement "
               "error large compared with the spread of the data set? (section 2)",
               "How do the lab procedures of SIP5 and SIP3 differ? (section 3)",
               "Do the raw SIP5 conductivities differ from SIP3, and how much do the fit type and the choice of "
               "salinity steps change F and ECs? (sections 4 and 5)"])
    R.p("All statistics are in ln-space and use the samples of the look-up table scripts (grouping_explorer.lab."
        "samples, default options: disturbed and unpaired in-situ samples, SIP5 where SIP3 ECs is missing, ECs at "
        "the 10⁻⁴ S/m floor treated as missing). Geometric means are reported. Lithoclasses: k clay, kz sandy clay "
        "and clayey sand, v peat, zf fine sand, zm medium sand.")

    # --- 2 duplicates -----------------------------------------------------------------------
    R.h("2  Near-duplicates and measurement error")
    R.h("2.1  Which SIP5 samples are close", 2)
    nb = d["neighbours"]
    R.p(f"The 9 SIP5 boreholes form four clusters. The nearest SIP3 borehole is at least "
        f"{d['nearest_sip3_m'].min() / 1000:.1f} km away. Within the clusters boreholes are 0.5–1.7 km apart, except "
        f"B48B9744 and B48B9745 ({nb[(nb.borehole == 'B48B9744') & (nb.neighbour == 'B48B9745')].distance_m.iloc[0]} m "
        "apart, both in the same NAWA sand sequence). No two samples share a depth interval, but 17 pairs are adjacent "
        "samples of the same stratigraphic unit and lithoclass in one borehole, at most 0.5 m apart (Table 1).")
    rows = [[a.borehole, a.lithostrat, a.interval_1, a.interval_2, fmt(a.gap_m, 1), f"{a.F_1:.2f} / {a.F_2:.2f}",
             f"{a.ECs_1:.3f} / {a.ECs_2:.3f}", fmt(a.dlnF), fmt(a.dlnE)] for a in adj.itertuples()]
    R.table(["Borehole", "Unit-litho", "Interval 1 (m)", "Interval 2 (m)", "Gap (m)", "F", "ECs (S/m)", "|Δln F|",
             "|Δln ECs|"], rows, "Adjacent SIP5 samples of the same unit and lithoclass (published SIP5 values).",
            widths=[2.0, 1.8, 1.7, 1.7, 1.1, 2.0, 2.4, 1.4, 1.5], size=8,
            note="B48B9742 2.6–3.0 m (NIHO-v) has F = 1.44 at porosity 0.45, below the lower bound 1/φ ≈ 2.2; in "
                 "Revil's sheet its code carries the tag of another sample (B02_E). It is a mix-up and should be "
                 "excluded.")
    R.h("2.2  Measurement error against the spread", 2)
    R.p("Measurement error is estimated from 70 SIP3 in-situ/disturbed twins (same core and depth, measured twice) as "
        "the standard deviation of the ln difference divided by √2. It includes sample preparation, so it is an upper "
        "bound for the lab error. Table 2 compares it with the spread between adjacent SIP5 samples, within one "
        "borehole and unit, and within a lithoclass; Figure 1 shows the pair differences.")
    icc = d["icc"]
    sd_lit = icc[(icc["set"] == "all")].groupby("var")["sd_total"].agg(["min", "max"])
    R.table(["", "Twins (meas. error)", "Adjacent SIP5 pairs", "Within borehole + unit, SIP5", "Idem, SIP3",
             "Within lithoclass"],
            [["ln F", fmt(err.loc["lnF", "sd_meas"]), fmt(err.loc["lnF", "sd_adjacent_sip5"]),
              fmt(err.loc["lnF", "sd_within_bh_SIP5"]), fmt(err.loc["lnF", "sd_within_bh_SIP3"]),
              f"{sd_lit.loc['lnF', 'min']:.2f}–{sd_lit.loc['lnF', 'max']:.2f}"],
             ["ln ECs", f"{err.loc['lnE', 'sd_meas']:.2f} (robust {err.loc['lnE', 'sd_meas_robust']:.2f})",
              fmt(err.loc["lnE", "sd_adjacent_sip5"]), fmt(err.loc["lnE", "sd_within_bh_SIP5"]),
              fmt(err.loc["lnE", "sd_within_bh_SIP3"]),
              f"{sd_lit.loc['lnE', 'min']:.2f}–{sd_lit.loc['lnE', 'max']:.2f}"]],
            "Standard deviations in ln-space.", widths=[1.6, 2.9, 2.6, 3.2, 2.1, 2.4], size=8.5)
    R.figure(figs["pairs"], "Absolute ln differences of F (left) and ECs (right) between twins (repeat measurement), "
             "adjacent SIP5 samples and SIP5 samples of the same lithoclass in other boreholes.", width=15.5)
    R.bullets([
        "Measurement error explains only about 5–20 % of the variance within a lithoclass.",
        "Adjacent SIP5 samples differ in F somewhat more than repeats (0.14 against 0.10), so they carry some "
        "information; their ECs differs no more than a repeat (0.39 against 0.37).",
        "SIP5 ECs has hardly any borehole effect (intra-class correlation 0 in every lithoclass) and a narrow range "
        "(0.1–0.7 S/m). SIP3 boreholes cluster more strongly (ICC 0.3–1.0), so clustering is not specific to SIP5.",
    ])
    gs = d["group_stats"]
    rows = []
    for g in ["k", "kz", "zf", "zm", "k-marien", "zm-eolisch"]:
        q = gs[gs["group"] == g].set_index("variant")
        rows.append([g] + [fmt(np.exp(q.loc[v, "mean_lnE"]), 3) for v in
                           ["all", "collapse_borehole", "collapse_site", "no_sip5"]])
    R.table(["Group", "All samples", "SIP5 averaged per borehole + unit", "Idem, per site", "Without SIP5"], rows,
            "Effect of averaging SIP5 near-duplicates on the geometric mean ECs (S/m) of the table groups.",
            widths=[2.4, 2.6, 4.0, 2.8, 2.8], size=8.5)
    R.p("Averaging the SIP5 near-duplicates lowers group ECs by 1.1–1.5 times; dropping SIP5 lowers it 1.6–2.4 "
        "times. How SIP5 is treated therefore matters much more than duplication. If duplicates are averaged, SIP3 "
        "should be treated the same way.")

    # --- 3 methods ---------------------------------------------------------------------------
    R.h("3  Lab procedures of SIP5 and SIP3")
    R.p("Table 4 compares the procedures as described in the lab documents. Sources are listed in section 8; "
        "statements are paraphrased.")
    R.table(["", "SIP5 (measured 2016)", "SIP3 (measured 2023)"], [
        ["First saturation", "Dried, vacuum-saturated with degassed NaCl brine, about 15 samples per container. "
         "Report and e-mail: at the intermediate salinity 0.526 S/m [1, 2]. The paper states that the lowest "
         "salinity came first [3].",
         "Dried (45 °C, 24 h), vacuum-saturated, then 3 weeks submerged. Manuscript: NaCl 0.1 S/m, 0.03 S/m for "
         "coarse sand [5]. Slides: distilled water, beaker water ≈ 0.1 S/m after 2 weeks [4]."],
        ["Order of steps", "0.526 → 0.031 (downward) → 1.04 → 4.17 → 9.78 → 14.0 S/m [1, 2]",
         "Upward only: first level → 1 → 10 S/m; coarse sand → 0.1 → 1 S/m [5]"],
        ["Later steps", "Diffusion in a large tank, solution changed regularly [1]", "Idem [5]"],
        ["Time per step", "\"Several weeks\"; dates: 27 June, 8 Aug, 5 Sep, 18 Sep 2016 (≈6, 4 and 2 weeks); "
         "equilibrium checked on a few samples by repeated spectra [1]", "4 weeks per step [5]"],
        ["Intermediate step", "σw varies per sample (0.14–0.75 S/m): samples released salt into the containers. "
         "Revil advises to skip this step [2]", "–"],
        ["Low salinity", "Revil: equilibrium at low salinity takes very long [2]",
         "Lowest σw is the measured water around the samples (0.025–0.25 S/m) [4]"],
        ["Points in fit", "4 in the report (0.031–4.17); 6 in the raw files", "3"],
        ["Fit", "Linear model σ′ = σw/F + σs [1]", "Same model, fitted in log-log space [5]"],
        ["σ′", "In-phase at 1 Hz, 25 °C (2 %/°C) [1]", "In-phase at 1 Hz, 25 °C [5]"],
        ["Cell constant", "16.5 m⁻¹ [1]", "8.6 m⁻¹ [5]"],
    ], "Lab procedures. Numbers in brackets refer to the sources in section 8.", widths=[2.6, 7.0, 6.8], size=8,
        align="lll")
    R.p("Frequency, temperature correction and electrical model are the same, so they cannot explain the gap. The "
        "differences are the downward step to the lowest SIP5 salinity, the shorter equilibration of the SIP5 "
        "steps, the intermediate SIP5 step, the fit space, and for SIP3 the different steps for coarse sand. The "
        "documents contradict each other on two points: the 2017 paper places the lowest salinity first (report and "
        "e-mail: 0.526 S/m first), and the 2017 paper lists other salinities (0.031, 0.53, 1.15, 5.7, 14.7, 22 S/m) "
        "than the raw files. For SIP3 the slides say distilled water and the manuscript 0.1 S/m NaCl.")
    R.p("The lab table confirms the two SIP3 salinity sets: 0.03/0.1/1 S/m is used mostly for medium and coarse sand "
        "(zm 79 of 125, zg 46 of 65 samples), which roughly matches the coarse-sand group of the lab; it is not "
        "identical to the GeoTOP lithoclasses.")

    # --- 4 raw data ------------------------------------------------------------------------
    R.h("4  Raw conductivities at the same pore-water conductivity")
    R.p(f"The raw SIP5 data (σw and σ′ at 1 Hz per step) are in data/1-external/revil/data/<code>.txt; "
        f"{r['n_raw']} of the 72 samples have a file (missing: {', '.join(r['missing_raw']['code'])}). All files have "
        "the same six steps: 0.031, the intermediate step, 1.04, 4.17, 9.78 and 14.0 S/m. Figure 2 shows them with "
        "the SIP3 points of the same lithoclass; Figure 3 and Table 5 give the ratio of the median σ′.")
    R.figure(figs["raw"], "In-phase conductivity against pore-water conductivity. Grey: SIP3 samples. Coloured "
             "lines: SIP5 samples, open circles the intermediate (vacuum-saturation) step.", width=16)
    R.figure(figs["ratio"], "Ratio of the median σ′ of SIP5 and SIP3 per lithoclass and σw bin.", width=13.5)
    bins = [(0.02, 0.045, "≈0.03"), (0.2, 0.7, "0.2–0.7"), (0.7, 1.2, "≈1"), (1.2, 5, "≈4.2"), (5, 11, "≈9–10")]
    rows = [[li] + [fmt(ratio(li, lo, hi)) for lo, hi, _ in bins] for li in LITHOS]
    R.table(["Lithoclass"] + [f"σw {b[2]} S/m" for b in bins], rows,
            "Median σ′ of SIP5 divided by that of SIP3 at the same σw.", widths=[2.2] + [2.6] * 5, size=8.5)
    R.bullets([
        "At about 9–10 S/m the two data sets agree within a factor 0.7–1.5, so F is comparable.",
        "At 0.03 S/m SIP5 conducts 2.8–8 times more than SIP3 (peat excepted); at 1 S/m still 1.5–2 times more.",
        f"In {r['n_nonmonotonic']} of {r['n_raw']} SIP5 samples σ′ does not rise steadily with σw, mostly because σ′ at "
        "the intermediate step exceeds σ′ at 1.04 S/m. In most samples σ′ at 0.031 S/m is several times σw itself "
        "(median 5.7).",
    ])
    R.p(("Interpretation. ", "b"), "The excess is largest in sandy clay, clay and fine sand, smaller in medium sand "
        "and absent in peat at the lowest step, and it decreases with salinity. "
        "This fits pore water that was not fully replaced at the low steps: after the 0.526 S/m saturation, salt from "
        "the brine and from the soil itself remained when the samples were taken down to 0.031 S/m by diffusion. It "
        "does not explain the excess of 1.5–2 at 1 S/m; incomplete equilibration of the upward steps would lower σ′ "
        "at the higher steps instead. The documents do not resolve this (this is an interpretation, not a lab "
        "statement).")

    # --- 5 fits ------------------------------------------------------------------------------
    R.h("5  Refits with varying fit types and salinity steps")
    R.h("5.1  Variants", 2)
    R.p("Each sample is refitted with the linear model σ′ = σw/F + σs, linearly and in log space, ln σ′ = ln(σw/F + "
        "σs), the latter as for SIP3. The log fit reproduces the published SIP3 values (F within 2 % for 90 % of "
        "the samples; the rest are mainly samples at the ECs floor); a linear fit does not (17 %). For SIP5 the "
        "following point sets are fitted:")
    R.table(["Set", "Steps (S/m)", "Rationale"], [
        ["all", "0.031, intermediate, 1.04, 4.17, 9.78, 14.0", "all data"],
        ["report4", "0.031, intermediate, 1.04, 4.17", "the four steps of the 2016 report"],
        ["no_mid", "without the intermediate step", "suspect step (Revil: skip it)"],
        ["sip3like", "closest to 0.13 / 0.9 / 9", "same range as most SIP3 samples"],
        ["no_low", "1.04, 4.17, 9.78, 14.0", "without both suspect low steps"],
        ["p1_10", "1.04, 9.78", "same steps as SIP3 (1 and 10 S/m), exact two-point line"],
        ["p4_14", "4.17, 9.78, 14.0", "high salinities only"],
    ], "SIP5 point sets.", widths=[2.0, 6.0, 8.4], size=8.5, align="lll")
    R.p("For SIP3 the published values (log fit, three steps), a linear fit of the three steps and a fit without the "
        "lowest step are compared. A fit with F ≤ 0 failed; an ECs ≤ 10⁻⁴ S/m is at the floor and treated as "
        "missing. Figure 4 shows four SIP5 samples with typical published ECs and four of the fits.")
    R.figure(figs["examples"], "Four SIP5 samples (one per lithoclass, published ECs near the lithoclass median) "
             "with four fits. Top: full range; bottom: σw ≤ 1.2 S/m. Open circle: intermediate step.", width=16.4)
    R.h("5.2  Results per lithoclass", 2)
    R.figure(figs["variants"], "Geometric mean ECs (left) and F (right) per lithoclass for the fit variants. "
             "Shaded rows: SIP3.", width=16.4)
    rows = []
    for data, s, fit, label in VARIANTS:
        nf = S[(S["data"] == data) & (S["set"] == s) & (S["fit"] == fit) & S["litho"].isin(LITHOS)]
        rows.append([label] + [fmt(ecs(data, s, fit, li), 3) for li in LITHOS] +
                    [f"{int(nf['n_floor'].sum())} / {int(nf['n_failed'].sum())}"])
    R.table(["Variant"] + LITHOS + ["Floor / failed"], rows, "Geometric mean ECs (S/m) per lithoclass.",
            widths=[5.4, 1.6, 1.6, 1.6, 1.6, 1.6, 2.0], size=8)
    rows = [[label] + [fmt(F(data, s, fit, li)) for li in LITHOS] for data, s, fit, label in VARIANTS]
    R.table(["Variant"] + LITHOS, rows, "Geometric mean F per lithoclass.", widths=[5.4, 1.9, 1.9, 1.9, 1.9, 1.9],
            size=8)
    ag = r["agreement"].set_index(["set", "fit"])
    R.bullets([
        ["SIP5 ECs stays high in every variant. Without the suspect low steps (1.04–14.0 S/m, log fit) it is "
         f"{min(nolow_ecs):.2f}–{max(nolow_ecs):.2f} S/m in clay, sandy clay and sand, "
         f"{min(nolow_pub):.1f}–{max(nolow_pub):.1f} times the published value."],
        ["On the same two steps as SIP3 (SIP5 1.04 and 9.78 S/m, SIP3 0.9 and 9 S/m) SIP5 ECs is "
         f"{min(same_steps):.1f}–{max(same_steps):.1f} times SIP3. This is a lower bound: {n3_floor[0]} of the "
         f"{n3_floor[1]} SIP3 two-point fits have an intercept at or below the floor and are left out, which raises "
         "the SIP3 mean."],
        ["Log fits that include the 0.031 S/m step give much lower ECs in sand (zm "
         f"{ecs('SIP5', 'all', 'log', 'zm'):.3f} S/m) but also a low F (zm {F('SIP5', 'all', 'log', 'zm'):.1f} "
         f"against {F('SIP5', 'no_low', 'log', 'zm'):.1f} without the low steps): the log fit lets the low steps, which "
         "lie above the line through the other steps, pull the curve."],
        [f"Without the low steps SIP5 F hardly depends on the fit (within about {100 * f_spread:.0f} %). It is "
         f"{f_text}. The SIP5 boreholes are mostly in marine Holocene deposits (NAWA, NAWO) in Zeeland, so part of "
         "this may be geology rather than method."],
        [f"The published SIP5 values are best reproduced by a linear fit of the steps closest to SIP3 (median ratio "
         f"F {ag.loc[('sip3like', 'lin'), 'F_ratio_median']:.2f}, ECs {ag.loc[('sip3like', 'lin'), 'ECs_ratio_median']:.2f}) "
         "or of all six steps; no variant reproduces them exactly, so the published fit is not documented."],
        ["SIP3 depends on its steps too. A linear fit of the three steps gives similar F and ECs to the log fit "
         f"but {int(S[(S.data == 'SIP3') & (S.set == 'all') & (S.fit == 'lin')]['n_floor'].sum())} floor values "
         "instead of 23. Without the lowest step ECs changes by 0.7–1.5 times, but many two-point fits fall to the "
         "floor: SIP3 ECs is poorly constrained by the 1 and 10 S/m steps alone, and rests on the lowest step."],
    ])
    s3 = r["fits"][(r["fits"]["data"] == "SIP3")]
    rows = []
    for li in ["zf", "zm", "zg"]:
        for sset in ["0.13/0.9/9", "0.03/0.1/1"]:
            q = s3[(s3["litho"] == li) & (s3["salinity_set"] == sset)]
            if q["id"].nunique() < 3:
                continue
            row = [li, sset, str(q["id"].nunique())]
            for s, fit in [("published", "published"), ("no_first", "log")]:
                g = q[(q["set"] == s) & (q["fit"] == fit)]
                ok = g[g["status"] == "ok"]
                row += [fmt(ref.gm(ok["ECs"]), 3), fmt(ref.gm(g.loc[g["status"] != "failed", "F"]))]
            rows.append(row)
    R.table(["Litho", "SIP3 steps (S/m)", "n", "ECs published", "F published", "ECs without lowest", "F without lowest"],
            rows, "SIP3 sand per salinity set: geometric means of the published values and of the fit without the "
                  "lowest step.", widths=[1.4, 2.6, 1.0, 2.6, 2.2, 3.2, 2.8], size=8.5)

    # --- 6 conclusions ------------------------------------------------------------------------
    R.h("6  Conclusions and recommendations")
    R.bullets([
        [("Duplicates are a minor issue. ", "b"), "Adjacent SIP5 samples differ in ECs as much as repeats, but "
         "measurement error is small against the spread within a lithoclass. Averaging them changes group ECs by "
         "at most 1.5 times; if done, treat SIP3 the same way."],
        [("Exclude B48B9742 2.6 m. ", "b"), "Its F is below the physical lower bound."],
        [("SIP5 ECs is not comparable with SIP3. ", "b"), "The gap is in the raw conductivities at low and "
         "intermediate salinity, and survives every choice of fit and salinity steps. The likely cause is the "
         "procedure: a downward step to 0.031 S/m by diffusion and shorter equilibration."],
        [("Use SIP5 for F only, or not at all. ", "b"), "Refit F on 1.04–14.0 S/m (log and linear fits agree within "
         "5 %), and use SIP3 or the lithoclass statistic for ECs; or run the Monte Carlo with SIP3-only tables "
         "as well."],
        [("Check SIP3 sand. ", "b"), "SIP3 ECs of medium and coarse sand comes mostly from the 0.03–1 S/m steps, and "
         "SIP3 ECs in general rests on the lowest step; consider this when interpreting the very low sand ECs."],
    ])
    R.h("7  Questions for the lab")
    R.bullets(["Was 0.526 S/m indeed the first SIP5 saturation, followed by a downward step to 0.031 S/m (the 2017 "
               "paper says the lowest salinity came first)?",
               "How long was each SIP5 step equilibrated, and are the repeated spectra used to check equilibrium "
               "available?",
               "Which steps and which fit produced the published SIP5 F and ECs?",
               "Were the 2023 SIP3 samples first saturated with distilled water (slides) or with 0.1 S/m NaCl "
               "(manuscript), and is the first σw the water measured in equilibrium with the samples?",
               "Can a few SIP5 samples (clay and sand) be remeasured with the SIP3 protocol?"])

    # --- 8 sources ----------------------------------------------------------------------------
    R.h("8  Sources, scripts and outputs")
    R.bullets([f"[{i}] {DOCS[k]}" for i, k in enumerate(["rep16", "mail16", "wrr17", "sl23", "geo24"], start=1)],
              style="List Bullet")
    R.table(["Item", "Location"], [
        ["Duplicates and measurement error", "src/4-analyze/sip5_duplicates_measurement_error.py → "
         "data/4-output/sip5_duplicates/"],
        ["Refits and raw comparison", "src/4-analyze/sip5_refit_sip3_salinities.py → data/4-output/sip5_refit/"],
        ["This report", "src/5-visualize/write_sip5_sip3_report.py → reports/sip5_sip3_comparison/"],
        ["Raw SIP5 data", "data/1-external/revil/data/<code>.txt"],
        ["Lab table", "data/1-external/revil/20260304_tbl20_WPchloride_FFdata.xlsx"],
    ], "Scripts and outputs (repository formationfactors).", widths=[4.6, 11.8], size=8.5, align="ll")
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
    a = ap.parse_args()
    os.chdir(ROOT)
    REP.mkdir(parents=True, exist_ok=True)
    d = dup.compute()
    r = ref.compute()
    figs = {k: REP / f"fig_{k}.png" for k in ["pairs", "raw", "ratio", "examples", "variants"]}
    fig_pairs(d, figs["pairs"])
    fig_raw(r["points"], figs["raw"])
    fig_ratio(r["bulk"], figs["ratio"])
    fig_examples(pick_examples(r["s5"], r["fits"]), figs["examples"])
    fig_variants(r["summary"], figs["variants"])
    R = build(d, r, figs)
    R.save(OUT)
    print(f"written {OUT}")
    if a.pdf:
        export_pdf(OUT)
        print(f"written {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
