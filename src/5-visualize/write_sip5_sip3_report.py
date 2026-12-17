"""Technical note: SIP5 (Revil 2016/2017) against SIP3 (2023) formation factor and surface conductivity.

Covers near-duplicate SIP5 samples and measurement error, the salinity steps and sample preparation of both data sets
(from the lab reports and papers in docs/), the raw in-phase conductivities at equal pore-water conductivity,
refits with varying fit types and with suspect salinity steps left out, the effect of geology (origin of the
samples, NAWA / NAWO in Zeeland, smectite), porosity and the comparison per lithostratigraphic unit, and sample handling.

Uses src/4-analyze/sip5_duplicates_measurement_error.py, sip5_refit_sip3_salinities.py, sip5_geology_cec.py,
sip5_porosity_lithostrat.py and sip5_sample_handling.py. Writes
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
import matplotlib.ticker  # noqa: E402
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
geo = importlib.import_module("sip5_geology_cec")
por = importlib.import_module("sip5_porosity_lithostrat")
han = importlib.import_module("sip5_sample_handling")

REP = ROOT / "reports" / "sip5_sip3_comparison"
OUT = REP / "sip5_sip3_report.docx"
FN_LAND = ROOT / "data" / "1-external" / "3dchloride" / "3dchloride_depthfreshbrack_mMSL_filtered.tif"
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
AUTHORS = "Romee van Dam and Joost Delsman (Deltares)"
DOCS = {
    "rep16": "Revil, A. (2016). Final report on the electrical conductivity and induced polarization of 72 core "
             "samples for Deltares (docs/Report Revil final.docx), section 3.2, Figure 6 and Appendix A.",
    "mail16": "Questions to and answers by A. Revil, October–December 2016 (docs/questions_revil.docx).",
    "wrr17": "Revil, A., et al. (2017). Complex conductivity of soils. Water Resources Research, "
             "doi:10.1002/2017WR020655 (docs/Reviletal___2017___Water_Resources_Research.pdf), pp. 10–16.",
    "sl23": "Richard, J., Ghorbani, A., Revil, A., Vaudelet, P. (2023). Spectral induced polarization analysis of "
            "core samples, meeting of 12 July 2023 (docs/2023-07-12-RICHARD-et-al-DELTARES-V5.pdf), slides 3–5.",
    "geo24": "Induced polarization of clay-rich materials. 6. The case of soils and unconsolidated sediments. "
             "Geophysics manuscript GEO-2024-0846, proof (docs/GEO-2024-0846_Proof_hi.pdf), pp. 9–10, 14–18, 40, 43, Figure 12.",
    "gji26": "Richard, J., et al. (2026). Induced polarization of soils and unconsolidated sediments. Geophysical "
             "Journal International 245, doi:10.1093/gji/ggag067, pp. 7–8 and 18. Published version of [5].",
    "grif25": "Griffioen, J., Felder, M., Molenaar, N., Spijker, J., Hoving, A. (2025). Sediment mineralogy and "
              "geochemistry. In: Ten Veen, J.H., et al. (eds), Geology of the Netherlands, second edition, Amsterdam "
              "University Press, pp. 517–520.",
    "stib1869": "Breeuwsma, A. (1985). Kleimineralogische en chemische karakteristieken van zeeklei, rivierklei "
                "en beekklei. Stichting voor Bodemkartering, rapport 1869, Wageningen (edepot.wur.nl/505708), pp. 13, 20, 23, 25–26.",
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


REGION_COLOR = {"south-west": "#1c5cab", "rivers": "#7a7a7a", "west": "#2ca02c", "north": "#9467bd"}
SIP5_COLOR = "#d62728"


def fig_origin(g, path):
    """Boreholes of SIP3 (per region) and SIP5; land area from the extent of the national chloride model."""
    import rasterio
    bh = g["boreholes"]
    with rasterio.open(FN_LAND) as src:
        a = src.read(1, masked=True)
        land = np.where(np.ma.getmaskarray(a) | ~np.isfinite(a.filled(np.nan)), np.nan, 1.0)
        e = [v / 1000 for v in (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1, 1.15]})
    for ax in axs:
        ax.imshow(land, extent=e, cmap=matplotlib.colors.ListedColormap(["#e9e9e4"]), interpolation="nearest")
        for reg, c in REGION_COLOR.items():
            q = bh[~bh["sip5"] & (bh["region"] == reg)]
            for naw, mk in [(True, "o"), (False, "^")]:
                w = q[(q["n_naw"] > 0) == naw]
                ax.scatter(w["x"] / 1000, w["y"] / 1000, s=34, marker=mk, color=c, edgecolor="white", lw=0.6, zorder=3)
        q = bh[bh["sip5"]]
        ax.scatter(q["x"] / 1000, q["y"] / 1000, s=40, marker="s", color=SIP5_COLOR, edgecolor="white", lw=0.6, zorder=4)
        ax.set_aspect("equal")
        ax.set_xlabel("x RD (km)")
    axs[0].set_xlim(0, 285)
    axs[0].set_ylim(300, 625)
    axs[1].set_xlim(12, 95)
    axs[1].set_ylim(372, 432)
    axs[0].add_patch(plt.Rectangle((12, 372), 83, 60, fill=False, ec="k", lw=0.8))
    axs[0].set_ylabel("y RD (km)")
    for r_ in bh[~bh["sip5"] & (bh["region"] == "south-west") & (bh["n_naw"] > 0)].itertuples():
        lab_ = {"B48E1945": "Sluis de Piet", "B48E1944": "Vliegveld"}.get(r_.borehole, r_.place)
        if r_.borehole == "B48E1946":
            continue
        axs[1].annotate(lab_, (r_.x / 1000, r_.y / 1000), xytext=(6, -10 if lab_ == "Vliegveld" else 5),
                        textcoords="offset points", fontsize=8)
    h = [plt.Line2D([], [], marker="s", ls="", color=SIP5_COLOR, label="SIP5")]
    h += [plt.Line2D([], [], marker="o", ls="", color=c, label=f"SIP3 {reg}") for reg, c in REGION_COLOR.items()]
    h += [plt.Line2D([], [], marker="o", ls="", color="#333333", label="with NAWA/NAWO samples"),
          plt.Line2D([], [], marker="^", ls="", color="#333333", label="without")]
    fig.legend(handles=h, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_geology(g, path):
    """ECs of the NAWA and NAWO samples per lithoclass and origin."""
    naw = g["naw"]
    src = [("SIP3 north", REGION_COLOR["north"]), ("SIP3 west", REGION_COLOR["west"]),
           ("SIP3 south-west", REGION_COLOR["south-west"]), ("SIP5 Walcheren", SIP5_COLOR)]
    rng = np.random.default_rng(2)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, li in enumerate(["k", "kz", "zf", "zm"]):
        for j, (name, c) in enumerate(src):
            d = naw[(naw["litho"] == li) & (naw["source"] == name)]
            v = d["ECs"].dropna()
            if v.empty:
                continue
            x = i + (j - 1.5) * 0.2
            for unit, fc in [("NAWA", c), ("NAWO", "white")]:
                q = d.loc[(d["strat"] == unit) & d["ECs"].notna(), "ECs"]
                ax.scatter(x + rng.uniform(-0.045, 0.045, len(q)), q, s=22, facecolor=fc, edgecolor=c, lw=1.1, zorder=3)
            ax.plot([x - 0.08, x + 0.08], [ref.gm(v)] * 2, color="k", lw=2, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{li} ({LITHO_NAME[li]})" for li in ["k", "kz", "zf", "zm"]], fontsize=9)
    ax.set_ylabel("published ECs (S/m)")
    h = [plt.Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in src]
    h += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#333333", label="open: NAWO, filled: NAWA"),
          plt.Line2D([], [], color="k", lw=2, label="geometric mean")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cec_groups(p):
    """CEC (meq/100 g) of the SIP3 samples, clay-rich (k, kz) and sand."""
    u = p["samples"]
    u = u[~u["sip5"] & u["cec"].notna() & (u["litho"] != "v")]
    return u.assign(group=np.where(u["litho"].isin(["k", "kz"]), "clay-rich", "sand"))[["group", "cec"]]


def fig_cec(g, p, path):
    """CEC distributions of both data sets and the published ECs against the ECs expected from the CEC."""
    c5, c3 = g["cec5"], cec_groups(p)
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axs[0]
    rows = [("SIP5 sand", c5.loc[c5["group"] == "sand", "cec"], SIP5_COLOR),
            ("SIP3 sand", c3.loc[c3["group"] == "sand", "cec"], "#7a7a7a"),
            ("SIP5 clay-rich (k, kz)", c5.loc[c5["group"] == "clay-rich", "cec"], SIP5_COLOR),
            ("SIP3 clay-rich (k, kz)", c3.loc[c3["group"] == "clay-rich", "cec"], "#7a7a7a")]
    for y, (_, v, c) in enumerate(rows):
        ax.scatter(v, y + rng.uniform(-0.2, 0.2, len(v)), s=13, color=c, alpha=0.55, lw=0)
        ax.plot([v.median()] * 2, [y - 0.32, y + 0.32], color="k", lw=2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{n} (n = {len(v)})" for n, v, _ in rows], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("CEC (meq/100 g); bar: median")
    ax.axvspan(80, 120, color="#f3dcdc", lw=0, zorder=0)
    ax.text(98, 3.45, "pure\nsmectite", ha="center", va="top", fontsize=7.5)
    ax.set_ylim(-0.6, 3.6)
    _style(ax)
    ax = axs[1]
    q = p["cec3"]
    ax.scatter(q["ECs_cec"], q["ECs"], s=11, color="#9a9a9a", alpha=0.7, lw=0, label="SIP3 (all)")
    for li in ["k", "kz", "z", "zf", "zm"]:
        q = c5[c5["litho"] == li]
        ax.scatter(q["ECs_cec"], q["ECs"], s=32, color=LITHO_COLOR[li], edgecolor=MARKER_EDGE, lw=0.6, label=li, zorder=3)
    x = np.array([1e-3, 1])
    ax.plot(x, x, "--", color="#555555", lw=0.9)
    ax.text(0.2, 0.15, "1 : 1", fontsize=8, color="#555555")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(1e-4, 1)
    ax.set_xlabel("ECs expected from the measured CEC (S/m)")
    ax.set_ylabel("published ECs (S/m)")
    ax.legend(title="SIP5 per lithoclass", fontsize=8, frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_porosity(p, path):
    """F against porosity, with the porosity of the lab and with the SIP5 method for both data sets."""
    t = p["full"]
    t = t[t["F"].notna() & ~t["insitu"]]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    x = np.linspace(0.12, 0.99, 200)
    for ax, c, title in [(axs[0], "phi", "porosity as reported by the lab"),
                         (axs[1], "phi_mass", "porosity from the saturated mass (SIP5 method) for both")]:
        ax.fill_between(x, 1, 1 / x, color="#f3dcdc", lw=0, zorder=0)
        for m, xt in [(1, 0.135), (2, 0.315), (3, 0.465)]:
            ax.plot(x, x ** -float(m), "-" if m == 1 else ":", color="#555555", lw=1)
            ax.text(xt, xt ** -float(m) * 1.06, f"m = {m}", fontsize=8, color="#555555")
        for grp, mk in [(["k", "kz"], "o"), (por.SAND, "^")]:
            for s5, col in [(False, "#9a9a9a"), (True, SIP5_COLOR)]:
                q = t[(t["sip5"] == s5) & t["litho"].isin(grp)]
                ax.scatter(q[c], q["F"], s=20, marker=mk, color=col, edgecolor="white", lw=0.4, alpha=0.85, zorder=4 if s5 else 3)
        q = t[(t["unit"] == "NAWO-k") & ~t["sip5"]]
        ax.scatter(q[c], q["F"], s=42, marker="o", facecolor="none", edgecolor="k", lw=1, zorder=5)
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 3, 5, 10])
        ax.set_yticklabels(["1", "2", "3", "5", "10"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(1, 13)
        ax.set_xlim(0.12, 1)
        ax.set_xlabel("porosity φ (–)")
        ax.set_title(title, fontsize=10)
        _style(ax)
    axs[0].set_ylabel("formation factor F (–)")
    h = [plt.Line2D([], [], marker="o", ls="", color="#9a9a9a", label="SIP3 clay, sandy clay"),
         plt.Line2D([], [], marker="^", ls="", color="#9a9a9a", label="SIP3 sand"),
         plt.Line2D([], [], marker="o", ls="", color=SIP5_COLOR, label="SIP5 clay, sandy clay"),
         plt.Line2D([], [], marker="^", ls="", color=SIP5_COLOR, label="SIP5 sand"),
         plt.Line2D([], [], marker="o", ls="", mfc="none", mec="k", label="SIP3 NAWO clay"),
         plt.Rectangle((0, 0), 1, 1, color="#f3dcdc", label="F < 1/φ: impossible")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_salt(h, path):
    """Pore-water conductivity that the SIP5 samples must have had, against the bath."""
    q = h["need"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.array([0.02, 25])
    ax.plot(x, x, "--", color="#555555", lw=1)
    ax.text(0.052, 0.043, "pore water = bath", fontsize=8.5, color="#555555", rotation=31, rotation_mode="anchor", va="top")
    ax.axhspan(0.14, 0.75, color="#dce6f2", lw=0, zorder=0)
    ax.text(22, 0.16, "first bath (0.14–0.75 S/m)", fontsize=8.5, color="#44546a", ha="right")
    for k, li in enumerate(han.LITHOS):
        g = q[q["litho"] == li]
        w = g["bath"] * (1 + 0.07 * (k - 1.5))
        lo = g["q25"].clip(lower=0.012)
        ax.errorbar(w, g["needed"], yerr=[g["needed"] - lo, g["q75"] - g["needed"]], fmt="o", ms=7, color=LITHO_COLOR[li],
                    mec=MARKER_EDGE, ecolor=MARKER_EDGE, elinewidth=0.9, label=f"{li} ({LITHO_NAME[li]}), n = {g['n'].iloc[0]}", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.02, 25)
    ax.set_ylim(0.012, 25)
    ax.set_xlabel("conductivity of the bath, SIP5 (S/m)")
    ax.set_ylabel("pore-water conductivity needed (S/m)")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_units(p, path):
    """SIP5 / SIP3 per unit and lithoclass against the in-situ / disturbed twins."""
    u = p["units"].iloc[::-1].reset_index(drop=True)
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 5), sharey=True)
    for ax, c, xl, ticks in [(axs[0], "phi", "porosity (lab)", [0.8, 1, 1.5, 2, 3]), (axs[1], "F", "F", [0.7, 1, 1.5, 2, 3]),
                             (axs[2], "ECs", "ECs", [0.3, 1, 3, 10, 30])]:
        b = p["band"][c]
        ax.axvspan(b["lo"], b["hi"], color="#dce6f2", lw=0, zorder=0)
        ax.axvline(1, color="#555555", lw=0.8, ls="--")
        for i, r_ in u.iterrows():
            few = min(r_["n5"], r_[f"{c}_n3"]) < 3
            ax.scatter(r_[f"{c}_ratio"], i, s=48, facecolor="white" if few else LITHO_COLOR[r_["unit"].split("-")[1]],
                       edgecolor=MARKER_EDGE, lw=1, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"{xl}: SIP5 / SIP3")
        _style(ax)
    axs[0].set_yticks(range(len(u)))
    axs[0].set_yticklabels([f"{a} ({b} / {c})" for a, b, c in zip(u["unit"], u["n5"], u["n3"])], fontsize=8.5)
    h = [plt.Rectangle((0, 0), 1, 1, color="#dce6f2", label="95 % range of in-situ / disturbed pairs"),
         plt.Line2D([], [], marker="o", ls="", color="#c8a000", mec=MARKER_EDGE, label="ratio (colour: lithoclass)"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MARKER_EDGE, label="fewer than 3 samples in one data set")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------
# report
# ---------------------------------------------------------------------

def val(summary, data, s, fit, li, col):
    q = summary[(summary["data"] == data) & (summary["set"] == s) & (summary["fit"] == fit) & (summary["litho"] == li)]
    return q[col].iloc[0] if len(q) else np.nan


def build(d, r, gd, pd_, hd, figs):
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

    M = gd["matched"].set_index(["litho", "match"])
    mod = gd["models"]
    c5 = gd["cec5"]
    med5 = c5.groupby("litho")[["cec", "ECs", "ECs_cec", "cec_needed", "mn_paper"]].median()
    gmed = {("SIP5", k): v for k, v in c5.groupby("group")["cec"].median().items()}
    gmed.update({("SIP3", k): v for k, v in cec_groups(pd_).groupby("group")["cec"].median().items()})

    def ci(k):
        v = mod[k]
        return f"{v[0]:.1f} (95 % interval {v[1]:.1f}–{v[2]:.1f})"

    pm, pc, pl = pd_["models"], pd_["counts"], pd_["limit"].set_index(["litho", "sip5"])
    pu = pd_["units"].set_index("unit")
    full = pd_["full"]
    nc3 = full[~full["sip5"] & full["unit"].eq("NAWO-k") & full["F"].notna()]
    n_units = len(pu)

    def pci(k, nd=1):
        v = pm[k]
        return f"{v['ratio']:.{nd}f} (95 % interval {v['lo']:.{nd}f}–{v['hi']:.{nd}f})"

    rat3 = pd_["cec3"].groupby("litho")["rat"].median()
    rat3n = pd_["cec3"][pd_["cec3"]["naw"]].groupby("litho")["rat"].median()

    main4 = ["k", "kz", "zf", "zm"]
    nd_ = hd["need"].set_index(["litho", "step"])
    bd = hd["bound"]
    n_above, n_bound = int(bd["above"].sum()), int(bd["n"].sum())
    ht, ph, sw_ = hd["time"], hd["photos"], hd["swelling"]
    sw6 = sw_[sw_["fresh"] == 0.60]
    low3 = [nd_.loc[(li, "0.031"), "needed"] for li in ["k", "kz", "zf"]]

    def nrange(step):
        v = [nd_.loc[(li, step), "needed"] for li in main4]
        return f"{min(v):.1f}–{max(v):.1f}"

    # --- title -------------------------------------------------------------------------------
    t = R.doc.add_paragraph()
    t.paragraph_format.space_before = Pt(60)
    run = t.add_run("Revil et al. (2017) and Richard et al. (2026): differences in F and ECs")
    run.bold, run.font.size, run.font.color.rgb = True, Pt(22), ACCENT
    R.p("Formation factor and surface conductivity of the 2016 and 2023 lab measurements compared: size of the differences and "
        "possible causes", size=13)
    R.p(AUTHORS, size=12)
    R.p("FRESHEM-NL — formation factors — technical note", size=11, italic=True)
    R.p(f"{date.today().isoformat()}", size=11, italic=True)
    R.p("")
    k5, k3 = ecs("SIP5", "published", "published", "k"), ecs("SIP3", "published", "published", "k")
    m5, m3 = ecs("SIP5", "published", "published", "zm"), ecs("SIP3", "published", "published", "zm")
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
        [("Aim: ", "b"), "the 72 samples of Revil et al. (2017), here called SIP5, and the samples of Richard et al. (2026), here called SIP3, give different formation factors F and surface "
         "conductivities ECs. This note quantifies the differences and investigates their causes."],
        [("Differences: ", "b"), f"within the same stratigraphic units and lithoclasses, ECs is {pci('ECs')} times and F {pci('F')} times higher in SIP5. "
         "The difference in ECs is already present in the raw conductivities, and remains with every fit type and choice of salinity steps in "
         "at least part of the lithoclasses."],
        [("Published ECs and raw data of SIP5 disagree: ", "b"), f"in {n_above} of {n_bound} samples the published ECs is higher than the whole "
         f"conductivity measured at 0.031 S/m, which the linear model does not allow. In medium sand this holds for {int(bd.loc['zm', 'above'])} of "
         f"{int(bd.loc['zm', 'n'])} samples (median ECs {bd.loc['zm', 'published']:.2f} S/m, measured {bd.loc['zm', 'sigma_low']:.3f} S/m)."],
        [("Duplicates: ", "b"), "17 pairs of SIP5 samples are adjacent, but measurement error is small next to the spread within a lithoclass. "
         "This is a minor issue."],
        [("Geology and smectite ", "b"), "explain a small part. Within the marine NAWA and NAWO deposits SIP5 ECs is still "
         f"{ci('ECs:set5')} times SIP3. The cation exchange capacity (CEC) of both data sets is similar and accounts for only "
         f"{med5.loc['zm', 'ECs_cec']:.3f}–{med5.loc['k', 'ECs_cec']:.3f} S/m. At equal CEC and F, SIP5 ECs is {pci('ECs|F,CEC')} times higher."],
        [("Porosity and F ", "b"), "are both higher in SIP5, whereas F should go down with porosity. In clay the porosity difference comes "
         "from the calculation method. The ECs difference exceeds the in-situ/disturbed "
         f"range in {pc['ECs']['above_band']} of {n_units} units."],
        [("Likely causes ", "b"), "lie mainly in the measurements, not in the sediment: salt that was still in the clay, sandy clay and fine sand samples at the lowest salinity; swelling and "
         f"shrinking of clay (ECs at most {sw6['ECs_ratio'].max():.1f} times too high for a porosity change from 0.60 to 0.50); and trapped air or "
         "incomplete filling for F. The excess at 1 S/m, which also occurs in medium sand, remains unexplained. The lab can "
         "check most of this (section 10)."],
    ])
    R.page_break()
    R.p(("Contents", "b"), size=13)
    add_field(R.doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
    R.page_break()

    # --- 1 introduction -------------------------------------------------------------------
    R.h("1  Introduction")
    R.p("The look-up tables of formation factor F and surface conductivity ECs used by hem2chloride are based on the "
        "SIP3 lab measurements of the 2023 sampling campaign (three salinities, Richard et al., 2026 [6], lab table "
        "20261113_tbl20_WPchloride_FFdata.xlsx). Where a sample has no SIP3 result, the SIP5 result is used: these are "
        "72 samples from 9 boreholes in Zeeland measured by Revil in 2016 (Revil et al., 2017 [3]; data_sampling_surface_conductance_"
        "results2JD.xlsx). The look-up table report already noted that SIP5 ECs is 3 to 67 times SIP3 ECs in the "
        "same lithoclass and facies. This note investigates the differences in F and ECs between the two data sets and their "
        "possible causes, with six questions:")
    R.bullets(["Are SIP5 samples so close in location and geology that they are duplicates, and is the measurement "
               "error large compared with the spread of the data set? (section 2)",
               "How do the lab procedures of SIP5 and SIP3 differ? (section 3)",
               "Do the raw SIP5 conductivities differ from SIP3, and how much do the fit type and the choice of "
               "salinity steps change F and ECs? (sections 4 and 5)",
               "Can geology explain the gap: the origin of the samples, the NAWA and NAWO deposits of Zeeland, or their "
               "smectite content? (section 6)",
               "Do porosity and F differ as well, per lithostratigraphic unit, and is that within the difference between "
               "in-situ and disturbed samples? (section 7)",
               "Can sample handling explain the differences: packing, air, swelling clay, or incomplete exchange of the salt? (section 8)"])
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
    R.p("Table 4 compares the procedures as described in the lab documents. Sources are listed in section 11; "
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
        ["Holder during exchange", "Plastic bucket with the lid on, one small hole in the lid, stacked in layers (photo, [1], Figure 6)",
         "Holder with the lid on, about five holes in the lid, apparently one layer (photo, [5], Figure 4c)"],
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
        ["Porosity", "From the saturated mass and the volume, grain density 2650 kg/m³ assumed [1, 3]",
         "From the water mass (wet − dry) and the volume [5]; see section 7"],
    ], "Lab procedures. Numbers in brackets refer to the sources in section 11.", widths=[2.6, 7.0, 6.8], size=8,
        align="lll")
    R.p("Frequency, temperature correction and electrical model are the same, so they cannot explain the gap. The "
        "differences are the downward step to the lowest SIP5 salinity, the shorter equilibration of the SIP5 "
        "steps, the lids, the intermediate SIP5 step, the fit space, and for SIP3 the different steps for coarse sand. The "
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
        "statement). Section 8.3 quantifies it. "
        "It also shows that medium sand has no excess at 0.031 S/m when compared with SIP3 samples of NAWA and NAWO only; the factor 2.8 in "
        "Table 5 is relative to all deposits.")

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
         f"{f_text}. Section 6 compares F within the same deposits."],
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

    # --- 6 geology ----------------------------------------------------------------------------
    R.h("6  Geology and smectite")
    R.h("6.1  Where the samples come from", 2)
    o = gd["origin"]
    near = np.sort(gd["nearest_naw_m"]) / 1000
    R.p("All SIP5 samples come from nine hand-drilled boreholes on Walcheren, at most 8.5 m deep. The SIP3 samples come "
        f"from {int(o['boreholes'].sum())} boreholes in the west and north of the Netherlands, from the surface to "
        f"{o['max_depth'].max():.0f} m, in deposits from recent to late Oligocene age (Figure 6, Table 10). The "
        f"lithoclass averages of SIP3 therefore mix environments that SIP5 does not have: only {int(o['n_naw'].sum())} "
        f"of {int(o['n'].sum())} SIP3 samples are NAWA or NAWO (Walcheren and Wormer Members of the Naaldwijk "
        f"Formation), against {int(gd['samples'].loc[gd['samples'].sip5, 'strat'].isin(geo.UNITS).sum())} of 72 in SIP5. "
        f"SIP3 does have {int(o.loc['south-west', 'n_naw'])} NAWA and NAWO samples in the south-west: at Sluis de Piet and "
        f"Vliegveld, {near[0]:.0f}–{near[-1]:.0f} km from the SIP5 boreholes, and at Ouddorp and Dinteloord.")
    R.figure(figs["origin"], "Origin of the SIP3 and SIP5 samples; right: the south-west. Grey: land area covered by the "
             "national chloride model.", width=16)
    name = {"south-west": "South-west (Zeeland, Goeree, west Brabant)", "rivers": "River area",
            "west": "West (Holland, Texel, Gooi)", "north": "North (Friesland, Groningen, Drenthe)"}
    rows = [[name[i], str(int(q.boreholes)), str(int(q.n)), fmt(q.max_depth, 0), str(int(q.n_marine)), str(int(q.n_naw))]
            for i, q in zip(o.index, o.itertuples())]
    s5 = gd["samples"][gd["samples"]["sip5"]]
    rows.append([("SIP5: Walcheren",), str(s5["borehole"].nunique()), str(len(s5)), fmt(s5["depth"].max(), 0),
                 str(int((s5["facies"] == "marien").sum())), str(int(s5["strat"].isin(geo.UNITS).sum()))])
    R.table(["Region", "Boreholes", "Samples", "Deepest sample (m)", "Marine", "NAWA + NAWO"], rows,
            "Origin of the SIP3 samples per region, and SIP5.", widths=[6.2, 1.9, 1.8, 2.6, 1.6, 2.3], size=8.5)

    R.h("6.2  Is NAWA and NAWO in Zeeland different?", 2)
    R.p("Geology matters for ECs: within SIP3, marine deposits have a higher ECs than the lithoclass as a whole "
        f"(medium sand {M.loc[('zm', 'marine'), 'E3']:.3f} against {M.loc[('zm', 'lithoclass'), 'E3']:.3f} S/m). A fair "
        "comparison must therefore use the same deposits. Table 11 narrows the SIP3 selection step by step; Figure 7 "
        "shows the NAWA and NAWO samples per region.")
    R.figure(figs["geology"], "Published ECs of the NAWA and NAWO samples per lithoclass and origin.", width=15.5)
    rows = []
    for li in main4:
        for m in ["lithoclass", "marine", "NAWA + NAWO", "NAWA + NAWO, south-west"]:
            q = M.loc[(li, m)]
            rows.append([li if m == "lithoclass" else "", m, f"{int(q.n5)} / {int(q.n3)}", fmt(q.E5, 2), fmt(q.E3, 3),
                         fmt(q.ratio, 1), f"{q.F5:.1f} / {q.F3:.1f}"])
    R.table(["Litho", "Selection (both data sets)", "n SIP5 / SIP3", "ECs SIP5", "ECs SIP3", "Ratio", "F SIP5 / SIP3"], rows,
            "Geometric mean ECs (S/m) and F with increasingly similar geology. n counts samples with ECs above the floor.",
            widths=[1.2, 4.8, 2.4, 1.9, 1.9, 1.5, 2.7], size=8, align="llrrrrr")
    mar = [M.loc[(li, "marine"), "ratio"] for li in main4]
    allr = [M.loc[(li, "lithoclass"), "ratio"] for li in main4]
    b1 = [M.loc[(li, "NAWA + NAWO"), "b1_5"] / M.loc[(li, "NAWA + NAWO"), "b1_3"] for li in main4]
    R.bullets([
        [("Part of the gap is geology. ", "b"), f"Comparing marine deposits only lowers the ratio from "
         f"{min(allr):.0f}–{max(allr):.0f} to {min(mar):.0f}–{max(mar):.0f}, most of all in medium sand, where SIP3 is "
         "dominated by aeolian and fluvial samples."],
        [("Zeeland is not special in SIP3. ", "b"), "In a mixed model of the NAWA and NAWO samples (lithoclass, unit, "
         "region, data set, random borehole effect; "
         f"n = {mod['ECs:n']}), ECs outside the south-west is {ci('ECs:elsewhere')} times that in the south-west, so no "
         f"regional difference is detected. SIP5 is {ci('ECs:set5')} times SIP3 in the same model."],
        [("The same unit, lithoclass and region still differ. ", "b"), "The ECs of medium sand in the south-west is at most "
         f"{M.loc[('zm', 'NAWA + NAWO, south-west'), 'E3_max']:.2f} S/m in SIP3 and at least "
         f"{M.loc[('zm', 'NAWA + NAWO, south-west'), 'E5_min']:.2f} S/m in SIP5. For clay the ranges do not overlap "
         f"either (at most {M.loc[('k', 'NAWA + NAWO, south-west'), 'E3_max']:.2f} against at least "
         f"{M.loc[('k', 'NAWA + NAWO, south-west'), 'E5_min']:.2f} S/m)."],
        [("NAWO is somewhat higher than NAWA ", "b"), f"({ci('ECs:nawo')} times, both data sets), which is small next to "
         "the difference between the data sets."],
        [("The raw data show the same. ", "b"), f"At about 1 S/m, σ′ of the SIP5 NAWA and NAWO samples is "
         f"{min(b1):.1f}–{max(b1):.1f} times that of SIP3 in the same units."],
        [("F is also higher in SIP5 ", "b"), f"within the same units: {ci('F:set5')} times, with the published values."],
    ])
    R.p("The limitation is the number of SIP3 samples in the south-west: "
        f"{int(o.loc['south-west', 'n_naw'])} in 5 boreholes, with one sandy clay sample (Sluis de Piet, "
        f"{M.loc[('kz', 'NAWA + NAWO, south-west'), 'E3']:.2f} S/m), which is the only one within the SIP5 range. A regional "
        "difference of up to about a factor 2 cannot be excluded; a factor 4–5 can.")

    R.h("6.3  What is known about smectite", 2)
    R.p("Neither data set has a mineralogical analysis (XRD). The 2017 paper calls the Walcheren samples \"very rich in "
        "smectite\" [3, p. 15], but infers this from the CEC: extrapolating CEC against clay content to 100 % clay gives "
        "about 100 meq/100 g, close to pure smectite. The authors note that humus also affects this relation, and the "
        "clay content was at most about 25 %. What determines the surface conductivity is the CEC of the whole sample, "
        "whichever mineral supplies it, and that was measured for both data sets with the same method (cobalt hexamine):")
    R.bullets([
        "SIP5: one value per sample in Table 1 of the 2017 paper [3].",
        "SIP3: one value per sample in the full measurement table (20260126_tbl05_Measurementdata_Full.xlsx). The smaller "
        "lab table used for the look-up tables does not have this column.",
    ])
    R.figure(figs["cec"], "Left: CEC of the SIP5 samples (Table 1 of [3]) and the SIP3 samples (full measurement table). "
             "Right: published ECs against the ECs expected from the CEC, F and porosity of the same sample.", width=16.2)
    R.p(f"The CEC of the two data sets is similar: clay-rich samples have a median of {gmed[('SIP5', 'clay-rich')]:.0f} "
        f"meq/100 g in SIP5 and {gmed[('SIP3', 'clay-rich')]:.0f} in SIP3, sand {gmed[('SIP5', 'sand')]:.1f} and "
        f"{gmed[('SIP3', 'sand')]:.1f}. Within the same units (peat left out) the CEC of SIP5 is {pci('cec')} times that of SIP3. "
        "The SIP5 samples are thus not exceptionally rich in smectite.")

    R.h("6.4  How much surface conductivity can the smectite give?", 2)
    R.p("The lab's own model links surface conductivity to CEC: ECs = B ρg CEC / (F φ), with B = 3.1·10⁻⁹ m² s⁻¹ V⁻¹ for "
        "sodium at 25 °C [5, pp. 9–10]. The SIP3 samples follow this relation on average, with large scatter "
        "(B = 3·10⁻⁹, r² = 0.40; [5], Figure 12). Table 12 applies it to the SIP5 samples with their own CEC, F and "
        "porosity (grain density 2650 kg/m³; peat left out).")
    rows = [[li, str(int((c5["litho"] == li).sum())), fmt(med5.loc[li, "cec"], 1), fmt(med5.loc[li, "ECs"], 2),
             fmt(med5.loc[li, "ECs_cec"], 3), fmt(ecs("SIP3", "published", "published", li), 3),
             fmt(med5.loc[li, "cec_needed"], 0)] for li in main4]
    R.table(["Litho", "n", "CEC SIP5 (meq/100 g)", "ECs SIP5 published", "ECs expected from CEC", "ECs SIP3 (Table 7)",
             "CEC needed (meq/100 g)"], rows, "SIP5 ECs (S/m) against the ECs expected from the measured CEC (medians; SIP3: "
            "geometric mean).", widths=[1.2, 1.0, 2.9, 2.7, 3.1, 2.6, 2.9], size=8.5)
    nd = [med5.loc[li, "cec_needed"] for li in main4]
    rt = [med5.loc[li, "ECs"] / med5.loc[li, "ECs_cec"] for li in main4]
    R.bullets([
        f"The measured CEC accounts for {med5.loc['zm', 'ECs_cec']:.3f}–{med5.loc['k', 'ECs_cec']:.3f} S/m. That is close to "
        f"the SIP3 values in clay and sandy clay and somewhat below them in sand, but {min(rt):.0f}–{max(rt):.0f} times "
        "lower than the published SIP5 values.",
        "The same calculation works for SIP3: the median ratio of measured to expected ECs is "
        f"{rat3[main4 + ['zg']].min():.1f}–{rat3[main4 + ['zg']].max():.1f} per lithoclass, and {rat3n[main4].min():.1f}–"
        f"{rat3n[main4].max():.1f} for NAWA and NAWO only (with the lab porosity, which is uncertain in clay, see section 7).",
        f"To reach the published ECs the whole sample, sand included, would need a CEC of {min(nd):.0f}–{max(nd):.0f} "
        "meq/100 g, that of pure smectite.",
        f"SIP5 ECs hardly follows the CEC: the CEC varies {gd['corr']['cec_range'][1] / gd['corr']['cec_range'][0]:.0f}-fold "
        "(one outlier of 90 meq/100 g aside), but ECs rises only with the power "
        f"{gd['corr']['slope']:.2f} of CEC/(F φ), where the model predicts 1. Sand with almost no clay still has an ECs of "
        "about 0.2 S/m.",
    ])
    nreg = gd["regional"].set_index(["litho", "source"])
    R.p("The polarisation points the same way. The normalised chargeability Mn scales with the CEC and does not depend on "
        "the intercept of the conductivity fit. Its median in SIP5 "
        f"(k {med5.loc['k', 'mn_paper']:.4f}, zm {med5.loc['zm', 'mn_paper']:.4f} S/m [3]) is similar to that of the SIP3 "
        f"NAWA and NAWO samples in the west (k {nreg.loc[('k', 'SIP3 west'), 'Mn']:.4f}, zm "
        f"{nreg.loc[('zm', 'SIP3 west'), 'Mn']:.4f} S/m), although the frequency range and salinity differ. Within SIP3, Mn "
        f"outside the south-west is {ci('Mn:elsewhere')} times that in the south-west, so there is no sign of more smectite in "
        "Zeeland.")
    R.p(("Interpretation. ", "b"), "The excess of the published ECs is about 0.2–0.4 S/m whatever the clay content. A clay mineral would not give "
        "that. It points to the measurement or the fit, for example extra salt in the pore water (section 8).")

    R.h("6.5  Does the clay of Zeeland have another origin?", 2)
    R.p("Published clay mineralogy gives no reason to expect more smectite in Zeeland than in the other marine deposits:")
    R.bullets([
        [("Uniform coast. ", "b"), "According to the review of Griffioen et al. [7, pp. 519–520], the mineral composition along "
         "the entire Dutch coast is highly uniform, without significant differences between the muds of the Wadden Sea, the "
         "Eastern and Western Scheldt and the North Sea floor."],
        [("Shared source. ", "b"), "More of this mud comes from the English Channel than from the Rhine and Meuse [7, p. 520; 8, "
         "pp. 25–26]. The Scheldt may contribute in Zeeland [8], but the clay of the marine part of its estuary is identical to that of "
         "the mudflats along the Belgian coast [7]."],
        [("Smectite content. ", "b"), "Breeuwsma (1985) [8, p. 20] gives 30–40 % smectite and 30–40 % "
         "illite in the clay fraction of salt-water sea clay. The table prints these values once, on the line of Friesland and "
         "Groningen, and leaves the lines of South Holland, West-Friesland and Zeeland empty; we read them as common to all four. "
         "Ten samples were from Zeeland [8, p. 13]."],
        [("CEC of the clay fraction. ", "b"), "The same report gives 45–50 meq/100 g for all sea clays [8, p. 23], about half the 100 "
         "meq/100 g that the 2017 paper obtained by extrapolation. The Walcheren clay fraction is then not nearly pure smectite. "
         "Humus, and the fine silt that also carries some CEC (7–12 meq/100 g for 2–16 µm [8]), can explain the difference "
         "(our interpretation)."],
        [("Where smectite does differ. ", "b"), "Brook clays in the east (50–80 %) and young Rhine clays (10–20 %) deviate from sea clay "
         "[8, p. 20]. The Kreekrak Formation, deposited by the Scheldt, is also dominated by smectite [7, p. 517], but none of the SIP5 "
         "samples is from that unit."],
    ])
    R.p("These sources describe other samples than SIP5 and SIP3, and mostly the clay fraction of surface deposits. They support the "
        "conclusion from the CEC, but do not replace an analysis of the samples themselves.")

    # --- 7 porosity and units ------------------------------------------------------------------
    R.h("7  Porosity and comparison per lithostratigraphic unit")
    R.p("This section compares SIP3 and SIP5 per lithostratigraphic unit, with the porosity included. Porosity, "
        "F and ECs are all higher in SIP5. Porosity, CEC and sample masses "
        "come from the full measurement table, which has them for the samples measured up to January 2026.")
    R.h("7.1  Three units in detail", 2)

    def mean3(unit, sel):
        q = full[(full["unit"] == unit) & full["F"].notna() & sel]
        return [str(len(q)), str(q["Boornummer"].nunique()), fmt(q["phi"].mean()), fmt(q["F"].mean()),
                fmt(q["ECs_raw"].mean(), 3 if q["ECs_raw"].mean() > 0.001 else 4)]

    s5_, ins = full["sip5"], full["insitu"]
    key = full["Boornummer"] + full["Sample_Nr"].str[2:]
    paired = key.isin(key[ins & full["unit"].eq("NAWA-kz")]) & ~ins
    rows = [["NAWO-k", "SIP3 disturbed"] + mean3("NAWO-k", ~s5_ & ~ins), ["", "SIP5"] + mean3("NAWO-k", s5_),
            ["NAWA-kz", "SIP3 in situ"] + mean3("NAWA-kz", ~s5_ & ins),
            ["", "SIP3 disturbed, the same pairs"] + mean3("NAWA-kz", paired),
            ["", "SIP3 disturbed, all"] + mean3("NAWA-kz", ~s5_ & ~ins), ["", "SIP5"] + mean3("NAWA-kz", s5_),
            ["BX-zm", "SIP3 in situ"] + mean3("BX-zm", ~s5_ & ins), ["", "SIP3 disturbed, all"] + mean3("BX-zm", ~s5_ & ~ins),
            ["", "SIP5"] + mean3("BX-zm", s5_)]
    R.table(["Unit-litho", "Data set", "n", "Boreholes", "Porosity", "F", "ECs (S/m)"], rows,
            "Arithmetic means for three units (ECs at the floor counted as 10⁻⁴ S/m).",
            widths=[2.2, 5.2, 1.2, 1.9, 1.9, 1.7, 2.3], size=8.5, align="llrrrrr")
    R.bullets([
        "Porosity, F and ECs are higher in SIP5 in these units. SIP5 is also higher in the medians of almost all "
        f"{n_units} unit-lithoclass combinations present in both data sets: porosity in {pc['phi']['median_higher']}, F in "
        f"{pc['F']['median_higher']} and ECs in all {pc['ECs']['median_higher']}.",
        "The three NAWA-kz pairs are from one borehole (Sint-Annen, Groningen) with a low F and ECs. Against all 13 disturbed "
        "SIP3 samples of NAWA-kz, SIP5 has about the same F (ratio 1.1 instead of 2) and 4–5 times the ECs instead of 10.",
        "Half of the SIP3 samples of NAWO-k (4 of 8, Assendelft and Amsterdam) are organic-rich according to the grain density that "
        "the lab assigned (800 kg/m³), and all eight are from North Holland. One of them has an impossible porosity of "
        f"{nc3['phi'].min():.2f} (B14B1025, 7.0 m).",
        "BX-zm has only two SIP5 samples, from one borehole.",
    ])
    R.h("7.2  Why the porosities differ", 2)
    R.p("The two porosities are not calculated in the same way. For SIP3, the table gives exactly φ = (wet mass − dry mass) / "
        "83.1 cm³ for every sample: the volume of water in a fixed volume. For SIP5 the lab took the saturated mass and the volume, "
        "and assumed a grain density of 2650 kg/m³ [1, 3]. Both give the same answer only if grains and water fill the whole volume. "
        "If part of it is empty, by shrinkage on drying, air or a holder that is not full, the SIP3 method gives a porosity that is "
        "too low and the SIP5 method one that is too high. Organic matter also raises the SIP5 value, because it is lighter than "
        "assumed.")
    lo_, hi_ = pd_["tare_iqr"]
    nwk = pd_["samples"][(pd_["samples"]["unit"] == "NAWO-k") & ~pd_["samples"]["sip5"]]
    R.p("The SIP3 masses allow a test. In sand, the dry mass is typically "
        f"{pd_['tare']:.0f} g (quartiles {lo_:.0f}–{hi_:.0f} g) more than the grains in that volume can weigh. We take this as the "
        "mass of the holder (an assumption, to be confirmed by the lab). In sand, grains and water then fill the volume, by "
        f"definition. In the NAWO clay samples they fill only {100 * nwk['fill'].median():.0f} % of it (median, at 2650 kg/m³). With "
        "the same holder mass, the SIP5 method can be applied to the SIP3 samples (Table 14, Figure 9).")
    rows = []
    for li in ["k", "kz", "v", "zf", "zm"]:
        a, b = pl.loc[(li, False)], pl.loc[(li, True)]
        rows.append([li, fmt(a.phi), fmt(a.phi_mass), fmt(b.phi), fmt(a.m, 1), fmt(b.m, 1) if li != "v" else "–",
                     f"{int(a.below)} of {int(a.n)}", f"{int(b.below)} of {int(b.n)}"])
    R.table(["Litho", "φ SIP3, lab", "φ SIP3, SIP5 method", "φ SIP5, lab", "m SIP3", "m SIP5", "F < 1/φ, SIP3", "F < 1/φ, SIP5"],
            rows, "Median porosity per lithoclass with both methods, median cementation exponent m = −ln F / ln φ (lab porosity), "
            "and the number of samples below the physical limit F = 1/φ.", widths=[1.3, 1.9, 2.5, 1.9, 1.6, 1.6, 2.4, 2.4], size=8.5,
            note="All samples of the full measurement table, in situ and disturbed, all deposits. m of SIP5 peat is not shown: φ is "
                 "close to 1.")
    R.figure(figs["porosity"], "F against porosity of the disturbed samples, with the lab porosity (left) and with the SIP5 method "
             "for both data sets (right). Lines: F = φ⁻ᵐ. Peat is not shown; one "
             "NAWO clay sample (φ = 0.04) falls outside the left panel.", width=16.2)
    n_ck = int(pl.loc[("k", False), "below"] + pl.loc[("kz", False), "below"])
    N_ck = int(pl.loc[("k", False), "n"] + pl.loc[("kz", False), "n"])
    R.bullets([
        [("The SIP3 porosity of clay is too low. ", "b"), "F cannot be lower than 1/φ (m = 1). All "
         f"{int((nc3['Fphi'] < 1).sum())} SIP3 samples of NAWO-k are below that limit, as are {n_ck} of {N_ck} in clay and sandy clay "
         f"and {int(pl.loc[('v', False), 'below'])} of {int(pl.loc[('v', False), 'n'])} in peat, against almost none in sand. The lab "
         "noticed m < 1 and attributes it to pyrite [5, pp. 18, 43]. Since the masses do not add up in the same kinds of samples, we "
         "consider the porosity itself the more likely cause."],
        [("In clay the porosity difference is a matter of method. ", "b"), "Within the same units, SIP5 porosity is "
         f"{pci('phi clay')} times SIP3 with the lab values, and {pci('phi_mass clay', 2)} times with the SIP5 method for both "
         f"({pm['phi_mass_hi clay']['ratio']:.2f}–{pm['phi_mass_lo clay']['ratio']:.2f} for the quartiles of the holder mass)."],
        [("In sand a small difference remains: ", "b"), f"{pci('phi sand', 2)} times with the lab values and "
         f"{pci('phi_mass sand', 2)} times with one method ({pm['phi_mass_hi sand']['ratio']:.2f}–"
         f"{pm['phi_mass_lo sand']['ratio']:.2f} for the quartiles). Looser packing in SIP5 or holders that were not completely full "
         "can both explain this; without dry masses for SIP5 it cannot be tested."],
        "The true porosity of the SIP3 clay probably lies between the two methods. The look-up tables are not affected: F and ECs "
        "are fitted to conductivities and do not use the porosity.",
    ])
    R.h("7.3  All units against the in-situ/disturbed difference", 2)
    b = pd_["band"]
    R.p("This section tests whether the differences between SIP5 and SIP3 are within the normal difference between "
        "in-situ and disturbed samples. The SIP3 twins give that range. On average in situ and disturbed are equal (ratio "
        f"{b['phi']['ratio']:.2f} for porosity, {b['F']['ratio']:.2f} for F, {b['ECs']['ratio']:.2f} for ECs), and about 95 % of the "
        f"individual pairs lie within {b['phi']['lo']:.2f}–{b['phi']['hi']:.2f}, {b['F']['lo']:.2f}–{b['F']['hi']:.2f} and "
        f"{b['ECs']['lo']:.2f}–{b['ECs']['hi']:.2f}. This is a lenient test for SIP5, because it compares group means with the scatter "
        "of single pairs. SIP5 is also recorded as disturbed, so no systematic in-situ effect is expected at all.")
    R.figure(figs["units"], "SIP5 / SIP3 per unit and lithoclass (geometric means, lab porosity) against the range of the "
             "in-situ/disturbed pairs. In brackets: number of SIP5 / SIP3 samples.", width=16.2)
    rows = [[un, f"{int(q.n5)} / {int(q.n3)}", f"{q.phi5:.2f} / {q.phi3:.2f} / {q.phi_mass3:.2f}", f"{q.F5:.1f} / {q.F3:.1f}",
             fmt(q.F_ratio, 1), f"{q.ECs5:.2f} / {q.ECs3:.3f}", fmt(q.ECs_ratio, 1), fmt(q.FE_ratio, 1), f"{q.cec5:.0f} / {q.cec3:.0f}"]
            for un, q in zip(pu.index, pu.itertuples())]
    R.table(["Unit-litho", "n", "φ SIP5 / SIP3 / SIP3 with SIP5 method", "F", "Ratio F", "ECs (S/m)", "Ratio ECs", "Ratio F·ECs",
             "CEC (meq/100 g)"], rows,
            "Units present in both data sets, SIP5 / SIP3 (geometric means, ECs at the floor left out).",
            widths=[1.9, 1.4, 3.3, 1.9, 1.2, 2.3, 1.2, 1.4, 2.0], size=8, align="lrrrrrrrr")
    R.bullets([
        [("ECs is outside the range ", "b"), f"in {pc['ECs']['above_band']} of {n_units} units. The exceptions are NAWO-k "
         f"({pu.loc['NAWO-k', 'ECs_ratio']:.1f} times, just below the limit of {b['ECs']['hi']:.1f}) and NIHO peat. The SIP3 samples "
         f"of NAWO-k have a higher CEC than those of SIP5 ({pu.loc['NAWO-k', 'cec3']:.0f} against {pu.loc['NAWO-k', 'cec5']:.0f} "
         "meq/100 g), so in that unit SIP3 would be expected to have the higher ECs."],
        [("F is within the range ", "b"), f"in {n_units - pc['F']['above_band']} of {n_units} units, but nearly always on the same "
         f"side: over all units F is {pci('F')} times higher in SIP5."],
        [("Porosity ", "b"), f"is outside the range in {pc['phi']['above_band']} of {n_units} units with the lab values, mainly clay "
         "and peat, which section 7.2 explains."],
        [("Few samples. ", "b"), f"{int((pu['n5'] <= 2).sum())} of the units have only one or two SIP5 samples. The conclusions rest on "
         "NAWA and NAWO."],
    ])
    R.h("7.4  What this means for the ECs gap", 2)
    a_s = pm["phi_mass sand"]["ratio"] ** -1.7
    R.p("Porosity and F do not explain the gap; they make it larger. According to the model of section 6.4, ECs = B ρg CEC / (F φ), a "
        "higher F and a higher porosity both lower ECs. SIP5 has a higher F, a porosity that is equal or higher, a similar CEC, and "
        "still a much higher ECs (Table 16).")
    R.table(["SIP5 / SIP3 within the same units", "All", "Clay, sandy clay", "Sand"], [
        [lbl] + [(f"{pm[k + x]['ratio']:.{nd}f} ({pm[k + x]['lo']:.{nd}f}–{pm[k + x]['hi']:.{nd}f})" if k + x in pm else "–")
                 for x in ["", " clay", " sand"]]
        for lbl, k, nd in [("Porosity, lab values", "phi", 2), ("Porosity, SIP5 method for both", "phi_mass", 2), ("F", "F", 2),
                           ("ECs", "ECs", 1), ("F·ECs", "FE", 1), ("CEC (without peat)", "cec", 2),
                           ("ECs at equal F and CEC (without peat)", "ECs|F,CEC", 1)]],
        "Ratios from mixed models with 95 % interval.", widths=[6.4, 3.4, 3.4, 3.4], size=8.5,
        note="Fixed effects: unit-lithoclass and data set; last row: F, CEC and data set. Random borehole effect.")
    R.bullets([
        [("F·ECs ", "b"), "is the pore-water conductivity with the same effect as the surface conductivity (σ′ = (σw + F·ECs)/F). An "
         "error in the cell constant changes σ′ by the same factor at every salinity and cancels in F·ECs, and so does a holder that is "
         f"not full, to first order. The ratio is {pci('FE')}, so such errors cannot cause the gap."],
        [("At equal F and CEC ", "b"), f"SIP5 ECs is {pci('ECs|F,CEC')} times SIP3. This uses the CEC measured on each sample."],
        [("F is too high for the porosity. ", "b"), f"Sand with {100 * (pm['phi_mass sand']['ratio'] - 1):.0f} % more porosity should have "
         f"an F about {100 * (1 - a_s):.0f} % lower (m = 1.7), but SIP5 F is {100 * (pm['F sand']['ratio'] - 1):.0f} % higher. The SIP5 m "
         f"of {pl.loc[('zm', True), 'm']:.1f} in medium sand is also high next to {pl.loc[('zm', False), 'm']:.1f} in SIP3."],
    ])
    R.p("Section 8 examines whether the handling of the samples can cause this combination.")
    gs_ = d["group_stats"].set_index(["group", "variant"])["mean_lnF"]
    dF = {li: np.exp(gs_[(li, "no_sip5")] - gs_[(li, "all")]) - 1 for li in LITHOS}
    s5u = pd_["samples"][pd_["samples"]["sip5"]]
    gone = int((~s5u["unit"].isin(pu.index)).sum())

    # --- 8 sample handling ---------------------------------------------------------------------
    R.h("8  Sample handling as a cause")
    R.h("8.1  Packing, air and filling of the holder", 2)
    rF, p3, p5 = pm["F sand"]["ratio"], pl.loc[("zm", False), "phi"], pl.loc[("zm", True), "phi"]
    sat = rF ** -0.5                                                    # F ~ S^-2 for a partly saturated sample
    p_dense = p3 * rF ** (-1 / 1.7)
    p_air = p3 + (1 - sat) * p3 / (por.RHO_G - 1)                       # apparent porosity with the SIP5 method
    empty = 1 - (por.RHO_G - (por.RHO_G - 1) * p5) / (por.RHO_G - (por.RHO_G - 1) * p3)
    R.p("Packing, trapped air and the filling of the holder can explain at least part of the higher F, but not the higher ECs. The estimates are "
        f"for sand, where F is {rF:.1f} times higher, and compare the median porosity of medium sand, {p5:.2f} in SIP5 and {p3:.2f} in SIP3:")
    R.bullets([
        [("Denser packing: no. ", "b"), f"It would need a porosity of about {p_dense:.2f} (m = 1.7), whereas SIP5 reports a higher one."],
        [("Trapped air: possible. ", "b"), f"Air in about {100 * (1 - sat):.0f} % of the pore space gives this F (saturation exponent 2, assumed). It "
         f"also makes the sample lighter, so that the SIP5 method would give a porosity of about {p_air:.2f} instead of {p3:.2f}."],
        [("A holder that is not full: partly. ", "b"), f"An empty {100 * empty:.0f} % of the volume would explain the whole porosity difference, but "
         "probably only a small part of the higher F. The effect on F depends on where the gap is relative to the electrodes in the cap. "
         "Together with trapped air it can explain both the high porosity and the high F."],
        [("Change of structure: unknown. ", "b"), "Drying cracks and lost layering can change F, mainly in clay, but cannot be tested with "
         "these data. Section 8.2 covers swelling and shrinking."],
        [("Random handling differences: no. ", "b"), f"Disturbing a sample changes F by {100 * (b['F']['ratio'] - 1):.0f} % on average. Single pairs "
         "differ much more, but that averages out over the SIP5 samples. The cause must be systematic in the SIP5 campaign, which the pairs "
         "cannot show, since both halves followed the SIP3 procedure."],
    ])
    R.p("Air or an empty part of the holder lowers the conductivity at every salinity. That raises F, but lowers ECs or leaves it about the same. "
        "These mechanisms therefore do not explain the ECs gap. If they cause the high F, it reflects lab conditions and not sediment "
        "below the water table, unlike the F that applies in the field. In clay the F difference is less certain "
        f"(ratio {pm['F clay']['ratio']:.2f}, 95 % interval {pm['F clay']['lo']:.2f}–{pm['F clay']['hi']:.2f}), and the organic-rich SIP3 samples may lower F there.")
    R.p("The correspondence of 2016 points the same way. In field data from a nearby area, the older and lower formation factors fitted better than "
        "those of SIP5 at high salinity (above 3 S/m), and the field conductivity of fine sand was higher than in the lab [2]. The cause was not found "
        "at the time. At low salinity the SIP5 values did fit those field data better, but the older factors had been derived without any surface "
        "conductivity.")

    R.h("8.2  Swelling and shrinking of clay", 2)
    R.p("A. Revil reported at the time that clay samples swelled and shrank (personal communication to Deltares, not in the documents listed in section 11). "
        "Which samples, and at which step, is not known; [1], Appendix A, has photos of the samples. Sodium clay swells most in fresh water "
        "and shrinks in salt water, so the porosity may have changed between the salinity steps. The fit assumes one F and one ECs for all steps and "
        "turns part of such a change into surface conductivity. We simulated a clay with a CEC of 15 meq/100 g whose porosity falls gradually "
        "from the lowest to the highest SIP5 step, and fitted it like the lab data (Table 17).")
    rows = []
    for f_, g in sw_.groupby("fresh"):
        rows.append([f"{f_:.2f} → 0.50"] + [f"{g[c].min():.{n_}f}–{g[c].max():.{n_}f}" for c, n_ in [("ECs_ratio", 1), ("ECs", 2), ("F_ratio", 1), ("low_ratio", 2)]])
    R.table(["Porosity, 0.031 → 14 S/m", "Fitted ECs, ratio", "Fitted ECs (S/m)", "Fitted F, ratio", "σ′ at 0.031 S/m, ratio"], rows,
            "Simulated effect of swelling and shrinking, relative to a clay that stays at a porosity of 0.50.", widths=[3.8, 3.0, 3.0, 2.8, 3.6], size=8.5,
            note="Ranges: m = 1.7 and 2.0, linear and log fits, with and without the two lowest steps, and shrinkage space filled with pore water or "
                 "left as a gap that does not conduct. The porosity changes are assumed; they were not measured per step.")
    R.bullets([
        [("In clay it can be a real contribution. ", "b"), f"A change from 0.60 to 0.50 raises the fitted ECs by {sw6['ECs_ratio'].min():.1f}–"
         f"{sw6['ECs_ratio'].max():.1f} times and changes F by {sw6['F_ratio'].min():.1f}–{sw6['F_ratio'].max():.1f} times. The observed ratios in clay "
         f"and sandy clay are {pm['ECs clay']['ratio']:.1f} and {pm['F clay']['ratio']:.2f}. F only rises if shrinking leaves a gap that does not conduct."],
        [("It is not enough. ", "b"), f"The fitted ECs stays at {sw6['ECs'].min():.2f}–{sw6['ECs'].max():.2f} S/m, against {med5.loc['k', 'ECs']:.2f} S/m "
         f"published for clay. At 0.031 S/m swelling raises the conductivity by only {100 * (sw6['low_ratio'].min() - 1):.0f}–"
         f"{100 * (sw6['low_ratio'].max() - 1):.0f} %, where SIP5 clay conducts {nd_.loc[('k', '0.031'), 'sigma5'] / nd_.loc[('k', '0.031'), 'expected']:.0f} "
         "times more than expected from SIP3. Sand, where the ECs gap is largest, hardly swells."],
        [("These are upper estimates for the gap. ", "b"), "SIP3 clay has a similar CEC and should swell too. If it did so equally, much of the effect "
         "cancels in the comparison."],
        [("The photos do not show an effect. ", "b"), f"The {int(ph.loc['proud', 'n'])} samples that stand slightly above the rim have "
         f"{ph.loc['proud', 'ECs']:.2f} times the median ECs of their lithoclass and {ph.loc['proud', 'F']:.2f} times the F; the "
         f"{int(ph.loc['gap', 'n'])} with visible gaps {ph.loc['gap', 'ECs']:.2f} and {ph.loc['gap', 'F']:.2f} times. This is a rough check: the samples were "
         "classified by eye, and the salinity step of the photos is unknown."],
    ])

    R.h("8.3  Incomplete exchange of the salt", 2)
    R.p("If the pore water was saltier than the bath, σ′ is too high for the σw that was used in the fit. We calculated the pore-water conductivity "
        "that the SIP5 samples of NAWA and NAWO must have had to give their measured σ′ with the F and ECs of SIP3 in the same units and "
        "lithoclass (Figure 11).")
    R.figure(figs["salt"], "Pore-water conductivity needed to explain the SIP5 conductivities with the F and ECs of SIP3 (NAWA and NAWO; median and "
             "quartiles). Points on the dashed line need no explanation.", width=14)
    R.bullets([
        [("At 0.031 S/m residual salt fits in clay, sandy clay and fine sand. ", "b"), f"The pore water needed is {min(low3):.1f}–{max(low3):.1f} S/m, about "
         "the level of the first bath. These samples would then have kept part of the salt that they held at the first step (see below)."],
        [("Medium sand had no excess at that step. ", "b"), f"SIP5 gives {nd_.loc[('zm', '0.031'), 'sigma5']:.3f} S/m, SIP3 predicts "
         f"{nd_.loc[('zm', '0.031'), 'expected']:.3f} S/m. The exchange was complete there, and the samples have a low surface conductivity, as in SIP3."],
        [("At 0.53 S/m the samples were saltier than their bath. ", "b"), f"They needed {nrange('0.53')} S/m. Salt from the original groundwater that stayed "
         "behind on drying can explain this; Revil also reports that the samples released salt [2]."],
        [("The excess at 1 S/m remains unexplained. ", "b"), f"It needs {nrange('1.04')} S/m, also in medium sand, which had little salt left at "
         "0.031 S/m. If that was the previous step, residual salt cannot do this. A bath that was saltier than recorded, or another order of the steps, could."],
        [("At 10–14 S/m the points are near the line, ", "b"), "somewhat below it in clay and medium sand. Salt that had not fully entered would give this, "
         "and so would a higher F."],
    ])
    R.p(f"The lids may have slowed the exchange. An open sample of 2.5 cm exchanges with a time constant of about {ht['open']:.0f} days, so 2–6 weeks is "
        f"enough. With a tight lid and one hole of about 7 mm it is roughly {ht['film'] / 30:.0f}–{ht['direct'] / 30:.0f} months. The lids cannot have been "
        "that tight, because medium sand did reach equilibrium. A possible explanation is that swollen clay pressed against the lid and closed off the hole, "
        "while a film of water remained above the sand, as some photos show. This is a hypothesis.")

    R.h("8.4  Published ECs against the lowest step", 2)
    R.p("One check needs neither SIP3 nor an explanation. In the linear model σ′ = σw/F + ECs, ECs can never be higher than the conductivity measured "
        "at the lowest salinity. If that measurement was itself too high because of residual salt, the true limit is even lower (Table 18).")
    R.table(["Litho", "n", "Published ECs, SIP5 (S/m)", "σ′ at 0.031 S/m (S/m)", "Samples with ECs above σ′", "ECs SIP3, NAWA + NAWO (S/m)"],
            [[li, str(int(bd.loc[li, "n"])), fmt(bd.loc[li, "published"]), fmt(bd.loc[li, "sigma_low"], 3),
              f"{int(bd.loc[li, 'above'])} of {int(bd.loc[li, 'n'])}", fmt(nd_.loc[(li, "1.04"), "E3"], 3)] for li in main4],
            "Published SIP5 ECs against the upper bound from the lowest step (medians; SIP3: geometric mean).", widths=[1.3, 1.1, 3.4, 3.4, 3.6, 3.6], size=8.5)
    R.p(f"The published ECs is too high in {n_above} of {n_bound} samples, including nearly all medium sand. There the lowest step limits ECs to about "
        f"{bd.loc['zm', 'sigma_low']:.2f} S/m, close to SIP3. The published values follow from the steps at 0.5–4 S/m, where the excess is largely unexplained.")

    R.h("8.5  Overview of the causes", 2)
    R.table(["Possible cause", "Higher ECs", "Higher F", "Assessment"], [
        ["Fit type and choice of steps (5)", "Part", "No", "The published values ignore the lowest step, but no fit closes the gap in all lithoclasses"],
        ["Geology (6.2)", "Small part", "No", "Factor 4–5 remains within NAWA and NAWO"],
        ["Smectite, CEC (6.3–6.5)", "No", "No", "CEC is similar and explains only the SIP3 level"],
        ["Denser packing (8.1)", "No", "No", "SIP5 porosity is equal or higher"],
        ["Trapped air, holder not full (8.1)", "No", "Yes", "Fits the high porosity and F in sand; not verified"],
        ["Swelling and shrinking (8.2)", "Part, clay only", "Possibly", "Up to about a factor 2 to 2.5 in clay; porosity per step not known"],
        ["Residual salt (8.3)", "Yes at 0.03–0.5 S/m", "No", "Fits clay, sandy clay and fine sand; not medium sand"],
        ["Bath conductivity or order of steps (8.3)", "Yes at 1 S/m", "Possibly", "Open; only the lab can check"],
    ], "Possible causes of the higher SIP5 values. Numbers in brackets refer to the sections.", widths=[4.6, 3.1, 2.0, 6.7], size=8.5, align="llll")
    R.p("No single cause explains everything. The common factor is that the main candidates are in the lab procedure and not in the sediment.")

    # --- 9 conclusions ------------------------------------------------------------------------
    R.h("9  Conclusions")
    R.h("9.1  Differences and causes", 2)
    R.bullets([
        [("SIP5 gives a higher ECs and F than SIP3. ", "b"), f"Within the same units, SIP5 ECs is {pci('ECs')} times and F {pci('F')} times higher. The gap is in the "
         "raw conductivities, mainly below about 4 S/m."],
        [("The published SIP5 ECs does not agree with the SIP5 measurements. ", "b"), f"In {n_above} of {n_bound} samples it is higher than the conductivity at "
         "the lowest salinity. In medium sand that step supports an ECs as low as in SIP3."],
        [("The sediment does not explain the gap. ", "b"), "Marine deposits have a higher ECs than other deposits, but within NAWA and NAWO, with lithoclass "
         f"and region accounted for, a factor {mod['ECs:set5'][0]:.1f} remains. The CEC is similar, and the literature does not indicate another clay origin for Zeeland."],
        [("Sample handling is the most likely cause. ", "b"), "Residual salt fits the lowest step in clay, sandy clay and fine sand. Swelling and "
         "shrinking may add a factor of up to about 2 to 2.5 in clay. Trapped air or incomplete filling can explain the higher F. The excess at 1 S/m is open."],
        [("The porosities are not comparable either. ", "b"), "The two campaigns used different methods. The SIP3 porosity of clay and peat is too low in many "
         "samples. F and ECs in the look-up tables do not depend on it."],
        [("Duplicates and measurement error are minor. ", "b"), "Averaging adjacent SIP5 samples changes group ECs by at most 1.5 times."],
    ])
    R.h("9.2  What this means for the look-up tables", 2)
    R.bullets([
        [("Mixing the data sets ", "b"), "carries the measurement difference into the statistics of the look-up tables. Without SIP5 the geometric mean F "
         f"changes by {100 * dF['k']:+.0f} % in clay and at most {100 * max(abs(v) for k, v in dF.items() if k != 'k'):.0f} % in the other lithoclasses, and "
         "ECs becomes 1.6–2.4 times lower (groups of Table 3)."],
        [("SIP3 values of marine deposits ", "b"), "are the closest match for Zeeland: ECs " + ", ".join(f"{li} {M.loc[(li, 'marine'), 'E3']:.3f}" for li in main4) +
         " S/m, higher than the lithoclass averages."],
        [("Coverage: ", "b"), f"{gone} SIP5 samples (NAWO sand without a size class) are from a unit and lithoclass that SIP3 lacks. SIP3 has eight samples of NAWO "
         "clay, all from North Holland and half of them organic-rich; measurements of clay from Zeeland would help most."],
        [("One SIP5 sample is wrong: ", "b"), "B48B9742 2.6 m has an F below the physical limit (section 2.1)."],
        [("SIP3 has its own uncertainties: ", "b"), "ECs rests on the lowest salinity step, for medium and coarse sand mostly on the 0.03–1 S/m steps, and the "
         "porosity of clay and peat is too low for Archie exponents."],
    ])
    R.h("10  Questions for the lab")
    R.p(("SIP5: salinity steps", "b"))
    R.bullets(["What was the order of the steps? The report has 0.526 S/m first and then 0.031 S/m, the 2017 paper the lowest salinity first.",
               "Is the conductivity of the 1.04 S/m bath correct, and was it measured during and after the step? Why does the 2017 paper list other "
               "salinities than the raw files?",
               "How long was each step equilibrated, and are the repeated spectra used to check equilibrium available?",
               "Were the lids on during all steps, were the holders stacked, and was the water inside the holders ever measured?",
               "Which steps and which fit produced the published F and ECs, and how can ECs exceed the conductivity at 0.031 S/m?"])
    R.p(("SIP5: samples", "b"))
    R.bullets(["Which samples swelled, shrank or overflowed, at which step, and was material removed? When were the photos taken?",
               "Which masses and volumes were used for the porosity, and is there a dry mass per sample? Was the degree of saturation checked, and were "
               "the holders full?"])
    R.p(("SIP3", "b"))
    R.bullets(["Were the samples first saturated with distilled water (slides) or with 0.1 S/m NaCl (manuscript), and is the first σw the water measured "
               "in equilibrium with the samples?",
               "Is the holder included in the dry and wet masses, and what are its mass and volume? Were the holders completely filled after "
               "drying and resaturation, in clay and peat in particular? Did the clay swell?"])
    R.p(("New measurements", "b"))
    R.bullets(["Can a few SIP5 samples (clay and sand) be remeasured with the SIP3 protocol, and weighed dry and saturated?",
               "Are there XRD analyses of SIP5 or SIP3 samples, or can a few clay samples from Walcheren and elsewhere be analysed?"])

    # --- 11 sources ----------------------------------------------------------------------------
    R.h("11  Sources, scripts and outputs")
    R.bullets([f"[{i}] {DOCS[k]}" for i, k in enumerate(["rep16", "mail16", "wrr17", "sl23", "geo24", "gji26", "grif25", "stib1869"], start=1)],
              style="List Bullet")
    R.table(["Item", "Location"], [
        ["Duplicates and measurement error", "src/4-analyze/sip5_duplicates_measurement_error.py → "
         "data/4-output/sip5_duplicates/"],
        ["Refits and raw comparison", "src/4-analyze/sip5_refit_sip3_salinities.py → data/4-output/sip5_refit/"],
        ["Geology and CEC", "src/4-analyze/sip5_geology_cec.py → data/4-output/sip5_geology/"],
        ["Porosity and units", "src/4-analyze/sip5_porosity_lithostrat.py → data/4-output/sip5_porosity/"],
        ["Sample handling", "src/4-analyze/sip5_sample_handling.py → data/4-output/sip5_handling/"],
        ["This report", "src/5-visualize/write_sip5_sip3_report.py → reports/sip5_sip3_comparison/"],
        ["Raw SIP5 data", "data/1-external/revil/data/<code>.txt"],
        ["Lab table", "data/1-external/20261113_tbl20_WPchloride_FFdata.xlsx"],
        ["Full measurement table (porosity, CEC, masses)", "data/3-input/lab_results/20260126_tbl05_Measurementdata_Full.xlsx"],
    ], "Scripts and outputs (repository formationfactors).", widths=[4.6, 11.8], size=8.5, align="ll")

    # --- 12 use of AI --------------------------------------------------------------------------
    R.h("12  Use of AI")
    R.p("Generative AI was used for this note: GitHub Copilot and Claude Code (Anthropic). Under direction of the authors, these tools "
        "wrote and ran most of the analysis scripts, made the figures, searched and summarised literature, proposed explanations, and "
        "drafted and edited the text. The lab measurements are not AI-generated, and all statistics are calculated by the scripts listed in "
        "section 11. The authors are responsible for the content.")
    R.doc.core_properties.author = AUTHORS
    R.doc.core_properties.title = "Revil et al. (2017) and Richard et al. (2026): differences in F and ECs"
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
    g = geo.compute()
    p = por.compute()
    figs = {k: REP / f"fig_{k}.png" for k in ["pairs", "raw", "ratio", "examples", "variants", "origin", "geology", "cec",
                                              "porosity", "units", "salt"]}
    fig_pairs(d, figs["pairs"])
    fig_raw(r["points"], figs["raw"])
    fig_ratio(r["bulk"], figs["ratio"])
    fig_examples(pick_examples(r["s5"], r["fits"]), figs["examples"])
    fig_variants(r["summary"], figs["variants"])
    fig_origin(g, figs["origin"])
    fig_geology(g, figs["geology"])
    fig_cec(g, p, figs["cec"])
    fig_porosity(p, figs["porosity"])
    fig_units(p, figs["units"])
    h = han.compute(p)
    fig_salt(h, figs["salt"])
    R = build(d, r, g, p, h, figs)
    R.save(OUT)
    print(f"written {OUT}")
    if a.pdf:
        export_pdf(OUT)
        print(f"written {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
