"""Technical note: SIP5 (Revil 2016/2017) against SIP3 (2023) formation factor and surface conductivity.

Covers near-duplicate SIP5 samples and measurement error, the salinity steps and sample preparation of both data sets
(from the lab reports and papers in docs/), the raw in-phase conductivities at equal pore-water conductivity,
refits with varying fit types and with suspect salinity steps left out, the effect of geology (origin of the
samples, NAWA / NAWO in Zeeland, smectite), porosity and the comparison per lithostratigraphic unit, sample handling,
and the reverse question (could SIP3 be wrong?).

Uses src/4-analyze/sip5_duplicates_measurement_error.py, sip5_refit_sip3_salinities.py, sip5_geology_cec.py,
sip5_porosity_lithostrat.py, sip5_sample_handling.py and sip5_devils_advocate.py. Writes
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
adv = importlib.import_module("sip5_devils_advocate")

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
    ("SIP3", "no_first", "log", "SIP3 without the freshest step"),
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
AUTHORS = "Joost Delsman and Romee van Dam (Deltares)"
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
    """sigma' against sigma_w per lithoclass: SIP3 and SIP5 points."""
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
        ax.set_xlabel("conductivity of the bath σw (S/m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("conductivity of the sample σ′ (S/m)")
    h = [plt.Line2D([], [], marker="o", ls="", color="#9a9a9a", label="SIP3, steps ≈0.13 / 0.9 / 9 S/m"),
         plt.Line2D([], [], marker="s", ls="", color="#9a9a9a", label="SIP3, steps ≈0.03 / 0.1 / 1 S/m"),
         plt.Line2D([], [], marker="o", ls="", color="#c8a000", mec=MARKER_EDGE, label="SIP5 (colour: sediment type)"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec="k", label="SIP5, first step (≈0.5 S/m)"),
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
    ax.set_xlabel("conductivity of the bath σw (S/m)")
    ax.set_ylabel("conductivity of the sample: SIP5 / SIP3")
    ax.legend(title="sediment", fontsize=8.5, frameon=False)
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
    for ax, col, xl in [(axs[0], "ECs_gm", "average ECs (S/m)"), (axs[1], "F_gm", "average F (–)")]:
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
    fig.legend(h, lab_, title="sediment", fontsize=8.5, frameon=False, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_pairs(d, path):
    adj = d["adjacent"]
    lf, le = d["litho_pairs"]
    sets = [("twins\n(SIP3, same core)", np.exp(np.abs(d["twin_dlnF"])), np.exp(np.abs(d["twin_dlnE"]))),
            ("adjacent SIP5\n(≤0.5 m, same unit)", np.exp(adj["dlnF"]), np.exp(adj["dlnE"])),
            ("SIP5, same litho,\nother borehole", np.exp(lf), np.exp(le))]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    rng = np.random.default_rng(1)
    for ax, k, title in [(axs[0], 1, "F: higher / lower value"), (axs[1], 2, "ECs: higher / lower value")]:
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
        ax.set_yscale("log")
        tk = [1, 1.2, 1.5, 2] if k == 1 else [1, 1.5, 2, 3, 5, 10, 20]
        ax.set_yticks(tk)
        ax.set_yticklabels([f"{v:g}" for v in tk])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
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


def build(d, r, gd, pd_, hd, dv, figs):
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
    f_text = (f"close to SIP3 in sandy clay and fine sand ({100 * f_vs3['kz']:+.0f} and {100 * f_vs3['zf']:+.0f} %), "
              f"and higher in clay ({100 * f_vs3['k']:+.0f} %) and medium sand ({100 * f_vs3['zm']:+.0f} %)")
    ex = r["s5"].set_index("code").loc["BC_1567574AA"]                      # medium sand, NAWA, B48B9744 5.3 m: the worked example
    ew, eb = ex["raw"][:, 0], ex["raw"][:, 1]
    e_low = ew[0] / ex["F_pub"] + ex["ECs_pub"]
    ck, cm_ = M.loc[("k", "NAWA + NAWO")], M.loc[("zm", "NAWA + NAWO")]

    def water(ec, F_, E_):
        return f"({ec:.2f} − {E_:.2f}) × {F_:.1f} = {(ec - E_) * F_:.1f}"

    dr, dp, dz, dc = dv["raw"], dv["polar"], dv["zeeland"], dv["sites"]
    R.box("Summary", [
        [("What is this about? ", "b"), "Two lab campaigns measured how well Dutch sediments conduct electricity: SIP5 (72 samples from Walcheren, Revil et al., 2017) and "
         "SIP3 (samples from the west and north of the country, Richard et al., 2026). For similar sediment they give different numbers. This note looks at how large the "
         "differences are and where they come from."],
        [("How large? ", "b"), f"In the same geological unit and the same type of sediment, the surface conductivity ECs is {pm['ECs']['ratio']:.0f} times higher in SIP5, and the "
         f"formation factor F {pm['F']['ratio']:.1f} times. For clay in the marine deposits, for example, ECs is {ck.E5:.2f} S/m in SIP5 and {ck.E3:.2f} S/m in SIP3."],
        [("Is it the sediment? ", "b"), f"Hardly. If we compare only the same marine deposits, ECs still differs by a factor {mod['ECs:set5'][0]:.1f}. The samples have about the same "
         "cation exchange capacity (the property of clay that causes ECs), so SIP5 does not contain more, or more active, clay."],
        [("Is it the calculation? ", "b"), "Only partly. Other ways of fitting the data change the numbers, but do not close the gap for all sediment types."],
        [("SIP5 contradicts its own measurements. ", "b"), f"A sample can never conduct less than its ECs. Yet {n_above} of {n_bound} SIP5 samples did, when they were measured in "
         f"nearly fresh water. Example: a medium sand with a published ECs of {ex['ECs_pub']:.2f} S/m conducted only {eb[0]:.2f} S/m."],
        [("Could SIP3 be the wrong one? ", "b"), "We tested this on purpose (section 9). Field measurements, the electrical polarisation of the samples and a clean reference sand all "
         "support the low ECs of SIP3. For F in clay we cannot tell which set is right."],
        [("Most likely cause: the handling of the SIP5 samples. ", "b"), "Salt that stayed behind in the pores, clay that swelled and shrank, and air or empty space in the sample holders "
         "explain much of the difference. One part remains unexplained: SIP5 samples also conduct too well in water of 1 S/m. Only the lab can check this (section 11)."],
    ])
    R.page_break()
    R.p(("Contents", "b"), size=13)
    add_field(R.doc.add_paragraph(), 'TOC \\o "1-1" \\h \\z \\u')
    R.page_break()

    # --- 1 introduction -------------------------------------------------------------------
    R.h("1  Introduction")
    R.h("1.1  Why this note", 2)
    R.p("FRESHEM measures the electrical conductivity of the ground from the air. To turn that into the salinity of the groundwater, we need to know how the sediment itself "
        "influences the conductivity. Two numbers describe this, the formation factor F and the surface conductivity ECs. The program hem2chloride takes them from look-up tables per "
        "type of sediment.")
    R.p("Those tables are based on lab measurements from two campaigns:")
    R.bullets([
        [("SIP3: ", "b"), "samples from the 2023 campaign, each measured at three salinities (Richard et al., 2026 [6])."],
        [("SIP5: ", "b"), "72 samples from nine boreholes on Walcheren, measured in 2016 at six salinities (Revil et al., 2017 [3]). They are used where a sample has no SIP3 result."],
    ])
    R.p("SIP5 gives a much higher ECs than SIP3 for the same type of sediment. This note investigates why.")
    R.h("1.2  F and ECs explained", 2)
    R.p("Electricity can pass through wet sediment in two ways: through the water in the pores, and along the surface of the grains, mainly of clay. Added together:")
    R.p(("σ′ = σw / F + ECs", "b"), align=1)
    R.bullets([
        [("σ′ ", "b"), "is the conductivity of the whole sample, as measured."],
        [("σw ", "b"), "is the conductivity of the water in the pores. Fresh groundwater is about 0.05 S/m, sea water about 5 S/m."],
        [("F ", "b"), "says how much the grains hinder the current. With F = 4 the sample conducts four times worse than the water alone."],
        [("ECs ", "b"), "is the part that runs along the grains. It is always there, even in very fresh water. Clean sand has almost none, clay has more."],
    ])
    R.box("Example: when does ECs matter?", [
        "Take a sample with F = 4 and ECs = 0.05 S/m.",
        "In salt water of 10 S/m it conducts 10/4 + 0.05 = 2.55 S/m. ECs is 2 % of this and hardly matters.",
        "In fresh water of 0.1 S/m it conducts 0.1/4 + 0.05 = 0.075 S/m. Now ECs is two thirds of the total.",
        "So a measurement in salt water tells us F, and a measurement in fresh water tells us ECs. That is why the lab measures each sample at several salinities.",
    ])
    R.box("Example: why the difference between SIP5 and SIP3 matters", [
        "Suppose we measure 0.40 S/m in marine clay in the field. The water conductivity follows from σw = (σ′ − ECs) × F.",
        f"With the SIP3 values: {water(0.40, ck.F3, ck.E3)} S/m, brackish water.",
        f"With the SIP5 values: {water(0.40, ck.F5, ck.E5)} S/m, much fresher water.",
        "The same measurement thus gives a water conductivity that differs by a factor of about "
        f"{(0.40 - ck.E3) * ck.F3 / ((0.40 - ck.E5) * ck.F5):.0f}, depending on which lab values we use.",
    ])
    R.h("1.3  How to read the numbers", 2)
    R.bullets([
        [("Sediment types. ", "b"), "k = clay, kz = sandy clay and clayey sand, v = peat, zf = fine sand, zm = medium sand, zg = coarse sand."],
        [("Units. ", "b"), "NAWA and NAWO are the two marine units that most SIP5 samples come from (Walcheren and Wormer Members of the Naaldwijk Formation). \"NAWA-k\" means clay from "
         "the unit NAWA. Other units in this note are BX (Boxtel Formation, sand deposited by wind and streams) and NIHO (peat)."],
        [("Ratios. ", "b"), "We mostly give SIP5 divided by SIP3. A ratio of 1 means equal, 5 means that SIP5 is five times higher."],
        [("Averages. ", "b"), "ECs varies by factors, not by fixed amounts: 0.01, 0.1 and 1 S/m all occur. An ordinary average would be ruled by the highest value (0.37 in this case). We "
         "therefore use the geometric mean, which gives 0.1."],
        [("95 % interval. ", "b"), "This shows how certain a ratio is. \"4.5 (2.6–7.8)\" means: our best estimate is 4.5, and the data also fit any value from 2.6 to 7.8. If the interval does "
         "not contain 1, the difference is very unlikely to be chance."],
        [("Samples from one borehole ", "b"), "resemble each other, so ten samples from one borehole tell less than ten from different boreholes. The intervals take this into account."],
        [("Lowest values. ", "b"), "The lab reports an ECs of 0.0001 S/m when the fit finds none. We leave these values out of the averages."],
    ])

    # --- 2 duplicates -----------------------------------------------------------------------
    R.h("2  Do near-duplicates or measurement errors play a role?")
    R.p(("In short: ", "b"), "no, not much. Some SIP5 samples lie right next to each other, but averaging them hardly changes the result.")
    R.h("2.1  Which SIP5 samples are close together", 2)
    nb = d["neighbours"]
    R.p("If several samples come from almost the same spot, that spot counts too heavily in the average. We therefore looked for SIP5 samples that are nearly the same. No two samples "
        "cover the same depth, but 17 pairs lie next to each other: same borehole, same unit, same sediment, at most 0.5 m apart (Table 1). The boreholes themselves are mostly 0.5–1.7 km "
        f"apart; only B48B9744 and B48B9745 are close ({nb[(nb.borehole == 'B48B9744') & (nb.neighbour == 'B48B9745')].distance_m.iloc[0]} m). The nearest SIP3 borehole is "
        f"{d['nearest_sip3_m'].min() / 1000:.1f} km away.")
    rows = [[a.borehole, a.lithostrat, a.interval_1, a.interval_2, f"{a.F_1:.2f} / {a.F_2:.2f}", fmt(np.exp(a.dlnF)),
             f"{a.ECs_1:.3f} / {a.ECs_2:.3f}", fmt(np.exp(a.dlnE))] for a in adj.itertuples()]
    R.table(["Borehole", "Unit-sediment", "Depth 1 (m)", "Depth 2 (m)", "F", "Ratio F", "ECs (S/m)", "Ratio ECs"], rows,
            "Neighbouring SIP5 samples. Ratio: the higher value divided by the lower.", widths=[2.2, 2.2, 2.0, 2.0, 2.2, 1.5, 2.6, 1.7], size=8,
            note="One sample is wrong: B48B9742 2.6–3.0 m (peat) has F = 1.44 with a porosity of 0.45. Even if the water ran in straight channels, F could not be below 1/0.45 = 2.2. "
                 "The lab's sheet gives it the label of another sample, so it was probably mixed up.")
    R.h("2.2  How precise is a measurement?", 2)
    ef = {k: {c: np.exp(err.loc[k, c]) for c in ["sd_meas", "sd_adjacent_sip5", "sd_within_bh_SIP5", "sd_within_bh_SIP3"]} for k in ["lnF", "lnE"]}
    icc = d["icc"]
    sd_lit = icc[(icc["set"] == "all")].groupby("var")["sd_total"].agg(["min", "max"])
    R.p("The SIP3 campaign measured 70 pieces of core twice: once undisturbed and once after the sediment had been taken apart and packed again. We call these twins. The difference within a "
        "twin shows how well a measurement can be repeated. Table 2 compares that with the differences between samples.")
    R.table(["Typical factor", "Twins: same core, measured twice", "Neighbouring SIP5 samples", "Same borehole and unit, SIP5", "Same borehole and unit, SIP3", "All samples of one sediment type"],
            [[lbl, fmt(ef[k]["sd_meas"], 1), fmt(ef[k]["sd_adjacent_sip5"], 1), fmt(ef[k]["sd_within_bh_SIP5"], 1), fmt(ef[k]["sd_within_bh_SIP3"], 1),
              f"{np.exp(sd_lit.loc[k, 'min']):.1f}–{np.exp(sd_lit.loc[k, 'max']):.1f}"] for k, lbl in [("lnF", "F"), ("lnE", "ECs")]],
            "Typical spread, as a factor. 1.5 means that about two thirds of the values lie between the average divided by 1.5 and the average times 1.5.",
            widths=[2.0, 2.9, 2.9, 2.9, 2.9, 3.0], size=8.5)
    R.figure(figs["pairs"], "Differences within pairs of samples, as a ratio (1 = equal), for F (left) and ECs (right). From left to right: the same core measured twice, "
             "neighbouring SIP5 samples, and SIP5 samples of the same sediment type from different boreholes.", width=15.5)
    R.bullets([
        f"F can be repeated to within about {100 * (ef['lnF']['sd_meas'] - 1):.0f} %. ECs is much less precise: typically a factor {ef['lnE']['sd_meas']:.1f}.",
        "That is still far too small to explain a difference of a factor 5 or more between the averages of SIP5 and SIP3.",
        "Neighbouring SIP5 samples differ about as much in ECs as one sample that is measured twice. They add little new information.",
    ])
    R.p("What happens if we average the neighbouring samples first? Table 3 shows this. The average goes down by a factor 1.1–1.5. Leaving SIP5 out altogether lowers it by a factor "
        "1.6–2.4. So the high level of SIP5 matters more than the duplicates.")
    gs = d["group_stats"]
    rows = []
    for g in ["k", "kz", "zf", "zm", "k-marien", "zm-eolisch"]:
        q = gs[gs["group"] == g].set_index("variant")
        rows.append([g] + [fmt(np.exp(q.loc[v, "mean_lnE"]), 3) for v in
                           ["all", "collapse_borehole", "collapse_site", "no_sip5"]])
    R.table(["Group", "All samples", "SIP5 averaged per borehole and unit", "SIP5 averaged per location", "Without SIP5"], rows,
            "Average ECs (S/m) of the groups in the look-up table, for different ways to treat the SIP5 samples. Marien = marine, eolisch = deposited by wind.",
            widths=[2.4, 2.6, 4.0, 2.8, 2.8], size=8.5)

    # --- 3 methods ---------------------------------------------------------------------------
    R.h("3  Did the lab do the same thing both times?")
    R.p(("In short: ", "b"), "the instrument settings and the formula were the same. The way in which the samples were brought from one salinity to the next was not.")
    R.p("In both campaigns a dried sample was filled with salt water and measured. It was then placed in a tank with water of another salinity. The salt slowly moves into or out of the sample "
        "until the pore water is the same as the tank water (the \"bath\"). Then it is measured again. The method only works if the lab waits long enough: the calculation assumes that the pore "
        "water equals the bath.")
    R.p("Table 4 compares the two procedures. These differences could matter:")
    R.bullets([
        [("SIP5 went down in salinity first. ", "b"), "The samples started at about 0.5 S/m, then went to 0.03 S/m, and then up to 14 S/m. Going down means that salt has to leave the sample. "
         "SIP3 only went up."],
        [("SIP5 waited 2 to 6 weeks, ", "b"), "SIP3 four weeks at every step."],
        [("The SIP5 holders had a lid with one small hole; ", "b"), "those of SIP3 had about five holes. A lid slows down the exchange of salt."],
        [("Coarse sand in SIP3 ", "b"), "was measured in fresher water (0.03, 0.1 and 1 S/m) than the other SIP3 samples (0.1, 1 and 10 S/m)."],
    ])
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
    ], "Lab procedures. Numbers in brackets refer to the sources in section 12.", widths=[2.6, 7.0, 6.8], size=8,
        align="lll")
    R.p("The documents contradict each other on some points. The 2017 paper says that the lowest salinity came first, while the report and the e-mails say 0.5 S/m. The paper also lists other "
        "salinities than the data files. For SIP3, the slides say that the samples were first filled with distilled water, and the manuscript says with water of 0.1 S/m. We put these points to the "
        "lab in section 11.")

    # --- 4 raw data ------------------------------------------------------------------------
    R.h("4  Is the difference already in the raw measurements?")
    R.p(("In short: ", "b"), "yes. In salt water SIP5 and SIP3 samples conduct about equally well. In fresher water the SIP5 samples conduct several times better. The difference therefore does "
        "not arise in the calculation.")
    R.p("F and ECs are calculated, not measured. To rule out that the calculation causes the difference, we first look at what was measured: the conductivity of the sample at each salinity of the "
        f"bath. We have these data for {r['n_raw']} of the 72 SIP5 samples. In Figure 2 every dot is one measurement.")
    R.figure(figs["raw"], "Conductivity of the sample (vertical) against that of the bath (horizontal). Grey: SIP3. Coloured: SIP5; open circles are the first SIP5 step of about 0.5 S/m. On the "
             "dashed line the sample conducts as well as the water.", width=16)
    R.box("How to read Figure 2", [
        "On the right (salt water) the coloured and grey dots lie at the same height: the two sets agree.",
        "On the left (fresh water) the coloured dots of clay, sandy clay and fine sand lie well above the grey ones.",
        "Many coloured dots on the left even lie above the dashed line: the sample conducts better than the water around it. That is possible in clay, through ECs, but it is also what you see "
        "when there is still salt in the pores.",
    ])
    R.figure(figs["ratio"], "Conductivity of SIP5 samples divided by that of SIP3 samples (medians) at the same salinity. At 1 they are equal.", width=13.5)
    bins = [(0.02, 0.045, "≈0.03"), (0.2, 0.7, "0.2–0.7"), (0.7, 1.2, "≈1"), (1.2, 5, "≈4.2"), (5, 11, "≈9–10")]
    rows = [[li] + [fmt(ratio(li, lo, hi)) for lo, hi, _ in bins] for li in LITHOS]
    R.table(["Sediment"] + [f"Bath {b[2]} S/m" for b in bins], rows,
            "Median conductivity of the SIP5 samples divided by that of the SIP3 samples, per salinity of the bath.", widths=[2.2] + [2.6] * 5, size=8.5)
    R.bullets([
        "At 9–10 S/m the ratio is 0.7–1.5. As salt water determines F, the F of the two sets is similar.",
        "At 0.03 S/m SIP5 conducts 2.8–8 times better (not in peat). At 1 S/m it is still 1.5–2 times.",
        f"In {r['n_nonmonotonic']} of {r['n_raw']} SIP5 samples the conductivity does not rise steadily with the salinity of the bath. It should: saltier water conducts better. Often the sample "
        "conducted better at the first step of 0.5 S/m than at 1 S/m. Such a sample was not yet in balance with its bath.",
    ])
    R.p("This looks like salt that stayed behind when the samples went from 0.5 down to 0.03 S/m. Section 8.3 tests that idea. It does not explain why SIP5 is also higher at 1 S/m. Medium sand "
        "is a special case: compared with SIP3 sand from the same marine units, it is not too high at 0.03 S/m. The factor 2.8 in Table 5 arises because SIP3 also contains much cleaner sand from "
        "other units.")

    # --- 5 fits ------------------------------------------------------------------------------
    R.h("5  Does the calculation of F and ECs make a difference?")
    R.p(("In short: ", "b"), "yes, but not enough. We recalculated all samples in several ways. The SIP5 ECs changes, but stays higher than that of SIP3 in at least some of the sediment types, "
        "whichever way we choose.")
    R.h("5.1  What we tried", 2)
    R.p("F and ECs follow from drawing a line through the measurements of one sample. The slope gives F, and the point where the line meets the vertical axis (water without any salt) gives ECs. "
        "Two choices affect the result:")
    R.bullets([
        [("How the line is fitted. ", "b"), "An ordinary (\"linear\") fit looks at differences in S/m, so the salt steps with their large numbers dominate. A \"log\" fit looks at percentages, so every "
         "step counts equally. A miss of 0.1 S/m is small at 3 S/m (3 %), but huge at 0.05 S/m (200 %). The lab used a log fit for SIP3."],
        [("Which steps are used. ", "b"), "Revil advised to skip the first SIP5 step of 0.5 S/m, because the samples released salt into the bath [2]. The 0.03 S/m step is also doubtful. We "
         "therefore made fits with and without these steps (Table 6)."],
    ])
    R.table(["Set", "Steps (S/m)", "Why"], [
        ["all", "0.031, intermediate, 1.04, 4.17, 9.78, 14.0", "all data"],
        ["report4", "0.031, intermediate, 1.04, 4.17", "the four steps of the 2016 report"],
        ["no_mid", "without the intermediate step", "doubtful step (Revil: skip it)"],
        ["sip3like", "closest to 0.13 / 0.9 / 9", "same range as most SIP3 samples"],
        ["no_low", "1.04, 4.17, 9.78, 14.0", "without both doubtful fresh steps"],
        ["p1_10", "1.04, 9.78", "same steps as SIP3 (1 and 10 S/m), exact two-point line"],
        ["p4_14", "4.17, 9.78, 14.0", "high salinities only"],
    ], "The sets of SIP5 steps that we fitted.", widths=[2.0, 6.0, 8.4], size=8.5, align="lll")
    R.figure(figs["examples"], "The calculation for four SIP5 samples, one per sediment type. Top: all salinities. Bottom: the same, zoomed in on fresh water; the height at which a line starts on "
             "the left is ECs. The legend gives the F and ECs of each line.", width=16.4)
    R.box("Example: one sample, two answers", [
        f"Medium sand from {ex['borehole']}, {ex['depth']:.1f} m deep. Published: F = {ex['F_pub']:.1f} and ECs = {ex['ECs_pub']:.2f} S/m.",
        f"At the freshest step (bath {ew[0]:.2f} S/m) it should then conduct {ew[0]:.2f}/{ex['F_pub']:.1f} + {ex['ECs_pub']:.2f} = {e_low:.2f} S/m.",
        f"The lab measured {eb[0]:.2f} S/m, only {100 * eb[0] / e_low:.0f} % of that.",
        f"A line through the saltier steps fits the steps from 1 S/m, but misses this point completely. A line that does pass through it gives an ECs of at most {eb[0]:.2f} S/m, the level of SIP3, "
        "but does not fit the 0.5 and 1 S/m steps. No single line fits all six.",
    ])
    R.h("5.2  Results", 2)
    R.figure(figs["variants"], "Average ECs (left) and F (right) per sediment type, for every way of calculating. Shaded rows: SIP3.", width=16.4)
    rows = []
    for data, s, fit, label in VARIANTS:
        nf = S[(S["data"] == data) & (S["set"] == s) & (S["fit"] == fit) & S["litho"].isin(LITHOS)]
        rows.append([label] + [fmt(ecs(data, s, fit, li), 3) for li in LITHOS] +
                    [f"{int(nf['n_floor'].sum())} / {int(nf['n_failed'].sum())}"])
    R.table(["Calculation"] + LITHOS + ["No ECs / failed"], rows, "Average ECs (S/m) for every way of calculating. Last column: number of samples for which the fit found no ECs, or failed.",
            widths=[5.4, 1.6, 1.6, 1.6, 1.6, 1.6, 2.0], size=8)
    rows = [[label] + [fmt(F(data, s, fit, li)) for li in LITHOS] for data, s, fit, label in VARIANTS]
    R.table(["Calculation"] + LITHOS, rows, "Average F for every way of calculating.", widths=[5.4, 1.9, 1.9, 1.9, 1.9, 1.9],
            size=8)
    ag = r["agreement"].set_index(["set", "fit"])
    R.bullets([
        [("Without the two doubtful fresh steps ", "b"), f"the SIP5 ECs is still {min(nolow_ecs):.2f}–{max(nolow_ecs):.2f} S/m in clay, sandy clay and sand."],
        [("With the same steps for both sets ", "b"), f"(about 1 and 9 S/m) SIP5 is still {min(same_steps):.1f}–{max(same_steps):.1f} times higher. The real difference is larger, because "
         f"{n3_floor[0]} of the {n3_floor[1]} SIP3 samples give no ECs at all with these two steps and drop out of the average."],
        [("With all steps in a log fit ", "b"), f"the ECs of SIP5 medium sand drops to {ecs('SIP5', 'all', 'log', 'zm'):.3f} S/m. The fit then follows the low fresh-water measurement, but F also "
         f"drops, to {F('SIP5', 'all', 'log', 'zm'):.1f}, and the line no longer fits the salt steps."],
        [("F is more certain than ECs. ", "b"), f"Without the fresh steps it changes by at most {100 * f_spread:.0f} % between the calculations. It is {f_text}."],
        [("We could not reproduce the published SIP5 values exactly. ", "b"), "A linear fit comes closest. Which steps the lab used is not documented."],
        [("SIP3 leans on its freshest step. ", "b"), "Without it, many samples give no ECs at all. That is logical: ECs only shows in fresh water. It also means that an error in that one step "
         "would directly affect the SIP3 values. Section 9 looks into this."],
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
    R.p("SIP3 sand was measured with two sets of steps, and Table 9 shows the average per set. The two sets contain different samples, so the differences between the rows are not only due to the steps.")
    R.table(["Sediment", "SIP3 steps (S/m)", "n", "ECs published", "F published", "ECs without freshest step", "F without freshest step"],
            rows, "SIP3 sand per set of salinity steps: average of the published values, and of the fit without the freshest step.", widths=[1.6, 2.6, 1.0, 2.4, 2.2, 3.2, 2.8], size=8.5)

    # --- 6 geology ----------------------------------------------------------------------------
    R.h("6  Is it the sediment?")
    R.p(("In short: ", "b"), f"for a small part. Marine sediment has a higher ECs than other sediment, and SIP5 is mostly marine. But in the same marine units a factor {mod['ECs:set5'][0]:.1f} remains, "
        "and SIP5 does not contain more clay minerals that could cause it.")
    R.h("6.1  Where the samples come from", 2)
    o = gd["origin"]
    near = np.sort(gd["nearest_naw_m"]) / 1000
    R.p("All SIP5 samples come from nine shallow boreholes on Walcheren, at most 8.5 m deep. The SIP3 samples come from "
        f"{int(o['boreholes'].sum())} boreholes in the west and north of the country, down to {o['max_depth'].max():.0f} m (Figure 6, Table 10). Comparing the averages of all samples is therefore "
        f"unfair: {int(gd['samples'].loc[gd['samples'].sip5, 'strat'].isin(geo.UNITS).sum())} of the 72 SIP5 samples are from the marine units NAWA and NAWO, against only {int(o['n_naw'].sum())} of "
        f"{int(o['n'].sum())} in SIP3. The SIP3 samples include {int(o.loc['south-west', 'n_naw'])} NAWA and NAWO samples from the south-west, the closest at {near[0]:.0f} km from the SIP5 boreholes.")
    R.figure(figs["origin"], "Where the SIP3 and SIP5 samples come from; right: the south-west.", width=16)
    name = {"south-west": "South-west (Zeeland, Goeree, west Brabant)", "rivers": "River area",
            "west": "West (Holland, Texel, Gooi)", "north": "North (Friesland, Groningen, Drenthe)"}
    rows = [[name[i], str(int(q.boreholes)), str(int(q.n)), fmt(q.max_depth, 0), str(int(q.n_marine)), str(int(q.n_naw))]
            for i, q in zip(o.index, o.itertuples())]
    s5 = gd["samples"][gd["samples"]["sip5"]]
    rows.append([("SIP5: Walcheren",), str(s5["borehole"].nunique()), str(len(s5)), fmt(s5["depth"].max(), 0),
                 str(int((s5["facies"] == "marien").sum())), str(int(s5["strat"].isin(geo.UNITS).sum()))])
    R.table(["Region", "Boreholes", "Samples", "Deepest sample (m)", "Marine", "NAWA + NAWO"], rows,
            "Origin of the SIP3 samples per region, and SIP5.", widths=[6.2, 1.9, 1.8, 2.6, 1.6, 2.3], size=8.5)
    R.h("6.2  Comparing the same sediment", 2)
    R.p("We made the comparison fairer step by step: first all samples of one sediment type, then only marine samples, then only NAWA and NAWO, and finally only NAWA and NAWO from the south-west. If "
        "geology were the cause, the ratio would move towards 1. Table 11 and Figure 7 show that it only goes part of the way.")
    R.figure(figs["geology"], "ECs of the NAWA and NAWO samples, per sediment type and region. Every dot is a sample.", width=15.5)
    rows = []
    for li in main4:
        for m in ["lithoclass", "marine", "NAWA + NAWO", "NAWA + NAWO, south-west"]:
            q = M.loc[(li, m)]
            rows.append([li if m == "lithoclass" else "", "all samples" if m == "lithoclass" else m, f"{int(q.n5)} / {int(q.n3)}", fmt(q.E5, 2), fmt(q.E3, 3),
                         fmt(q.ratio, 1), f"{q.F5:.1f} / {q.F3:.1f}"])
    R.table(["Sediment", "Which samples (both sets)", "n SIP5 / SIP3", "ECs SIP5", "ECs SIP3", "Ratio", "F SIP5 / SIP3"], rows,
            "Average ECs (S/m) and F, with samples that are more and more alike.", widths=[1.6, 4.6, 2.4, 1.9, 1.9, 1.5, 2.7], size=8, align="llrrrrr")
    mar = [M.loc[(li, "marine"), "ratio"] for li in main4]
    allr = [M.loc[(li, "lithoclass"), "ratio"] for li in main4]
    b1 = [M.loc[(li, "NAWA + NAWO"), "b1_5"] / M.loc[(li, "NAWA + NAWO"), "b1_3"] for li in main4]
    R.box("Example: medium sand", [
        f"All medium sand: ECs is {M.loc[('zm', 'lithoclass'), 'E5']:.2f} S/m in SIP5 and {M.loc[('zm', 'lithoclass'), 'E3']:.3f} in SIP3, a factor {M.loc[('zm', 'lithoclass'), 'ratio']:.0f}.",
        f"Only marine sand: {M.loc[('zm', 'marine'), 'E5']:.2f} against {M.loc[('zm', 'marine'), 'E3']:.3f}, a factor {M.loc[('zm', 'marine'), 'ratio']:.0f}. So part of the difference was geology: SIP3 "
        "contains a lot of clean river and wind-blown sand.",
        f"Only NAWA and NAWO in the south-west: still a factor {M.loc[('zm', 'NAWA + NAWO, south-west'), 'ratio']:.0f}. The highest SIP3 value ({M.loc[('zm', 'NAWA + NAWO, south-west'), 'E3_max']:.2f} S/m) is "
        f"below the lowest SIP5 value ({M.loc[('zm', 'NAWA + NAWO, south-west'), 'E5_min']:.2f} S/m).",
    ])
    R.bullets([
        [("All NAWA and NAWO samples together: ", "b"), f"SIP5 ECs is {ci('ECs:set5')} times that of SIP3, and F {ci('F:set5')} times."],
        [("Zeeland is not special within SIP3. ", "b"), "SIP3 samples of these units from other regions have about the same ECs as those from the south-west: the ratio is "
         f"{ci('ECs:elsewhere')}, so 1 (no difference) is well possible."],
        [("NAWO is slightly higher than NAWA, ", "b"), f"by a factor {mod['ECs:nawo'][0]:.1f}, in both sets. That is small compared with the difference between the sets."],
        [("The raw measurements agree: ", "b"), f"in water of about 1 S/m, SIP5 samples from these units conduct {min(b1):.1f}–{max(b1):.1f} times better than SIP3 samples."],
    ])
    R.p(f"A weak point is that SIP3 has only {int(o.loc['south-west', 'n_naw'])} samples of these units in the south-west, from five boreholes, including one of sandy clay. A regional difference of "
        "about a factor 2 is therefore still possible. A factor 4–5 is not.")

    R.h("6.3  Does SIP5 contain more smectite?", 2)
    R.p("Smectite is a clay mineral that holds many electric charges on its surface. More smectite means more surface conductivity. The 2017 paper calls the Walcheren samples \"very rich in smectite\" "
        "[3, p. 15]. If that is true, it could explain the high ECs.")
    R.p("Nobody measured the minerals themselves. But the lab did measure the cation exchange capacity (CEC) of both sets, with the same method. The CEC is the number of charges on the surface of the "
        "grains, whichever mineral they belong to, and that is exactly what causes ECs. If SIP5 were rich in smectite, its CEC would be higher.")
    R.figure(figs["cec"], "Left: CEC of the samples in both sets. Right: published ECs against the ECs that we expect from the CEC. On the line they are equal.", width=16.2)
    R.p(f"It is not. Clay-rich samples have a CEC of {gmed[('SIP5', 'clay-rich')]:.0f} meq/100 g in SIP5 and {gmed[('SIP3', 'clay-rich')]:.0f} in SIP3 (medians), sand {gmed[('SIP5', 'sand')]:.1f} and "
        f"{gmed[('SIP3', 'sand')]:.1f}. Within the same units the ratio is {pci('cec')}. For comparison: pure smectite has about 100 meq/100 g.")

    R.h("6.4  How much ECs can this clay produce?", 2)
    R.p("The lab has a formula that predicts ECs from the CEC: ECs = B × ρg × CEC / (F × φ) [5, pp. 9–10]. Here ρg is the density of the grains, φ the porosity, and B a fixed number for how easily the "
        "charges move. In words: more charges give more ECs, and a more difficult path through the pores gives less. Table 12 applies it to each SIP5 sample.")
    rows = [[li, str(int((c5["litho"] == li).sum())), fmt(med5.loc[li, "cec"], 1), fmt(med5.loc[li, "ECs"], 2),
             fmt(med5.loc[li, "ECs_cec"], 3), fmt(ecs("SIP3", "published", "published", li), 3),
             fmt(med5.loc[li, "cec_needed"], 0)] for li in main4]
    R.table(["Sediment", "n", "CEC SIP5 (meq/100 g)", "ECs SIP5 published", "ECs expected from CEC", "ECs SIP3 (Table 7)", "CEC needed (meq/100 g)"], rows,
            "SIP5 ECs (S/m) compared with what the measured CEC can give. Last column: the CEC a sample would need to reach the published ECs.", widths=[1.6, 1.0, 2.7, 2.7, 3.1, 2.6, 2.7], size=8.5)
    nd = [med5.loc[li, "cec_needed"] for li in main4]
    rt = [med5.loc[li, "ECs"] / med5.loc[li, "ECs_cec"] for li in main4]
    R.box("Example: clay", [
        f"A typical SIP5 clay has a CEC of {med5.loc['k', 'cec']:.0f} meq/100 g. The formula then gives an ECs of about {med5.loc['k', 'ECs_cec']:.2f} S/m.",
        f"The published value is {med5.loc['k', 'ECs']:.2f} S/m, {med5.loc['k', 'ECs'] / med5.loc['k', 'ECs_cec']:.0f} times as much. To reach it, the sample would need a CEC of about "
        f"{med5.loc['k', 'cec_needed']:.0f} meq/100 g: more than pure smectite." if med5.loc['k', 'cec_needed'] > 105 else
        f"The published value is {med5.loc['k', 'ECs']:.2f} S/m, {med5.loc['k', 'ECs'] / med5.loc['k', 'ECs_cec']:.0f} times as much. To reach it, the sample would need a CEC of about "
        f"{med5.loc['k', 'cec_needed']:.0f} meq/100 g, as if it consisted of nothing but smectite.",
    ])
    R.bullets([
        f"SIP5 is {min(rt):.0f}–{max(rt):.0f} times higher than the formula predicts. For SIP3 the same formula works reasonably well: measured divided by expected is "
        f"{rat3[main4 + ['zg']].min():.1f}–{rat3[main4 + ['zg']].max():.1f} per sediment type.",
        "In SIP5, ECs hardly depends on the amount of clay. Sand with almost no clay still has about 0.2 S/m, and clay about 0.3 S/m more than expected. It looks as if a fixed amount was added to every "
        "sample. Clay would not do that, but extra salt in the water would.",
    ])
    nreg = gd["regional"].set_index(["litho", "source"])

    R.h("6.5  Does the clay in Zeeland come from somewhere else?", 2)
    R.p("If the clay in Zeeland had another origin than the clay in Holland and the north, it could contain more smectite. The literature gives no sign of this:")
    R.bullets([
        [("The clay along the coast is the same everywhere. ", "b"), "A recent review finds no significant differences between the mud of the Wadden Sea, the Eastern and Western Scheldt and the North Sea "
         "floor [7, pp. 519–520]."],
        [("It has the same source. ", "b"), "Most of it comes in through the English Channel, more than from the Rhine and Meuse [7, p. 520; 8, pp. 25–26]."],
        [("About a third of it is smectite. ", "b"), "For Dutch sea clay, Breeuwsma (1985) gives 30–40 % smectite in the finest fraction [8, p. 20]. His table prints this once, next to Friesland and "
         "Groningen, and leaves Zeeland and Holland blank; we read it as one value for all. Ten of his samples were from Zeeland [8, p. 13]."],
        [("The clay fraction is not nearly pure smectite. ", "b"), "The same report gives a CEC of 45–50 meq/100 g for the clay fraction of sea clay [8, p. 23], about half of what the 2017 paper "
         "estimated for Walcheren."],
        [("Other clays do differ, ", "b"), "such as brook clay in the east (50–80 % smectite) and the Kreekrak Formation of the Scheldt [7, p. 517; 8, p. 20]. SIP5 has no samples of these."],
    ])
    R.p("These studies used other samples, so they support the conclusion but do not prove it. A mineral analysis of a few of our own samples would.")

    # --- 7 porosity and units ------------------------------------------------------------------
    R.h("7  Do porosity and F tell the same story?")
    R.p(("In short: ", "b"), "no. SIP5 has a higher porosity and also a higher F. Normally these go in opposite directions: more pore space gives the current more room, so F goes down. This is another "
        "sign that the difference does not come from the sediment.")
    R.h("7.1  Three units in detail", 2)
    R.p("Table 13 shows three units that occur in both sets. \"In situ\" means that the sample was kept as it was in the ground, \"disturbed\" that it was taken apart and packed again. All SIP5 "
        "samples are disturbed.")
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
    R.table(["Unit-sediment", "Data set", "n", "Boreholes", "Porosity", "F", "ECs (S/m)"], rows, "Ordinary averages for three units (missing ECs counted as 0.0001 S/m).",
            widths=[2.4, 5.0, 1.2, 1.9, 1.9, 1.7, 2.3], size=8.5, align="llrrrrr")
    R.bullets([
        f"SIP5 is higher in all three. The same holds for almost all {n_units} combinations of unit and sediment that occur in both sets: porosity in {pc['phi']['median_higher']}, F in "
        f"{pc['F']['median_higher']} and ECs in all {pc['ECs']['median_higher']}.",
        "It matters which SIP3 samples you choose. The three NAWA-kz pairs come from one borehole in Groningen with unusually low values. Compared with those, SIP5 has twice the F. Compared with all 13 "
        "SIP3 samples, F is almost the same (ratio 1.1).",
        "NAWO-k is a difficult comparison. All eight SIP3 samples come from North Holland, and half of them are rich in organic matter. One has a porosity of "
        f"{nc3['phi'].min():.2f}, which is impossible for clay.",
        "BX-zm has only two SIP5 samples, from one borehole.",
    ])
    R.h("7.2  Why the porosities differ", 2)
    R.p("Porosity is the share of the sample that is pore space. The two campaigns calculated it in different ways:")
    R.bullets([
        [("SIP3 ", "b"), "weighed the sample wet and dry. The difference is the water. Porosity = volume of water / volume of the holder."],
        [("SIP5 ", "b"), "weighed only the wet sample, and assumed that the grains have a density of 2650 kg/m³. The heavier the sample, the more grains and the less pore space."],
    ])
    R.box("Example: a holder that is not completely full", [
        "Take a holder of 100 cm³ with clay that has a true porosity of 0.50. The clay shrank while drying, and fills only 80 cm³. It contains 40 cm³ of water and 40 cm³ (106 g) of grains.",
        "SIP3 method: 40 cm³ of water in a holder of 100 cm³ gives a porosity of 0.40, too low.",
        f"SIP5 method: the wet sample weighs 146 g, and 1.46 g/cm³ corresponds to a porosity of {(2.65 - 1.46) / 1.65:.2f}, too high.",
        "Neither answer is right, and they err in opposite directions. Only when the holder is full do both methods give 0.50.",
    ])
    lo_, hi_ = pd_["tare_iqr"]
    nwk = pd_["samples"][(pd_["samples"]["unit"] == "NAWO-k") & ~pd_["samples"]["sip5"]]
    R.p("We can check this for SIP3, because we have the weights. In sand, water and grains fill the holder if we assume that the holder itself weighs "
        f"{pd_['tare']:.0f} g (the lab should confirm this). With the same weight, the NAWO clay samples fill only {100 * nwk['fill'].median():.0f} % of the holder. We then calculated the porosity of the SIP3 "
        "samples with the SIP5 method as well (Table 14, Figure 9).")
    rows = []
    for li in ["k", "kz", "v", "zf", "zm"]:
        a, b = pl.loc[(li, False)], pl.loc[(li, True)]
        rows.append([li, fmt(a.phi), fmt(a.phi_mass), fmt(b.phi), fmt(a.m, 1), fmt(b.m, 1) if li != "v" else "–",
                     f"{int(a.below)} of {int(a.n)}", f"{int(b.below)} of {int(b.n)}"])
    R.table(["Sediment", "φ SIP3, lab", "φ SIP3, SIP5 method", "φ SIP5, lab", "m SIP3", "m SIP5", "Impossible F, SIP3", "Impossible F, SIP5"],
            rows, "Porosity φ (median) with both methods. The exponent m follows from F = 1/φᵐ: the higher m, the more winding the path through the pores. Last columns: samples with an F below "
            "1/φ, which is physically impossible.", widths=[1.6, 1.8, 2.4, 1.9, 1.5, 1.5, 2.5, 2.5], size=8.5,
            note="All samples of the full measurement table. m of SIP5 peat is not shown, because φ is close to 1.")
    R.figure(figs["porosity"], "F against porosity. Left: porosity as reported. Right: the SIP5 method for both sets. Lines: F = 1/φᵐ. Below the line m = 1, F is impossible. Peat is not shown.", width=16.2)
    n_ck = int(pl.loc[("k", False), "below"] + pl.loc[("kz", False), "below"])
    N_ck = int(pl.loc[("k", False), "n"] + pl.loc[("kz", False), "n"])
    R.bullets([
        [("The SIP3 porosity of clay is too low. ", "b"), f"F cannot be lower than 1/φ: that would mean that the current takes a path shorter than a straight line. Yet {n_ck} of {N_ck} SIP3 samples of "
         f"clay and sandy clay are below it, and {int(pl.loc[('v', False), 'below'])} of {int(pl.loc[('v', False), 'n'])} of peat. The lab blames pyrite [5, pp. 18, 43]. We think that the porosity itself is "
         "the more likely cause, because in the same kinds of samples the weights do not add up either."],
        [("In clay the difference in porosity is only the method. ", "b"), f"With the lab values SIP5 is {pm['phi clay']['ratio']:.1f} times higher. With one method for both it is "
         f"{pm['phi_mass clay']['ratio']:.2f} times, so equal."],
        [("In sand a small difference remains: ", "b"), f"SIP5 is {pm['phi_mass sand']['ratio']:.2f} times higher, also with one method. The sand may have been packed more loosely, or the holders were not "
         "quite full."],
        "The look-up tables do not use the porosity, so they are not affected.",
    ])
    R.h("7.3  Is the difference larger than normal scatter?", 2)
    b = pd_["band"]
    R.p("Two measurements of the same core also differ. The SIP3 twins show by how much: 95 % of the pairs lie within a certain range. For ECs, one half of a twin can be up to "
        f"{b['ECs']['hi']:.1f} times the other half, and for F up to {b['F']['hi']:.1f} times. If SIP5 and SIP3 differ by less than that, it could be ordinary scatter. If they differ by more, something else is going on.")
    R.figure(figs["units"], "SIP5 divided by SIP3 for every combination of unit and sediment. Blue band: the normal difference between two measurements of one core. Between brackets: number of SIP5 and "
             "SIP3 samples.", width=16.2)
    rows = [[un, f"{int(q.n5)} / {int(q.n3)}", f"{q.phi5:.2f} / {q.phi3:.2f} / {q.phi_mass3:.2f}", f"{q.F5:.1f} / {q.F3:.1f}",
             fmt(q.F_ratio, 1), f"{q.ECs5:.2f} / {q.ECs3:.3f}", fmt(q.ECs_ratio, 1), fmt(q.FE_ratio, 1), f"{q.cec5:.0f} / {q.cec3:.0f}"]
            for un, q in zip(pu.index, pu.itertuples())]
    R.table(["Unit-sediment", "n", "φ SIP5 / SIP3 / SIP3 with SIP5 method", "F", "Ratio F", "ECs (S/m)", "Ratio ECs", "Ratio F × ECs", "CEC (meq/100 g)"], rows,
            "Averages of all units that occur in both sets, SIP5 / SIP3.", widths=[1.9, 1.4, 3.3, 1.9, 1.2, 2.3, 1.2, 1.4, 2.0], size=8, align="lrrrrrrrr")
    R.bullets([
        [("ECs: much more than scatter. ", "b"), f"In {pc['ECs']['above_band']} of {n_units} units the difference is larger than the normal range. This is also a mild test: averages of many samples should "
         "lie much closer together than single measurements."],
        [("F: small, but always in the same direction. ", "b"), f"In {n_units - pc['F']['above_band']} of {n_units} units the difference could be scatter. But scatter would go up as often as down, and here SIP5 is "
         f"nearly always higher. Over all units F is {pci('F')} times higher."],
        [("Few samples. ", "b"), f"{int((pu['n5'] <= 2).sum())} of the {n_units} units have only one or two SIP5 samples. The conclusions rest on NAWA and NAWO."],
    ])
    R.h("7.4  Can porosity and F explain the ECs?", 2)
    a_s = pm["phi_mass sand"]["ratio"] ** -1.7
    R.p("No, they make the puzzle bigger. According to the formula in section 6.4, a higher F and a higher porosity both give a lower ECs. SIP5 has a higher F, at least the same porosity and the same CEC. "
        "Its ECs should therefore be a bit lower than that of SIP3, but it is many times higher (Table 16).")
    R.table(["SIP5 divided by SIP3, same units", "All", "Clay, sandy clay", "Sand"], [
        [lbl] + [(f"{pm[k + x]['ratio']:.{nd}f} ({pm[k + x]['lo']:.{nd}f}–{pm[k + x]['hi']:.{nd}f})" if k + x in pm else "–")
                 for x in ["", " clay", " sand"]]
        for lbl, k, nd in [("Porosity, lab values", "phi", 2), ("Porosity, SIP5 method for both", "phi_mass", 2), ("F", "F", 2),
                           ("ECs", "ECs", 1), ("F × ECs", "FE", 1), ("CEC (without peat)", "cec", 2),
                           ("ECs if F and CEC were equal (without peat)", "ECs|F,CEC", 1)]],
        "Overall ratios, with 95 % interval.", widths=[6.4, 3.4, 3.4, 3.4], size=8.5)
    R.bullets([
        [("It is not a calibration error. ", "b"), "Suppose that the instrument read everything 20 % too low. Then ECs would be 20 % too low and F 25 % too high, and F × ECs would not change. "
         f"But F × ECs is {pm['FE']['ratio']:.0f} times higher in SIP5. A wrong calibration, or a holder that is partly empty, cannot do that."],
        [("F does not fit the porosity. ", "b"), f"SIP5 sand has {100 * (pm['phi_mass sand']['ratio'] - 1):.0f} % more pore space. F should then be about {100 * (1 - a_s):.0f} % lower, but it is "
         f"{100 * (pm['F sand']['ratio'] - 1):.0f} % higher."],
    ])
    gs_ = d["group_stats"].set_index(["group", "variant"])["mean_lnF"]
    dF = {li: np.exp(gs_[(li, "no_sip5")] - gs_[(li, "all")]) - 1 for li in LITHOS}
    s5u = pd_["samples"][pd_["samples"]["sip5"]]
    gone = int((~s5u["unit"].isin(pu.index)).sum())

    # --- 8 sample handling ---------------------------------------------------------------------
    R.h("8  Can the handling of the samples explain it?")
    R.p(("In short: ", "b"), "for a large part. Air or empty space in the holder can explain the higher F. Salt that stayed behind, and swelling clay, can explain much of the higher ECs. What remains open "
        "is the high conductivity in water of 1 S/m.")
    R.h("8.1  Packing, air and empty space", 2)
    rF, p3, p5 = pm["F sand"]["ratio"], pl.loc[("zm", False), "phi"], pl.loc[("zm", True), "phi"]
    sat = rF ** -0.5                                                    # F ~ S^-2 for a partly saturated sample
    p_dense = p3 * rF ** (-1 / 1.7)
    p_air = p3 + (1 - sat) * p3 / (por.RHO_G - 1)                       # apparent porosity with the SIP5 method
    empty = 1 - (por.RHO_G - (por.RHO_G - 1) * p5) / (por.RHO_G - (por.RHO_G - 1) * p3)
    R.p(f"In sand, F is {rF:.1f} times higher in SIP5, while the porosity is also higher ({p5:.2f} against {p3:.2f} in medium sand). What could do that?")
    R.bullets([
        [("Tighter packing? No. ", "b"), f"Tighter packing raises F, but then the porosity should have been about {p_dense:.2f}. SIP5 reports a higher porosity, not a lower one."],
        [("Trapped air? Possible. ", "b"), f"Air does not conduct. If about {100 * (1 - sat):.0f} % of the pore space contained air instead of water, F would rise by this much. Air also makes the sample lighter, "
         f"and the SIP5 method would mistake that for extra pore space: {p_air:.2f} instead of {p3:.2f}."],
        [("A holder that is not full? Partly. ", "b"), f"If {100 * empty:.0f} % of the holder was empty, this would explain the whole difference in porosity, but probably only a small part of the higher F."],
        [("Random differences in handling? No. ", "b"), "Taking a sample apart and packing it again changes F in both directions. Over many samples that averages out "
         f"({100 * (b['F']['ratio'] - 1):+.0f} % in the SIP3 twins). Something must have happened to the whole SIP5 series."],
    ])
    R.p("Air and empty space make a sample conduct worse at every salinity. They can explain a higher F, but never a higher ECs. If this is what happened, the SIP5 F describes the sample in the lab and "
        "not the ground, where the pores below the water table are full of water.")
    R.p("An e-mail from 2016 fits this. Compared with field data from a nearby area, the older and lower formation factors worked better than those of SIP5 in salt groundwater [2]. The cause was not "
        "found at the time.")

    R.h("8.2  Swelling and shrinking of clay", 2)
    R.p("Clay swells in fresh water and shrinks in salt water. A. Revil reported at the time that clay samples had done so (personal communication to Deltares). We do not know which samples, or at which "
        "step.")
    R.p("This matters because the calculation assumes that the sample stays the same at all salinities. If the clay swells in the fresh steps, it gets more pore space and conducts better. The calculation does "
        "not know this, and counts the extra conductivity as ECs.")
    R.p("How large can this effect be? We simulated it. We took a clay with a known F and ECs, let its porosity go from 0.60 in fresh water to 0.50 in salt water, worked out what the lab would have measured, "
        "and then calculated F and ECs as the lab does. Table 17 shows how far the answer is from the truth.")
    rows = []
    for f_, g in sw_.groupby("fresh"):
        rows.append([f"{f_:.2f} → 0.50"] + [f"{g[c].min():.{n_}f}–{g[c].max():.{n_}f}" for c, n_ in [("ECs_ratio", 1), ("ECs", 2), ("F_ratio", 1), ("low_ratio", 2)]])
    R.table(["Porosity, fresh → salt", "ECs: found / true", "ECs found (S/m)", "F: found / true", "Conductivity in the freshest step: swollen / not swollen"], rows,
            "Simulated effect of swelling. A ratio of 2 means that the calculation gives twice the true value.", widths=[3.2, 2.9, 2.9, 2.8, 4.4], size=8.5,
            note="The ranges come from different assumptions: how winding the pores are, which fit and steps are used, and whether the space left by shrinking fills with water or becomes a gap that does not "
                 "conduct. The changes in porosity are assumed, not measured.")
    R.bullets([
        [("It can matter in clay. ", "b"), f"Swelling from 0.50 to 0.60 makes ECs {sw6['ECs_ratio'].min():.1f}–{sw6['ECs_ratio'].max():.1f} times too high."],
        [("But it is not enough. ", "b"), f"The simulated ECs is at most {sw6['ECs'].max():.2f} S/m, and the published value for clay is {med5.loc['k', 'ECs']:.2f} S/m. In the freshest step, swelling adds at most "
         f"{100 * (sw6['low_ratio'].max() - 1):.0f} %, while SIP5 clay conducts {nd_.loc[('k', '0.031'), 'sigma5'] / nd_.loc[('k', '0.031'), 'expected']:.0f} times better than expected."],
        [("It does not apply to sand, ", "b"), "which hardly swells and has the largest difference in ECs."],
        [("SIP3 clay must have swollen too, ", "b"), "as its CEC is similar. Part of the effect then cancels out when we compare the two."],
        [("The photos show no link. ", "b"), f"In the lab report [1], {int(ph.loc['proud', 'n'])} samples stand above the rim of the holder and {int(ph.loc['gap', 'n'])} have visible gaps. Their ECs is "
         f"{ph.loc['proud', 'ECs']:.2f} and {ph.loc['gap', 'ECs']:.2f} times that of the other samples, so about the same. We judged the photos by eye."],
    ])

    R.h("8.3  Salt that stayed behind", 2)
    R.p("The calculation assumes that the pore water is as salt as the bath. If salt stayed behind in the pores, the sample conducts better than it should, and the calculation again counts the extra as ECs.")
    R.box("Example: clay in the freshest bath", [
        f"The bath had {nd_.loc[('k', '0.031'), 'bath']:.2f} S/m. With the F ({nd_.loc[('k', '0.031'), 'F3']:.1f}) and ECs ({nd_.loc[('k', '0.031'), 'E3']:.2f}) of SIP3, clay should conduct about "
        f"{nd_.loc[('k', '0.031'), 'expected']:.2f} S/m. SIP5 clay conducted {nd_.loc[('k', '0.031'), 'sigma5']:.2f} S/m.",
        f"We then ask: how salt must the pore water have been? ({nd_.loc[('k', '0.031'), 'sigma5']:.2f} − {nd_.loc[('k', '0.031'), 'E3']:.2f}) × {nd_.loc[('k', '0.031'), 'F3']:.1f} = about "
        f"{nd_.loc[('k', '0.031'), 'needed']:.1f} S/m.",
        "That is about the salinity of the bath before it (0.5 S/m). It is as if the salt of the previous step never left.",
    ])
    R.p("Figure 11 shows this calculation for all steps and sediment types.")
    R.figure(figs["salt"], "How salt the pore water must have been to explain the SIP5 measurements, if F and ECs are those of SIP3 (NAWA and NAWO). On the dashed line the pore water equals the bath. The bars "
             "show the middle half of the samples.", width=14)
    R.bullets([
        [("0.03 S/m: salt stayed behind in clay, sandy clay and fine sand. ", "b"), f"The pore water needed is {min(low3):.1f}–{max(low3):.1f} S/m, about that of the previous bath."],
        [("Medium sand did lose its salt. ", "b"), f"It conducts {nd_.loc[('zm', '0.031'), 'sigma5']:.3f} S/m, just what SIP3 predicts ({nd_.loc[('zm', '0.031'), 'expected']:.3f} S/m). This means that SIP5 medium sand has a "
         "low ECs as well, when it is measured in fresh water."],
        [("0.5 S/m: the samples were saltier than their bath. ", "b"), f"They needed {nrange('0.53')} S/m. The samples were dried first, and the salt of the original groundwater stays behind on drying. Revil also wrote "
         "that the samples released salt [2]."],
        [("1 S/m: not explained. ", "b"), f"The pore water must have been {nrange('1.04')} S/m, also in medium sand, which had just lost its salt. Salt that stayed behind cannot do this. A bath that was saltier than noted "
         "could, or steps that were done in another order."],
        [("10–14 S/m: fine. ", "b"), "The points lie close to the line."],
    ])
    R.p(f"Could the lids be the reason? An open sample needs about {ht['open']:.0f} days to lose most of its salt, so 2–6 weeks is enough. Under a tight lid with one small hole it would take roughly "
        f"{ht['film'] / 30:.0f}–{ht['direct'] / 30:.0f} months. But medium sand did lose its salt, so the lids were not that tight for every sample. Perhaps swollen clay pressed against the lid and closed the hole. We "
        "cannot check this.")

    R.h("8.4  SIP5 contradicts itself", 2)
    R.p("For this check we need no SIP3 and no theory about the cause. The total conductivity is the part through the water plus ECs. The total can therefore never be smaller than ECs, just as a bill can never be "
        "lower than its fixed charge. The freshest step, where the water adds almost nothing, shows the highest ECs that is possible.")
    R.table(["Sediment", "n", "Published ECs, SIP5 (S/m)", "Total measured in the freshest step (S/m)", "Samples with ECs above the total", "ECs SIP3, NAWA + NAWO (S/m)"],
            [[li, str(int(bd.loc[li, "n"])), fmt(bd.loc[li, "published"]), fmt(bd.loc[li, "sigma_low"], 3),
              f"{int(bd.loc[li, 'above'])} of {int(bd.loc[li, 'n'])}", fmt(nd_.loc[(li, "1.04"), "E3"], 3)] for li in main4],
            "Published ECs of SIP5 compared with the total conductivity in the freshest step (medians).", widths=[1.6, 1.1, 3.2, 3.6, 3.4, 3.5], size=8.5)
    R.p(f"In {n_above} of {n_bound} samples the published ECs is higher than the total. That is impossible, as long as ECs is the same in fresh and in salt water, which the calculation assumes (section 9.5 looks at what happens if it is not). Medium sand is the clearest case: the published ECs is {bd.loc['zm', 'published']:.2f} S/m, but the samples "
        f"conducted only {bd.loc['zm', 'sigma_low']:.3f} S/m in total. Their real ECs in fresh water is at most that, which is about the level of SIP3. And if some salt had stayed behind, it is even lower.")

    R.h("8.5  Overview of the causes", 2)
    R.table(["Possible cause", "Higher ECs?", "Higher F?", "Our view"], [
        ["Way of calculating (5)", "Partly", "No", "No calculation closes the gap for all sediment types"],
        ["Other sediment (6.2)", "Small part", "No", "A factor 4–5 remains in the same units"],
        ["More smectite (6.3–6.5)", "No", "No", "The CEC is the same"],
        ["Tighter packing (8.1)", "No", "No", "The SIP5 porosity is not lower"],
        ["Trapped air, holder not full (8.1)", "No", "Yes", "Fits the high porosity and F of sand; not proven"],
        ["Swelling and shrinking (8.2)", "Partly, only clay", "Possibly", "Up to a factor 2 to 2.5 in clay"],
        ["Salt that stayed behind (8.3)", "Yes, at 0.03–0.5 S/m", "No", "Fits clay, sandy clay and fine sand, not medium sand"],
        ["Wrong bath value or order of steps (8.3)", "Yes, at 1 S/m", "Possibly", "Open; only the lab can check"],
    ], "Possible causes of the higher SIP5 values. Between brackets: the section.", widths=[4.8, 3.2, 2.0, 6.4], size=8.5, align="llll")
    R.p("No single cause explains everything. But the causes that do explain something all lie in the lab procedure, not in the sediment.")

    # --- 9 devil's advocate ----------------------------------------------------------------------
    R.h("9  Or is SIP3 wrong and SIP5 right?")
    n_imp, n_impx, n_site = int(dc["impossible3"].sum()), int(dc["impossible_x"].sum()), len(dc)
    R.p(("In short: ", "b"), "for ECs this is unlikely. Four independent checks support the low values of SIP3. For F in clay we cannot decide. And for clay in salt water, part of the higher ECs of SIP5 could be real.")
    R.p("So far we mostly looked for errors in SIP5. That is one-sided, so here we turn it around and try to prove SIP3 wrong. We use information that does not depend on the SIP3 values themselves.")
    R.h("9.1  Could SIP3 have missed a high ECs?", 2)
    R.p("We use the rule of section 8.4 again: ECs cannot be higher than the total conductivity in the freshest step. This holds whatever the calculation does, and even if the salinity of the water was noted wrongly.")
    R.p(f"SIP3 sand from NAWA and NAWO conducted {dr.loc['zm', 'low3']:.3f} S/m in its freshest step, so its ECs cannot be the {dr.loc['zm', 'ECs5']:.2f} S/m of SIP5. In total, {int(dr['below'].sum())} of the {int(dr['n3'].sum())} "
        "SIP3 samples from these units conducted less in fresh water than the typical SIP5 ECs of the same sediment. SIP3 can only be wrong if the samples themselves conducted far too badly, for example because they were full "
        "of air. But the weights show that the SIP3 sand samples were filled with a normal amount of water (porosity 0.40).")
    R.h("9.2  What does the polarisation say?", 2)
    R.p("The lab also measured how strongly a sample stores electric charge for a moment, like a tiny battery (the polarisation, Mn). This comes from the same charges on the grains as ECs, but it is a separate "
        "measurement: salt in the pore water affects it much less. According to the lab's own theory Mn is about 10 % of ECs [5]. We can therefore estimate ECs a second time: ECs = Mn / 0.10.")
    R.table(["Sediment", "ECs from polarisation, SIP5", "ECs published, SIP5", "ECs from polarisation, SIP3", "ECs published, SIP3"],
            [[li, fmt(dp.loc[(li, True), "from_mn"], 3), fmt(dp.loc[(li, True), "ECs"], 3), fmt(dp.loc[(li, False), "from_mn"], 3), fmt(dp.loc[(li, False), "ECs"], 3)] for li in main4],
            "ECs (S/m) estimated from the polarisation, compared with the published ECs (averages, all units).", widths=[1.8, 3.8, 3.4, 3.8, 3.4], size=8.5,
            note="The two sets were measured over a different range of frequencies and at different salinities, so differences up to about a factor 2 mean little.")
    R.p(f"For clay, the polarisation gives {dp.loc[('k', True), 'from_mn']:.2f} S/m in SIP5 and {dp.loc[('k', False), 'from_mn']:.2f} S/m in SIP3: the same. So the samples of the two sets are alike, and the low value is the one that fits. The "
        f"published ECs of SIP5 is {dp.loc[('k', True), 'ECs'] / dp.loc[('k', True), 'from_mn']:.0f} times higher than its own polarisation suggests in clay, and {dp.loc[('zm', True), 'ECs'] / dp.loc[('zm', True), 'from_mn']:.0f} times in "
        "medium sand. SIP3 is within a factor 2.")
    R.h("9.3  A clean sand as a reference", 2)
    cs = dv["clean"]
    R.p(f"Together with the SIP5 samples, the lab measured one clean, pure sand. Its result: F = {cs['F']:.1f} and ECs = {cs['ECs']:.3f} S/m, at a porosity of {cs['phi']:.2f} [3, Table 1]. These are normal values for sand. So the same lab "
        f"did get a low ECs for this sand. SIP3 medium sand looks much like it (F {pl.loc[('zm', False), 'F']:.1f}, ECs {ecs('SIP3', 'published', 'published', 'zm'):.3f} S/m). SIP5 medium sand does not (F "
        f"{pl.loc[('zm', True), 'F']:.1f}, ECs {m5:.2f} S/m). Natural sand contains a little clay, so some difference is normal, but not a factor of more than 30.")
    R.h("9.4  What does the ground itself say?", 2)
    R.p("This is the strongest test, because it uses no lab at all. An ECPT is a probe that is pushed into the ground and measures the conductivity along the way. The ground, too, can never conduct less than its ECs. Where the groundwater is "
        "fresh, the probe therefore shows how high ECs can be at most.")
    R.p(f"First, Zeeland. We took all ECPTs there, looked only below the water table (deeper than NAP −1 m), and used the GeoTOP model to see which sediment the probe was in. Table 21 shows how often the ground conducts less than the "
        "lowest ECs of any SIP5 sample, and of any SIP3 sample, from the same units.")
    R.table(["Sediment", "ECPTs", "Lowest ECs, SIP5 (S/m)", "Ground below that", "Lowest ECs, SIP3 (S/m)", "Ground below that"],
            [[li, str(int(dz.loc[li, "logs"])), fmt(dz.loc[li, "min5"]), f"{100 * dz.loc[li, 'below_min5']:.0f} %", fmt(dz.loc[li, "min3"], 3), f"{100 * dz.loc[li, 'below_min3']:.0f} %"] for li in main4],
            "How often the ground in Zeeland (NAWA and NAWO) conducts less than the lowest ECs measured in the lab. This should be close to 0 %.", widths=[1.8, 1.8, 3.4, 3.0, 3.4, 3.0], size=8.5,
            note=f"Field values were converted from 11 °C (assumed) to 25 °C, which makes them 39 % higher. {dv['n_coarse']} of the national ECPTs were recorded in coarse steps of 0.1 S/m and are left out.")
    R.p(f"In clay, {100 * dz.loc['k', 'below_min5']:.0f} % of the ground conducts less than the lowest SIP5 value. If SIP5 were right, that could not happen. With SIP3 it is {100 * dz.loc['k', 'below_min3']:.0f} %. GeoTOP is a model "
        "and will sometimes have the wrong sediment, but the result is the same for all four types. It also does not change much if we only look deeper than NAP −3 m "
        f"(clay: {100 * dv['zeeland_deep'].loc['k', 'below_min5']:.0f} and {100 * dv['zeeland_deep'].loc['k', 'below_min3']:.0f} %).")
    R.p(f"Second, the SIP3 boreholes. At {dc['borehole'].nunique()} of them an ECPT was made within 60 m. For {n_site} samples we can compare the ECs from the lab with the conductivity of the ground at the same depth. In {n_imp} cases the ground "
        f"conducts less than the SIP3 ECs, so there SIP3 is, if anything, slightly too high. If all SIP3 values were {dv['factor']:.1f} times higher, to match SIP5, that would be {n_impx} of the {n_site}.")
    ds_ = dc[(dc["borehole"] == "B03C0516")].iloc[0]
    R.box("Example: borehole " + ds_["borehole"], [
        f"Sandy clay ({ds_['strat']}) at {ds_['depth']:.1f} m. SIP3 gives an ECs of {ds_['ECs']:.3f} S/m. The probe measured {ds_['field']:.3f} S/m in the ground (at 25 °C).",
        f"That fits: {ds_['ECs']:.3f} through the clay, and the remaining {ds_['field'] - ds_['ECs']:.3f} through fresh water in the pores.",
        f"With an ECs at the level of SIP5 ({ds_['ECs']:.3f} × {dv['factor']:.1f} = {ds_['ECs'] * dv['factor']:.2f} S/m), the clay alone would conduct about {ds_['ECs'] * dv['factor'] / ds_['field']:.0f} times more than the whole ground does.",
    ])
    R.p("One older comparison with the field speaks for SIP5. In the e-mails of 2016, the SIP5 values fitted field data in fresh groundwater better than the older formation factors did [2]. But those older factors had no "
        "surface conductivity at all. The comparison shows that some ECs is needed, not that it must be as high as in SIP5.")
    R.h("9.5  Could ECs be higher in salt water?", 2)
    sx, st_ = dv["salt_max"], dv["salt"]
    r1 = [st_.loc[(li, "rising", True), "1"] for li in main4]
    R.p("This is the best argument in favour of SIP5. We assumed that ECs is the same in fresh and in salt water. Some models (of the type of Waxman and Smits) let ECs rise with the salinity. SIP5 was measured up to 14 S/m, so it could then "
        "show the high ECs of salt water, and SIP3 the low ECs of fresh water. Both would be right.")
    R.p("We tested this with a commonly used version of that model:")
    R.bullets([
        [("In clay it could explain part of it. ", "b"), f"In salt water the model allows an ECs up to about {sx.loc[('k', True), 'ECs_max']:.2f} S/m for SIP5 clay and {sx.loc[('kz', True), 'ECs_max']:.2f} for sandy clay. The published values are "
         f"{sx.loc[('k', True), 'ECs']:.2f} and {sx.loc[('kz', True), 'ECs']:.2f} S/m."],
        [("In sand it cannot. ", "b"), f"There the model allows at most {sx.loc[('zm', True), 'ECs_max']:.2f} S/m in medium sand, against {sx.loc[('zm', True), 'ECs']:.2f} published."],
        [("The excess at 1 S/m remains. ", "b"), f"Even with this model SIP5 samples conduct {min(r1):.1f}–{max(r1):.1f} times too well there."],
        [("SIP3 shows no such rise. ", "b"), "A constant ECs describes the SIP3 measurements better than a rising one."],
    ])
    R.p("It also makes little difference in practice. In salt water ECs is a small part of the total. In fresh water, where it matters, this model gives a low ECs as well.")
    R.h("9.6  And F?", 2)
    mt = dv["m"]
    R.p("For sand the evidence favours SIP3. The exponent m, which shows how winding the pores are, is usually about 1.3–1.8 for loose sand. The clean reference sand has "
        f"{-np.log(cs['F']) / np.log(cs['phi']):.1f}. In NAWA and NAWO, SIP3 medium sand has {mt.loc[('zm', False), 'm']:.1f} and SIP5 {mt.loc[('zm', True), 'm']:.1f}.")
    R.p(f"For clay we cannot decide. SIP5 gives F = {mt.loc[('k', True), 'F']:.1f} and SIP3 {mt.loc[('k', False), 'F']:.1f} in the same units, but many of the SIP3 clay samples are rich in organic matter and come from North Holland. In sandy clay the two agree "
        f"({mt.loc[('kz', True), 'F']:.1f} and {mt.loc[('kz', False), 'F']:.1f}). New measurements of clay from Zeeland would settle this.")

    # --- 10 conclusions ------------------------------------------------------------------------
    R.h("10  Conclusions")
    R.h("10.1  What we found", 2)
    R.bullets([
        [("SIP5 gives higher values. ", "b"), f"For the same unit and sediment, ECs is {pci('ECs')} times higher and F {pci('F')} times. The difference is already there in the raw measurements, in water below about 4 S/m."],
        [("The sediment is not the main reason. ", "b"), f"In the same marine units ECs still differs by a factor {mod['ECs:set5'][0]:.1f}, while the clay has the same CEC."],
        [("The published ECs of SIP5 does not fit the SIP5 measurements. ", "b"), f"{n_above} of {n_bound} samples conducted less in total than their published ECs. In the model that the lab uses, that is impossible."],
        [("Independent checks support the low ECs of SIP3: ", "b"), "the polarisation, a clean reference sand, and ECPTs in the ground."],
        [("The handling of the samples is the most likely cause. ", "b"), "Salt stayed behind in clay, sandy clay and fine sand. Clay that swelled may add up to a factor 2 to 2.5. Trapped air or holders that were not full can explain the higher F."],
        [("Still open: ", "b"), "why SIP5 samples conduct too well in water of 1 S/m, and which F is right for clay."],
    ])
    R.h("10.2  What this means for the look-up tables", 2)
    R.bullets([
        [("The two sets are now mixed. ", "b"), f"Without SIP5, the average ECs would be 1.6–2.4 times lower (Table 3). F would change by {100 * dF['k']:+.0f} % in clay and by at most "
         f"{100 * max(abs(v) for k, v in dF.items() if k != 'k'):.0f} % in the other sediment types."],
        [("For Zeeland, the SIP3 values of marine deposits are the closest match: ", "b"), ", ".join(f"{li} {M.loc[(li, 'marine'), 'E3']:.3f}" for li in main4) + " S/m. They are higher than the averages of all SIP3 samples."],
        [("What SIP3 lacks: ", "b"), f"clay from Zeeland. It has eight samples of NAWO clay, all from North Holland. Also, {gone} SIP5 samples (NAWO sand without a size class) are of a type that SIP3 does not have."],
        [("SIP3 has weak points too. ", "b"), "Its ECs depends on one measurement, in the freshest water. Its porosity of clay and peat is too low and should not be used."],
    ])
    R.h("11  Questions for the lab")
    R.p(("SIP5: salinity steps", "b"))
    R.bullets(["In which order were the steps done? The report has 0.526 S/m first and then 0.031 S/m, the 2017 paper the lowest salinity first.",
               "Is the value of the 1.04 S/m bath correct, and was it checked during and after the step? Why does the 2017 paper list other salinities than the data files?",
               "How long did each step take, and how was it checked that the samples were in balance with the bath?",
               "Were the lids on all the time, were the holders stacked, and was the water inside the holders ever measured?",
               "Which steps and which fit gave the published F and ECs? How can ECs be higher than the total conductivity at 0.031 S/m?"])
    R.p(("SIP5: samples", "b"))
    R.bullets(["Which samples swelled, shrank or overflowed, and at which step? Was material removed? When were the photos taken?",
               "Which weights and volumes were used for the porosity, and is there a dry weight for each sample? Were the holders full, and the samples free of air?"])
    R.p(("SIP3", "b"))
    R.bullets(["Were the samples first filled with distilled water (slides) or with water of 0.1 S/m (manuscript)? Is the first water conductivity that of the water in balance with the samples?",
               "Is the holder included in the dry and wet weights, and what are its weight and volume? Were the holders still full after drying, in clay and peat in particular? Did the clay swell?"])
    R.p(("New measurements", "b"))
    R.bullets(["Can a few SIP5 samples (clay and sand) be measured again with the SIP3 procedure, and weighed dry and wet?",
               "Is there a mineral analysis (XRD) of any of the samples, or can a few clay samples from Walcheren and elsewhere be analysed?"])

    # --- 12 sources ----------------------------------------------------------------------------
    R.h("12  Sources, scripts and outputs")
    R.bullets([f"[{i}] {DOCS[k]}" for i, k in enumerate(["rep16", "mail16", "wrr17", "sl23", "geo24", "gji26", "grif25", "stib1869"], start=1)],
              style="List Bullet")
    R.table(["Item", "Location"], [
        ["Duplicates and measurement error", "src/4-analyze/sip5_duplicates_measurement_error.py → "
         "data/4-output/sip5_duplicates/"],
        ["Refits and raw comparison", "src/4-analyze/sip5_refit_sip3_salinities.py → data/4-output/sip5_refit/"],
        ["Geology and CEC", "src/4-analyze/sip5_geology_cec.py → data/4-output/sip5_geology/"],
        ["Porosity and units", "src/4-analyze/sip5_porosity_lithostrat.py → data/4-output/sip5_porosity/"],
        ["Sample handling", "src/4-analyze/sip5_sample_handling.py → data/4-output/sip5_handling/"],
        ["Is SIP3 wrong?", "src/4-analyze/sip5_devils_advocate.py → data/4-output/sip5_devils_advocate/"],
        ["ECPT data", "data/1-external/geophys_data/all_ecpt_data_clean.csv"],
        ["This report", "src/5-visualize/write_sip5_sip3_report.py → reports/sip5_sip3_comparison/"],
        ["Raw SIP5 data", "data/1-external/revil/data/<code>.txt"],
        ["Lab table", "data/1-external/20261113_tbl20_WPchloride_FFdata.xlsx"],
        ["Full measurement table (porosity, CEC, masses)", "data/3-input/lab_results/20260126_tbl05_Measurementdata_Full.xlsx"],
    ], "Scripts and outputs (repository formationfactors).", widths=[4.6, 11.8], size=8.5, align="ll")
    # --- 13 use of AI --------------------------------------------------------------------------
    R.h("13  Use of AI")
    R.p("Generative AI was used for this note: GitHub Copilot and Claude Code (Anthropic). Under direction of the authors, these tools "
        "wrote and ran most of the analysis scripts, made the figures, searched and summarised literature, proposed explanations, and "
        "drafted and edited the text. The lab measurements are not AI-generated, and all statistics are calculated by the scripts listed in "
        "section 12. The authors are responsible for the content.")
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
    R = build(d, r, g, p, h, adv.compute(p), figs)
    R.save(OUT)
    print(f"written {OUT}")
    if a.pdf:
        export_pdf(OUT)
        print(f"written {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
