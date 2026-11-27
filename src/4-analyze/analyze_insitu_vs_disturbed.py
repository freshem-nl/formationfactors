"""Compare in-situ and disturbed lab measurements of the formation factor F and surface conductivity ECs.

Every in-situ sample (Type_name FF_inSitu / FF_inSitu_h, sample number Fi###) has a disturbed twin from the
same borehole and depth interval (FF_Disturbed / FF_Disturbed_h, Fd###). The pairs show whether the disturbed
samples, on which the look-up tables are based, are biased against the in-situ "gold standard". _h marks a plug cut
horizontally from the core instead of vertically. Also checks horizontal against vertical plugs and whether an ECs
at the floor of 10^-4 S/m is a very low value or a failed measurement.

Outputs (reports/ff_ecs_lookup_table/):
- insitu_vs_disturbed.json   summary statistics (all pairs, per lithoclass, per borehole, _h pairs)
- insitu_pairs.csv           the pairs
- fig_insitu_pairs.png       in-situ against disturbed F and ECs, and ln(F in situ / F disturbed) per borehole

Run from the repository root:  python src/4-analyze/analyze_insitu_vs_disturbed.py
"""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[2]
FN_LAB = Path(os.environ.get("FRESHEM_LAB_FILE", ROOT / "data/3-input/lab_results/20260304_tbl20_WPchloride_FFdata.xlsx"))
if not FN_LAB.is_absolute():
    FN_LAB = ROOT / FN_LAB
OUT = ROOT / ("reports/ff_ecs_lookup_table" + (f"_{os.environ['FRESHEM_RUN_TAG']}" if os.environ.get("FRESHEM_RUN_TAG") else ""))
FF, ECS = "SIP3_FormationFactor_F_3W_unitless", "SIP3_SurfCond_Sigmas_3W_S/m"
FLOOR = 1.01e-4  # ECs at the reporting floor ("too slow sigma_s_3W"): not determined

sys.path.insert(0, str(ROOT / "src/5-visualize"))
from style_colors import LITHO_COLOR, MARKER_EDGE  # noqa: E402
INK, INK2, GRID = "#191919", "#666666", "#e6e5e0"


def load_pairs():
    df = pd.read_excel(FN_LAB, keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    df["insitu"] = df["Type_name"].str.contains("inSitu")
    df["h"] = df["Type_name"].str.endswith("_h")
    df["key"] = df["Boornummer"] + "_" + df["Sample_Nr"].str[2:]
    df["litho"] = df["LITHOKLASSE_CD"].fillna(df["StratLithoklasse"].str[-2:])
    i = df[df.insitu].set_index("key")
    d = df[~df.insitu].set_index("key")
    p = i.join(d, lsuffix="_i", rsuffix="_d", how="inner")
    assert (p["SampleTop_m_i"] == p["SampleTop_m_d"]).all()
    assert (p["StratLithoklasse_i"] == p["StratLithoklasse_d"]).all()
    out = pd.DataFrame({
        "borehole": p["Boornummer_i"], "place": p["Plaats_i"], "top_m": p["SampleTop_m_i"],
        "strat": p["Stratigrafie_i"], "litho": p["litho_i"], "h": p["h_i"],
        "F_insitu": p[f"{FF}_i"], "F_disturbed": p[f"{FF}_d"],
        "ECs_insitu": p[f"{ECS}_i"], "ECs_disturbed": p[f"{ECS}_d"],
    })
    out["lnF_ratio"] = np.log(out.F_insitu / out.F_disturbed)
    floor = (out.ECs_insitu <= FLOOR) | (out.ECs_disturbed <= FLOOR)
    out["ECs_floor"] = floor
    out["lnECs_ratio"] = np.where(floor, np.nan, np.log(out.ECs_insitu / out.ECs_disturbed))
    n_insitu = int(df.insitu.sum())
    return out.reset_index(), n_insitu, df


def summarise(x):
    x = pd.Series(x).dropna()
    s = {"n": int(len(x))}
    if len(x) >= 1:
        s.update(median=float(x.median()), mean=float(x.mean()), ratio_median=float(np.exp(x.median())))
    if len(x) >= 2:
        s["sd"] = float(x.std())
    if len(x) >= 5:
        s["p_wilcoxon"] = float(st.wilcoxon(x).pvalue)
    return s


def analyse(pr):
    ok_f = pr.lnF_ratio.notna()
    res = {"pairs": int(len(pr)), "pairs_F": int(ok_f.sum()), "pairs_ECs": int(pr.lnECs_ratio.notna().sum()),
           "boreholes": sorted(pr.borehole.unique().tolist()), "places": sorted(pr.place.unique().tolist()),
           "pairs_h": int(pr.h.sum()), "pairs_ECs_floor": int((pr.ECs_floor & ok_f).sum())}
    for var in ["lnF_ratio", "lnECs_ratio"]:
        r = {"all": summarise(pr[var]), "not_h": summarise(pr.loc[~pr.h, var]), "h": summarise(pr.loc[pr.h, var]),
             "sand_not_h": summarise(pr.loc[~pr.h & pr.litho.isin(["zf", "zm", "zg", "z"]), var])}
        r["by_litho"] = {k: summarise(g[var]) for k, g in pr.groupby("litho")}
        r["by_borehole"] = {k: summarise(g[var]) for k, g in pr.groupby("borehole")}
        r["by_borehole_sand_not_h"] = {k: summarise(g[var]) for k, g in
                                       pr[~pr.h & pr.litho.isin(["zf", "zm", "zg", "z"])].groupby("borehole")}
        res[var] = r
    m = ok_f
    res["corr_lnF"] = float(np.corrcoef(np.log(pr.F_insitu[m]), np.log(pr.F_disturbed[m]))[0, 1])
    m = pr.lnECs_ratio.notna()
    res["corr_lnECs"] = float(np.corrcoef(np.log(pr.ECs_insitu[m]), np.log(pr.ECs_disturbed[m]))[0, 1])
    # what a pair difference means in a single measurement: sd(ln ratio) / sqrt(2)
    res["single_sd_lnF_not_h"] = res["lnF_ratio"]["not_h"]["sd"] / np.sqrt(2)
    res["single_sd_lnECs"] = res["lnECs_ratio"]["all"]["sd"] / np.sqrt(2)
    return res


def horizontal_vs_vertical(df):
    """Horizontal (_h) against vertical plugs from the same core and sample number, per sample kind."""
    df = df.assign(num=df["Sample_Nr"].str[2:].str.rstrip("h"))
    m = df[df.h].merge(df[~df.h], on=["Boornummer", "num", "insitu"], suffixes=("_h", "_v"))
    out = {"twins": int(len(m)), "max_dz_m": float((m["SampleTop_m_h"] - m["SampleTop_m_v"]).abs().max()),
           "h_without_v": int(df.h.sum() - m.drop_duplicates(["Boornummer", "num", "insitu"]).shape[0])}
    for key, ins in [("insitu", True), ("disturbed", False)]:
        g = m[m.insitu == ins]
        out[key] = {"lnF": summarise(np.log(g[f"{FF}_h"] / g[f"{FF}_v"])),
                    "lnECs": summarise(np.log(g[f"{ECS}_h"] / g[f"{ECS}_v"]).where(
                        (g[f"{ECS}_h"] > FLOOR) & (g[f"{ECS}_v"] > FLOOR)))}
    no_v = df[df.h & ~df.set_index(["Boornummer", "num", "insitu"]).index.isin(
        m.set_index(["Boornummer", "num", "insitu"]).index)]
    out["h_without_v_litho"] = sorted(no_v["litho"].dropna().unique().tolist())
    return out


def floor_check(df, pr):
    """Is an ECs at the floor (10^-4 S/m, 'too slow sigma_s_3W') a very low ECs or a failed measurement?"""
    sip1 = "SIP1_SurfCondQuadrat_Sigmas_q_S/m"
    fl = df[ECS] <= FLOOR
    out = {"rows": int(fl.sum()), "by_type": df.loc[fl, "Type_name"].value_counts().to_dict(),
           "remarks": df.loc[fl, "Remarks"].fillna("").value_counts().to_dict()}
    fi, fd = pr.ECs_insitu <= FLOOR, pr.ECs_disturbed <= FLOOR
    out["pairs"] = {"insitu_only": int((fi & ~fd).sum()), "disturbed_only": int((fd & ~fi).sum()),
                    "both": int((fi & fd).sum())}
    # percentile of the twin's ECs within its lithoclass (disturbed, non-floor samples)
    base = df[~df.insitu & ~df.h & (df[ECS] > FLOOR)]
    one = pr[fi ^ fd].copy()
    one["twin"] = np.where(fi[fi ^ fd], one.ECs_disturbed, one.ECs_insitu)
    one = one.dropna(subset=["twin"])
    pct = [float((base.loc[base.litho == l, ECS] < e).mean()) for l, e in zip(one.litho, one.twin)]
    out["twin_percentiles"] = sorted(round(p, 2) for p in pct)
    out["twin_ecs"] = sorted(float(x) for x in one.twin)
    # independent indicator: SIP1 quadrature surface conductivity of the same sample
    dist = df[df.Type_name == "FF_Disturbed"]
    ok = (dist[ECS] > FLOOR) & (dist[sip1] > 0)
    out["corr_ln_sip3_sip1q"] = float(np.corrcoef(np.log(dist.loc[ok, ECS]), np.log(dist.loc[ok, sip1]))[0, 1])
    rows = {}
    for lit in ["v", "kz", "zf", "zm", "zg"]:
        a = dist.loc[(dist[ECS] <= FLOOR) & (dist.litho == lit), sip1].dropna()
        b = dist.loc[(dist[ECS] > FLOOR) & (dist.litho == lit), sip1].dropna()
        if len(a) >= 3:
            rows[lit] = {"n_floor": int(len(a)), "sip1q_floor": float(a.median()), "n_other": int(len(b)),
                         "sip1q_other": float(b.median()), "p_mwu": float(st.mannwhitneyu(a, b).pvalue)}
    out["sip1q_by_litho"] = rows
    return out


def unpaired_insitu(df):
    """In-situ samples without a disturbed twin: how do they compare with the disturbed samples, and what would
    adding them do to the lithoclass statistics?"""
    tw = set(df.loc[~df.insitu, "key"])
    u = df[df.insitu & ~df["key"].isin(tw) & df[FF].notna()].copy()
    base = df[~df.insitu & ~df.h & df[FF].notna() & (df["Stratigrafie"] != "AAOM")]
    out = {"n": int(len(u)), "n_vertical": int((~u.h).sum()), "boreholes": sorted(u.Boornummer.unique().tolist()),
           "places": sorted(u.Plaats.unique().tolist()), "litho": u.litho.value_counts().to_dict(),
           "strat": u.Stratigrafie.value_counts().to_dict(), "by_litho": {}}
    for lit, g in u.groupby("litho"):
        b = base[base.litho == lit]
        if len(g) < 3 or len(b) < 5:
            continue
        gf, bf = np.log(g[FF]), np.log(b[FF])
        ge, be = np.log(g.loc[g[ECS] > FLOOR, ECS]), np.log(b.loc[b[ECS] > FLOOR, ECS])
        allf = pd.concat([bf, gf])
        out["by_litho"][lit] = {
            "n_insitu": int(len(g)), "n_disturbed": int(len(b)),
            "F_insitu": float(np.exp(gf.mean())), "F_disturbed": float(np.exp(bf.mean())),
            "p_F": float(st.mannwhitneyu(gf, bf).pvalue),
            "ECs_insitu": float(np.exp(ge.mean())) if len(ge) else None,
            "ECs_disturbed": float(np.exp(be.mean())), "p_ECs": float(st.mannwhitneyu(ge, be).pvalue) if len(ge) >= 3 else None,
            "F_combined": float(np.exp(allf.mean())), "sd_lnF_disturbed": float(bf.std()), "sd_lnF_combined": float(allf.std())}
    out["depth_median_insitu"] = float(u.SampleTop_m.median())
    out["depth_median_disturbed"] = float(base.SampleTop_m.median())
    # per stratigraphic unit, in-situ (unpaired) against disturbed
    u["strat"] = u["Stratigrafie"].str.replace("-(MG|WG)", "", regex=True)
    base = base.assign(strat=base["Stratigrafie"].str.replace("-(MG|WG)", "", regex=True))
    out["by_strat"] = {k: {"n_insitu": int(len(g)), "F_insitu": float(np.exp(np.log(g[FF]).mean())),
                           "depth_insitu": float(g.SampleTop_m.median()),
                           "n_disturbed": int((base.strat == k).sum()),
                           "F_disturbed": (float(np.exp(np.log(base.loc[base.strat == k, FF]).mean()))
                                           if (base.strat == k).any() else None),
                           "depth_disturbed": (float(base.loc[base.strat == k, "SampleTop_m"].median())
                                               if (base.strat == k).any() else None)}
                       for k, g in u.groupby("strat")}
    # depth trend of ln F in sand: disturbed only, and disturbed + unpaired in situ (vertical plugs)
    sand = ["zf", "zm", "zg", "z"]
    for key, d_ in [("depth_trend_disturbed", base[base.litho.isin(sand)]),
                    ("depth_trend_all", pd.concat([base[base.litho.isin(sand)], u[u.litho.isin(sand) & ~u.h]]))]:
        rho, pv = st.spearmanr(d_.SampleTop_m, np.log(d_[FF]))
        slope = np.polyfit(np.log10(d_.SampleTop_m.clip(lower=0.1)), np.log(d_[FF]), 1)[0]
        out[key] = {"n": int(len(d_)), "spearman": float(rho), "p": float(pv),
                    "lnF_per_decade_depth": float(slope), "depth_max": float(d_.SampleTop_m.max())}
    return out


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def figure(pr, res, path):
    fig = plt.figure(figsize=(7.4, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    for k, (col_i, col_d, lab, lim) in enumerate([("F_insitu", "F_disturbed", "F [-]", (1.5, 12)),
                                                  ("ECs_insitu", "ECs_disturbed", "ECs [S/m]", (1e-3, 1))]):
        ax = fig.add_subplot(gs[0, k])
        ax.plot(lim, lim, color=INK2, lw=1, ls="--", zorder=1)
        sel = pr.dropna(subset=[col_i, col_d])
        if col_i.startswith("ECs"):
            sel = sel[~sel.ECs_floor]
        for lit, g in sel.groupby("litho"):
            for h, mk in [(False, "o"), (True, "D")]:
                gg = g[g.h == h]
                if len(gg):
                    ax.scatter(gg[col_d], gg[col_i], s=30 if mk == "o" else 26, marker=mk, c=LITHO_COLOR.get(lit, INK2),
                               edgecolors=MARKER_EDGE, linewidths=0.4, zorder=3)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
        if col_i == "F_insitu":
            ticks = [2, 3, 4, 6, 10]
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
                axis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
                axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"disturbed {lab}", fontsize=8.5)
        ax.set_ylabel(f"in situ {lab}", fontsize=8.5)
        ax.set_aspect("equal")
        _style(ax)
        ax.set_title(("a  formation factor" if k == 0 else "b  surface conductivity (floor values left out)"),
                     fontsize=8.5, loc="left", color=INK)
    ax = fig.add_subplot(gs[1, :])
    bh = sorted(pr.borehole.unique())
    for j, b in enumerate(bh):
        g = pr[(pr.borehole == b) & pr.lnF_ratio.notna()]
        rng = np.random.default_rng(j)
        for h, mk in [(False, "o"), (True, "D")]:
            gg = g[g.h == h]
            ax.scatter(j + rng.uniform(-0.18, 0.18, len(gg)), gg.lnF_ratio, s=24, marker=mk,
                       c=[LITHO_COLOR.get(x, INK2) for x in gg.litho], edgecolors=MARKER_EDGE, linewidths=0.4, zorder=3)
        med = res["lnF_ratio"]["by_borehole_sand_not_h"].get(b, {}).get("median")
        if med is not None:
            ax.plot([j - 0.3, j + 0.3], [med, med], color=INK, lw=2, zorder=4)
    ax.axhline(0, color=INK2, lw=1, ls="--")
    allmed = res["lnF_ratio"]["sand_not_h"]["median"]
    ax.axhline(allmed, color=INK, lw=1, ls=":")
    ax.text(len(bh) - 0.55, allmed, f" all sand: {100 * (np.exp(allmed) - 1):+.0f} %", fontsize=7.5, color=INK2,
            va="bottom")
    places = pr.groupby("borehole").place.first()
    ax.set_xticks(range(len(bh)))
    many = len(bh) > 6
    ax.set_xticklabels([f"{b}\n{places[b]}" for b in bh], fontsize=7 if many else 7.5,
                       rotation=30 if many else 0, ha="right" if many else "center")
    ax.set_ylabel("ln(F in situ / F disturbed)", fontsize=8.5)
    ax.set_ylim(-0.6, 1.3)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.set_title("c  per borehole (bar = median of the sand pairs, horizontal plugs excluded)", fontsize=8.5, loc="left",
                 color=INK)
    lith = [l for l in LITHO_COLOR if l in set(pr.loc[pr.lnF_ratio.notna(), "litho"])]
    handles = [plt.Line2D([], [], ls="", marker="o", mfc=LITHO_COLOR[l], mec=MARKER_EDGE, mew=0.4, ms=6, label=l) for l in lith]
    handles += [plt.Line2D([], [], ls="", marker="D", mfc="white", mec=INK2, ms=5, label="horizontal plug (_h)"),
                plt.Line2D([], [], color=INK2, ls="--", lw=1, label="1:1 / no difference")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=7.5,
               handletextpad=0.3, columnspacing=1.0)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    pr, n_insitu, df = load_pairs()
    res = analyse(pr)
    res["insitu_samples"] = n_insitu
    res["horizontal_vs_vertical"] = horizontal_vs_vertical(df)
    res["floor"] = floor_check(df, pr)
    res["unpaired_insitu"] = unpaired_insitu(df)
    pr.to_csv(OUT / "insitu_pairs.csv", index=False)
    (OUT / "insitu_vs_disturbed.json").write_text(json.dumps(res, indent=2))
    figure(pr, res, OUT / "fig_insitu_pairs.png")
    a = res["lnF_ratio"]
    print(f"{res['pairs']} pairs at {len(res['boreholes'])} boreholes; F ratio (median) all "
          f"{a['all']['ratio_median']:.3f} (p={a['all']['p_wilcoxon']:.3f}), sand not _h "
          f"{a['sand_not_h']['ratio_median']:.3f} (p={a['sand_not_h']['p_wilcoxon']:.3f}); ECs ratio "
          f"{res['lnECs_ratio']['all']['ratio_median']:.3f} (p={res['lnECs_ratio']['all']['p_wilcoxon']:.2f})")


if __name__ == "__main__":
    main()
