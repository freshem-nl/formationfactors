"""ECs / F scatter of the Naaldwijk samples NAWA (Walcheren) and NAWO (Wormer) per lithoclass, with the group
statistics of the current grouping (v5n: v4 groups) and the test-based grouping (v5g).

Shows why the two groupings differ for NAWA / NAWO: the samples are the same in both runs (no ECs floor values, no
unpaired in-situ samples), but NAWO has a much higher ECs than NAWA at the same F, which the tests pick up and the
manual v4 merge (kz NAWA+NAWO, no unit groups in k) does not.

Run from the repository root:
    python src/5-visualize/plot_nawa_nawo_ff_ecs.py [--out reports/lab_table_comparison/fig_nawa_nawo_ff_ecs.png]
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
from ff_ecs_groups import FACIES_CODES  # noqa: E402
from plot_grouping_comparison import SPECIAL_TESTS, SPECIAL_V4  # noqa: E402

FN = Path("data/1-external/20261113_tbl20_WPchloride_FFdata.xlsx")
FF, ECS = "SIP3_FormationFactor_F_3W_unitless", "SIP3_SurfCond_Sigmas_3W_S/m"
ECS_FLOOR = 1.01e-4
RUNS = {"v5n": "data/4-output/ff_ecs_uncertainty_20261113_nofloor/SIP3_SIP5_combined",
        "v5g": "data/4-output/ff_ecs_uncertainty_20261113_tests/SIP3_SIP5_combined"}
SPECIAL = {"v5n": SPECIAL_V4, "v5g": SPECIAL_TESTS}  # unit groups the look-up table of each run uses
LITHOS = [("k", "klei"), ("kz", "kleiig zand, zandige klei en leem"), ("zf", "zand fijn")]
UNIT_COL = {"NAWA": "#2a78d6", "NAWO": "#eb6834"}
INK, INK2, MUTED, GREY = "#1f1f1d", "#3a3a37", "#9b9a94", "#c8c7c1"


def load() -> pd.DataFrame:
    """Lab samples as in stat_analysis_ff_surfcond_lithostrat.py (SIP3 + SIP5), with the sample type."""
    a = pd.read_excel(FN, keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    key = a["Boornummer"] + "_" + a["Sample_Nr"].str[2:]
    twins = set(key[~a["Type_name"].str.contains("inSitu")])
    a["sample_type"] = np.select(
        [a["Type_name"] == "FF_Disturbed", (a["Type_name"] == "FF_inSitu") & ~key.isin(twins),
         a["Type_name"] == "FF_inSitu"], ["disturbed", "in-situ unpaired", "in-situ paired"], "other")
    df = a[a.sample_type != "other"].copy()
    m = df[ECS].isna() & (df["FF_SIP5"] == "Yes")
    df.loc[m, [ECS, FF]] = df.loc[m, ["SIP5_SurfCond_Sigmas_S/m", "SIP5_FormationFactor_F5_unitless"]].values
    m = df["LITHOKLASSE_CD"].isna() & df["StratLithoklasse"].notna()
    df.loc[m, "LITHOKLASSE_CD"] = df.loc[m, "StratLithoklasse"].str[-2:]
    df = df[df[FF].notna() & df[ECS].notna() & df["LITHOKLASSE_CD"].notna() & df["Stratigrafie"].notna()
            & df["StratLithoklasse"].notna() & (df["Stratigrafie"] != "AAOM")].copy()
    df["Stratigrafie"] = df["Stratigrafie"].str.replace("-(MG|WG)", "", regex=True)
    df[[FF, ECS]] = df[[FF, ECS]].astype(float)
    df["floor"] = df[ECS] <= ECS_FLOOR
    return df


def group_stats():
    """Group (F, ECs) medians used by each run: unit groups and the marine facies group per lithoclass."""
    out = {}
    for run, d in RUNS.items():
        stl = pd.read_csv(Path(d) / "dunn_test_results_lithostrat/median_mean_std_stratlitho_manual_groups.csv")
        fac = pd.read_csv(Path(d) / "for_monte_carlo/lithofacies_for_monte_carlo.csv")
        lit = pd.read_csv(Path(d) / "for_monte_carlo/litho_for_monte_carlo.csv").set_index("LITHOKLASSE_CD")
        for l_, _ in LITHOS:
            g = {}
            for grp in ("NAWA", "NAWO", "NAWA+NAWO"):
                if (l_, grp) not in SPECIAL[run]:
                    continue
                r = stl[(stl.LITHOKLASSE_CD == l_) & (stl.strat_group == grp)]
                if len(r):
                    g[grp] = (np.exp(r.mean_log_ff.iloc[0]), np.exp(r.mean_log_surfcond.iloc[0]), int(r.n.iloc[0]))
            f = fac[(fac.LITHOKLASSE_CD == l_) & fac.facies_group.str.split("+").apply(lambda x: "marien" in x)]
            if len(f):
                g["facies " + f.facies_group.iloc[0]] = (np.exp(f.mean_log_ff.iloc[0]),
                                                         np.exp(f.mean_log_surfcond.iloc[0]), int(f.n.iloc[0]))
            else:
                r = lit.loc[l_]
                g["lithoclass"] = (np.exp(r.mean_log_ff), np.exp(r.mean_log_surfcond), int(r.n))
            out[(run, l_)] = g
    return out


def used_by(run, litho, unit, groups):
    """The group whose statistics a NAWA / NAWO voxel of this lithoclass gets in this run."""
    g = groups[(run, litho)]
    for k in (unit, "NAWA+NAWO"):
        if k in g and unit in k.split("+"):
            return k
    return next(k for k in g if k.startswith("facies") or k == "lithoclass")


def main(out: Path):
    df = load()
    df = df[df.sample_type.isin(["disturbed", "in-situ unpaired", "in-situ paired"])]
    marine = set(FACIES_CODES["marien"])
    groups = group_stats()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharex=True, sharey=True, constrained_layout=True)
    for ax, (litho, name) in zip(axes, LITHOS):
        d = df[df.LITHOKLASSE_CD == litho]
        used = d[d.sample_type != "in-situ paired"]
        other = used[used.Stratigrafie.isin(marine - {"NAWA", "NAWO"})]
        rest = used[~used.Stratigrafie.isin(marine)]
        ax.scatter(rest[ECS], rest[FF], s=10, color="#e6e5e0", lw=0, zorder=1)
        ax.scatter(other[ECS], other[FF], s=16, color=GREY, lw=0, zorder=2)
        for u, col in UNIT_COL.items():
            x = used[used.Stratigrafie == u]
            ax.scatter(x[ECS], x[FF], s=34, color=col, edgecolor="white", lw=0.7, zorder=4)
            p = d[(d.Stratigrafie == u) & (d.sample_type == "in-situ paired")]
            ax.scatter(p[ECS], p[FF], s=34, facecolor="none", edgecolor=col, lw=1.0, zorder=4)
        # group medians: v5n hollow square, v5g filled diamond, for the group a NAWA / NAWO voxel gets
        lines = []
        for u, col in UNIT_COL.items():
            for run, mk, fill in (("v5n", "s", "none"), ("v5g", "D", None)):
                k = used_by(run, litho, u, groups)
                F, E, n = groups[(run, litho)][k]
                ax.scatter(E, F, s=130, marker=mk, facecolor=fill or col, edgecolor=col if fill else INK,
                           lw=1.8 if fill else 1.0, zorder=6)
                lines.append(f"{u} → {run}: {k} (n = {n}, F {F:.2f}, ECs {E:.3f})")
        a = used[used.Stratigrafie == "NAWA"]
        b = used[used.Stratigrafie == "NAWO"]
        pe = mannwhitneyu(np.log(a[ECS]), np.log(b[ECS])).pvalue
        pf = mannwhitneyu(np.log(a[FF]), np.log(b[FF])).pvalue
        ax.axvline(ECS_FLOOR, color=MUTED, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{litho}  ({name})", loc="left", fontsize=11, color=INK)
        ax.text(0.02, 0.98, f"NAWA n = {len(a)}, NAWO n = {len(b)}\nNAWA vs NAWO (Mann–Whitney):\n"
                f"ECs p = {pe:.4f}, F p = {pf:.2f}\nsamples at the ECs floor: "
                f"{int(d[d.Stratigrafie.isin(['NAWA', 'NAWO'])].floor.sum())}",
                transform=ax.transAxes, va="top", fontsize=8, color=INK2)
        ax.text(0.02, 0.02, "\n".join(lines), transform=ax.transAxes, va="bottom", fontsize=6.8, color=INK2)
        ax.set_xlabel("ECs [S/m]", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK2)
    axes[0].set_ylabel("formation factor F [-]", fontsize=9)
    axes[0].set_xlim(5e-5, 2)
    axes[0].set_ylim(1.2, 15)
    for ax in axes:
        ax.text(ECS_FLOOR * 1.15, 2.2, "ECs floor", fontsize=7, color=MUTED, rotation=90, va="bottom")
    handles = [Line2D([], [], marker="o", ls="", color=UNIT_COL["NAWA"], label="NAWA (Walcheren)"),
               Line2D([], [], marker="o", ls="", color=UNIT_COL["NAWO"], label="NAWO (Wormer)"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=INK2, label="in-situ sample with a disturbed twin "
                      "(not used)"),
               Line2D([], [], marker="o", ls="", color=GREY, label="other marine units"),
               Line2D([], [], marker="o", ls="", color="#e6e5e0", label="other facies"),
               Line2D([], [], marker="s", ls="", mfc="none", mec=INK2, ms=9, mew=1.6,
                      label="group median v5n (v4 groups)"),
               Line2D([], [], marker="D", ls="", mfc=MUTED, mec=INK, ms=8, label="group median v5g (tests)")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Naaldwijk samples NAWA / NAWO in F–ECs space (20261113 lab table, disturbed + unpaired in-situ "
                 "samples); markers per unit show the group statistics a voxel of that unit gets",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/lab_table_comparison/fig_nawa_nawo_ff_ecs.png"))
    main(ap.parse_args().out)
