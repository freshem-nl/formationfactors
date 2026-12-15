"""SIP5 samples: near-duplicates (same site and geology), measurement error and their effect on group statistics.

The 72 SIP5 samples of the lab table are the 2017 Revil samples
(data/1-external/revil/data_sampling_surface_conductance_results2JD.xlsx): 9 boreholes in 4 clusters.

1. Distances between the SIP5 boreholes and every other borehole of the lab table.
2. Measurement error from the in-situ/disturbed twins (same core, same depth, measured twice), as the sd of the
   ln difference / sqrt(2). This includes sample preparation, so it is an upper bound of the lab error.
3. Pooled within-group sd (borehole x stratigraphy x lithoclass) and the intra-class correlation (ICC) of
   borehole within each lithoclass, with the effective sample size n_eff = n / (1 + (m - 1) ICC).
4. Lithoclass and lithoclass-facies ln-statistics for: all samples, without the suspect sample, SIP5 near-duplicates
   collapsed to one mean per borehole or per site, and without SIP5.
5. Adjacent SIP5 samples (same borehole and StratLithoklasse, at most 0.5 m apart) and their differences.

Samples as in the look-up table scripts (grouping_explorer.lab.samples, default options). Run from anywhere; output in
data/4-output/sip5_duplicates.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "grouping_explorer"))
os.chdir(REPO)
import lab  # noqa: E402

OUT = REPO / "data" / "4-output" / "sip5_duplicates"
SAME_SITE = {"B48B9745": "B48B9744"}  # 151 m apart, same NAWA zand sequence
# F = 1.44 at porosity 0.45 is below the lower bound 1/phi; Revil's sheet tags it B02_E like CD_0580586134 (mix-up)
SUSPECT = [("B48B9742", 2.6)]


def pooled_sd(df, col, key):
    g = df.dropna(subset=[col]).groupby(key)[col]
    ss = g.apply(lambda v: ((v - v.mean()) ** 2).sum()).sum()
    dof = (g.size() - 1).sum()
    return np.sqrt(ss / dof), int(dof)


def icc(df, col, key):
    """One-way random-effects ICC (unbalanced groups)."""
    d = df.dropna(subset=[col])
    g = d.groupby(key)[col]
    k, n = g.ngroups, len(d)
    n_i = g.size()
    msw = g.apply(lambda v: ((v - v.mean()) ** 2).sum()).sum() / (n - k)
    msb = (n_i * (g.mean() - d[col].mean()) ** 2).sum() / (k - 1)
    n0 = (n - (n_i ** 2).sum() / n) / (k - 1)
    s2b = max((msb - msw) / n0, 0.0)
    return s2b / (s2b + msw), n, k


def collapse_sip5(df, key):
    s5 = df[df["sip5"]]
    c = s5.groupby(key, as_index=False).agg(litho=("litho", "first"), facies=("facies", "first"),
                                             lnF=("lnF", "mean"), lnE=("lnE", "mean"))
    c["sip5"] = True
    return pd.concat([df[~df["sip5"]], c], ignore_index=True)


def twin_differences():
    """ln differences of the in-situ/disturbed twins (same core and depth): F and ECs (both above the floor)."""
    all_lab = lab.load_lab()
    key = all_lab["Boornummer"] + "_" + all_lab["Sample_Nr"].str[2:]
    ins = all_lab[all_lab["type"] == "insitu_paired"].assign(key=key)
    dis = all_lab[all_lab["type"] == "disturbed"].assign(key=key)
    tw = ins.merge(dis, on="key", suffixes=("_i", "_d"))
    tw = tw[tw["F3_i"].notna() & tw["F3_d"].notna()]
    ok = (tw["E3_i"] > lab.ECS_FLOOR) & (tw["E3_d"] > lab.ECS_FLOOR)
    return np.log(tw["F3_i"] / tw["F3_d"]).to_numpy(), np.log(tw.loc[ok, "E3_i"] / tw.loc[ok, "E3_d"]).to_numpy()


def adjacent_pairs(max_gap=0.5):
    """SIP5 samples of the same borehole, stratigraphy and lithoclass at most max_gap m apart."""
    t = lab.load_lab()
    s = t[t["sip5_used"]].sort_values(["Boornummer", "SampleTop_m"])
    rows = []
    for bh, g in s.groupby("Boornummer"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.loc[i], g.loc[j]
                gap = b["SampleTop_m"] - a["SampleBottom_m"]
                if gap <= max_gap and a["StratLithoklasse"] == b["StratLithoklasse"]:
                    rows.append({"borehole": bh, "lithostrat": a["StratLithoklasse"],
                                 "interval_1": f"{a['SampleTop_m']}–{a['SampleBottom_m']}",
                                 "interval_2": f"{b['SampleTop_m']}–{b['SampleBottom_m']}", "gap_m": round(gap, 2),
                                 "F_1": a["F5"], "F_2": b["F5"], "ECs_1": a["E5"], "ECs_2": b["E5"],
                                 "dlnF": abs(np.log(a["F5"] / b["F5"])), "dlnE": abs(np.log(a["E5"] / b["E5"]))})
    return pd.DataFrame(rows)


def same_litho_pairs(u):
    """|ln differences| of all SIP5 sample pairs of the same lithoclass in different boreholes."""
    s = u[u["sip5"]]
    df, de = [], []
    for _, g in s.groupby("litho"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if g.loc[i, "borehole"] != g.loc[j, "borehole"]:
                    df.append(abs(g.loc[i, "lnF"] - g.loc[j, "lnF"]))
                    de.append(abs(g.loc[i, "lnE"] - g.loc[j, "lnE"]))
    return np.array(df), np.array(de)


def compute():
    u = lab.used(lab.samples()).copy()
    u["lnF"], u["lnE"] = np.log(u["F"]), np.log(u["ECs"])
    u["site"] = u["borehole"].replace(SAME_SITE)
    suspect = pd.Series(False, index=u.index)
    for bh, depth in SUSPECT:
        suspect |= (u["borehole"] == bh) & np.isclose(u["depth"], depth)

    # 1. distances
    b = u.groupby("borehole").agg(x=("X_RD_m", "first"), y=("Y_RD_m", "first"), n=("id", "size"),
                                  n_sip5=("sip5", "sum"))
    b5 = b[b["n_sip5"] > 0]
    dist = pd.DataFrame(cdist(b5[["x", "y"]], b[["x", "y"]]), index=b5.index, columns=b.index)
    near = [(bh, other, round(d), int(b.loc[other, "n_sip5"] > 0))
            for bh in b5.index for other, d in dist.loc[bh].drop(bh).nsmallest(3).items()]
    near = pd.DataFrame(near, columns=["borehole", "neighbour", "distance_m", "neighbour_is_sip5"])
    nearest_sip3 = dist[b.index[b["n_sip5"] == 0]].min(axis=1)

    # 2. measurement error from twins
    d_f, d_e = twin_differences()

    def mad(v):
        return 1.4826 * np.median(np.abs(v - np.median(v)))
    err = pd.DataFrame({"var": ["lnF", "lnE"], "n_pairs": [len(d_f), len(d_e)],
                        "sd_meas": [d_f.std(ddof=1) / np.sqrt(2), d_e.std(ddof=1) / np.sqrt(2)],
                        "sd_meas_robust": [mad(d_f) / np.sqrt(2), mad(d_e) / np.sqrt(2)]})

    # 3. within-group spread and clustering
    for name, sub in [("SIP5", u[u["sip5"]]), ("SIP3", u[~u["sip5"]])]:
        for col in ["lnF", "lnE"]:
            err.loc[err["var"] == col, f"sd_within_bh_{name}"] = pooled_sd(sub, col, ["borehole", "strat", "litho"])[0]
    adj = adjacent_pairs()
    err["sd_adjacent_sip5"] = [np.sqrt((adj["dlnF"] ** 2).mean() / 2), np.sqrt((adj["dlnE"] ** 2).mean() / 2)]
    rows = []
    for name, sub in [("SIP5", u[u["sip5"]]), ("SIP3", u[~u["sip5"]]), ("all", u)]:
        for litho, d in sub.groupby("litho"):
            if len(d) < 5 or d["borehole"].nunique() < 2:
                continue
            for col in ["lnF", "lnE"]:
                r, n, k = icc(d, col, "borehole")
                rows.append((name, litho, col, n, k, r, n / (1 + (n / k - 1) * r), d[col].std()))
    icc_t = pd.DataFrame(rows, columns=["set", "litho", "var", "n", "boreholes", "icc", "n_eff", "sd_total"])

    # 4. effect on group statistics
    clean = u[~suspect]
    variants = {"all": u, "no_suspect": clean,
                "collapse_borehole": collapse_sip5(clean, ["borehole", "strat", "litho"]),
                "collapse_site": collapse_sip5(clean, ["site", "strat", "litho"]),
                "no_sip5": u[~u["sip5"]]}
    out = []
    for name, d in variants.items():
        for keys in (["litho"], ["litho", "facies"]):
            for k, g in d.groupby(keys):
                out.append(("-".join(map(str, k)), name, len(g), int(g["sip5"].sum()), g["lnF"].mean(),
                            g["lnF"].std(), g["lnE"].mean(), g["lnE"].std()))
    t = pd.DataFrame(out, columns=["group", "variant", "n", "n_sip5", "mean_lnF", "sd_lnF", "mean_lnE", "sd_lnE"])
    t = t[t["group"].isin(t.loc[(t["variant"] == "all") & (t["n_sip5"] > 0), "group"])]
    return {"samples": u, "neighbours": near, "nearest_sip3_m": nearest_sip3, "boreholes": b5, "error": err,
            "icc": icc_t, "group_stats": t, "variants": list(variants), "adjacent": adj,
            "twin_dlnF": d_f, "twin_dlnE": d_e, "litho_pairs": same_litho_pairs(u)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = compute()
    r["neighbours"].to_csv(OUT / "sip5_borehole_neighbours.csv", index=False)
    r["error"].to_csv(OUT / "measurement_error_vs_within_borehole.csv", index=False)
    r["icc"].to_csv(OUT / "icc_borehole_per_lithoclass.csv", index=False)
    r["group_stats"].to_csv(OUT / "group_stats_variants.csv", index=False)
    r["adjacent"].to_csv(OUT / "adjacent_pairs.csv", index=False)
    print(r["neighbours"].to_string(index=False), "\n")
    print(r["error"].round(3).to_string(index=False), "\n")
    print(r["adjacent"].round(3).to_string(index=False), "\n")
    t = r["group_stats"]
    print(t.pivot(index="group", columns="variant", values="mean_lnE")[r["variants"]].round(2).to_string())
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()

