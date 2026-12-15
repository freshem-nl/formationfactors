"""Refit SIP5 (Revil 2016/2017) and SIP3 (2023) samples with varying fits and salinity points.

Question: is the high SIP5 surface conductivity (ECs) an artefact of the fit or of suspect salinity steps?

SIP3: three pore-water conductivities per sample, fitted in log space, ln(sigma') = ln(sigma_w / F + sigma_s)
(scipy curve_fit, as check_calculation_FormationFactor_SurfaceCond.py; this reproduces the lab table). Steps are
about 0.13 / 0.9 / 9 S/m, or 0.03 / 0.1 / 1 S/m for coarse sand.

SIP5: six steps per sample in data/1-external/revil/data/<Code Revil>.txt (sigma_w, sigma' at 1 Hz in S/m), sorted:
0.031, an intermediate vacuum-saturation step (0.14-0.75, varies per sample), 1.04, 4.17, 9.78 and 14.0 S/m.
The intermediate step was the first saturation and 0.031 S/m was reached from it by downward diffusion.

Each point set is fitted linearly (sigma' = sigma_w / F + sigma_s) and in log space. A fit with F <= 0 failed; a
fit with sigma_s <= 1e-4 S/m is at the lab's floor and its ECs is treated as missing. Results are summarised as
geometric means per lithoclass, with the samples of grouping_explorer.lab.samples (default options).

Output in data/4-output/sip5_refit.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "grouping_explorer"))
os.chdir(REPO)
import lab  # noqa: E402

REVIL = REPO / "data" / "1-external" / "revil"
FN_2017 = REVIL / "data_sampling_surface_conductance_results2JD.xlsx"
OUT = REPO / "data" / "4-output" / "sip5_refit"
W3 = [f"SIP3{x}_PoreWaterCond_Sigmaw_S/m" for x in "abc"]
B3 = [f"SIP3{x}_InPhaseCond_Sigmaaccent1Hz_S/m" for x in "abc"]
SIP3_HIGH_STEPS = (0.133, 0.9, 9.05)  # median sigma_w of the 1 / 10 S/m set

# SIP5 point sets: indices into the six sorted steps (0.031, intermediate, 1.04, 4.17, 9.78, 14.0), or "sip3like"
SIP5_SETS = {
    "all": ([0, 1, 2, 3, 4, 5], "all six steps"),
    "report4": ([0, 1, 2, 3], "0.031–4.17 (the four steps of the 2016 report)"),
    "no_mid": ([0, 2, 3, 4, 5], "without the intermediate step"),
    "no_low": ([2, 3, 4, 5], "1.04–14.0 (without 0.031 and the intermediate step)"),
    "p1_4_10": ([2, 3, 4], "1.04, 4.17 and 9.78"),
    "p1_10": ([2, 4], "1.04 and 9.78 (as SIP3 1 and 10 S/m)"),
    "p4_14": ([3, 4, 5], "4.17–14.0"),
    "sip3like": ("sip3like", "closest to the SIP3 steps 0.13 / 0.9 / 9"),
}
SIP3_SETS = {
    "all": ([0, 1, 2], "all three steps"),
    "no_first": ([1, 2], "without the first (lowest) step"),
}


def read_raw(code):
    """Sorted (sigma_w, sigma') of a SIP5 sample, or None if the file is missing."""
    fn = REVIL / "data" / f"{code}.txt"
    if not fn.exists():
        return None
    rows = []
    for line in fn.read_text(errors="replace").splitlines():
        t = line.split()
        if len(t) >= 2 and re.match(r"^-?[\d.]", t[0]):
            rows.append((float(t[0]), float(t[1])))
    return np.array(sorted(rows))


def fit_log(w, b):
    """F, sigma_s of ln(sigma') = ln(sigma_w / F + sigma_s); exact through two points."""
    if len(w) == 2:
        return fit_lin(w, b)
    try:
        (a, s), _ = curve_fit(lambda x, a, s: np.log(a * x + s), w, np.log(b), p0=(0.1, 0.001), maxfev=5000)
        return 1 / a, s
    except (RuntimeError, ValueError):
        return np.nan, np.nan


def fit_lin(w, b):
    a, s = np.polyfit(w, b, 1)
    return 1 / a, s


FITS = {"log": fit_log, "lin": fit_lin}


def closest(w, targets):
    """Indices of the points of w closest in ln to each target, each point used once."""
    free, idx = list(range(len(w))), []
    for t in targets:
        i = min(free, key=lambda j: abs(np.log(w[j] / t)))
        idx.append(i)
        free.remove(i)
    return sorted(idx)


def status(F, E):
    if not np.isfinite(F) or F <= 0:
        return "failed"
    return "floor" if not E > lab.ECS_FLOOR else "ok"


def sip5_samples():
    """SIP5 samples used in the statistics, with the Revil code, published F / ECs and the raw points."""
    tbl = lab.load_lab()
    d17 = pd.read_excel(FN_2017, "data")
    d17["top"] = d17["Depth (m below ground level)"].str.split("-").str[0].astype(float)
    s5 = tbl[tbl["sip5_used"]].merge(
        d17[["X coordinate", "Y coordinate", "top", "Code Revil", "Combined field code"]],
        left_on=["X_RD_m", "Y_RD_m", "SampleTop_m"], right_on=["X coordinate", "Y coordinate", "top"], how="left")
    assert s5["Code Revil"].notna().all() and len(s5) == 72
    used = lab.used(lab.samples())
    s5 = s5[s5["id"].isin(used["id"])]
    s5 = s5.assign(raw=s5["Code Revil"].map(read_raw))
    return s5.rename(columns={"Code Revil": "code", "Combined field code": "tag_2017", "Boornummer": "borehole",
                              "SampleTop_m": "depth", "F5": "F_pub", "E5": "ECs_pub"})[
        ["id", "litho", "strat", "borehole", "depth", "code", "tag_2017", "F_pub", "ECs_pub", "raw"]]


def sip3_samples():
    """SIP3 samples used in the statistics, with their three steps and the salinity set."""
    used = lab.used(lab.samples())
    tbl = lab.load_lab().set_index("id")
    s3 = used[~used["sip5"]][["id", "litho", "strat", "F", "ECs"]].copy()
    t = tbl.loc[s3["id"]]
    s3["w"] = list(t[W3].to_numpy(float))
    s3["b"] = list(t[B3].to_numpy(float))
    s3["salinity_set"] = np.where(t[W3[2]].to_numpy(float) > 3, "0.13/0.9/9", "0.03/0.1/1")
    s3.loc[t[W3 + B3].isna().any(axis=1).to_numpy(), "salinity_set"] = "incomplete"
    return s3.reset_index(drop=True)


def refit_sip5(s5):
    rows = []
    for _, r in s5.iterrows():
        rows.append({"id": r["id"], "set": "published", "fit": "published", "F": r["F_pub"], "ECs": r["ECs_pub"]})
        if r["raw"] is None:
            continue
        w, b = r["raw"][:, 0], r["raw"][:, 1]
        for name, (idx, _) in SIP5_SETS.items():
            i = closest(w, SIP3_HIGH_STEPS) if idx == "sip3like" else idx
            for fit, f in FITS.items():
                if len(i) == 2 and fit == "lin":
                    continue  # identical to log
                F, E = f(w[i], b[i])
                rows.append({"id": r["id"], "set": name, "fit": fit, "F": F, "ECs": E})
    out = pd.DataFrame(rows).merge(s5[["id", "litho"]], on="id")
    out["status"] = [status(F, E) for F, E in zip(out["F"], out["ECs"])]
    return out.assign(data="SIP5")


def refit_sip3(s3):
    rows = []
    for _, r in s3.iterrows():
        rows.append({"id": r["id"], "set": "published", "fit": "published", "F": r["F"],
                     "ECs": r["ECs"] if r["ECs"] == r["ECs"] else 0.0, "salinity_set": r["salinity_set"]})
        if r["salinity_set"] == "incomplete":
            continue
        for name, (idx, _) in SIP3_SETS.items():
            for fit, f in FITS.items():
                if len(idx) == 2 and fit == "lin":
                    continue
                F, E = f(r["w"][idx], r["b"][idx])
                rows.append({"id": r["id"], "set": name, "fit": fit, "F": F, "ECs": E,
                             "salinity_set": r["salinity_set"]})
                if name == "no_first" and r["salinity_set"] == "0.13/0.9/9":
                    rows.append({**rows[-1], "set": "no_first_hi"})  # on 0.9 and 9 S/m, as SIP5 1.04 + 9.78
    out = pd.DataFrame(rows).merge(s3[["id", "litho"]], on="id")
    out["status"] = [status(F, E) for F, E in zip(out["F"], out["ECs"])]
    return out.assign(data="SIP3")


def gm(v):
    v = np.asarray(v, float)
    return float(np.exp(np.mean(np.log(v)))) if len(v) else np.nan


def litho_summary(fits):
    """Geometric mean F (fits with F > 0) and ECs (fits not at the floor) per data set, variant and lithoclass."""
    rows = []
    for (data, s, fit, li), g in fits.groupby(["data", "set", "fit", "litho"]):
        okF = g[g["status"] != "failed"]
        okE = g[g["status"] == "ok"]
        rows.append({"data": data, "set": s, "fit": fit, "litho": li, "n": len(g), "n_failed": int(
            (g["status"] == "failed").sum()), "n_floor": int((g["status"] == "floor").sum()),
            "F_gm": gm(okF["F"]), "ECs_gm": gm(okE["ECs"]),
            "ECs_sd_ln": float(np.log(okE["ECs"]).std()) if len(okE) > 1 else np.nan})
    return pd.DataFrame(rows)


def agreement(fits5):
    pub = fits5[fits5["set"] == "published"].set_index("id")[["F", "ECs"]]
    rows = []
    for (s, fit), g in fits5[fits5["set"] != "published"].groupby(["set", "fit"]):
        g = g.join(pub, on="id", rsuffix="_pub")
        rows.append({"set": s, "fit": fit, "F_within_2pct": (abs(g["F"] / g["F_pub"] - 1) < 0.02).mean(),
                     "ECs_within_5pct": (abs(g["ECs"] / g["ECs_pub"] - 1) < 0.05).mean(),
                     "F_ratio_median": (g["F"] / g["F_pub"]).median(),
                     "ECs_ratio_median": (g["ECs"] / g["ECs_pub"]).median()})
    return pd.DataFrame(rows)


def raw_points(s5, s3):
    """All measured (sigma_w, sigma') points of both data sets, with the step label."""
    pts = []
    for _, r in s3[s3["salinity_set"] != "incomplete"].iterrows():
        for k in range(3):
            pts.append(("SIP3", r["id"], r["litho"], r["salinity_set"], k, r["w"][k], r["b"][k]))
    for _, r in s5.iterrows():
        if r["raw"] is not None:
            for k, (w, b) in enumerate(r["raw"]):
                pts.append(("SIP5", r["id"], r["litho"], "SIP5", k, w, b))
    return pd.DataFrame(pts, columns=["data", "id", "litho", "salinity_set", "step", "w", "b"])


W_BINS = [0.02, 0.045, 0.2, 0.7, 1.2, 5, 11, 15]


def bulk_ratio(pts):
    """Median sigma' per lithoclass and sigma_w bin, and the SIP5 / SIP3 ratio."""
    p = pts.assign(w_bin=pd.cut(pts["w"], W_BINS))
    m = p.groupby(["litho", "w_bin", "data"], observed=True)[["w", "b"]].median().unstack("data")
    n = p.groupby(["litho", "w_bin", "data"], observed=True).size().unstack("data")
    out = pd.DataFrame({"w_SIP3": m[("w", "SIP3")], "w_SIP5": m[("w", "SIP5")], "b_SIP3": m[("b", "SIP3")],
                        "b_SIP5": m[("b", "SIP5")], "n_SIP3": n.get("SIP3"), "n_SIP5": n.get("SIP5")})
    out["ratio"] = out["b_SIP5"] / out["b_SIP3"]
    return out.reset_index()


def compute():
    s5, s3 = sip5_samples(), sip3_samples()
    fits = pd.concat([refit_sip5(s5), refit_sip3(s3)], ignore_index=True)
    pts = raw_points(s5, s3)
    mono = [bool(np.any(np.diff(r[:, 1]) <= 0)) for r in s5["raw"] if r is not None]
    return {"s5": s5, "s3": s3, "fits": fits, "summary": litho_summary(fits), "agreement": agreement(
        fits[fits["data"] == "SIP5"]), "points": pts, "bulk": bulk_ratio(pts),
        "missing_raw": s5.loc[s5["raw"].isna(), ["code", "tag_2017"]], "n_nonmonotonic": sum(mono),
        "n_raw": len(mono)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = compute()
    r["fits"].to_csv(OUT / "refits_per_sample.csv", index=False)
    r["summary"].to_csv(OUT / "refits_per_lithoclass.csv", index=False)
    r["agreement"].to_csv(OUT / "sip5_refits_vs_published.csv", index=False)
    r["bulk"].to_csv(OUT / "raw_bulk_sip5_vs_sip3.csv", index=False)
    pd.set_option("display.width", 250)
    s = r["summary"]
    s = s[s["litho"].isin(["k", "kz", "zf", "zm"])]
    print(s.pivot_table(index=["data", "set", "fit"], columns="litho", values="ECs_gm").round(3).to_string())
    print(s.pivot_table(index=["data", "set", "fit"], columns="litho", values="F_gm").round(2).to_string())
    print(r["agreement"].round(3).to_string(index=False))
    print("missing raw files:", r["missing_raw"].values.tolist(), "| non-monotonic:", r["n_nonmonotonic"],
          "of", r["n_raw"])
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
