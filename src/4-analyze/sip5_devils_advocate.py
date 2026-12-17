"""Devil's advocate: could the SIP3 values be wrong and the SIP5 values right?

Tests that do not take either data set as the truth:
1. raw:     can SIP3 have missed a high ECs? ECs cannot exceed sigma' at the lowest step, whatever the fit.
2. polar:   ECs expected from the polarisation, Mn / R with R = 0.10 (theory of the lab), for both data sets.
3. clean:   the clean reference sand (Sd184) that the lab measured together with SIP5 (Revil et al. 2017, Table 1).
4. field:   ECPT logs. Ground cannot conduct less than its ECs. (a) Zeeland, below NAP -1 m, lithoclass of GeoTOP; (b) at the SIP3
            boreholes: field conductivity against the ECs of the sample at that depth, and 6.8 times that ECs.
5. salt:    surface conductivity that rises with salinity (Waxman-Smits type B), per salinity step.
6. F:       cementation exponent m with the same porosity method for both data sets.

Field values are converted from 11 C (assumed groundwater temperature) to 25 C with 2 % per degree. Logs recorded in steps of 0.1 S/m are
left out. Output in data/4-output/sip5_devils_advocate.
"""
import importlib
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "4-analyze"))
os.chdir(REPO)
por = importlib.import_module("sip5_porosity_lithostrat")
geo, ref, gm = por.geo, por.geo.ref, por.gm
lab = ref.lab

OUT = REPO / "data" / "4-output" / "sip5_devils_advocate"
ECPT = REPO / "data" / "1-external" / "geophys_data" / "all_ecpt_data_clean.csv"
GEOTOP = REPO / "data" / "1-external" / "geotop" / "geotop_2026.nc"
LITHOS = ["k", "kz", "zf", "zm"]
LITHOK = {2: "k", 3: "kz", 5: "zf", 6: "zm"}
HOLOCENE_MARINE = [1030, 1050, 1100, 1110]           # GeoTOP: NAWA and NAWO
R_THEORY = 0.10
T25 = 1 / (1 + 0.02 * (11 - 25))
CLEAN = {"F": 3.6, "ECs": 0.006, "phi": 0.387, "cec": 0.096}


def samples(p):
    u = p["samples"].copy()
    t = lab.load_lab().set_index("id")
    u["Mn"] = u["mn_paper"].fillna(u["mn"]).where(lambda v: v > 0)
    b = t.loc[u["id"], ref.B3].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        u["low"] = np.nanmin(b, axis=1)
    raw = {i: r for i, r in zip(ref.sip5_samples()["id"], ref.sip5_samples()["raw"]) if r is not None}
    u["low"] = u["id"].map({i: r[0, 1] for i, r in raw.items()}).fillna(u["low"])
    u["mid_depth"] = (t.loc[u["id"], "SampleTop_m"].to_numpy(float) + t.loc[u["id"], "SampleBottom_m"].to_numpy(float)) / 2
    return u, raw, t


def raw_bound(u):
    n = u[u["strat"].isin(geo.UNITS)]
    rows = []
    for li in LITHOS:
        a, b = n[(n["litho"] == li) & n["sip5"]], n[(n["litho"] == li) & ~n["sip5"] & n["low"].notna()]
        rows.append({"litho": li, "n3": len(b), "ECs5": a["ECs"].median(), "low3": b["low"].median(), "below": int((b["low"] < a["ECs"].median()).sum())})
    return pd.DataFrame(rows).set_index("litho")


def polar(u):
    q = u[u["Mn"].notna() & u["ECs"].notna() & u["litho"].isin(LITHOS)]
    return q.groupby(["litho", "sip5"]).agg(n=("id", "size"), Mn=("Mn", gm), ECs=("ECs", gm)).assign(from_mn=lambda d: d["Mn"] / R_THEORY)


def ecpt():
    e = pd.read_csv(ECPT, usecols=["ecpt_id", "x_rd", "y_rd", "surface_level_m", "depth_m", "ec_sm"])
    e = e[e["ec_sm"] > 0]
    coarse = e.groupby("ecpt_id")["ec_sm"].agg(lambda s: ((s * 10 - (s * 10).round()).abs() < 1e-6).mean() > 0.5 or s.nunique() < 20)
    return e[~e["ecpt_id"].map(coarse).astype(bool)], int(coarse.sum())


def field_zeeland(e, u, top=-1.0):
    e = e[(e["x_rd"] < 76000) & e["y_rd"].between(358000, 420000)].copy()
    e["z"] = e["surface_level_m"] - e["depth_m"]
    e = e[e["z"] < top]
    out = []
    with xr.open_dataset(GEOTOP) as ds:
        x0, y0 = int(ds["x"][0]), int(ds["y"][0])
        for i, g in e.groupby("ecpt_id"):
            c = ds[["strat", "lithok"]].isel(x=int((g["x_rd"].iloc[0] - x0) // 100), y=int((g["y_rd"].iloc[0] - y0) // 100)).load()
            k = np.floor((g["z"] - float(ds["z"][0])) / 0.5).astype(int)
            g, k = g[k >= 0], k[k >= 0]
            out.append(pd.DataFrame({"id": i, "voxel": k, "strat": c["strat"].values[k], "lk": c["lithok"].values[k], "ec": g["ec_sm"] * T25}))
    v = pd.concat(out)
    v = v[v["strat"].isin(HOLOCENE_MARINE) & v["lk"].isin(LITHOK)].assign(litho=lambda d: d["lk"].map(LITHOK))
    v = v.groupby(["id", "voxel", "litho"], as_index=False)["ec"].median()
    n = u[u["strat"].isin(geo.UNITS) & u["ECs"].notna()]
    rows = []
    for li in LITHOS:
        q, a, b = v[v["litho"] == li], n[(n["litho"] == li) & n["sip5"]]["ECs"], n[(n["litho"] == li) & ~n["sip5"]]["ECs"]
        rows.append({"litho": li, "logs": q["id"].nunique(), "voxels": len(q), "q10": q["ec"].quantile(0.1), "median": q["ec"].median(),
                     "med5": a.median(), "med3": b.median(), "min5": a.min(), "min3": b.min(), "below_med5": (q["ec"] < a.median()).mean(),
                     "below_med3": (q["ec"] < b.median()).mean(), "below_min5": (q["ec"] < a.min()).mean(), "below_min3": (q["ec"] < b.min()).mean(),
                     "logs_below_min5": int((q.groupby("id")["ec"].min() < a.min()).sum())})
    return pd.DataFrame(rows).set_index("litho")


def field_sip3(e, u, factor):
    loc = e.drop_duplicates("ecpt_id").reset_index(drop=True)
    rows = []
    for s in u[~u["sip5"] & (u["mid_depth"] > 2)].itertuples():
        d = np.hypot(loc["x_rd"] - s.X_RD_m, loc["y_rd"] - s.Y_RD_m)
        if d.min() > 60:
            continue
        g = e[e["ecpt_id"] == loc.loc[d.idxmin(), "ecpt_id"]]
        q = g.loc[(g["depth_m"] - s.mid_depth).abs() <= 0.25, "ec_sm"]
        if len(q) > 3 and s.litho in LITHOS and s.ECs == s.ECs:
            rows.append({"borehole": s.borehole, "depth": s.mid_depth, "litho": s.litho, "strat": s.strat, "F": s.F, "ECs": s.ECs, "field": q.median() * T25})
    c = pd.DataFrame(rows)
    c["impossible3"], c["impossible_x"] = c["field"] < c["ECs"], c["field"] < factor * c["ECs"]
    return c


def salinity_effect(u, raw, t):
    """Observed / predicted sigma' per step, F from the steps above 3 S/m; constant and salinity-dependent surface conductivity."""
    rows = []
    for s in u[u["litho"].isin(LITHOS) & u["cec"].notna()].itertuples():
        phi = s.phi if s.sip5 else s.phi_mass
        if s.sip5 and s.id in raw:
            w, b = raw[s.id][[0, 2, 3, 4, 5]].T
        elif not s.sip5:
            w, b = t.loc[s.id, ref.W3].to_numpy(float), t.loc[s.id, ref.B3].to_numpy(float)
        else:
            continue
        if np.isnan(w + b).any() or not 0.15 < phi < 0.9 or w.max() < 3:
            continue
        qv = float(s.cec) * por.RHO_G * (1 - phi) / phi / 100                       # meq per cm3 of pore water
        const = geo.B_NA * geo.RHO_G * geo.MEQ * float(s.cec) / phi
        for m, x in [("constant", np.full(len(w), const)), ("rising", 3.83 * (1 - 0.83 * np.exp(-0.5 * w)) * qv)]:
            lnF = np.mean(np.log((w + x) / b)[w > 3])
            for wi, bi, xi in zip(w, b, x):
                rows.append({"id": s.id, "sip5": s.sip5, "litho": s.litho, "model": m, "w": wi, "ratio": bi / (wi + xi) * np.exp(lnF),
                             "ECs_max": 3.83 * qv / np.exp(lnF), "ECs": s.ECs})
    d = pd.DataFrame(rows)
    d["step"] = pd.cut(d["w"], [0, 0.06, 0.3, 0.75, 1.3, 6, 11, 16], labels=["0.03", "0.1", "0.5", "1", "4", "9", "14"]).astype(str)
    return d


def m_table(u):
    q = u[u["strat"].isin(geo.UNITS) & u["litho"].isin(LITHOS) & u["phi_mass"].between(0.05, 0.95)].copy()
    q["m"] = -np.log(q["F"]) / np.log(q["phi_mass"])
    return q.groupby(["litho", "sip5"]).agg(n=("F", "size"), F=("F", "median"), phi=("phi_mass", "median"), m=("m", "median"))


def compute(p=None):
    p = p or por.compute()
    u, raw, t = samples(p)
    e, n_coarse = ecpt()
    factor = p["models"]["ECs"]["ratio"]
    sal = salinity_effect(u, raw, t)
    sm = sal.groupby(["litho", "model", "sip5", "step"])["ratio"].agg(gm).unstack()
    mx = sal[sal["model"].eq("rising")].drop_duplicates("id").groupby(["litho", "sip5"])[["ECs_max", "ECs"]].median()
    return {"raw": raw_bound(u), "polar": polar(u), "clean": CLEAN, "zeeland": field_zeeland(e, u), "zeeland_deep": field_zeeland(e, u, -3.0), "sites": field_sip3(e, u, factor), "factor": factor,
            "salt": sm, "salt_max": mx, "m": m_table(u), "n_coarse": n_coarse}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = compute()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for k, v in r.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(OUT / f"{k}.csv", index=k != "sites")
        print(f"--- {k}\n", v.round(3).to_string() if isinstance(v, pd.DataFrame) and k != "sites" else "" if k == "sites" else v)
    c = r["sites"]
    print(c.groupby("litho")[["impossible3", "impossible_x"]].agg(["size", "sum"]), c["borehole"].nunique(), c["strat"].isin(geo.UNITS).sum())


if __name__ == "__main__":
    main()
