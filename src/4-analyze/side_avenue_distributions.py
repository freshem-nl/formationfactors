"""Distributions of F and ECs for the classes without (enough) lab measurements: shells, gravel and Boom Clay.

Shells and gravel (method of mc_propagation_shellsgravel.py): F = phi^-m, with the cementation exponent m
fitted (lognormal) to the measured sand samples and a lognormal porosity whose median and spread follow from
the literature porosity range (range of n draws -> sigma). The F draws are fitted with a lognormal.

Boom Clay (boomseklei.py, with the z-rounding fix): F from the HEM resistivity of the REGIS NMRUBOk1 voxels
of the Monte Carlo run of Zeeland Zuid C3, assuming the pore water of the measured Boom Clay
(Cl 16 g/l, EC25 via Cl = 0.36 EC25 - 0.45) and a lognormal ECs prior with 5-95 % range 0.01-0.05 S/m.

The ECs of shells and gravel is not derived here: look_up_table_monte_carlo.py (v5) uses the generic zg ECs.

Output: data/4-output/ff_ecs_uncertainty[_RUN_TAG]/side_avenues/side_avenue_distributions.json
Run from the repository root:  python src/4-analyze/side_avenue_distributions.py
Settings: FRESHEM_LAB_FULL (tbl05 file, for m), FRESHEM_BOOM_MC (folder of the Zeeland Monte Carlo run),
FRESHEM_RUN_TAG.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/5-visualize"))
from ff_ecs_groups import ECS_COL, FF_COL, LITHO  # noqa: E402

RUN_TAG = os.environ.get("FRESHEM_RUN_TAG", "")
OUT_ROOT = ROOT / ("data/4-output/ff_ecs_uncertainty" + (f"_{RUN_TAG}" if RUN_TAG else ""))
FN_OUT = OUT_ROOT / "side_avenues" / "side_avenue_distributions.json"
FN_LAB_FULL = Path(os.environ.get("FRESHEM_LAB_FULL",
                                  ROOT / "data/3-input/lab_results/20260126_tbl05_Measurementdata_Full.xlsx"))
BOOM_MC = Path(os.environ.get(
    "FRESHEM_BOOM_MC",
    "C:/Users/delsman/Nextcloud/FreshEM (Projectfolder)/Team4-Chloride/Results_Monte_Carlo/ZLZ-C3_28-08-26"))
BOOM_CACHE = ROOT / "data/4-output/boomseklei/rubo_regis_xy.parquet"
SEED = 20261127

# literature porosity ranges (min, max) and the number of values they span
POROSITY = {"shells": ((0.36, 0.502), 14), "gravel": ((0.245, 0.346), 16)}
BOOM_ECS_RANGE = (0.01, 0.05)  # S/m, 5-95 % of the ECs prior of Boom Clay
BOOM_CL = 16.0  # g/l, pore water of the measured Boom Clay
FACT = 1.39  # EC25 / EC at 11 degC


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
    for lit, ((lo, hi), nn) in POROSITY.items():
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
    ecw11 = (BOOM_CL + .45) / .36 / FACT
    p50c = 10 / r.median()
    zl, zu = st.norm.ppf(.05), st.norm.ppf(.95)
    lo, hi = BOOM_ECS_RANGE
    sig = (np.log(hi) - np.log(lo)) / (zu - zl)
    mu = np.log(lo) - zl * sig
    rd = st.lognorm(*st.lognorm.fit(r))
    Fd = ecw11 / (10 / rd.rvs(N, random_state=rng)
                  - 10 * st.lognorm(s=sig, scale=np.exp(mu)).rvs(N, random_state=rng) / FACT)
    keep = (Fd > 0) & (Fd < 50)
    Fd = Fd[keep]
    fs, _, fsc = st.lognorm.fit(Fd, floc=0)
    return {"n_voxels": int(len(r)), "rho_median": float(r.median()), "ecw11": float(ecw11),
            "F_app": float(ecw11 / p50c), "F_int": float(ecw11 / (p50c - 10 * 0.025 / FACT)),
            "ECs_mu_ln": float(mu), "ECs_sigma_ln": float(sig), "keep": float(keep.mean()),
            "F_median": float(np.median(Fd)), "F_p5": float(np.percentile(Fd, 5)),
            "F_p95": float(np.percentile(Fd, 95)), "F_mu_ln": float(np.log(fsc)), "F_sigma_ln": float(fs)}


def compute(fn=FN_OUT):
    rng = np.random.default_rng(SEED)
    out = side_shells_gravel(rng)
    out["boom"] = side_boom_clay(rng)
    out["settings"] = {"seed": SEED, "lab_full": FN_LAB_FULL.name, "boom_mc": BOOM_MC.name,
                       "porosity": POROSITY, "boom_ecs_range": BOOM_ECS_RANGE, "boom_cl_g_l": BOOM_CL}
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.write_text(json.dumps(out, indent=2))
    return out


def load(recompute=False, fn=FN_OUT):
    if fn.exists() and not recompute:
        return json.loads(fn.read_text())
    return compute(fn)


if __name__ == "__main__":
    os.chdir(ROOT)
    res = compute()
    print(json.dumps({k: {kk: v[kk] for kk in ("F_median", "F_mu_ln", "F_sigma_ln") if kk in v}
                      for k, v in res.items() if k != "settings"}, indent=1))
    print("written", FN_OUT)
