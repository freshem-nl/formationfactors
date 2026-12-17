"""Porosity, F and ECs of SIP5 against SIP3 per lithostratigraphic unit (follow-up on the analysis of Romee, December 2026).

Uses the full measurement table (tbl05), which has the porosity, CEC and sample masses of the SIP3 samples.

1. Porosity methods. SIP3: water mass (wet - dry) / 83.1 cm3. SIP5: saturated mass / volume with a grain density of
   2650 kg/m3 (Revil 2016, section 3.2). The SIP3 dry masses are too high for the grain volume (1 - phi) V; in sand the
   excess is constant, so it is taken as the mass of the holder. With that tare the SIP5 method can be applied to SIP3.
2. Physical check F phi >= 1 (cementation exponent m >= 1).
3. SIP5 / SIP3 per unit-lithoclass against the in-situ / disturbed twins.
4. Mixed models of ln phi, F, ECs and F ECs (unit-lithoclass, SIP5; random borehole), and of ln ECs with CEC and F.

F ECs is the pore-water conductivity with the same effect as the surface conductivity (sigma' = (sw + F ECs) / F). An error
in the cell constant or in the filling of the holder scales sigma' at every salinity and therefore cancels in F ECs.

Output in data/4-output/sip5_porosity.
"""
import importlib
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "grouping_explorer"))
sys.path.insert(0, str(REPO / "src" / "4-analyze"))
os.chdir(REPO)
import lab  # noqa: E402

geo = importlib.import_module("sip5_geology_cec")
gm = geo.ref.gm

OUT = REPO / "data" / "4-output" / "sip5_porosity"
FN_FULL = REPO / "data" / "3-input" / "lab_results" / "20260126_tbl05_Measurementdata_Full.xlsx"
V_SIP3 = 83.0951      # cm3, (wet - dry) / phi is the same for every sample
RHO_G = 2.65          # g/cm3
F3, E3 = "SIP3_FormationFactor_F_3W_unitless", "SIP3_SurfCond_Sigmas_3W_S/m"
F5, E5 = "SIP5_FormationFactor_F5_unitless", "SIP5_SurfCond_Sigmas_S/m"
KEY = ["Boornummer", "SampleTop_m", "Sample_Nr", "Type_name"]
SAND = ["zf", "zm", "zg"]


def full_table():
    t = pd.read_excel(FN_FULL, keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    t = t.rename(columns={"Porosity_phi_unitless": "phi", "CementationExponent_m_unitless": "m_lab", "SampleMass_dry_g": "dry",
                          "SampleMass_wet_g": "wet", "CationExchangeCapacity_CEC_meq/100g": "cec_tab",
                          "InferredDensity_rho_kg/m3": "rho_inf", "StratLithoklasse": "unit"})
    t["litho"] = t["LITHOKLASSE_CD"].fillna(t["unit"].str.split("-").str[-1])
    t["sip5"] = t[F5].notna()
    t["F"] = t[F3].fillna(t[F5])
    t["ECs_raw"] = t[E3].fillna(t[E5])
    t["ECs"] = t["ECs_raw"].where(t["ECs_raw"] > lab.ECS_FLOOR)
    t["insitu"] = t["Type_name"].str.contains("inSitu")
    t = t.drop_duplicates(KEY).reset_index(drop=True)  # 7 samples of B48E1945/46 are listed twice
    v = ((t["wet"] - t["dry"]) / t["phi"]).dropna()
    assert (v - V_SIP3).abs().max() < 0.01
    return t


def twins(d, cols):
    """ln(in situ / disturbed) of the pairs (same borehole and sample number)."""
    d = d.assign(key=d["Boornummer"] + "_" + d["Sample_Nr"].str[2:])
    p = d[d["insitu"]].merge(d[~d["insitu"]], on="key", suffixes=("_i", "_d"))
    out = pd.DataFrame({"key": p["key"], "borehole": p["Boornummer_i"],
                        "unit": p["unit_i" if "unit_i" in p else "StratLithoklasse_i"]})
    for c in cols:
        out[c] = np.log(p[f"{c}_i"] / p[f"{c}_d"])
    return out


def compute():
    t = full_table()
    s3 = t[~t["sip5"] & t["dry"].notna()].copy()
    # 1. tare of the holder from the sand samples, then the SIP5 method on the SIP3 masses
    s3["tare"] = s3["dry"] - RHO_G * V_SIP3 * (1 - s3["phi"])
    sand = s3[s3["litho"].isin(SAND)].dropna(subset=["phi"])
    tare = sand["tare"].median()
    s3["rho_grain_app"] = s3["dry"] / (V_SIP3 * (1 - s3["phi"]))
    tare_q = sand["tare"].quantile([0.25, 0.75]).tolist()
    for c, w in [("phi_mass", tare), ("phi_mass_lo", tare_q[0]), ("phi_mass_hi", tare_q[1])]:
        t[c] = ((RHO_G - (t["wet"] - w) / V_SIP3) / (RHO_G - 1)).where(~t["sip5"], t["phi"])
    # part of the holder volume that is grains or water
    t["fill"] = ((t["dry"] - tare) / RHO_G + t["wet"] - t["dry"]) / V_SIP3

    # 2. physical limit
    t["Fphi"] = t["F"] * t["phi"]
    t["Fphi_mass"] = t["F"] * t["phi_mass"]
    t["m"] = np.log(t["F"]) / -np.log(t["phi"])
    lim = t[t["F"].notna()].groupby(["litho", "sip5"]).agg(
        n=("Fphi", "count"), below=("Fphi", lambda v: int((v < 1).sum())), below_mass=("Fphi_mass", lambda v: int((v < 1).sum())),
        phi=("phi", "median"), fill=("fill", "median"), phi_mass=("phi_mass", "median"), F=("F", gm), m=("m", "median")).reset_index()

    # 3. samples of the look-up tables with the porosity joined
    u = geo.sample_table()
    l = lab.load_lab().set_index("id")
    k = l.loc[u["id"], KEY].reset_index(drop=True)
    cols = ["phi", "phi_mass", "phi_mass_lo", "phi_mass_hi", "fill", "Fphi", "cec_tab", "rho_inf"]
    x = k.merge(t[KEY + cols], on=KEY, how="left", validate="1:1")
    u = u.reset_index(drop=True).drop(columns="phi")
    u[cols] = x[cols]
    u["cec"] = u["cec"].fillna(u["cec_tab"])
    u["unit"] = u["strat"].astype(str) + "-" + u["litho"].astype(str)
    u["FE"] = u["F"] * u["ECs"]
    u["set5"] = u["sip5"].astype(int)

    both = u.groupby("unit")["sip5"].agg(["min", "max"])
    units = both.index[~both["min"].astype(bool) & both["max"].astype(bool)]
    tab = lab.load_lab()
    tab["insitu"] = tab["Type_name"].str.contains("inSitu")
    tab["F"], tab["ECs"] = tab[F3], tab[E3].where(tab[E3] > lab.ECS_FLOOR)
    tab["FE"] = tab["F"] * tab["ECs"]
    tw = twins(tab, ["F", "ECs", "FE"])
    tw_phi = twins(t[~t["sip5"]], ["phi"])
    band = {}
    for c, s in [("phi", tw_phi["phi"]), ("F", tw["F"]), ("ECs", tw["ECs"]), ("FE", tw["FE"])]:
        s = s.dropna()
        band[c] = {"n": len(s), "ratio": np.exp(s.mean()), "lo": np.exp(s.mean() - 1.96 * s.std()),
                   "hi": np.exp(s.mean() + 1.96 * s.std()), "median": np.exp(s.median())}
    rows = []
    for un in units:
        a, b = u[(u["unit"] == un) & u["sip5"]], u[(u["unit"] == un) & ~u["sip5"]]
        r = {"unit": un, "n5": len(a), "n3": len(b), "bh5": a["borehole"].nunique(), "bh3": b["borehole"].nunique()}
        for c in ["phi", "phi_mass", "F", "ECs", "FE", "cec"]:
            p, q = a[c].dropna(), b[c].dropna()
            r |= {f"{c}5": gm(p) if len(p) else np.nan, f"{c}3": gm(q) if len(q) else np.nan, f"{c}_n5": len(p), f"{c}_n3": len(q),
                  f"{c}_med5": p.median(), f"{c}_med3": q.median()}
            r[f"{c}_ratio"] = r[f"{c}5"] / r[f"{c}3"]
        rows.append(r)
    per_unit = pd.DataFrame(rows).sort_values("n5", ascending=False, kind="stable")
    counts = {c: {"units": len(per_unit), "median_higher": int((per_unit[f"{c}_med5"] > per_unit[f"{c}_med3"]).sum()),
                  "above_band": int((per_unit[f"{c}_ratio"] > band[c]["hi"]).sum()),
                  "inside": per_unit.loc[per_unit[f"{c}_ratio"] <= band[c]["hi"], "unit"].tolist()} for c in band}

    # 4. mixed models over the shared units
    d = u[u["unit"].isin(units)].copy()
    d["lncec"] = np.log(d["cec"])
    for c in ["phi", "phi_mass", "phi_mass_lo", "phi_mass_hi", "F", "ECs", "FE", "cec"]:
        d[f"ln_{c}"] = np.log(d[c])
    models = {}
    mineral = d[d["litho"] != "v"]
    clay, sandy = d[d["litho"].isin(["k", "kz"])], d[d["litho"].isin(SAND)]
    for name, form, q in [(f"{c} {n}", f"ln_{c} ~ C(unit) + set5", q) for c in ["phi", "phi_mass", "phi_mass_lo", "phi_mass_hi", "F", "ECs", "FE"]
                          for n, q in [("clay", clay), ("sand", sandy)]] + [
                          ("phi", "ln_phi ~ C(unit) + set5", d), ("phi_mass", "ln_phi_mass ~ C(unit) + set5", d),
                          ("F", "ln_F ~ C(unit) + set5", d), ("ECs", "ln_ECs ~ C(unit) + set5", d), ("FE", "ln_FE ~ C(unit) + set5", d),
                          ("cec", "ln_cec ~ C(unit) + set5", mineral),
                          ("ECs|F,CEC", "ln_ECs ~ ln_F + lncec + set5", mineral),
                          ("ECs|CEC/F", "ln_ECs ~ I(lncec - ln_F) + set5", mineral)]:
        y = form.split(" ~")[0]
        need = [y] + (["lncec", "ln_F"] if "lncec" in form else [])
        q = q.replace([np.inf, -np.inf], np.nan).dropna(subset=need)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm(form, q, groups=q["borehole"]).fit(reml=True)
        ci = m.conf_int().loc["set5"]
        models[name] = {"ratio": np.exp(m.params["set5"]), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]), "n": len(q), "n5": int(q["set5"].sum()),
                        "params": {k: round(float(v), 2) for k, v in m.params.items() if "unit" not in k}}
    c3 = u[~u["sip5"] & (u["litho"] != "v")].dropna(subset=["cec", "phi"]).copy()
    c3["ECs_cec"] = geo.B_NA * geo.RHO_G * c3["cec"] * geo.MEQ / (c3["F"] * c3["phi"])
    c3["ECs_cec_mass"] = geo.B_NA * geo.RHO_G * c3["cec"] * geo.MEQ / (c3["F"] * c3["phi_mass"])
    c3["rat"], c3["rat_mass"] = c3["ECs"] / c3["ECs_cec"], c3["ECs"] / c3["ECs_cec_mass"]
    c3["naw"] = c3["strat"].isin(geo.UNITS)
    return {"full": t, "masses": s3, "tare": tare, "tare_iqr": tare_q, "limit": lim, "samples": u,
            "units": per_unit, "twins": tw, "twins_phi": tw_phi, "band": band, "counts": counts, "models": models, "cec3": c3}


def romee(r):
    """The numbers of Romee (arithmetic means, floor values included)."""
    t = r["full"]
    for un in ["NAWO-k", "NAWA-kz", "BX-zm"]:
        q = t[t["unit"] == un]
        g = q.assign(set=np.where(q["sip5"], "SIP5", np.where(q["insitu"], "SIP3 in situ", "SIP3 disturbed")))
        print(un, "\n", g.groupby("set").agg(n=("F", "count"), bh=("Boornummer", "nunique"), phi=("phi", "mean"), F=("F", "mean"),
                                             ECs=("ECs_raw", "mean"), ECs_gm=("ECs", gm)).round(3))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = compute()
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
    for k in ["units", "limit"]:
        r[k].to_csv(OUT / f"{k}.csv", index=False)
    pd.DataFrame(r["models"]).T.to_csv(OUT / "mixed_model.csv")
    pd.DataFrame(r["band"]).T.to_csv(OUT / "twin_band.csv")
    romee(r)
    print("tare", r["tare"], r["tare_iqr"], r["masses"].groupby("litho")[["tare", "rho_grain_app"]].median())
    print(r["limit"].round(3).to_string())
    u = r["units"]
    print(u[["unit", "n5", "n3", "bh5", "bh3", "phi5", "phi3", "phi_mass3", "F5", "F3", "F_ratio", "ECs5", "ECs3", "ECs_n3", "ECs_ratio", "FE5",
             "FE3", "FE_ratio", "cec5", "cec3", "cec_n5", "cec_n3"]].round(3).to_string())
    print(u[["unit"] + [f"{c}_med{i}" for c in ["phi", "F", "ECs"] for i in (5, 3)]].round(3).to_string())
    print(pd.DataFrame(r["band"]).T.round(3))
    for k, v in r["models"].items():
        print(k, {a: (round(b, 2) if not isinstance(b, dict) else b) for a, b in v.items()})
    for k, v in r["counts"].items():
        print(k, v)
    q = r["samples"][(r["samples"]["unit"] == "NAWO-k") & ~r["samples"]["sip5"]]
    print(q[["borehole", "place", "depth", "phi", "phi_mass", "fill", "Fphi", "F", "ECs", "cec", "rho_inf"]].round(3).to_string())
    print(r["full"][r["full"]["insitu"] & (r["full"]["unit"] == "NAWA-kz")][["Boornummer", "Plaats"]])
    c = r["cec3"]
    print(c.groupby(["naw", "litho"])[["cec", "ECs", "ECs_cec", "rat", "ECs_cec_mass", "rat_mass"]].median().round(3), c.groupby("naw").size())


if __name__ == "__main__":
    main()
