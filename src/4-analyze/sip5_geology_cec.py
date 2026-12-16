"""Can geology (the Holocene marine NAWA / NAWO deposits of Zeeland, or their smectite content) explain the high ECs of SIP5?

1. Origin of the SIP3 and SIP5 samples (region, stratigraphy) and distance to the nearest SIP3 NAWA / NAWO borehole.
2. ECs of SIP5 against SIP3 with ever closer geology: lithoclass, marine facies, NAWA + NAWO, and NAWA + NAWO in the
   south-west. A mixed model of ln ECs (lithoclass, unit, region, SIP5; random borehole effect) tests region and data set.
3. Smectite proxies. No XRD exists for either data set. The CEC of the SIP5 samples is in Table 1 of Revil et al.
   (2017); the CEC of the SIP3 samples was measured but is not in the lab table, only in Figure 8 of the Geophysics
   manuscript GEO-2024-0846, which is digitised here per lithology group (no link to individual samples). The normalised
   chargeability Mn, which scales with CEC, is available per sample for both.
4. ECs expected from the measured CEC with the model of Revil: ECs = B rho_g CEC / (F phi), B = 3.1e-9 m2/(V s) (Na+, 25 C;
   GEO-2024-0846 eq. 8, p. 9), rho_g = 2650 kg/m3, and the CEC needed to reach the published SIP5 ECs.

Needs the two PDFs in docs/ (not in git). Output in data/4-output/sip5_geology.
"""
import importlib
import io
import os
import re
import sys
import warnings
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from PIL import Image
from scipy import ndimage
from scipy.spatial.distance import cdist

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "grouping_explorer"))
sys.path.insert(0, str(REPO / "src" / "4-analyze"))
os.chdir(REPO)
import lab  # noqa: E402

ref = importlib.import_module("sip5_refit_sip3_salinities")

OUT = REPO / "data" / "4-output" / "sip5_geology"
PDF_2017 = REPO / "docs" / "Reviletal___2017___Water_Resources_Research.pdf"
PDF_GEO = REPO / "docs" / "GEO-2024-0846_Proof_hi.pdf"
MN = "SIP1_InPhaseCond_Mn_at10K10Hz_S/m"
UNITS = ["NAWA", "NAWO"]
LITHOS = ["k", "kz", "zf", "zm"]
REGIONS = ["south-west", "rivers", "west", "north"]
MEQ = 963.2           # C/kg per meq/100 g
B_NA, RHO_G = 3.1e-9, 2650.0


def region(x, y):
    """south-west: Zeeland, Goeree and west Brabant; west: Holland, Texel and the Gooi; north: Friesland to Drenthe."""
    if y < 430000:
        return "south-west" if x < 90000 else "rivers"
    return "west" if x < 150000 else "north"


def cec_sip5():
    """Table 1 of Revil et al. (2017), read by column position (some cells are empty)."""
    cols = {"type": (215, 250), "F_paper": (250, 290), "ECs_paper": (290, 330), "phi_paper": (330, 370),
            "cec": (436, 470), "ssa": (495, 535), "mn": (540, 590)}
    rows = []
    with fitz.open(PDF_2017) as d:
        for p in (11, 12):
            words = d[p].get_text("words")
            for w in words:
                if not (180 < w[0] < 190 and re.fullmatch(r"[A-D][A-Z]", w[4])) or w[4] == "ID":
                    continue
                line = [v for v in words if abs(v[1] - w[1]) < 3]
                r = {"prefix": w[4]}
                for c, (lo, hi) in cols.items():
                    t = [v[4] for v in line if lo <= v[0] < hi]
                    r[c] = t[0] if len(t) == 1 else None
                rows.append(r)
    t = pd.DataFrame(rows)
    num = [c for c in cols if c != "type"]
    t[num] = t[num].apply(pd.to_numeric, errors="coerce")
    assert len(t) == 72 and t["prefix"].is_unique
    return t


def cec_sip3_figure():
    """CEC of the SIP3 samples digitised from Figure 8 of GEO-2024-0846 (page 45 of the PDF).

    Touching symbols are counted by their area. Accurate to a few per cent on the axis; counts are approximate."""
    with fitz.open(PDF_GEO) as d:
        a = np.array(Image.open(io.BytesIO(d.extract_image(d[44].get_images()[0][0])["image"])).convert("RGB")).astype(int)
    assert a.shape[:2] == (1052, 926)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red, blue = (r > 200) & (g < 60) & (b < 60), (r < 60) & (g < 60) & (b > 170)
    orange = (r > 200) & (g > 80) & (g < 150) & (b < 110)
    yy, xx = np.mgrid[:1052, :926]
    top = (yy > 135) & (yy < 500) & (xx > 70) & (xx < 547) & ~((yy > 390) & (xx > 385))
    bot = (yy > 570) & (yy < 990) & (xx > 70) & (xx < 549) & ~((yy > 925) & (xx < 280)) & ~(
        (yy > 585) & (yy < 618) & (xx > 265) & (xx < 375))
    out = []
    for group, m, log0, decades in [("fine sand", red & top, -1, 3), ("coarse sand", blue & top, -1, 3),
                                    ("clay-rich", red & bot, 0, np.log10(200)), ("clay-rich", orange & bot, 0, np.log10(200)),
                                    ("organic-rich", blue & bot, 0, np.log10(200))]:
        lbl, k = ndimage.label(m, np.ones((3, 3)))
        size = ndimage.sum(m, lbl, range(1, k + 1))
        cx = np.array(ndimage.center_of_mass(m, lbl, range(1, k + 1)))[:, 1]
        ok = size >= 10
        one = np.median(size[ok])
        for s, x in zip(size[ok], cx[ok]):
            out += [(group, 10 ** (log0 + (x - 68.5) / 480 * decades))] * max(1, round(s / one))
    return pd.DataFrame(out, columns=["group", "cec"])


def sample_table():
    u = lab.used(lab.samples()).copy()
    t = lab.load_lab().set_index("id")
    u["region"] = [region(x, y) for x, y in zip(u["X_RD_m"], u["Y_RD_m"])]
    u.loc[u["sip5"], "region"] = "south-west"
    u["mn"] = t.loc[u["id"], MN].to_numpy(float)
    u["lnE"], u["lnF"] = np.log(u["ECs"]), np.log(u["F"])
    # sigma' of the SIP3 step closest to 1 S/m (0.7-1.2 S/m)
    w, b = t.loc[u["id"], ref.W3].to_numpy(float), t.loc[u["id"], ref.B3].to_numpy(float)
    near = np.where((w > 0.7) & (w < 1.2), b, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        u["b1"] = np.nanmean(near, axis=1)
    s5 = ref.sip5_samples()
    b5 = {i: r[2, 1] for i, r in zip(s5["id"], s5["raw"]) if r is not None}
    u["b1"] = u["id"].map(b5).fillna(u["b1"])

    c = s5[["id", "code", "raw"]].copy()
    c["prefix"] = c["code"].str[:2]
    x = pd.read_excel(ref.FN_2017, "data")[["Code Revil", "Porosity (-)"]]
    c = c.merge(x, left_on="code", right_on="Code Revil", how="left").merge(cec_sip5(), on="prefix", how="left")
    c = c.rename(columns={"Porosity (-)": "phi", "mn": "mn_paper"})
    c["ECs_refit"] = [ref.fit_log(r[2:, 0], r[2:, 1])[1] if r is not None else np.nan for r in c["raw"]]
    return u.merge(c[["id", "code", "phi", "cec", "ssa", "mn_paper", "ECs_refit"]], on="id", how="left")


def compute():
    u = sample_table()
    gm = ref.gm
    s3, s5 = u[~u["sip5"]], u[u["sip5"]]
    bh = u.groupby("borehole").agg(x=("X_RD_m", "first"), y=("Y_RD_m", "first"), sip5=("sip5", "first"),
                                   region=("region", "first"), place=("place", "first"), n=("id", "size"),
                                   n_naw=("strat", lambda s: int(s.isin(UNITS).sum()))).reset_index()
    origin = s3.groupby("region").agg(boreholes=("borehole", "nunique"), n=("id", "size"), max_depth=("depth", "max"),
                                      n_marine=("facies", lambda f: int((f == "marien").sum())),
                                      n_naw=("strat", lambda s: int(s.isin(UNITS).sum()))).reindex(REGIONS)
    b5, b3 = bh[bh["sip5"]], bh[~bh["sip5"] & (bh["n_naw"] > 0)]
    near = cdist(b5[["x", "y"]], b3[["x", "y"]]).min(axis=1)

    # 2. matched comparison
    steps = {"lithoclass": lambda d: d, "marine": lambda d: d[d["facies"] == "marien"],
             "NAWA + NAWO": lambda d: d[d["strat"].isin(UNITS)],
             "NAWA + NAWO, south-west": lambda d: d[d["strat"].isin(UNITS) & (d["region"] == "south-west")]}
    rows = []
    for li in LITHOS:
        for name, f in steps.items():
            a, b = f(s5[s5["litho"] == li]), f(s3[s3["litho"] == li])
            e5, e3 = a["ECs"].dropna(), b["ECs"].dropna()
            rows.append({"litho": li, "match": name, "n5": len(e5), "n3": len(e3), "E5": gm(e5), "E3": gm(e3),
                         "ratio": gm(e5) / gm(e3), "E3_max": e3.max(), "E5_min": e5.min(), "F5": gm(a["F"]), "F3": gm(b["F"]),
                         "b1_5": a["b1"].median(), "b1_3": b["b1"].median(), "n3_b1": int(b["b1"].notna().sum())})
    matched = pd.DataFrame(rows)

    naw = u[u["strat"].isin(UNITS) & u["litho"].isin(LITHOS)].copy()
    naw["set5"] = naw["sip5"].astype(int)
    naw["elsewhere"] = (naw["region"] != "south-west").astype(int)
    naw["nawo"] = (naw["strat"] == "NAWO").astype(int)
    naw["lnMn"] = np.log(naw["mn"].where(naw["mn"] > 0))
    models = {}
    for y, form, d in [("ECs", "lnE ~ C(litho) + nawo + elsewhere + set5", naw), ("F", "lnF ~ C(litho) + nawo + elsewhere + set5", naw),
                       ("Mn", "lnMn ~ C(litho) + nawo + elsewhere", naw[~naw["sip5"]])]:
        d = d.dropna(subset=[form.split(" ~")[0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm(form, d, groups=d["borehole"]).fit(reml=True)
        ci = m.conf_int()
        for v in ["nawo", "elsewhere", "set5"]:
            if v in m.params:
                models[(y, v)] = (np.exp(m.params[v]), np.exp(ci.loc[v, 0]), np.exp(ci.loc[v, 1]), m.pvalues[v])
        models[(y, "n")] = len(d)
    models = {f"{a}:{b}": v for (a, b), v in models.items()}
    regional = naw.assign(source=np.where(naw["sip5"], "SIP5 Walcheren", "SIP3 " + naw["region"]))
    reg_tab = regional.groupby(["litho", "source"]).agg(
        n=("id", "size"), boreholes=("borehole", "nunique"), F=("F", gm), ECs=("ECs", lambda v: gm(v.dropna())),
        ECs_min=("ECs", "min"), ECs_max=("ECs", "max"), Mn=("mn", lambda v: gm(v.dropna()) if v.notna().any() else np.nan)).reset_index()

    # 3 / 4. CEC
    c = s5.dropna(subset=["cec", "phi"]).copy()
    c = c[c["litho"] != "v"]
    tort = c["F"] * c["phi"]
    c["ECs_cec"] = B_NA * RHO_G * c["cec"] * MEQ / tort
    c["cec_needed"] = c["ECs"] * tort / (B_NA * RHO_G * MEQ)
    c["group"] = c["litho"].map({"k": "clay-rich", "kz": "clay-rich"}).fillna("sand")
    ok = c["cec"] < 40
    corr = {"spearman": c["cec"].corr(c["ECs"], method="spearman"), "cec_range": (c.loc[ok, "cec"].min(), c.loc[ok, "cec"].max()),
            "slope": np.polyfit(np.log(c.loc[ok, "cec"] / tort[ok]), np.log(c.loc[ok, "ECs"]), 1)[0]}
    return {"samples": u, "boreholes": bh, "origin": origin, "nearest_naw_m": near, "matched": matched, "models": models,
            "regional": reg_tab, "naw": regional, "cec5": c, "cec3": cec_sip3_figure(), "corr": corr}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = compute()
    for k in ["origin", "matched", "regional", "cec5", "cec3", "boreholes"]:
        r[k].to_csv(OUT / f"{k}.csv", index=(k == "origin"))
    pd.DataFrame([(k, *v) for k, v in r["models"].items() if isinstance(v, tuple)],
                 columns=["effect", "ratio", "lo95", "hi95", "p"]).to_csv(OUT / "mixed_model.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for k in ["origin", "matched", "regional"]:
        print(r[k].round(4).to_string(), "\n")
    for k, v in r["models"].items():
        print(k, np.round(v, 4))
    print("nearest SIP3 NAWA/NAWO borehole (km):", np.round(r["nearest_naw_m"] / 1000, 1), r["corr"])
    c = r["cec5"]
    print(c.groupby("litho")[["cec", "ssa", "F", "phi", "ECs", "ECs_refit", "ECs_cec", "cec_needed", "mn_paper"]].median().round(4))
    print(c.groupby("group")["cec"].describe().round(1), "\n", r["cec3"].groupby("group")["cec"].describe().round(1))


if __name__ == "__main__":
    main()
