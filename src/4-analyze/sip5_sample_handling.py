"""Can sample handling (salt exchange, swelling and shrinking, filling of the holder) explain the SIP5 values?

1. Upper bound of ECs. In the linear model sigma' = sw / F + ECs, ECs cannot exceed sigma' at the lowest salinity.
2. Pore-water conductivity that the SIP5 samples must have had at every step to give their sigma' with the F and ECs of the
   SIP3 NAWA / NAWO samples of the same lithoclass: sw = F3 (sigma' - ECs3).
3. Time constant of the salt exchange by diffusion for an open sample and for a tight lid with one hole.
4. Swelling clay: sigma' simulated at the SIP5 steps with a porosity that falls with ln(sw), then fitted as the lab data.
5. Samples that stand above the rim or have visible gaps in the photos of Revil (2016), Appendix A (classified by eye), against
   the other samples of their lithoclass.

Output in data/4-output/sip5_handling.
"""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "4-analyze"))
os.chdir(REPO)
por = importlib.import_module("sip5_porosity_lithostrat")
geo, ref, gm = por.geo, por.geo.ref, por.gm

OUT = REPO / "data" / "4-output" / "sip5_handling"
LITHOS = ["k", "kz", "zf", "zm"]
STEPS = ["0.031", "0.53", "1.04", "4.17", "9.78", "14.0"]
PROUD = ["AC", "AE", "AH", "BH", "BN", "BV", "CT", "CW"]     # slightly above the rim
GAPS = ["AI", "AN", "AO", "BB", "CB", "CJ"]                  # gaps or hollows along the edge
D_NACL = 1.5e-9                                              # m2/s, 25 C
HEIGHT, RADIUS = 0.025, 0.035                                # m, holder (Revil et al. 2017, Figure 6)
HOLE_R, LID = 0.0033, 0.001                                  # m, from the photos; lid thickness assumed
DAY = 86400.0


def pore_salinity(u):
    raw = {i: r for i, r in zip(ref.sip5_samples()["id"], ref.sip5_samples()["raw"]) if r is not None}
    rows, bound = [], []
    for li in LITHOS:
        a = u[(u["litho"] == li) & ~u["sip5"] & u["strat"].isin(geo.UNITS)]
        F3, E3 = gm(a["F"]), gm(a["ECs"].dropna())
        s5 = u[(u["litho"] == li) & u["sip5"] & u["id"].isin(raw)]
        pub = s5["ECs"].to_numpy()
        low = np.array([raw[i][0, 1] for i in s5["id"]])
        bound.append({"litho": li, "n": len(s5), "published": np.median(pub), "sigma_low": np.median(low), "above": int((pub > low).sum())})
        q = s5[s5["strat"].isin(geo.UNITS)]
        R = np.array([raw[i] for i in q["id"]])
        need = F3 * (R[:, :, 1] - E3)
        for k, st in enumerate(STEPS):
            rows.append({"litho": li, "step": st, "n": len(q), "F3": F3, "E3": E3, "bath": np.median(R[:, k, 0]), "sigma5": np.median(R[:, k, 1]),
                         "expected": np.median(R[:, k, 0]) / F3 + E3, "needed": np.median(need[:, k]), "q25": np.quantile(need[:, k], 0.25),
                         "q75": np.quantile(need[:, k], 0.75)})
    return pd.DataFrame(rows), pd.DataFrame(bound).set_index("litho")


def exchange_time(F=4.5, phi=0.55):
    """Time constants (days): open top; tight lid with one hole, with and without a mixed water film below the lid."""
    open_top = 4 * HEIGHT**2 / (np.pi**2 * D_NACL / (F * phi))
    store = np.pi * RADIUS**2 * HEIGHT * phi                                 # m3 of pore water
    film = np.pi * HOLE_R**2 * D_NACL / (LID + np.pi * HOLE_R / 2)           # conductance of the hole, access resistance on both sides
    direct = 1 / (1 / (4 * HOLE_R * D_NACL / F) + LID / (np.pi * HOLE_R**2 * D_NACL) + 1 / (4 * HOLE_R * D_NACL))
    return {"open": open_top / DAY, "film": store / film / DAY, "direct": store / direct / DAY}


def swelling(cec=15.0, salt=0.5):
    """Fitted F and ECs of a clay that shrinks from porosity `fresh` (0.031 S/m) to `salt` (14 S/m), against a clay that stays at `salt`.

    Shrinkage space is either filled with bath water in the pore network (porosity falls, volume stays) or a gap that does not conduct."""
    w = np.array([0.031, 0.53, 1.04, 4.17, 9.78, 14.0])
    x = np.log(w / w[0]) / np.log(w[-1] / w[0])
    K = geo.B_NA * geo.RHO_G * geo.MEQ * cec
    out = []
    for fresh in [0.55, 0.60, 0.70]:
        p = fresh + (salt - fresh) * x
        for m in [1.7, 2.0]:
            F0, E0 = salt**-m, K / (salt**-m * salt)
            for gap in [False, True]:
                b = w * p**m + K * p**(m - 1)
                b = b * (1 - fresh) / (1 - p) if gap else b
                for fit in ["lin", "log"]:
                    for steps, i in [("all", slice(None)), ("no_low", slice(2, None))]:
                        F, E = ref.FITS[fit](w[i], b[i])
                        out.append({"fresh": fresh, "m": m, "gap": gap, "fit": fit, "steps": steps, "F_ratio": F / F0, "ECs_ratio": E / E0, "ECs": E,
                                    "low_ratio": b[0] / (w[0] / F0 + E0)})
    return pd.DataFrame(out)


def photos(u):
    u = u[u["sip5"]].copy()
    pre = u["code"].str[:2]
    u["photo"] = np.select([pre.isin(PROUD), pre.isin(GAPS)], ["proud", "gap"], "other")
    for c in ["phi", "F", "ECs"]:
        u[c] = u[c] / u.groupby("litho")[c].transform("median")
    return u.groupby("photo").agg(n=("id", "size"), phi=("phi", "median"), F=("F", "median"), ECs=("ECs", "median"))


def compute(p=None):
    u = (p or por.compute())["samples"]
    need, bound = pore_salinity(u)
    return {"need": need, "bound": bound, "time": exchange_time(), "swelling": swelling(), "photos": photos(u)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = compute()
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for k in ["need", "bound", "swelling", "photos"]:
        r[k].to_csv(OUT / f"{k}.csv", index=k in ("bound", "photos"))
    print(r["need"].round(3).to_string(), "\n", r["bound"].round(3), "\n", r["time"], "\n", r["photos"].round(2))
    print(r["swelling"].groupby("fresh")[["F_ratio", "ECs_ratio", "ECs", "low_ratio"]].agg(["min", "max"]).round(2))


if __name__ == "__main__":
    main()
