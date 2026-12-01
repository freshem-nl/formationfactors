"""Precompute the grouping-independent part of the hem2chloride Monte Carlo chain for the test set.

The test set is that of chloride_uncertainties/src/4-analyze/compare_lut_versions.py: per FRESHEM-NL area one
production block (N-B2, NH-B2, Z-C3), 16 flight lines, and the validation measurements linked to a HEM layer.
For each set of HEM layers ("lines" or "val") and each model (GeoTOP, REGIS) a frame holds

    W        sparse (layers x cells) thickness fractions of the scaled mixing model (TreeInterpolation)
    unit     index of the cell's unit in the frame's unit list (unit_nr per model)
    litho    sampled lithoclass per cell and realisation (int8, -1: no class), as hem2chloride.sample_litho
    ecb25    bulk EC25 [mS/cm] per layer and realisation (sampled HEM resistivity, log_normal_discrete)

None of this depends on the FF / ECs look-up table, so a new grouping only changes (mu, sigma) per
(unit, lithoclass) key; engine.py then needs one gather, one exp and one sparse product per realisation.
The standard-normal draws for F and ECs are generated in engine.py from a fixed seed per (frame, model,
realisation): every grouping is evaluated with the same random numbers (common random numbers), so differences
between groupings come from the groupings only.

Run once (about 2-5 min per area, needs the caches of compare_cl_relations.py / compare_lut_versions.py):
    python src/grouping_explorer/frames.py [--n-mc 200] [--areas N NH Z]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

import paths  # noqa: E402

ROOT = paths.REPO
CU_ROOT = Path(os.environ.get("CHLORIDE_UNCERTAINTIES_ROOT", ROOT.parent / "chloride_uncertainties"))
FRAME_DIR = paths.FRAME_DIR
AREAS = {"north": "N", "noord-holland": "NH", "south": "Z"}
GEOM = ["x", "y", "top", "bottom"]
N_MC = 200
SEED = 20261201


def load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def chain_modules():
    """compare_lut_versions (clv), compare_cl_relations (ccr) and hem2chloride (h2c) of chloride_uncertainties."""
    clv = load_module("compare_lut_versions", CU_ROOT / "src/4-analyze/compare_lut_versions.py")
    return clv, clv.ccr, clv.h2c


def frame_file(ab: str, key: str) -> Path | None:
    """The frame of an area and key (any number of realisations), or None."""
    hits = sorted(FRAME_DIR.glob(f"{ab}_{key}_nmc*.npz"))
    return hits[-1] if hits else None


def write_relations() -> Path:
    """EC25-Cl relations of the areas (hem2chloride.EC_CL_RELATIONS + EC_SIGMA_RANGE) next to the frames, so
    the explorer does not need hem2chloride at run time."""
    import json
    h2c = chain_modules()[2]
    rel = {a: {k: (list(v) if isinstance(v, tuple) else v) for k, v in h2c.EC_CL_RELATIONS[a].items()}
           for a in AREAS}
    out = {"relations": rel, "sigma_range": list(h2c.EC_SIGMA_RANGE),
           "source": "chloride_uncertainties/src/3-model/hem2chloride.py (EC_CL_RELATIONS, EC_SIGMA_RANGE)"}
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    paths.CL_RELATIONS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return paths.CL_RELATIONS


def overlap_matrix(h2c, cells: pd.DataFrame, pts: pd.DataFrame) -> sp.csr_matrix:
    """Thickness fractions (layers x cells) of TreeInterpolation.interpolate_ecw_scaled (uncached branch)."""
    ti = h2c.TreeInterpolation(cells, GEOM)
    d = ti._get_points(pts, GEOM)
    p3 = ti._shift_xy_to_nearest(d["3d_c"])
    idx = ti._intersect_top_bot(p3, d["dz"] / 2.0)
    idx = ti._filter_xy(p3, idx)
    idx, frac = ti._clip_z(pts, idx)
    ok = (idx >= 0) & np.isfinite(frac) & (frac > 0)
    rows = np.broadcast_to(np.arange(len(pts))[:, None], idx.shape)[ok]
    return sp.csr_matrix((frac[ok].astype(np.float32), (rows, idx[ok])), shape=(len(pts), len(cells)))


def sample_litho(kans: np.ndarray, n_mc: int, rng: np.random.Generator) -> np.ndarray:
    """Lithoclass draws (cells x n_mc, int8) from the class probabilities [%] (hem2chloride.sample_litho:
    sums of 100% and accepted overshoots normalised, any unused probability -> class -1)."""
    p = np.nan_to_num(kans.astype(np.float64) / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
    s = p.sum(1, keepdims=True)
    p = np.where(s >= 1.0, p / np.maximum(s, 1e-12) * (1 - 1e-7), p)
    cum = np.cumsum(p, axis=1)
    out = np.empty((len(p), n_mc), dtype=np.int8)
    for j in range(n_mc):
        u = rng.random(len(p))[:, None]
        k = (u >= cum).sum(1)  # 0..9; 9 = remainder
        out[:, j] = np.where(k < 9, k + 1, -1)
    return out


def build(area: str, key: str, n_mc: int = N_MC) -> Path:
    clv, ccr, h2c = chain_modules()
    ab = AREAS[area]
    t0 = time()
    pts = clv.points(area, key).reset_index(drop=True)
    g, r = clv.models(area, key, pts)
    np.random.seed(SEED)  # log_normal_discrete uses the global generator
    rho = np.empty((len(pts), n_mc), dtype=np.float32)
    for j in range(n_mc):
        rho[:, j] = h2c.log_normal_discrete(pts["sharp_rho_mean"].to_numpy(), pts["sharp_rho_std"].to_numpy(),
                                            ccr.RHO_CLASSES, ccr.RHO_CLASSES_BNDS)
    ecb25 = h2c.ec_to_ec25(10.0 / rho.astype(np.float64), T=11).astype(np.float32)
    out = {"ecb25": ecb25, "n_mc": np.int32(n_mc)}
    rng = np.random.default_rng([SEED, list(AREAS).index(area), 0 if key == "lines" else 1])
    for name, cells in (("g", g), ("r", r)):
        W = overlap_matrix(h2c, cells, pts)
        used = np.unique(W.indices)
        W = W[:, used].tocsr()
        c = cells.iloc[used]
        units, uidx = np.unique(c["unit_nr"].to_numpy().astype(np.int64), return_inverse=True)
        out[f"{name}_W_data"], out[f"{name}_W_indices"], out[f"{name}_W_indptr"] = W.data, W.indices, W.indptr
        out[f"{name}_W_shape"] = np.array(W.shape)
        out[f"{name}_units"] = units
        out[f"{name}_unit"] = uidx.astype(np.int32)
        out[f"{name}_litho"] = sample_litho(c[[f"kans_{i}" for i in range(1, 10)]].to_numpy(), n_mc, rng)
        print(f"  {ab} {key} {name}: {W.shape[0]} layers, {W.shape[1]} cells, {W.nnz} overlaps, "
              f"{len(units)} units ({time() - t0:.0f} s)", flush=True)
    keep = [c for c in ("index", "layer", "x", "y", "top", "bottom", "line_no", "sharp_rho_mean", "cl_meas",
                        "z_meas", "locationcode", "datetime") if c in pts]
    meta = pts[keep].copy()
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    fn = FRAME_DIR / f"{ab}_{key}_nmc{n_mc}.npz"
    np.savez(fn, **out)
    meta.to_parquet(FRAME_DIR / f"{ab}_{key}_meta.parquet")
    print(f"  saved {fn.name} ({time() - t0:.0f} s)", flush=True)
    return fn


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-mc", type=int, default=N_MC)
    p.add_argument("--areas", nargs="+", default=list(AREAS.values()), choices=list(AREAS.values()))
    p.add_argument("--keys", nargs="+", default=["lines", "val"], choices=["lines", "val"])
    a = p.parse_args()
    write_relations()
    for area, ab in AREAS.items():
        if ab in a.areas:
            for k in a.keys:
                build(area, k, a.n_mc)
