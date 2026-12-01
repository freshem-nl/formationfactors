"""Fast re-evaluation of the hem2chloride Monte Carlo chain on the precomputed frames (frames.py).

For a look-up table (GeoTOP and REGIS rows: unit_nr, lithoclass_id, mean/std of F and ECs, dist_type) every
(unit, lithoclass) key gets (mu, sigma, lognormal?) for F and ECs. Per realisation j and model:

    F_c   = exp(mu_F[k_c] + s_F[k_c] z_Fc)   (dist_type lognorm; norm: mu + s z)
    ECs_c = 10 * exp(mu_E[k_c] + s_E[k_c] z_Ec)   [mS/cm]
    S1    = W @ (1 / F),  S2 = W @ ECs            (hem2chloride.TreeInterpolation.interpolate_ecw_scaled)
    ECw   = (ECb25 - S2) / S1,  GeoTOP where defined, REGIS below it
    Cl    = regional EC25-Cl relation of the area (hem2chloride.ec25_to_cl_shiftedpower)

Common random numbers: z is a counter-based hash of (frame, model, cell, realisation), and the lithoclass draws,
HEM resistivity draws and Student-t errors of the EC25-Cl relation are fixed per frame. Every grouping is
evaluated with the same random numbers, so differences between groupings come from the groupings only, and a
look-up row that does not change gives exactly the same F and ECs draws.

The numba kernels do the work (about 0.5 s per area for 200 realisations); ecw_numpy is the plain reference.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numba as nb
import numpy as np
import pandas as pd
import scipy.sparse as sp

import frames as fr

N_LITHO = 11  # lithoclass -1..9 -> 0..10
QS = (25, 50, 75)
CL_LEGEND = (150.0, 300.0, 500.0, 1000.0, 1500.0, 3000.0, 5000.0, 10000.0, 15000.0)
MAX_CL = 30000.0
GOLD = np.uint64(0x9E3779B97F4A7C15)


@dataclass
class Model:
    W: sp.csr_matrix
    units: np.ndarray  # unit_nr per unit index
    unit: np.ndarray  # unit index per cell (int32)
    litho: np.ndarray  # cells x n_mc, int8


@dataclass
class Frame:
    area: str
    key: str
    ecb25: np.ndarray  # layers x n_mc
    models: dict
    meta: pd.DataFrame
    eps: np.ndarray | None = None

    @property
    def n_mc(self):
        return self.ecb25.shape[1]

    @property
    def fid(self) -> int:
        return list(fr.AREAS).index(self.area) * 2 + (0 if self.key == "lines" else 1)


def load_frame(area: str, key: str, n_mc: int = fr.N_MC) -> Frame:
    """Frame of an area and key; the file with n_mc realisations, else the one that is there (package)."""
    ab = fr.AREAS[area]
    fn = fr.FRAME_DIR / f"{ab}_{key}_nmc{n_mc}.npz"
    z = np.load(fn if fn.exists() else fr.frame_file(ab, key))
    models = {}
    for m in ("g", "r"):
        W = sp.csr_matrix((z[f"{m}_W_data"], z[f"{m}_W_indices"], z[f"{m}_W_indptr"]), shape=tuple(z[f"{m}_W_shape"]))
        models[m] = Model(W, z[f"{m}_units"], z[f"{m}_unit"].astype(np.int32), np.ascontiguousarray(z[f"{m}_litho"]))
    meta = pd.read_parquet(fr.FRAME_DIR / f"{ab}_{key}_meta.parquet")
    f = Frame(area, key, np.ascontiguousarray(z["ecb25"], dtype=np.float32), models, meta)
    p = relation(area)
    g = np.random.default_rng([fr.SEED, f.fid, 9])
    f.eps = g.standard_t(p["nu"], size=f.ecb25.shape).astype(np.float32)  # errors on ln Cl, fixed per frame
    return f


def key_table(lut: pd.DataFrame, units: np.ndarray) -> np.ndarray:
    """(n_units * N_LITHO, 6) float32: mu_F, s_F, logF, mu_E, s_E, logE per key; NaN where the table has no
    row (hem2chloride: lithoclass -1 -> the empty row, F and ECs NaN, the cell drops out of the sums)."""
    t = np.full((len(units) * N_LITHO, 6), np.nan)
    pos = {int(u): i for i, u in enumerate(units)}
    for r in lut.itertuples(index=False):
        i = pos.get(int(r.unit_nr))
        if i is None or not np.isfinite(r.lithoclass_id):
            continue
        k = i * N_LITHO + int(r.lithoclass_id) + 1
        lg = 1.0 if r.dist_type == "lognorm" else 0.0
        t[k] = [r.mean_dist_ff, r.std_dist_ff, lg, r.mean_dist_surfcond, r.std_dist_surfcond, lg]
    return t.astype(np.float32)


_REL = {}


def relation(area: str) -> dict:
    """Parameters of the regional EC25-Cl relation of the area (hem2chloride.EC_CL_RELATIONS)."""
    if area not in _REL:
        import json
        if not fr.paths.CL_RELATIONS.exists():  # frames built before cl_relations.json existed
            fr.write_relations()
        d = json.loads(fr.paths.CL_RELATIONS.read_text(encoding="utf-8"))
        _REL[area] = dict(d["relations"][area], sigma_range=tuple(d["sigma_range"]))
    return _REL[area]


def rel_vector(area: str) -> np.ndarray:
    p = relation(area)
    return np.array([p["a"], p["b"], p["e0"], p["tau"], p["s0"], p["s1"], p["s2"], *p["sigma_range"]],
                    dtype=np.float64)


# ---------------------------------------------------------------------
# random numbers: counter-based, so any (cell, realisation) can be drawn independently
# ---------------------------------------------------------------------

@nb.njit(inline="always")
def _mix(x):
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


@nb.njit(inline="always")
def _normals(base, c, j):
    """Two independent standard normals for cell c, realisation j (Box-Muller on two hashed uniforms)."""
    h1 = _mix(base ^ (np.uint64(c) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(j) * np.uint64(0xD1B54A32D192ED03)))
    h2 = _mix(h1 + np.uint64(0x9E3779B97F4A7C15))
    u1 = (np.float64(h1 >> np.uint64(11)) + 0.5) * 1.1102230246251565e-16
    u2 = (np.float64(h2 >> np.uint64(11)) + 0.5) * 1.1102230246251565e-16
    r = np.sqrt(-2.0 * np.log(u1))
    return r * np.cos(6.283185307179586 * u2), r * np.sin(6.283185307179586 * u2)


def _base(fid: int, mi: int) -> np.uint64:
    return np.uint64((fr.SEED * 1000003 + fid * 101 + mi) & 0xFFFFFFFFFFFFFFFF)


# ---------------------------------------------------------------------
# numba kernels
# ---------------------------------------------------------------------

@nb.njit(parallel=True, cache=True)
def _cell_values(unit, litho, tab, base, j0, j1):
    """1/F and ECs [mS/cm] per cell and realisation j0..j1 (0 where the key has no statistics)."""
    C = unit.shape[0]
    nbk = j1 - j0
    inv = np.zeros((C, nbk), dtype=np.float32)
    ecs = np.zeros((C, nbk), dtype=np.float32)
    for c in nb.prange(C):
        u = unit[c]
        for jj in range(nbk):
            j = j0 + jj
            k = u * 11 + litho[c, j] + 1
            muf = tab[k, 0]
            if muf != muf:  # NaN: no statistics
                continue
            zf, ze = _normals(base, c, j)
            f = muf + tab[k, 1] * zf
            if tab[k, 2] > 0:
                f = np.exp(f)
            s = tab[k, 3] + tab[k, 4] * ze
            if tab[k, 5] > 0:
                s = np.exp(s)
            if f == f and f != 0.0:
                inv[c, jj] = 1.0 / f
            if s == s:
                ecs[c, jj] = 10.0 * s
    return inv, ecs


@nb.njit(parallel=True, cache=True)
def _layer_ecw(indptr_g, indices_g, data_g, inv_g, ecs_g, indptr_r, indices_r, data_r, inv_r, ecs_r,
               ecb25, j0, out):
    """ECw per layer and realisation: GeoTOP where its 1/F sum is nonzero, else REGIS."""
    L = out.shape[0]
    nbk = inv_g.shape[1]
    for l in nb.prange(L):
        for jj in range(nbk):
            s1 = 0.0
            s2 = 0.0
            for p in range(indptr_g[l], indptr_g[l + 1]):
                c = indices_g[p]
                s1 += data_g[p] * inv_g[c, jj]
                s2 += data_g[p] * ecs_g[c, jj]
            if s1 == 0.0:
                for p in range(indptr_r[l], indptr_r[l + 1]):
                    c = indices_r[p]
                    s1 += data_r[p] * inv_r[c, jj]
                    s2 += data_r[p] * ecs_r[c, jj]
            out[l, j0 + jj] = (ecb25[l, j0 + jj] - s2) / s1 if s1 != 0.0 else np.nan


@nb.njit(parallel=True, cache=True)
def _cl_quantiles(ecw, eps, rel, qs, max_cl, n):
    """Cl quantiles (layers x len(qs)) over realisations 0..n, and the median ECw, skipping NaN
    (numpy 'linear' percentiles; Cl of hem2chloride.ec25_to_cl_shiftedpower with fixed errors)."""
    a, b, e0, tau, s0, s1, s2, lo, hi = rel
    L = ecw.shape[0]
    out = np.full((L, qs.shape[0] + 1), np.nan, dtype=np.float32)
    ltau = np.log(tau)
    for l in nb.prange(L):
        cl = np.empty(n)
        ew = np.empty(n)
        m = 0
        for j in range(n):
            x = ecw[l, j]
            if x != x:
                continue
            s = (x - e0) / tau
            lsp = s if s < -30.0 else np.log(np.logaddexp(0.0, s))
            mu = a + b * (ltau + lsp)
            u = np.log(min(max(x, lo), hi))
            sg = np.exp(s0 + s1 * u + s2 * u * u)
            v = np.exp(mu + sg * eps[l, j])
            cl[m] = min(max(v, 0.0), max_cl)
            ew[m] = x
            m += 1
        if m == 0:
            continue
        cs = np.sort(cl[:m])
        for i in range(qs.shape[0]):
            pos = qs[i] / 100.0 * (m - 1)
            lo_i = int(np.floor(pos))
            hi_i = min(lo_i + 1, m - 1)
            out[l, i] = cs[lo_i] + (cs[hi_i] - cs[lo_i]) * (pos - lo_i)
        es = np.sort(ew[:m])
        pos = 0.5 * (m - 1)
        lo_i = int(np.floor(pos))
        hi_i = min(lo_i + 1, m - 1)
        out[l, qs.shape[0]] = es[lo_i] + (es[hi_i] - es[lo_i]) * (pos - lo_i)
    return out


# ---------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------

def tables(frame: Frame, luts: dict) -> dict:
    return {m: key_table(luts[m], frame.models[m].units) for m in ("g", "r")}


def ecw(frame: Frame, luts: dict, n_mc: int | None = None, out: np.ndarray | None = None, j0: int = 0,
        tabs: dict | None = None) -> np.ndarray:
    """Pore-water EC25 [mS/cm] (layers x n_mc) for luts = {"g": geotop, "r": regis}; fills realisations
    j0..n_mc of `out` (progressive evaluation) and returns it."""
    n_mc = n_mc or frame.n_mc
    tabs = tabs or tables(frame, luts)
    if out is None:
        out = np.full((frame.ecb25.shape[0], frame.n_mc), np.nan, dtype=np.float32)
    g, r = frame.models["g"], frame.models["r"]
    vg = _cell_values(g.unit, g.litho, tabs["g"], _base(frame.fid, 0), j0, n_mc)
    vr = _cell_values(r.unit, r.litho, tabs["r"], _base(frame.fid, 1), j0, n_mc)
    _layer_ecw(g.W.indptr, g.W.indices, g.W.data, *vg, r.W.indptr, r.W.indices, r.W.data, *vr,
               frame.ecb25, j0, out)
    return out


def summary(frame: Frame, ecw_: np.ndarray, n: int) -> np.ndarray:
    """(layers x 4) float32: Cl q25, q50, q75 [mg/l] and median ECw [mS/cm] over realisations 0..n."""
    return _cl_quantiles(ecw_, frame.eps, rel_vector(frame.area), np.array(QS, dtype=np.float64), MAX_CL, n)


def cl_class(cl) -> np.ndarray:
    cl = np.asarray(cl, dtype=float)
    return np.where(np.isnan(cl), -1, np.digitize(cl, CL_LEGEND)).astype(np.int8)


# ---------------------------------------------------------------------
# numpy reference (tests): same random numbers, no numba
# ---------------------------------------------------------------------

def _mix_np(x):
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def normals_np(base, c, j):
    c = np.asarray(c, dtype=np.uint64)[:, None]
    j = np.asarray(j, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        h1 = _mix_np(base ^ (c * GOLD + j * np.uint64(0xD1B54A32D192ED03)))
        h2 = _mix_np(h1 + GOLD)
    u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53
    r = np.sqrt(-2.0 * np.log(u1))
    return r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)


def ecw_numpy(frame: Frame, luts: dict, n_mc: int | None = None) -> np.ndarray:
    n_mc = n_mc or frame.n_mc
    tabs = tables(frame, luts)
    s = {}
    for mi, m in enumerate(("g", "r")):
        mod, t = frame.models[m], tabs[m].astype(np.float64)
        k = mod.unit[:, None] * N_LITHO + mod.litho[:, :n_mc].astype(np.int64) + 1
        zf, ze = normals_np(_base(frame.fid, mi), np.arange(len(k)), np.arange(n_mc))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            f = t[k, 0] + t[k, 1] * zf
            f = np.where(t[k, 2] > 0, np.exp(f), f)
            e = t[k, 3] + t[k, 4] * ze
            e = 10.0 * np.where(t[k, 5] > 0, np.exp(e), e)
            inv = np.where(np.isfinite(f) & (f != 0), 1.0 / f, 0.0)
            e = np.where(np.isfinite(e), e, 0.0)
        s[m] = (mod.W @ inv, mod.W @ e)
    with np.errstate(invalid="ignore", divide="ignore"):
        eg = np.where(s["g"][0] != 0, (frame.ecb25[:, :n_mc] - s["g"][1]) / s["g"][0], np.nan)
        er = np.where(s["r"][0] != 0, (frame.ecb25[:, :n_mc] - s["r"][1]) / s["r"][0], np.nan)
    return np.where(s["g"][0] != 0, eg, er)


def summary_numpy(frame: Frame, ecw_: np.ndarray) -> np.ndarray:
    p = relation(frame.area)
    x = ecw_.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        s = (x - p["e0"]) / p["tau"]
        lsp = np.where(s < -30.0, s, np.log(np.logaddexp(0.0, np.maximum(s, -30.0))))
        mu = p["a"] + p["b"] * (np.log(p["tau"]) + lsp)
        u = np.log(np.clip(x, *p["sigma_range"]))
        sg = np.exp(p["s0"] + p["s1"] * u + p["s2"] * u * u)
        cl = np.clip(np.exp(mu + sg * frame.eps[:, : x.shape[1]]), 0.0, MAX_CL)
    cl = np.where(np.isnan(x), np.nan, cl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanpercentile(cl, QS, axis=1).T
        e50 = np.nanmedian(x, axis=1)
    return np.column_stack([q, e50]).astype(np.float32)
