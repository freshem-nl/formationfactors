"""FF / ECs grouping explorer: local web app (standard-library HTTP server + numpy/pandas/scipy/numba).

    python src/grouping_explorer/server.py [--port 8050] [--no-browser]

then open http://127.0.0.1:8050. Run frames.py once first (see README.md).

API (JSON):
    GET  /api/init                         presets, option labels, lithoclasses, facies, status
    POST /api/evaluate  {grouping, options}  samples, group statistics and tests (synchronous, < 1 s)
    POST /api/suggest   {options, merge_lithos}  test-based grouping for the current samples
    POST /api/regroup   {grouping, options, changed, level}  re-derive the groups below a change from the tests
    POST /api/run       {grouping, options, boom}  starts (or reuses) a flight-line evaluation -> {id}
    GET  /api/result?id=&ref=              progress and summary against a reference run
    GET  /api/section?id=&ref=&area=&line= one line: layers with Cl classes of the run and of the reference
    GET  /api/strat                        DINOloket nomenclator records of the lab stratigraphy codes
    POST /api/lut       {grouping, options, boom, model}  look-up table CSV (model geotop | regis | all)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as en  # noqa: E402
import frames as fr  # noqa: E402
import lab  # noqa: E402
import lut  # noqa: E402
import nomenclator as nm  # noqa: E402

STATIC = HERE / "static"
STAGES = (50, 200)  # realisations: quick first pass, then the full set (capped at the realisations of the frames)


def stages(n_frame: int) -> tuple:
    return tuple(sorted({min(s, n_frame) for s in STAGES}))
VAL_MIN_YEAR = 1980
CL_DETAIL = (150.0, 300.0, 500.0, 1000.0, 1500.0, 3000.0, 5000.0, 10000.0)  # validation classes


def clean(o):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def run_key(grouping, options, boom) -> str:
    o = {k: v for k, v in {**lab.DEFAULT_OPTIONS, **(options or {})}.items() if k not in ("alpha",)}
    o["excluded"] = sorted(o.get("excluded") or [])
    s = json.dumps({"g": grouping, "o": o, "b": bool(boom)}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------
# flight-line runs
# ---------------------------------------------------------------------

class Run:
    def __init__(self, rid, luts, label=""):
        self.id, self.luts, self.label = rid, luts, label
        self.areas = {}  # area -> {"lines": summary, "val": summary, "n": realisations}
        self.progress, self.status, self.error = 0.0, "queued", None
        self.t0, self.seconds = time.time(), None


class Engine:
    def __init__(self):
        self.frames, self.ready, self.error = {}, False, None
        self.runs, self.order = {}, []
        self.latest = None
        self.cv = threading.Condition()
        self.refs = {}
        threading.Thread(target=self._load, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()

    def _load(self):
        try:
            for area in fr.AREAS:
                for key in ("lines", "val"):
                    self.frames[(area, key)] = en.load_frame(area, key)
            # compile the kernels on a small frame
            f = self.frames[("noord-holland", "val")]
            p = lab.presets()
            for name, pr in p.items():
                ev = lab.evaluate(pr["grouping"], pr["options"])
                rid = "ref-" + name
                self.submit(rid, lut.split(lut.build(ev)), pr["label"], ref=name)
            del f
            self.ready = True
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            traceback.print_exc()

    def submit(self, rid, luts, label="", ref=None):
        with self.cv:
            if rid not in self.runs:
                self.runs[rid] = Run(rid, luts, label)
                self.order.append(rid)
                if len(self.order) > 30:  # keep memory bounded; never drop references
                    for old in [r for r in self.order if not r.startswith("ref-")][:-25]:
                        self.runs.pop(old, None)
                        self.order.remove(old)
            if ref:
                self.refs[ref] = rid
            else:
                self.latest = rid
            self.cv.notify()
        return self.runs[rid]

    def _next(self):
        """Pending run: references first, then the latest request (older requests are abandoned)."""
        for rid in self.order:
            r = self.runs.get(rid)
            if r and rid.startswith("ref-") and r.status in ("queued", "running"):
                return r
        r = self.runs.get(self.latest) if self.latest else None
        return r if r and r.status in ("queued", "running") else None

    def _worker(self):
        while True:
            with self.cv:
                run = self._next()
                while run is None or not self.frames.get(("south", "val")):
                    self.cv.wait(timeout=1.0)
                    run = self._next()
            try:
                self._execute(run)
            except Exception as e:  # noqa: BLE001
                run.status, run.error = "error", f"{type(e).__name__}: {e}"
                traceback.print_exc()

    def _execute(self, run: Run):
        run.status = "running"
        areas = list(fr.AREAS)
        st = stages(min(self.frames[(a, k)].n_mc for a in areas for k in ("lines", "val")))
        tabs = {(a, k): en.tables(self.frames[(a, k)], run.luts) for a in areas for k in ("lines", "val")}
        ecws = {}
        steps = len(areas) * len(st)
        done = 0
        for si, n in enumerate(st):
            j0 = 0 if si == 0 else st[si - 1]
            for a in areas:
                if not run.id.startswith("ref-") and self.latest != run.id:
                    run.status = "abandoned"
                    return
                f = self.frames[(a, "lines")]
                ecws[a] = en.ecw(f, run.luts, n_mc=n, out=ecws.get(a), j0=j0, tabs=tabs[(a, "lines")])
                lines = en.summary(f, ecws[a], n)
                fv = self.frames[(a, "val")]
                ev = en.ecw(fv, run.luts, n_mc=n, tabs=tabs[(a, "val")])
                # one assignment: a result request in between never sees a half-filled area
                run.areas[a] = {"lines": lines, "val": en.summary(fv, ev, n), "n": n}
                done += 1
                run.progress = done / steps
        run.status, run.seconds = "done", time.time() - run.t0
        del ecws


ENGINE: Engine | None = None
NOM = {"data": None, "status": "not loaded", "error": None}


def load_nomenclator(fetch: bool):
    """Cached DINOloket records; fetched once in the background when the cache is missing (and fetch)."""
    NOM["data"] = nm.load()
    if NOM["data"] is not None:
        NOM["status"] = "ok"
        return
    if not fetch:
        NOM["status"] = "missing (run python src/grouping_explorer/nomenclator.py)"
        return

    def run():
        NOM["status"] = "fetching from DINOloket"
        try:
            NOM["data"] = nm.refresh()
            NOM["status"] = "ok"
        except Exception as e:  # noqa: BLE001
            NOM["status"], NOM["error"] = "failed", f"{type(e).__name__}: {e}"
            traceback.print_exc()
    threading.Thread(target=run, daemon=True).start()


def strat_payload():
    nom = NOM["data"]
    out = {"status": NOM["status"], "error": NOM["error"]}
    if nom:
        codes = lab.load_lab()["strat"].dropna().unique()
        out.update(retrieved=nom["retrieved"], source=nom["source"], units=nm.for_lab(nom, codes))
    return out



# ---------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------

def compare(run: Run, ref: Run) -> dict:
    out = []
    for a, ab in fr.AREAS.items():
        r, b = run.areas.get(a), ref.areas.get(a) if ref else None
        r = r if r and "lines" in r else None
        b = b if b and "lines" in b else None
        item = {"area": a, "ab": ab, "n_mc": r["n"] if r else 0, "ref_n_mc": b["n"] if b else 0}
        if r is not None:
            meta = ENGINE.frames[(a, "lines")].meta
            item["n_layers"] = int(len(meta))
            item["lines"] = [int(x) for x in np.unique(meta["line_no"])]
            if b is not None:
                cr, cb = en.cl_class(r["lines"][:, :3]), en.cl_class(b["lines"][:, :3])
                ok = (cr >= 0) & (cb >= 0)
                for i, q in enumerate(en.QS):
                    item[f"changed_q{q}"] = float((cr[:, i] != cb[:, i])[ok[:, i]].mean())
                d = cr[:, 1].astype(int) - cb[:, 1].astype(int)
                item["higher_q50"] = float((d > 0)[ok[:, 1]].mean())
                item["lower_q50"] = float((d < 0)[ok[:, 1]].mean())
                with np.errstate(invalid="ignore", divide="ignore"):
                    dl = np.log10(np.maximum(r["lines"][:, 1], 10)) - np.log10(np.maximum(b["lines"][:, 1], 10))
                item["dlog_q50"] = [float(v) for v in np.nanpercentile(dl, [5, 25, 50, 75, 95])]
                ch = pd.Series((cr[:, 1] != cb[:, 1]) & ok[:, 1]).groupby(meta["line_no"].to_numpy()).mean()
                item["line_changed"] = {int(k): float(v) for k, v in ch.items()}
                hist = np.bincount(np.clip(d[ok[:, 1]], -4, 4) + 4, minlength=9)
                item["dclass_hist"] = (hist / max(hist.sum(), 1)).tolist()
            item["val"] = validation(a, r, b)
        out.append(item)
    return {"areas": out}


def validation(area, r, b) -> dict:
    meta = ENGINE.frames[(area, "val")].meta
    keep = np.ones(len(meta), bool)
    if "datetime" in meta:
        yr = pd.to_datetime(meta["datetime"], errors="coerce").dt.year
        keep = (yr >= VAL_MIN_YEAR).to_numpy()
    obs = meta["cl_meas"].to_numpy(float)

    def score(s):
        q = s[:, :3]
        ok = keep & np.isfinite(q[:, 1]) & np.isfinite(obs)
        hit = np.digitize(q[ok, 1], CL_DETAIL) == np.digitize(obs[ok], CL_DETAIL)
        err = np.log10(np.maximum(q[ok, 1], 10)) - np.log10(np.maximum(obs[ok], 10))
        cover = (obs[ok] >= q[ok, 0]) & (obs[ok] <= q[ok, 2])
        return {"n": int(ok.sum()), "hit": float(hit.mean()) if ok.any() else None,
                "mae_log": float(np.abs(err).mean()) if ok.any() else None,
                "bias_log": float(np.median(err)) if ok.any() else None,
                "iqr_cover": float(cover.mean()) if ok.any() else None}
    return {"run": score(r["val"]), "ref": score(b["val"]) if b is not None else None}


def section(run: Run, ref: Run | None, area: str, line: int) -> dict:
    meta = ENGINE.frames[(area, "lines")].meta
    m = (meta["line_no"] == line).to_numpy()
    d = meta[m]
    snd = d.groupby("index")[["x", "y"]].first()
    xy = snd.to_numpy()
    c = xy - xy.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    t = c @ vt[0]
    if t[-1] < t[0]:
        t = -t
    t = t - t.min()
    pos = pd.Series(t, index=snd.index)
    order = np.sort(t)
    gaps = np.diff(order)
    med = float(np.median(gaps)) if len(gaps) else 25.0
    half = pd.Series(np.full(len(t), med / 2), index=snd.index)
    r = run.areas[area]["lines"][m]
    out = {"area": area, "line": int(line), "dist": pos.loc[d["index"]].round(1).tolist(),
           "half": half.loc[d["index"]].round(1).tolist(), "top": d["top"].round(2).tolist(),
           "bottom": d["bottom"].round(2).tolist(), "q": np.round(r[:, :3], 0).tolist(),
           "ecw": np.round(r[:, 3], 3).tolist()}
    if ref is not None and area in ref.areas:
        out["q_ref"] = np.round(ref.areas[area]["lines"][m][:, :3], 0).tolist()
    return out


# ---------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------

def init_payload():
    pres = lab.presets()
    return {"presets": pres, "types": lab.TYPES, "lithos": lab.LITHOS, "litho_name": lab.LITHO_NAME,
            "facies": lab.FACIES_ORDER, "facies_of": lab.FACIES_OF, "defaults": lab.DEFAULT_OPTIONS,
            "cl_legend": en.CL_LEGEND, "areas": fr.AREAS, "stages": STAGES, "status": status(),
            "bundle": fr.paths.bundle_info()}


def status():
    return {"frames": len(ENGINE.frames), "frames_total": 2 * len(fr.AREAS), "ready": ENGINE.ready,
            "error": ENGINE.error,
            "refs": {k: ENGINE.runs[v].status for k, v in ENGINE.refs.items() if v in ENGINE.runs}}


def evaluate_payload(body):
    o = {**lab.DEFAULT_OPTIONS, **(body.get("options") or {})}
    ev = lab.evaluate(body["grouping"], o)
    s = lab.samples(o)
    units = {}
    for r in ev["rows"]:
        us = s[~s["excluded"] & s["strat_ok"] & s["litho"].isin(r["lithos"])]
        units[r["key"]] = {k: int(v) for k, v in us["strat"].value_counts().items()}
    smp = s.drop(columns=["X_RD_m", "Y_RD_m"]).to_dict(orient="records")
    return {"groups": ev["groups"], "n_samples": ev["n_samples"], "samples": smp, "units": units,
            "rows": ev["rows"], "litho_tests": ev["litho_tests"]}


def lut_csv(body, model):
    ev = lab.evaluate(body["grouping"], body.get("options"))
    t = lut.build(ev, boom=body.get("boom", True))
    if model in ("geotop", "regis"):
        t = lut.split(t)["g" if model == "geotop" else "r"]
    units = {"mean_dist_ff": "ln(FF[-]) or FF[-]", "std_dist_ff": "ln(FF[-]) or FF[-]",
             "mean_dist_surfcond": "ln(ECs[S/m]) or ECs[S/m]", "std_dist_surfcond": "ln(ECs[S/m]) or ECs[S/m]"}
    head = ",".join(t.columns) + "\n" + ",".join(units.get(c, "[-]") for c in t.columns) + "\n"
    return head + t.to_csv(index=False, header=False)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(clean(obj), separators=(",", ":")).encode())

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/init":
                return self._json(init_payload())
            if u.path == "/api/strat":
                return self._json(strat_payload())
            if u.path == "/api/status":
                return self._json(status())
            if u.path == "/api/result":
                run = ENGINE.runs.get(q.get("id", ""))
                if run is None:
                    return self._json({"error": "unknown run"}, 404)
                ref = ENGINE.runs.get(ENGINE.refs.get(q.get("ref", ""), ""))
                out = {"id": run.id, "status": run.status, "progress": run.progress, "error": run.error,
                       "seconds": run.seconds, "ref_status": ref.status if ref else None}
                if run.areas:
                    out.update(compare(run, ref if ref and ref.areas else None))
                return self._json(out)
            if u.path == "/api/section":
                run = ENGINE.runs.get(q.get("id", ""))
                ref = ENGINE.runs.get(ENGINE.refs.get(q.get("ref", ""), ""))
                if run is None or q.get("area") not in run.areas:
                    return self._json({"error": "not available"}, 404)
                return self._json(section(run, ref, q["area"], int(q["line"])))
            path = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
            fn = (STATIC / path).resolve()
            if STATIC.resolve() not in fn.parents or not fn.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}.get(fn.suffix,
                                                                                         "application/octet-stream")
            return self._send(200, fn.read_bytes(), ctype + "; charset=utf-8")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            body = self._body()
            if u.path == "/api/evaluate":
                return self._json(evaluate_payload(body))
            if u.path == "/api/regroup":
                return self._json(lab.regroup(body["grouping"], body.get("options"), body.get("changed", []),
                                              body.get("level", "litho")))
            if u.path == "/api/suggest":
                return self._json({"grouping": lab.suggest(body.get("options"), merge_lithos=body.get("merge_lithos", True))})
            if u.path == "/api/run":
                boom = body.get("boom", True)
                rid = run_key(body["grouping"], body.get("options"), boom)
                if rid not in ENGINE.runs or ENGINE.runs[rid].status == "abandoned":
                    ENGINE.runs.pop(rid, None)
                    if rid in ENGINE.order:
                        ENGINE.order.remove(rid)
                    ev = lab.evaluate(body["grouping"], body.get("options"))
                    ENGINE.submit(rid, lut.split(lut.build(ev, boom=boom)))
                else:
                    with ENGINE.cv:
                        ENGINE.latest = rid
                        ENGINE.cv.notify()
                return self._json({"id": rid})
            if u.path == "/api/lut":
                return self._send(200, lut_csv(body, body.get("model", "all")).encode(), "text/csv; charset=utf-8")
            return self._json({"error": "unknown endpoint"}, 404)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    global ENGINE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--no-fetch", action="store_true", help="do not fetch the DINOloket nomenclator when it is missing")
    a = p.parse_args()
    missing = [f"{ab}_{k}" for ab in fr.AREAS.values() for k in ("lines", "val") if fr.frame_file(ab, k) is None]
    if missing:
        hint = ("the package is incomplete" if fr.paths.BUNDLE
                else "run python src/grouping_explorer/frames.py first")
        sys.exit(f"frames missing ({', '.join(missing)}) in {fr.FRAME_DIR}: {hint}")
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError as e:
        sys.exit(f"cannot listen on port {a.port} ({e}); try another one with --port")
    ENGINE = Engine()
    load_nomenclator(fetch=not a.no_fetch)
    url = f"http://127.0.0.1:{a.port}"
    print(f"grouping explorer on {url} (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
