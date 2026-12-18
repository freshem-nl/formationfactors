"""Build a self-contained package of the grouping explorer to give to colleagues.

    python src/grouping_explorer/bundle.py [--out dist] [--n-mc 200] [--no-check] [--no-zip]

The package holds the app, a snapshot of all data it needs (frames, lab table, unit tables, side avenues, presets,
EC25-Cl relations, DINOloket nomenclator), a pixi.toml, start_explorer.bat and a README for users. It needs neither
this repository nor chloride_uncertainties, and no network access except to install the environment.

--n-mc keeps the first n realisations of the frames (smaller package, the results equal the first n realisations
of the full frames). By default the package is checked: the pixi environment is installed in it (pixi.lock is
kept, the environment itself is not packed), the server is started from the package, and a run of the v5g preset
against the v5g reference must give exactly 0% class change.
"""
from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frames as fr  # noqa: E402
import lab  # noqa: E402
import paths  # noqa: E402

VERSION = "1.0"
NAME = "ffecs_grouping_explorer"
CODE = ["engine.py", "frames.py", "lab.py", "lut.py", "nomenclator.py", "paths.py", "server.py"]

PIXI_TOML = """[workspace]
name = "ffecs-grouping-explorer"
description = "FF / ECs grouping explorer (FRESHEM): regroup lab samples and see the effect on chloride along flight lines."
channels = ["conda-forge"]
platforms = ["win-64", "linux-64", "osx-arm64"]
version = "{version}"

[dependencies]
python = "3.13.*"
numpy = ">=2.3,<3"
pandas = ">=3.0,<4"
scipy = ">=1.15"
numba = ">=0.61"
pyarrow = ">=19"
openpyxl = ">=3.1"

[tasks]
start = {{ cmd = "python server.py", cwd = "explorer", description = "Start the explorer (opens http://127.0.0.1:8050)" }}
"""

START_BAT = r"""@echo off
rem Starts the FF / ECs grouping explorer and opens it in the browser.
rem First start: pixi installs the Python environment (a few minutes, needs internet once).
rem Usage: start_explorer.bat [port]   (default 8050)
setlocal
cd /d "%~dp0"
where pixi >nul 2>nul
if errorlevel 1 (
  echo pixi is not installed. Install it once in PowerShell:
  echo   powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 ^| iex"
  echo and start this file again.
  pause
  exit /b 1
)
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8050"
pixi run start --port %PORT%
if errorlevel 1 pause
endlocal
"""

README = """# FF / ECs grouping explorer

A local web app to explore how the lab samples are grouped into formation factor (F) and surface conductivity (ECs)
distributions, and what a grouping does to the chloride along representative FRESHEM flight lines.

Package {version}, data of {date}. Lab table: {lab_table}.

## Start

1. Install [pixi](https://pixi.sh) once. In PowerShell:
   `powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"`
2. Unzip this package (to a local folder, not a network drive, for speed).
3. Double-click `start_explorer.bat`. The first start installs the Python environment, which takes a few minutes
   and needs internet. Later starts take about 20 seconds. The browser opens http://127.0.0.1:8050 by itself;
   close the black window to stop the app.

Without the .bat file: `pixi run start` in this folder (add `--port 8051` for another port, or
`--no-browser`).

Everything runs on your own computer. The app does not send data anywhere.

## What it does

- **Groups board**: per lithoclass, the unit groups (column 1), facies groups (column 2), and the facies that fall
  back to the lithoclass (column 3). Drag chips to merge or split groups, and drag a lithoclass chip onto another
  lithoclass to merge the two. After a merge or split, the groups below it are derived again from the
  Kruskal-Wallis / Dunn and Mann-Whitney tests (option above the board). Ctrl+Z undoes a step.
- **Start from** a preset: v5g (test-based groups) or v5n (the v4 groups on the new data). **Suggest from tests**
  derives a complete grouping from the samples you selected.
- **Sample options**: sample types, SIP5, an option to prefer paired in-situ samples and fall back to their
  disturbed twin, ECs at the reporting floor, min n and α. Paired in-situ samples are considered automatically if
  disturbed is selected. Click a sample in the plot to leave it out, or bring it back.
- **Plot**: F against ECs for the selected groups. Click a box, Ctrl/Shift-click to add more, and click a
  lithoclass name for the whole lithoclass. Each group gets an outline and the mean ± 1σ box the Monte Carlo
  draws from.
- **Lithoclass matrix**: Dunn p-values (FDR) between lithoclasses, F on top and ECs below. Grey means neither
  differs (p ≥ α), light means one of the two differs. Click a cell to merge.
- **Stratigraphy**: hover or click a unit for its description in the DINOloket stratigraphic nomenclator.
- **Flight lines**: every change is evaluated on the test set: 3 areas (N, NH, Z) × 16 lines, about 218,000 HEM
  layers and 562 chloride measurements, with {n_mc} Monte Carlo realisations. The cards give the share of layers
  whose chloride class changes against the reference grouping (v5g or v5n), and validation against the
  measurements; the section shows a line. All groupings use the same random numbers, so differences come from the
  grouping only.
- **Export**: the look-up tables (GeoTOP, REGIS) of the current grouping, in the format of the FRESHEM chain, and
  the grouping as JSON to share (Import reads it back).

## Notes

- This is a snapshot. The flight lines, GeoTOP/REGIS and HEM data, and the EC25-Cl relations are those of the
  test set of {date}. The full hem2chloride run is still the reference for final results.
- The lab table in `data/` is project data of FRESHEM: share it only within the project.
- Stratigraphic descriptions: TNO - Geologische Dienst Nederland, Stratigrafische Nomenclator van Nederland
  (DINOloket), retrieved {nom_date}.
- Source code and documentation: repository formationfactors, `src/grouping_explorer` (commit {commit}).
"""


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def copy_frames(dst: Path, n_mc: int | None):
    """Frames (compressed), optionally cut to the first n_mc realisations, with metadata and relations."""
    import numpy as np
    dst.mkdir(parents=True)
    n_out = None
    for ab in fr.AREAS.values():
        for key in ("lines", "val"):
            src = fr.frame_file(ab, key)
            if src is None:
                raise FileNotFoundError(f"frame {ab}_{key} missing: run frames.py first")
            z = np.load(src)
            arrs = {k: z[k] for k in z.files}
            n = int(arrs["n_mc"])
            if n_mc and n_mc < n:
                arrs["ecb25"] = arrs["ecb25"][:, :n_mc]
                arrs["g_litho"], arrs["r_litho"] = arrs["g_litho"][:, :n_mc], arrs["r_litho"][:, :n_mc]
                arrs["n_mc"] = np.int32(n_mc)
                n = n_mc
            n_out = n
            np.savez_compressed(dst / f"{ab}_{key}_nmc{n}.npz", **arrs)
            shutil.copy2(fr.FRAME_DIR / f"{ab}_{key}_meta.parquet", dst / f"{ab}_{key}_meta.parquet")
    if not paths.CL_RELATIONS.exists():
        fr.write_relations()
    shutil.copy2(paths.CL_RELATIONS, dst / paths.CL_RELATIONS.name)
    return n_out


def build(out: Path, n_mc: int | None) -> Path:
    if paths.BUNDLE:
        sys.exit("bundle.py runs in the repository, not in a package")
    date = datetime.now(timezone.utc)
    root = out / f"{NAME}_{date:%Y%m%d}"
    if root.exists():
        shutil.rmtree(root)
    (root / "explorer").mkdir(parents=True)
    for f in CODE:
        shutil.copy2(HERE / f, root / "explorer" / f)
    shutil.copytree(HERE / "static", root / "explorer" / "static")
    data = root / "data"
    print("frames ...", flush=True)
    n = copy_frames(data / "frames", n_mc)
    for src, name in ((paths.LAB_TABLE, "lab_table.xlsx"), (paths.GEOTOP_CODES, "geotop_units_facies.csv"),
                      (paths.REGIS_CODES, "regis_units_facies.csv"), (paths.SIDE, "side_avenue_distributions.json"),
                      (paths.NOMENCLATOR, "dinoloket_nomenclator_NU.json")):
        if not Path(src).exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, data / name)
    pres = lab.presets()
    if not pres:
        raise RuntimeError("no presets: the run outputs in data/4-output are missing")
    (data / "presets.json").write_text(json.dumps(pres, indent=1), encoding="utf-8")
    nom = json.loads(Path(paths.NOMENCLATOR).read_text(encoding="utf-8"))
    info = {"version": VERSION, "created": date.isoformat(timespec="seconds"), "commit": git_commit(),
            "lab_table": Path(paths.LAB_TABLE).name, "n_mc": n, "presets": list(pres),
            "nomenclator_retrieved": nom.get("retrieved"),
            "frames": "test set of chloride_uncertainties compare_lut_versions.py (3 blocks x 16 lines, "
                      "validation measurements)"}
    (data / "bundle.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (root / "pixi.toml").write_text(PIXI_TOML.format(version=VERSION), encoding="utf-8")
    (root / "start_explorer.bat").write_text(START_BAT.replace("\n", "\r\n"), encoding="utf-8")
    (root / "README.md").write_text(README.format(version=VERSION, date=f"{date:%Y-%m-%d}", lab_table=info["lab_table"],
                                                  n_mc=n, nom_date=(nom.get("retrieved") or "")[:10],
                                                  commit=info["commit"]), encoding="utf-8")
    print(f"package folder: {root}", flush=True)
    return root


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url, body=None, timeout=60):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def check(root: Path):
    """Install the pixi environment in the package, start the server from it and run the v5g preset."""
    print("pixi install (writes pixi.lock) ...", flush=True)
    subprocess.run(["pixi", "install"], cwd=root, check=True)
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log = open(root / "check_server.log", "w")
    proc = subprocess.Popen(["pixi", "run", "start", "--port", str(port), "--no-browser", "--no-fetch"], cwd=root,
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while True:
            try:
                st = get(base + "/api/status", timeout=5)
                if st.get("error"):
                    raise RuntimeError(st["error"])
                if st["ready"] and all(v == "done" for v in st["refs"].values()) and st["refs"]:
                    break
            except OSError:
                pass
            if proc.poll() is not None:
                raise RuntimeError(f"server stopped, see {root / 'check_server.log'}")
            if time.time() - t0 > 600:
                raise TimeoutError("server not ready after 10 minutes")
            time.sleep(2)
        init = get(base + "/api/init")
        assert init["bundle"] and init["bundle"]["version"] == VERSION, "server does not run from the package"
        p = init["presets"]["v5g"]
        ev = get(base + "/api/evaluate", {"grouping": p["grouping"], "options": p["options"]})
        assert ev["n_samples"] > 300, ev["n_samples"]
        rid = get(base + "/api/run", {"grouping": p["grouping"], "options": p["options"], "boom": True})["id"]
        while True:
            r = get(f"{base}/api/result?id={rid}&ref=v5g")
            if r["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        assert r["status"] == "done", r.get("error")
        ch = [a["changed_q50"] for a in r["areas"]]
        assert all(c == 0 for c in ch), ch
        strat = get(base + "/api/strat")
        assert strat["status"] == "ok" and len(strat["units"]) > 30
        print(f"check ok: {ev['n_samples']} samples, run in {r['seconds']:.1f} s, 0% change against v5g, "
              f"{len(strat['units'])} units with nomenclator records", flush=True)
    finally:
        stop_tree(proc)
        log.close()
    for _ in range(20):  # the log stays locked until the last process has gone
        try:
            (root / "check_server.log").unlink(missing_ok=True)
            break
        except PermissionError:
            time.sleep(0.5)


def stop_tree(proc: subprocess.Popen):
    """Stop the server and its children: pixi starts python as a child, which terminate() leaves running on
    Windows."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()


def make_zip(root: Path) -> Path:
    zf = root.parent / f"{root.name}.zip"
    skip = {".pixi", "__pycache__"}
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(root.rglob("*")):
            rel = f.relative_to(root.parent)
            if f.is_file() and not (skip & set(rel.parts)):
                z.write(f, rel)
    return zf


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=Path, default=paths.REPO / "dist")
    a.add_argument("--n-mc", type=int, default=None, help="keep the first n realisations (default: all)")
    a.add_argument("--no-check", action="store_true", help="skip installing and test-running the package")
    a.add_argument("--no-zip", action="store_true")
    args = a.parse_args()
    root = build(args.out, args.n_mc)
    if not args.no_check:
        check(root)
    if not args.no_zip:
        zf = make_zip(root)
        print(f"zip: {zf} ({zf.stat().st_size / 1e6:.0f} MB)")
