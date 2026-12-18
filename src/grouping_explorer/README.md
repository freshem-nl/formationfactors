# FF / ECs grouping explorer

A local web app to try out how the lab samples are grouped into formation factor (F) and surface conductivity (ECs)
distributions, and to see straight away what a grouping does to the chloride on representative flight lines.

## Start

Run from the repository root:

```
python src/grouping_explorer/frames.py        # once (about 3 min); repeat when the test set changes
python src/grouping_explorer/server.py        # opens http://127.0.0.1:8050
python src/grouping_explorer/nomenclator.py   # optional: (re)fetch the DINOloket nomenclator (about 2 min)
```

`server.py --port 8051 --no-browser` picks another port and doesn't open a browser. When the nomenclator cache is
missing, the server fetches it once in the background (`--no-fetch` prevents that).

To reopen the saved data snapshot with the current source code, run
`src\grouping_explorer\start_viewer.bat`. It starts on port 8051 by default; pass another port if needed, then open
`http://127.0.0.1:8051` in a browser. The browser stores the current grouping and options for that local address.

Requirements: numpy, pandas, scipy, numba and pyarrow, plus a sibling checkout of `chloride_uncertainties` (or set
`CHLORIDE_UNCERTAINTIES_ROOT`). `frames.py` needs the test-set caches of `compare_cl_relations.py` and
`compare_lut_versions.py` there: `data/2-interim/cl_relation_testset` and `data/2-interim/lut_versions`. The server
itself only needs the frames written to `data/2-interim/grouping_explorer`, the lab table
`data/1-external/20261113_tbl20_WPchloride_FFdata.xlsx`, and the run outputs in `data/4-output` that the presets
and side avenues come from.

## Share with colleagues

```
python src/grouping_explorer/bundle.py          # -> dist/ffecs_grouping_explorer_<date>.zip (about 170 MB)
```

This builds a self-contained package: the app, a snapshot of all its data (frames, lab table, unit tables, side
avenues, presets, EC25-Cl relations, DINOloket nomenclator) in `data/`, a `pixi.toml` with `pixi.lock`,
`start_explorer.bat`, and a README for users. Colleagues install [pixi](https://pixi.sh) once, unzip, and
double-click `start_explorer.bat`. They need neither this repository nor `chloride_uncertainties` or Nextcloud.

By default the builder checks the package: it installs the environment in it, starts the server from the package
and requires the v5g preset to give 0% class change against the v5g reference. `--no-check` skips that.
`--n-mc 100` ships the first 100 realisations for a smaller zip. `paths.py` decides where the data comes from: the
repository, or the `data/` folder of a package (marked by `data/bundle.json`; `FFECS_EXPLORER_DATA` points
elsewhere). The lab table goes into the package, so share the package only within the project.

## What you can do

- **Start from a preset.** v5g is the test-based grouping (disturbed + unpaired in-situ samples, ECs floor missing).
  v5n is the v4 grouping on the new data. Their look-up tables are identical to the published v5g and v5n tables
  (see the tests).
- **Sample options:** sample types (disturbed, horizontal, in-situ with or without a disturbed twin), SIP5 where the
  SIP3 ECs is missing, an option to prefer paired in-situ samples and fall back to their disturbed twin, ECs at the
  reporting floor (as value / missing / left out), min n and α. When enabled, paired in-situ samples are considered
  automatically if disturbed is selected. Clicking a sample in the plot leaves it out, or brings it back.
- **Groups:** drag facies chips between facies groups, the "+ facies group" slot and the lithoclass box. Drag unit
  chips from the unit row of a lithoclass into a unit group or onto "+ unit", and back to the row to remove them. ⇹
  splits a merged group and × removes a unit group. Each box shows n, F and ECs (exp of the mean ln) and a
  Mann-Whitney p against the rest (FDR). For a unit group the rest is the facies group it would otherwise get; for a
  facies group it is the rest of the lithoclass. A lithoclass box shows the Kruskal-Wallis p over its groups.
  Undo is Ctrl+Z.
- **Lithoclasses:** drag a lithoclass chip (row header) onto another lithoclass to merge the two, and ⇹ splits them
  again. A merged row ("zm+zg") pools the samples of its lithoclasses at every level, so the unit, facies and
  lithoclass statistics are pooled, and all look-up rows of these lithoclasses get them. Gravel and shells take the
  ECs of the row that holds zg, and anthropogenic the statistics of the row that holds zm.
- **Regrouping after a change** ("regroup from the tests after a merge or split", on by default; `lab.regroup`):
  after merging or splitting lithoclasses, the facies groups of the changed rows follow from Dunn on their new
  (pooled) samples, and their unit groups from Mann-Whitney against those facies groups. After you merge, split or
  move facies groups yourself, your facies groups stay and the unit groups of that lithoclass are re-tested. Unit
  candidates are FDR-adjusted over all rows, as in the suggestion. Other rows keep their groups, and a note above the
  board lists what changed. With the option off, the groups are copied instead (the larger lithoclass's facies
  groups and the unit groups of both). Unit groups you edit by hand are never regrouped. The matrix above the board gives Kruskal-Wallis and
  Dunn (FDR, as scikit-posthocs in the statistics scripts) between the single lithoclasses, for ln F (top) and
  ln ECs (bottom); click a cell to merge. When rows are merged, a second matrix tests the current rows. Example,
  v5g samples: zm–zg differ in ECs (p < 0.001) but not in F (p 0.33); zf–zm differ in neither (F 0.99, ECs 0.40).
- **Suggest from tests** builds a grouping from the current samples. With "incl. lithoclasses" ticked, neighbouring
  lithoclasses (v, k, kz, zf, zm, zg) are first merged while neither F nor ECs differs (Dunn, FDR, p ≥ α). Then
  facies are merged the same way within each lithoclass, and units become a unit group when they differ from their
  facies group (Mann-Whitney, FDR). It is a starting point: v5g also contains expert decisions (NIHO/NIBA kept,
  zm-OO not split).
- **Plot:** F against ECs (log axes). A click on a box selects that group, and a click on a lithoclass name (row
  header) selects the whole lithoclass. Ctrl- or Shift-click adds groups (also from other lithoclasses), or removes
  them; this also works in the table under the plot. Clicking a group in the plot legend removes it. Each selected
  group gets an outline (convex hull) and a dashed box with the mean ± 1σ of ln F and ln ECs, which is what the
  Monte Carlo draws from. With several groups selected, each one has its own colour in fixed order (Okabe-Ito,
  grey after the seventh), and the same colour marks its box on the board and its row in the table. "Points"
  colours the samples by facies, lithoclass or selected group. "Auto" uses the group colour when several groups
  are selected, and facies otherwise; facies always keep their marker shape. "All groups" also draws the other
  groups of the lithoclasses shown, in grey. `?sel=zm|all,zg|all` in the URL starts with groups selected.
- **Stratigraphy (DINOloket):** hover a unit chip for the unit's name, its formation, age and depositional
  environment. Click a unit chip, or select a unit group, for the full nomenclator record: age, environment,
  lithology, thickness, extent and status, with boundaries, regional correlation and earlier names collapsed, and a
  link to the DINOloket page. A facies group or lithoclass lists the units of its samples with name, age and
  environment, which helps to check the facies the app assigns (`lab.FACIES_CODES`). The scatter tooltips name the
  unit too. The records come from the Stratigraphische Nomenclator (TNO-GDN, Boven-Noordzee Groep: 135
  formations, members and beds). `nomenclator.py` is adapted from the hydrogeology explorer, extended to the members
  and beds that the lab samples are labelled with. It caches the records in
  `data/2-interim/grouping_explorer/dinoloket_nomenclator_NU.json`, and the app itself doesn't access the network.
- **Flight lines:** after each change the app reruns the chain on the test set (3 areas × 16 lines, about 218,000
  HEM layers, plus 562 validation measurements). It shows the share of layers whose Cl class changes against
  the reference (q25, q50, q75), the class-change histogram, validation scores (measurements from 1980 on) and a
  section per line (class change, or the Cl classes of either run).
- **Export:** the GeoTOP or REGIS look-up table of the current grouping, in the format of
  `look_up_table_monte_carlo.py` (usable in the full hem2chloride run), and the grouping as JSON (Import reads it
  back). `?preset=v5n&ref=v5g&litho=zm&merge=zm%2Bzg` in the URL sets the starting point (`merge`: comma-separated
  merges, `+` written as `%2B`).

## How the calculation is kept fast

A full hem2chloride run of the test set takes 15–20 minutes per look-up table. In the app a regroup takes about
0.2 s for the lab statistics and look-up table, and about 3 s for all flight lines at 200 realisations, with first
results after about 1 s:

1. **Separate what a grouping can change.** A grouping only changes (μ, σ) of ln F and ln ECs per
   (unit, lithoclass) key. Everything else is computed once in `frames.py`: the thickness fractions between HEM
   layers and GeoTOP/REGIS cells (a sparse matrix, the `TreeInterpolation` of hem2chloride), the lithoclass draws
   per cell and realisation, and the HEM resistivity draws. Only cells that touch a test-set layer are kept: about
   90,000 GeoTOP and 10,000 REGIS cells per area, instead of about a million.
2. **Common random numbers.** The normals for F and ECs come from a counter-based hash of
   (frame, model, cell, realisation), and the Student-t errors of the EC25–Cl relation are drawn once per frame.
   Every grouping is evaluated with the same random numbers. Differences between groupings are then free of Monte
   Carlo noise (an identical grouping gives exactly 0% change), and a layer whose cells did not change keeps
   exactly the same result. That is why 200 realisations are enough for a comparison.
3. **numba kernels** (`engine.py`): one parallel pass for F and ECs per cell, one for the sparse sums per layer
   (ECw = (ECb25 − ΣwECs) / Σw/F, GeoTOP above REGIS), and one for Cl and its quantiles per layer. A plain-numpy
   reference implementation is kept for the tests.
4. **Progressive, cancellable runs.** 50 realisations first, then the full 200. A newer grouping abandons an older
   run that is still going, and results are cached per grouping, so undo, or going back to an earlier grouping, is
   instant.
5. **Representative subset.** The test set of `compare_lut_versions.py`: 16 evenly spread production lines per area
   and the validation measurements. Run the full hem2chloride chain only for the final grouping, with the exported
   look-up tables.

Possible further steps, if needed: update only the cells whose key changed (incremental sums), or take fewer
soundings per line.

## Files

| file | content |
|---|---|
| `frames.py` | precomputes the grouping-independent part of the chain per area (`data/2-interim/grouping_explorer`) |
| `engine.py` | fast evaluation: F/ECs draws, mixing model, Cl quantiles (numba, with a numpy reference) |
| `lab.py` | samples and options, group statistics, tests, suggestion, presets |
| `lut.py` | look-up table from a grouping (mirrors `look_up_table_monte_carlo.py`, v5 without in-situ unit statistics) |
| `nomenclator.py` | DINOloket nomenclator: fetch and cache formations, members and beds; lookup of lab codes |
| `server.py` | HTTP server and JSON API, background runs |
| `paths.py` | data locations: repository (development) or package `data/` folder |
| `bundle.py` | builds, checks and zips the package for colleagues |
| `static/` | front end (plain HTML/JS/CSS, no build step) |
| `test_grouping_explorer.py` | `python -m unittest discover -s src/grouping_explorer -p "test_*.py"` |

Keep `lab.FACIES_CODES`, `lab.SPECIAL_*` and `lut.build` in sync with the statistics scripts and
`look_up_table_monte_carlo.py`. The parity tests fail when they drift apart.
