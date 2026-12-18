"""Tests of the grouping explorer. Run from the repository root:

    python -m unittest discover -s src/grouping_explorer -p "test_*.py" -v

Tests that need local data (lab table, published run outputs, frames) are skipped when it is missing.
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
import lut  # noqa: E402

OUT = lab.ROOT / "data/4-output"
RUNS = {"v5g": "ff_ecs_uncertainty_20261113_tests", "v5n": "ff_ecs_uncertainty_20261113_nofloor"}
STATS = ["mean_dist_ff", "std_dist_ff", "mean_dist_surfcond", "std_dist_surfcond", "n"]


def published(run):
    return OUT / run / "SIP3_SIP5_combined/for_monte_carlo/look_up_table_ff_ECs_v5_noinsitu_ln_SIP3_SIP5.csv"


@unittest.skipUnless(lab.FN_LAB.exists(), "lab table missing")
class LookUpTableParity(unittest.TestCase):
    """The look-up table of a preset equals the table that look_up_table_monte_carlo.py wrote for that run."""

    def check(self, name):
        fn = published(RUNS[name])
        if not fn.exists():
            self.skipTest(f"{fn} missing")
        p = lab.presets()[name]
        mine = lut.build(lab.evaluate(p["grouping"], p["options"]))
        ref = pd.read_csv(fn, skiprows=[1])
        self.assertEqual(len(mine), len(ref))
        m = mine.merge(ref, on=["unit_cd", "LITHOKLASSE_CD"], suffixes=("", "_ref"))
        self.assertEqual(len(m), len(ref))
        self.assertTrue((m["groepering_statistiek"].astype(str) == m["groepering_statistiek_ref"].astype(str)).all())
        self.assertTrue((m["dist_type"] == m["dist_type_ref"]).all())
        for c in STATS:
            a, b = m[c].astype(float).to_numpy(), m[c + "_ref"].astype(float).to_numpy()
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9, equal_nan=True, err_msg=c)

    def test_v5g(self):
        self.check("v5g")

    def test_v5n(self):
        self.check("v5n")


@unittest.skipUnless(lab.FN_LAB.exists(), "lab table missing")
class SampleOptions(unittest.TestCase):
    def test_floor_options(self):
        base = {"types": ["disturbed"], "sip5": True}
        v = lab.samples({**base, "ecs_floor": "value"})
        m = lab.samples({**base, "ecs_floor": "missing"})
        x = lab.samples({**base, "ecs_floor": "exclude"})
        self.assertEqual(len(v), len(m))
        self.assertEqual(int(m["ECs"].isna().sum()), int(v["floor"].sum()))
        self.assertEqual(len(x), len(v) - int(v["floor"].sum()))

    def test_exclusion_changes_statistics(self):
        p = lab.presets().get("v5g")
        if p is None:
            self.skipTest("preset missing")
        ev = lab.evaluate(p["grouping"], p["options"])
        g = next(g for g in ev["groups"] if g["level"] == "facies" and g["n"] > 5)
        ev2 = lab.evaluate(p["grouping"], {**p["options"], "excluded": g["ids"][:1]})
        g2 = next(x for x in ev2["groups"] if x["id"] == g["id"])
        self.assertEqual(g2["n"], g["n"] - 1)

    def test_suggest_returns_valid_grouping(self):
        g = lab.suggest({"types": ["disturbed", "insitu_unpaired"], "ecs_floor": "missing"})
        members = [m for k in g for m in k.split("+")]
        self.assertEqual(sorted(members), sorted(lab.LITHOS))  # every lithoclass in exactly one row
        self.assertEqual(set(g), {k for k, _, _ in lab.rows(g)})
        for litho, v in g.items():
            fac = [f for grp in v["facies"] for f in grp]
            self.assertEqual(len(fac), len(set(fac)), litho)
            self.assertTrue(set(fac) <= set(lab.FACIES_ORDER))


class PreferInSituSamples(unittest.TestCase):
    @staticmethod
    def samples_frame():
        rows = [
            (1, "disturbed", "BH1_001", 2.0, 0.1),
            (2, "insitu_paired", "BH1_001", 2.1, 0.11),
            (3, "disturbed", "BH2_002", 3.0, 0.2),
            (4, "insitu_paired", "BH2_002", np.nan, 0.21),
            (5, "disturbed", "BH3_003", 4.0, 0.3),
        ]
        return pd.DataFrame([
            {
                "id": sample_id, "type": sample_type, "twin_key": twin_key,
                "F3": ff, "E3": ecs, "sip5_used": False, "F5": np.nan, "E5": np.nan,
                "litho": "k", "strat": "NAWA", "facies": "marien", "StratLithoklasse": "k",
                "Boornummer": f"BH{sample_id}", "Sample_Nr": f"SN{sample_id}",
                "SampleTop_m": 1.0, "Plaats": "test", "X_RD_m": 0.0, "Y_RD_m": 0.0,
            }
            for sample_id, sample_type, twin_key, ff, ecs in rows
        ])

    def test_prefers_available_paired_insitu_and_falls_back_to_disturbed(self):
        with patch.object(lab, "load_lab", return_value=self.samples_frame()):
            result = lab.samples({"types": ["disturbed"], "prefer_insitu": True})

        self.assertEqual(result["id"].tolist(), [2, 3, 5])
        self.assertEqual(result["type"].tolist(), ["insitu_paired", "disturbed", "disturbed"])

    def test_without_preference_keeps_selected_types(self):
        with patch.object(lab, "load_lab", return_value=self.samples_frame()):
            result = lab.samples({"types": ["disturbed"], "prefer_insitu": False})

        self.assertEqual(result["id"].tolist(), [1, 3, 5])

    def test_manual_exclusion_of_insitu_uses_disturbed_twin(self):
        with patch.object(lab, "load_lab", return_value=self.samples_frame()):
            result = lab.samples({"types": ["disturbed"], "prefer_insitu": True, "excluded": [2]})

        self.assertIn(1, result["id"].tolist())
        self.assertTrue(result.loc[result["id"] == 2, "excluded"].item())


@unittest.skipUnless(lab.FN_LAB.exists(), "lab table missing")
class MergedLithoclasses(unittest.TestCase):
    def test_merged_row_pools_samples_and_fills_both_lithoclasses(self):
        p = lab.presets().get("v5g")
        if p is None:
            self.skipTest("preset missing")
        g = {k: v for k, v in p["grouping"].items() if k not in ("zm", "zg")}
        g["zm+zg"] = {"unit": [], "facies": [["marien"]]}
        ev = lab.evaluate(g, p["options"])
        row = next(x for x in ev["groups"] if x["id"] == "zm+zg|litho")
        single = lab.evaluate(p["grouping"], p["options"])
        nz = sum(x["n"] for x in single["groups"] if x["id"] in ("zm|litho", "zg|litho"))
        self.assertEqual(row["n"], nz)
        t = lut.build(ev)
        lab_rows = t[t["groepering_statistiek"] == "zm+zg"]
        self.assertEqual(set(lab_rows["LITHOKLASSE_CD"]), {"zm", "zg", "a"})  # a: generic statistics of zm's row
        mar = t[t["groepering_statistiek"] == "zm+zg-[marien]"]
        self.assertEqual(set(mar["LITHOKLASSE_CD"]), {"zm", "zg"})
        # gravel / shells take ECs of the row with zg, anthropogenic the row with zm
        gravel = (t["LITHOKLASSE_CD"] == "g") & (t["unit_cd"] != "WATER")
        self.assertTrue(np.allclose(t.loc[gravel, "mean_dist_surfcond"].dropna(),
                                    row["mean_log_surfcond"]))
        lt = ev["litho_tests"]
        self.assertEqual(len(lt["rows_dunn_ff"]), len(ev["rows"]))

    def test_regroup_after_merge_follows_tests(self):
        p = lab.presets().get("v5g")
        if p is None:
            self.skipTest("preset missing")
        o = p["options"]
        g = {k: v for k, v in p["grouping"].items() if k not in ("zm", "zg")}
        g["zm+zg"] = {"unit": [["NASC"]], "facies": [["marien", "eolisch"]]}  # copied groups, to be replaced
        r = lab.regroup(g, o, ["zm+zg"], "litho")["grouping"]
        s = lab.samples(o)
        u = lab.used(s)
        expect = lab.suggest_facies(u[u["litho"].isin(["zm", "zg"])], o["alpha"], o["min_n"])
        self.assertEqual(r["zm+zg"]["facies"], expect)
        for k in ("v", "k", "kz", "zf"):  # untouched rows keep their groups
            self.assertEqual(r[k], p["grouping"][k])
        # same units as the full suggestion would give for this row, given these facies groups
        cand = {}
        for k, m, gg in lab.rows(r):
            cand.update(lab.unit_candidates(s, u, k, m, gg["facies"], o["min_n"]))
        self.assertEqual(sorted(map(tuple, r["zm+zg"]["unit"])),
                         sorted(map(tuple, lab.select_units(cand, o["alpha"]).get("zm+zg", []))))

    def test_regroup_after_facies_change_keeps_facies(self):
        p = lab.presets().get("v5g")
        if p is None:
            self.skipTest("preset missing")
        g = {k: {"unit": [list(x) for x in v["unit"]], "facies": [list(x) for x in v["facies"]]}
             for k, v in p["grouping"].items()}
        g["kz"]["facies"] = [["marien", "fluviatiel", "glaciaal", "eolisch"]]
        r = lab.regroup(g, p["options"], ["kz"], "facies")
        self.assertEqual(r["grouping"]["kz"]["facies"], g["kz"]["facies"])
        self.assertTrue(any(n.startswith("kz: unit groups") for n in r["notes"]))
        self.assertEqual(r["grouping"]["zm"], g["zm"])

    def test_dunn_matches_scikit_posthocs(self):
        try:
            import scikit_posthocs as skp
        except ImportError:
            self.skipTest("scikit-posthocs missing")
        rng = np.random.default_rng(1)
        vals = [rng.normal(m, 1, n) for m, n in ((0, 12), (0.4, 20), (1.2, 9))]
        df = pd.DataFrame({"v": np.concatenate(vals), "g": np.repeat([0, 1, 2], [12, 20, 9])})
        ref = skp.posthoc_dunn(df, "v", "g", p_adjust="fdr_bh").to_numpy()
        mine = lab.dunn_fdr(vals)
        iu = np.triu_indices(3, 1)
        np.testing.assert_allclose(mine[iu], ref[iu], rtol=1e-8)


class Nomenclator(unittest.TestCase):
    NOM = {"units": {
        "NUNA": {"code": "NUNA", "name": "Formatie van Naaldwijk", "parent": None},
        "NUNAWO": {"code": "NUNAWO", "name": "Laagpakket van Wormer", "parent": "NUNA"},
        "NUNAWOBE": {"code": "NUNAWOBE", "name": "Laag van Bergen", "parent": "NUNAWO"},
    }}

    def test_lookup_exact_prefix_and_parents(self):
        import nomenclator as nm
        self.assertEqual(nm.lookup(self.NOM, "NAWO")["code"], "NUNAWO")
        self.assertTrue(nm.lookup(self.NOM, "NAWO")["exact"])
        r = nm.lookup(self.NOM, "NAWOXX")  # unknown bed -> its member
        self.assertEqual(r["code"], "NUNAWO")
        self.assertFalse(r["exact"])
        self.assertIsNone(nm.lookup(self.NOM, "PZ"))
        m = nm.for_lab(self.NOM, ["NAWOBE", "PZ", None])
        self.assertEqual([p["code"] for p in m["NAWOBE"]["parents"]], ["NUNAWO", "NUNA"])
        self.assertNotIn("PZ", m)

    def test_rank(self):
        import nomenclator as nm
        self.assertEqual(nm.rank_of("Laagpakket van Wormer"), "laagpakket")
        self.assertEqual(nm.rank_of("Laag van Bergen"), "laag")
        self.assertEqual(nm.rank_of("Formatie van Peize"), "formatie")

    @unittest.skipUnless(lab.FN_LAB.exists(), "lab table missing")
    def test_cache_covers_lab_codes(self):
        import nomenclator as nm
        nom = nm.load()
        if nom is None:
            self.skipTest("nomenclator cache missing (run nomenclator.py)")
        codes = set(lab.load_lab()["strat"].dropna())
        self.assertEqual(codes - set(nm.for_lab(nom, codes)), set())


def frames_available():
    try:
        import frames as fr
        return all((fr.FRAME_DIR / f"{ab}_{k}_nmc{fr.N_MC}.npz").exists() for ab in fr.AREAS.values()
                   for k in ("lines", "val"))
    except Exception:  # noqa: BLE001
        return False


@unittest.skipUnless(frames_available() and published(RUNS["v5g"]).exists(), "frames or published tables missing")
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import engine as en
        cls.en = en
        cls.f = en.load_frame("noord-holland", "val")
        t = lut.build(lab.evaluate(**{k: lab.presets()["v5g"][k] for k in ("grouping", "options")}))
        cls.luts = lut.split(t)

    def test_numba_matches_numpy(self):
        a = self.en.ecw(self.f, self.luts)
        b = self.en.ecw_numpy(self.f, self.luts)
        self.assertTrue((np.isnan(a) == np.isnan(b)).all())
        np.testing.assert_allclose(a, b, rtol=2e-3, atol=2e-3, equal_nan=True)
        sa = self.en.summary(self.f, a, a.shape[1])
        sb = self.en.summary_numpy(self.f, a)
        np.testing.assert_allclose(sa, sb, rtol=1e-4, equal_nan=True)

    def test_deterministic_and_progressive(self):
        a = self.en.ecw(self.f, self.luts)
        b = self.en.ecw(self.f, self.luts, n_mc=50)
        b = self.en.ecw(self.f, self.luts, n_mc=self.f.n_mc, out=b, j0=50)
        np.testing.assert_array_equal(a, b)

    def test_unchanged_rows_unchanged_draws(self):
        """Common random numbers: changing one group leaves layers without that group exactly as they were."""
        t = pd.concat([self.luts["g"], self.luts["r"]])
        t2 = t.copy()
        m = t2["groepering_statistiek"] == "zm-[marien]"
        t2.loc[m, "mean_dist_ff"] += 0.3
        l2 = lut.split(t2)
        a = self.en.ecw(self.f, self.luts)
        b = self.en.ecw(self.f, l2)
        same = np.isclose(a, b, equal_nan=True).all(1)
        self.assertTrue(same.any() and not same.all())


if __name__ == "__main__":
    unittest.main()
