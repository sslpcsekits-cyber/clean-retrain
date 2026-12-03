"""Tests for the Route 2 simulator (small synthetic streams, about one minute in total)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clean_retrain import FeatureSpec, StageAConfig, run_stage_a
from clean_retrain.stage_a import _psi
from experiments.analyze import holm, mcnemar_greater, wilson
from experiments.data import synthetic_stream
from experiments.pipeline import FaultSpec, Pipeline
from experiments.simulate import SimConfig, run_all_loops

CFG = SimConfig(train_rows_per_batch=600, replay_rows=600)


def by_loop(rows):
    return {r["loop"]: r for r in rows}


class TestPipelineFaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st = synthetic_stream(T=6, rows=400, seed=0)
        cls.p = Pipeline(cls.st.spec).fit(cls.st.init_raw)
        cls.tables = cls.p.build_tables([cls.st.init_raw] + cls.st.batches)
        cls.raw = cls.st.batches[2]
        cls.clean = cls.p.transform(cls.raw, cls.tables)

    def fault(self, kind, targets, sev=1.0):
        return self.p.transform(self.raw, self.tables, FaultSpec(kind, sev, targets, 0, 0), 2)

    def test_swap_swaps_both_columns(self):
        X = self.fault("F3", ("bytes_out", "duration"))
        np.testing.assert_allclose(X["bytes_out"], self.clean["duration"])
        np.testing.assert_allclose(X["duration"], self.clean["bytes_out"])

    def test_scale_partial_severity(self):
        X = self.fault("F1", ("bytes_out",), 0.2)
        share = (X["bytes_out"] != self.clean["bytes_out"]).mean()
        self.assertTrue(0.1 < share < 0.3)

    def test_permutation_keeps_valid_codes(self):
        X = self.fault("F2", ("protocol",))
        self.assertTrue(set(X["protocol"]) <= set(self.p.vocab_["protocol"]) | {"other"})
        self.assertFalse(X["protocol"].equals(self.clean["protocol"]))

    def test_serving_fault_spares_training_path(self):
        f = FaultSpec("F6", 1.0, ("protocol",), 0, 0)
        tr = self.p.transform(self.raw, self.tables, f, 2, path="training")
        self.assertTrue(tr["protocol"].equals(self.clean["protocol"]))

    def test_deterministic_rows(self):
        a, b = self.fault("F1", ("bytes_out",), 0.5), self.fault("F1", ("bytes_out",), 0.5)
        self.assertTrue(a.equals(b))


class TestMonitorFixes(unittest.TestCase):
    def test_low_cardinality_psi_is_stable(self):
        ref = pd.Series(np.repeat([3.64, 3.69, 3.86], 300))
        cur = pd.Series(np.repeat([3.65, 3.70, 3.85], 300))
        self.assertLess(_psi(cur, ref, "numeric", 10), 0.01)

    def test_raw_aggregate_max(self):
        rng = np.random.default_rng(0)
        mk = lambda s: pd.DataFrame({"record_key": [f"r{i}" for i in range(2000)],
                                     **{f"x{j}": rng.normal(s if j == 0 else 0, 1, 2000) for j in range(8)}})
        ref, cur = mk(0.0), mk(1.0)
        specs = [FeatureSpec(f"x{j}", "numeric") for j in range(8)]
        w = run_stage_a(cur, cur, ref, specs, StageAConfig(0.01, 0.2), ["v"], ["v"])
        m = run_stage_a(cur, cur, ref, specs, StageAConfig(0.01, 0.2, raw_aggregate="max"), ["v"], ["v"])
        self.assertEqual(w.decision, "none")     # one shifted feature among eight: mean stays below tau
        self.assertEqual(m.decision, "raw")      # matches a monitor that alarms on any feature


class TestSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st = synthetic_stream(T=16, rows=600, seed=1, drift_from=8)

    def test_b0_absorbs_and_clean_blocks_scaling_fault(self):
        r = by_loop(run_all_loops(self.st, "F1", 1.0, "lr", "fault_only", 2, CFG))
        self.assertTrue(r["B0"]["SFA"])
        self.assertFalse(r["CLEAN-A+B+C"]["SFA"])
        self.assertTrue(r["CLEAN-A+B+C"]["BR"])
        self.assertTrue(r["CLEAN-A+B+C"]["CAR"])

    def test_source_fault_negative_control(self):
        r = by_loop(run_all_loops(self.st, "N1", 1.0, "lr", "fault_only", 2, CFG))
        self.assertTrue(r["CLEAN-A+B+C"]["CAR"])            # raw contracts catch it
        self.assertFalse(r["CLEAN-A+B+C-noRC"]["CAR"])      # replay alone cannot
        self.assertEqual(r["CLEAN-A+B+C-noRC"]["SFA"], r["B0"]["SFA"])

    def test_lineage_heuristic_blocks_approved_change(self):
        r = by_loop(run_all_loops(self.st, "none", 1.0, "lr", "approved_change", 2, CFG))
        self.assertGreater(r["B2"]["legit_blocked"], 0)
        self.assertEqual(r["CLEAN-A+B+C"]["legit_blocked"], 0)

    def test_sensitivity_base_variant_reproduces_main_loop(self):
        from experiments.simulate import SENS_LOOPS
        main = by_loop(run_all_loops(self.st, "F1", 1.0, "lr", "fault_only", 2, CFG,
                                     loops=["B0", "CLEAN-A+B+C"]))
        sens = by_loop(run_all_loops(self.st, "F1", 1.0, "lr", "fault_only", 2, CFG, loops=SENS_LOOPS))
        drop = lambda r: {k: v for k, v in r.items() if k not in ("loop", "secs", "stage_a_secs")}
        self.assertEqual(drop(sens["CLEAN-A+B+C|k=2|c=2|rc=1"]), drop(main["CLEAN-A+B+C"]))
        self.assertEqual(drop(sens["B0"]), drop(main["B0"]))
        self.assertEqual(main["B0"]["SFA"], main["B0"]["SFA_H5"])
        self.assertEqual(len(SENS_LOOPS), 8)

    def test_no_change_has_no_triggers(self):
        r = by_loop(run_all_loops(self.st, "none", 1.0, "lr", "no_change", 2, CFG))
        self.assertEqual(r["B0"]["n_triggers"], 0)


class TestStatistics(unittest.TestCase):
    def test_wilson(self):
        p, lo, hi = wilson(5, 10)
        self.assertAlmostEqual(p, 0.5)
        self.assertTrue(0.2 < lo < 0.3 and 0.7 < hi < 0.8)

    def test_mcnemar_one_sided(self):
        r = mcnemar_greater([(True, False)] * 10 + [(False, True)] * 1 + [(True, True)] * 5)
        self.assertLess(r["p"], 0.01)
        self.assertGreater(mcnemar_greater([(False, True)] * 10)["p"], 0.99)

    def test_load_keeps_datasets_apart_and_drops_true_duplicates(self):
        import json, tempfile, os
        from experiments.analyze import load
        d = tempfile.mkdtemp()
        row = {"config_key": "F1|0.2|lr|fault_only|0", "loop": "B0"}
        with open(os.path.join(d, "a.jsonl"), "w") as f:
            f.write(json.dumps({**row, "dataset": "cic_ids2017"}) + "\n")
            f.write(json.dumps({**row, "dataset": "cic_ids2017"}) + "\n")     # true duplicate
        with open(os.path.join(d, "b.jsonl"), "w") as f:
            f.write(json.dumps({**row, "dataset": "acs_income"}) + "\n")      # same key, other dataset
        rows = load([os.path.join(d, "b.jsonl"), os.path.join(d, "a.jsonl")])
        self.assertEqual(sorted(r["dataset"] for r in rows), ["acs_income", "cic_ids2017"])

    def test_queue_part_sizes_and_partial_files(self):
        import tempfile, os
        from experiments.run_queue import expected_configs, done_configs
        self.assertEqual([expected_configs(p) for p in range(4)], [73, 73, 72, 72])
        d = tempfile.mkdtemp()
        f = os.path.join(d, "x.jsonl")
        with open(f, "w") as h:
            h.write('{"config_key": "a", "loop": "B0"}\n{"config_key": "a", "loop": "C"}\n{"config_key": "b"')
        self.assertEqual(done_configs(f), 1)          # the cut-off last line is ignored

    def test_bootstrap_does_not_depend_on_input_order(self):
        from experiments.analyze import boot
        v = [0.3, -0.1, 2.5, 0.0, 0.7, 1.1, -0.4, 0.2]
        self.assertEqual(boot(v), boot(list(reversed(v))))

    def test_holm(self):
        adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)


if __name__ == "__main__":
    unittest.main()


class TestLoaders(unittest.TestCase):
    """Loaders on small fake files with the real column names (the real data is not in the package)."""

    def test_cic_loader(self):
        import tempfile
        from experiments.data import load_cic_ids2017
        rng = np.random.default_rng(0)
        d = tempfile.mkdtemp()
        for day in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
            n = 400
            lab = np.where(rng.random(n) < (0.0 if day == "Monday" else 0.3), "DoS Hulk", "BENIGN")
            lab[:5] = "DoS Hulk - Attempted"
            pd.DataFrame({"Flow ID": range(n), " Src IP": "1.2.3.4", " Dst IP": "5.6.7.8", " Src Port": 1234,
                          " Dst Port": rng.choice([80, 443, 8080, 50000], n), " Protocol": rng.choice([6, 17], n),
                          " Timestamp": "2017-07-03 09:00:00", " Flow Duration": rng.exponential(1e5, n),
                          " Total Fwd Packets": rng.integers(1, 50, n), "Total Length of Fwd Packets": rng.integers(0, 9000, n),
                          " Flow Bytes/s": np.where(rng.random(n) < 0.01, np.inf, rng.exponential(1e3, n)),
                          " Label": lab}).to_csv(f"{d}/{day}-WorkingHours.pcap_ISCX.csv", index=False)
        st = load_cic_ids2017(d, T=6, rows_per_batch=200, init_rows=600)
        self.assertEqual(len(st.batches), 6)
        self.assertIn("flow_duration", st.spec.numeric)
        self.assertNotIn("src_port", st.spec.numeric)
        self.assertEqual(st.spec.ratio, ("total_length_of_fwd_packets", "total_fwd_packets"))
        allb = pd.concat(st.batches)
        self.assertFalse(np.isinf(allb["flow_bytes_s"]).any())
        self.assertEqual(set(allb["label"]), {0, 1})
        p = Pipeline(st.spec).fit(st.init_raw)
        X = p.transform(st.batches[0], p.build_tables([st.init_raw] + st.batches))
        self.assertFalse(X[p.features()].isna().any().any())

    def test_acs_loader_with_fake_folktables(self):
        import types
        rng = np.random.default_rng(0)

        class Src:
            def __init__(self, survey_year, **kw):
                self.year = int(survey_year)

            def get_data(self, states, download):
                return self.year

        def to_pandas(year):
            n = 500
            X = pd.DataFrame({"AGEP": rng.integers(18, 80, n).astype(float), "WKHP": rng.integers(1, 80, n).astype(float),
                              **{c: rng.integers(1, 9, n).astype(float) for c in
                                 ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"]}})
            return X, pd.DataFrame({"PINCP": rng.random(n) < 0.4}), None

        fake = types.ModuleType("folktables")
        fake.ACSDataSource = Src
        fake.ACSIncome = types.SimpleNamespace(df_to_pandas=to_pandas)
        sys.modules["folktables"] = fake
        try:
            from experiments.data import load_acs_income
            st = load_acs_income(batches_per_year=8)
        finally:
            del sys.modules["folktables"]
        self.assertEqual(len(st.batches), 32)
        self.assertEqual(sorted({int(b["period"].iloc[0]) for b in st.batches}), [1, 2, 3, 4])
        p = Pipeline(st.spec).fit(st.init_raw)
        X = p.transform(st.batches[0], p.build_tables([st.init_raw] + st.batches))
        self.assertFalse(X[p.features()].isna().any().any())
