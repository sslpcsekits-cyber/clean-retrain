import sys, unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "examples"))

from clean_retrain import (FeatureSpec, PipelineVersion, StageAConfig, StageBConfig,
                           calibrate_from_self_replay, choose_baseline, event_key,
                           replay_sample_size, run_stage_a, run_stage_b)
from clean_retrain import faults
from synthetic_pipeline import CanonicalPipeline, make_raw

V = ["s3://raw/b1?versionId=1"]


def specs():
    return [FeatureSpec("duration", "numeric", "critical", 1e-9, 1e-9),
            FeatureSpec("bytes_out", "numeric", "critical", 1e-9, 1e-9),
            FeatureSpec("packets", "numeric", "standard", 1e-9, 1e-9),
            FeatureSpec("bytes_per_packet", "numeric", "standard", 1e-9, 1e-9),
            FeatureSpec("protocol", "categorical", "standard"),
            FeatureSpec("port_bucket", "categorical", "standard")]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref_raw = make_raw(4000, seed=1)
        cls.pipe = CanonicalPipeline().fit(cls.ref_raw)
        cls.ref = cls.pipe.transform(cls.ref_raw)
        cls.raw = make_raw(3000, seed=2)
        cls.canon = cls.pipe.transform(cls.raw)
        cls.cfg = StageAConfig(batch_threshold=0.01, raw_threshold=0.2, k_min=2, r_min=25)

    def a(self, prod, canon=None, ref=None, pv=V, cv=V):
        return run_stage_a(prod, self.canon if canon is None else canon,
                           self.ref if ref is None else ref, specs(), self.cfg, pv, cv)


class TestVersioning(unittest.TestCase):
    def test_rejects_mutable_tag(self):
        with self.assertRaises(ValueError):
            PipelineVersion("v1", "abc", "latest", "c", "s3://b/k?versionId=1")

    def test_rejects_unpinned_s3(self):
        with self.assertRaises(ValueError):
            PipelineVersion("v1", "abc", "sha256:aa", "c", "s3://b/k")

    def test_event_key_deterministic(self):
        v = PipelineVersion("v1", "abc", "sha256:aa", "c", "s3://b/k?versionId=1")
        self.assertEqual(event_key("al", ["x", "y"], v), event_key("al", ["y", "x"], v))


class TestStageA(Base):
    def test_identical_is_none(self):
        r = self.a(self.canon.copy())
        self.assertEqual(r.decision, "none"); self.assertEqual(r.d_pipe, 0.0)

    def test_f1_on_critical_blocks(self):
        r = self.a(faults.f1_scale(self.canon, "bytes_out"))
        self.assertEqual(r.decision, "transformation"); self.assertIn("bytes_out", r.critical_hits)

    def test_single_noisy_standard_feature_does_not_block(self):
        r = self.a(faults.f1_scale(self.canon, "packets", frac=0.05))
        self.assertTrue(r.pdr["packets"] > 0)
        self.assertEqual(r.decision, "none")  # k_min=2, packets is not critical

    def test_f2_two_standard_features_blocks(self):
        p = faults.f2_permute_codes(faults.f2_permute_codes(self.canon, "protocol"), "port_bucket")
        self.assertEqual(self.a(p).decision, "transformation")

    def test_f4_zero_impute_blocks(self):
        mask = self.raw["duration"].isna().to_numpy()
        self.assertEqual(self.a(faults.f4_zero_impute(self.canon, "duration", mask)).decision,
                         "transformation")

    def test_object_version_mismatch_fails_closed(self):
        r = self.a(self.canon.copy(), pv=["s3://raw/b1?versionId=2"])
        self.assertEqual(r.decision, "replay_invalid")

    def test_dropped_rows_count_as_divergent(self):
        r = self.a(self.canon.iloc[: len(self.canon) // 2].copy())
        self.assertEqual(r.decision, "transformation")
        self.assertAlmostEqual(r.pdr["duration"], 0.5, places=2)

    def test_world_shift_is_raw(self):
        raw = make_raw(3000, seed=3, shift=0.8); c = self.pipe.transform(raw)
        self.assertEqual(self.a(c.copy(), canon=c).decision, "raw")

    def test_source_fault_n1_is_not_detected_by_replay(self):
        raw = faults.n1_raw_unit_change(make_raw(3000, seed=4), "bytes_out")
        c = self.pipe.transform(raw)
        self.assertEqual(self.a(c.copy(), canon=c).decision, "raw")  # negative control

    def test_mixed(self):
        raw = make_raw(3000, seed=5, shift=0.8); c = self.pipe.transform(raw)
        self.assertEqual(self.a(faults.f1_scale(c, "bytes_out"), canon=c).decision, "mixed")

    def test_evidence_hash_stable(self):
        self.assertEqual(self.a(self.canon.copy()).evidence_hash, self.a(self.canon.copy()).evidence_hash)


class Const:
    def __init__(self, v): self.v = v


def scorer(model, X, y):
    return model.v[X]


class TestStageB(unittest.TestCase):
    cfg = StageBConfig(q_min=0.7, kappa=0.02, gamma=0.05)

    def test_rejects_large_cvg(self):
        cand = Const({"C": 0.71, "P": 0.90}); inc = Const({"C": 0.72})
        r = run_stage_b("raw", cand, inc, scorer, "C", "P", np.array([]), self.cfg)
        self.assertFalse(r.promote); self.assertAlmostEqual(r.cvg, 0.19)

    def test_accepts_consistent_candidate(self):
        cand = Const({"C": 0.80, "P": 0.81}); inc = Const({"C": 0.78})
        self.assertTrue(run_stage_b("raw", cand, inc, scorer, "C", "P", np.array([]), self.cfg).promote)

    def test_lower_is_better_metric(self):
        cfg = StageBConfig(q_min=-0.5, kappa=0.02, gamma=0.05, higher_is_better=False)
        cand = Const({"C": 0.30, "P": 0.10}); inc = Const({"C": 0.31})   # MAE
        r = run_stage_b("raw", cand, inc, scorer, "C", "P", np.array([]), cfg)
        self.assertAlmostEqual(r.cvg, 0.20); self.assertFalse(r.promote)

    def test_never_after_transformation(self):
        with self.assertRaises(ValueError):
            run_stage_b("transformation", Const({}), Const({}), scorer, "C", "P", np.array([]), self.cfg)


class TestStageCAndSizing(unittest.TestCase):
    def test_baseline_rule(self):
        build = lambda x: ("new", x)
        self.assertEqual(choose_baseline("raw", True, "canon", "old", build), ("new", "canon"))
        for d, ok in (("raw", False), ("mixed", True), ("transformation", True), ("none", True)):
            self.assertEqual(choose_baseline(d, ok, "canon", "old", build), "old")

    def test_sample_size(self):
        n = replay_sample_size(phi_min=0.05, eps=0.01, beta=0.001, r_min=25, n_max=100000)
        self.assertGreaterEqual(n, 25 / 0.05)
        with self.assertRaises(ValueError):
            replay_sample_size(phi_min=0.012, eps=0.01, beta=0.001, r_min=25, n_max=10000)


class TestCalibration(Base):
    def test_deterministic_self_replay_gives_zero_eps(self):
        pairs = [(self.pipe.transform(self.raw), self.pipe.transform(self.raw)) for _ in range(3)]
        new, summary = calibrate_from_self_replay(pairs, specs())
        self.assertTrue(all(v["eps"] == 0.0 for v in summary.values()))

    def test_noise_raises_tolerance(self):
        rng = np.random.default_rng(0)
        a = self.pipe.transform(self.raw); b = a.copy()
        b["bytes_out"] = b["bytes_out"] * (1 + rng.normal(0, 1e-9, len(b)))
        new, summary = calibrate_from_self_replay([(a, b)], specs())
        self.assertGreater(summary["bytes_out"]["rel_tol"], 0)
        self.assertEqual(summary["bytes_out"]["eps"], 0.0)


if __name__ == "__main__":
    unittest.main()
