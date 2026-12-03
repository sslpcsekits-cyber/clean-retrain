"""Smoke test on SYNTHETIC data: conventional loop (B0) vs CLEAN-Retrain on one alarm.

This is a wiring check, not an experiment. It does not produce results for the paper.
Run: python examples/demo_b0_vs_clean.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "examples"))

from clean_retrain import (FeatureSpec, StageAConfig, StageBConfig, choose_baseline,
                           run_stage_a, run_stage_b)
from clean_retrain import faults
from synthetic_pipeline import CanonicalPipeline, make_raw, to_model_matrix

SPECS = [FeatureSpec("duration", "numeric", "critical", 1e-9, 1e-9),
         FeatureSpec("bytes_out", "numeric", "critical", 1e-9, 1e-9),
         FeatureSpec("packets", "numeric", "standard", 1e-9, 1e-9),
         FeatureSpec("bytes_per_packet", "numeric", "standard", 1e-9, 1e-9),
         FeatureSpec("protocol", "categorical", "standard"),
         FeatureSpec("port_bucket", "categorical", "standard")]
CFG_A = StageAConfig(batch_threshold=0.01, raw_threshold=0.2, k_min=2, r_min=25)
CFG_B = StageBConfig(q_min=0.6, kappa=0.02, gamma=0.05)


def fit(X, y):
    return LogisticRegression(max_iter=2000).fit(to_model_matrix(X), y)


def auc(model, X, y):
    return roc_auc_score(y, model.predict_proba(to_model_matrix(X))[:, 1])


ref_raw = make_raw(6000, seed=1)
canon = CanonicalPipeline().fit(ref_raw)
incumbent = fit(canon.transform(ref_raw), ref_raw["label"])

scenarios = {
    "F1 fault (bytes_out x1000), no world change": (make_raw(6000, seed=2), lambda X: faults.f1_scale(X, "bytes_out")),
    "Genuine world shift, no fault": (make_raw(6000, seed=3, shift=0.6), lambda X: X),
}
for name, (raw, inject) in scenarios.items():
    train, val = raw.iloc[:4000], raw.iloc[4000:]
    Xc_tr, Xc_val = canon.transform(train), canon.transform(val)
    Xp_tr, Xp_val = inject(Xc_tr), inject(Xc_val)
    y_tr, y_val = train["label"].to_numpy(), val["label"].to_numpy()
    cand = fit(Xp_tr, y_tr)

    # B0: validate on production split, compare with incumbent on the SAME production split.
    b0_accept = auc(cand, Xp_val, y_val) >= CFG_B.q_min and auc(cand, Xp_val, y_val) >= auc(incumbent, Xp_val, y_val)

    a = run_stage_a(Xp_tr, Xc_tr, canon.transform(ref_raw), SPECS, CFG_A, ["v1"], ["v1"])
    if a.decision in ("raw", "mixed"):
        model = cand if a.decision == "raw" else fit(Xc_tr, y_tr)
        b = run_stage_b(a.decision, model, incumbent, auc, Xc_val, Xp_val, y_val, CFG_B)
        clean = "PROMOTE" if b.promote else f"REJECT ({'; '.join(b.reasons)})"
    else:
        clean = "BLOCKED before retraining" if a.decision == "transformation" else a.decision
    baseline = choose_baseline(a.decision, True, "canonical-train-features", "previous-baseline", lambda x: x)
    print(f"\n== {name}")
    print(f"  B0 conventional: {'ACCEPT' if b0_accept else 'REJECT'} "
          f"(incumbent AUC on production split {auc(incumbent, Xp_val, y_val):.3f}, "
          f"candidate {auc(cand, Xp_val, y_val):.3f}; baseline regenerated from production features)")
    print(f"  CLEAN Stage A:   {a.decision}  [{a.reason}]")
    print(f"  CLEAN outcome:   {clean}; baseline = {baseline}")
    ll = lambda m, X: log_loss(y_val, m.predict_proba(to_model_matrix(X))[:, 1])
    print(f"  Fix-time view:   candidate on canonical features: AUC {auc(cand, Xc_val, y_val):.3f}, "
          f"log-loss {ll(cand, Xc_val):.3f} (vs {ll(cand, Xp_val):.3f} on production features)")
