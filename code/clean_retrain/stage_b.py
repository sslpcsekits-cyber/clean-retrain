"""Stage B: dual-context promotion gate (runs AFTER retraining; needs labels)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np

# A scorer takes (model, X, y) and returns the task metric m.
Scorer = Callable[[object, object, np.ndarray], float]


@dataclass
class StageBConfig:
    q_min: float                    # absolute floor, in direction-normalised units
    kappa: float                    # tolerance vs incumbent (canonical context)
    gamma: float                    # max |CVG|
    higher_is_better: bool = True   # False for MAE, RMSE, log-loss ...


@dataclass
class StageBResult:
    promote: bool
    q_candidate_canonical: float
    q_candidate_production: Optional[float]
    q_incumbent_canonical: float
    cvg: Optional[float]
    abs_cvg: Optional[float]
    absorption_cost_estimate: Optional[float]
    reasons: list

    def to_dict(self) -> dict:
        return asdict(self)


def q(metric_value: float, higher_is_better: bool) -> float:
    """Direction-normalised score: higher is always better."""
    return metric_value if higher_is_better else -metric_value


def run_stage_b(
    stage_a_decision: str,
    candidate, incumbent, scorer: Scorer,
    X_val_canonical, X_val_production, y_val: np.ndarray,
    cfg: StageBConfig,
    reference_candidate_canonical=None,
) -> StageBResult:
    """Gate a candidate.

    stage_a_decision == "raw":   candidate trained on production features; all three conditions.
    stage_a_decision == "mixed": candidate trained AND served on canonical features; CVG not used.
    Any other decision must never reach Stage B.
    """
    if stage_a_decision not in ("raw", "mixed"):
        raise ValueError(f"Stage B must not run after Stage A decision '{stage_a_decision}'")
    hib = cfg.higher_is_better
    qc = q(scorer(candidate, X_val_canonical, y_val), hib)
    qi = q(scorer(incumbent, X_val_canonical, y_val), hib)
    reasons = []
    ok = True
    if qc < cfg.q_min:
        ok = False; reasons.append(f"canonical score {qc:.4f} < q_min {cfg.q_min}")
    if qc < qi - cfg.kappa:
        ok = False; reasons.append(f"canonical score {qc:.4f} < incumbent {qi:.4f} - kappa")
    qp = cvg = None
    if stage_a_decision == "raw":
        qp = q(scorer(candidate, X_val_production, y_val), hib)
        cvg = qp - qc
        if abs(cvg) > cfg.gamma:
            ok = False; reasons.append(f"|CVG| {abs(cvg):.4f} > gamma {cfg.gamma}")
    ac = None
    if reference_candidate_canonical is not None:
        ac = q(scorer(reference_candidate_canonical, X_val_canonical, y_val), hib) - qc
    return StageBResult(ok, qc, qp, qi, cvg, None if cvg is None else abs(cvg), ac,
                        reasons or ["all conditions met"])
