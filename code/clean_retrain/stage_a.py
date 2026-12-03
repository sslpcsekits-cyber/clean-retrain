"""Stage A: paired replay triage (label-free, runs BEFORE retraining).

Both feature frames must already be mapped to the common semantic namespace:
one column per semantic feature id (one-hot groups decoded back to a category),
plus a stable record-key column that identifies the raw record each row came from.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

CRITICAL, STANDARD, OPERATIONAL, DECLARED = "critical", "standard", "operational", "declared"
DECISIONS = ("none", "transformation", "raw", "mixed", "replay_invalid")


@dataclass
class FeatureSpec:
    name: str
    kind: str                      # "numeric" or "categorical"
    feature_class: str = STANDARD  # critical | standard | operational | declared
    abs_tol: float = 0.0           # numeric: absolute tolerance a_j
    rel_tol: float = 0.0           # numeric: relative tolerance rho_j
    eps: float = 0.0               # PDR threshold epsilon_j (from self-replay)
    eps_crit: Optional[float] = None  # threshold for critical features (defaults to eps)

    def __post_init__(self) -> None:
        if self.kind not in ("numeric", "categorical"):
            raise ValueError(f"{self.name}: kind must be numeric or categorical")
        if self.feature_class not in (CRITICAL, STANDARD, OPERATIONAL, DECLARED):
            raise ValueError(f"{self.name}: unknown feature_class {self.feature_class}")


@dataclass
class StageAConfig:
    batch_threshold: float          # varepsilon, on weighted D_pipe
    raw_threshold: float            # tau, on D_raw (use the production monitor's threshold)
    k_min: int = 2                  # minimum number of divergent features for clause 1
    r_min: int = 25                 # minimum number of differing rows for a feature to count
    weights: Optional[Dict[str, float]] = None  # default: uniform (recommended)
    key_column: str = "record_key"
    psi_bins: int = 10
    raw_aggregate: str = "weighted"  # "weighted": D_raw > tau; "max": any feature's PSI > tau,
                                     # which matches a monitor that alarms on any single feature


@dataclass
class StageAResult:
    decision: str
    pdr: Dict[str, float] = field(default_factory=dict)
    differing_rows: Dict[str, int] = field(default_factory=dict)
    divergent_features: List[str] = field(default_factory=list)
    critical_hits: List[str] = field(default_factory=list)
    d_pipe: float = 0.0
    d_raw: float = 0.0
    psi_raw: Dict[str, float] = field(default_factory=dict)
    g_pipe: bool = False
    n_rows: int = 0
    reason: str = ""
    evidence_hash: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- comparisons
def _numeric_diff(p: pd.Series, c: pd.Series, a: float, rho: float) -> np.ndarray:
    p = pd.to_numeric(p, errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(c, errors="coerce").to_numpy(dtype=float)
    p_na, c_na = np.isnan(p), np.isnan(c)
    miss_mismatch = p_na ^ c_na
    both = ~p_na & ~c_na
    tol = np.maximum(a, rho * np.abs(np.where(both, c, 0.0)))
    val_diff = np.zeros_like(both)
    val_diff[both] = np.abs(p[both] - c[both]) > tol[both]
    return miss_mismatch | val_diff


def _categorical_diff(p: pd.Series, c: pd.Series) -> np.ndarray:
    p_na, c_na = p.isna().to_numpy(), c.isna().to_numpy()
    neq = p.astype(str).to_numpy() != c.astype(str).to_numpy()
    return (p_na ^ c_na) | (~p_na & ~c_na & neq)


def _psi(cur: pd.Series, ref: pd.Series, kind: str, bins: int) -> float:
    eps = 1e-6
    if kind == "numeric":
        r = pd.to_numeric(ref, errors="coerce").dropna()
        x = pd.to_numeric(cur, errors="coerce").dropna()
        if len(r) == 0 or len(x) == 0:
            return 0.0
        u = np.unique(r)
        if len(u) <= bins:
            # low-cardinality numeric feature (e.g. a value joined from a small lookup table):
            # bin edges midway between the reference values, so a tiny change of a value does not
            # move every record into a different bin
            if len(u) < 2:
                return 0.0
            edges = np.concatenate(([-np.inf], (u[:-1] + u[1:]) / 2, [np.inf]))
        else:
            edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
            if len(edges) < 2:
                return 0.0
            edges[0], edges[-1] = -np.inf, np.inf
        rp = np.histogram(r, edges)[0] / len(r)
        xp = np.histogram(x, edges)[0] / len(x)
    else:
        cats = sorted(set(ref.dropna().astype(str)) | set(cur.dropna().astype(str)))
        rp = ref.dropna().astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        xp = cur.dropna().astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    rp, xp = rp + eps, xp + eps
    return float(np.sum((xp - rp) * np.log(xp / rp)))


def _hash(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------- main entry
def run_stage_a(
    prod: pd.DataFrame,
    canon: pd.DataFrame,
    canon_reference: pd.DataFrame,
    specs: List[FeatureSpec],
    cfg: StageAConfig,
    prod_object_versions: List[str],
    canon_object_versions: List[str],
    canon_current_full: Optional[pd.DataFrame] = None,
) -> StageAResult:
    """Compare production and canonical features computed from the SAME raw records.

    canon_reference: canonical features of the incumbent's raw training window (for D_raw).
    canon_current_full: canonical features of the whole batch for D_raw (defaults to `canon`).
    """
    key = cfg.key_column

    # Pairing invariant: identical raw object versions, unique keys. Otherwise fail closed.
    if sorted(prod_object_versions) != sorted(canon_object_versions):
        return _finish(StageAResult("replay_invalid", reason="raw object versions differ between replay jobs"))
    for name, df in (("production", prod), ("canonical", canon)):
        if key not in df.columns or df[key].duplicated().any():
            return _finish(StageAResult("replay_invalid", reason=f"{name} output lacks unique {key}"))

    # Align on canonical keys; rows dropped by production count as divergent everywhere.
    p = canon[[key]].merge(prod, on=key, how="left", indicator=True)
    dropped = (p["_merge"] == "left_only").to_numpy()
    c = canon.set_index(key).loc[p[key]].reset_index()
    n = len(c)
    if n == 0:
        return _finish(StageAResult("replay_invalid", reason="empty replay sample"))

    decision_feats = [s for s in specs if s.feature_class in (CRITICAL, STANDARD)]
    if not decision_feats:
        raise ValueError("no critical/standard features to decide on")
    w = cfg.weights or {s.name: 1.0 for s in decision_feats}
    wsum = sum(w.get(s.name, 0.0) for s in decision_feats)
    if wsum <= 0:
        raise ValueError("weights over decision features must be positive")

    res = StageAResult("none", n_rows=n)
    for s in specs:
        if s.name not in c.columns:
            raise ValueError(f"canonical output lacks namespace feature {s.name}")
        if s.name not in p.columns:          # schema divergence
            diff = np.ones(n, dtype=bool)
        elif s.kind == "numeric":
            diff = _numeric_diff(p[s.name], c[s.name], s.abs_tol, s.rel_tol)
        else:
            diff = _categorical_diff(p[s.name], c[s.name])
        diff = diff | dropped
        res.pdr[s.name] = float(diff.mean())
        res.differing_rows[s.name] = int(diff.sum())

    for s in decision_feats:
        enough_rows = res.differing_rows[s.name] >= cfg.r_min
        if res.pdr[s.name] > s.eps and enough_rows:
            res.divergent_features.append(s.name)
        thr = s.eps if s.eps_crit is None else s.eps_crit
        if s.feature_class == CRITICAL and res.pdr[s.name] > thr and enough_rows:
            res.critical_hits.append(s.name)

    res.d_pipe = sum(w.get(s.name, 0.0) * res.pdr[s.name] for s in decision_feats) / wsum
    clause1 = res.d_pipe > cfg.batch_threshold and len(res.divergent_features) >= cfg.k_min
    res.g_pipe = bool(clause1 or res.critical_hits)

    cur = canon if canon_current_full is None else canon_current_full
    res.psi_raw = {s.name: _psi(cur[s.name], canon_reference[s.name], s.kind, cfg.psi_bins)
                   for s in decision_feats}
    res.d_raw = sum(w.get(n, 0.0) * v for n, v in res.psi_raw.items()) / wsum
    if cfg.raw_aggregate == "max":
        raw_high = max(res.psi_raw.values()) > cfg.raw_threshold
    elif cfg.raw_aggregate == "weighted":
        raw_high = res.d_raw > cfg.raw_threshold
    else:
        raise ValueError("raw_aggregate must be 'weighted' or 'max'")

    res.decision = {(False, False): "none", (True, False): "transformation",
                    (False, True): "raw", (True, True): "mixed"}[(res.g_pipe, raw_high)]
    res.reason = (f"g_pipe={res.g_pipe} (d_pipe={res.d_pipe:.4f}, divergent={res.divergent_features}, "
                  f"critical={res.critical_hits}); d_raw={res.d_raw:.4f} vs tau={cfg.raw_threshold}")
    return _finish(res)


def _finish(res: StageAResult) -> StageAResult:
    d = res.to_dict()
    d.pop("evidence_hash")
    res.evidence_hash = _hash(d)
    return res
