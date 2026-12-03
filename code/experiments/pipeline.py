"""Feature pipeline used for both the production and the canonical path (paper Section 6.3).

Steps: type parsing -> join to a time-versioned reference table -> imputation (fitted medians)
-> categorical vocabulary (fitted) -> derived ratio feature. Output: one column per semantic
feature id plus record_key (the common namespace of Section 4.4). Scaling and one-hot encoding
happen in model_matrix(), i.e. in the model, not in the pipeline.

Faults (Table 5) are applied as deterministic modifications of the pipeline output. Rows are
selected by a seeded hash of record_key, so every replay of the same batch selects the same rows.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .data import DatasetSpec

TRANSFORMATION_FAULTS = ("F1", "F2", "F3", "F4", "F5")
SERVING_FAULTS = ("F6",)
SOURCE_FAULTS = ("N1",)
ALL_FAULTS = TRANSFORMATION_FAULTS + SERVING_FAULTS + SOURCE_FAULTS


@dataclass
class FaultSpec:
    kind: str                       # F1..F6, N1, A1 (approved change), or "none"
    severity: float = 1.0           # fraction of rows affected
    targets: tuple = ()             # feature ids the fault modifies
    seed: int = 0
    onset: Optional[int] = None     # batch index t_f (fault active for t >= onset)

    def active(self, t: int) -> bool:
        return self.kind != "none" and self.onset is not None and t >= self.onset

    def affects_training_path(self) -> bool:
        return self.kind in TRANSFORMATION_FAULTS or self.kind in SOURCE_FAULTS or self.kind == "A1"


def _row_mask(keys: pd.Series, frac: float, seed: int) -> np.ndarray:
    if frac >= 1.0:
        return np.ones(len(keys), dtype=bool)
    h = keys.astype(str).map(lambda k: int(hashlib.md5(f"{seed}:{k}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    return (h < frac).to_numpy()


class Pipeline:
    STALE_LAG = 3      # F5 reads the reference snapshot 3 periods old instead of 1

    def __init__(self, spec: DatasetSpec):
        self.spec = spec
        self.join_feature = f"join_{spec.join_value}_by_{spec.join_key}"
        self.ratio_feature = f"ratio_{spec.ratio[0]}_{spec.ratio[1]}" if spec.ratio else None

    # -------------------------------------------------------------- fitting
    def fit(self, init_raw: pd.DataFrame) -> "Pipeline":
        s = self.spec
        self.medians_ = {c: float(pd.to_numeric(init_raw[c], errors="coerce").median()) for c in s.numeric}
        self.vocab_ = {c: list(init_raw[c].astype(str).value_counts().index[: s.vocab_max]) for c in s.categorical}
        return self

    def build_tables(self, raws: List[pd.DataFrame]) -> Dict[int, Dict[str, float]]:
        """Reference table per period: mean join_value per join_key category (raw, not imputed)."""
        s, tables = self.spec, {}
        df = pd.concat([r[[s.join_key, s.join_value, "period"]] for r in raws], ignore_index=True)
        df[s.join_key] = self._vocab_map(df[s.join_key], s.join_key)
        for p, g in df.groupby("period"):
            tables[int(p)] = g.groupby(s.join_key)[s.join_value].mean().to_dict()
        return tables

    @staticmethod
    def _lookup(tables, period: int, lag: int) -> Dict[str, float]:
        periods = sorted(tables)
        target = period - lag
        cands = [p for p in periods if p <= target]
        return tables[cands[-1]] if cands else tables[periods[0]]

    def _vocab_map(self, col: pd.Series, name: str) -> pd.Series:
        v = set(self.vocab_[name])
        s = col.astype(str)
        return s.where(s.isin(v), "other")

    # -------------------------------------------------------------- transform
    def features(self) -> List[str]:
        out = list(self.spec.numeric) + [self.join_feature]
        if self.ratio_feature:
            out.append(self.ratio_feature)
        return out + list(self.spec.categorical)

    def numeric_features(self) -> List[str]:
        return [f for f in self.features() if f not in self.spec.categorical]

    def transform(self, raw: pd.DataFrame, tables, fault: Optional[FaultSpec] = None,
                  t: Optional[int] = None, path: str = "serving") -> pd.DataFrame:
        """Canonical transform, optionally with a production fault active at batch t.
        path: 'serving' (monitored / served features) or 'training' (features stored for retraining)."""
        s = self.spec
        X = pd.DataFrame({"record_key": raw["record_key"].to_numpy()})
        for c in s.numeric:
            X[c] = pd.to_numeric(raw[c], errors="coerce").to_numpy()
        lag = 1
        on = fault is not None and t is not None and fault.active(t)
        if on and fault.kind == "F5":
            lag = self.STALE_LAG
        keyv = self._vocab_map(raw[s.join_key], s.join_key)
        periods = raw["period"].to_numpy()
        vals = np.empty(len(raw))
        for p in np.unique(periods):
            m = periods == p
            tab = self._lookup(tables, int(p), lag)
            vals[m] = keyv[m].map(tab).astype(float).to_numpy()
        X[self.join_feature] = vals
        missing_mask = {c: X[c].isna().to_numpy() for c in s.numeric}
        for c in s.numeric:
            X[c] = X[c].fillna(self.medians_[c])
        X[self.join_feature] = X[self.join_feature].fillna(np.nanmean(list(self._lookup(tables, -1, 0).values())))
        if self.ratio_feature:
            a, b = s.ratio
            X[self.ratio_feature] = X[a] / X[b].clip(lower=1)
        for c in s.categorical:
            X[c] = self._vocab_map(raw[c], c).to_numpy()
        if on:
            X = self._apply_fault(X, fault, path, missing_mask)
        return X

    def _apply_fault(self, X, f: FaultSpec, path, missing_mask):
        k = f.kind
        if k == "F6" and path != "serving":
            return X                               # serving-path fault: training path stays correct
        if k in ("F5", "N1", "none"):
            return X                               # F5 handled in the join; N1 is applied to raw data
        X = X.copy()
        rows = _row_mask(X["record_key"], f.severity, f.seed)
        if k == "F1":
            c = f.targets[0]
            v = X[c].to_numpy(dtype=float, copy=True)
            v[rows] = v[rows] * 1e3
            X[c] = v
        elif k in ("F2", "F6"):
            c = f.targets[0]
            cats = sorted(set(self.vocab_[c]) | {"other"})
            perm = dict(zip(cats, cats[1:] + cats[:1]))
            v = X[c].astype(str).to_numpy(copy=True)
            v[rows] = [perm.get(x, x) for x in v[rows]]
            X[c] = v
        elif k == "F3":
            a, b = f.targets[:2]
            va, vb = X[a].to_numpy(copy=True), X[b].to_numpy(copy=True)
            va[rows], vb[rows] = X[b].to_numpy()[rows], X[a].to_numpy()[rows]
            X[a], X[b] = va, vb
        elif k == "F4":
            c = f.targets[0]
            v = X[c].to_numpy(dtype=float, copy=True)
            v[rows & missing_mask[c]] = 0.0
            X[c] = v
        elif k == "A1":                            # approved, declared change: log-transform a feature
            c = f.targets[0]
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    # -------------------------------------------------------------- model input
    def model_matrix(self, X: pd.DataFrame) -> np.ndarray:
        """Signed log1p for numeric features, one-hot over the fitted vocabulary (+ other)."""
        cols = []
        for c in self.numeric_features():
            v = pd.to_numeric(X[c], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            cols.append(np.sign(v) * np.log1p(np.abs(v)))
        for c in self.spec.categorical:
            s = X[c].astype(str).to_numpy()
            for cat in list(self.vocab_[c]) + ["other"]:
                cols.append((s == cat).astype(float))
        return np.column_stack(cols)


def apply_source_fault(raw: pd.DataFrame, fault: FaultSpec, t: int) -> pd.DataFrame:
    """N1: unit change in the raw source (both pipelines see it)."""
    if fault.kind != "N1" or not fault.active(t):
        return raw
    raw = raw.copy()
    c = fault.targets[0]
    rows = _row_mask(raw["record_key"], fault.severity, fault.seed)
    v = pd.to_numeric(raw[c], errors="coerce").to_numpy(dtype=float, copy=True)
    v[rows] = v[rows] * 1e3
    raw[c] = v
    return raw
