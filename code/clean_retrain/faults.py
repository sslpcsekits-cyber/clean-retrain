"""Fault injectors matching the paper's catalogue (Table 5). Labels are never modified.

Transformation-layer and serving-path faults are applied to FEATURES produced by a
pipeline. The source-layer negative control N1 is applied to RAW data, so both
pipelines see it and paired replay is expected NOT to detect it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rows(df: pd.DataFrame, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(len(df)) < frac


def f1_scale(X: pd.DataFrame, col: str, frac: float = 1.0, factor: float = 1e3, seed: int = 0):
    X = X.copy(); m = _rows(X, frac, seed); X.loc[m, col] = X.loc[m, col] * factor; return X


def f2_permute_codes(X: pd.DataFrame, col: str, frac: float = 1.0, seed: int = 0):
    X = X.copy(); cats = sorted(X[col].dropna().astype(str).unique())
    perm = dict(zip(cats, cats[1:] + cats[:1]))
    m = _rows(X, frac, seed); X.loc[m, col] = X.loc[m, col].astype(str).map(perm); return X


def f3_swap_columns(X: pd.DataFrame, a: str, b: str, frac: float = 1.0, seed: int = 0):
    X = X.copy(); m = _rows(X, frac, seed)
    X.loc[m, [a, b]] = X.loc[m, [b, a]].to_numpy(); return X


def f4_zero_impute(X: pd.DataFrame, col: str, missing_mask: np.ndarray):
    """Rows that were missing in RAW data get 0 instead of the canonical median."""
    X = X.copy(); X.loc[missing_mask, col] = 0.0; return X


def f5_stale_join(X: pd.DataFrame, col: str, stale_values: pd.Series):
    """Replace a joined reference column with values from a lagged snapshot."""
    X = X.copy(); X[col] = stale_values.to_numpy(); return X


def f6_serving_only(X_serving: pd.DataFrame, col: str, seed: int = 0):
    """Apply F2 to the serving path only; the training path stays correct."""
    return f2_permute_codes(X_serving, col, 1.0, seed)


def n1_raw_unit_change(raw: pd.DataFrame, col: str, factor: float = 1e3):
    """Source-layer negative control: change units in RAW data (both pipelines see it)."""
    raw = raw.copy(); raw[col] = raw[col] * factor; return raw
