"""Threshold calibration by canonical-vs-canonical self-replay."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .stage_a import FeatureSpec


def calibrate_from_self_replay(
    pairs: List[Tuple[pd.DataFrame, pd.DataFrame]],
    specs: List[FeatureSpec],
    key_column: str = "record_key",
    quantile: float = 0.999,
    noise_margin: float = 1.5,
) -> Tuple[List[FeatureSpec], Dict[str, float]]:
    """Each pair is two SEPARATE executions of the canonical pipeline on the same records.

    Sets, per numeric feature, abs_tol/rel_tol just above the largest observed numerical
    noise, then eps from the `quantile` of the per-run null PDR (after tolerances).
    Returns updated specs and a summary. Freeze the result before any test stream.
    """
    out, summary = [], {}
    for s in specs:
        abs_noise, rel_noise, pdrs = [0.0], [0.0], []
        for a, b in pairs:
            m = a[[key_column, s.name]].merge(b[[key_column, s.name]], on=key_column, suffixes=("_a", "_b"))
            x, y = m[f"{s.name}_a"], m[f"{s.name}_b"]
            if s.kind == "numeric":
                x = pd.to_numeric(x, errors="coerce").to_numpy(float)
                y = pd.to_numeric(y, errors="coerce").to_numpy(float)
                both = ~np.isnan(x) & ~np.isnan(y)
                d = np.abs(x[both] - y[both])
                if d.size:
                    abs_noise.append(float(d.max()))
                    rel_noise.append(float((d / np.maximum(np.abs(y[both]), 1e-12)).max()))
        a_j = noise_margin * max(abs_noise)
        rho_j = noise_margin * max(rel_noise) if s.kind == "numeric" else 0.0
        for a, b in pairs:
            m = a[[key_column, s.name]].merge(b[[key_column, s.name]], on=key_column, suffixes=("_a", "_b"))
            x, y = m[f"{s.name}_a"], m[f"{s.name}_b"]
            if s.kind == "numeric":
                xa = pd.to_numeric(x, errors="coerce").to_numpy(float)
                ya = pd.to_numeric(y, errors="coerce").to_numpy(float)
                na = np.isnan(xa) ^ np.isnan(ya)
                both = ~np.isnan(xa) & ~np.isnan(ya)
                diff = na.copy()
                diff[both] = np.abs(xa[both] - ya[both]) > np.maximum(a_j, rho_j * np.abs(ya[both]))
            else:
                diff = (x.astype(str).to_numpy() != y.astype(str).to_numpy()) | (x.isna() ^ y.isna()).to_numpy()
            pdrs.append(float(diff.mean()))
        eps = float(np.quantile(pdrs, quantile)) if pdrs else 0.0
        ns = FeatureSpec(s.name, s.kind, s.feature_class, abs_tol=a_j, rel_tol=rho_j,
                         eps=eps, eps_crit=eps if s.eps_crit is None else s.eps_crit)
        out.append(ns)
        summary[s.name] = {"abs_tol": a_j, "rel_tol": rho_j, "eps": eps}
    return out, summary
