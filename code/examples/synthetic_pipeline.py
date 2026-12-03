"""A small synthetic raw-data generator and feature pipeline used by the tests and demo.

Replace this module with your real pipeline. The only contract CLEAN-Retrain needs:
a function raw -> features that keeps a stable `record_key` column and emits one
column per semantic feature id (categoricals as decoded category values).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["duration", "bytes_out", "packets"]
CATEGORICAL = ["protocol", "port_bucket"]


def make_raw(n: int, seed: int = 0, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    duration = rng.lognormal(1.0 + shift, 0.8, n)
    duration[rng.random(n) < 0.05] = np.nan            # some missing values in raw data
    bytes_out = rng.lognormal(6.0 + shift, 1.0, n)
    packets = rng.poisson(20 + 10 * shift, n).astype(float)
    protocol = rng.choice(["tcp", "udp", "icmp"], n, p=[0.6, 0.3, 0.1])
    port_bucket = rng.choice(["well_known", "registered", "dynamic"], n, p=[0.5, 0.3, 0.2])
    logit = (0.8 * np.log1p(np.nan_to_num(duration, nan=2.7)) + 0.5 * (np.log(bytes_out) - 6)
             - 0.03 * packets + 1.2 * (protocol == "udp") - 0.8 * (port_bucket == "dynamic"))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"record_key": [f"r{seed}-{i}" for i in range(n)], "duration": duration,
                         "bytes_out": bytes_out, "packets": packets, "protocol": protocol,
                         "port_bucket": port_bucket, "label": y})


class CanonicalPipeline:
    """Fitted state (medians) is part of the pipeline version and is frozen at fit time."""

    def fit(self, raw: pd.DataFrame) -> "CanonicalPipeline":
        self.medians_ = {c: float(raw[c].median()) for c in NUMERIC}
        return self

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        X = raw[["record_key", *NUMERIC, *CATEGORICAL]].copy()
        for c in NUMERIC:
            X[c] = X[c].fillna(self.medians_[c])
        X["bytes_per_packet"] = X["bytes_out"] / X["packets"].clip(lower=1)
        return X


FEATURES = NUMERIC + ["bytes_per_packet"] + CATEGORICAL


def to_model_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Model input: log numerics + one-hot with a FIXED category list (stable columns)."""
    M = pd.DataFrame(index=X.index)
    for c in NUMERIC + ["bytes_per_packet"]:
        M[c] = np.log1p(np.clip(pd.to_numeric(X[c], errors="coerce").fillna(0), 0, None))
    for c, cats in (("protocol", ["tcp", "udp", "icmp"]),
                    ("port_bucket", ["well_known", "registered", "dynamic"])):
        for k in cats:
            M[f"{c}={k}"] = (X[c].astype(str) == k).astype(float)
    return M
