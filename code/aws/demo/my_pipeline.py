"""Demo feature pipeline shipped INSIDE the pipeline image (same logic as
examples/synthetic_pipeline.py). Fitted state = medians.json in the state folder.

Build argument FAULT=F1 bakes a deliberate bug (bytes_out x1000) into a separate
"production" image, so you can watch Stage A block it.
"""
import json
import os

import pandas as pd

NUMERIC = ["duration", "bytes_out", "packets"]
CATEGORICAL = ["protocol", "port_bucket"]


class Pipeline:
    def __init__(self, medians):
        self.medians_ = medians
        self.fault = os.environ.get("FAULT", "none")

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        X = raw[["record_key", *NUMERIC, *CATEGORICAL]].copy()
        for c in NUMERIC:
            X[c] = X[c].fillna(self.medians_[c])
        X["bytes_per_packet"] = X["bytes_out"] / X["packets"].clip(lower=1)
        if self.fault == "F1":
            X["bytes_out"] = X["bytes_out"] * 1000.0
        if "label" in raw.columns:
            X["label"] = raw["label"].to_numpy()
        return X


def load_pipeline(state_dir: str) -> Pipeline:
    with open(os.path.join(state_dir, "medians.json")) as f:
        return Pipeline(json.load(f))
