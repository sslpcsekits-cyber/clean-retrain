"""Model-input mapping shared by training (train.py) and Stage B evaluation (stage_b_eval.py).
Log numerics + one-hot with a FIXED category list, so columns never depend on the batch."""
import numpy as np
import pandas as pd

NUMERIC = ["duration", "bytes_out", "packets", "bytes_per_packet"]
CATS = {"protocol": ["tcp", "udp", "icmp"], "port_bucket": ["well_known", "registered", "dynamic"]}


def to_model_matrix(X: pd.DataFrame) -> pd.DataFrame:
    M = pd.DataFrame(index=X.index)
    for c in NUMERIC:
        M[c] = np.log1p(np.clip(pd.to_numeric(X[c], errors="coerce").fillna(0), 0, None))
    for c, cats in CATS.items():
        for k in cats:
            M[f"{c}={k}"] = (X[c].astype(str) == k).astype(float)
    return M
