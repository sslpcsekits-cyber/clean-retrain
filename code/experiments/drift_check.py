"""Measured (not assumed) temporal shift, paper Section 6.2.

  python -m experiments.drift_check --dataset cic --data-dir ... --out results/drift_cic.csv

For each batch: the maximum per-feature PSI of its canonical features against the initial window.
Null distribution: the same statistic between a batch-sized random sample of the initial window
and the rest of it (200 draws), so the null has the same sampling noise as a batch.
A batch is 'shifted' if it exceeds the null's 99th percentile.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from clean_retrain.stage_a import _psi

from .pipeline import Pipeline


def max_psi(pipe, A, B):
    return max(_psi(A[g], B[g], "categorical" if g in pipe.spec.categorical else "numeric", 10)
               for g in pipe.features())


def measure(stream, n_null: int = 200, seed: int = 0) -> pd.DataFrame:
    pipe = Pipeline(stream.spec).fit(stream.init_raw)
    tables = pipe.build_tables([stream.init_raw] + stream.batches)
    ref = pipe.transform(stream.init_raw, tables)
    rng = np.random.default_rng(seed)
    n_b = min(int(np.median([len(b) for b in stream.batches])), len(ref) // 2)
    null = []
    for _ in range(n_null):   # a batch-sized sample of the initial window vs the rest of it
        idx = rng.permutation(len(ref))
        null.append(max_psi(pipe, ref.iloc[idx[:n_b]], ref.iloc[idx[n_b:]]))
    thr = float(np.quantile(null, 0.99))
    rows = []
    for t, b in enumerate(stream.batches):
        X = pipe.transform(b, tables)
        m = max_psi(pipe, X, ref)
        rows.append({"batch": t, "rows": len(b), "positive_rate": float(b["label"].mean()),
                     "max_psi": m, "null_p99": thr, "shifted": m > thr})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from .run_grid import load_stream
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["synthetic", "cic", "acs"], required=True)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--states", default="CA")
    p.add_argument("--out", required=True)
    p.add_argument("--T", type=int, default=None)
    p.add_argument("--rows", type=int, default=None)
    a = p.parse_args()
    a.out_stream = a.out
    df = measure(load_stream(argparse.Namespace(**{**vars(a), "out": a.out.replace(".csv", "")})))
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))
    print(f"\n{int(df['shifted'].sum())} of {len(df)} batches exceed the null 99th percentile")
