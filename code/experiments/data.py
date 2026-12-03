"""Streams for the evaluation protocol (paper Section 6).

A Stream holds raw data only (features are computed later by the pipelines):
  init_raw   labelled raw records of the initial training window (period = -1)
  pool_raw   held-out raw records from the same window, used to build no-change streams
  batches    list of T raw batches in time order (each with a 'period' column)
Every raw frame has the columns: record_key, label (0/1), period, plus the dataset's raw columns.

Loaders:
  synthetic_stream()      runs anywhere, used by the tests and the smoke run
  load_cic_ids2017()      corrected CIC-IDS2017 CSV files (download separately)
  load_acs_income()       ACS Income via the folktables package (downloads on first use)
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class DatasetSpec:
    name: str
    numeric: List[str]                 # raw numeric columns kept as features
    categorical: List[str]             # raw categorical columns kept as features
    join_key: str                      # categorical column used for the reference-table join
    join_value: str                    # numeric column aggregated in the reference table
    ratio: Optional[Tuple[str, str]] = None   # derived feature numerator / denominator
    vocab_max: int = 30                # categories kept per categorical column (rest -> "other")
    task_metric: str = "roc_auc"       # primary task metric ("pr_auc" for CIC-IDS2017)


@dataclass
class Stream:
    spec: DatasetSpec
    init_raw: pd.DataFrame
    pool_raw: pd.DataFrame
    batches: List[pd.DataFrame]
    shifted: List[bool] = field(default_factory=list)   # filled by measure_natural_shift()


# ------------------------------------------------------------------ helpers
def _keys(prefix: str, n: int) -> List[str]:
    return [f"{prefix}-{i}" for i in range(n)]


def split_batches(df: pd.DataFrame, n: int, prefix: str) -> List[pd.DataFrame]:
    """Split an ordered frame into n consecutive batches of equal size; period = batch index."""
    parts = np.array_split(np.arange(len(df)), n)
    out = []
    for i, idx in enumerate(parts):
        b = df.iloc[idx].copy()
        b["period"] = i
        b["record_key"] = _keys(f"{prefix}{i}", len(b))
        out.append(b.reset_index(drop=True))
    return out


def no_change_batches(pool: pd.DataFrame, n: int, rows: int, seed: int) -> List[pd.DataFrame]:
    """i.i.d. batches resampled from the initial-window pool (the 'no change' world)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        b = pool.iloc[rng.integers(0, len(pool), rows)].copy()
        b["period"] = i
        b["record_key"] = _keys(f"nc{seed}-{i}", rows)
        out.append(b.reset_index(drop=True))
    return out


# ------------------------------------------------------------------ synthetic
SYNTH_SPEC = DatasetSpec(
    name="synthetic", numeric=["duration", "bytes_out", "packets"],
    categorical=["protocol", "port_bucket"], join_key="port_bucket", join_value="duration",
    ratio=("bytes_out", "packets"), vocab_max=10, task_metric="roc_auc")


def _synthetic_rows(n: int, rng, shift: float, concept: float = 0.0) -> pd.DataFrame:
    port_bucket = rng.choice(["well_known", "registered", "dynamic"], n, p=[0.5, 0.3, 0.2])
    # duration depends on the port bucket, so the joined per-bucket mean is informative and stable
    loc = np.select([port_bucket == "well_known", port_bucket == "registered"], [1.0, 1.8], 2.6)
    duration = rng.lognormal(loc + shift, 0.8, n)
    duration[rng.random(n) < 0.05] = np.nan
    bytes_out = rng.lognormal(6.0 + shift, 1.0, n)
    packets = rng.poisson(20 + 10 * shift, n).astype(float)
    protocol = rng.choice(["tcp", "udp", "icmp"], n, p=[0.6 - 0.2 * shift, 0.3 + 0.2 * shift, 0.1])
    logit = (0.8 * np.log1p(np.nan_to_num(duration, nan=4.0)) - 0.6 * loc + 0.5 * (np.log(bytes_out) - 6)
             - 0.03 * packets + (1.2 - concept) * (protocol == "udp") - 0.8 * (port_bucket == "dynamic") - 0.2)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"duration": duration, "bytes_out": bytes_out, "packets": packets,
                         "protocol": protocol, "port_bucket": port_bucket, "label": y})


def synthetic_stream(T: int = 30, rows: int = 2000, seed: int = 0, drift_from: int = 15,
                     drift_size: float = 0.6, concept: float = 2.0) -> Stream:
    """Stationary for batches < drift_from, then a covariate shift of size drift_size and a concept
    shift (the effect of 'udp' on the label changes by -concept), so retraining is genuinely useful."""
    rng = np.random.default_rng(seed)
    init = _synthetic_rows(6000, rng, 0.0)
    init["period"] = -1
    init["record_key"] = _keys(f"s{seed}-init", len(init))
    init_raw, pool_raw = init.iloc[:4000].reset_index(drop=True), init.iloc[4000:].reset_index(drop=True)
    batches = []
    for t in range(T):
        b = _synthetic_rows(rows, rng, drift_size if t >= drift_from else 0.0,
                            concept if t >= drift_from else 0.0)
        b["period"] = t
        b["record_key"] = _keys(f"s{seed}-b{t}", rows)
        batches.append(b)
    return Stream(SYNTH_SPEC, init_raw, pool_raw, batches)


# ------------------------------------------------------------------ CIC-IDS2017 (corrected)
def _norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_")


_CIC_ID_COLS = {"flow_id", "src_ip", "source_ip", "dst_ip", "destination_ip", "src_port", "source_port",
                "timestamp", "id"}
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]


def _first(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


def load_cic_ids2017(folder: str, T: int = 30, rows_per_batch: int = 20000, init_rows: int = 40000,
                     seed: int = 0) -> Stream:
    """Corrected CIC-IDS2017 (Engelen et al.). Expects one CSV per day; the day is read from the
    file name (Monday ... Friday). Follows paper Section 6.2:
      - identifier and time columns removed; protocol and destination-port bucket kept as categorical
      - +/-inf -> missing (imputed inside the pipeline)
      - exact duplicates removed within each batch
      - binary label benign (0) / attack (1); 'attempted' flows excluded from the binary task
      - initial window: Monday + Tuesday; the rest, in file order, split into T equal batches
    rows_per_batch / init_rows subsample (order-preserving) to keep each run tractable in Colab.
    """
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no CSV files in {folder}")
    frames = []
    for f in files:
        day = next((d for d in _DAYS if d in os.path.basename(f).lower()), None)
        if day is None:
            raise ValueError(f"cannot read the weekday from file name {f}")
        df = pd.read_csv(f, low_memory=False)
        df.columns = [_norm(c) for c in df.columns]
        df["_day"] = _DAYS.index(day)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).sort_values("_day", kind="stable")
    label_col = _first(df.columns, ["label"])
    if label_col is None:
        raise ValueError("no 'Label' column found")
    lab = df[label_col].astype(str).str.strip().str.lower()
    df = df[~lab.str.contains("attempt")].copy()
    df["label"] = (~df[label_col].astype(str).str.strip().str.lower().eq("benign")).astype(int)

    proto = _first(df.columns, ["protocol"])
    port = _first(df.columns, ["dst_port", "destination_port"])
    if proto is None or port is None:
        raise ValueError("need protocol and destination-port columns")
    p = pd.to_numeric(df[port], errors="coerce").fillna(-1).astype(int)
    top_ports = p.value_counts().index[:20]
    df["port_bucket"] = np.where(p.isin(top_ports), "p" + p.astype(str),
                                 np.where(p < 1024, "well_known", np.where(p < 49152, "registered", "dynamic")))
    df["protocol_cat"] = df[proto].astype(str)

    drop = {label_col, proto, port, "label", "_day", "port_bucket", "protocol_cat"} | \
        {c for c in df.columns if c in _CIC_ID_COLS}
    numeric = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    df[numeric] = df[numeric].replace([np.inf, -np.inf], np.nan)
    numeric = [c for c in numeric if df[c].nunique(dropna=True) > 1]

    duration = _first(numeric, ["flow_duration"]) or numeric[0]
    num_a = _first(numeric, ["total_length_of_fwd_packets", "total_length_of_fwd_packet", "fwd_packets_length_total",
                             "totlen_fwd_pkts"])
    num_b = _first(numeric, ["total_fwd_packets", "total_fwd_packet", "tot_fwd_pkts"])
    spec = DatasetSpec("cic_ids2017", numeric, ["protocol_cat", "port_bucket"], "port_bucket", duration,
                       (num_a, num_b) if num_a and num_b else None, vocab_max=30, task_metric="pr_auc")

    keep = numeric + ["protocol_cat", "port_bucket", "label", "_day"]
    df = df[keep]
    init_all = df[df["_day"] <= 1]
    stream_all = df[df["_day"] >= 2]
    rng = np.random.default_rng(seed)
    init_all = init_all.iloc[np.sort(rng.choice(len(init_all), min(len(init_all), init_rows), replace=False))]
    init_all = init_all.drop(columns="_day").reset_index(drop=True)
    init_all["period"] = -1
    init_all["record_key"] = _keys("cic-init", len(init_all))
    cut = int(len(init_all) * 0.75)
    init_raw, pool_raw = init_all.iloc[:cut].reset_index(drop=True), init_all.iloc[cut:].reset_index(drop=True)

    batches = []
    for b in split_batches(stream_all.drop(columns="_day").reset_index(drop=True), T, "cic"):
        if len(b) > rows_per_batch:
            b = b.iloc[np.sort(rng.choice(len(b), rows_per_batch, replace=False))].reset_index(drop=True)
        b = b.drop_duplicates(subset=[c for c in b.columns if c != "record_key"]).reset_index(drop=True)
        batches.append(b)
    return Stream(spec, init_raw, pool_raw, batches)


# ------------------------------------------------------------------ ACS Income (folktables)
def load_acs_income(states=("CA",), years=(2014, 2015, 2016, 2017, 2018), batches_per_year: int = 8,
                    rows_per_batch: int = 20000, root_dir: str = "acs_data", seed: int = 0) -> Stream:
    """ACSIncome task from folktables (paper Section 6.2): the first year is the initial window,
    each later year is split into batches_per_year batches (4 years x 8 = 32 batches)."""
    from folktables import ACSDataSource, ACSIncome   # pip install folktables
    rng = np.random.default_rng(seed)
    frames = []
    for i, y in enumerate(years):
        src = ACSDataSource(survey_year=str(y), horizon="1-Year", survey="person", root_dir=root_dir)
        X, lab, _ = ACSIncome.df_to_pandas(src.get_data(states=list(states), download=True))
        X = X.copy()
        X["label"] = lab.iloc[:, 0].astype(int).to_numpy()
        X["_year"] = i
        frames.append(X.sample(frac=1.0, random_state=seed))
    cats = ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"]
    df = pd.concat(frames, ignore_index=True)
    for c in cats:
        df[c] = df[c].astype("Int64").astype(str)
    spec = DatasetSpec("acs_income", ["AGEP", "WKHP"], cats, "OCCP", "WKHP", ("WKHP", "AGEP"),
                       vocab_max=30, task_metric="roc_auc")
    init_all = df[df["_year"] == 0].drop(columns="_year").reset_index(drop=True)
    init_all = init_all.iloc[:min(len(init_all), 40000)].copy()
    init_all["period"] = -1
    init_all["record_key"] = _keys("acs-init", len(init_all))
    cut = int(len(init_all) * 0.75)
    batches = []
    for i in range(1, len(years)):
        yr = df[df["_year"] == i].drop(columns="_year").reset_index(drop=True)
        for j, idx in enumerate(np.array_split(np.arange(len(yr)), batches_per_year)):
            b = yr.iloc[idx]
            if len(b) > rows_per_batch:
                b = b.iloc[np.sort(rng.choice(len(b), rows_per_batch, replace=False))]
            b = b.reset_index(drop=True).copy()
            b["period"] = i                        # reference table: previous survey year
            b["record_key"] = _keys(f"acs{i}-{j}", len(b))
            batches.append(b)
    return Stream(spec, init_all.iloc[:cut].reset_index(drop=True),
                  init_all.iloc[cut:].reset_index(drop=True), batches)
