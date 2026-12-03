"""Stream simulator for the evaluation protocol (paper Sections 5 and 6).

One *run* = one (dataset, fault, severity, model, scenario, seed). Features for every batch are
computed once per run and shared by all loops, so loop comparisons are paired by construction.

Per batch t, each loop:
  1. serves features (production serving path, or canonical after a 'mixed' decision),
  2. runs the drift monitor (per-feature PSI vs its baseline, alarm if any feature > 0.2) and the
     performance monitor (log loss of the incumbent on batch t-1, whose labels are now available),
  3. on a drift alarm, triggers retraining under its own safeguards (B0..B3, CLEAN variants).

Conventions fixed here (see README_ROUTE2.md, "Protocol decisions"):
  - an injected fault stays active from onset t_f to the end of the stream; fix-time regression is
    measured counterfactually (the absorbed model scored on canonical features of the next batch);
  - a deployed candidate is "trained on fault-affected features" if >= ABSORB_FRAC of its training
    rows come from faulty batches;
  - a monitor alarm is attributable to the fault if it is a drift alarm on a feature the fault
    changes, or a performance alarm while the fault is active.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from clean_retrain import FeatureSpec, StageAConfig, StageBConfig, run_stage_a, run_stage_b
from clean_retrain.stage_a import _psi

from .data import Stream, no_change_batches
from .pipeline import (ALL_FAULTS, SERVING_FAULTS, SOURCE_FAULTS, TRANSFORMATION_FAULTS, FaultSpec,
                       Pipeline, _row_mask, apply_source_fault)

LOOPS = ["B0", "B1", "B2", "B3", "CLEAN-A", "CLEAN-A+C", "CLEAN-A+B+C", "CLEAN-A+B+C-noRC"]
# RQ4 sensitivity (decision D14): CLEAN-A+B+C under alternative Stage A guards and contract tolerance.
# Name format: base|k=<k_min>|c=<number of critical features>|rc=<contract range multiplier>.
SENS_LOOPS = ["B0", "CLEAN-A+B+C|k=2|c=2|rc=1",          # current setting (must reproduce the main run)
              "CLEAN-A+B+C|k=1|c=2|rc=1", "CLEAN-A+B+C|k=3|c=2|rc=1",
              "CLEAN-A+B+C|k=2|c=1|rc=1", "CLEAN-A+B+C|k=2|c=4|rc=1",
              "CLEAN-A+B+C|k=1|c=4|rc=1", "CLEAN-A+B+C|k=2|c=2|rc=5"]
H_VALUES = (3, 5, 10)
SCENARIOS = ["no_change", "drift_only", "approved_change", "fault_only", "fault_with_drift"]


@dataclass
class SimConfig:
    window: int = 4                  # labelled batches used for retraining
    train_rows_per_batch: int = 3000
    replay_rows: int = 3000          # Stage A sample size
    psi_threshold: float = 0.2       # drift monitor and tau
    H: int = 5                       # post-deployment observation window
    absorb_frac: float = 0.5
    q_margin: float = 0.10           # q_min = q_init - q_margin (q = -log loss)
    kappa: float = 0.02              # noise margin for gains / incumbent comparison
    gamma: float = 0.05              # Stage B |CVG| limit
    lineage_window: int = 3          # B2
    n_critical: int = 2              # most important features classed as critical (Stage A)
    stage_a: dict = field(default_factory=lambda: dict(batch_threshold=0.01, raw_threshold=0.2,
                                                        k_min=2, r_min=25, raw_aggregate="max"))


# ------------------------------------------------------------------ models and scores
def make_model(kind: str, seed: int):
    if kind == "lr":
        return LogisticRegression(max_iter=1000)
    if kind == "gbt":
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, subsample=0.9,
                                 eval_metric="logloss", random_state=seed, n_jobs=2)
        except ImportError:   # documented fallback when xgboost is not installed
            from sklearn.ensemble import HistGradientBoostingClassifier
            return HistGradientBoostingClassifier(max_iter=150, random_state=seed)
    raise ValueError(kind)


class Ctx:
    """Everything a loop needs, computed once per run."""


_MM = {}   # id(frame) -> (frame, matrix); only frames registered with _register (kept alive here)


def _register(pipe, frames):
    for X in frames:
        _MM[id(X)] = (X, pipe.model_matrix(X))


def _mm(pipe, X):
    hit = _MM.get(id(X))
    if hit is not None and hit[0] is X:
        return hit[1]
    return pipe.model_matrix(X)


def _proba(pipe, model, X):
    p = model.predict_proba(_mm(pipe, X))[:, 1]
    return np.clip(p, 1e-6, 1 - 1e-6)


def q_score(pipe, model, X, y) -> float:
    """Direction-normalised score q = -log loss (higher is better)."""
    if len(np.unique(y)) < 2:
        return float("nan")
    return -float(log_loss(y, _proba(pipe, model, X), labels=[0, 1]))


def task_score(pipe, model, X, y, metric: str) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    p = _proba(pipe, model, X)
    return float(average_precision_score(y, p) if metric == "pr_auc" else roc_auc_score(y, p))


def fit(pipe, kind, X, y, seed):
    m = make_model(kind, seed)
    m.fit(_mm(pipe, X), y)
    return m


_SAMPLES = {}


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df
    k = (id(df), n, seed)
    hit = _SAMPLES.get(k)
    if hit is not None and hit[0] is df:
        return hit[1]
    out = df.loc[_row_mask(df["record_key"], n / len(df), seed + 991)].iloc[:n]
    _SAMPLES[k] = (df, out)
    return out


# ------------------------------------------------------------------ contracts (B1, raw contracts)
class Contracts:
    """Frozen range / vocabulary / missingness constraints inferred once from the initial window."""

    def __init__(self, df: pd.DataFrame, numeric: List[str], categorical: List[str], span_mult: float = 1.0):
        self.num, self.cat = {}, {}
        for c in numeric:
            v = pd.to_numeric(df[c], errors="coerce")
            lo, hi = v.quantile(0.001), v.quantile(0.999)
            span = max(hi - lo, 1e-9) * span_mult
            self.num[c] = (lo - span, hi + span, float(v.isna().mean()))
        for c in categorical:
            self.cat[c] = set(df[c].astype(str).unique())

    def violations(self, df: pd.DataFrame) -> List[str]:
        out = []
        for c, (lo, hi, miss) in self.num.items():
            v = pd.to_numeric(df[c], errors="coerce")
            if ((v < lo) | (v > hi)).mean() > 0.01 or v.isna().mean() > miss + 0.10:
                out.append(c)
        for c, vocab in self.cat.items():
            if (~df[c].astype(str).isin(vocab)).mean() > 0.05:
                out.append(c)
        return out


# ------------------------------------------------------------------ run setup
def importance(pipe, model, X, y, seed) -> Dict[str, float]:
    """Permutation importance per namespace feature (increase in log loss)."""
    base = -q_score(pipe, model, X, y)
    rng = np.random.default_rng(seed)
    out = {}
    for f in pipe.features():
        Xp = X.copy()
        Xp[f] = rng.permutation(Xp[f].to_numpy())
        out[f] = -q_score(pipe, model, Xp, y) - base
    return out


def choose_targets(kind, pipe, imp, init_raw):
    s = pipe.spec
    num = sorted(s.numeric, key=lambda c: -imp[c])
    cat = sorted(s.categorical, key=lambda c: -imp[c])
    if kind in ("F1", "N1"):
        return (num[0],)
    if kind in ("F2", "F6"):
        return (cat[0],)
    if kind == "F3":
        return tuple(num[:2])
    if kind == "F4":
        miss = [c for c in num if pd.to_numeric(init_raw[c], errors="coerce").isna().mean() > 0]
        return (miss[0],) if miss else None          # not applicable without missing values
    if kind == "F5":
        return (pipe.join_feature,)
    if kind == "A1":
        sk = {c: abs(pd.to_numeric(init_raw[c], errors="coerce").skew()) for c in s.numeric}
        return (max(sk, key=sk.get),)
    return ()


def setup(stream: Stream, fault_kind: str, severity: float, model_kind: str, scenario: str, seed: int,
          cfg: SimConfig) -> Optional[Ctx]:
    c = Ctx()
    c.cfg, c.seed, c.model_kind, c.scenario, c.metric = cfg, seed, model_kind, scenario, stream.spec.task_metric
    pipe = Pipeline(stream.spec).fit(stream.init_raw)
    c.pipe = pipe
    T = len(stream.batches)
    rows = int(np.median([len(b) for b in stream.batches]))
    base = stream.batches if scenario in ("drift_only", "fault_with_drift") else \
        no_change_batches(stream.pool_raw, T, rows, seed)

    rng = np.random.default_rng(seed)
    init = stream.init_raw
    msk = _row_mask(init["record_key"], 0.75, seed)
    init_tables = pipe.build_tables([init])
    Xi = pipe.transform(init, init_tables)
    c.Xinit_tr, c.yinit_tr = Xi[msk].reset_index(drop=True), init["label"].to_numpy()[msk]
    c.golden_X, c.golden_y = Xi[~msk].reset_index(drop=True), init["label"].to_numpy()[~msk]
    c.init_model = fit(pipe, model_kind, c.Xinit_tr, c.yinit_tr, seed)
    c.q_init = q_score(pipe, c.init_model, c.golden_X, c.golden_y)
    c.q_min = c.q_init - cfg.q_margin
    imp = importance(pipe, c.init_model, c.golden_X, c.golden_y, seed)
    c.imp = imp
    c.critical = set(sorted(imp, key=lambda f: -imp[f])[:cfg.n_critical])

    if scenario in ("fault_only", "fault_with_drift"):
        kind = fault_kind
    elif scenario == "approved_change":
        kind = "A1"
    else:
        kind = "none"
    targets = choose_targets(kind, pipe, imp, init) if kind != "none" else ()
    if targets is None:
        return None                                   # e.g. F4 on a dataset without missing values
    lo, hi = cfg.window, T - cfg.window - cfg.H
    onset = int(rng.integers(lo, max(lo + 1, hi + 1))) if kind != "none" else None
    c.fault = FaultSpec(kind, severity if kind not in ("F5", "A1") else 1.0, targets, seed, onset)
    c.T = T

    raws = [apply_source_fault(b, c.fault, t) for t, b in enumerate(base)]
    c.raws = raws
    tables = pipe.build_tables([init] + raws)
    canon_fault = c.fault if kind == "A1" else None   # an approved change is promoted to canonical
    c.C, c.Ps, c.Pt, c.y = [], [], [], []
    for t, r in enumerate(raws):
        c.C.append(pipe.transform(r, tables, canon_fault, t))
        c.Ps.append(pipe.transform(r, tables, c.fault, t, path="serving"))
        c.Pt.append(pipe.transform(r, tables, c.fault, t, path="training"))
        c.y.append(r["label"].to_numpy())
    c.C_init = pipe.transform(init, init_tables)
    # features the fault actually changes (for attribution and attributable alarms)
    if kind in ALL_FAULTS:
        t0 = onset
        clean_raw = base[t0]
        clean = pipe.transform(clean_raw, tables)
        c.affected = {g for g in pipe.features()
                      if not clean[g].astype(str).equals(c.Ps[t0][g].astype(str))}
    else:
        c.affected = set()
    c.raw_contracts = Contracts(init, stream.spec.numeric, stream.spec.categorical)
    c.feat_contracts = Contracts(Xi, pipe.numeric_features(), stream.spec.categorical)
    c.specs = [FeatureSpec(f, "categorical" if f in stream.spec.categorical else "numeric",
                           "critical" if f in c.critical else "standard", 1e-9, 1e-9)
               for f in pipe.features()]
    _MM.clear(); _SAMPLES.clear()
    _register(pipe, c.C + c.Ps + [c.golden_X, c.Xinit_tr])
    c.window_cache, c.psi_cache, c.stage_a_cache = {}, {}, {}
    c.specs_cache, c.contracts_cache = {cfg.n_critical: c.specs}, {1.0: c.raw_contracts}
    c.init_raw = init
    return c


# ------------------------------------------------------------------ per-run caches shared by all loops
def window(c: Ctx, t: int, lo: int) -> dict:
    """Retraining window ending at t: identical for every loop, so computed once per run."""
    if t in c.window_cache:
        return c.window_cache[t]
    cfg, pipe, f = c.cfg, c.pipe, c.fault
    idx = range(lo, t)
    Ptr = pd.concat([_sample(c.Pt[b], cfg.train_rows_per_batch, c.seed + b) for b in idx], ignore_index=True)
    Ctr = pd.concat([_sample(c.C[b], cfg.train_rows_per_batch, c.seed + b) for b in idx], ignore_index=True)
    ylookup = {}
    for b in idx:
        ylookup.update(dict(zip(c.raws[b]["record_key"], c.y[b])))
    ytr = np.array([ylookup[k] for k in Ptr["record_key"]])
    yC = np.array([ylookup[k] for k in Ctr["record_key"]])
    faulty_rows = sum(len(_sample(c.Pt[b], cfg.train_rows_per_batch, c.seed + b))
                      for b in idx if f.active(b) and f.affects_training_path())
    vmask = _row_mask(Ptr["record_key"], 0.25, c.seed + 7)
    cmask = _row_mask(Ctr["record_key"], 0.25, c.seed + 7)
    w = {"Ptr": Ptr, "Ctr": Ctr, "Pfit": Ptr[~vmask], "Pval": Ptr[vmask], "yfit": ytr[~vmask], "yval": ytr[vmask],
         "Cfit": Ctr[~cmask], "Cval": Ctr[cmask], "yCfit": yC[~cmask], "yCval": yC[cmask],
         "frac_faulty": faulty_rows / max(len(Ptr), 1)}
    _register(pipe, [w["Pfit"], w["Pval"], w["Cfit"], w["Cval"]])
    # candidate trained on production training features (used by every loop except 'mixed')
    w["candP"] = fit(pipe, c.model_kind, w["Pfit"], w["yfit"], c.seed + t)
    # Pval and Cval hold the same records: compare in both contexts for the CVG diagnostic
    w["Cval_same"] = w["Cval"].set_index("record_key").reindex(w["Pval"]["record_key"]).reset_index()
    _register(pipe, [w["Cval_same"]])
    w["cvg"] = q_score(pipe, w["candP"], w["Pval"], w["yval"]) - \
        q_score(pipe, w["candP"], w["Cval_same"], w["yval"]) if w["Cval_same"].notna().all().all() else None
    c.window_cache[t] = w
    return w


def specs_for(c: Ctx, n_crit: int):
    """Feature specs with the n_crit most important features (initial model) classed as critical."""
    if n_crit not in c.specs_cache:
        crit = set(sorted(c.imp, key=lambda g: -c.imp[g])[:n_crit])
        c.specs_cache[n_crit] = [FeatureSpec(g, "categorical" if g in c.pipe.spec.categorical else "numeric",
                                             "critical" if g in crit else "standard", 1e-9, 1e-9)
                                 for g in c.pipe.features()]
    return c.specs_cache[n_crit]


def contracts_for(c: Ctx, span_mult: float):
    if span_mult not in c.contracts_cache:
        c.contracts_cache[span_mult] = Contracts(c.init_raw, c.pipe.spec.numeric, c.pipe.spec.categorical, span_mult)
    return c.contracts_cache[span_mult]


def stage_a(c: Ctx, t: int, n_crit=None, k_min=None):
    """Stage A depends only on batch t and the guard settings, not on the loop."""
    n_crit = c.cfg.n_critical if n_crit is None else n_crit
    k_min = c.cfg.stage_a["k_min"] if k_min is None else k_min
    key = (t, n_crit, k_min)
    if key not in c.stage_a_cache:
        s0 = time.time()
        sa_P = _sample(c.Ps[t], c.cfg.replay_rows, c.seed + 500 + t)
        sa_C = c.C[t].set_index("record_key").loc[sa_P["record_key"]].reset_index()
        res = run_stage_a(sa_P, sa_C, c.C_init, specs_for(c, n_crit), StageAConfig(**{**c.cfg.stage_a, "k_min": k_min}),
                          ["batch"], ["batch"], canon_current_full=c.C[t])
        c.stage_a_cache[key] = (res, time.time() - s0)
    return c.stage_a_cache[key]


def canonical_model(c: Ctx, w: dict, t: int):
    if "candC" not in w:
        w["candC"] = fit(c.pipe, c.model_kind, w["Cfit"], w["yCfit"], c.seed + t)
    return w["candC"]


def monitor_psi(c: Ctx, served, baseline, g) -> float:
    k = (id(served), id(baseline), g)
    hit = c.psi_cache.get(k)
    if hit is not None and hit[0] is served and hit[1] is baseline:
        return hit[2]
    v = _psi(served[g], baseline[g], "categorical" if g in c.pipe.spec.categorical else "numeric", 10)
    c.psi_cache[k] = (served, baseline, v)
    return v


# ------------------------------------------------------------------ one loop
def run_loop(c: Ctx, loop: str) -> dict:
    cfg, pipe = c.cfg, c.pipe
    t_start = time.time()
    inc = c.init_model
    baseline = c.Xinit_tr
    serve_canonical = False
    base, *params = loop.split("|")
    params = dict(p.split("=") for p in params)
    n_crit = int(params.get("c", cfg.n_critical))
    k_min = int(params.get("k", cfg.stage_a["k_min"]))
    contracts = contracts_for(c, float(params.get("rc", 1.0)))
    clean = base.startswith("CLEAN")
    stage_c = base in ("CLEAN-A+C", "CLEAN-A+B+C", "CLEAN-A+B+C-noRC")
    stage_b = base in ("CLEAN-A+B+C", "CLEAN-A+B+C-noRC")
    raw_contracts = clean and base != "CLEAN-A+B+C-noRC"
    f = c.fault
    alarms = []          # per batch: (drift features, perf alarm)
    triggers = []        # per trigger: dict
    stage_a_secs = 0.0

    for t in range(c.T):
        served = c.C[t] if serve_canonical else c.Ps[t]
        drift = [g for g in pipe.features() if monitor_psi(c, served, baseline, g) > cfg.psi_threshold]
        perf = False
        if t >= 1:
            prev = c.C[t - 1] if serve_canonical else c.Ps[t - 1]
            qi = q_score(pipe, inc, prev, c.y[t - 1])
            perf = bool(qi == qi and qi < c.q_min)
        alarms.append((set(drift), perf))
        if not drift:
            continue

        tr = {"t": t, "deployed": False, "reason": "", "correct_attr": False, "fault_trained": False,
              "decision": None, "cvg": None, "legit": False, "gain": None}
        lo = max(0, t - cfg.window)
        if t - lo == 0:
            tr["reason"] = "no labelled data"
            triggers.append(tr)
            continue
        w = window(c, t, lo)
        Ptr, Ctr, Pfit, Pval, yfit, yval = w["Ptr"], w["Ctr"], w["Pfit"], w["Pval"], w["yfit"], w["yval"]
        Cfit, Cval, yCfit, yCval, Cval_same = w["Cfit"], w["Cval"], w["yCfit"], w["yCval"], w["Cval_same"]
        frac_faulty, candP = w["frac_faulty"], w["candP"]
        nxt = t + 1 if t + 1 < c.T else None
        tr["cvg"] = w["cvg"]

        def b0_gate(cand, Xv, yv):
            qc = q_score(pipe, cand, Xv, yv)
            return qc >= c.q_min and qc >= q_score(pipe, inc, Xv, yv)

        # legitimate-update bookkeeping (runs without a real fault)
        if f.kind in ("none", "A1") and nxt is not None:
            acc0 = b0_gate(candP, Pval, yval)
            imp0 = q_score(pipe, candP, c.C[nxt], c.y[nxt]) - q_score(pipe, inc, c.C[nxt], c.y[nxt])
            tr["legit"] = bool(acc0 and imp0 > cfg.kappa)

        deploy, model, new_base, trained_on = False, None, None, "production"
        if loop in ("B0", "B1", "B2", "B3"):
            blocked = None
            if loop == "B1":
                v = c.feat_contracts.violations(c.Ps[t])
                if v:
                    blocked = "validation:" + ",".join(v)
            if loop == "B2" and f.kind in TRANSFORMATION_FAULTS + SERVING_FAULTS + ("A1",) and \
                    0 <= t - f.onset <= cfg.lineage_window:   # the pipeline version changed recently
                blocked = "lineage"
            if blocked:
                tr["reason"] = blocked
            else:
                ok = b0_gate(candP, Pval, yval)
                if ok and loop == "B3":
                    ok = q_score(pipe, candP, c.golden_X, c.golden_y) >= c.q_min
                deploy, model, new_base = ok, candP, Ptr
                tr["reason"] = "accepted" if ok else "rejected"
        else:
            res, secs_a = stage_a(c, t, n_crit, k_min)
            stage_a_secs += secs_a        # cost of computing Stage A, counted for every loop
            tr["decision"] = res.decision
            hits = set(res.divergent_features) | set(res.critical_hits)
            if res.decision in ("transformation", "mixed") and (hits & c.affected) and \
                    f.kind in TRANSFORMATION_FAULTS + SERVING_FAULTS:
                tr["correct_attr"] = True
            if res.decision == "transformation":
                tr["reason"] = "stageA:transformation"
            elif res.decision == "none":
                tr["reason"] = "stageA:none"
            elif res.decision == "raw" and raw_contracts and contracts.violations(c.raws[t]):
                tr["reason"] = "raw_contract"
                tr["correct_attr"] = f.kind in SOURCE_FAULTS
            else:
                if res.decision == "mixed":
                    cand, Xv, yv, Xtr_used, trained_on = canonical_model(c, w, t), Cval, yCval, Ctr, "canonical"
                else:
                    cand, Xv, yv, Xtr_used = candP, Pval, yval, Ptr
                if stage_b:
                    rb = run_stage_b(res.decision, cand, inc,
                                     lambda m, X, y: -q_score(pipe, m, X, y),
                                     Cval_same if res.decision == "raw" else Cval,
                                     Pval, yval if res.decision == "raw" else yCval,
                                     StageBConfig(q_min=c.q_min, kappa=cfg.kappa, gamma=cfg.gamma,
                                                  higher_is_better=False))
                    ok = rb.promote
                else:
                    ok = b0_gate(cand, Xv, yv)
                deploy, model = ok, cand
                tr["reason"] = ("accepted" if ok else "rejected") + f":{res.decision}"
                if stage_c:
                    new_base = Ctr if res.decision == "raw" else None
                else:
                    new_base = Xtr_used
                if ok and res.decision == "mixed":
                    serve_canonical = True

        if deploy:
            if nxt is not None:
                tr["gain"] = q_score(pipe, model, c.C[nxt], c.y[nxt]) - q_score(pipe, inc, c.C[nxt], c.y[nxt])
            tr["fault_trained"] = bool(trained_on == "production" and f.active(t) and
                                       f.affects_training_path() and frac_faulty >= cfg.absorb_frac)
            if tr["fault_trained"] and nxt is not None:
                mC = canonical_model(c, w, t)
                qC = q_score(pipe, mC, c.C[nxt], c.y[nxt])
                qphi_C = q_score(pipe, model, c.C[nxt], c.y[nxt])
                qphi_P = q_score(pipe, model, c.Ps[nxt], c.y[nxt])
                tr["AC"], tr["FTR"] = qC - qphi_C, qphi_P - qphi_C
                tr["AC_task"] = task_score(pipe, mC, c.C[nxt], c.y[nxt], c.metric) - \
                    task_score(pipe, model, c.C[nxt], c.y[nxt], c.metric)
                tr["FTR_task"] = task_score(pipe, model, c.Ps[nxt], c.y[nxt], c.metric) - \
                    task_score(pipe, model, c.C[nxt], c.y[nxt], c.metric)
            inc = model
            if new_base is not None:
                baseline = new_base
        tr["deployed"] = bool(deploy)
        tr["frac_faulty"] = round(frac_faulty, 3)
        triggers.append(tr)

    return summarise(c, loop, alarms, triggers, time.time() - t_start, stage_a_secs)


# ------------------------------------------------------------------ per-run metrics
def summarise(c: Ctx, loop, alarms, triggers, secs, stage_a_secs) -> dict:
    cfg, f = c.cfg, c.fault
    out = {"loop": loop, "fault": f.kind, "targets": list(f.targets), "onset": f.onset,
           "affected": sorted(c.affected), "q_init": c.q_init, "n_triggers": len(triggers),
           "secs": round(secs, 2), "stage_a_secs": round(stage_a_secs, 2)}

    def attributable(b):
        d, p = alarms[b]
        return f.active(b) and (bool(d & c.affected) or p)

    if f.kind in ALL_FAULTS:
        in_int = [tr for tr in triggers if tr["t"] >= f.onset]
        out["in_interval"] = bool(in_int)
        absorbed, silent = [], []
        for tr in in_int:
            if tr["fault_trained"]:
                later = range(tr["t"] + 1, min(tr["t"] + cfg.H, c.T - 1) + 1)
                if len(later) == 0:
                    continue
                absorbed.append(tr)
                if not any(attributable(b) for b in later):
                    silent.append(tr)
        out["SFA"] = bool(silent)
        for h in H_VALUES:                       # sensitivity to the observation window (RQ4)
            sil = False
            for tr in in_int:
                if tr["fault_trained"]:
                    later = range(tr["t"] + 1, min(tr["t"] + h, c.T - 1) + 1)
                    if len(later) and not any(attributable(b) for b in later):
                        sil = True
                        break
            out[f"SFA_H{h}"] = sil
        out["visible_absorption"] = bool(absorbed) and not silent
        # safe trigger: no model trained on fault-affected features deployed; for a serving-path
        # fault (training features are correct) safe means no deployment while the fault is active
        unsafe = (lambda tr: tr["deployed"]) if f.kind in SERVING_FAULTS else (lambda tr: tr["fault_trained"])
        out["BR"] = bool(in_int) and not any(unsafe(tr) for tr in in_int)
        out["CAR"] = any(tr["correct_attr"] for tr in in_int)
        first = absorbed[0] if absorbed else None
        for k in ("AC", "FTR", "AC_task", "FTR_task"):
            out[k] = first.get(k) if first else None
        rev = [b - f.onset for b in range(f.onset, c.T) if attributable(b)]
        out["TTR"] = rev[0] if rev else None
        out["visible_at_end"] = any(attributable(b) for b in range(max(f.onset, c.T - cfg.H), c.T))
        out["cvg_fault"] = [tr["cvg"] for tr in in_int if tr["fault_trained"] and tr["cvg"] is not None]
        out["absorbed_t"] = [tr["t"] for tr in in_int if tr["fault_trained"]]
    else:
        first_t = f.onset if f.kind == "A1" else 0
        leg = [tr for tr in triggers if tr["legit"] and tr["t"] >= first_t]
        out["legit_t"] = [tr["t"] for tr in leg]                       # batch of each legitimate update
        out["legit_blocked_t"] = [tr["t"] for tr in leg if not tr["deployed"]]
        out["legit_events"] = len(leg)
        out["legit_blocked"] = sum(1 for tr in leg if not tr["deployed"])
        out["LUG"] = [tr["gain"] for tr in leg if tr["deployed"] and tr["gain"] is not None]
        out["cvg_legit"] = [tr["cvg"] for tr in leg if tr["cvg"] is not None]
        acc = [tr["t"] for tr in leg if tr["deployed"]]
        start = f.onset if f.kind == "A1" else (leg[0]["t"] if leg else None)
        out["time_to_update"] = (acc[0] - start) if acc and start is not None else None
    out["decisions"] = dict(pd.Series([tr["decision"] for tr in triggers if tr["decision"]]).value_counts()) \
        if any(tr["decision"] for tr in triggers) else {}
    out["decisions"] = {k: int(v) for k, v in out["decisions"].items()}
    return out


def run_all_loops(stream: Stream, fault_kind: str, severity: float, model_kind: str, scenario: str,
                  seed: int, cfg: Optional[SimConfig] = None, loops=LOOPS) -> List[dict]:
    cfg = cfg or SimConfig()
    c = setup(stream, fault_kind, severity, model_kind, scenario, seed, cfg)
    if c is None:
        return []
    meta = {"dataset": stream.spec.name, "fault_kind": fault_kind, "severity": severity,
            "model": model_kind, "scenario": scenario, "seed": seed}
    return [{**meta, **run_loop(c, lp)} for lp in loops]
