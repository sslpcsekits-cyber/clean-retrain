"""Run the evaluation grid of paper Section 6.6, resumably and in parts (for Colab sessions).

Examples (from the code/ folder):
  python -m experiments.run_grid --dataset synthetic --out results/synthetic.jsonl --quick
  python -m experiments.run_grid --dataset cic --data-dir /content/drive/MyDrive/cic2017 \
         --out /content/drive/MyDrive/clean_results/cic.jsonl --part 0 --parts 8
  python -m experiments.run_grid --dataset acs --out /content/drive/MyDrive/clean_results/acs.jsonl

Each finished configuration appends one JSON line per loop. Re-running the same command skips
configurations already in the output file, so an interrupted session simply continues.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import time

from .data import load_acs_income, load_cic_ids2017, synthetic_stream
from .simulate import LOOPS, SENS_LOOPS, SimConfig, run_all_loops

FAULTS = ["F1", "F2", "F3", "F4", "F5", "F6", "N1"]
SEVERITIES = [0.2, 1.0]
MODELS = ["gbt", "lr"]
FAULT_SCENARIOS = ["fault_only", "fault_with_drift"]
CONTROL_SCENARIOS = ["no_change", "drift_only", "approved_change"]
SEEDS = [0, 1, 2, 3, 4]


def grid(seeds=SEEDS, models=MODELS):
    """Paper grid per dataset: 7 faults x 2 severities x 2 models x 2 scenarios x 5 seeds (fault runs)
    plus 3 control scenarios x 2 models x 5 seeds. F5 has no severity (the join affects every row),
    so it runs at severity 1.0 only."""
    out = []
    for fk, sev, m, sc, sd in itertools.product(FAULTS, SEVERITIES, models, FAULT_SCENARIOS, seeds):
        if fk == "F5" and sev != 1.0:
            continue
        out.append((fk, sev, m, sc, sd))
    for sc, m, sd in itertools.product(CONTROL_SCENARIOS, models, seeds):
        out.append(("none", 1.0, m, sc, sd))
    return out


def key(cfg):
    return "|".join(str(x) for x in cfg)


def load_stream(args):
    cache = args.out + ".stream.pkl"
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    if args.dataset == "synthetic":
        st = synthetic_stream(T=args.T or 30, rows=args.rows or 2000, seed=0)
    elif args.dataset == "cic":
        st = load_cic_ids2017(args.data_dir, T=args.T or 30, rows_per_batch=args.rows or 20000)
    elif args.dataset == "acs":
        st = load_acs_income(states=tuple(args.states.split(",")), rows_per_batch=args.rows or 20000,
                             root_dir=args.data_dir or "acs_data")
    else:
        raise ValueError(args.dataset)
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(st, f)
    return st


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["synthetic", "cic", "acs"], required=True)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--states", default="CA")
    p.add_argument("--out", required=True)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--T", type=int, default=None)
    p.add_argument("--rows", type=int, default=None, help="rows per batch (subsample)")
    p.add_argument("--train-rows", type=int, default=3000)
    p.add_argument("--quick", action="store_true", help="2 seeds, logistic regression only (smoke run)")
    p.add_argument("--max-minutes", type=float, default=None, help="stop cleanly before a session limit")
    p.add_argument("--sensitivity", action="store_true",
                   help="RQ4 (decision D14): run B0 and the CLEAN-A+B+C variants instead of the eight main loops")
    a = p.parse_args(argv)

    st = load_stream(a)
    cfgs = grid(seeds=[0, 1] if a.quick else SEEDS, models=["lr"] if a.quick else MODELS)
    cfgs = [c for i, c in enumerate(cfgs) if i % a.parts == a.part]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                r = json.loads(line)
                done.add(r["config_key"])
    todo = [c for c in cfgs if key(c) not in done]
    print(f"{a.dataset}: {len(cfgs)} configurations in this part, {len(cfgs) - len(todo)} already done")
    sim = SimConfig(train_rows_per_batch=a.train_rows)
    t0 = time.time()
    for i, c in enumerate(todo):
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            print("time limit reached; re-run the same command to continue")
            break
        s = time.time()
        loops = SENS_LOOPS if a.sensitivity else LOOPS
        rows = run_all_loops(st, *c, cfg=sim, loops=loops)
        if not rows:                                   # fault not applicable (e.g. F4 without missing values)
            rows = [{"dataset": st.spec.name, "fault_kind": c[0], "severity": c[1], "model": c[2],
                     "scenario": c[3], "seed": c[4], "loop": lp, "not_applicable": True} for lp in loops]
        with open(a.out, "a") as f:
            for r in rows:
                r["config_key"] = key(c)
                f.write(json.dumps(r, default=float) + "\n")
        print(f"[{i + 1}/{len(todo)}] {key(c)}  {time.time() - s:.1f}s")


if __name__ == "__main__":
    main()
