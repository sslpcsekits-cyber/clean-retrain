"""Run a list of grid parts, a few at a time, resumably.

  python -m experiments.run_queue --results /content/drive/MyDrive/clean_retrain/results \
      --cic-dir /content/cic2017 --acs-dir /content/drive/MyDrive/clean_retrain/data/acs \
      --tasks cic:1 cic:2 acs:0 acs:1 acs:2 acs:3 --workers 2 --sensitivity

Each task is <dataset>:<part> and writes <results>/sens_<dataset>_p<part>.jsonl (or <dataset>_p<part>.jsonl
without --sensitivity). Parts whose file is already complete are skipped; incomplete parts resume where they
stopped, because run_grid skips finished configurations. Several workers use the CPU cores of one machine;
results do not depend on how many workers run. Logs: <results>/logs/<task>.log. Re-run the same command after
a disconnect.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from .run_grid import SEEDS, MODELS, grid
from .simulate import LOOPS, SENS_LOOPS

PARTS = 4


def expected_configs(part: int) -> int:
    return sum(1 for i, _ in enumerate(grid(seeds=SEEDS, models=MODELS)) if i % PARTS == part)


def done_configs(path: str) -> int:
    if not os.path.exists(path):
        return 0
    keys = set()
    with open(path) as f:
        for line in f:
            try:
                keys.add(json.loads(line)["config_key"])
            except (json.JSONDecodeError, KeyError):
                pass                      # a line cut off by a disconnect; run_grid redoes that configuration
    return len(keys)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--cic-dir", default=None)
    ap.add_argument("--acs-dir", default=None)
    ap.add_argument("--tasks", nargs="+", required=True, help="dataset:part, e.g. cic:1 acs:0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=600)
    ap.add_argument("--extra", default="", help="extra run_grid arguments (tests only)")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.results, "logs"), exist_ok=True)
    prefix = "sens_" if a.sensitivity else ""
    code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    queue = []
    for t in a.tasks:
        ds, part = t.split(":")
        part = int(part)
        out = os.path.join(a.results, f"{prefix}{ds}_p{part}.jsonl")
        need = expected_configs(part)
        have = done_configs(out)
        if have >= need and "--quick" not in a.extra:
            print(f"{t}: complete ({have}/{need}), skipped")
            continue
        queue.append((t, ds, part, out, need))
        print(f"{t}: {have}/{need} done, queued")

    running = []
    t0 = time.time()
    def shared_cache(ds):
        return os.path.join(a.results, f"drift_{ds}.stream.pkl")

    while queue or running:
        # publish a finished data cache (a part's first result line means its cache is completely written)
        for t, out, need, _, _ in running:
            ds = t.split(":")[0]
            if not os.path.exists(shared_cache(ds)) and os.path.exists(out) and os.path.exists(out + ".stream.pkl"):
                shutil.copy(out + ".stream.pkl", shared_cache(ds))
        while len(running) < a.workers:
            # only one part per dataset loads the raw data; the others wait for its cache (memory)
            loading = {t.split(":")[0] for t, out, *_ in running if not os.path.exists(shared_cache(t.split(":")[0]))}
            pick = next((i for i, q in enumerate(queue) if q[1] not in loading), None)
            if pick is None:
                break
            t, ds, part, out, need = queue.pop(pick)
            data = a.cic_dir if ds == "cic" else a.acs_dir
            cache = shared_cache(ds)
            if os.path.exists(cache) and not os.path.exists(out + ".stream.pkl"):
                shutil.copy(cache, out + ".stream.pkl")       # skip the data load
            cmd = [sys.executable, "-m", "experiments.run_grid", "--dataset", ds, "--out", out,
                   "--part", str(part), "--parts", str(PARTS), "--max-minutes", str(a.max_minutes)]
            if data:
                cmd += ["--data-dir", data]
            if a.sensitivity:
                cmd.append("--sensitivity")
            cmd += a.extra.split()
            log = open(os.path.join(a.results, "logs", f"{prefix}{ds}_p{part}.log"), "a")
            running.append((t, out, need, subprocess.Popen(cmd, cwd=code_dir, stdout=log, stderr=subprocess.STDOUT), log))
            print(f"[{(time.time() - t0) / 60:5.1f} min] started {t}")
        time.sleep(10 if "--quick" in a.extra else 60)
        still = []
        for t, out, need, proc, log in running:
            if proc.poll() is None:
                still.append((t, out, need, proc, log))
            else:
                log.close()
                status = "finished" if proc.returncode == 0 else f"STOPPED (exit code {proc.returncode}, see logs)"
                print(f"[{(time.time() - t0) / 60:5.1f} min] {t} {status}: {done_configs(out)}/{need}")
        running = still
        if running:
            print(f"[{(time.time() - t0) / 60:5.1f} min] " +
                  "  ".join(f"{t}: {done_configs(out)}/{need}" for t, out, need, _, _ in running), flush=True)
    print("queue empty")


if __name__ == "__main__":
    main()
