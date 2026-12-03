"""Pre-specified analysis of paper Section 6.6 for the results of run_grid.

  python -m experiments.analyze results/cic.jsonl results/acs.jsonl --out report/

Writes report/results.md (tables for the Results section) and report/tests.json.
Proportions: 95% Wilson intervals. Continuous metrics: 95% bootstrap intervals over runs.
Tests (one-sided, Holm correction over H1-H4 at alpha = 0.05):
  H1  SFAR(B0) > SFAR(CLEAN-A+B+C), transformation-layer and serving-path faults   exact McNemar
  H2  CVG of fault-trained candidates (representation-preserving faults, B0) >
      CVG of legitimate-update candidates (B0)                                       Mann-Whitney
  H3  CAR(CLEAN-A+B+C) > CAR(B0), same faults                                        exact McNemar
      negative control: on N1, CLEAN-A+B+C-noRC is no better than B0 (reported, not tested)
  H4  LUBR(CLEAN-A+B+C) < LUBR(B2): runs with >= 1 blocked legitimate update        exact McNemar
      (ACS Income: legitimate updates before the 2018 occupation recoding only, decision D13)
  H5  descriptive: Stage A time vs total loop time
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binom, mannwhitneyu

T_SP = ("F1", "F2", "F3", "F4", "F5", "F6")
REPR = ("F1", "F2", "F3")
MAIN, BASE = "CLEAN-A+B+C", "B0"
LOOP_ORDER = ["B0", "B1", "B2", "B3", "CLEAN-A", "CLEAN-A+C", "CLEAN-A+B+C", "CLEAN-A+B+C-noRC"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def boot(v, reps=2000, seed=0):
    # sorted, so the interval does not depend on the order in which result files are read
    v = np.sort(np.asarray([x for x in v if x is not None and x == x], dtype=float))
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    m = rng.choice(v, (reps, len(v))).mean(1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def mcnemar_greater(pairs):
    """pairs: list of (a, b) booleans. One-sided H: P(a & not b) > P(not a & b)."""
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    n = b + c
    p = float(binom.sf(b - 1, n, 0.5)) if n else 1.0
    return {"discordant_a_only": b, "discordant_b_only": c, "n_pairs": len(pairs), "p": p}


def holm(ps):
    order = sorted(ps, key=lambda k: ps[k])
    out, m, running = {}, len(ps), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = running
    return out


def load(paths):
    """Read result files; a (configuration, loop) that appears more than once (for example after a
    part was run both in a parallel tab and sequentially) is counted once."""
    rows, seen, dup = [], set(), 0
    for pth in paths:
        with open(pth) as f:
            for line in f:
                r = json.loads(line)
                k = (r["dataset"], r["config_key"], r["loop"])   # config_key alone is shared across datasets
                if k in seen:
                    dup += 1
                    continue
                seen.add(k)
                rows.append(r)
    if dup:
        print(f"note: {dup} duplicate loop results ignored")
    return [r for r in rows if not r.get("not_applicable")]


def fmt(t, pct=True):
    p, lo, hi = t
    if p != p:
        return "n/a"
    return f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="report")
    ap.add_argument("--acs-2018-batch", type=int, default=24, help="first ACS batch of survey year 2018")
    a = ap.parse_args(argv)
    global args_split
    args_split = a.acs_2018_batch
    rows = load(a.results)
    os.makedirs(a.out, exist_ok=True)
    by = defaultdict(dict)                 # (dataset, config_key) -> loop -> row
    for r in rows:
        by[(r["dataset"], r["config_key"])][r["loop"]] = r
    loops = [lp for lp in LOOP_ORDER if any(lp in d for d in by.values())]
    fault_rows = [r for r in rows if r["fault_kind"] != "none" and r.get("in_interval")]
    per_ds = defaultdict(int)
    for (ds, _k) in by:
        per_ds[ds] += 1
    md = [f"# Results ({len(by)} configurations, {len(rows)} loop runs)", "",
          "Configurations analysed per dataset (not-applicable ones excluded): " +
          ", ".join(f"{ds}: {n}" for ds, n in sorted(per_ds.items())), ""]
    print("configurations per dataset:", dict(per_ds))

    # --- RQ1 / RQ3: SFAR, BR, CAR by fault class
    classes = {"Representation-preserving (F1-F3)": REPR, "Information-losing (F4, F5)": ("F4", "F5"),
               "Serving path (F6)": ("F6",), "Source layer, negative control (N1)": ("N1",)}
    for metric in ("SFA", "BR", "CAR"):
        md += [f"## {metric}{'R' if metric == 'SFA' else ''} by loop and fault class (95% Wilson CI)", "",
               "| Loop | " + " | ".join(classes) + " |", "|" + " --- |" * (len(classes) + 1)]
        for lp in loops:
            cells = []
            for ks in classes.values():
                v = [bool(r[metric]) for r in fault_rows if r["loop"] == lp and r["fault_kind"] in ks]
                cells.append(f"{fmt(wilson(sum(v), len(v)))} (n={len(v)})")
            md.append(f"| {lp} | " + " | ".join(cells) + " |")
        md.append("")

    # --- descriptive: the same tables split by scenario (pre-specified tests below stay pooled)
    md += ["## SFAR and BR by scenario (descriptive)", "",
           "| Dataset | Scenario | Loop | SFAR | BR | n |", "| --- | --- | --- | --- | --- | --- |"]
    for ds in sorted({r["dataset"] for r in fault_rows}):
        for sc in ("fault_only", "fault_with_drift"):
            for lp in loops:
                rr = [r for r in fault_rows if r["dataset"] == ds and r["scenario"] == sc and r["loop"] == lp
                      and r["fault_kind"] in T_SP]
                if rr:
                    md.append(f"| {ds} | {sc} | {lp} | {fmt(wilson(sum(bool(r['SFA']) for r in rr), len(rr)))} | "
                              f"{fmt(wilson(sum(bool(r['BR']) for r in rr), len(rr)))} | {len(rr)} |")
    md.append("")

    # --- RQ2: hidden cost under B0
    md += ["## Absorption cost and fix-time regression under B0 (q = -log loss; 95% bootstrap CI)", "",
           "| Fault | Model | AC | FTR | AC (task metric) | FTR (task metric) | n |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for fk in ("F1", "F2", "F3", "F4", "F5", "N1"):
        for m in ("gbt", "lr"):
            rr = [r for r in fault_rows if r["loop"] == BASE and r["fault_kind"] == fk and r["model"] == m
                  and r.get("AC") is not None]
            if rr:
                md.append(f"| {fk} | {m} | {fmt(boot([r['AC'] for r in rr]), False)} | "
                          f"{fmt(boot([r['FTR'] for r in rr]), False)} | {fmt(boot([r.get('AC_task') for r in rr]), False)} | "
                          f"{fmt(boot([r.get('FTR_task') for r in rr]), False)} | {len(rr)} |")
    md.append("")

    # --- legitimate updates
    md += ["## Legitimate updates (control scenarios)", "",
           "| Loop | Scenario | LUBR (events) | runs with >= 1 blocked | mean LUG | time to update (batches) |",
           "| --- | --- | --- | --- | --- | --- |"]
    ctrl = [r for r in rows if r["fault_kind"] == "none"]
    for lp in loops:
        for sc in ("drift_only", "approved_change"):
            rr = [r for r in ctrl if r["loop"] == lp and r["scenario"] == sc]
            ev = sum(r.get("legit_events", 0) for r in rr)
            bl = sum(r.get("legit_blocked", 0) for r in rr)
            runs_bl = [r.get("legit_blocked", 0) > 0 for r in rr if r.get("legit_events", 0) > 0]
            lug = boot([g for r in rr for g in r.get("LUG", [])])
            ttu = [r["time_to_update"] for r in rr if r.get("time_to_update") is not None]
            md.append(f"| {lp} | {sc} | {fmt(wilson(bl, ev))} (n={ev}) | {fmt(wilson(sum(runs_bl), len(runs_bl)))} | "
                      f"{fmt(lug, False)} | {np.median(ttu) if ttu else 'n/a'} |")
    md.append("")

    # --- D13: ACS Income 2018 uses a new occupation code list (a natural source-layer change);
    #     legitimate-update metrics are reported for 2015-2017 and for 2018 separately
    acs = [r for r in ctrl if r["dataset"] == "acs_income" and "legit_t" in r]
    if acs:
        md += ["## ACS Income: legitimate updates before and after the 2018 occupation recoding (D13)", "",
               "| Loop | Period | legitimate updates | blocked | LUBR |", "| --- | --- | --- | --- | --- |"]
        for lp in loops:
            for name, sel in (("2015-2017", lambda t: t < args_split), ("2018", lambda t: t >= args_split)):
                ev = sum(1 for r in acs if r["loop"] == lp for t in r["legit_t"] if sel(t))
                bl = sum(1 for r in acs if r["loop"] == lp for t in r["legit_blocked_t"] if sel(t))
                md.append(f"| {lp} | {name} | {ev} | {bl} | {fmt(wilson(bl, ev))} |")
        md.append("")
        absorbed_2018 = sum(1 for r in fault_rows if r["dataset"] == "acs_income" and r["loop"] == BASE
                            for t in r.get("absorbed_t", []) if t >= args_split)
        absorbed_all = sum(1 for r in fault_rows if r["dataset"] == "acs_income" and r["loop"] == BASE
                           for t in r.get("absorbed_t", []))
        md += [f"ACS fault runs, B0: {absorbed_2018} of {absorbed_all} absorption events occurred in 2018 "
               "(after the recoding; all fault onsets are before 2018 by construction).", ""]

    # --- hypothesis tests
    def paired(metric, kinds, x=BASE, y=MAIN):
        out = []
        for d in by.values():
            if x in d and y in d and d[x]["fault_kind"] in kinds and d[x].get("in_interval") and d[y].get("in_interval"):
                out.append((bool(d[x][metric]), bool(d[y][metric])))
        return out

    tests = {"H1": mcnemar_greater(paired("SFA", T_SP))}
    cvg_f = [v for r in fault_rows if r["loop"] == BASE and r["fault_kind"] in REPR for v in r.get("cvg_fault", [])]
    cvg_l = [v for r in ctrl if r["loop"] == BASE for v in r.get("cvg_legit", [])]
    if cvg_f and cvg_l:
        u = mannwhitneyu(cvg_f, cvg_l, alternative="greater")
        tests["H2"] = {"n_fault": len(cvg_f), "n_legit": len(cvg_l), "median_fault": float(np.median(cvg_f)),
                       "median_legit": float(np.median(cvg_l)), "p": float(u.pvalue)}
    else:
        tests["H2"] = {"p": 1.0, "note": "not enough CVG samples"}
    tests["H3"] = mcnemar_greater([(y, x) for x, y in paired("CAR", T_SP)])
    def blocked_any(r):
        """>= 1 blocked legitimate update; for ACS Income only before the 2018 recoding (D13)."""
        ts = r.get("legit_blocked_t")
        if ts is None:
            return r.get("legit_events", 0) > 0 and r.get("legit_blocked", 0) > 0
        if r["dataset"] == "acs_income":
            ts = [t for t in ts if t < args_split]
        return len(ts) > 0

    h4 = []
    for d in by.values():
        if "B2" in d and MAIN in d and d[MAIN]["fault_kind"] == "none":
            h4.append((blocked_any(d["B2"]), blocked_any(d[MAIN])))
    tests["H4"] = mcnemar_greater(h4)
    adj = holm({k: tests[k]["p"] for k in ("H1", "H2", "H3", "H4")})
    for k, v in adj.items():
        tests[k]["p_holm"] = v
        tests[k]["supported_at_0.05"] = v < 0.05
    n1 = paired("SFA", ("N1",), x="CLEAN-A+B+C-noRC", y=BASE)
    tests["H3_negative_control_N1"] = {
        "SFAR_noRC": wilson(sum(x for x, _ in n1), len(n1))[0] if n1 else None,
        "SFAR_B0": wilson(sum(y for _, y in n1), len(n1))[0] if n1 else None,
        "expectation": "noRC no better than B0 (similar SFAR)"}
    a_per, b_per = [], []
    for d in by.values():
        m, b = d.get(MAIN), d.get(BASE)
        if m and m.get("n_triggers") and m.get("stage_a_secs"):
            a_per.append(m["stage_a_secs"] / m["n_triggers"])
        if b and b.get("n_triggers") and b.get("secs"):
            b_per.append(b["secs"] / b["n_triggers"])
    tests["H5_descriptive"] = {
        "stage_a_secs_per_trigger_median": float(np.median(a_per)) if a_per else None,
        "B0_secs_per_retraining_trigger_median": float(np.median(b_per)) if b_per else None,
        "note": "B0 runs first in each configuration and pays for building the retraining window and fitting "
                "the candidate, so its time per trigger approximates the cost of one retraining step"}
    md += ["## Hypothesis tests (one-sided; Holm-adjusted)", "", "```", json.dumps(tests, indent=2, default=float), "```"]

    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "tests.json"), "w") as f:
        json.dump(tests, f, indent=2, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
