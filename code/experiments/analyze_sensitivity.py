"""RQ4 sensitivity analysis (decision D14). Exploratory: no multiplicity correction.

  python -m experiments.analyze_sensitivity results/sens_cic*.jsonl results/sens_acs*.jsonl --out report_sens/

Reports, for each CLEAN-A+B+C variant (k_min, number of critical features, raw-contract range):
SFAR, BR and CAR by fault class, legitimate-update block rates, and paired exact two-sided McNemar
tests against the current setting (k=2, c=2, rc=1). Also: SFAR for observation windows H = 3, 5, 10,
and SFAR by fault severity.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from scipy.stats import binom

from .analyze import load, wilson, fmt

BASE = "CLEAN-A+B+C|k=2|c=2|rc=1"
CLASSES = {"F1-F3": ("F1", "F2", "F3"), "F4, F5": ("F4", "F5"), "F6": ("F6",), "N1": ("N1",)}
ACS_2018 = 24


def label(loop):
    if loop == "B0":
        return "B0"
    p = dict(x.split("=") for x in loop.split("|")[1:])
    return f"k_min={p['k']}, critical={p['c']}, contracts x{p['rc']}"


def mcnemar_two_sided(pairs):
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    n = b + c
    p = min(1.0, 2 * float(binom.cdf(min(b, c), n, 0.5))) if n else 1.0
    return b, c, p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="report_sens")
    a = ap.parse_args(argv)
    rows = load(a.results)
    os.makedirs(a.out, exist_ok=True)
    loops = sorted({r["loop"] for r in rows}, key=lambda l: (l != "B0", l != BASE, l))
    by = defaultdict(dict)
    for r in rows:
        by[(r["dataset"], r["config_key"])][r["loop"]] = r
    per_ds = defaultdict(int)
    for (ds, _k) in by:
        per_ds[ds] += 1
    fault = [r for r in rows if r["fault_kind"] != "none" and r.get("in_interval")]
    ctrl = [r for r in rows if r["fault_kind"] == "none"]
    out = {}
    md = [f"# RQ4 sensitivity ({len(by)} configurations; " +
          ", ".join(f"{d}: {n}" for d, n in sorted(per_ds.items())) + ")", "",
          "Exploratory analysis (decision D14): no multiplicity correction.", ""]

    for metric in ("SFA", "BR", "CAR"):
        md += [f"## {metric}{'R' if metric == 'SFA' else ''} by variant and fault class", "",
               "| Variant | " + " | ".join(CLASSES) + " |", "|" + " --- |" * (len(CLASSES) + 1)]
        for lp in loops:
            cells = []
            for name, ks in CLASSES.items():
                v = [bool(r[metric]) for r in fault if r["loop"] == lp and r["fault_kind"] in ks]
                w = wilson(sum(v), len(v))
                out.setdefault(label(lp), {})[f"{metric}_{name}"] = {"rate": w[0], "n": len(v)}
                cells.append(f"{fmt(w)} (n={len(v)})")
            md.append(f"| {label(lp)} | " + " | ".join(cells) + " |")
        md.append("")

    md += ["## Legitimate-update block rate by variant (ACS: batches before 2018, D13)", "",
           "| Variant | drift only | approved change |", "| --- | --- | --- |"]
    for lp in loops:
        cells = []
        for sc in ("drift_only", "approved_change"):
            ev = bl = 0
            for r in ctrl:
                if r["loop"] != lp or r["scenario"] != sc:
                    continue
                keep = (lambda t: t < ACS_2018) if r["dataset"] == "acs_income" else (lambda t: True)
                ev += sum(1 for t in r.get("legit_t", []) if keep(t))
                bl += sum(1 for t in r.get("legit_blocked_t", []) if keep(t))
            w = wilson(bl, ev)
            out.setdefault(label(lp), {})[f"LUBR_{sc}"] = {"rate": w[0], "n": ev}
            cells.append(f"{fmt(w)} (n={ev})")
        md.append(f"| {label(lp)} | " + " | ".join(cells) + " |")
    md.append("")

    md += ["## Paired comparison with the current setting (exact two-sided McNemar)", "",
           "b = configurations where only the variant has the property, c = only the current setting.", "",
           "| Variant | Property | Faults | b | c | p |", "| --- | --- | --- | --- | --- | --- |"]
    for lp in loops:
        if lp in ("B0", BASE):
            continue
        for metric, ks, nm in (("SFA", ("F4", "F5"), "F4, F5"), ("CAR", ("F4", "F5"), "F4, F5"),
                               ("BR", ("F6",), "F6"), ("CAR", ("F6",), "F6"), ("SFA", ("F1", "F2", "F3"), "F1-F3")):
            pairs = [(bool(d[lp][metric]), bool(d[BASE][metric])) for d in by.values()
                     if lp in d and BASE in d and d[BASE]["fault_kind"] in ks
                     and d[lp].get("in_interval") and d[BASE].get("in_interval")]
            b, c, p = mcnemar_two_sided(pairs)
            md.append(f"| {label(lp)} | {metric} | {nm} | {b} | {c} | {p:.3g} |")
        pairs = []
        for d in by.values():
            if lp in d and BASE in d and d[BASE]["fault_kind"] == "none":
                f = lambda r: any(t < ACS_2018 or r["dataset"] != "acs_income" for t in r.get("legit_blocked_t", []))
                pairs.append((f(d[lp]), f(d[BASE])))
        b, c, p = mcnemar_two_sided(pairs)
        md.append(f"| {label(lp)} | run blocks >= 1 legitimate update | controls | {b} | {c} | {p:.3g} |")
    md.append("")

    md += ["## Observation window H (SFAR)", "", "| Loop | Fault class | H=3 | H=5 | H=10 |", "| --- | --- | --- | --- | --- |"]
    for lp in ("B0", BASE):
        for name, ks in CLASSES.items():
            if name == "F6":
                continue
            rr = [r for r in fault if r["loop"] == lp and r["fault_kind"] in ks]
            cells = [fmt(wilson(sum(bool(r.get(f"SFA_H{h}")) for r in rr), len(rr))) for h in (3, 5, 10)]
            md.append(f"| {label(lp)} | {name} | " + " | ".join(cells) + " |")
    md.append("")

    md += ["## Fault severity (SFAR)", "", "| Loop | Fault class | severity 0.2 | severity 1.0 |", "| --- | --- | --- | --- |"]
    for lp in ("B0", BASE):
        for name, ks in CLASSES.items():
            if name == "F6":
                continue
            cells = []
            for sev in (0.2, 1.0):
                rr = [r for r in fault if r["loop"] == lp and r["fault_kind"] in ks and r["severity"] == sev]
                cells.append(f"{fmt(wilson(sum(bool(r['SFA']) for r in rr), len(rr)))} (n={len(rr)})")
            md.append(f"| {label(lp)} | {name} | " + " | ".join(cells) + " |")

    with open(os.path.join(a.out, "sensitivity.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "sensitivity.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
