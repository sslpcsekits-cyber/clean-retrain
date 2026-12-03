"""Verify the result files and reproduce the paper's headline numbers from them.

  python scripts/verify_results.py            # from the package root

1. Checks that all 16 raw result files are present and complete (configurations per part).
2. Regenerates the reports with the released analysis code into results/reports_regenerated/.
3. Recomputes headline numbers of Section 9 and compares them with the values printed in the paper.

Exit code 0 if every check passes. Only the Python standard library, numpy and scipy are needed
(plus the package code in code/).
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

from experiments.analyze import load, wilson            # noqa: E402

RES = os.path.join(ROOT, "results")
PART_SIZES = [73, 73, 72, 72]
# main grid: parts 0..3 of each dataset; file names as produced in the Colab runs
MAIN = {"cic": ["cic.jsonl", "cic_p1.jsonl", "cic_p2.jsonl", "cic_p3.jsonl"],
        "acs": ["acs.jsonl", "acs_p1.jsonl", "acs_p2.jsonl", "acs_p3.jsonl"]}
SENS = {ds: [f"sens_{ds}_p{p}.jsonl" for p in range(4)] for ds in ("cic", "acs")}

failures = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


def configs(path):
    keys = set()
    with open(path) as f:
        for line in f:
            try:
                keys.add(json.loads(line)["config_key"])
            except (json.JSONDecodeError, KeyError):
                pass
    return len(keys)


def main():
    print("1. Raw result files")
    for kind, table, sub in (("main", MAIN, "main"), ("sensitivity", SENS, "sensitivity")):
        for ds, files in table.items():
            for part, fn in enumerate(files):
                p = os.path.join(RES, sub, fn)
                if not os.path.exists(p):
                    check(f"{kind} {fn}", False, "missing")
                    continue
                n = configs(p)
                check(f"{kind} {fn}", n == PART_SIZES[part], f"{n}/{PART_SIZES[part]} configurations")
    if failures:
        print("\nAdd the missing or incomplete files to results/ (see results/README.md) and run again.")
        sys.exit(1)

    print("\n2. Regenerating reports")
    out = os.path.join(RES, "reports_regenerated")
    main_files = [os.path.join(RES, "main", f) for fs in MAIN.values() for f in fs]
    sens_files = [os.path.join(RES, "sensitivity", f) for fs in SENS.values() for f in fs]
    for mod, files, sub in (("experiments.analyze", main_files, "main"),
                            ("experiments.analyze_sensitivity", sens_files, "sensitivity")):
        r = subprocess.run([sys.executable, "-m", mod, *files, "--out", os.path.join(out, sub)],
                           cwd=os.path.join(ROOT, "code"), capture_output=True, text=True)
        check(f"{mod} runs", r.returncode == 0, r.stderr[-300:] if r.returncode else f"written to {out}/{sub}")

    print("\n3. Headline numbers of Section 9 (tolerance 0.05 percentage points)")
    rows = load(main_files)
    fault = [r for r in rows if r["fault_kind"] != "none" and r.get("in_interval")]
    per_ds = {}
    for r in rows:
        per_ds.setdefault(r["dataset"], set()).add(r["config_key"])
    check("configurations analysed: CIC-IDS2017 290, ACS Income 250",
          {k: len(v) for k, v in per_ds.items()} == {"cic_ids2017": 290, "acs_income": 250},
          str({k: len(v) for k, v in per_ds.items()}))

    def rate(loop, metric, kinds):
        v = [bool(r[metric]) for r in fault if r["loop"] == loop and r["fault_kind"] in kinds]
        return wilson(sum(v), len(v))[0] * 100, len(v)

    R, I = ("F1", "F2", "F3"), ("F4", "F5")
    expected = [("SFAR B0, F1-F3", "B0", "SFA", R, 94.9, 237),
                ("SFAR B0, F4-F5", "B0", "SFA", I, 55.1, 78),
                ("SFAR CLEAN-A+B+C, F1-F3", "CLEAN-A+B+C", "SFA", R, 0.0, 237),
                ("SFAR CLEAN-A+B+C, F4-F5", "CLEAN-A+B+C", "SFA", I, 25.6, 78),
                ("CAR CLEAN-A+B+C, F1-F3", "CLEAN-A+B+C", "CAR", R, 74.7, 237),
                ("SFAR CLEAN-A+B+C-noRC, N1", "CLEAN-A+B+C-noRC", "SFA", ("N1",), 100.0, 80)]
    for name, loop, metric, kinds, val, n in expected:
        got, m = rate(loop, metric, kinds)
        check(name, abs(got - val) < 0.05 and m == n, f"{got:.1f}% (n={m}); paper: {val}% (n={n})")

    tests = json.load(open(os.path.join(out, "main", "tests.json")))
    for h, supported in (("H1", True), ("H2", True), ("H3", True), ("H4", False)):
        check(f"{h} supported = {supported}", tests[h]["supported_at_0.05"] == supported,
              f"Holm-adjusted p = {tests[h]['p_holm']:.3g}")
    sens = json.load(open(os.path.join(out, "sensitivity", "sensitivity.json")))
    for variant, key, val in (("k_min=1, critical=2, contracts x1", "CAR_F1-F3", 91.6),
                              ("k_min=2, critical=2, contracts x5", "SFA_F4, F5", 51.3),
                              ("k_min=2, critical=2, contracts x5", "LUBR_drift_only", 44.6)):
        got = sens[variant][key]["rate"] * 100
        check(f"sensitivity {variant}: {key}", abs(got - val) < 0.05, f"{got:.1f}%; paper: {val}%")

    print("\nAll checks passed." if not failures else f"\n{len(failures)} check(s) failed: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
