"""Regenerate the numbers reported in Section 8 (Feasibility Check) from the exported evidence.

Usage (from the package root):
    python evidence_aws/summarise_evidence.py
Reads   evidence_aws/public/v1.2/*.json (complete record: all 32 executions, all decision rows)
        evidence_aws/annotations.json   (facts checked manually in the execution history)
Writes  evidence_aws/summary/feasibility_numbers.json
        evidence_aws/summary/feasibility_summary.md
Only the Python standard library is needed.
"""
import collections
import datetime as dt
import json
import statistics
from pathlib import Path

EV = Path(__file__).resolve().parent          # evidence_aws/
decisions = json.loads((EV / "public/v1.2/decisions_v12.json").read_text())["Items"]
executions = json.loads((EV / "public/v1.2/executions_v12.json").read_text())["executions"]
notes = json.loads((EV / "annotations.json").read_text())
early = set(notes["breaker_open_early"])


def secs(x):
    return (dt.datetime.fromisoformat(x["stopDate"]) - dt.datetime.fromisoformat(x["startDate"])).total_seconds()


def stats(v):
    return {"n": len(v), "min": round(min(v), 1), "median": round(statistics.median(v), 1),
            "max": round(max(v), 1)} if v else {"n": 0}


done = [x for x in executions if "stopDate" in x]
full = [secs(x) for x in done if x["status"] == "SUCCEEDED" and secs(x) > 60]
breaker_early = [secs(x) for x in done if x["name"] in early]
duplicates = [secs(x) for x in done if x["status"] == "SUCCEEDED" and secs(x) <= 60 and x["name"] not in early]
failed = [secs(x) for x in done if x["status"] == "FAILED"]

dec = collections.Counter(i.get("decision", {}).get("S", "incomplete (IN_PROGRESS)") for i in decisions)
groups = collections.Counter(
    (i["decision"]["S"], i["d_pipe"]["S"], i["d_raw"]["S"], i["evidence_hash"]["S"])
    for i in decisions if "d_pipe" in i)
fault_days = sorted({dt.datetime.fromtimestamp(int(i["created_at"]["N"]), dt.timezone.utc).date().isoformat()
                     for i in decisions if i.get("decision", {}).get("S") == "transformation"})
divergent_forms = collections.Counter(
    ",".join(x["S"] for x in i["divergent"]["L"]) or "(empty)" for i in decisions if "divergent" in i)
replay_invalid = [{"error_type": i.get("error_type", {}).get("S"), "cause": i.get("error_cause", {}).get("S", "")[:90]}
                  for i in decisions if i.get("decision", {}).get("S") == "replay_invalid"]

numbers = {
    "executions_total": len(executions),
    "execution_dates": sorted(collections.Counter(x["startDate"][:10] for x in executions).items()),
    "latency_seconds": {"full_paired_replay": stats(full), "duplicate_suppressed": stats(duplicates),
                        "breaker_open_early": stats(breaker_early), "ended_in_failure": stats(failed)},
    "decision_rows": dict(dec),
    "decision_groups": [{"decision": k[0], "d_pipe": float(k[1]), "d_raw": float(k[2]),
                         "evidence_hash": k[3][:16], "rows": n} for k, n in groups.most_common()],
    "transformation_decision_days": fault_days,
    "divergent_list_forms": dict(divergent_forms),
    "replay_invalid_rows": replay_invalid,
}
out = EV / "summary"
out.mkdir(exist_ok=True)
(out / "feasibility_numbers.json").write_text(json.dumps(numbers, indent=2))

L = numbers["latency_seconds"]
md = ["# Feasibility check: numbers regenerated from evidence", "",
      f"Executions: {len(executions)} ({', '.join(f'{d}: {n}' for d, n in numbers['execution_dates'])})", "",
      "| Category | n | min (s) | median (s) | max (s) |", "| --- | --- | --- | --- | --- |"]
for k, label in (("full_paired_replay", "Full paired replay"), ("duplicate_suppressed", "Duplicate suppressed"),
                 ("breaker_open_early", "Breaker open, stopped before replay"),
                 ("ended_in_failure", "Ended in failure (fail closed)")):
    s = L[k]
    md.append(f"| {label} | {s['n']} | {s.get('min', '-')} | {s.get('median', '-')} | {s.get('max', '-')} |")
md += ["", "| Decision | d_pipe | d_raw | Evidence hash (prefix) | Rows |", "| --- | --- | --- | --- | --- |"]
md += [f"| {g['decision']} | {g['d_pipe']:.3f} | {g['d_raw']:.4f} | {g['evidence_hash']} | {g['rows']} |"
       for g in numbers["decision_groups"]]
md += ["", f"Transformation decisions recorded on: {', '.join(fault_days)}",
       f"Decision rows by type: {dict(dec)}",
       f"Forms of the divergent list (v1.0 duplicated, v1.1+ de-duplicated): {dict(divergent_forms)}", "",
       "replay_invalid rows (v1.1+):"]
md += [f"- {r['error_type']}: {r['cause']}..." for r in replay_invalid]
(out / "feasibility_summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
