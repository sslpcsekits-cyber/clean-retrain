# results/: raw result files

Place the result files produced by the Colab runs here, with exactly these names. Each line is one loop
run (JSON); each configuration writes 8 lines. `scripts/verify_results.py` checks them.

| Folder | Files | Configurations (lines) |
| --- | --- | --- |
| `main/` | `cic.jsonl`, `cic_p1.jsonl`, `cic_p2.jsonl`, `cic_p3.jsonl` | 73, 73, 72, 72 (584, 584, 576, 576) |
| `main/` | `acs.jsonl`, `acs_p1.jsonl`, `acs_p2.jsonl`, `acs_p3.jsonl` | 73, 73, 72, 72 (584, 584, 576, 576) |
| `sensitivity/` | `sens_cic_p0.jsonl` … `sens_cic_p3.jsonl` | 73, 73, 72, 72 (584, 584, 576, 576) |
| `sensitivity/` | `sens_acs_p0.jsonl` … `sens_acs_p3.jsonl` | 73, 73, 72, 72 (584, 584, 576, 576) |
| `drift/` | `drift_cic.csv`, `drift_acs.csv` | measured shift per batch (Section 9.1) |
| `reports/` | `results.md`, `tests.json`, `sensitivity.md` | reports as produced in the study |

ACS Income F4 configurations are recorded as "not applicable" (decision D8); they still count as
configurations in the files. Files must not be edited: the verification script recomputes every
reported number from them. The `*.stream.pkl` cache files from the runs are not needed.

After adding the files, record their checksums so reviewers can confirm they are unchanged:
`sha256sum results/*/*.jsonl results/drift/*.csv > results/SHA256SUMS` (run from the package root).
