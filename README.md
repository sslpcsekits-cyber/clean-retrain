# CLEAN-Retrain: research artifact

Implementation, evaluation code, raw results and AWS evidence for the paper
**"When Retraining Launders Pipeline Bugs: Measuring and Preventing Silent Fault Absorption in
Automated MLOps"** (under review).

Every number in Section 9 of the paper can be regenerated from the raw result files in `results/`
with `scripts/verify_results.py`. Every number in Section 8 can be regenerated from `evidence_aws/`.

---

## 1. Contents

| Folder | What it holds |
| --- | --- |
| `code/clean_retrain/` | The method: Stage A (paired replay), Stage B (dual-context gate), Stage C (baseline invariant), calibration, sample size, fault injectors |
| `code/experiments/` | Evaluation (Section 6): stream simulator, the eight loops, metrics, grid runner, queue runner, drift check, analysis and sensitivity analysis, dataset loaders |
| `code/aws/` | AWS reference implementation (Section 7): CloudFormation stack, Step Functions controller, Lambdas, SageMaker job scripts |
| `code/tests/` | 50 unit tests |
| `notebooks/` | Google Colab notebooks used for the evaluation runs |
| `results/` | Raw result files (4,320 main and 4,320 sensitivity loop runs) and the reports. **See `results/README.md`** |
| `evidence_aws/` | AWS feasibility-check evidence (account ID redacted) and the script that regenerates Section 8 |
| `scripts/verify_results.py` | Checks the result files and reproduces the paper's headline numbers |
| `docs/` | Step-by-step AWS run guide |

## 2. Requirements

- Python 3.10–3.13; packages in `code/requirements.txt`. The reported runs used scikit-learn 1.6.1 and
  XGBoost 3.4.1 on Google Colab CPU runtimes. **No GPU is needed.**
- Data, downloaded by the code or the notebooks:
  - **CIC-IDS2017, corrected release** (Engelen et al., 2021): `https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip`
    (one CSV per weekday).
  - **ACS Income** (California, survey years 2014–2018) through the `folktables` package.
- AWS reproduction only: an AWS account (Section 4 below).

## 3. Quick check (5 minutes, any machine)

```bash
cd code
python -m pip install -r requirements.txt
python -m unittest discover tests          # expect: Ran 50 tests ... OK
python examples/demo_b0_vs_clean.py        # B0 accepts a faulty model; CLEAN-Retrain blocks it
```

## 4. Reproducing the paper

### Section 9 (main results and RQ4 sensitivity) from the released raw results
```bash
python scripts/verify_results.py           # from the package root
```
It checks that all 16 result files are complete, regenerates the reports into
`results/reports_regenerated/`, and compares the headline numbers (SFAR, CAR, hypothesis outcomes,
sensitivity) with the values printed in the paper. Expected final line: `All checks passed.`

### Section 9 from scratch (about 12 h of Colab CPU time for the main grid, the same again for RQ4)
The notebooks install the code from a zip in Google Drive. Create it once from the package root:
`cp -r code clean-retrain && zip -r clean-retrain.zip clean-retrain`, then upload `clean-retrain.zip`
to the top level of *My Drive*.

1. Open `notebooks/CLEAN_Retrain_Route2.ipynb` in Google Colab (CPU runtime) and follow its cells:
   tests, data download, measured drift (`drift_check`), then the main grid in four parts per dataset.
2. For the RQ4 sensitivity runs, use `notebooks/CLEAN_Retrain_Sensitivity_NewAccount.ipynb`, which runs
   the remaining parts two at a time with `experiments.run_queue`.
3. Analyse with `python -m experiments.analyze <main files>` and
   `python -m experiments.analyze_sensitivity <sensitivity files>`, or with `scripts/verify_results.py`.

The simulator is deterministic: the same configuration gives the same result on any machine and with
any number of parallel workers (verified; see `code/CHANGELOG.md`, v1.3.1 and v1.5).

### Section 8 (AWS feasibility check)
```bash
python evidence_aws/summarise_evidence.py
```
Regenerates every number of Section 8 from the exported Step Functions executions and DynamoDB decision
records (`evidence_aws/public/`). To repeat the check on AWS, follow `docs/CLEAN-Retrain_AWS_Run_Guide.docx`
with the code in `code/aws/`; it takes about two hours and should be cleaned up the same day.

## 5. Where each part of the paper comes from

| Paper | Source |
| --- | --- |
| Section 4 (Stages A–C), Algorithm 1, Table 4 | `code/clean_retrain/stage_a.py`, `stage_b.py`, `stage_c.py` |
| Section 6 (protocol), Table 5 (faults) | `code/experiments/simulate.py`, `pipeline.py`, `data.py`, `run_grid.py` |
| Section 6.7, Table 6 (decisions D1–D14) | Implemented as documented in `code/experiments/README_ROUTE2.md` |
| Section 7 (AWS reference implementation) | `code/aws/` |
| Section 8 (feasibility check), Tables 8–9 | `evidence_aws/` |
| Section 9.1 (measured shift) | `results/drift/drift_cic.csv`, `drift_acs.csv` (`experiments.drift_check`) |
| Section 9.2–9.6, Tables 10–13 and 15 | `results/main/` → `experiments.analyze` |
| Section 9.7 (sensitivity), Table 14 | `results/sensitivity/` → `experiments.analyze_sensitivity` |

## 6. Version
Code v1.5. The full development history, including the defects found and fixed while operating the
system and building the simulator, is in `code/CHANGELOG.md`.

## 7. Licence and citation
See `LICENSE` and `CITATION.cff`. The datasets keep their own licences and terms of use; they are not
redistributed here.
