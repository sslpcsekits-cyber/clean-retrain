# Route 2: running the evaluation protocol (paper Section 6)

This folder contains the evaluation code: the stream simulator, all eight retraining loops, the
metrics of Section 5, and the pre-specified statistics. It needs no AWS and runs in Google Colab
(CPU is enough).

| File | Role |
| --- | --- |
| `data.py` | Streams: synthetic generator, CIC-IDS2017 (corrected) loader, ACS Income loader |
| `pipeline.py` | Feature pipeline (reference-table join, imputation, vocabulary, derived feature) and faults F1–F6, N1, A1 |
| `simulate.py` | Runs one configuration through B0, B1, B2, B3, CLEAN-A, CLEAN-A+C, CLEAN-A+B+C and CLEAN-A+B+C-noRC |
| `run_grid.py` | Runs the grid of Section 6.6; resumable, can be split into parts |
| `analyze.py` | Tables (Wilson / bootstrap CIs) and tests for H1–H5 with Holm correction |
| `../../notebooks/CLEAN_Retrain_Route2.ipynb` | Colab notebook with every step below (in the artifact's `notebooks/` folder) |

Before running anything else, run the 47 tests: `python -m unittest discover tests`.

---

## Step-by-step in Google Colab

### 1. Prepare Google Drive (once)
Results must survive a Colab disconnect, so everything is written to Drive. In Drive, create
`MyDrive/clean_retrain/` with three sub-folders:
- `code/`: the contents of this package's `code/` folder
- `data/cic2017/`: the corrected CIC-IDS2017 CSV files (step 2)
- `results/`: empty; the runner writes here

### 2. Get the data
- **CIC-IDS2017, corrected release (Engelen et al., 2021).** Download the CSV files from the
  authors' page given in their paper (downloads.distrinet-research.be/WTMC2021). Put one CSV per weekday into
  `data/cic2017/`. Each file name must contain the weekday (Monday … Friday); the loader reads the
  day from the name. Do not use the original CIC CSVs: the paper's protocol specifies the
  corrected release.
- **ACS Income.** Nothing to download by hand. The `folktables` package downloads the survey
  files on first use, about 1–2 GB for California 2014–2018; they are cached in `data/acs/`.

### 3. Open the notebook
Upload `CLEAN_Retrain_Route2.ipynb` to Colab (File → Upload notebook). Its cells:
0. Install or update the code from `clean-retrain.zip` in My Drive (once, or when you get a new zip).
1. **Setup — run first in every session.**
2. Tests (expect 46 OK) and a 3-second speed check.
3. Download and unpack the corrected CIC-IDS2017 (once).
4. Measured drift for each dataset (once).
5. ACS diagnostic for the 2018 occupation recoding (once).
6. The grid, one cell per part: CIC parts 0–3, then ACS parts 0–3, all appending to `cic.jsonl` / `acs.jsonl`.
7. Optional parallel tab: runs one part into its own file (`cic_p2.jsonl`, …). Never run the same part twice at once.
8. Progress across all result files.
9. Analysis of all result files (duplicates are ignored automatically).

### 4. Check the data before the full run
The notebook prints, for each dataset, the number of rows per batch, the features, the
attack rate per batch (CIC) and the maximum per-feature PSI of each batch against the initial
window. Section 6.2 of the paper requires that natural drift is called "natural" only if it is
measurable. Save this table: it belongs in the Results section.

### 5. Run the grid
Per dataset there are 290 configurations (260 fault, 30 control); each runs all eight loops on the same stream. Runtime
depends on the dataset and model: expect roughly 0.5–3 minutes per configuration on Colab CPU, so
plan for several sessions. Use parts and the time guard:
```
!cd /content/drive/MyDrive/clean_retrain/code && python -m experiments.run_grid --dataset cic \
   --data-dir /content/drive/MyDrive/clean_retrain/data/cic2017 \
   --out /content/drive/MyDrive/clean_retrain/results/cic.jsonl --part 0 --parts 4 --max-minutes 300
```
Re-running the same command after a disconnect continues where it stopped. Run parts 0–3 for
`cic`, then the same for `acs` (`--dataset acs --data-dir .../data/acs`). Several Colab accounts,
or several notebooks writing to different `--out` files, can run parts in parallel. The analysis
reads all files.

To keep each run tractable, the loader subsamples to 20,000 rows per batch (`--rows`) and
training uses up to 3,000 rows per batch (`--train-rows`). Report both values in the paper.

### 6. Analyse
```
!cd /content/drive/MyDrive/clean_retrain/code && python -m experiments.analyze \
   ../results/cic.jsonl ../results/acs.jsonl --out ../results/report
```
This writes `results/report/results.md` (tables for the Results section) and `tests.json`
(H1–H5 with Holm-adjusted p-values). Report every hypothesis, including those not supported.

---

## Protocol decisions made in the implementation

The paper's protocol fixes the design; implementing it required the decisions below. **Add them
to the paper (Section 6) before analysing real data.** That way the decisions are still fixed in
advance of the results.

| # | Decision | Reason |
| --- | --- | --- |
| D1 | An injected fault stays active until the end of the stream; fix-time regression is measured counterfactually (the absorbed model scored on canonical features of the next batch) | Repairing the fault inside the stream would make post-repair alarms ambiguous for the silence test |
| D2 | A deployed candidate counts as trained on fault-affected features if ≥ 50% of its training rows come from faulty batches | Retraining windows mix pre-fault and post-fault batches |
| D3 | Attributable alarm: a drift alarm on a feature the fault changes, or a performance alarm while the fault is active. The changed features are determined empirically by comparing faulty and clean outputs | Makes condition (v) of Definition 3.2 computable |
| D4 | Stage A raw-layer decision uses the maximum per-feature PSI (`raw_aggregate="max"`) | The drift monitor alarms on any single feature. A weighted mean over many features stays below τ when one feature drifts, which would make Stage A ignore genuine drift the monitor reported |
| D5 | PSI on numeric features with ≤ 10 distinct reference values uses bins midway between those values | A joined per-category value moves slightly every batch; quantile bins made such features alarm constantly. This was found while building the simulator |
| D6 | Stage A replays the production **serving** path | Required for F6 (serving-only fault) to be observable |
| D7 | Block rate counts a trigger as safe if no model trained on fault-affected features was deployed; for F6 (training features correct), safe means nothing was deployed while the fault was active | BR as defined in Section 5 would otherwise count F6 deployments as safe |
| D8 | F5 runs at severity 1.0 only (a stale join affects every row); F4 is not applicable to ACS Income (no missing values in the selected features) | Grid cells without meaning are recorded as not applicable |
| D9 | An eighth loop, CLEAN-A+B+C-noRC (no raw-data contracts), is included | Needed for the negative-control clause of H3 |
| D10 | Legitimate updates are counted per loop, against that loop's own incumbent; H4 compares runs with ≥ 1 blocked legitimate update (paired McNemar) | Loops diverge after their first decision, so events are not shared |
| D11 | Critical features = the two most important features (permutation importance of the initial model); thresholds as in the shipped configuration (ε = 0.01, k_min = 2, r_min = 25, τ = 0.2, γ = 0.05, κ = 0.02, q_min = q_init − 0.10 with q = −log loss) | The paper leaves the number of critical features open; the RQ4 sensitivity runs vary it |
| D13 | ACS Income 2018 adopted a new occupation code list (26.4% of 2018 codes unseen in 2014; only `OCCP` and the feature joined through it shift). 2018 is treated as a natural source-layer change: legitimate-update metrics and H4 use ACS batches before 2018; 2018 is reported separately. Fault metrics are unchanged; all fault onsets precede 2018 | Blocking retraining on an undocumented recoding is the intended behaviour, and must not count as blocking a legitimate update |
| D12 | "gbt" = XGBoost; if it is not installed, scikit-learn's HistGradientBoosting is used and this is recorded | Colab has XGBoost preinstalled |

What the smoke runs on synthetic data already show about the design (not results, but worth
knowing): a fault confined to a single **standard** feature is not blocked by Stage A when
`k_min = 2`; the loop then either takes no action (the monitor keeps alarming) or relies on Stage B.
This is the trade-off described in Section 4.5, and RQ4 measures it.

---

## RQ4 sensitivity runs (decision D14)

Specified before running. Same 290 configurations per dataset; each runs B0 and seven variants of CLEAN-A+B+C:

| Variant | k_min | Critical features | Raw-contract range |
| --- | --- | --- | --- |
| Current setting (must reproduce the main results) | 2 | 2 | 1x |
| Lower guard | 1 | 2 | 1x |
| Higher guard | 3 | 2 | 1x |
| Fewer critical | 2 | 1 | 1x |
| More critical | 2 | 4 | 1x |
| Most sensitive | 1 | 4 | 1x |
| Looser contracts | 2 | 2 | 5x |

All runs also record SFA for H = 3, 5, 10. Run with notebook section 10, one part per notebook into its own
`sens_<dataset>_p<part>.jsonl`, then `python -m experiments.analyze_sensitivity results/sens_*.jsonl`.
The analysis is exploratory: paired exact two-sided McNemar tests against the current setting, no correction.
