# Changelog

## v1.5.1 (29 Oct 2026) - order-independent bootstrap intervals

- `analyze.boot` sorts values before resampling, so bootstrap intervals no longer depend on the order in
  which result files are read. Means, percentages, Wilson intervals and all hypothesis tests are unchanged;
  only the bootstrap bounds of the absorption-cost / fix-time-regression table (paper Table 12) and of LUG
  moved slightly. Table 12 in the paper was regenerated accordingly. New regression test (50 tests).

## v1.5 (27 Oct 2026) - queue runner and a self-contained notebook for a new account

- `experiments/run_queue.py`: runs a list of parts (e.g. `cic:1 cic:2 acs:0 ...`) two at a time on one
  machine's CPU cores, skips complete parts, resumes incomplete ones, and lets only one part per dataset load
  the raw data while the others reuse its cache (keeps memory within Colab's limit). Verified: results are
  identical with one or two workers.
- `experiments/CLEAN_Retrain_Sensitivity_NewAccount.ipynb`: finishes the RQ4 sensitivity runs in a fresh
  Google account with no shared folders; warns if a GPU runtime is attached (not needed, uses up the allowance).
- Simulation code unchanged since v1.4. Tests: 49.

## v1.4 (26 Oct 2026) - RQ4 sensitivity runs (decision D14)

- `run_grid --sensitivity` runs B0 and seven CLEAN-A+B+C variants on the same configurations as the main grid:
  k_min in {1, 2, 3}; number of critical features in {1, 2, 4}; the combination k_min = 1 with 4 critical
  features; and raw-data contracts with a 5x wider range. The variants share all per-batch work, so a
  sensitivity configuration costs about the same as a main one.
- Every run now also records SFA for observation windows H = 3, 5 and 10 (`SFA_H3`, `SFA_H5`, `SFA_H10`).
- `experiments/analyze_sensitivity.py`: SFAR, BR, CAR and LUBR per variant, paired exact two-sided McNemar
  tests against the current setting (exploratory, no correction), SFAR by H and by fault severity.
- Verified: the eight main loops give bit-identical results to v1.3.4, and the variant with the current
  setting reproduces CLEAN-A+B+C exactly (new regression test; 48 tests).
- Notebook: section 10 (sensitivity runs, progress, analysis); the Setup cell also adds the code folder to the
  notebook's import path.

## v1.3.4 (24 Oct 2026) - analysis fix: results from different datasets were merged

- **Bug (introduced in v1.3.2):** `analyze` identified results by configuration key and loop, but the key
  (e.g. `F1|0.2|gbt|fault_only|0`) does not include the dataset. When files of both datasets were analysed
  together, the first dataset read (ACS) masked the second (CIC). Results are now keyed by dataset as well,
  and the report states how many configurations it analysed per dataset. New regression test (47 tests).
- H5 (descriptive) now reports the median Stage A time per invocation against B0's median time per
  retraining trigger; the previous ratio mixed cached and uncached timings and was not meaningful.
- Simulation code unchanged: no experiment needs to be re-run.

## v1.3.3 (22 Oct 2026) - decision D13 (ACS Income 2018 occupation recoding)

- `analyze`: for ACS Income, H4 and the legitimate-update metrics use batches before 2018; 2018 is reported
  separately, with a count of absorption events after the recoding. Fixed after the measured-drift check and
  diagnostic, before any ACS configuration was run. Simulation code unchanged: all results remain valid.

## v1.3.2 (22 Oct 2026) - notebook and analysis for parallel runs

- Colab notebook rebuilt: install/update cell, every-session Setup, speed check, CIC download, drift checks,
  ACS 2018 diagnostic, sequential part cells, a parallel-tab cell with its own output file, progress across
  all result files, and analysis of all files.
- `analyze` ignores duplicate (configuration, loop) results, so mixing parallel and sequential runs cannot
  double-count. Simulation code unchanged: results from v1.3 and v1.3.1 remain valid.

## v1.3.1 (18 Oct 2026) - faster simulator, same results

- About 2.8x faster: the retraining window, the production candidate and its CVG, the canonical reference
  model, Stage A and the drift-monitor PSI depend only on the batch, not on the loop, so they are now
  computed once per configuration and shared by all eight loops; model matrices and row samples are cached.
  Verified bit-identical to v1.3 on 56 loop runs (both model types, every scenario type), so results already
  produced with v1.3 remain valid and can be mixed with new ones.
- Results now also record the batch of each legitimate update (`legit_t`, `legit_blocked_t`) and absorption
  (`absorbed_t`); `analyze` adds descriptive tables by scenario and, for ACS Income, before/after the 2018
  occupation recoding (decision D13). Pre-specified tests are unchanged.

## v1.3 (18 Oct 2026) - Route 2: evaluation code

- New `experiments/` package: stream simulator, the eight retraining loops (B0-B3, CLEAN-A, CLEAN-A+C,
  CLEAN-A+B+C, CLEAN-A+B+C-noRC), all metrics of Section 5, the resumable grid runner, the measured-drift
  check, the pre-specified statistics (Wilson/bootstrap CIs, McNemar, Mann-Whitney, Holm), loaders for
  CIC-IDS2017 (corrected) and ACS Income, and a Colab notebook. See `experiments/README_ROUTE2.md`.
- Library: `StageAConfig.raw_aggregate` ("weighted" default, or "max") - decision D4.
- Library: PSI on low-cardinality numeric features bins midway between reference values - decision D5.
- Fixed while building: a pandas column-swap assignment that silently copied one column into both.
- Tests: 46 (16 new, including loader tests on fake CIC files and a fake folktables module).

## v1.2 (18 Oct 2026) - retries for transient failures

5. **Transient SageMaker throttling failed the run closed immediately.** On AWS, two T5 runs
   recorded `ThrottlingException` from `createProcessingJob` instead of the intended
   validation error. The replay and compare steps now retry
   `SageMaker.AmazonSageMakerException` 3 times with exponential backoff and full jitter
   (about 5 s, 10 s, 20 s) before failing closed. A genuine error, such as a missing input,
   still fails closed after the retries, adding under a minute.
   Lambda steps retry `Lambda.TooManyRequestsException` (the function never ran, so this is
   always safe). Only `ResolveVersions` and `Snapshot`, which have no side effects or are
   naturally idempotent, also retry ambiguous Lambda service errors; the steps that write
   decisions, breaker entries or locks do not, so a retry can never double-count.

Update an existing deployment with the same `package` + `deploy` commands as for v1.1.

## v1.1 (17 Oct 2026) - fixes found in the first AWS runs

1. **Duplicate entries in `divergent`.** A critical feature is also a divergent feature, so
   `record_decision` stored it twice (e.g. `["bytes_out", "bytes_out"]`). The list is now
   de-duplicated in order.
2. **Fail-closed runs left decision rows `IN_PROGRESS`.** A new Lambda,
   `clean-retrain-record-replay-invalid`, runs on every fail-closed path (replay or compare
   failure, `replay_invalid` from the compare job, unknown decision). It marks the row
   `DECIDED / replay_invalid` with the error type and a truncated cause (500 characters), and
   counts it once in the circuit breaker. A decision already recorded is never overwritten.
3. **Circuit breaker was checked only after a full replay.** `check_idempotency` now checks the
   breaker first. If it is open, the controller ends at the new `BreakerOpenEarly` state within
   seconds: no Processing jobs start and the alarm key is not claimed, so the same alarm can
   be re-sent after an operator closes the breaker.
4. **Breaker entries could overwrite each other** (found by the new tests). Two events in the
   same second shared one sort key, so the breaker could undercount. Entries now carry a
   unique suffix.

New offline tests: `tests/test_aws_controller.py` (8 tests, in-memory DynamoDB fake, no AWS
needed). Total: 30 tests.

### Updating an existing deployment
From `~/clean-retrain` with the variables set:
```bash
cd aws
aws cloudformation package --template-file cloudformation.yaml \
  --s3-bucket "$DEPLOY_BUCKET" --output-template-file packaged.yaml
aws cloudformation deploy --template-file packaged.yaml --stack-name "$STACK" \
  --capabilities CAPABILITY_NAMED_IAM --parameter-overrides AlertEmail="$ALERT_EMAIL"
cd ..
```
Images, data and registry entries are unchanged; no rebuild is needed. Rows written before
the update keep their old form.

### Changed expected results in the run guide
- T5 (replay failure): a `decisions` row now shows `replay_invalid` instead of staying `IN_PROGRESS`.
- T6 (circuit breaker): once the breaker is open, new alarms end at `BreakerOpenEarly` in
  seconds (email: "circuit breaker open, alarm not processed") instead of replaying for ~10 minutes.
