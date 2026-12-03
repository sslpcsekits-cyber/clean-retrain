# Feasibility check: numbers regenerated from evidence

Executions: 32 (2026-10-15: 7, 2026-10-17: 13, 2026-10-18: 12)

| Category | n | min (s) | median (s) | max (s) |
| --- | --- | --- | --- | --- |
| Full paired replay | 10 | 610.4 | 613.1 | 614.5 |
| Duplicate suppressed | 14 | 0.6 | 0.7 | 3.2 |
| Breaker open, stopped before replay | 1 | 1.3 | 1.3 | 1.3 |
| Ended in failure (fail closed) | 7 | 1.4 | 3.7 | 15.8 |

| Decision | d_pipe | d_raw | Evidence hash (prefix) | Rows |
| --- | --- | --- | --- | --- |
| transformation | 0.167 | 0.0025 | b1fd93b3fa884aa8 | 8 |
| raw | 0.000 | 0.6894 | 033388fb36247d35 | 1 |
| none | 0.000 | 0.0025 | bc389e249b5958f4 | 1 |

Transformation decisions recorded on: 2026-10-15, 2026-10-17, 2026-10-18
Decision rows by type: {'replay_invalid': 3, 'transformation': 8, 'incomplete (IN_PROGRESS)': 4, 'raw': 1, 'none': 1}
Forms of the divergent list (v1.0 duplicated, v1.1+ de-duplicated): {'bytes_out,bytes_out': 6, '(empty)': 2, 'bytes_out': 2}

replay_invalid rows (v1.1+):
- SageMaker.AmazonSageMakerException: No S3 objects found under S3 URL "s3://clean-retrain-artifactsbucket-2gdvdg0eqkdb/state/mi...
- SageMaker.AmazonSageMakerException: Rate exceeded (Service: AmazonSageMaker; Status Code: 400; Error Code: ThrottlingException...
- SageMaker.AmazonSageMakerException: Rate exceeded (Service: AmazonSageMaker; Status Code: 400; Error Code: ThrottlingException...
