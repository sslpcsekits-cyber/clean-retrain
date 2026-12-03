"""Stage A comparison job (SageMaker Processing, image with the clean_retrain package).

Inputs:  /opt/ml/processing/prod, /opt/ml/processing/canon (features.csv + run_info.json),
         /opt/ml/processing/reference/features.csv (canonical features of R_ref),
         /opt/ml/processing/config/stage_a.json (frozen specs + thresholds from calibration)
Output:  /opt/ml/processing/output/decision.json
"""
import json
import os

import pandas as pd

from clean_retrain import FeatureSpec, StageAConfig, run_stage_a

B = "/opt/ml/processing"
cfg = json.load(open(f"{B}/config/stage_a.json"))
specs = [FeatureSpec(**s) for s in cfg["features"]]
prod_info = json.load(open(f"{B}/prod/run_info.json"))
canon_info = json.load(open(f"{B}/canon/run_info.json"))
res = run_stage_a(
    pd.read_csv(f"{B}/prod/features.csv"), pd.read_csv(f"{B}/canon/features.csv"),
    pd.read_csv(f"{B}/reference/features.csv"), specs, StageAConfig(**cfg["thresholds"]),
    prod_info["raw_object_versions"], canon_info["raw_object_versions"],
)
os.makedirs(f"{B}/output", exist_ok=True)
json.dump(res.to_dict(), open(f"{B}/output/decision.json", "w"), indent=2)
print(res.decision, res.reason)
