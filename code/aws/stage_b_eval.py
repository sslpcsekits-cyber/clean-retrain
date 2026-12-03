"""SageMaker Pipelines ProcessingStep entrypoint for Stage B (dual-context evaluation).

Inputs (container paths):
  /opt/ml/processing/candidate/model.joblib   candidate from the TrainingStep
  /opt/ml/processing/incumbent/model.joblib   currently approved model
  /opt/ml/processing/val_canonical/features.csv, /opt/ml/processing/val_production/features.csv
  (both contain the same record_key rows and a 'label' column)
Args: --stage-a-decision raw|mixed, gate thresholds.
Output: /opt/ml/processing/evaluation/evaluation.json  (read by a ConditionStep via PropertyFile)

The gate uses log loss (lower is better) so that uniform score offsets are not hidden,
as a rank metric such as AUC would hide them. Add your task metric alongside it.
"""
import argparse
import json
import os
import tarfile

import joblib
import pandas as pd
from sklearn.metrics import log_loss

from clean_retrain import StageBConfig, run_stage_b
from my_features import to_model_matrix   # the same model-input mapping used in training

p = argparse.ArgumentParser()
p.add_argument("--stage-a-decision", choices=["raw", "mixed"], required=True)
p.add_argument("--q-min", type=float, required=True)   # e.g. -0.60 means log loss <= 0.60
p.add_argument("--kappa", type=float, required=True)
p.add_argument("--gamma", type=float, required=True)
a = p.parse_args()

B = "/opt/ml/processing"


def load_model(folder):
    """Training jobs produce model.tar.gz; unpack it if needed, then load model.joblib."""
    tar = os.path.join(folder, "model.tar.gz")
    if os.path.exists(tar):
        with tarfile.open(tar) as t:
            t.extractall(folder)
    return joblib.load(os.path.join(folder, "model.joblib"))


cand = load_model(f"{B}/candidate")
inc = load_model(f"{B}/incumbent")
vc = pd.read_csv(f"{B}/val_canonical/features.csv").sort_values("record_key")
vp = pd.read_csv(f"{B}/val_production/features.csv").sort_values("record_key")
assert (vc["record_key"].to_numpy() == vp["record_key"].to_numpy()).all(), "validation sets not paired"
y = vc["label"].to_numpy()


def scorer(model, X, y_true):
    return log_loss(y_true, model.predict_proba(to_model_matrix(X))[:, 1])


res = run_stage_b(a.stage_a_decision, cand, inc, scorer, vc, vp, y,
                  StageBConfig(q_min=a.q_min, kappa=a.kappa, gamma=a.gamma, higher_is_better=False))
os.makedirs(f"{B}/evaluation", exist_ok=True)
out = res.to_dict(); out["promote_int"] = int(res.promote)
json.dump(out, open(f"{B}/evaluation/evaluation.json", "w"), indent=2)
print(json.dumps(out, indent=2))
