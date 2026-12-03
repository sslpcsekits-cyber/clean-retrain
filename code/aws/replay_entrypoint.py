"""Runs INSIDE the pipeline container (production image or canonical image) as a
SageMaker Processing job. Both jobs get the same snapshot prefix as input.

Container paths (set in ProcessingInputs/Outputs):
  /opt/ml/processing/raw       <- snapshot raw objects
  /opt/ml/processing/manifest  <- manifest.json
  /opt/ml/processing/state     <- fitted state of THIS pipeline version
  /opt/ml/processing/output    -> features.csv + run_info.json

The pipeline module is whatever your image ships; it must expose
  load_pipeline(state_dir) -> object with .transform(raw_df) -> features_df (with record_key)
"""
import argparse
import glob
import hashlib
import json
import os

import pandas as pd

from my_pipeline import load_pipeline  # provided by your pipeline image

p = argparse.ArgumentParser()
p.add_argument("--role", choices=["production", "canonical"], required=True)
p.add_argument("--sample-size", type=int, required=True)
p.add_argument("--sample-seed", type=int, default=0)
args = p.parse_args()

manifest = json.load(open("/opt/ml/processing/manifest/manifest.json"))
files = sorted(glob.glob("/opt/ml/processing/raw/*"))
raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
# Deterministic sample by record key hash: both jobs select exactly the same records.
h = raw["record_key"].astype(str).map(lambda k: int(hashlib.sha256(f"{args.sample_seed}:{k}".encode()).hexdigest()[:12], 16))
raw = raw.loc[h.sort_values().index[: args.sample_size]]

features = load_pipeline("/opt/ml/processing/state").transform(raw)
os.makedirs("/opt/ml/processing/output", exist_ok=True)
features.to_csv("/opt/ml/processing/output/features.csv", index=False)
json.dump({"role": args.role, "raw_object_versions": manifest["raw_object_versions"],
           "n_rows": len(features), "image": os.environ.get("IMAGE_DIGEST", "unknown")},
          open("/opt/ml/processing/output/run_info.json", "w"))
