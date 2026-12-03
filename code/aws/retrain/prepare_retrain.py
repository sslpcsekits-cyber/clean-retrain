"""Part 2 setup: training/validation feature sets, an incumbent model, the model package
group, and the SageMaker pipeline (Stage B + Stage C) with demo defaults.

Run from the repository root (venv active, sagemaker SDK v2 installed):
  python aws/retrain/prepare_retrain.py --stack clean-retrain --compare-image <repo>@sha256:...
"""
import argparse
import sys
from pathlib import Path

import boto3
import sagemaker
from sagemaker.sklearn.estimator import SKLearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "aws"))
from synthetic_pipeline import CanonicalPipeline, make_raw  # noqa: E402
from retrain_pipeline_template import build  # noqa: E402

GROUP = "demo-intrusion-detector"

a = argparse.ArgumentParser()
a.add_argument("--stack", required=True)
a.add_argument("--compare-image", required=True)
a.add_argument("--pipeline-name", default="clean-retrain")
args = a.parse_args()
if "@sha256:" not in args.compare_image:
    sys.exit("compare image must be pinned by digest")

cf = boto3.client("cloudformation").describe_stacks(StackName=args.stack)["Stacks"][0]["Outputs"]
o = {x["OutputKey"]: x["OutputValue"] for x in cf}
art, role = o["ArtifactsBucket"], o["SageMakerRoleArn"]
session = sagemaker.Session()
s3 = boto3.client("s3")

pipe = CanonicalPipeline().fit(make_raw(6000, seed=1))


def upload(df, key):
    X = pipe.transform(df)
    X["label"] = df["label"].to_numpy()
    s3.put_object(Bucket=art, Key=key, Body=X.to_csv(index=False).encode())
    return f"s3://{art}/{key}"


ref_uri = upload(make_raw(6000, seed=1), "retrain/reference_train/features.csv")
train_uri = upload(make_raw(4000, seed=3, shift=0.8), "retrain/train/features.csv")      # raw case: production == canonical
canon_train_uri = upload(make_raw(4000, seed=3, shift=0.8), "retrain/canon_train/features.csv")
val = make_raw(2000, seed=4, shift=0.8)
val_c = upload(val, "retrain/val_canonical/features.csv")
val_p = upload(val, "retrain/val_production/features.csv")

print("Training the incumbent model (about 5 minutes)...")
est = SKLearn(entry_point="train.py", source_dir=str(ROOT / "aws" / "retrain"), framework_version="1.2-1",
              py_version="py3", instance_type="ml.m5.large", instance_count=1, role=role,
              sagemaker_session=session, output_path=f"s3://{art}/models/")
est.fit({"train": ref_uri.rsplit("/", 1)[0] + "/"})
incumbent_uri = est.model_data
print("Incumbent:", incumbent_uri)

sm = boto3.client("sagemaker")
try:
    sm.create_model_package_group(ModelPackageGroupName=GROUP,
                                  ModelPackageGroupDescription="CLEAN-Retrain demo")
except sm.exceptions.ClientError as e:
    if "already exists" not in str(e):
        raise

pipeline = build(role, session, art, GROUP, args.compare_image, pipeline_name=args.pipeline_name,
                 source_dir=str(ROOT / "aws" / "retrain"),
                 stage_b_code=str(ROOT / "aws" / "stage_b_eval.py"),
                 defaults={"TrainFeaturesUri": train_uri.rsplit("/", 1)[0] + "/",
                           "CanonicalTrainFeaturesUri": canon_train_uri,
                           "ValCanonicalUri": val_c.rsplit("/", 1)[0] + "/",
                           "ValProductionUri": val_p.rsplit("/", 1)[0] + "/",
                           "IncumbentModelUri": incumbent_uri})
pipeline.upsert(role_arn=role)
print("Pipeline", args.pipeline_name, "created or updated.")
