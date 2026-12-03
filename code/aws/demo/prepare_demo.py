"""Prepare the AWS demo: synthetic raw batches, canonical fitted state, reference
features, frozen Stage A config, registry entries and Step Functions inputs.

Run from the repository root with the venv active and AWS credentials configured:
  python aws/demo/prepare_demo.py setup --stack clean-retrain \
      --canonical-image <repo>@sha256:... --production-image <repo>@sha256:... \
      --compare-image <repo>@sha256:...
  python aws/demo/prepare_demo.py set-production --stack clean-retrain --image <repo>@sha256:...
  python aws/demo/prepare_demo.py set-production --stack clean-retrain --image <...> --state-prefix state/missing/
"""
import argparse
import io
import json
import sys
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
from synthetic_pipeline import CanonicalPipeline, make_raw  # noqa: E402

GROUP = "demo-intrusion-detector"
FEATURES = [("duration", "numeric", "critical"), ("bytes_out", "numeric", "critical"),
            ("packets", "numeric", "standard"), ("bytes_per_packet", "numeric", "standard"),
            ("protocol", "categorical", "standard"), ("port_bucket", "categorical", "standard")]


def outputs(stack):
    o = boto3.client("cloudformation").describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]
    return {x["OutputKey"]: x["OutputValue"] for x in o}


def put_csv(s3, bucket, key, df):
    r = s3.put_object(Bucket=bucket, Key=key, Body=df.to_csv(index=False).encode(), ChecksumAlgorithm="SHA256")
    return r.get("VersionId")


def check_digest(uri):
    if "@sha256:" not in uri:
        sys.exit(f"image must be pinned by digest (<repo>@sha256:...), got: {uri}")


def setup(a):
    for u in (a.canonical_image, a.production_image, a.compare_image):
        check_digest(u)
    o, s3 = outputs(a.stack), boto3.client("s3")
    raw_b, art = o["RawBucket"], o["ArtifactsBucket"]

    ref_raw = make_raw(6000, seed=1)
    pipe = CanonicalPipeline().fit(ref_raw)
    s3.put_object(Bucket=art, Key="state/canon-1/medians.json", Body=json.dumps(pipe.medians_).encode())
    put_csv(s3, art, "reference/canon-1/features.csv", pipe.transform(ref_raw))
    cfg = {"features": [{"name": n, "kind": k, "feature_class": c, "abs_tol": 1e-9, "rel_tol": 1e-9,
                         "eps": 0.0, "eps_crit": 0.0} for n, k, c in FEATURES],
           "thresholds": {"batch_threshold": 0.01, "raw_threshold": 0.2, "k_min": 2, "r_min": 25}}
    s3.put_object(Bucket=art, Key="config/canon-1/stage_a.json", Body=json.dumps(cfg, indent=2).encode())

    batches = {"normal": make_raw(4000, seed=2), "shifted": make_raw(4000, seed=3, shift=0.8)}
    versions = {name: put_csv(s3, raw_b, f"batches/{name}.csv", df) for name, df in batches.items()}

    reg = boto3.resource("dynamodb").Table(o["RegistryTable"])
    common = {"pk": GROUP, "code_sha": "demo", "config_sha": "demo-cfg-1"}
    reg.put_item(Item={**common, "sk": "CANONICAL", "version_id": "canon-1", "image_uri": a.canonical_image,
                       "compare_image_uri": a.compare_image,
                       "fitted_state_uri": f"s3://{art}/state/canon-1/",
                       "reference_features_uri": f"s3://{art}/reference/canon-1/",
                       "stage_a_config_uri": f"s3://{art}/config/canon-1/"})
    reg.put_item(Item={**common, "sk": "PRODUCTION", "version_id": "prod-1", "image_uri": a.production_image,
                       "fitted_state_uri": f"s3://{art}/state/canon-1/"})

    out = ROOT / "aws" / "demo" / "inputs"
    out.mkdir(exist_ok=True)
    for name, vid in versions.items():
        for shadow in (True, False):
            tag = f"{name}-{'shadow' if shadow else 'live'}"
            body = {"alarm_id": f"demo-{tag}-001", "model_package_group": GROUP,
                    "raw_objects": [{"bucket": raw_b, "key": f"batches/{name}.csv", "version_id": vid}],
                    "sample_size": 3000, "shadow_mode": shadow}
            (out / f"{tag}.json").write_text(json.dumps(body, indent=2))
    print("Uploaded data, config and registry entries. Inputs written to", out)
    for f in sorted(out.glob("*.json")):
        print("  ", f.name)


def set_production(a):
    check_digest(a.image)
    o = outputs(a.stack)
    reg = boto3.resource("dynamodb").Table(o["RegistryTable"])
    reg.update_item(Key={"pk": GROUP, "sk": "PRODUCTION"},
                    UpdateExpression="SET image_uri = :i, fitted_state_uri = :s",
                    ExpressionAttributeValues={":i": a.image,
                                               ":s": f"s3://{o['ArtifactsBucket']}/{a.state_prefix}"})
    print("PRODUCTION now uses", a.image, "with state", a.state_prefix)


p = argparse.ArgumentParser()
sp = p.add_subparsers(dest="cmd", required=True)
s1 = sp.add_parser("setup")
s1.add_argument("--stack", required=True)
s1.add_argument("--canonical-image", required=True)
s1.add_argument("--production-image", required=True)
s1.add_argument("--compare-image", required=True)
s2 = sp.add_parser("set-production")
s2.add_argument("--stack", required=True)
s2.add_argument("--image", required=True)
s2.add_argument("--state-prefix", default="state/canon-1/")
args = p.parse_args()
setup(args) if args.cmd == "setup" else set_production(args)
