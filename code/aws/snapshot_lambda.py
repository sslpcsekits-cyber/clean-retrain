"""Step 1 of Stage A on AWS: freeze the exact raw object versions for this alarm.

SageMaker Processing S3 inputs reference prefixes, not object versions, so both replay
jobs must read an immutable, event-specific snapshot. This Lambda copies each pinned
object version into s3://<replay-bucket>/snapshots/<event_key>/ and writes a manifest.

Input event: {"alarm_id": ..., "raw_objects": [{"bucket": ..., "key": ..., "version_id": ...}],
              "canonical_version": {...PipelineVersion fields...}}
"""
import hashlib
import json
import os

import boto3

s3 = boto3.client("s3")
REPLAY_BUCKET = os.environ["REPLAY_BUCKET"]


def handler(event, _context):
    objs = sorted(event["raw_objects"], key=lambda o: (o["bucket"], o["key"]))
    versions = [f's3://{o["bucket"]}/{o["key"]}?versionId={o["version_id"]}' for o in objs]
    key_material = json.dumps({"alarm": event["alarm_id"], "raw": versions,
                               "canonical": event["canonical_version"]}, sort_keys=True)
    event_key = hashlib.sha256(key_material.encode()).hexdigest()
    prefix = f"snapshots/{event_key}/"
    for i, o in enumerate(objs):
        s3.copy_object(
            Bucket=REPLAY_BUCKET, Key=f"{prefix}raw/{i:05d}_{os.path.basename(o['key'])}",
            CopySource={"Bucket": o["bucket"], "Key": o["key"], "VersionId": o["version_id"]}
        )
    manifest = {"event_key": event_key, "raw_object_versions": versions}
    s3.put_object(Bucket=REPLAY_BUCKET, Key=f"{prefix}manifest.json",
                  Body=json.dumps(manifest).encode())
    return {"event_key": event_key, "snapshot_uri": f"s3://{REPLAY_BUCKET}/{prefix}raw/",
            "manifest_uri": f"s3://{REPLAY_BUCKET}/{prefix}manifest.json",
            "raw_object_versions": versions}
