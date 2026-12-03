"""Small Lambda functions used by the Step Functions state machine.

DynamoDB tables (on-demand, KMS-encrypted, PITR on):
  clean-retrain-decisions   pk = event_key                 (idempotency + evidence)
  clean-retrain-locks       pk = model_package_group_name  (promotion lock, TTL attribute 'expires_at')
  clean-retrain-breaker     pk = model_package_group_name, sk = timestamp#kind  (TTL 'expires_at')
"""
import json
import os
import time
import uuid

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

ddb = boto3.resource("dynamodb")
s3 = boto3.client("s3")
DECISIONS = ddb.Table(os.environ["DECISIONS_TABLE"])
LOCKS = ddb.Table(os.environ["LOCKS_TABLE"])
BREAKER = ddb.Table(os.environ["BREAKER_TABLE"])
LIMITS = {"transformation": (3, 3600), "rejected": (3, 3600), "replay_invalid": (5, 900)}


def check_idempotency(event, _ctx):
    """Check the circuit breaker FIRST, then claim the event key.

    If the breaker is open, nothing is claimed and no replay is started, so the same alarm
    can still be processed after an operator closes the breaker. If the key is already
    claimed, the stored status is returned (duplicate alarm).
    """
    if _breaker_open(event["model_package_group"]):
        return {"duplicate": False, "breaker_open": True}
    try:
        DECISIONS.put_item(Item={"pk": event["event_key"], "status": "IN_PROGRESS",
                                 "created_at": int(time.time())},
                           ConditionExpression="attribute_not_exists(pk)")
        return {"duplicate": False, "breaker_open": False}
    except ClientError as e:
        if e.response["Error"]["Code"] != "ConditionalCheckFailedException":
            raise
        item = DECISIONS.get_item(Key={"pk": event["event_key"]}).get("Item", {})
        return {"duplicate": True, "breaker_open": False,
                "status": str(item.get("status")), "decision": str(item.get("decision"))}


def record_decision(event, _ctx):
    """Load decision.json from S3, store only hashes/aggregates in DynamoDB, update breaker."""
    bucket, key = event["decision_uri"].replace("s3://", "").split("/", 1)
    d = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    DECISIONS.update_item(
        Key={"pk": event["event_key"]},
        UpdateExpression="SET #s=:s, decision=:d, evidence_hash=:h, d_pipe=:p, d_raw=:r, divergent=:v",
        ExpressionAttributeNames={"#s": "status"},
        ExpressionAttributeValues={":s": "DECIDED", ":d": d["decision"], ":h": d["evidence_hash"],
                                   ":p": str(d["d_pipe"]), ":r": str(d["d_raw"]),
                                   ":v": _unique(d["divergent_features"] + d["critical_hits"])})
    tripped = _breaker_add(event["model_package_group"], d["decision"])
    return {"decision": d["decision"], "breaker_tripped": tripped}


def record_replay_invalid(event, _ctx):
    """Fail-closed path: mark the claimed event as replay_invalid instead of leaving it
    IN_PROGRESS. Conditional on IN_PROGRESS, so a decision already recorded (for example a
    replay_invalid decision from the compare job) is neither overwritten nor counted twice
    by the circuit breaker."""
    err = event.get("error") or {}
    cause = str(err.get("Cause", ""))[:500]          # aggregate evidence only, never raw values
    try:
        DECISIONS.update_item(
            Key={"pk": event["event_key"]},
            UpdateExpression="SET #s=:d, decision=:ri, error_type=:e, error_cause=:c, decided_at=:t",
            ConditionExpression="#s = :ip",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":d": "DECIDED", ":ri": "replay_invalid", ":ip": "IN_PROGRESS",
                                       ":e": str(err.get("Error", "unknown")), ":c": cause,
                                       ":t": int(time.time())})
    except ClientError as e:
        if e.response["Error"]["Code"] != "ConditionalCheckFailedException":
            raise
        return {"recorded": False, "breaker_tripped": _breaker_open(event["model_package_group"])}
    return {"recorded": True, "breaker_tripped": _breaker_add(event["model_package_group"], "replay_invalid")}


def _unique(items):
    """Order-preserving de-duplication (a critical feature is also a divergent feature)."""
    return list(dict.fromkeys(items))


def record_rejection(event, _ctx):
    return {"breaker_tripped": _breaker_add(event["model_package_group"], "rejected")}


def _breaker_add(group, kind):
    if kind not in LIMITS:
        return _breaker_open(group)
    now = int(time.time()); limit, window = LIMITS[kind]
    # unique suffix: two events in the same second must not overwrite each other
    BREAKER.put_item(Item={"pk": group, "sk": f"{now}#{kind}#{uuid.uuid4().hex[:8]}", "kind": kind,
                           "expires_at": now + window})
    items = BREAKER.query(KeyConditionExpression=Key("pk").eq(group) & Key("sk").gte(f"{now - window}#"))["Items"]
    if sum(1 for i in items if i["kind"] == kind) >= limit:
        BREAKER.put_item(Item={"pk": group, "sk": "OPEN", "kind": "open", "opened_at": now})
        return True
    return _breaker_open(group)


def _breaker_open(group):
    return "Item" in BREAKER.get_item(Key={"pk": group, "sk": "OPEN"})  # cleared only by an operator


def acquire_lock(event, _ctx):
    now = int(time.time())
    try:
        LOCKS.put_item(Item={"pk": event["model_package_group"], "owner": event["event_key"],
                             "expires_at": now + 3 * 3600},
                       ConditionExpression="attribute_not_exists(pk) OR expires_at < :now",
                       ExpressionAttributeValues={":now": now})
        return {"locked": True}
    except ClientError as e:
        if e.response["Error"]["Code"] == "ConditionalCheckFailedException":
            return {"locked": False}
        raise


def release_lock(event, _ctx):
    LOCKS.delete_item(Key={"pk": event["model_package_group"]},
                      ConditionExpression="#o = :me", ExpressionAttributeNames={"#o": "owner"},
                      ExpressionAttributeValues={":me": event["event_key"]})
    return {"released": True}


REGISTRY = ddb.Table(os.environ["REGISTRY_TABLE"])  # pk = model_package_group, sk = "CANONICAL" | "PRODUCTION"


def resolve_versions(event, _ctx):
    """Return the immutable version tuples and image URIs (pinned by digest) for both pipelines."""
    g = event["model_package_group"]
    canon = REGISTRY.get_item(Key={"pk": g, "sk": "CANONICAL"})["Item"]
    prod = REGISTRY.get_item(Key={"pk": g, "sk": "PRODUCTION"})["Item"]
    for v in (canon, prod):
        if "@sha256:" not in v["image_uri"]:
            raise ValueError("image_uri must be pinned by digest: <repo>@sha256:<digest>")
    def plain(item):  # DynamoDB returns Decimal for numbers; keep everything JSON-safe
        return {k: (list(v) if isinstance(v, (list, set)) else str(v)) for k, v in item.items()}
    return {"canonical": plain(canon), "production": plain(prod)}
