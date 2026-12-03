"""Offline tests for aws/controller_lambda.py (no AWS account or boto3 needed).

boto3/botocore are replaced by a small in-memory fake that implements only the DynamoDB
operations and condition expressions the controller uses.
"""
import importlib
import os
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ fakes
class ClientError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _Cond:
    def __init__(self, fn):
        self.fn = fn

    def __and__(self, other):
        return _Cond(lambda it: self.fn(it) and other.fn(it))


class Key:
    def __init__(self, name):
        self.name = name

    def eq(self, v):
        return _Cond(lambda it: it.get(self.name) == v)

    def gte(self, v):
        return _Cond(lambda it: str(it.get(self.name, "")) >= v)


class FakeTable:
    def __init__(self, keys):
        self.keys, self.items = keys, {}

    def _k(self, d):
        return tuple(d[k] for k in self.keys)

    def _check(self, existing, cond, names, values):
        names, values = names or {}, values or {}
        if cond is None:
            return True
        if cond == "attribute_not_exists(pk)":
            return existing is None
        if cond == "attribute_not_exists(pk) OR expires_at < :now":
            return existing is None or existing["expires_at"] < values[":now"]
        if cond == "#s = :ip":
            return existing is not None and existing.get(names["#s"]) == values[":ip"]
        if cond == "#o = :me":
            return existing is not None and existing.get(names["#o"]) == values[":me"]
        raise NotImplementedError(cond)

    def put_item(self, Item, ConditionExpression=None, ExpressionAttributeValues=None):
        k = self._k(Item)
        if not self._check(self.items.get(k), ConditionExpression, None, ExpressionAttributeValues):
            raise ClientError("ConditionalCheckFailedException")
        self.items[k] = dict(Item)

    def get_item(self, Key):
        it = self.items.get(self._k(Key))
        return {"Item": dict(it)} if it else {}

    def update_item(self, Key, UpdateExpression, ExpressionAttributeValues, ConditionExpression=None,
                    ExpressionAttributeNames=None):
        k, names = self._k(Key), ExpressionAttributeNames or {}
        existing = self.items.get(k)
        if not self._check(existing, ConditionExpression, names, ExpressionAttributeValues):
            raise ClientError("ConditionalCheckFailedException")
        item = dict(existing or Key)
        for part in UpdateExpression.replace("SET ", "", 1).split(","):
            attr, val = (x.strip() for x in part.split("="))
            item[names.get(attr, attr)] = ExpressionAttributeValues[val]
        self.items[k] = item

    def query(self, KeyConditionExpression):
        return {"Items": [dict(i) for i in self.items.values() if KeyConditionExpression.fn(i)]}

    def delete_item(self, Key, ConditionExpression=None, ExpressionAttributeNames=None,
                    ExpressionAttributeValues=None):
        k = self._k(Key)
        if not self._check(self.items.get(k), ConditionExpression, ExpressionAttributeNames,
                           ExpressionAttributeValues):
            raise ClientError("ConditionalCheckFailedException")
        self.items.pop(k, None)


class FakeS3:
    def __init__(self):
        self.objects = {}

    def get_object(self, Bucket, Key):
        body = self.objects[(Bucket, Key)]
        return {"Body": types.SimpleNamespace(read=lambda: body)}


TABLES = {}


def load_controller():
    TABLES.clear()
    TABLES.update({"decisions": FakeTable(["pk"]), "locks": FakeTable(["pk"]),
                   "breaker": FakeTable(["pk", "sk"]), "registry": FakeTable(["pk", "sk"])})
    s3 = FakeS3()
    boto3 = types.ModuleType("boto3")
    boto3.resource = lambda name: types.SimpleNamespace(Table=lambda n: TABLES[n])
    boto3.client = lambda name: s3
    cond = types.ModuleType("boto3.dynamodb.conditions"); cond.Key = Key
    dyn = types.ModuleType("boto3.dynamodb"); dyn.conditions = cond
    boto3.dynamodb = dyn
    botocore = types.ModuleType("botocore"); exc = types.ModuleType("botocore.exceptions")
    exc.ClientError = ClientError; botocore.exceptions = exc
    sys.modules.update({"boto3": boto3, "boto3.dynamodb": dyn, "boto3.dynamodb.conditions": cond,
                        "botocore": botocore, "botocore.exceptions": exc})
    os.environ.update(DECISIONS_TABLE="decisions", LOCKS_TABLE="locks",
                      BREAKER_TABLE="breaker", REGISTRY_TABLE="registry")
    sys.path.insert(0, str(ROOT / "aws"))
    sys.modules.pop("controller_lambda", None)
    return importlib.import_module("controller_lambda"), s3


G = "demo-intrusion-detector"


class TestController(unittest.TestCase):
    def setUp(self):
        self.c, self.s3 = load_controller()

    def decide(self, key, decision, divergent=(), critical=()):
        import json
        self.s3.objects[("b", f"{key}.json")] = json.dumps({
            "decision": decision, "evidence_hash": "h", "d_pipe": 0.1667, "d_raw": 0.0025,
            "divergent_features": list(divergent), "critical_hits": list(critical)}).encode()
        self.c.check_idempotency({"event_key": key, "model_package_group": G}, None)
        return self.c.record_decision({"event_key": key, "model_package_group": G,
                                       "decision_uri": f"s3://b/{key}.json"}, None)

    # Defect 1: divergent list had duplicates
    def test_divergent_list_is_deduplicated(self):
        self.decide("k1", "transformation", ["bytes_out"], ["bytes_out"])
        self.assertEqual(TABLES["decisions"].items[("k1",)]["divergent"], ["bytes_out"])

    def test_dedup_keeps_order(self):
        self.decide("k1", "transformation", ["protocol", "bytes_out"], ["bytes_out"])
        self.assertEqual(TABLES["decisions"].items[("k1",)]["divergent"], ["protocol", "bytes_out"])

    # Defect 2: fail-closed runs stayed IN_PROGRESS
    def test_replay_failure_is_recorded(self):
        self.c.check_idempotency({"event_key": "k2", "model_package_group": G}, None)
        r = self.c.record_replay_invalid({"event_key": "k2", "model_package_group": G,
                                          "error": {"Error": "SageMaker.ValidationException",
                                                    "Cause": "No S3 objects found"}}, None)
        item = TABLES["decisions"].items[("k2",)]
        self.assertTrue(r["recorded"])
        self.assertEqual((item["status"], item["decision"]), ("DECIDED", "replay_invalid"))
        self.assertEqual(item["error_type"], "SageMaker.ValidationException")

    def test_replay_invalid_not_double_counted(self):
        self.decide("k3", "replay_invalid")            # compare job already recorded it
        r = self.c.record_replay_invalid({"event_key": "k3", "model_package_group": G,
                                          "error": {"Error": "ReplayInvalid"}}, None)
        self.assertFalse(r["recorded"])
        n = sum(1 for i in TABLES["breaker"].items.values() if i.get("kind") == "replay_invalid")
        self.assertEqual(n, 1)

    def test_long_cause_is_truncated(self):
        self.c.check_idempotency({"event_key": "k4", "model_package_group": G}, None)
        self.c.record_replay_invalid({"event_key": "k4", "model_package_group": G,
                                      "error": {"Error": "X", "Cause": "c" * 5000}}, None)
        self.assertEqual(len(TABLES["decisions"].items[("k4",)]["error_cause"]), 500)

    # Defect 3: breaker was checked only after replay
    def test_breaker_checked_before_claiming(self):
        for k in ("a", "b", "c"):
            r = self.decide(k, "transformation", ["bytes_out"])
        self.assertTrue(r["breaker_tripped"])
        out = self.c.check_idempotency({"event_key": "new", "model_package_group": G}, None)
        self.assertEqual(out, {"duplicate": False, "breaker_open": True})
        self.assertNotIn(("new",), TABLES["decisions"].items)   # key not claimed

    def test_alarm_processed_after_breaker_closed(self):
        for k in ("a", "b", "c"):
            self.decide(k, "transformation", ["bytes_out"])
        self.c.check_idempotency({"event_key": "new", "model_package_group": G}, None)
        TABLES["breaker"].items.pop((G, "OPEN"))                 # operator closes breaker
        out = self.c.check_idempotency({"event_key": "new", "model_package_group": G}, None)
        self.assertEqual(out, {"duplicate": False, "breaker_open": False})

    def test_duplicate_still_detected(self):
        e = {"event_key": "d", "model_package_group": G}
        self.c.check_idempotency(e, None)
        out = self.c.check_idempotency(e, None)
        self.assertTrue(out["duplicate"])
        self.assertFalse(out["breaker_open"])


if __name__ == "__main__":
    unittest.main()
