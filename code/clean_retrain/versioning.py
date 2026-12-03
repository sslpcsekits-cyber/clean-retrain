"""Immutable pipeline versions and idempotency keys."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class PipelineVersion:
    """A pipeline version is identified by ALL of these, never by a Git commit alone.

    image_digest must be a content digest (sha256:...), not a mutable tag such as :latest.
    fitted_state_ref and reference_data_refs must be immutable object versions,
    e.g. "s3://bucket/key?versionId=abc".
    """
    version_id: str
    code_sha: str
    image_digest: str
    config_sha: str
    fitted_state_ref: str
    reference_data_refs: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.image_digest.startswith("sha256:"):
            raise ValueError("image_digest must be a content digest 'sha256:...', not a tag")
        refs = (self.fitted_state_ref, *self.reference_data_refs)
        for ref in refs:
            if ref.startswith("s3://") and "versionId=" not in ref:
                raise ValueError(f"S3 reference must pin an object version: {ref}")

    def fingerprint(self) -> str:
        """Stable hash over every component except the human-readable id."""
        d = asdict(self)
        d.pop("version_id")
        d["reference_data_refs"] = sorted(d["reference_data_refs"])
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineVersion":
        d = dict(d)
        d["reference_data_refs"] = tuple(d.get("reference_data_refs", ()))
        return cls(**d)


def event_key(alarm_id: str, raw_object_versions: list[str], canonical: PipelineVersion) -> str:
    """Deterministic idempotency key: alarm + exact raw object versions + canonical version."""
    payload = json.dumps(
        {"alarm": alarm_id, "raw": sorted(raw_object_versions), "canonical": canonical.fingerprint()},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()
