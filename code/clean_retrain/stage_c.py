"""Stage C: canonical baseline invariant."""
from __future__ import annotations

from typing import Callable, TypeVar

B = TypeVar("B")


def choose_baseline(stage_a_decision: str, raw_contracts_passed: bool,
                    canonical_training_features, previous_baseline: B,
                    build_baseline: Callable[[object], B]) -> B:
    """Regenerate the monitoring baseline ONLY from canonical features, and ONLY after a
    raw-layer decision whose raw-data contracts passed. Otherwise keep the previous baseline.
    Never build a baseline from production features during a drift-triggered run."""
    if stage_a_decision == "raw" and raw_contracts_passed:
        return build_baseline(canonical_training_features)
    return previous_baseline
