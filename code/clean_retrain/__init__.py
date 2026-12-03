"""CLEAN-Retrain safety kernel: paired replay (Stage A), dual-context gate (Stage B),
canonical baseline invariant (Stage C)."""
from .versioning import PipelineVersion, event_key
from .stage_a import FeatureSpec, StageAConfig, StageAResult, run_stage_a
from .stage_b import StageBConfig, StageBResult, run_stage_b
from .stage_c import choose_baseline
from .sample_size import replay_sample_size
from .calibration import calibrate_from_self_replay

__all__ = [
    "PipelineVersion", "event_key", "FeatureSpec", "StageAConfig", "StageAResult",
    "run_stage_a", "StageBConfig", "StageBResult", "run_stage_b", "choose_baseline",
    "replay_sample_size", "calibrate_from_self_replay",
]
