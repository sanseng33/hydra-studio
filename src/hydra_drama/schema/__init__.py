"""Hydra strongly-typed pipeline contracts."""

from .assets import CharacterSpec, FramingType, LightingRig, SceneSpec, ViewType, VoiceSpec
from .episode import (
    CANONICAL_NEGATIVE_CLAUSES,
    AudioMode,
    ContinuityMode,
    DialogueTurn,
    HydraEpisodeSpec,
    ResolvedTimeline,
    ShotSpec,
)
from .manifest import ArtifactRecord, RunManifest, compute_stage_digest, sha256_file

__all__ = [
    "CANONICAL_NEGATIVE_CLAUSES",
    "ArtifactRecord",
    "AudioMode",
    "CharacterSpec",
    "ContinuityMode",
    "DialogueTurn",
    "FramingType",
    "HydraEpisodeSpec",
    "LightingRig",
    "ResolvedTimeline",
    "RunManifest",
    "SceneSpec",
    "ShotSpec",
    "ViewType",
    "VoiceSpec",
    "compute_stage_digest",
    "sha256_file",
]
