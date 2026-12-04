"""Deterministic local QA gates for Hydra keyframes and rendered clips."""

from .identity import ArcFaceIdentityGate, IdentityVerdict, cosine_similarity
from .media_probe import (
    GridSyncVerdict,
    VideoStreamProbe,
    check_grid_and_sync,
    extract_last_frame_png,
    probe_mp4_streams,
    sample_video_frames_rgb,
)
from .ocr_logo import CleanTextGate, OcrGateVerdict
from .photometric import (
    PhotometricDriftVerdict,
    VideoFlashVerdict,
    check_carry_photometric_drift,
    check_video_flash_and_burn,
    load_rgb_uint8,
    rgb_to_cielab,
)

__all__ = [
    "ArcFaceIdentityGate",
    "CleanTextGate",
    "GridSyncVerdict",
    "IdentityVerdict",
    "OcrGateVerdict",
    "PhotometricDriftVerdict",
    "VideoFlashVerdict",
    "VideoStreamProbe",
    "check_carry_photometric_drift",
    "check_grid_and_sync",
    "check_video_flash_and_burn",
    "cosine_similarity",
    "extract_last_frame_png",
    "load_rgb_uint8",
    "probe_mp4_streams",
    "rgb_to_cielab",
    "sample_video_frames_rgb",
]
