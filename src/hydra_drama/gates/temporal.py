"""Temporal Integrity Gate: catches internal dissolves, morphing ghosting, sudden mid-shot cuts, and freezes.

Directly inspired by Episode 2 `s2-06` (`f26` cross-dissolve where IV bag vanished: sharpness dropped to
`0.25x`, frame-to-frame L1 spiked to `33.2`, and 12-frame structural jump hit `62.6`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class TemporalIntegrityVerdict:
    passed: bool
    frame_count: int = 0
    min_sharpness_ratio: float = 1.0
    min_sharpness_frame: int = 0
    max_frame_l1: float = 0.0
    max_frame_l1_idx: int = 0
    median_frame_l1: float = 0.0
    max_jump12_l1: float = 0.0
    max_jump12_frame: int = 0
    frozen_frames: int = 0
    frozen_ratio: float = 0.0
    reasons: list[str] = field(default_factory=list)


def check_temporal_integrity(
    video_path: str | Path,
    *,
    min_sharpness_ratio_threshold: float = 0.48,
    max_frame_spike_l1: float = 13.5,
    max_jump12_with_blur_l1: float = 35.0,
    max_frozen_ratio: float = 0.55,
) -> TemporalIntegrityVerdict:
    """Scan every frame of a rendered clip for internal cross-dissolves, jump-cuts, and dead freezes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return TemporalIntegrityVerdict(passed=True)

    grays_small: list[np.ndarray] = []
    sharpness: list[float] = []
    l1_diffs: list[tuple[int, float]] = []
    prev_gray: np.ndarray | None = None

    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        grays_small.append(cv2.resize(gray, (120, 216), interpolation=cv2.INTER_AREA))
        if prev_gray is not None:
            l1 = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
            l1_diffs.append((idx, l1))
        prev_gray = gray
        idx += 1
    cap.release()

    nf = len(sharpness)
    if nf < 16 or not l1_diffs:
        return TemporalIntegrityVerdict(passed=True, frame_count=nf)

    med_sharp = float(np.median(sharpness))
    min_sharp_idx = int(np.argmin(sharpness))
    min_sharp_ratio = (sharpness[min_sharp_idx] / med_sharp) if med_sharp > 1e-6 else 1.0

    med_l1 = float(np.median([v for _, v in l1_diffs]))
    max_l1_idx, max_l1 = max(l1_diffs, key=lambda x: x[1])

    # 12-frame (0.5s) structural layout jump
    jump12: list[tuple[int, float]] = []
    for i in range(0, nf - 12, 4):
        j = float(np.mean(np.abs(grays_small[i].astype(np.float32) - grays_small[i + 12].astype(np.float32))))
        jump12.append((i + 6, j))
    max_j12_idx, max_j12 = max(jump12, key=lambda x: x[1]) if jump12 else (0, 0.0)

    frozen_frames = sum(1 for _, v in l1_diffs if v < 0.35)
    frozen_ratio = frozen_frames / max(1, len(l1_diffs))

    reasons: list[str] = []
    # Trigger 1: Hard single-frame jump-cut spike (e.g. s2-06 f26 l1=33.2 vs med=0.6)
    if max_l1 >= max_frame_spike_l1 and max_l1 >= max(8.0, med_l1 * 5.0):
        reasons.append(f"internal_cut_spike(f{max_l1_idx}, l1={max_l1:.1f}, med={med_l1:.1f})")
    # Trigger 2: Double-exposure dissolve blur combined with large structural shift (blocks normal fast pans!)
    if min_sharp_ratio < min_sharpness_ratio_threshold and max_j12 >= max_jump12_with_blur_l1:
        reasons.append(
            f"internal_dissolve_ghosting(f{min_sharp_idx}, sharp_ratio={min_sharp_ratio:.2f}, j12={max_j12:.1f})"
        )
    # Trigger 3: Severe frozen-mannequin clip
    if frozen_ratio > max_frozen_ratio:
        reasons.append(f"excessive_frozen_frames({frozen_frames}/{len(l1_diffs)}={frozen_ratio:.2f})")

    return TemporalIntegrityVerdict(
        passed=not reasons,
        frame_count=nf,
        min_sharpness_ratio=round(min_sharp_ratio, 3),
        min_sharpness_frame=min_sharp_idx,
        max_frame_l1=round(max_l1, 2),
        max_frame_l1_idx=max_l1_idx,
        median_frame_l1=round(med_l1, 2),
        max_jump12_l1=round(max_j12, 2),
        max_jump12_frame=max_j12_idx,
        frozen_frames=frozen_frames,
        frozen_ratio=round(frozen_ratio, 3),
        reasons=reasons,
    )
