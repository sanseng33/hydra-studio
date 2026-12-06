"""CIE LAB & Rec.709 photometric gates catching yellow flashes, lightning bursts, and carry burn.

Implemented in pure `numpy` + `Pillow` (sRGB -> XYZ D65 -> CIE L*a*b*) with zero native OpenCV
build dependencies so it runs deterministically across any OS or container.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PhotometricDriftVerdict:
    passed: bool
    luma_delta: float
    yellow_b_delta: float
    highlight_clip_ratio: float
    reason: str = ""


@dataclass(frozen=True)
class VideoFlashVerdict:
    passed: bool
    max_global_luma_jump: float
    max_p98_spike: float
    max_yellow_burn_ratio: float
    worst_frame_index: int
    reason: str = ""


def load_rgb_uint8(path: str | Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def rgb_to_cielab(rgb_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB `(H, W, 3)` array to CIE L*a*b* (`L*` in `[0, 100]`, `a*, b*` in `[-128, 127]`)."""
    srgb = rgb_uint8.astype(np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    # sRGB to XYZ (D65)
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kappa * z + 16.0) / 116.0)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1).astype(np.float32)


def check_carry_photometric_drift(
    candidate_rgb: np.ndarray,
    anchor_rgb: np.ndarray,
    *,
    max_luma_drift: float = 12.0,
    max_yellow_drift: float = 6.0,
    max_highlight_clip_ratio: float = 0.03,
) -> PhotometricDriftVerdict:
    """Guard `bounded_carry` frames against cumulative VAE re-encoding yellow cast & overexposure."""
    cand_lab = rgb_to_cielab(candidate_rgb)
    anch_lab = rgb_to_cielab(anchor_rgb)

    luma_delta = float(cand_lab[..., 0].mean() - anch_lab[..., 0].mean())
    yellow_delta = float(cand_lab[..., 2].mean() - anch_lab[..., 2].mean())
    clip_ratio = float((cand_lab[..., 0] >= 96.5).mean())

    reasons: list[str] = []
    if abs(luma_delta) > max_luma_drift:
        reasons.append(f"|ΔL*|={abs(luma_delta):.2f} > {max_luma_drift}")
    if yellow_delta > max_yellow_drift:
        reasons.append(f"yellow +Δb*={yellow_delta:.2f} > {max_yellow_drift}")
    if clip_ratio > max_highlight_clip_ratio:
        reasons.append(f"highlight_clip={clip_ratio:.3f} > {max_highlight_clip_ratio}")

    return PhotometricDriftVerdict(
        passed=not reasons,
        luma_delta=round(luma_delta, 3),
        yellow_b_delta=round(yellow_delta, 3),
        highlight_clip_ratio=round(clip_ratio, 4),
        reason="; ".join(reasons),
    )


def check_video_flash_and_burn(
    frames_rgb: list[np.ndarray],
    *,
    max_frame_luma_jump: float = 26.0,
    max_p98_spike: float = 42.0,
    max_yellow_burn_ratio: float = 0.04,
    max_chroma_jump: float = 9.5,
) -> VideoFlashVerdict:
    """Detect sudden yellow flashes, electric lightning bursts, reference-card cuts, and highlight burn."""
    if not frames_rgb:
        raise ValueError("frames_rgb must contain at least 1 frame")

    mean_lumas: list[float] = []
    mean_as: list[float] = []
    mean_bs: list[float] = []
    p98_lumas: list[float] = []
    yellow_ratios: list[float] = []

    for frame in frames_rgb:
        # Downsample stride=2 for fast evaluation without missing spark/flash regions
        sub = frame[::2, ::2]
        lab = rgb_to_cielab(sub)
        l_ch = lab[..., 0]
        a_ch = lab[..., 1]
        b_ch = lab[..., 2]
        mean_lumas.append(float(l_ch.mean()))
        mean_as.append(float(a_ch.mean()))
        mean_bs.append(float(b_ch.mean()))
        p98_lumas.append(float(np.percentile(l_ch, 98.0)))
        # Bright warm/yellow burn pixels: high lightness AND strong positive yellow b*
        yellow_burn = (l_ch > 80.0) & (b_ch > 28.0)
        yellow_ratios.append(float(yellow_burn.mean()))

    max_jump = 0.0
    max_spike = 0.0
    peak_chroma_jump = 0.0
    worst_idx = 0

    for idx in range(1, len(frames_rgb)):
        jump = abs(mean_lumas[idx] - mean_lumas[idx - 1])
        spike = abs(p98_lumas[idx] - p98_lumas[idx - 1])
        c_jump = float(np.hypot(mean_as[idx] - mean_as[idx - 1], mean_bs[idx] - mean_bs[idx - 1]))
        if jump > max_jump or spike > max_spike or c_jump > peak_chroma_jump:
            worst_idx = idx
        max_jump = max(max_jump, jump)
        max_spike = max(max_spike, spike)
        peak_chroma_jump = max(peak_chroma_jump, c_jump)

    peak_yellow = max(yellow_ratios)
    if peak_yellow > max_yellow_burn_ratio:
        worst_idx = int(np.argmax(yellow_ratios))

    reasons: list[str] = []
    if max_jump > max_frame_luma_jump:
        reasons.append(f"frame_luma_jump={max_jump:.2f} > {max_frame_luma_jump}")
    if max_spike > max_p98_spike:
        reasons.append(f"p98_lightning_spike={max_spike:.2f} > {max_p98_spike}")
    if peak_chroma_jump > max_chroma_jump:
        reasons.append(f"scene_chroma_cut_jump={peak_chroma_jump:.2f} > {max_chroma_jump}")
    if peak_yellow > max_yellow_burn_ratio:
        reasons.append(f"yellow_burn_ratio={peak_yellow:.4f} > {max_yellow_burn_ratio}")

    return VideoFlashVerdict(
        passed=not reasons,
        max_global_luma_jump=round(max_jump, 3),
        max_p98_spike=round(max_spike, 3),
        max_yellow_burn_ratio=round(peak_yellow, 5),
        worst_frame_index=worst_idx,
        reason="; ".join(reasons),
    )
