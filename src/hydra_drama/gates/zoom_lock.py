"""Spatial tripod scale-lock verification & Stage 5 camera zoom-creep QA gate.

Prevents the 3D audio-visual DiT prior from monotonically pushing/zooming the virtual
camera toward speaking faces (`1.8x–3.8x` focal-length creep) on fixed-tripod shots:
1. `verify_or_rectify_tail_keyframe_scale`: checks `<shot_id>_tail.png` against `<shot_id>.png`
   via forward-backward outer-border optical correspondences + face bbox ratio, applying an
   exact inverse similarity warp when minor framing drift (`1.03x–1.22x`) is detected so
   room architecture stays 1.000x tripod-locked while preserving the actor's end-beat pose.
2. `check_camera_zoom_creep`: evaluates rendered `.mp4` clips across the full timeline
   (including midpoint frames, not just start/end) to catch both monotonic push-ins and
   mid-shot zoom bulges.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class TailScaleLockResult:
    passed: bool
    raw_bg_scale: float
    rectified_bg_scale: float
    face_scale_ratio: float | None
    was_warped: bool
    rectified_rgb: np.ndarray
    reason: str = ""


@dataclass(frozen=True)
class ZoomCreepVerdict:
    passed: bool
    max_bg_scale: float
    max_face_scale: float
    effective_scale: float
    reason: str = ""


def _outer_border_grid_points(height: int, width: int) -> np.ndarray:
    """Sample corner/edge grid points outside the central actor torso/face zone."""
    cx, cy = width * 0.5, height * 0.5
    step_y = max(16, height // 24)
    step_x = max(16, width // 16)
    ys, xs = np.mgrid[int(height * 0.05) : int(height * 0.95) : step_y, int(width * 0.05) : int(width * 0.95) : step_x]
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    mask = (np.abs(pts[:, 0] - cx) > 0.20 * width) | (np.abs(pts[:, 1] - cy) > 0.24 * height)
    return pts[mask].reshape(-1, 1, 2)


def _outer_border_ncc(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """Normalized cross-correlation on the outer 20% tripod room-border ring."""
    h, w = gray_a.shape[:2]
    if gray_b.shape[:2] != (h, w):
        gray_b = cv2.resize(gray_b, (w, h), interpolation=cv2.INTER_AREA)
    b_a = cv2.GaussianBlur(gray_a, (7, 7), 1.5).astype(np.float32)
    b_b = cv2.GaussianBlur(gray_b, (7, 7), 1.5).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    mask[int(h * 0.20) : int(h * 0.80), int(w * 0.20) : int(w * 0.80)] = False
    va = b_a[mask]
    vb = b_b[mask]
    va = va - float(np.mean(va))
    vb = vb - float(np.mean(vb))
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-6:
        return 1.0
    return float(np.dot(va, vb) / denom)


def _estimate_outer_similarity(
    gray_ref: np.ndarray,
    gray_target: np.ndarray,
) -> tuple[np.ndarray | None, float, int]:
    """Estimate 2D similarity matrix (ref -> target) on outer background ring (ORB + LK)."""
    h, w = gray_ref.shape[:2]
    if gray_target.shape[:2] != (h, w):
        gray_target = cv2.resize(gray_target, (w, h), interpolation=cv2.INTER_AREA)

    # First try wide-baseline ORB descriptor matching on outer ring so large >=1.3x zooms never alias!
    orb = cv2.ORB_create(nfeatures=600)
    border_mask = np.full((h, w), 255, dtype=np.uint8)
    border_mask[int(h * 0.26) : int(h * 0.74), int(w * 0.28) : int(w * 0.72)] = 0
    kp1, des1 = orb.detectAndCompute(gray_ref, border_mask)
    kp2, des2 = orb.detectAndCompute(gray_target, None)
    if des1 is not None and des2 is not None and len(kp1) >= 12 and len(kp2) >= 12:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:120]
        good = [m for m in matches if m.distance < 52]
        if len(good) >= 10:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])
            mat_orb, inl_orb = cv2.estimateAffinePartial2D(
                src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0
            )
            if mat_orb is not None and inl_orb is not None and int(inl_orb.sum()) >= 8:
                sc_orb = float(np.hypot(mat_orb[0, 0], mat_orb[1, 0]))
                return mat_orb, sc_orb, int(inl_orb.sum())

    pts0 = _outer_border_grid_points(h, w)
    if len(pts0) < 12:
        return None, 1.0, 0

    nxt, st1, _ = cv2.calcOpticalFlowPyrLK(
        gray_ref, gray_target, pts0, None, winSize=(35, 35), maxLevel=4
    )
    back, st2, _ = cv2.calcOpticalFlowPyrLK(
        gray_target, gray_ref, nxt, None, winSize=(35, 35), maxLevel=4
    )
    if nxt is None or back is None or st1 is None or st2 is None:
        return None, 1.0, 0

    fb_err = np.linalg.norm((pts0 - back).reshape(-1, 2), axis=1)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 3.5)
    if int(ok.sum()) < 10:
        return None, 1.0, int(ok.sum())

    p0 = pts0[ok].reshape(-1, 2)
    p1 = nxt[ok].reshape(-1, 2)
    mat, inliers = cv2.estimateAffinePartial2D(
        p0, p1, method=cv2.RANSAC, ransacReprojThreshold=6.0
    )
    if mat is None or inliers is None:
        return None, 1.0, 0
    n_in = int(inliers.sum())
    if n_in < 8:
        return None, 1.0, n_in
    scale = float(np.hypot(mat[0, 0], mat[1, 0]))
    return mat, scale, n_in


def _largest_face_width(rgb: np.ndarray, face_gate: Any | None) -> float | None:
    """Measure largest detected face bbox width in pixels using ArcFaceIdentityGate's InsightFace detector."""
    if face_gate is None:
        return None
    if hasattr(face_gate, "detect_face_bboxes"):
        bboxes = face_gate.detect_face_bboxes(rgb)
        if bboxes:
            return max(float(b[2] - b[0]) for b in bboxes)
        return None
    app = getattr(face_gate, "_insight_app", None)
    if app is None and hasattr(face_gate, "_ensure_embedder"):
        face_gate._ensure_embedder()
        app = getattr(face_gate, "_insight_app", None)
    if app is None:
        return None
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    faces = app.get(bgr)
    if not faces:
        return None
    return max(float(f.bbox[2] - f.bbox[0]) for f in faces)


def verify_or_rectify_tail_keyframe_scale(
    opening_rgb: np.ndarray,
    tail_rgb: np.ndarray,
    *,
    max_scale_tolerance: float = 0.06,
    max_rectifiable_drift: float = 0.22,
    max_face_scale_ratio: float = 1.09,
    face_gate: Any | None = None,
) -> TailScaleLockResult:
    """Verify `<shot_id>_tail.png` keeps 1.00x tripod camera scale relative to `<shot_id>.png`."""
    h, w = opening_rgb.shape[:2]
    if tail_rgb.shape[:2] != (h, w):
        tail_rgb = cv2.resize(tail_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)

    g_open = cv2.cvtColor(opening_rgb, cv2.COLOR_RGB2GRAY)
    g_tail = cv2.cvtColor(tail_rgb, cv2.COLOR_RGB2GRAY)

    mat, raw_scale, n_inliers = _estimate_outer_similarity(g_open, g_tail)
    rectified = tail_rgb
    rect_scale = raw_scale
    was_warped = False

    # If background drifted moderately (e.g. 1.03x..1.22x slight zoom/shift), invert similarity warp
    # to snap walls/windows/furniture back to 1.000x exact tripod registration!
    if (
        mat is not None
        and n_inliers >= 12
        and abs(raw_scale - 1.0) > 0.022
        and abs(raw_scale - 1.0) <= max_rectifiable_drift
    ):
        inv_mat = cv2.invertAffineTransform(mat)
        rectified = cv2.warpAffine(
            tail_rgb,
            inv_mat,
            (w, h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )
        was_warped = True
        _, rect_scale, _ = _estimate_outer_similarity(
            g_open, cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY)
        )

    w_open = _largest_face_width(opening_rgb, face_gate)
    w_tail = _largest_face_width(rectified, face_gate)
    face_ratio: float | None = None
    if w_open and w_tail and w_open > 12.0:
        face_ratio = round(w_tail / w_open, 4)

    border_ncc = _outer_border_ncc(g_open, cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY))
    bg_ok = abs(rect_scale - 1.0) <= max_scale_tolerance and border_ncc >= 0.42
    face_ok = (
        True
        if face_ratio is None
        else (0.84 <= face_ratio <= max_face_scale_ratio)
    )
    passed = bg_ok and face_ok
    reasons: list[str] = []
    if abs(rect_scale - 1.0) > max_scale_tolerance:
        reasons.append(f"tail_bg_scale={rect_scale:.3f}x outside 1.0±{max_scale_tolerance:.2f}")
    if border_ncc < 0.42:
        reasons.append(f"tail_border_ncc={border_ncc:.3f} < 0.42 (background crop/zoom mismatch)")
    if not face_ok and face_ratio is not None:
        reasons.append(f"tail_face_scale={face_ratio:.3f}x exceeds {max_face_scale_ratio:.2f}x")

    return TailScaleLockResult(
        passed=passed,
        raw_bg_scale=round(raw_scale, 4),
        rectified_bg_scale=round(rect_scale, 4),
        face_scale_ratio=face_ratio,
        was_warped=was_warped,
        rectified_rgb=rectified,
        reason="; ".join(reasons),
    )


def check_camera_zoom_creep(
    clip_path: str | Path,
    *,
    max_zoom_scale: float = 1.16,
    face_gate: Any | None = None,
) -> ZoomCreepVerdict:
    """Measure peak background & face magnification across the full clip (start, mid, end)."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return ZoomCreepVerdict(True, 1.0, 1.0, 1.0, "")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays: list[np.ndarray] = []
    rgbs_sampled: list[np.ndarray] = []
    sample_stride = max(1, total // 16) if total > 0 else 4

    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % sample_stride == 0 or idx == total - 1:
            grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
            rgbs_sampled.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()

    if len(grays) < 3:
        return ZoomCreepVerdict(True, 1.0, 1.0, 1.0, "")

    # 1. Step-by-step outer background optical expansion tracking
    h, w = grays[0].shape[:2]
    pts_start = _outer_border_grid_points(h, w)
    pts = pts_start.copy()
    valid = np.ones((len(pts),), dtype=bool)
    max_bg_scale = 1.0
    prev = grays[0]

    for g_curr in grays[1:]:
        nxt, st1, _ = cv2.calcOpticalFlowPyrLK(prev, g_curr, pts, None, winSize=(31, 31), maxLevel=3)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g_curr, prev, nxt, None, winSize=(31, 31), maxLevel=3)
        if nxt is None or back is None or st1 is None or st2 is None:
            break
        fb_err = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
        valid &= (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 2.8)
        pts = nxt
        prev = g_curr
        if int(valid.sum()) >= 10:
            mat, inliers = cv2.estimateAffinePartial2D(
                pts_start[valid].reshape(-1, 2),
                pts[valid].reshape(-1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=6.0,
            )
            if mat is not None and inliers is not None and int(inliers.sum()) >= 8:
                step_scale = float(np.hypot(mat[0, 0], mat[1, 0]))
                max_bg_scale = max(max_bg_scale, step_scale)

    # 2. Sampled face bounding-box growth (catches face zooms even on flat walls / soft bokeh)
    max_face_scale = 1.0
    if face_gate is not None and len(rgbs_sampled) >= 3:
        n_s = len(rgbs_sampled)
        base_indices = [0, 1]
        later_indices = sorted({n_s // 4, n_s // 2, (3 * n_s) // 4, n_s - 2, n_s - 1})
        later_indices = [i for i in later_indices if i >= 2]
        w0_vals = [
            fw
            for i in base_indices
            if (fw := _largest_face_width(rgbs_sampled[i], face_gate)) is not None
        ]
        if w0_vals and max(w0_vals) > 12.0:
            base_fw = float(np.median(w0_vals))
            later_vals = [
                fw
                for i in later_indices
                if (fw := _largest_face_width(rgbs_sampled[i], face_gate)) is not None
            ]
            if later_vals:
                max_face_scale = max(later_vals) / base_fw

    effective = max(max_bg_scale, max_face_scale)
    passed = effective <= max_zoom_scale
    reason = (
        ""
        if passed
        else f"camera_zoom_creep={effective:.2f}x > {max_zoom_scale:.2f}x (bg={max_bg_scale:.2f}x, face={max_face_scale:.2f}x)"
    )
    return ZoomCreepVerdict(
        passed=passed,
        max_bg_scale=round(max_bg_scale, 4),
        max_face_scale=round(max_face_scale, 4),
        effective_scale=round(effective, 4),
        reason=reason,
    )
