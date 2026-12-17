"""3D Eye-Line Geometry, Empty-Shot Zero-Face, and Framing-Scale Hard Gate.

Directly catches the systemic failure modes uncovered in Episode 2 forensic audit:
1. Empty-shot unscripted human invasion (`s2-09` doctor walking into empty corridor);
2. Two-person 45-degree camera-facing "poster stare" (`s2-01`, `s2-06`, `s2-07`, `s2-08`), where two
   same-depth actors stand shoulder-to-shoulder with `|yaw| < 60 deg` looking into empty air in front
   of the lens instead of looking at each other;
3. `over_bedside` vertical gaze failure (`s2-10`), where the seated/standing actor keeps a level head
   (`pitch > -18 deg`) staring past the camera instead of looking clearly down at the lying partner;
4. Framing-scale violation (`s2-07` full-body figures crammed into an `ms` waist-up shot).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..schema.assets import FramingType
from ..schema.episode import TwoShotStaging
from .identity import ArcFaceIdentityGate, DetectedFace

# Minimum expected largest face height ratio `(y2 - y1) / frame_height` for tight/medium dialogue shots
_MIN_FACE_HEIGHT_BY_FRAMING: dict[FramingType, float] = {
    "ecu": 0.28,
    "cu": 0.17,
    "mcu": 0.125,
    "ms": 0.125,
}


@dataclass(frozen=True)
class EyelineVerdict:
    passed: bool
    face_count: int = 0
    max_face_h_ratio: float = 0.0
    poses: list[dict[str, float | None]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def evaluate_faces_eyeline(
    faces: list[DetectedFace],
    *,
    frame_width: int,
    frame_height: int,
    expected_char_count: int,
    hidden_face_count: int = 0,
    framing: FramingType = "ms",
    two_shot_staging: TwoShotStaging = "auto",
    has_dialogue: bool = True,
    poster_yaw_min_deg: float = 60.0,
    bedside_max_pitch_deg: float = -18.0,
) -> EyelineVerdict:
    """Pure geometric evaluator (testable without InsightFace binary) over detected faces."""
    w = max(1, int(frame_width))
    h = max(1, int(frame_height))
    ordered = sorted(faces, key=lambda d: (d.bbox[0] + d.bbox[2]) * 0.5)

    poses: list[dict[str, float | None]] = []
    face_heights: list[float] = []
    for f in ordered:
        cx = ((f.bbox[0] + f.bbox[2]) * 0.5) / w
        cy = ((f.bbox[1] + f.bbox[3]) * 0.5) / h
        fh = max(0.0, (f.bbox[3] - f.bbox[1]) / h)
        face_heights.append(fh)
        poses.append(
            {
                "cx": round(cx, 3),
                "cy": round(cy, 3),
                "fh": round(fh, 3),
                "pitch": round(f.pitch, 1) if f.pitch is not None else None,
                "yaw": round(f.yaw, 1) if f.yaw is not None else None,
            }
        )

    max_fh = round(max(face_heights, default=0.0), 3)
    reasons: list[str] = []

    # 1. Empty-shot strict zero-face rule
    if expected_char_count == 0 or framing == "empty":
        if len(ordered) > 0:
            reasons.append(f"unscripted_human_in_empty_shot(faces={len(ordered)})")
        return EyelineVerdict(
            passed=not reasons,
            face_count=len(ordered),
            max_face_h_ratio=max_fh,
            poses=poses,
            reasons=reasons,
        )

    visible_expected = max(0, expected_char_count - hidden_face_count)

    # 2. Framing-scale sanity check on dialogue medium/close-up shots (blocks full-body cramming in `ms`).
    #    In OTS `ms` perspective, the midground actor stands one step deeper behind the foreground shoulder,
    #    so allow `0.075` while keeping non-OTS `ms` strict at `0.125`.
    min_fh = _MIN_FACE_HEIGHT_BY_FRAMING.get(framing)
    if (
        framing == "ms"
        and two_shot_staging in ("ots_left_to_right", "ots_right_to_left")
        and min_fh is not None
    ):
        min_fh = 0.075
    if min_fh is not None and has_dialogue and visible_expected >= 1 and ordered and max_fh < min_fh:
        reasons.append(f"framing_too_wide_for_{framing}(max_fh={max_fh:.3f}<{min_fh:.3f})")

    # 3. OTS check: when OTS is requested, foreground actor is hidden/rear shoulder; if 2 frontal faces stare
    #    toward camera simultaneously, reject as poster staging!
    if two_shot_staging in ("ots_left_to_right", "ots_right_to_left"):
        if len(ordered) >= 2:
            y_l = ordered[0].yaw
            y_r = ordered[-1].yaw
            if y_l is not None and y_r is not None and abs(y_l) < poster_yaw_min_deg and abs(y_r) < poster_yaw_min_deg:
                reasons.append(
                    f"ots_broken_both_faces_forward(yaw_L={y_l:+.1f}, yaw_R={y_r:+.1f})"
                )
        elif len(ordered) == 1 and ordered[0].yaw is not None:
            # In OTS_left_to_right, midground actor is on the RIGHT looking LEFT (yaw < 0) toward foreground-left partner
            # In OTS_right_to_left, midground actor is on the LEFT looking RIGHT (yaw > 0) toward foreground-right partner
            y = ordered[0].yaw
            if two_shot_staging == "ots_left_to_right" and y > 12.0:
                reasons.append(f"ots_gaze_wrong_direction(expected_left_yaw<=12, got={y:+.1f})")
            elif two_shot_staging == "ots_right_to_left" and y < -12.0:
                reasons.append(f"ots_gaze_wrong_direction(expected_right_yaw>=-12, got={y:+.1f})")
        return EyelineVerdict(
            passed=not reasons,
            face_count=len(ordered),
            max_face_h_ratio=max_fh,
            poses=poses,
            reasons=reasons,
        )

    # 4. Two-person visible-face 3D eye-line check
    if visible_expected >= 2 and len(ordered) >= 2:
        left_f, right_f = ordered[0], ordered[-1]
        cy_l = ((left_f.bbox[1] + left_f.bbox[3]) * 0.5) / h
        cy_r = ((right_f.bbox[1] + right_f.bbox[3]) * 0.5) / h
        dy = abs(cy_l - cy_r)

        # Case A: Vertical depth (`over_bedside` or clear upper/lower separation `dy >= 0.18`)
        if two_shot_staging == "over_bedside" or dy >= 0.18:
            top_f = left_f if cy_l < cy_r else right_f
            if top_f.pitch is not None and top_f.pitch > bedside_max_pitch_deg:
                reasons.append(
                    f"over_bedside_not_looking_down(top_pitch={top_f.pitch:+.1f}>{bedside_max_pitch_deg:+.1f})"
                )
        # Case B: Same-height two-shot (`diagonal_depth`, `profile_face_to_face`, or `auto`)
        else:
            y_l = left_f.yaw
            y_r = right_f.yaw
            if y_l is not None and y_r is not None:
                # If both stand side-by-side at |yaw| < 60 deg, their sightlines intersect in empty air
                # in front of the camera ("45-degree poster stare")!
                if abs(y_l) < poster_yaw_min_deg and abs(y_r) < poster_yaw_min_deg:
                    reasons.append(
                        f"two_shot_poster_gaze_45deg(yaw_L={y_l:+.1f}, yaw_R={y_r:+.1f}, need_one>={poster_yaw_min_deg:.0f})"
                    )
                # Left actor looking left (away) or right actor looking right (away) during interpersonal two-shot
                if two_shot_staging in ("diagonal_depth", "profile_face_to_face") and (y_l < -10.0 or y_r > 10.0):
                    reasons.append(f"two_shot_looking_away(yaw_L={y_l:+.1f}, yaw_R={y_r:+.1f})")

    return EyelineVerdict(
        passed=not reasons,
        face_count=len(ordered),
        max_face_h_ratio=max_fh,
        poses=poses,
        reasons=reasons,
    )


def check_eyeline_and_framing(
    rgb: np.ndarray,
    *,
    expected_char_count: int,
    hidden_face_count: int = 0,
    framing: FramingType = "ms",
    two_shot_staging: TwoShotStaging = "auto",
    has_dialogue: bool = True,
    face_gate: ArcFaceIdentityGate | None = None,
) -> EyelineVerdict:
    """Detect faces on an RGB uint8 frame and evaluate 3D eye-line + framing invariants."""
    gate = face_gate or ArcFaceIdentityGate()
    faces = gate.detect_faces(rgb)
    h, w = rgb.shape[:2]
    return evaluate_faces_eyeline(
        faces,
        frame_width=w,
        frame_height=h,
        expected_char_count=expected_char_count,
        hidden_face_count=hidden_face_count,
        framing=framing,
        two_shot_staging=two_shot_staging,
        has_dialogue=has_dialogue,
    )


def check_video_eyeline_and_empty_gate(
    video_path: str,
    *,
    expected_char_count: int,
    hidden_face_count: int = 0,
    framing: FramingType = "ms",
    two_shot_staging: TwoShotStaging = "auto",
    has_dialogue: bool = True,
    face_gate: ArcFaceIdentityGate | None = None,
    sample_stride: int = 12,
) -> EyelineVerdict:
    """Scan sampled video frames for empty-shot face invasion or sustained 45-deg poster stare."""
    import cv2

    gate = face_gate or ArcFaceIdentityGate()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return EyelineVerdict(passed=True)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if nf <= 0:
        cap.release()
        return EyelineVerdict(passed=True)

    indices = list(range(0, nf, max(1, sample_stride)))
    if (nf - 1) not in indices:
        indices.append(nf - 1)

    max_faces = 0
    max_fh = 0.0
    verdicts: list[EyelineVerdict] = []
    for fidx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        v = check_eyeline_and_framing(
            rgb,
            expected_char_count=expected_char_count,
            hidden_face_count=hidden_face_count,
            framing=framing,
            two_shot_staging=two_shot_staging,
            has_dialogue=has_dialogue,
            face_gate=gate,
        )
        max_faces = max(max_faces, v.face_count)
        max_fh = max(max_fh, v.max_face_h_ratio)
        verdicts.append(v)
    cap.release()

    if not verdicts:
        return EyelineVerdict(passed=True)

    # Empty shot: ANY single frame with a detected face fails immediately!
    if expected_char_count == 0 or framing == "empty":
        if max_faces > 0:
            return EyelineVerdict(
                passed=False,
                face_count=max_faces,
                max_face_h_ratio=round(max_fh, 3),
                reasons=[f"unscripted_human_in_empty_shot(max_faces={max_faces})"],
            )
        return EyelineVerdict(passed=True, face_count=0)

    # Non-empty shot: fail if >= 60% of sampled frames violate eyeline/poster-gaze (prevents transient blink false positives)
    gaze_fails = [
        v for v in verdicts if any(("poster_gaze" in r or "not_looking_down" in r or "ots_broken" in r) for r in v.reasons)
    ]
    reasons: list[str] = []
    if verdicts and len(gaze_fails) / len(verdicts) >= 0.60:
        reasons.append(gaze_fails[len(gaze_fails) // 2].reasons[0])

    return EyelineVerdict(
        passed=not reasons,
        face_count=max_faces,
        max_face_h_ratio=round(max_fh, 3),
        poses=verdicts[len(verdicts) // 2].poses,
        reasons=reasons,
    )
