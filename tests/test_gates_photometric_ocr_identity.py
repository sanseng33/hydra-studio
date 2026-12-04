from __future__ import annotations

import numpy as np

from hydra_drama.gates.identity import ArcFaceIdentityGate, l2_normalize
from hydra_drama.gates.ocr_logo import CleanTextGate
from hydra_drama.gates.photometric import (
    check_carry_photometric_drift,
    check_video_flash_and_burn,
)


def test_photometric_carry_drift_catches_yellow_burn() -> None:
    # Neutral dim interior anchor (RGB ~ [55, 58, 65])
    anchor = np.full((64, 64, 3), [55, 58, 65], dtype=np.uint8)
    clean_carry = np.full((64, 64, 3), [58, 60, 66], dtype=np.uint8)
    yellow_burned = np.full((64, 64, 3), [95, 88, 35], dtype=np.uint8)

    ok_verdict = check_carry_photometric_drift(clean_carry, anchor)
    assert ok_verdict.passed

    bad_verdict = check_carry_photometric_drift(yellow_burned, anchor)
    assert not bad_verdict.passed
    assert bad_verdict.yellow_b_delta > 6.0


def test_video_flash_gate_catches_single_frame_yellow_lightning_spike() -> None:
    steady_night = [np.full((64, 64, 3), [32, 36, 48], dtype=np.uint8) for _ in range(8)]
    assert check_video_flash_and_burn(steady_night).passed

    flashed = [f.copy() for f in steady_night]
    # Inject a bright yellow electric flash across 10% of frame 4
    flashed[4][:24, :24] = np.array([252, 238, 40], dtype=np.uint8)
    verdict = check_video_flash_and_burn(flashed)
    assert not verdict.passed
    assert verdict.worst_frame_index == 4


def test_clean_text_gate_flags_subtitles_and_ignores_noise() -> None:
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)

    clean_gate = CleanTextGate(detector_fn=lambda _: [("...", 0.91), ("a", 0.90)])
    assert clean_gate.check_frames([dummy]).passed

    dirty_gate = CleanTextGate(detector_fn=lambda _: [("每天只能变帅一次", 0.88)])
    verdict = dirty_gate.check_frames([dummy])
    assert not verdict.passed
    assert "每天只能变帅一次" in verdict.reason


def test_arcface_gate_enforces_distinct_two_person_matching() -> None:
    vec_c1 = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    vec_c2 = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    # Frame only contains c1's face -> must FAIL when both c1 and c2 are expected on screen!
    single_face_gate = ArcFaceIdentityGate(embedder_fn=lambda _: [vec_c1])
    v_fail = single_face_gate.verify_frames(
        [frame],
        {"c1": vec_c1.tolist(), "c2": vec_c2.tolist()},
        min_similarity=0.45,
    )
    assert not v_fail.passed
    assert "c2" in v_fail.reason

    # Frame contains both c1 and c2 -> PASSES!
    dual_face_gate = ArcFaceIdentityGate(embedder_fn=lambda _: [vec_c1, vec_c2])
    v_ok = dual_face_gate.verify_frames(
        [frame],
        {"c1": vec_c1.tolist(), "c2": vec_c2.tolist()},
        min_similarity=0.45,
    )
    assert v_ok.passed
    assert v_ok.matched_scores["c1"] > 0.99
    assert v_ok.matched_scores["c2"] > 0.99
