"""Unit tests for Dual-Boundary Tail Scale Lock, Zoom-Creep QA Gate & Dramatic Acting Speech."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from hydra_drama.comfy.preflight import ResolvedH3SamplingPlan
from hydra_drama.compiler.audio_track import write_wav_pcm16
from hydra_drama.config import H3EngineConfig, LatentUpscaleConfig
from hydra_drama.gates.zoom_lock import (
    check_camera_zoom_creep,
    verify_or_rectify_tail_keyframe_scale,
)
from hydra_drama.schema.assets import VoiceSpec
from hydra_drama.schema.episode import DialogueTurn
from hydra_drama.stages.s2_speech import (
    calibrate_dramatic_speaking_rate,
    compact_internal_dead_pauses,
    compile_dramatic_acting_direction,
)
from hydra_drama.workflows.h3_omniref import build_h3_omniref_workflow


def _synthetic_room_frame(h: int = 384, w: int = 224) -> np.ndarray:
    rng = np.random.default_rng(20261207)
    base = rng.integers(35, 210, size=(h, w, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 1.1)
    for y in range(24, h - 24, 36):
        cv2.line(base, (12, y), (w - 12, y), (235, 220, 190), 2)
    for x in range(20, w - 20, 36):
        cv2.line(base, (x, 12), (x, h - 12), (180, 210, 240), 2)
    return base


def _zoom_crop_center(img: np.ndarray, zoom: float) -> np.ndarray:
    h, w = img.shape[:2]
    nh, nw = round(h / zoom), round(w / zoom)
    y0 = (h - nh) // 2
    x0 = (w - nw) // 2
    cropped = img[y0 : y0 + nh, x0 : x0 + nw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def test_dual_boundary_tail_addguide_wired_in_pass1_and_pass2() -> None:
    plan = ResolvedH3SamplingPlan(
        mode="base_20step_safe_fallback",
        unet_name="minimax_h3_ref2va_int8_convrot.safetensors",
        turbo_lora_name=None,
        steps=20,
        shift_video=12.0,
        shift_audio=3.0,
        nag_backend="core_nag_patcher",
    )
    cfg = H3EngineConfig(
        latent_upscale=LatentUpscaleConfig(enabled=True, width=768, height=1344, steps=8),
    )
    wf = build_h3_omniref_workflow(
        h3_plan=plan,
        h3_cfg=cfg,
        clip_name="qwen3_vl.safetensors",
        video_vae_name="vid_vae.safetensors",
        audio_vae_name="aud_vae.safetensors",
        positive_prompt="test positive",
        negative_prompt="test negative",
        keyframe_remote="hydra/kf/s1-03.png",
        character_remotes=[],
        ref_audio_remote="hydra/audio/s1-03_grid.wav",
        width=544,
        height=960,
        target_frames=124,
        fps=24,
        seed=42,
        filename_prefix="hydra/clips/s1-03",
        tail_keyframe_remote="hydra/kf_tail/s1-03_tail.png",
    )

    assert wf["118"]["class_type"] == "MiniMaxH3AddGuide"
    assert wf["118"]["inputs"]["frame_idx"] == 0
    assert wf["119"]["class_type"] == "MiniMaxH3AddGuide"
    assert wf["119"]["inputs"]["frame_idx"] == -1
    assert wf["119"]["inputs"]["positive"] == ["118", 0]
    assert "audio" not in wf["119"]["inputs"]
    assert wf["122"]["inputs"]["positive"] == ["119", 0]

    assert wf["144"]["inputs"]["frame_idx"] == 0
    assert wf["144t"]["class_type"] == "MiniMaxH3AddGuide"
    assert wf["144t"]["inputs"]["frame_idx"] == -1
    assert wf["144t"]["inputs"]["positive"] == ["144", 0]
    assert wf["145"]["inputs"]["positive"] == ["144t", 0]


def test_tail_keyframe_scale_rectification_and_rejection() -> None:
    opening = _synthetic_room_frame()
    # Moderate 1.11x drift should be rectified back to ~1.00x
    drifted = _zoom_crop_center(opening, 1.11)
    res_ok = verify_or_rectify_tail_keyframe_scale(opening, drifted)
    assert res_ok.was_warped is True
    assert res_ok.passed is True
    assert abs(res_ok.rectified_bg_scale - 1.0) <= 0.04

    # Extreme 1.45x close-up crop should be rejected so Stage 3 falls back safely
    extreme = _zoom_crop_center(opening, 1.45)
    res_bad = verify_or_rectify_tail_keyframe_scale(opening, extreme)
    assert res_bad.passed is False


def test_camera_zoom_creep_gate_catches_monotonic_push_in(tmp_path: Path) -> None:
    base = _synthetic_room_frame()
    h, w = base.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    locked_mp4 = tmp_path / "locked.mp4"
    vw1 = cv2.VideoWriter(str(locked_mp4), fourcc, 24.0, (w, h))
    for _ in range(24):
        vw1.write(cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
    vw1.release()
    v_locked = check_camera_zoom_creep(locked_mp4, max_zoom_scale=1.15)
    assert v_locked.passed is True
    assert v_locked.effective_scale <= 1.05

    zoomed_mp4 = tmp_path / "zoomed.mp4"
    vw2 = cv2.VideoWriter(str(zoomed_mp4), fourcc, 24.0, (w, h))
    for i in range(24):
        z = 1.0 + 0.40 * (i / 23.0)
        vw2.write(cv2.cvtColor(_zoom_crop_center(base, z), cv2.COLOR_RGB2BGR))
    vw2.release()
    v_zoomed = check_camera_zoom_creep(zoomed_mp4, max_zoom_scale=1.15)
    assert v_zoomed.passed is False
    assert v_zoomed.effective_scale > 1.20


def test_dramatic_acting_direction_and_rate_calibration(tmp_path: Path) -> None:
    v_spec = VoiceSpec(description="青年女声")
    t_panic = DialogueTurn(index=0, speaker_id="c_linwei", text="爸！小宇！", emotion="惊恐哭喊")
    p_panic = compile_dramatic_acting_direction(t_panic, None, v_spec)
    assert p_panic.emo_category == "panic_scream"
    assert p_panic.target_cps_min >= 5.2

    t_sob = DialogueTurn(
        index=0,
        speaker_id="c_linwei_icu",
        text="如果那天没有出门，我们一家人，是不是就不会碎在路上？",
        emotion="悲怆轻喃",
        delivery="inner_monologue",
    )
    p_sob = compile_dramatic_acting_direction(t_sob, None, v_spec)
    assert p_sob.emo_category == "tragic_sob"
    assert p_sob.target_cps_max <= 4.7

    # Build a synthetic sluggish take with a giant 0.6s dead internal pause and calibrate it
    sr = 32000
    t_axis = np.linspace(0.0, 0.8, round(0.8 * sr), dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 210.0 * t_axis)
    dead_gap = np.zeros(round(0.60 * sr), dtype=np.float32)
    raw = np.concatenate([tone, dead_gap, tone], axis=0)
    stereo = np.stack([raw, raw], axis=1)

    compacted = compact_internal_dead_pauses(stereo, sr, has_ellipsis=False)
    assert len(compacted) < len(stereo) - round(0.40 * sr)

    wav_file = write_wav_pcm16(tmp_path / "sluggish.wav", stereo, sr)
    t_cmd = DialogueTurn(index=0, speaker_id="c_nurse", text="明白，马上去！", emotion="干脆紧迫")
    p_cmd = compile_dramatic_acting_direction(t_cmd, None, v_spec)
    _, paced_dur = calibrate_dramatic_speaking_rate(wav_file, t_cmd.text, p_cmd, sample_rate=sr)
    # 5 Hanzi at >= 5.1 CPS should be compacted + accelerated down to ~0.9–1.25s (from 2.2s!)
    assert paced_dur < 1.35
