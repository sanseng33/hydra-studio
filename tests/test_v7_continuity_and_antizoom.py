"""Regression tests for Hydra v7 Continuity, Spatial Anchor Cutbacks, and Strict Anti-Zoom Discipline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from hydra_drama.comfy.preflight import ResolvedH3SamplingPlan
from hydra_drama.compiler.h3_prompt import ZOOM_CREEP_NEGATIVE_BAN, compile_h3_omniref_prompt
from hydra_drama.compiler.timeline import solve_episode_timelines
from hydra_drama.config import load_config
from hydra_drama.schema.episode import HydraEpisodeSpec
from hydra_drama.stages.s6_master import resolve_episode_edit_plan
from hydra_drama.workflows.h3_omniref import build_h3_omniref_workflow

REPO_ROOT = Path(__file__).resolve().parents[1]
V7_PROFILE = REPO_ROOT / "configs" / "profiles" / "colab_a100_v7_continuity.yaml"
V7_EP1_SPEC = REPO_ROOT / "projects" / "dream_shatter" / "ep1_v7_continuity.json"


def _dummy_plan() -> ResolvedH3SamplingPlan:
    return ResolvedH3SamplingPlan(
        mode="base_20step_safe_fallback",
        unet_name="minimax_h3_ref2va_int8_convrot.safetensors",
        turbo_lora_name=None,
        steps=20,
        shift_video=12.0,
        shift_audio=3.0,
        nag_backend="core_nag_patcher",
    )


def test_v7_profile_locks_opening_only_and_strict_constant_focal_length() -> None:
    cfg = load_config(V7_PROFILE)
    assert cfg.h3.visual_guide_mode == "opening_only"
    assert cfg.h3.lock_tail_frame_scale is False
    assert cfg.h3.tail_guide_pass1_only is True
    assert cfg.h3.strict_constant_focal_length is True
    assert cfg.h3.nag.scale == pytest.approx(1.5)
    assert cfg.qa.max_zoom_creep_scale <= 1.18
    assert cfg.speech.preserve_natural_pauses is True
    assert cfg.speech.calibrate_speaking_rate is False
    assert math.isclose(cfg.keyframe.h3_image_width / cfg.keyframe.h3_image_height, 9 / 16, rel_tol=1e-6)
    assert math.isclose((cfg.h3.render_width or 0) / (cfg.h3.render_height or 1), 9 / 16, rel_tol=1e-6)
    assert math.isclose(cfg.h3.latent_upscale.width / cfg.h3.latent_upscale.height, 9 / 16, rel_tol=1e-6)


def test_v7_opening_only_pins_frame0_but_never_pins_frame_minus_1() -> None:
    cfg = load_config(V7_PROFILE)
    wf = build_h3_omniref_workflow(
        h3_plan=_dummy_plan(),
        h3_cfg=cfg.h3,
        clip_name="clip.safetensors",
        video_vae_name="vvae.safetensors",
        audio_vae_name="avae.safetensors",
        positive_prompt="test positive",
        negative_prompt="test negative",
        keyframe_remote="kf.png",
        character_remotes=[],
        ref_audio_remote="speech.wav",
        width=576,
        height=1024,
        target_frames=107,
        fps=24,
        seed=42,
        filename_prefix="test/v7-05",
        tail_keyframe_remote="must_be_ignored.png",
    )

    # Frame 0 anchored (visual + audio) for focal scale & seamless bounded_carry
    assert "118" in wf and wf["118"]["inputs"]["frame_idx"] == 0
    assert wf["118"]["inputs"]["image"] == ["110", 0]
    assert wf["118"]["inputs"]["audio"] == ["115", 0]
    assert "144" in wf and wf["144"]["inputs"]["image"] == ["110", 0]

    # Frame -1 MUST NEVER be created when `lock_tail_frame_scale=False` (zero end-of-shot gaze snap!)
    assert "119" not in wf
    assert "144t" not in wf


def test_strict_constant_focal_length_blocks_zoom_even_if_move_mentions_push() -> None:
    cfg = load_config(V7_PROFILE)
    spec = HydraEpisodeSpec.model_validate(json.loads(V7_EP1_SPEC.read_text(encoding="utf-8")))
    spec = solve_episode_timelines(spec, cfg.timeline)

    shot = spec.shots[2].model_copy(deep=True)
    shot.camera_move = "极缓推近"
    compiled = compile_h3_omniref_prompt(
        shot,
        spec.scenes[shot.scene_id],
        [spec.characters[cid] for cid in shot.character_ids],
        cinematic_realism=True,
        strict_constant_focal_length=True,
    )
    assert ZOOM_CREEP_NEGATIVE_BAN.strip(", ") in compiled.negative_prompt
    # Positive prompt MUST use clean positive tripod vocabulary and NEVER inject pink-elephant zoom words!
    assert "static locked-off heavy tripod camera" in compiled.positive_prompt
    low_pos = compiled.positive_prompt.lower()
    for forbidden in ("zoom", "dolly", "push-in", "close-up", "推镜", "推近", "放大人物脸部", "怼脸"):
        assert forbidden not in low_pos, f"Pink-elephant token {forbidden!r} leaked into positive prompt!"


def test_pass1_only_tail_anchor_wires_pass1_without_pass2_clamp() -> None:
    cfg = load_config(V7_PROFILE)
    cfg.h3.lock_tail_frame_scale = True
    cfg.h3.tail_guide_pass1_only = True
    wf = build_h3_omniref_workflow(
        h3_plan=_dummy_plan(),
        h3_cfg=cfg.h3,
        clip_name="clip.safetensors",
        video_vae_name="vvae.safetensors",
        audio_vae_name="avae.safetensors",
        positive_prompt="test positive",
        negative_prompt="test negative",
        keyframe_remote="kf.png",
        character_remotes=[],
        ref_audio_remote="speech.wav",
        width=576,
        height=1024,
        target_frames=124,
        fps=24,
        seed=42,
        filename_prefix="test/p1_tail",
        tail_keyframe_remote="tail.png",
    )
    assert "119" in wf and wf["119"]["inputs"]["frame_idx"] == -1
    assert "144t" not in wf


def test_ep1_v7_prompts_have_zero_pink_elephant_zoom_tokens_and_zero_prop_leaks() -> None:
    cfg = load_config(V7_PROFILE)
    spec = HydraEpisodeSpec.model_validate(json.loads(V7_EP1_SPEC.read_text(encoding="utf-8")))
    spec = solve_episode_timelines(spec, cfg.timeline)
    for shot in spec.shots:
        compiled = compile_h3_omniref_prompt(
            shot,
            spec.scenes[shot.scene_id],
            [spec.characters[cid] for cid in shot.character_ids],
            cinematic_realism=True,
            strict_constant_focal_length=True,
        )
        low_pos = compiled.positive_prompt.lower()
        for forbidden in ("zoom", "dolly", "push-in", "close-up", "推镜", "推近", "放大人物脸部", "怼脸"):
            assert forbidden not in low_pos, f"{shot.id} leaked pink-elephant token {forbidden!r}"
        # Movable breakfast props MUST NEVER leak into v7-03 (phone) or v7-05 (standing father-daughter)
        if shot.id in ("v7-03", "v7-05"):
            assert "烤吐司" not in compiled.positive_prompt
            assert "牛奶杯" not in compiled.positive_prompt


def test_ep1_v7_spec_continuity_and_zero_zoom_move_invariants() -> None:
    cfg = load_config(V7_PROFILE)
    spec = HydraEpisodeSpec.model_validate(json.loads(V7_EP1_SPEC.read_text(encoding="utf-8")))
    spec = solve_episode_timelines(spec, cfg.timeline)
    by_id = {s.id: s for s in spec.shots}

    # 1. Zero shots ask H3 to push/zoom in
    for s in spec.shots:
        assert "推" not in s.camera_move and "拉近" not in s.camera_move, f"{s.id} has zoom move: {s.camera_move}"

    # 2. Living room father-daughter exchange is merged into ONE continuous 2-turn take anchored to v7-03
    assert len(by_id["v7-05"].dialogue_turns) == 2
    assert by_id["v7-05"].spatial_anchor_from_shot_id == "v7-03"
    assert set(by_id["v7-05"].character_ids) == {"c_linwei", "c_father"}

    # 3. SUV crash backseat cutback preserves BOTH siblings and links spatially to v7-06
    assert by_id["v7-08"].spatial_anchor_from_shot_id == "v7-06"
    assert by_id["v7-08"].character_ids == ["c_linwei", "c_xiaoyu"]

    # 4. Same-room villa & ICU cutbacks carry explicit spatial anchors
    assert by_id["v7-03"].spatial_anchor_from_shot_id == "v7-02"
    assert by_id["v7-10"].spatial_anchor_from_shot_id == "v7-01"


def test_spatial_anchor_validator_rejects_forward_or_unknown_reference() -> None:
    raw = json.loads(V7_EP1_SPEC.read_text(encoding="utf-8"))
    raw["shots"][0]["spatial_anchor_from_shot_id"] = "v7-02"  # forward reference -> invalid!
    with pytest.raises(ValueError, match="earlier shot"):
        HydraEpisodeSpec.model_validate(raw)


def test_stage6_edl_protects_bounded_carry_handoff_frames() -> None:
    cfg = load_config(V7_PROFILE)
    spec = HydraEpisodeSpec.model_validate(json.loads(V7_EP1_SPEC.read_text(encoding="utf-8")))
    # Simulate a direct `bounded_carry` link between v7-02 -> v7-03 with zero explicit trims
    spec.shots[1].edit_trim_tail_sec = 0.0
    spec.shots[2].continuity_mode = "bounded_carry"
    spec.shots[2].carry_from_shot_id = "v7-02"
    spec.shots[2].edit_trim_head_sec = 0.0
    spec = solve_episode_timelines(spec, cfg.timeline)

    edl, _ = resolve_episode_edit_plan(
        spec,
        auto_trim_dead_tails=True,
        default_trim_head_sec=0.25,
        default_post_speech_hold_sec=0.35,
        enable_jl_cuts=True,
        default_j_cut_sec=0.25,
    )
    # Shot 1 (v7-02) MUST keep its exact final frame intact (no tail trim) for pixel handoff
    assert edl[1].src_vis_end_frame == edl[1].src_total_frames
    # Shot 2 (v7-03) MUST start at exact frame 0 (no head trim / no J-cut head advance)
    assert edl[2].src_vis_start_frame == 0
