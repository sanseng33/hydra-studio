"""Regression tests for 3D Eye-Line Geometry, OTS/Diagonal Staging, Empty-Shot LoRA Ban, and Temporal Gates."""

from __future__ import annotations

import json
from pathlib import Path

from hydra_drama.comfy.preflight import ResolvedH3SamplingPlan
from hydra_drama.compiler.h3_prompt import (
    EMPTY_SHOT_NO_HUMAN_NEGATIVE_BAN,
    compile_h3_omniref_prompt,
)
from hydra_drama.compiler.timeline import solve_episode_timelines
from hydra_drama.config import load_config
from hydra_drama.gates.eyeline import evaluate_faces_eyeline
from hydra_drama.gates.identity import DetectedFace
from hydra_drama.schema.episode import HydraEpisodeSpec
from hydra_drama.stages.s3_keyframes import effective_hidden_face_ids
from hydra_drama.workflows.h3_image_assets import build_h3_image_keyframe_workflow
from hydra_drama.workflows.h3_omniref import build_h3_omniref_workflow

REPO_ROOT = Path(__file__).resolve().parents[1]
L4_PROFILE = REPO_ROOT / "configs" / "profiles" / "colab_l4_v7_480p.yaml"
EP2_SPEC = REPO_ROOT / "projects" / "dream_shatter" / "ep2_v7_continuity.json"


def _dummy_plan() -> ResolvedH3SamplingPlan:
    return ResolvedH3SamplingPlan(
        mode="base_20step_safe_fallback",
        unet_name="minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        turbo_lora_name=None,
        steps=20,
        shift_video=12.0,
        shift_audio=3.0,
        nag_backend="core_nag_patcher",
    )


def test_eyeline_gate_rejects_45deg_poster_stare_and_passes_diagonal_depth() -> None:
    # Real Ep2 s2-07/s2-08 failure pattern: two same-height actors both at +-48 deg facing camera!
    bad_faces = [
        DetectedFace(bbox=(250, 350, 420, 560), pitch=-4.0, yaw=44.4),
        DetectedFace(bbox=(580, 370, 750, 570), pitch=-3.0, yaw=-47.3),
    ]
    bad = evaluate_faces_eyeline(
        bad_faces,
        frame_width=960,
        frame_height=1728,
        expected_char_count=2,
        framing="mcu",
        two_shot_staging="diagonal_depth",
    )
    assert not bad.passed
    assert any("two_shot_poster_gaze_45deg" in r for r in bad.reasons)

    # Valid staggered diagonal-depth: foreground-left turned +78 deg right, background-right -28 deg left straight at eyes!
    good_faces = [
        DetectedFace(bbox=(160, 420, 380, 680), pitch=-2.0, yaw=78.0),
        DetectedFace(bbox=(560, 380, 760, 620), pitch=-1.0, yaw=-28.0),
    ]
    good = evaluate_faces_eyeline(
        good_faces,
        frame_width=960,
        frame_height=1728,
        expected_char_count=2,
        framing="mcu",
        two_shot_staging="diagonal_depth",
    )
    assert good.passed, f"Valid diagonal-depth gaze was wrongly rejected: {good.reasons}"


def test_eyeline_gate_rejects_level_over_bedside_and_passes_downward_gaze() -> None:
    # Real Ep2 s2-10 failure: Shen at pitch=-14.2 (too level, staring past camera instead of down at pillow)
    bad_faces = [
        DetectedFace(bbox=(200, 400, 450, 780), pitch=-14.2, yaw=46.5),
        DetectedFace(bbox=(680, 820, 880, 1060), pitch=13.7, yaw=27.3),
    ]
    bad = evaluate_faces_eyeline(
        bad_faces,
        frame_width=960,
        frame_height=1728,
        expected_char_count=2,
        framing="ms",
        two_shot_staging="over_bedside",
    )
    assert not bad.passed
    assert any("over_bedside_not_looking_down" in r for r in bad.reasons)

    # Valid bedside gaze: Shen tilted downward pitch=-32 deg looking directly at Lin Wei!
    good_faces = [
        DetectedFace(bbox=(200, 400, 450, 780), pitch=-32.0, yaw=52.0),
        DetectedFace(bbox=(680, 820, 880, 1060), pitch=12.0, yaw=20.0),
    ]
    good = evaluate_faces_eyeline(
        good_faces,
        frame_width=960,
        frame_height=1728,
        expected_char_count=2,
        framing="ms",
        two_shot_staging="over_bedside",
    )
    assert good.passed, f"Valid bedside gaze was wrongly rejected: {good.reasons}"


def test_eyeline_gate_rejects_unscripted_human_in_empty_shot_and_fullbody_in_ms() -> None:
    # Real Ep2 s2-09 failure: random doctor walks into empty corridor!
    invader = [DetectedFace(bbox=(100, 200, 350, 520), pitch=0.0, yaw=5.0)]
    empty_v = evaluate_faces_eyeline(
        invader,
        frame_width=480,
        frame_height=864,
        expected_char_count=0,
        framing="empty",
    )
    assert not empty_v.passed
    assert any("unscripted_human_in_empty_shot" in r for r in empty_v.reasons)

    # Real Ep2 s2-07 old failure: tiny side-by-side full-body figures crammed into non-OTS `ms` (fh=0.108 < 0.125)
    tiny_ms = [DetectedFace(bbox=(300, 200, 400, 386), pitch=-2.0, yaw=-25.0)]
    ms_v = evaluate_faces_eyeline(
        tiny_ms,
        frame_width=960,
        frame_height=1728,
        expected_char_count=2,
        hidden_face_count=0,
        framing="ms",
        two_shot_staging="diagonal_depth",
        has_dialogue=True,
    )
    assert not ms_v.passed
    assert any("framing_too_wide_for_ms" in r for r in ms_v.reasons)

    # Real Ep2 v8 OTS `ms` live-test calibration: midground partner at fh=0.085 passes cleanly (>= 0.075),
    # while absurdly tiny far-away OTS figure (fh=0.060 < 0.075) is still rejected!
    ots_ok = evaluate_faces_eyeline(
        [DetectedFace(bbox=(560, 520, 680, 667), pitch=-2.0, yaw=-37.0)],
        frame_width=960,
        frame_height=1728,
        expected_char_count=2,
        hidden_face_count=1,
        framing="ms",
        two_shot_staging="ots_left_to_right",
        has_dialogue=True,
    )
    assert ots_ok.passed, f"Natural OTS ms framing (0.085) should pass: {ots_ok.reasons}"
    ots_too_far = evaluate_faces_eyeline(
        [DetectedFace(bbox=(560, 520, 650, 624), pitch=-2.0, yaw=-37.0)],
        frame_width=960,
        frame_height=1728,
        expected_char_count=2,
        hidden_face_count=1,
        framing="ms",
        two_shot_staging="ots_left_to_right",
        has_dialogue=True,
    )
    assert not ots_too_far.passed
    assert any("framing_too_wide_for_ms" in r for r in ots_too_far.reasons)


def test_empty_shot_strips_people_lora_trigger_and_human_skin_clauses() -> None:
    cfg = load_config(L4_PROFILE)
    spec = HydraEpisodeSpec.model_validate(json.loads(EP2_SPEC.read_text(encoding="utf-8")))
    solved = solve_episode_timelines(spec, cfg.timeline)
    empty_shot = next(s for s in solved.shots if s.id == "s2-09")

    # 1. Stage 4 workflow MUST NOT load `h3-realism-people` LoRA when `is_empty_shot=True`!
    wf = build_h3_omniref_workflow(
        h3_plan=_dummy_plan(),
        h3_cfg=cfg.h3,
        clip_name="clip.safetensors",
        video_vae_name="vvae.safetensors",
        audio_vae_name="avae.safetensors",
        positive_prompt="empty corridor",
        negative_prompt="person",
        keyframe_remote="s2-09.png",
        character_remotes=[],
        ref_audio_remote=None,
        width=480,
        height=864,
        target_frames=90,
        fps=24,
        seed=42,
        filename_prefix="test/s2-09",
        is_empty_shot=True,
    )
    lora_nodes = [n for n in wf.values() if n.get("class_type") == "LoraLoaderModelOnly"]
    assert not lora_nodes, f"People LoRA leaked onto empty shot: {lora_nodes}"

    # 2. Prompt compiler MUST strip `r34l1sm` trigger + human skin words and add EMPTY_SHOT_NO_HUMAN_NEGATIVE_BAN!
    comp = compile_h3_omniref_prompt(
        empty_shot,
        solved.scenes[empty_shot.scene_id],
        [],
        realism_triggers=["r34l1sm"],
        cinematic_realism=True,
        strict_constant_focal_length=True,
    )
    assert "r34l1sm" not in comp.positive_prompt
    assert "human skin" not in comp.positive_prompt.lower()
    assert "organic head turns" not in comp.positive_prompt.lower()
    assert "闪烁" not in empty_shot.blocking_and_action
    assert "稳定常亮" in empty_shot.blocking_and_action
    assert EMPTY_SHOT_NO_HUMAN_NEGATIVE_BAN.strip(", ") in comp.negative_prompt


def test_stage3_h3_image_removes_30deg_poster_rule_and_hides_ots_foreground() -> None:
    spec = HydraEpisodeSpec.model_validate(json.loads(EP2_SPEC.read_text(encoding="utf-8")))
    s2_07 = next(s for s in spec.shots if s.id == "s2-07")
    s2_08 = next(s for s in spec.shots if s.id == "s2-08")

    # OTS foreground character is automatically marked hidden (rear shoulder, excluded from frontal ArcFace!)
    assert effective_hidden_face_ids(s2_07) == {"c_shenyichen"}
    assert effective_hidden_face_ids(s2_08) == {"c_nurse_zhou"}

    # Verify 180-degree corridor axis matches s2-01 (Nurse Zhou left, Shen right!)
    s2_01 = next(s for s in spec.shots if s.id == "s2-01")
    assert s2_01.character_ids == ["c_nurse_zhou", "c_shenyichen"]
    assert s2_08.character_ids == ["c_nurse_zhou", "c_shenyichen"]

    # Stage 3 keyframe prompt MUST NEVER contain the old toxic `faces ~30 degrees toward camera` / `NEVER flat 90-degree` rule!
    wf = build_h3_image_keyframe_workflow(
        shot=s2_01,
        scene=spec.scenes[s2_01.scene_id],
        plate_remote="plate.png",
        char_refs_remote=[
            (spec.characters["c_nurse_zhou"], "zhou.png", False),
            (spec.characters["c_shenyichen"], "shen.png", False),
        ],
        unet_name="u.safetensors",
        clip_name="c.safetensors",
        vae_name="v.safetensors",
        width=960,
        height=1728,
        steps=6,
        seed=1,
        filename_prefix="test/s2-01",
    )
    prompt = wf["5"]["inputs"]["prompt"]
    assert "30 degrees toward camera" not in prompt
    assert "NEVER flat 90-degree side profile" not in prompt
    assert "75-88 degrees" in prompt
