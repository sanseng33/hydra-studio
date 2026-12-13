"""Regression & contract tests for Hydra v6 Cinema Acting, IndexTTS-2, and NLE J/L-cut Montage."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from hydra_drama.comfy.preflight import ResolvedH3SamplingPlan
from hydra_drama.compiler.audio_track import read_wav_float32, write_wav_pcm16
from hydra_drama.compiler.h3_prompt import compile_h3_omniref_prompt
from hydra_drama.compiler.timeline import solve_episode_timelines
from hydra_drama.config import HydraConfig, load_config
from hydra_drama.schema.episode import DialogueTurn, HydraEpisodeSpec
from hydra_drama.stages.s2_speech import (
    EMO_CATEGORY_VECTORS,
    _synthesize_dramatic_http_take,
    compile_dramatic_acting_direction,
    resolve_emo_vector,
    scale_indextts2_emo_vector,
)
from hydra_drama.stages.s6_master import (
    build_episode_master_wav,
    export_episode_srt,
    resolve_episode_edit_plan,
)
from hydra_drama.workflows.h3_omniref import build_h3_omniref_workflow

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_PROFILE = REPO_ROOT / "configs" / "profiles" / "colab_a100_v6_cinema.yaml"
V6_PILOT_SPEC = REPO_ROOT / "projects" / "dream_shatter" / "ep1_v6_pilot.json"


def _dummy_h3_plan() -> ResolvedH3SamplingPlan:
    return ResolvedH3SamplingPlan(
        mode="base_20step_safe_fallback",
        unet_name="minimax_h3_ref2va_int8_convrot.safetensors",
        turbo_lora_name=None,
        steps=20,
        shift_video=12.0,
        shift_audio=3.0,
        nag_backend="core_nag_patcher",
    )


def test_v6_profile_enforces_exact_9_16_aspect_ratio_and_cinema_defaults() -> None:
    cfg = load_config(V6_PROFILE)
    r_kf = cfg.keyframe.h3_image_width / cfg.keyframe.h3_image_height
    r_p1 = (cfg.h3.render_width or 0) / (cfg.h3.render_height or 1)
    r_p2 = cfg.h3.latent_upscale.width / cfg.h3.latent_upscale.height

    assert math.isclose(r_kf, 9 / 16, rel_tol=1e-6)
    assert math.isclose(r_p1, 9 / 16, rel_tol=1e-6)
    assert math.isclose(r_p2, 9 / 16, rel_tol=1e-6)
    for dim in (
        cfg.keyframe.h3_image_width,
        cfg.keyframe.h3_image_height,
        cfg.h3.render_width,
        cfg.h3.render_height,
        cfg.h3.latent_upscale.width,
        cfg.h3.latent_upscale.height,
    ):
        assert dim is not None and dim % 32 == 0

    assert cfg.h3.visual_guide_mode == "none"
    assert cfg.h3.lock_tail_frame_scale is False
    assert cfg.speech.preserve_natural_pauses is True
    assert cfg.speech.calibrate_speaking_rate is False
    assert cfg.master.enable_jl_cuts is True
    assert cfg.master.auto_trim_dead_tails is True


def test_v6_visual_guide_none_uses_audio_only_addguide_and_no_visual_clamps() -> None:
    cfg = load_config(V6_PROFILE)
    wf = build_h3_omniref_workflow(
        h3_plan=_dummy_h3_plan(),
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
        target_frames=90,
        fps=24,
        seed=42,
        filename_prefix="test/p1-01",
        tail_keyframe_remote="should_be_ignored_tail.png",
    )

    # Pass 1 & Pass 2 AddGuide MUST lock audio ONLY — zero visual image/vae pin and zero frame -1 clamp!
    assert "118" in wf and wf["118"]["class_type"] == "MiniMaxH3AddGuide"
    assert "image" not in wf["118"]["inputs"]
    assert "vae" not in wf["118"]["inputs"]
    assert wf["118"]["inputs"]["audio"] == ["115", 0]
    assert wf["118"]["inputs"]["audio_vae"] == ["107", 0]
    assert "119" not in wf

    assert "144" in wf and wf["144"]["class_type"] == "MiniMaxH3AddGuide"
    assert "image" not in wf["144"]["inputs"]
    assert "vae" not in wf["144"]["inputs"]
    assert wf["144"]["inputs"]["audio"] == ["115", 0]
    assert "144t" not in wf

    # Silent / VO shot with visual_guide_mode="none" omits MiniMaxH3AddGuide completely
    wf_silent = build_h3_omniref_workflow(
        h3_plan=_dummy_h3_plan(),
        h3_cfg=cfg.h3,
        clip_name="clip.safetensors",
        video_vae_name="vvae.safetensors",
        audio_vae_name="avae.safetensors",
        positive_prompt="test silent",
        negative_prompt="test negative",
        keyframe_remote="kf.png",
        character_remotes=[],
        ref_audio_remote=None,
        width=576,
        height=1024,
        target_frames=90,
        fps=24,
        seed=42,
        filename_prefix="test/silent",
    )
    assert "118" not in wf_silent
    assert "144" not in wf_silent
    assert wf_silent["122"]["inputs"]["positive"] == ["120", 0]
    assert wf_silent["145"]["inputs"]["positive"] == ["143", 0]


def test_indextts2_emo_vector_and_preserve_natural_pauses_skip_dsp_flattening(tmp_path: Path) -> None:
    # Build a synthetic dramatic WAV with a genuine 320ms emotional breath pause in the middle
    sr = 32000
    t1 = np.linspace(0, 0.8, round(0.8 * sr), dtype=np.float32)
    t2 = np.linspace(0, 0.9, round(0.9 * sr), dtype=np.float32)
    seg1 = 0.25 * np.sin(2 * np.pi * 240.0 * t1)
    breath_gap = np.zeros(round(0.32 * sr), dtype=np.float32)
    seg2 = 0.25 * np.sin(2 * np.pi * 280.0 * t2)
    mono = np.concatenate([seg1, breath_gap, seg2])
    stereo = np.stack([mono, mono], axis=1)
    src_wav = tmp_path / "mock_indextts2_out.wav"
    write_wav_pcm16(src_wav, stereo, sr)
    raw_bytes = src_wav.read_bytes()

    captured_payload: dict[str, object] = {}

    def _fake_post(url: str, *, json: dict, timeout: float):
        captured_payload.update(json)
        m = MagicMock()
        m.content = raw_bytes
        m.headers = {"X-Acting-Mode": "indextts2_emo_vector"}
        m.raise_for_status = MagicMock()
        return m

    turn = DialogueTurn(
        index=0,
        speaker_id="c_longge",
        text="林总敬酒不吃，今天全家上高速，可得小心刹车。",
        emotion="阴冷威胁",
    )
    plan = compile_dramatic_acting_direction(turn, None, MagicMock(description=""))
    assert plan.emo_category == "cold_menace"
    assert list(plan.emo_vector) == list(resolve_emo_vector("cold_menace", emo_alpha=plan.emo_alpha))
    assert len(plan.emo_vector) == 8
    # Convex-hull safety: restrained dramatic dialogue MUST stay well below 0.78 (no shouting extrapolation!)
    assert 0.20 <= sum(plan.emo_vector) <= 0.48

    takes_dir = tmp_path / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)
    with patch("hydra_drama.stages.s2_speech.httpx.post", side_effect=_fake_post):
        out_wav, dur = _synthesize_dramatic_http_take(
            turn,
            None,
            MagicMock(description=""),
            "c_longge",
            takes_dir,
            "p1-02",
            api_url="http://127.0.0.1:18890",
            voicebank_dir=str(tmp_path / "voices"),
            emo_refs_dir=str(tmp_path / "emo_refs"),
            indextts_emo_mode="auto",
            sample_rate=sr,
            calibrate_speaking_rate=True,
            preserve_natural_pauses=True,
        )

    assert captured_payload["emo_vector"] == list(plan.emo_vector)
    assert captured_payload["emo_mode"] == "auto"
    # Full 0.8 + 0.32 + 0.9 = 2.02s duration MUST be preserved intact (neither 110ms pause-chopped nor atempo-squeezed!)
    assert 1.95 <= dur <= 2.08
    out_arr, out_sr = read_wav_float32(out_wav)
    assert out_sr == sr
    assert abs(len(out_arr) / out_sr - 2.02) < 0.08


def test_stage6_edl_trim_on_action_and_jl_cuts_preserve_zero_lipsync_drift(tmp_path: Path) -> None:
    cfg = load_config(V6_PROFILE)
    spec = HydraEpisodeSpec.model_validate(json.loads(V6_PILOT_SPEC.read_text(encoding="utf-8")))
    spec = solve_episode_timelines(spec, cfg.timeline)

    # Write distinct impulse WAVs per shot so we can verify exact sample-accurate J-cut & L-cut mixing
    sr = 32000
    for idx, shot in enumerate(spec.shots):
        assert shot.timeline is not None
        n_samp = round(shot.timeline.target_frames * sr / shot.timeline.fps)
        t = np.linspace(0, shot.timeline.grid_duration_sec, n_samp, endpoint=False, dtype=np.float32)
        tone = (0.20 * np.sin(2 * np.pi * (220.0 + idx * 110.0) * t)).astype(np.float32)
        wav_p = tmp_path / f"{shot.id}_grid.wav"
        write_wav_pcm16(wav_p, np.stack([tone, tone], axis=1), sr)
        shot.timeline.master_shot_wav_path = str(wav_p)

    edl, total_frames = resolve_episode_edit_plan(
        spec,
        auto_trim_dead_tails=cfg.master.auto_trim_dead_tails,
        default_trim_head_sec=cfg.master.default_trim_head_sec,
        default_post_speech_hold_sec=cfg.master.default_post_speech_hold_sec,
        enable_jl_cuts=cfg.master.enable_jl_cuts,
        default_j_cut_sec=cfg.master.default_j_cut_sec,
    )

    raw_sum = sum(s.timeline.target_frames for s in spec.shots if s.timeline)
    assert total_frames < raw_sum  # Dead heads/tails were actually trimmed!
    assert len(edl) == 4

    # Shot 0 (p1-01) has L-cut (`audio_trail_out_sec=0.35`): audio window extends PAST visual cut-out!
    d0 = edl[0]
    assert d0.src_aud_end_frame > d0.src_vis_end_frame
    assert d0.clip_origin_frame == d0.out_vis_start_frame - d0.src_vis_start_frame

    # Shot 2 (p1-03) has J-cut (`audio_lead_in_sec=0.25`): audio starts BEFORE visual cut-in, with 0ms lip-sync drift!
    d2 = edl[2]
    assert d2.src_aud_start_frame < d2.src_vis_start_frame
    assert d2.aud_shift_frames == 0  # On-screen dialogue keeps exact `clip_origin_frame` lip-sync!
    assert d2.clip_origin_frame + d2.src_vis_start_frame == d2.out_vis_start_frame

    master_wav, out_frames = build_episode_master_wav(
        spec,
        tmp_path / "master.wav",
        sample_rate=48000,
        auto_score_bgm=False,
        enable_sfx=False,
        edl=edl,
    )
    assert out_frames == total_frames
    assert master_wav.exists()
    m_arr, m_sr = read_wav_float32(master_wav)
    assert m_sr == 48000
    assert abs(len(m_arr) - round(total_frames * 48000 / 24)) <= 1

    srt_path = export_episode_srt(spec, tmp_path / "ep1_pilot.srt", edl=edl)
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "我林天成绝不会碰" in srt_text
    assert "可得小心刹车" in srt_text
    assert "公司是不是出什么急事了" in srt_text
    assert "咱们全家人出发" in srt_text


def test_v6_pilot_spec_prompts_respect_motivated_camera_and_physical_eyelines() -> None:
    cfg = load_config(V6_PROFILE)
    spec = HydraEpisodeSpec.model_validate(json.loads(V6_PILOT_SPEC.read_text(encoding="utf-8")))
    spec = solve_episode_timelines(spec, cfg.timeline)

    for shot in spec.shots:
        chars = [spec.characters[cid] for cid in shot.character_ids]
        compiled = compile_h3_omniref_prompt(
            shot,
            spec.scenes[shot.scene_id],
            chars,
            cinematic_realism=cfg.h3.cinematic_realism_prompt,
        )
        # Shot 1 & 2 have motivated slow push-in (`极缓推近`) -> MUST NOT contradict with hardcoded `机位画幅固定不推近`
        if "推近" in shot.camera_move:
            assert "机位画幅固定不推近" not in compiled.positive_prompt
        # Every shot MUST enforce natural follow-through instead of snapping off-axis into empty void
        assert "不突然僵硬" in compiled.positive_prompt
        assert compiled.attach_ref_audio is True


def test_indextts2_all_emotion_vectors_stay_inside_convex_hull_no_shouting() -> None:
    # Verify EVERY emotion category keeps `sum(emo_vector) <= 0.78` so `(1 - sum(w)) > 0` in IndexTTS-2!
    for cat in EMO_CATEGORY_VECTORS:
        v = resolve_emo_vector(cat, emo_alpha=0.80)
        assert sum(v) <= 0.78 + 1e-4, f"{cat} exceeded convex hull: sum={sum(v)}"

    # Extreme overflow input must be clamped cleanly <= 0.78
    clamped = scale_indextts2_emo_vector([0.0, 0.9, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0], emo_alpha=1.0)
    assert sum(clamped) <= 0.78 + 1e-4

    # Normal domestic worried question (`爸，公司是不是出什么急事了？`) must route to restrained `worried_ask`
    q_turn = DialogueTurn(index=0, speaker_id="c_linwei", text="爸，公司是不是出什么急事了？", emotion="焦灼关切")
    q_plan = compile_dramatic_acting_direction(q_turn, None, MagicMock(description=""))
    assert q_plan.emo_category == "worried_ask"
    assert sum(q_plan.emo_vector) <= 0.45


def test_default_legacy_config_still_compatible() -> None:
    cfg = HydraConfig()
    assert cfg.h3.visual_guide_mode == "opening_only"
    assert cfg.speech.preserve_natural_pauses is False
    assert cfg.master.enable_jl_cuts is False
