from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from hydra_drama.comfy.client import ComfyHttpClient
from hydra_drama.comfy.preflight import inspect_comfy_environment
from hydra_drama.compiler.audio_track import read_wav_float32, write_wav_pcm16
from hydra_drama.compiler.music_director import plan_episode_music_and_sfx
from hydra_drama.compiler.soundbank import (
    resolve_cue_audio,
    resolve_sfx_audio,
    seed_default_soundbank,
)
from hydra_drama.config import ComfyConfig, H3EngineConfig
from hydra_drama.schema.assets import CharacterSpec, SceneSpec
from hydra_drama.schema.episode import DialogueTurn, HydraEpisodeSpec, ResolvedTimeline, ShotSpec
from hydra_drama.stages.s6_master import build_episode_master_wav
from hydra_drama.workflows.acestep_bgm import build_acestep_bgm_workflow


def _sample_mini_episode(tmp_path: Path) -> HydraEpisodeSpec:
    # Create synthetic speech WAV for shot 1 & shot 2; shot 3 is silent wreck
    sr = 32000
    t = np.linspace(0.0, 1.8, round(sr * 1.8), endpoint=False)
    speech = (0.35 * np.sin(2.0 * np.pi * 260.0 * t))[:, None].astype(np.float32)

    s1_wav = np.zeros((round(56 * sr / 24.0), 2), dtype=np.float32)
    s1_wav[round(0.3 * sr) : round(0.3 * sr) + len(speech)] = speech
    s1_path = write_wav_pcm16(tmp_path / "s1_grid.wav", s1_wav, sr)

    s2_wav = np.zeros((round(56 * sr / 24.0), 2), dtype=np.float32)
    s2_wav[round(0.2 * sr) : round(1.1 * sr)] = speech[: round(0.9 * sr)]
    s2_path = write_wav_pcm16(tmp_path / "s2_grid.wav", s2_wav, sr)

    return HydraEpisodeSpec(
        project_id="bgm_test",
        title="配乐双模单测",
        episode=1,
        characters={
            "c1": CharacterSpec(
                id="c1",
                display_name="林薇",
                face_hair_anchor="20岁青年女性",
                upper_garment_anchor="纯棉开衫",
            )
        },
        scenes={
            "sc_icu": SceneSpec(id="sc_icu", label="重症病房", environment_anchor="夜间重症监护病房"),
            "sc_suv_cabin": SceneSpec(id="sc_suv_cabin", label="SUV车厢", environment_anchor="SUV车厢后座"),
            "sc_wreck": SceneSpec(id="sc_wreck", label="高速事故路面", environment_anchor="暮色柏油路面"),
        },
        shots=[
            ShotSpec(
                id="s1-01",
                shot_no=1,
                scene_id="sc_icu",
                framing="mcu",
                character_ids=["c1"],
                blocking_and_action="林薇静静躺在重症病枕上落泪",
                emotion="凄楚绝望",
                seed=101,
                dialogue_turns=[
                    DialogueTurn(
                        index=0,
                        speaker_id="c1",
                        text="如果那天没有出门该多好。",
                        delivery="inner_monologue",
                        resolved_start_sec=0.3,
                        resolved_end_sec=2.1,
                    )
                ],
                timeline=ResolvedTimeline(
                    fps=24,
                    raw_required_sec=2.3,
                    target_frames=56,
                    grid_duration_sec=round(56 / 24.0, 6),
                    timing_source="measured_t8_takes",
                    master_shot_wav_path=str(s1_path),
                ),
            ),
            ShotSpec(
                id="s1-02",
                shot_no=2,
                scene_id="sc_suv_cabin",
                framing="ms",
                character_ids=["c1"],
                blocking_and_action="林薇惊恐睁大双眼本能扑身护向身侧撕心哭喊",
                emotion="撕心惊恐",
                seed=102,
                dialogue_turns=[
                    DialogueTurn(
                        index=0,
                        speaker_id="c1",
                        text="爸！小宇！",
                        delivery="onscreen",
                        resolved_start_sec=0.2,
                        resolved_end_sec=1.1,
                    )
                ],
                timeline=ResolvedTimeline(
                    fps=24,
                    raw_required_sec=2.3,
                    target_frames=56,
                    grid_duration_sec=round(56 / 24.0, 6),
                    timing_source="measured_t8_takes",
                    master_shot_wav_path=str(s2_path),
                ),
            ),
            ShotSpec(
                id="s1-03",
                shot_no=3,
                scene_id="sc_wreck",
                framing="empty",
                character_ids=[],
                blocking_and_action="碎玻璃散落路面，寒风吹拂，远处警示光斑闪烁",
                emotion="死寂凄凉",
                seed=103,
                timeline=ResolvedTimeline(
                    fps=24,
                    raw_required_sec=2.3,
                    target_frames=56,
                    grid_duration_sec=round(56 / 24.0, 6),
                    timing_source="measured_t8_takes",
                    master_shot_wav_path=None,
                ),
            ),
        ],
    )


def test_music_director_plans_multi_act_cues_hard_cut_and_sfx(tmp_path: Path) -> None:
    spec = _sample_mini_episode(tmp_path)
    scored = plan_episode_music_and_sfx(spec)

    assert [c.mood for c in scored.music_cues] == [
        "tragic_piano",
        "crisis_thriller",
        "silent_tension",
    ]
    # Crisis thriller transitioning into post-crash silent_tension triggers dramatic hard_cut_out!
    assert scored.music_cues[1].hard_cut_out is True
    assert scored.shots[0].sfx_cues == ["icu_monitor"]
    assert scored.shots[1].sfx_cues == ["crash_impact"]
    assert scored.shots[2].sfx_cues == ["wind_siren"]


def test_acestep_workflow_and_dual_mode_fallback_priority(tmp_path: Path) -> None:
    wf = build_acestep_bgm_workflow(
        ckpt_name="ace_step_v1_3.5b.safetensors",
        prompt="cinematic solo piano, 68 BPM, D minor",
        seconds=12.5,
        seed=2026,
    )
    assert wf["1"]["class_type"] == "CheckpointLoaderSimple"
    assert wf["3"]["class_type"] == "TextEncodeAceStepAudio"
    assert wf["3"]["inputs"]["lyrics_strength"] == 0.0
    assert wf["5"]["class_type"] == "EmptyAceStepLatentAudio"
    assert wf["5"]["inputs"]["seconds"] == 12.5

    spec = plan_episode_music_and_sfx(_sample_mini_episode(tmp_path))
    cue = spec.music_cues[0]

    # 1. Seed local soundbank -> Priority 1 picks `soundbank:default_tragic_piano.wav`
    sb_dir = tmp_path / "soundbank"
    seeded = seed_default_soundbank(sb_dir, sample_rate=48000)
    assert seeded["bgm/tragic_piano"].exists()
    pcm_sb, src_sb = resolve_cue_audio(cue, 4.0, soundbank_dir=sb_dir, bgm_backend="hybrid")
    assert src_sb == "soundbank:default_tragic_piano.wav"
    assert pcm_sb.shape[1] == 2

    # 2. Empty soundbank + connected ComfyUI host with ACE-Step -> Priority 2 runs ACE-Step workflow!
    empty_sb = tmp_path / "empty_sb"
    ace_wav = tmp_path / "ace_out.wav"
    t = np.linspace(0.0, 5.0, 48000 * 5, endpoint=False)
    write_wav_pcm16(ace_wav, (0.3 * np.sin(2.0 * np.pi * 220.0 * t))[:, None].astype(np.float32), 48000)
    ace_bytes = ace_wav.read_bytes()

    obj_info: dict[str, Any] = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["ace_step_v1_3.5b.safetensors"]]}}},
        "UNETLoader": {
            "input": {
                "required": {
                    "unet_name": [["fasth3_omniref_8step_pruned_int8_convrot.safetensors", "qwen_image_edit_2511_bf16.safetensors"]]
                }
            }
        },
        "CLIPLoader": {
            "input": {"required": {"clip_name": [["qwen3vl_32b_minimax_h3_bf16.safetensors", "qwen_2.5_vl_7b_bf16.safetensors"]]}}
        },
        "VAELoader": {
            "input": {
                "required": {
                    "vae_name": [["minimax_h3_video_vae_bf16.safetensors", "minimax_h3_audio_vae_fp32.safetensors", "qwen_image_vae.safetensors"]]
                }
            }
        },
        "ModelSamplingSD3": {},
        "TextEncodeAceStepAudio": {},
        "ConditioningZeroOut": {},
        "EmptyAceStepLatentAudio": {},
        "KSampler": {},
        "VAEDecodeAudio": {},
        "SaveAudio": {},
        "TextEncodeQwenImageEditPlus": {},
        "EmptySD3LatentImage": {},
        "MiniMaxH3ReferenceToVideo": {},
        "MiniMaxH3AddGuide": {},
        "MiniMaxH3SigmaShift": {},
        "LoadImage": {},
        "LoadAudio": {},
        "SamplerCustomAdvanced": {},
        "VAEDecode": {},
        "CreateVideo": {},
        "SaveVideo": {},
    }
    preflight = inspect_comfy_environment(
        comfy_url="http://127.0.0.1:8188",
        system_stats={"devices": []},
        object_info=obj_info,
        h3_cfg=H3EngineConfig(),
    )
    assert preflight.has_acestep is True

    queued = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal queued
        if req.url.path == "/prompt":
            queued += 1
            body = json.loads(req.content.decode("utf-8"))
            assert body["prompt"]["3"]["class_type"] == "TextEncodeAceStepAudio"
            return httpx.Response(200, json={"prompt_id": "ace_1"})
        if req.url.path == "/history/ace_1":
            return httpx.Response(
                200,
                json={
                    "ace_1": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {"8": {"audio": [{"filename": "ace.wav", "subfolder": "", "type": "output"}]}},
                    }
                },
            )
        if req.url.path == "/view":
            return httpx.Response(200, content=ace_bytes)
        return httpx.Response(404)

    cache_dir = tmp_path / "bgm_cache"
    with ComfyHttpClient(ComfyConfig(), transport=httpx.MockTransport(handler)) as client:
        pcm_ace, src_ace = resolve_cue_audio(
            cue,
            4.0,
            soundbank_dir=empty_sb,
            bgm_backend="hybrid",
            client=client,
            preflight=preflight,
            cache_dir=cache_dir,
        )
        assert src_ace == "acestep:ace_step_v1_3.5b.safetensors"
        assert len(pcm_ace) == 48000 * 5
        assert queued == 1

        # Second call hits local deterministic WAV cache without re-running GPU
        _pcm_cached, src_cached = resolve_cue_audio(
            cue,
            4.0,
            soundbank_dir=empty_sb,
            bgm_backend="hybrid",
            client=client,
            preflight=preflight,
            cache_dir=cache_dir,
        )
        assert src_cached.startswith("acestep_cache:")
        assert queued == 1


def test_stage6_audibility_and_sfx_onset_alignment(tmp_path: Path) -> None:
    spec = _sample_mini_episode(tmp_path)
    # Verify crash_impact triggers AFTER dialogue ends at 1.1s in shot 2
    crash_canvas, _ = resolve_sfx_audio("crash_impact", 2.333, shot=spec.shots[1], sample_rate=48000)
    pre_scream_peak = float(np.abs(crash_canvas[: round(1.15 * 48000)]).max())
    post_scream_peak = float(np.abs(crash_canvas[round(1.18 * 48000) :]).max())
    assert pre_scream_peak == 0.0
    assert post_scream_peak > 0.25

    # Build full scored master WAV and verify silent shot 3 has clearly audible score+SFX (> -26 dBFS RMS!)
    out_wav, total_frames = build_episode_master_wav(
        spec,
        tmp_path / "master_scored.wav",
        sample_rate=48000,
        auto_score_bgm=True,
        enable_sfx=True,
    )
    assert total_frames == 168
    master_pcm, sr = read_wav_float32(out_wav)
    assert sr == 48000
    assert len(master_pcm) == 168 * 2000

    # Shot 3 (no dialogue at all) must carry clearly audible BGM + wind_siren (> -26 dBFS, NOT -43 dBFS!)
    s3_slice = master_pcm[112 * 2000 :]
    s3_rms_db = 20.0 * float(np.log10(np.sqrt(np.mean(s3_slice**2)) + 1e-9))
    assert s3_rms_db > -26.0
