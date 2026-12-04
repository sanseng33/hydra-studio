"""Programmatic ComfyUI workflow builder for Stage 2 MiniMax H3 Audio T8 Speech synthesis."""

from __future__ import annotations

import json
from typing import Any

from ..compiler.timeline import estimate_utterance_sec
from ..schema.assets import VoiceSpec
from ..schema.episode import DialogueTurn


def build_t8_shot_speech_workflow(
    *,
    shot_id: str,
    turns_with_voices: list[tuple[DialogueTurn, VoiceSpec]],
    unet_name: str,
    clip_name: str,
    video_vae_name: str,
    audio_vae_name: str,
    seed: int,
    steps: int = 20,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    emotion_intensity: float = 0.6,
    render_min_sec: float = 5.2,
    render_max_sec: float = 15.0,
) -> tuple[dict[str, Any], dict[int, str]]:
    """Build one shared-loader ComfyUI T8 speech workflow for all dialogue turns in a shot.

    Returns `(workflow_json, {turn.index: save_audio_node_id})`.
    """
    if not turns_with_voices:
        raise ValueError(f"Shot {shot_id} has no turns to synthesize")

    wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae_name}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae_name}},
    }

    voice_nodes: dict[str, str] = {}
    save_nodes_by_turn: dict[int, str] = {}

    for pos, (turn, voice) in enumerate(turns_with_voices):
        v_key = json.dumps(voice.model_dump(), sort_keys=True, ensure_ascii=False)
        if v_key not in voice_nodes:
            vid = f"v{len(voice_nodes)}"
            if voice.library:
                wf[vid] = {
                    "class_type": "MiniMaxH3VoiceLibraryLoadT8",
                    "inputs": {"library_name": voice.library},
                }
            else:
                wf[vid] = {
                    "class_type": "MiniMaxH3VoiceProfileT8",
                    "inputs": {
                        "voice_mode": "described_voice",
                        "speaker_id": voice.speaker_tag or turn.speaker_id,
                        "voice_description": voice.description or "自然清晰青年人声",
                        "language": voice.language,
                        "rights_confirmed": False,
                        "reference_start_seconds": 0.0,
                        "reference_duration_seconds": 0.0,
                        "highpass_60hz": True,
                        "peak_limit_minus_3_dbfs": True,
                    },
                }
            voice_nodes[v_key] = vid

        v_node = voice_nodes[v_key]
        est_sec = estimate_utterance_sec(turn.text) + 1.5
        render_sec = round(min(max(est_sec, render_min_sec), render_max_sec), 2)

        plan_id = f"plan_{pos}"
        studio_id = f"studio_{pos}"
        save_id = f"save_{pos}"

        wf[plan_id] = {
            "class_type": "MiniMaxH3SpeechPlanT8",
            "inputs": {
                "voice_profile": [v_node, 0],
                "text": turn.text,
                "language": voice.language,
                "acting_direction": "",
                "emotion": turn.emotion,
                "emotion_intensity": float(emotion_intensity),
                "space": "close",
                "chunking": "single_segment",
                "target_units": 18,
                "max_units": 40,
            },
        }
        wf[studio_id] = {
            "class_type": "MiniMaxH3SpeechStudioT8",
            "inputs": {
                "model": ["1", 0],
                "clip": ["2", 0],
                "video_vae": ["3", 0],
                "audio_vae": ["4", 0],
                "voice_profile": [v_node, 0],
                "speech_plan": [plan_id, 0],
                "segment_index": 0,
                "seed": int((seed + turn.index) % (2**31)),
                "render_seconds": render_sec,
                "resolution": 32,
                "steps": int(steps),
                "sampler_name": "res_multistep",
                "scheduler": "simple",
                "shift_video": float(shift_video),
                "shift_audio": float(shift_audio),
                "trim_mode": "conservative_energy",
                "verify_mode": "off",
                "asr_model_directory": "",
                "asr_language": voice.language,
                "min_similarity": 0.85,
                "unload_asr_after_verify": True,
                "speaker_check_mode": "off",
                "speaker_model_directory": "",
                "min_speaker_similarity": 0.86,
                "unload_speaker_after_verify": True,
                "peak_limit_dbfs": -1.0,
                "release_policy": "keep_loaded",
            },
        }
        prefix = f"hydra_tts/{shot_id}_t{turn.index}_s{seed}"
        wf[save_id] = {
            "class_type": "SaveAudio",
            "inputs": {"audio": [studio_id, 0], "filename_prefix": prefix},
        }
        save_nodes_by_turn[turn.index] = save_id

    return wf, save_nodes_by_turn
