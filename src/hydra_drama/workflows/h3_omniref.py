"""Programmatic Multi-Slot `FastH3-OmniRef` / `Ref2VA` + `SigmaShift(12,3)` + `NAGuidance` Builder.

Replaces hand-edited `ref2va_i2va_audio_api.json` with a deterministic graph compiler that:
1. Wires `MiniMaxH3SigmaShift(shift_video=12.0, shift_audio=3.0)` on EVERY render;
2. Applies `LoraLoaderModelOnly` automatically when `h3_plan.mode == "base_with_turbo_lora_8step"`;
3. Injects real negative prompt suppression at CFG=1.0 via `NAGuidance` + `CFGGuider` (or `NAGCFGGuider`);
4. Separates `<Picture 1>` (verified 9:16 shot keyframe, NO `MiniMaxH3AddGuide` freeze!) from
   `<Picture 2..3>` (high-res character closeup anchors) so identity cards are NEVER overwritten;
5. Detaches `LoadAudio` and `VAEDecodeAudio` cleanly on `offscreen_vo` & `ambient_silent` shots.
"""

from __future__ import annotations

from typing import Any

from ..comfy.preflight import ResolvedH3SamplingPlan
from ..config import H3EngineConfig


def build_h3_omniref_workflow(
    *,
    h3_plan: ResolvedH3SamplingPlan,
    h3_cfg: H3EngineConfig,
    clip_name: str,
    video_vae_name: str,
    audio_vae_name: str,
    positive_prompt: str,
    negative_prompt: str,
    keyframe_remote: str,
    character_remotes: list[str],
    ref_audio_remote: str | None,
    width: int,
    height: int,
    target_frames: int,
    fps: int,
    seed: int,
    filename_prefix: str,
    nag_scale_override: float | None = None,
) -> dict[str, Any]:
    """Construct complete ComfyUI API graph for a single joint audio-video H3 shot."""
    if (target_frames - 5) % 17 != 0:
        raise ValueError(f"target_frames={target_frames} must lie on MiniMax H3 17k+5 grid")

    graph: dict[str, Any] = {
        "100": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": h3_plan.unet_name, "weight_dtype": "default"},
        },
        "105": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "106": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae_name}},
        "107": {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae_name}},
    }

    model_tail = "100"

    # Optional 8-step Turbo LoRA when running base UNet at 8 steps
    if h3_plan.turbo_lora_name:
        graph["101"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": [model_tail, 0],
                "lora_name": h3_plan.turbo_lora_name,
                "strength_model": 1.0,
            },
        }
        model_tail = "101"

    # Mandatory video/audio sigma flow shift (fixes un-shifted 8-step yellow flash & audio drift)
    graph["102"] = {
        "class_type": "MiniMaxH3SigmaShift",
        "inputs": {
            "model": [model_tail, 0],
            "shift_video": float(h3_plan.shift_video),
            "shift_audio": float(h3_plan.shift_audio),
        },
    }
    model_tail = "102"

    # Optional LowVRAM chunked attention (0 = skipped on high-VRAM GPUs for maximum throughput)
    if h3_cfg.low_vram_head_chunks > 0:
        graph["103"] = {
            "class_type": "MiniMaxLowVRAMAttention",
            "inputs": {"model": [model_tail, 0], "head_chunks": int(h3_cfg.low_vram_head_chunks)},
        }
        model_tail = "103"

    eff_nag_scale = float(nag_scale_override if nag_scale_override is not None else h3_cfg.nag.scale)

    # Core ComfyUI NAGuidance model patcher (steers CFG=1 attention away from negative prompt)
    if h3_cfg.nag.enabled and h3_plan.nag_backend == "core_nag_patcher":
        graph["104"] = {
            "class_type": "NAGuidance",
            "inputs": {
                "model": [model_tail, 0],
                "nag_scale": eff_nag_scale,
                "nag_alpha": float(h3_cfg.nag.alpha),
                "nag_tau": float(h3_cfg.nag.tau),
            },
        }
        model_tail = "104"

    # Multi-slot reference images:
    # Slot 0 (<Picture 1>) = verified 9:16 opening keyframe
    # Slot 1 (<Picture 2>) = Character A closeup_front
    # Slot 2 (<Picture 3>) = Character B closeup_front
    graph["110"] = {"class_type": "LoadImage", "inputs": {"image": keyframe_remote}}
    ref_inputs: dict[str, Any] = {
        "clip": ["105", 0],
        "vae": ["106", 0],
        "audio_vae": ["107", 0],
        "prompt": positive_prompt,
        "width": int(width),
        "height": int(height),
        "length": int(target_frames),
        "ref_image_size": "match",
        "ref_images.ref_image_0": ["110", 0],
    }

    for idx, char_remote in enumerate(character_remotes[:2], start=1):
        img_node_id = f"11{idx}"
        graph[img_node_id] = {"class_type": "LoadImage", "inputs": {"image": char_remote}}
        ref_inputs[f"ref_images.ref_image_{idx}"] = [img_node_id, 0]

    if ref_audio_remote is not None:
        graph["115"] = {"class_type": "LoadAudio", "inputs": {"audio": ref_audio_remote}}
        ref_inputs["ref_audios.ref_audio_0"] = ["115", 0]

    graph["120"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": ref_inputs}

    # Explicit negative conditioning (SPARK_FX_BAN + SUBTITLE_UI_BAN + IDENTITY_DRIFT_BAN)
    graph["121"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"clip": ["105", 0], "text": negative_prompt},
    }

    # Guider selection (never drops negative_prompt into a black hole!)
    if h3_cfg.nag.enabled and h3_plan.nag_backend == "custom_nag_guider":
        graph["122"] = {
            "class_type": "NAGCFGGuider",
            "inputs": {
                "model": [model_tail, 0],
                "positive": ["120", 0],
                "negative": ["121", 0],
                "cfg": float(h3_cfg.cfg),
                "nag_scale": eff_nag_scale,
                "nag_tau": float(h3_cfg.nag.tau),
                "nag_alpha": float(h3_cfg.nag.alpha),
            },
        }
    else:
        graph["122"] = {
            "class_type": "CFGGuider",
            "inputs": {
                "model": [model_tail, 0],
                "positive": ["120", 0],
                "negative": ["121", 0],
                "cfg": float(h3_cfg.cfg),
            },
        }

    graph["123"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    graph["124"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": h3_cfg.sampler_name}}
    graph["125"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": [model_tail, 0],
            "scheduler": h3_cfg.scheduler,
            "steps": int(h3_plan.steps),
            "denoise": 1.0,
        },
    }
    graph["126"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["123", 0],
            "guider": ["122", 0],
            "sampler": ["124", 0],
            "sigmas": ["125", 0],
            "latent_image": ["120", 1],
        },
    }
    graph["127"] = {"class_type": "VAEDecode", "inputs": {"samples": ["126", 0], "vae": ["106", 0]}}

    create_video_inputs: dict[str, Any] = {
        "images": ["127", 0],
        "fps": float(fps),
        "bit_depth": "auto",
        "color_space": "sRGB",
    }
    if ref_audio_remote is not None:
        graph["128"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["126", 0], "vae": ["107", 0]},
        }
        create_video_inputs["audio"] = ["128", 0]

    graph["129"] = {"class_type": "CreateVideo", "inputs": create_video_inputs}
    graph["130"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["129", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
            "codec": "auto",
        },
    }
    return graph
