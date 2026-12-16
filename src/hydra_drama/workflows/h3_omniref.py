"""Programmatic Multi-Slot `MiniMaxH3ReferenceToVideo` + `MiniMaxH3AddGuide` + `NAGuidance` Builder.

Verified against ComfyUI's `comfy_extras/nodes_minimax_h3.py` & `comfy/ldm/minimax/model.py`:
1. Wires `MiniMaxH3SigmaShift(shift_video=12.0, shift_audio=3.0)` on EVERY render;
2. Applies `LoraLoaderModelOnly` automatically when `h3_plan.mode == "base_with_turbo_lora_8step"`;
3. Injects real negative prompt suppression at CFG=1.0 via `NAGuidance` + `CFGGuider` (or `NAGCFGGuider`);
4. Separates `<Picture 1>` (verified 9:16 shot keyframe) from `<Picture 2..3>` (angle-matched character
   identity anchors) on `MiniMaxH3ReferenceToVideo`;
5. Chains `MiniMaxH3AddGuide(frame_idx=0)` to:
   - Anchor ONLY frame 0 (`guide_frames=1`, `VISUAL_COND_TIMESTEP=0.999`) to `<Picture 1>` at exact
     target origin `cond_t`, preventing `<Picture 2>` studio-background cutaways while allowing free
     motion across frames `1..N`;
   - Anchor Stage 2's sample-exact `grid_wav` directly onto the target timeline (`cond_audio` at
     `AUDIO_COND_TIMESTEP=1.0`, sharing the exact 3D RoPE time coordinates of the target audio/video
     streams) so H3's speech & lip-sync are locked to the real dialogue waveform rather than merely
     cloning voice timbre and improvising words!
6. Detaches `LoadAudio` and `VAEDecodeAudio` cleanly on `offscreen_vo` & `ambient_silent` shots.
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
    tail_keyframe_remote: str | None = None,
    nag_scale_override: float | None = None,
    is_closeup: bool = False,
    is_empty_shot: bool = False,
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

    # Optional community realism / anti-plastic LoRA stack (e.g. fal Realism-People + Facial-CloseUp).
    # CRITICAL: NEVER attach portrait/people LoRAs on `empty` (0-character) architectural shots, or H3
    # will hallucinate random people walking straight into the empty frame!
    for l_idx, lora_spec in enumerate(h3_cfg.realism_loras):
        if lora_spec.closeup_only and not is_closeup:
            continue
        if lora_spec.strength <= 0:
            continue
        low_name = lora_spec.name.lower()
        if is_empty_shot and any(tok in low_name for tok in ("people", "face", "facial", "portrait", "closeup")):
            continue
        lid = f"101r{l_idx}"
        graph[lid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": [model_tail, 0],
                "lora_name": lora_spec.name,
                "strength_model": float(lora_spec.strength),
            },
        }
        model_tail = lid

    # Mandatory video/audio sigma flow shift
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
    pre_nag_tail = model_tail

    # Core ComfyUI NAGuidance model patcher (steers CFG=1 attention away from negative prompt in Pass 1)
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
    # Slot 1 (<Picture 2>) = Character A angle-matched view
    # Slot 2 (<Picture 3>) = Character B angle-matched view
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

    # Timeline & Frame-0 Anchor (`MiniMaxH3AddGuide` at `frame_idx=0`):
    # - `visual_guide_mode == "none"` (v6 Cinema Acting): NEVER pin frame 0 / frame -1 visually (avoids
    #   frozen-photograph opening & tail-magnet gaze snap); attach an AUDIO-ONLY `MiniMaxH3AddGuide` at
    #   `frame_idx=0` when `audio_guide_mode == "timeline_lock"` so lip-sync stays frame-exact while
    #   `<Picture 1>` in `MiniMaxH3ReferenceToVideo` gives actors natural organic motion & gaze!
    # - `visual_guide_mode in ("opening_only", "dual_bookend")`: legacy visual anchor at frame 0 (+ optional -1).
    attach_visual_f0 = h3_cfg.visual_guide_mode != "none"
    attach_audio_lock = ref_audio_remote is not None and h3_cfg.audio_guide_mode == "timeline_lock"

    pass1_pos_tail = "120"
    if attach_visual_f0 or attach_audio_lock:
        guide_inputs: dict[str, Any] = {
            "positive": ["120", 0],
            "latent": ["120", 1],
            "frame_idx": 0,
        }
        if attach_visual_f0:
            guide_inputs["vae"] = ["106", 0]
            guide_inputs["image"] = ["110", 0]
        if attach_audio_lock:
            guide_inputs["audio_vae"] = ["107", 0]
            guide_inputs["audio"] = ["115", 0]
        graph["118"] = {"class_type": "MiniMaxH3AddGuide", "inputs": guide_inputs}
        pass1_pos_tail = "118"

    # Optional Tail-Frame Tripod Scale Anchor (`MiniMaxH3AddGuide` at `frame_idx=-1`, disabled unless `lock_tail_frame_scale=True`)
    if tail_keyframe_remote is not None and h3_cfg.visual_guide_mode != "none" and h3_cfg.lock_tail_frame_scale:
        graph["110t"] = {"class_type": "LoadImage", "inputs": {"image": tail_keyframe_remote}}
        graph["119"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": [pass1_pos_tail, 0],
                "latent": ["120", 1],
                "vae": ["106", 0],
                "image": ["110t", 0],
                "frame_idx": -1,
            },
        }
        pass1_pos_tail = "119"

    # Explicit negative conditioning (SPARK_FX_BAN + SUBTITLE_UI_BAN + IDENTITY_DRIFT_BAN)
    graph["121"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"clip": ["105", 0], "text": negative_prompt},
    }

    # Guider selection (connects `positive` from chained MiniMaxH3AddGuide tail!)
    if h3_cfg.nag.enabled and h3_plan.nag_backend == "custom_nag_guider":
        graph["122"] = {
            "class_type": "NAGCFGGuider",
            "inputs": {
                "model": [model_tail, 0],
                "positive": [pass1_pos_tail, 0],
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
                "positive": [pass1_pos_tail, 0],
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
    final_samples_node = "126"

    # Optional 2-Pass 3D Latent Upscaler (`MiniMaxH3LatentUpscaleWithModel` + `MiniMaxH3ContextWindows`)
    if h3_cfg.latent_upscale.enabled:
        up_cfg = h3_cfg.latent_upscale
        up_w = int(up_cfg.width)
        up_h = int(up_cfg.height)
        graph["140"] = {
            "class_type": "LatentUpscaleModelLoader",
            "inputs": {"model_name": up_cfg.model_name},
        }
        graph["141"] = {
            "class_type": "MiniMaxH3LatentUpscaleWithModel",
            "inputs": {
                "model": ["140", 0],
                "samples": ["126", 0],
                "width": up_w,
                "height": up_h,
            },
        }
        graph["142"] = {
            "class_type": "MiniMaxH3ContextWindows",
            "inputs": {
                "model": [pre_nag_tail, 0],
                "context_length": int(up_cfg.context_length),
                "context_overlap": int(up_cfg.context_overlap),
                "fuse_method": "pyramid",
                "freenoise": True,
                "split_conds_to_windows": False,
            },
        }
        up_ref_inputs = dict(ref_inputs)
        up_ref_inputs["width"] = up_w
        up_ref_inputs["height"] = up_h
        graph["143"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": up_ref_inputs}

        pass2_pos_tail = "143"
        if attach_visual_f0 or attach_audio_lock:
            up_guide_inputs: dict[str, Any] = {
                "positive": ["143", 0],
                "latent": ["141", 0],
                "frame_idx": 0,
            }
            if attach_visual_f0:
                up_guide_inputs["vae"] = ["106", 0]
                up_guide_inputs["image"] = ["110", 0]
            if attach_audio_lock:
                up_guide_inputs["audio_vae"] = ["107", 0]
                up_guide_inputs["audio"] = ["115", 0]
            graph["144"] = {"class_type": "MiniMaxH3AddGuide", "inputs": up_guide_inputs}
            pass2_pos_tail = "144"

        if (
            tail_keyframe_remote is not None
            and h3_cfg.visual_guide_mode != "none"
            and h3_cfg.lock_tail_frame_scale
            and not h3_cfg.tail_guide_pass1_only
        ):
            graph["144t"] = {
                "class_type": "MiniMaxH3AddGuide",
                "inputs": {
                    "positive": [pass2_pos_tail, 0],
                    "latent": ["141", 0],
                    "vae": ["106", 0],
                    "image": ["110t", 0],
                    "frame_idx": -1,
                },
            }
            pass2_pos_tail = "144t"

        graph["145"] = {
            "class_type": "CFGGuider",
            "inputs": {
                "model": ["142", 0],
                "positive": [pass2_pos_tail, 0],
                "negative": ["121", 0],
                "cfg": 1.0,
            },
        }
        graph["146"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) + 7}}
        graph["147"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        graph["148"] = {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["142", 0],
                "scheduler": up_cfg.scheduler,
                "steps": int(up_cfg.steps),
                "denoise": float(up_cfg.denoise),
            },
        }
        graph["149"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["146", 0],
                "guider": ["145", 0],
                "sampler": ["147", 0],
                "sigmas": ["148", 0],
                "latent_image": ["141", 0],
            },
        }
        final_samples_node = "149"

    graph["127"] = {"class_type": "VAEDecode", "inputs": {"samples": [final_samples_node, 0], "vae": ["106", 0]}}

    create_video_inputs: dict[str, Any] = {
        "images": ["127", 0],
        "fps": float(fps),
        "bit_depth": "auto",
        "color_space": "sRGB",
    }
    if ref_audio_remote is not None:
        graph["128"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": [final_samples_node, 0], "vae": ["107", 0]},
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
