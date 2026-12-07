"""ComfyUI Native ACE-Step Instrumental BGM Workflow Builder.

Builds an API-format ComfyUI prompt graph using official core ACE-Step nodes:
`CheckpointLoaderSimple` -> `ModelSamplingSD3(shift=5.0)` + `TextEncodeAceStepAudio(lyrics="[instrumental]")`
+ `ConditioningZeroOut` + `EmptyAceStepLatentAudio` -> `KSampler` -> `VAEDecodeAudio` -> `SaveAudio`.
"""

from __future__ import annotations

from typing import Any


def build_acestep_bgm_workflow(
    *,
    ckpt_name: str,
    prompt: str,
    seconds: float,
    seed: int,
    steps: int = 35,
    cfg: float = 4.0,
    shift: float = 5.0,
    filename_prefix: str = "hydra/s6_bgm/cue",
) -> dict[str, dict[str, Any]]:
    """Construct a pure-instrumental ACE-Step audio generation workflow for ComfyUI."""
    dur = round(max(4.0, min(180.0, float(seconds))), 2)
    clean_tags = prompt.strip() or "cinematic film score, emotional piano and strings, instrumental only, no vocals"
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": ckpt_name,
            },
        },
        "2": {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": ["1", 0],
                "shift": float(shift),
            },
        },
        "3": {
            "class_type": "TextEncodeAceStepAudio",
            "inputs": {
                "clip": ["1", 1],
                "tags": clean_tags,
                "lyrics": "[instrumental]\n",
                "lyrics_strength": 0.0,
            },
        },
        "4": {
            "class_type": "ConditioningZeroOut",
            "inputs": {
                "conditioning": ["3", 0],
            },
        },
        "5": {
            "class_type": "EmptyAceStepLatentAudio",
            "inputs": {
                "seconds": dur,
                "batch_size": 1,
            },
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["3", 0],
                "negative": ["4", 0],
                "latent_image": ["5", 0],
                "denoise": 1.0,
            },
        },
        "7": {
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": ["6", 0],
                "vae": ["1", 2],
            },
        },
        "8": {
            "class_type": "SaveAudio",
            "inputs": {
                "audio": ["7", 0],
                "filename_prefix": filename_prefix,
            },
        },
    }
