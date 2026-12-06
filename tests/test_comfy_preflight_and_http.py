from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np

from hydra_drama.comfy.client import ComfyHttpClient
from hydra_drama.comfy.preflight import inspect_comfy_environment
from hydra_drama.compiler.audio_track import write_wav_pcm16
from hydra_drama.config import ComfyConfig, H3EngineConfig


def _mock_object_info(
    *,
    unets: list[str],
    loras: list[str],
    vaes: list[str],
    include_nag_core: bool = True,
) -> dict[str, Any]:
    nodes: dict[str, Any] = {
        "UNETLoader": {"input": {"required": {"unet_name": [unets]}}},
        "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [loras]}}},
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [
                        [
                            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                            "qwen_2.5_vl_7b_bf16.safetensors",
                        ]
                    ]
                }
            }
        },
        "VAELoader": {"input": {"required": {"vae_name": [vaes]}}},
        "MiniMaxH3SpeechPlanT8": {},
        "MiniMaxH3SpeechStudioT8": {},
        "SaveAudio": {},
        "TextEncodeQwenImageEditPlus": {},
        "EmptySD3LatentImage": {},
        "KSampler": {},
        "MiniMaxH3ReferenceToVideo": {},
        "MiniMaxH3AddGuide": {},
        "MiniMaxH3SigmaShift": {},
        "LoadImage": {},
        "LoadAudio": {},
        "SamplerCustomAdvanced": {},
        "VAEDecode": {},
        "VAEDecodeAudio": {},
        "CreateVideo": {},
        "SaveVideo": {},
    }
    if include_nag_core:
        nodes["NAGuidance"] = {}
    return nodes


def test_preflight_blocks_undistilled_8step_on_windows_backslash_host() -> None:
    # Simulates legacy Windows ComfyUI host: backslash VAE paths + base Ref2VA UNet + NO Turbo LoRA
    obj_info = _mock_object_info(
        unets=["minimax_h3_ref2va_pruned_int8_convrot.safetensors", "qwen_image_edit_2511_bf16.safetensors"],
        loras=[],
        vaes=[
            "h3\\minimax_h3_video_vae_fp16.safetensors",
            "h3\\minimax_h3_audio_vae_fp32.safetensors",
            "qwen_image_vae.safetensors",
        ],
        include_nag_core=True,
    )
    report = inspect_comfy_environment(
        comfy_url="http://10.0.0.8:8188",
        system_stats={"devices": [{"name": "NVIDIA RTX 4090", "vram_total": 24 * 1024**3}]},
        object_info=obj_info,
        h3_cfg=H3EngineConfig(),
    )

    assert report.is_ready_for_full_run
    # Preserves Windows backslash exactly as registered by the remote host!
    assert report.resolved_models["h3_video_vae"] == "h3\\minimax_h3_video_vae_fp16.safetensors"
    # Anti-yellow-flash guard: refuses 8 steps on bare base UNet and switches safely to 20 steps!
    assert report.h3_plan is not None
    assert report.h3_plan.mode == "base_20step_safe_fallback"
    assert report.h3_plan.steps == 20
    assert report.h3_plan.nag_backend == "core_nag_patcher"


def test_preflight_selects_distilled_omniref_8step_on_linux_cloud_pod() -> None:
    obj_info = _mock_object_info(
        unets=["h3/fasth3_omniref_r2v_bf16.safetensors", "qwen_image_edit_2511_bf16.safetensors"],
        loras=[],
        vaes=[
            "h3/minimax_h3_video_vae_bf16.safetensors",
            "h3/minimax_h3_audio_vae_fp32.safetensors",
            "qwen_image_vae.safetensors",
        ],
        include_nag_core=True,
    )
    report = inspect_comfy_environment(
        comfy_url="https://pod-8188.proxy.runpod.net",
        system_stats={"devices": [{"name": "NVIDIA H100 80GB", "vram_total": 80 * 1024**3}]},
        object_info=obj_info,
        h3_cfg=H3EngineConfig(),
    )

    assert report.is_ready_for_full_run
    assert report.h3_plan is not None
    assert report.h3_plan.mode == "distilled_omniref_8step"
    assert report.h3_plan.unet_name == "h3/fasth3_omniref_r2v_bf16.safetensors"
    assert report.h3_plan.steps == 8
    assert report.h3_plan.shift_video == 12.0
    assert report.h3_plan.shift_audio == 3.0


def test_http_client_uploads_audio_and_deduplicates_by_sha256(tmp_path: Path) -> None:
    upload_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/upload/image":
            upload_calls.append(request.url.path)
            return httpx.Response(
                200,
                json={"name": "uploaded.wav", "subfolder": "hydra_audio", "type": "input"},
            )
        return httpx.Response(404)

    wav_file = write_wav_pcm16(tmp_path / "line.wav", np.zeros((3200, 2), dtype=np.float32), 32000)
    transport = httpx.MockTransport(handler)
    with ComfyHttpClient(ComfyConfig(url="https://remote-comfy.example"), transport=transport) as client:
        ref1 = client.upload_input_asset(wav_file, category="audio")
        ref2 = client.upload_input_asset(wav_file, category="audio")

    assert ref1 == "hydra_audio/uploaded.wav"
    assert ref2 == ref1
    # Content-addressed session cache uploads identical WAV only once!
    assert len(upload_calls) == 1
