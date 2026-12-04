"""Environment-agnostic model registry & GPU pod provisioning generator.

Supports any ComfyUI deployment (Linux cloud pods, Docker containers, macOS, or Windows)
by matching canonical model slots against `/object_info` regardless of subdirectory or
path separator (`/` vs `\\`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ModelSlotSpec:
    slot: str
    stage: Literal["stage2_tts", "stage3_keyframe", "stage4_h3"]
    loader_class: str
    loader_input: str
    comfy_subdir: str
    required: bool
    candidates: tuple[str, ...]
    hf_repo: str
    hf_filename: str
    description: str


MODEL_CATALOG: tuple[ModelSlotSpec, ...] = (
    ModelSlotSpec(
        slot="h3_unet_distilled",
        stage="stage4_h3",
        loader_class="UNETLoader",
        loader_input="unet_name",
        comfy_subdir="models/diffusion_models/h3",
        required=False,  # Preferred 8-step native; falls back to h3_unet_base + h3_turbo_lora
        candidates=(
            "fasth3_omniref_r2v_bf16.safetensors",
            "fasth3_omniref_r2v_int8_convrot.safetensors",
            "FastH3-OmniRef-bf16.safetensors",
            "FastH3_OmniRef_r2v_bf16.safetensors",
            "minimax_fasth3_omniref_bf16.safetensors",
        ),
        hf_repo="FastVideo/FastH3-Omni",
        hf_filename="fasth3_omniref_r2v_bf16.safetensors",
        description="FastH3-OmniRef 8-step distilled joint audio-video UNet (recommended primary)",
    ),
    ModelSlotSpec(
        slot="h3_unet_base",
        stage="stage4_h3",
        loader_class="UNETLoader",
        loader_input="unet_name",
        comfy_subdir="models/diffusion_models/h3",
        required=False,  # Used for T8 TTS and as Stage 4 fallback when paired with h3_turbo_lora or 20 steps
        candidates=(
            "minimax_h3_ref2va_bf16.safetensors",
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3_ComfyUI",
        hf_filename="split_files/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        description="MiniMax H3 Ref2VA base UNet (used by T8 SpeechStudio & base/LoRA fallback)",
    ),
    ModelSlotSpec(
        slot="h3_turbo_lora",
        stage="stage4_h3",
        loader_class="LoraLoaderModelOnly",
        loader_input="lora_name",
        comfy_subdir="models/loras/h3",
        required=False,  # Mandatory ONLY if h3_unet_base is used at steps <= 10
        candidates=(
            "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
            "minimax_h3_turbo_8step_bf16.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3_ComfyUI",
        hf_filename="split_files/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        description="8-step Turbo LoRA required when running non-distilled H3 base UNet at 8 steps",
    ),
    ModelSlotSpec(
        slot="h3_clip",
        stage="stage4_h3",
        loader_class="CLIPLoader",
        loader_input="clip_name",
        comfy_subdir="models/text_encoders",
        required=True,
        candidates=(
            "qwen3vl_32b_minimax_h3_bf16.safetensors",
            "qwen3vl_32b_minimax_h3_fp8.safetensors",
            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3_ComfyUI",
        hf_filename="split_files/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        description="Qwen3-VL 32B multimodal encoder for MiniMax H3",
    ),
    ModelSlotSpec(
        slot="h3_video_vae",
        stage="stage4_h3",
        loader_class="VAELoader",
        loader_input="vae_name",
        comfy_subdir="models/vae/h3",
        required=True,
        candidates=(
            "minimax_h3_video_vae_bf16.safetensors",
            "minimax_h3_video_vae_fp16.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3_ComfyUI",
        hf_filename="split_files/vae/minimax_h3_video_vae_fp16.safetensors",
        description="MiniMax H3 3D Video VAE",
    ),
    ModelSlotSpec(
        slot="h3_audio_vae",
        stage="stage4_h3",
        loader_class="VAELoader",
        loader_input="vae_name",
        comfy_subdir="models/vae/h3",
        required=True,
        candidates=("minimax_h3_audio_vae_fp32.safetensors",),
        hf_repo="Comfy-Org/MiniMax-H3_ComfyUI",
        hf_filename="split_files/vae/minimax_h3_audio_vae_fp32.safetensors",
        description="MiniMax H3 Stereo Audio VAE (fp32)",
    ),
    ModelSlotSpec(
        slot="qwen_edit_unet",
        stage="stage3_keyframe",
        loader_class="UNETLoader",
        loader_input="unet_name",
        comfy_subdir="models/diffusion_models",
        required=True,
        candidates=(
            "qwen_image_edit_2511_bf16.safetensors",
            "qwen_image_edit_2511_fp8mixed.safetensors",
            "qwen_image_edit_2511_fp8_e4m3fn.safetensors",
        ),
        hf_repo="Comfy-Org/Qwen-Image-Edit_ComfyUI",
        hf_filename="split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors",
        description="Qwen-Image-Edit-2511 (BF16) multi-reference 9:16 keyframe composer",
    ),
    ModelSlotSpec(
        slot="qwen_edit_clip",
        stage="stage3_keyframe",
        loader_class="CLIPLoader",
        loader_input="clip_name",
        comfy_subdir="models/text_encoders",
        required=True,
        candidates=(
            "qwen_2.5_vl_7b.safetensors",
            "qwen_2.5_vl_7b_bf16.safetensors",
            "qwen_2.5_vl_7b_fp8_scaled.safetensors",
        ),
        hf_repo="Comfy-Org/Qwen-Image_ComfyUI",
        hf_filename="split_files/text_encoders/qwen_2.5_vl_7b.safetensors",
        description="Qwen2.5-VL 7B text/vision encoder for Qwen-Image-Edit-2511",
    ),
    ModelSlotSpec(
        slot="qwen_edit_vae",
        stage="stage3_keyframe",
        loader_class="VAELoader",
        loader_input="vae_name",
        comfy_subdir="models/vae",
        required=True,
        candidates=("qwen_image_vae.safetensors",),
        hf_repo="Comfy-Org/Qwen-Image_ComfyUI",
        hf_filename="split_files/vae/qwen_image_vae.safetensors",
        description="Qwen-Image VAE for Stage 3 keyframe synthesis",
    ),
)


def normalize_comfy_model_basename(entry: str) -> str:
    """Extract lowercase basename independent of Windows `\\` or POSIX `/` separators."""
    return entry.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()


def match_installed_model(installed_entries: list[str], candidates: tuple[str, ...]) -> str | None:
    """Return the exact string registered on the target ComfyUI host (preserving its `/` or `\\`)."""
    by_lower_exact = {e.lower(): e for e in installed_entries}
    by_basename: dict[str, str] = {}
    for entry in installed_entries:
        base = normalize_comfy_model_basename(entry)
        by_basename.setdefault(base, entry)

    for cand in candidates:
        cl = cand.replace("\\", "/").lower()
        if cl in by_lower_exact:
            return by_lower_exact[cl]
        cbase = normalize_comfy_model_basename(cand)
        if cbase in by_basename:
            return by_basename[cbase]
    return None


def render_bootstrap_script(comfy_dir: str = "/workspace/ComfyUI") -> str:
    """Generate a portable POSIX shell script to provision a fresh GPU container/server."""
    root = comfy_dir.rstrip("/")
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f'COMFY_DIR="${{1:-{root}}}"',
        'echo "[hydra] Provisioning models into ${COMFY_DIR} ..."',
        "command -v hf >/dev/null 2>&1 && HF_CLI='hf download' || HF_CLI='huggingface-cli download'",
        "",
    ]
    for spec in MODEL_CATALOG:
        target_dir = f"${{COMFY_DIR}}/{spec.comfy_subdir}"
        target_name = normalize_comfy_model_basename(spec.hf_filename)
        lines.extend(
            [
                f"# [{spec.slot}] {spec.description}",
                f'mkdir -p "{target_dir}"',
                f'if [ ! -f "{target_dir}/{target_name}" ]; then',
                f'  $HF_CLI "{spec.hf_repo}" "{spec.hf_filename}" --local-dir "/tmp/hydra_hf_{spec.slot}"',
                f'  mv "/tmp/hydra_hf_{spec.slot}/{spec.hf_filename}" "{target_dir}/{target_name}"',
                "fi",
                "",
            ]
        )
    lines.append('echo "[hydra] All canonical weights ready."')
    return "\n".join(lines) + "\n"
