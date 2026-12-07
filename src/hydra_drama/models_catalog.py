"""Environment-agnostic model registry & GPU pod provisioning generator.

Supports any ComfyUI deployment (Linux cloud pods, Google Colab, Docker containers, macOS,
or Windows) by matching canonical model slots against `/object_info` regardless of subdirectory,
quantization tier (`bf16` / `fp8` / `int8_convrot` / `nvfp4`), or path separator (`/` vs `\\`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ModelSlotSpec:
    slot: str
    stage: Literal["stage2_tts", "stage3_keyframe", "stage4_h3", "stage6_bgm"]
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
        comfy_subdir="models/diffusion_models",
        required=False,
        candidates=(
            "fasth3_omniref_8step_pruned_bf16.safetensors",
            "fasth3_omniref_8step_pruned_int8_convrot.safetensors",
            "fasth3_omniref_r2v_bf16.safetensors",
            "fasth3_omniref_r2v_int8_convrot.safetensors",
            "fasth3_omniref_v2b25-49x050_int8_convrot_hq.safetensors",
            "fasth3_omniref_v2b25-49x050_w4a8.safetensors",
        ),
        hf_repo="FastVideo/FastH3-Omni-Comfy",
        hf_filename="diffusion_models/fasth3_omniref_8step_pruned_int8_convrot.safetensors",
        description="FastH3-OmniRef 8-step distilled joint audio-video UNet (recommended primary)",
    ),
    ModelSlotSpec(
        slot="h3_unet_base",
        stage="stage4_h3",
        loader_class="UNETLoader",
        loader_input="unet_name",
        comfy_subdir="models/diffusion_models",
        required=False,
        candidates=(
            "minimax_h3_ref2va_bf16.safetensors",
            "minimax_h3_ref2va_pruned_bf16.safetensors",
            "minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
            "minimax_h3_ref2va_int8_convrot.safetensors",
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "Minimax-h3_Singularity_ref2va_v1.3_Pruned_w4a8.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3",
        hf_filename="diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        description="MiniMax H3 Ref2VA base UNet (used by T8 SpeechStudio & base/LoRA fallback)",
    ),
    ModelSlotSpec(
        slot="h3_turbo_lora",
        stage="stage4_h3",
        loader_class="LoraLoaderModelOnly",
        loader_input="lora_name",
        comfy_subdir="models/loras",
        required=False,
        candidates=(
            "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
            "minimax_h3_turbo_8step_bf16.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3",
        hf_filename="loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
        description="Official Ref2V/FL2V Turbo LoRA required when accelerating non-distilled H3 base UNet",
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
            "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3",
        hf_filename="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        description="Qwen3-VL 32B multimodal encoder for MiniMax H3",
    ),
    ModelSlotSpec(
        slot="h3_video_vae",
        stage="stage4_h3",
        loader_class="VAELoader",
        loader_input="vae_name",
        comfy_subdir="models/vae",
        required=True,
        candidates=(
            "minimax_h3_video_vae_bf16.safetensors",
            "minimax_h3_video_vae_fp16.safetensors",
            "minimax_h3_video_vae_int8_convrot.safetensors",
            "minimax_h3_sol_vae_fp16.safetensors",
            "minimax_h3_sol_vae_int8_convrot.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3",
        hf_filename="vae/minimax_h3_video_vae_int8_convrot.safetensors",
        description="MiniMax H3 3D Video VAE",
    ),
    ModelSlotSpec(
        slot="h3_audio_vae",
        stage="stage4_h3",
        loader_class="VAELoader",
        loader_input="vae_name",
        comfy_subdir="models/vae",
        required=True,
        candidates=("minimax_h3_audio_vae_fp32.safetensors",),
        hf_repo="Comfy-Org/MiniMax-H3",
        hf_filename="vae/minimax_h3_audio_vae_fp32.safetensors",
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
            "qwen_image_edit_2511_int8_convrot.safetensors",
            "qwen_image_edit_2511_fp8_e4m3fn.safetensors",
        ),
        hf_repo="Comfy-Org/Qwen-Image-Edit_ComfyUI",
        hf_filename="split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors",
        description="Qwen-Image-Edit-2511 multi-reference 9:16 keyframe composer",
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
            "qwen_2.5_vl_7b_nvfp4.safetensors",
        ),
        hf_repo="Comfy-Org/Qwen-Image_ComfyUI",
        hf_filename="split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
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
    ModelSlotSpec(
        slot="h3_image_unet",
        stage="stage3_keyframe",
        loader_class="UNETLoader",
        loader_input="unet_name",
        comfy_subdir="models/diffusion_models",
        required=False,
        candidates=(
            "minimax_h3_image_bf16.safetensors",
            "minimax_h3_image_pruned_bf16.safetensors",
            "minimax_h3_image_pruned_int8_convrot.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3",
        hf_filename="diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
        description="MiniMax-H3-Image native 4.2MP photographic Stage 0/3 composer",
    ),
    ModelSlotSpec(
        slot="h3_image_vae",
        stage="stage3_keyframe",
        loader_class="VAELoader",
        loader_input="vae_name",
        comfy_subdir="models/vae",
        required=False,
        candidates=(
            "minimax_h3_image_vae_bf16.safetensors",
            "minimax_h3_image_vae_fp16.safetensors",
        ),
        hf_repo="Comfy-Org/MiniMax-H3",
        hf_filename="vae/minimax_h3_image_vae_fp16.safetensors",
        description="MiniMax-H3-Image high-detail spatial VAE",
    ),
    ModelSlotSpec(
        slot="h3_latent_upscaler",
        stage="stage4_h3",
        loader_class="LatentUpscaleModelLoader",
        loader_input="model_name",
        comfy_subdir="models/latent_upscale_models",
        required=False,
        candidates=("minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",),
        hf_repo="Comfy-Org/MiniMax-H3",
        hf_filename="latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        description="MiniMax H3 3D Conv Latent Upscaler for Pass-2 skin/fabric detail",
    ),
    ModelSlotSpec(
        slot="acestep_checkpoint",
        stage="stage6_bgm",
        loader_class="CheckpointLoaderSimple",
        loader_input="ckpt_name",
        comfy_subdir="models/checkpoints",
        required=False,
        candidates=(
            "ace_step_v1.5_all_in_one.safetensors",
            "ace_step_v1_3.5b.safetensors",
        ),
        hf_repo="Comfy-Org/ACE-Step_ComfyUI_repackaged",
        hf_filename="all_in_one/ace_step_v1_3.5b.safetensors",
        description="ComfyUI native ACE-Step instrumental BGM generator checkpoint",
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
        "command -v aria2c >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq aria2)",
        "",
    ]
    for spec in MODEL_CATALOG:
        if not spec.required and spec.slot not in ("h3_unet_distilled",):
            continue
        target_dir = f"${{COMFY_DIR}}/{spec.comfy_subdir}"
        target_name = normalize_comfy_model_basename(spec.hf_filename)
        url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/{spec.hf_filename}"
        lines.extend(
            [
                f"# [{spec.slot}] {spec.description}",
                f'mkdir -p "{target_dir}"',
                f'if [ ! -f "{target_dir}/{target_name}" ]; then',
                f'  aria2c -c -x 16 -s 16 -k 4M -d "{target_dir}" -o "{target_name}" "{url}"',
                "fi",
                "",
            ]
        )
    lines.append('echo "[hydra] All canonical weights ready."')
    return "\n".join(lines) + "\n"
