"""Environment-agnostic ComfyUI preflight & anti-yellow-flash H3 sampling resolver.

Introspects `/object_info` on ANY target GPU host (Linux cloud container, macOS, or Windows) to:
1. Verify required node classes (`MiniMaxH3ReferenceToVideo`, `MiniMaxH3SigmaShift`,
   `TextEncodeQwenImageEditPlus`, `MiniMaxH3SpeechStudioT8`, `NAGuidance`/`NAGCFGGuider`);
2. Resolve exact installed model filenames while preserving the host's `/` or `\\` separators;
3. Strictly prevent running an un-distilled H3 base UNet at 8 steps without an 8-step Turbo LoRA
   (the #1 root cause of yellow flashes / electric spark artifacts in the legacy workflow).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..config import H3EngineConfig, KeyframeConfig
from ..models_catalog import MODEL_CATALOG, match_installed_model


class PreflightError(RuntimeError):
    """Raised when target ComfyUI environment violates mandatory safety invariants."""


REQUIRED_STAGE_NODES: dict[str, tuple[str, ...]] = {
    "stage3_keyframe": (
        "TextEncodeQwenImageEditPlus",
        "EmptySD3LatentImage",
        "KSampler",
    ),
    "stage4_h3": (
        "MiniMaxH3ReferenceToVideo",
        "MiniMaxH3AddGuide",
        "MiniMaxH3SigmaShift",
        "LoadImage",
        "LoadAudio",
        "SamplerCustomAdvanced",
        "VAEDecode",
        "VAEDecodeAudio",
        "CreateVideo",
        "SaveVideo",
    ),
}

OPTIONAL_T8_SPEECH_NODES: tuple[str, ...] = (
    "MiniMaxH3SpeechPlanT8",
    "MiniMaxH3SpeechStudioT8",
    "SaveAudio",
)

OPTIONAL_ACESTEP_NODES: tuple[str, ...] = (
    "CheckpointLoaderSimple",
    "ModelSamplingSD3",
    "TextEncodeAceStepAudio",
    "ConditioningZeroOut",
    "EmptyAceStepLatentAudio",
    "KSampler",
    "VAEDecodeAudio",
    "SaveAudio",
)


class ResolvedH3SamplingPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal[
        "distilled_omniref_8step",
        "base_with_turbo_lora_8step",
        "base_20step_safe_fallback",
    ]
    unet_name: str
    turbo_lora_name: str | None = None
    steps: int
    shift_video: float
    shift_audio: float
    nag_backend: Literal["core_nag_patcher", "custom_nag_guider", "cfg_guider_only"]
    notes: list[str] = Field(default_factory=list)


class PreflightReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comfy_url: str
    gpu_devices: list[str] = Field(default_factory=list)
    tts_backend: Literal["comfy_t8", "local_edge_tts"] = "local_edge_tts"
    has_acestep: bool = False
    missing_nodes: dict[str, list[str]] = Field(default_factory=dict)
    resolved_models: dict[str, str] = Field(default_factory=dict)
    missing_models: list[str] = Field(default_factory=list)
    h3_plan: ResolvedH3SamplingPlan | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_ready_for_full_run(self) -> bool:
        return (
            not any(self.missing_nodes.values())
            and not self.missing_models
            and self.h3_plan is not None
        )


def _extract_combo_options(object_info: dict[str, Any], node_class: str, input_name: str) -> list[str]:
    node = object_info.get(node_class)
    if not isinstance(node, dict):
        return []
    inputs = node.get("input") or {}
    for section in ("required", "optional"):
        sec = inputs.get(section) or {}
        spec = sec.get(input_name)
        if isinstance(spec, list) and spec:
            first = spec[0]
            if isinstance(first, list):
                return [str(x) for x in first]
            if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
                opts = spec[1].get("options") or []
                return [str(x) for x in opts]
    return []


def resolve_h3_sampling_plan(
    resolved_models: dict[str, str],
    available_nodes: set[str],
    h3_cfg: H3EngineConfig,
) -> ResolvedH3SamplingPlan:
    """Select an artifact-free H3 sampling plan and block bare 8-step un-distilled execution."""
    notes: list[str] = []

    if h3_cfg.nag.enabled and "NAGuidance" in available_nodes:
        nag_backend: Literal["core_nag_patcher", "custom_nag_guider", "cfg_guider_only"] = "core_nag_patcher"
    elif h3_cfg.nag.enabled and "NAGCFGGuider" in available_nodes:
        nag_backend = "custom_nag_guider"
    else:
        nag_backend = "cfg_guider_only"
        if h3_cfg.nag.enabled:
            notes.append(
                "Neither `NAGuidance` nor `NAGCFGGuider` found on host; upgrade ComfyUI >= 2026.02 "
                "or install ComfyUI-NAG so negative SPARK_FX_BAN is active at CFG=1.0."
            )

    distilled = h3_cfg.unet_override if h3_cfg.unet_override else resolved_models.get("h3_unet_distilled")
    base_unet = resolved_models.get("h3_unet_base")
    turbo_lora = h3_cfg.turbo_lora_override or resolved_models.get("h3_turbo_lora")

    if h3_cfg.prefer_distilled_omniref and distilled and not h3_cfg.unet_override:
        return ResolvedH3SamplingPlan(
            mode="distilled_omniref_8step",
            unet_name=distilled,
            turbo_lora_name=None,
            steps=h3_cfg.steps_distilled,
            shift_video=h3_cfg.shift_video,
            shift_audio=h3_cfg.shift_audio,
            nag_backend=nag_backend,
            notes=notes,
        )

    chosen_base = h3_cfg.unet_override or base_unet
    if not chosen_base:
        raise PreflightError(
            "No MiniMax H3 UNet checkpoint found (`FastH3-OmniRef` or `minimax_h3_ref2va_*`). "
            "Run `hydra models bootstrap-script` to provision the GPU host."
        )

    if h3_cfg.use_turbo_lora and turbo_lora:
        notes.append(
            f"FastH3-OmniRef distilled checkpoint absent; pairing base UNet `{chosen_base}` "
            f"with 8-step Turbo LoRA `{turbo_lora}`."
        )
        return ResolvedH3SamplingPlan(
            mode="base_with_turbo_lora_8step",
            unet_name=chosen_base,
            turbo_lora_name=turbo_lora,
            steps=h3_cfg.steps_distilled,
            shift_video=h3_cfg.shift_video,
            shift_audio=h3_cfg.shift_audio,
            nag_backend=nag_backend,
            notes=notes,
        )

    if not h3_cfg.use_turbo_lora:
        notes.append(
            f"Full-quality unpruned base mode enabled: running `{chosen_base}` at {h3_cfg.steps_base} steps (no Turbo LoRA)."
        )
    else:
        notes.append(
            f"Anti-flash guard triggered: `{chosen_base}` is un-distilled and no 8-step Turbo LoRA is "
            f"installed. Refusing 8-step under-sampling and switching safely to {h3_cfg.steps_base} steps."
        )
    return ResolvedH3SamplingPlan(
        mode="base_20step_safe_fallback",
        unet_name=chosen_base,
        turbo_lora_name=None,
        steps=h3_cfg.steps_base,
        shift_video=h3_cfg.shift_video,
        shift_audio=h3_cfg.shift_audio,
        nag_backend=nag_backend,
        notes=notes,
    )


def inspect_comfy_environment(
    *,
    comfy_url: str,
    system_stats: dict[str, Any],
    object_info: dict[str, Any],
    h3_cfg: H3EngineConfig,
    keyframe_cfg: KeyframeConfig | None = None,
) -> PreflightReport:
    devices = [
        f"{d.get('name', 'GPU')} ({round(float(d.get('vram_total', 0)) / (1024**3), 1)} GB)"
        for d in (system_stats.get("devices") or [])
        if isinstance(d, dict)
    ]

    available_nodes = set(object_info.keys())
    has_t8 = all(n in available_nodes for n in OPTIONAL_T8_SPEECH_NODES)
    tts_backend: Literal["comfy_t8", "local_edge_tts"] = "comfy_t8" if has_t8 else "local_edge_tts"

    use_h3_img = keyframe_cfg is not None and keyframe_cfg.backend == "minimax_h3_image"
    req_stage_nodes = dict(REQUIRED_STAGE_NODES)
    if use_h3_img:
        req_stage_nodes["stage3_keyframe"] = (
            "MiniMaxH3ImageConditioning",
            "ConditioningZeroOut",
            "KSampler",
        )
    if h3_cfg.latent_upscale.enabled:
        req_stage_nodes["stage4_h3"] = req_stage_nodes["stage4_h3"] + (
            "LatentUpscaleModelLoader",
            "MiniMaxH3LatentUpscaleWithModel",
            "MiniMaxH3ContextWindows",
        )

    missing_nodes: dict[str, list[str]] = {}
    for stage, req_nodes in req_stage_nodes.items():
        missing = [n for n in req_nodes if n not in available_nodes]
        if missing:
            missing_nodes[stage] = missing

    resolved_models: dict[str, str] = {}
    missing_models: list[str] = []

    qwen_slots = {"qwen_edit_unet", "qwen_edit_clip", "qwen_edit_vae"}
    for spec in MODEL_CATALOG:
        installed = _extract_combo_options(object_info, spec.loader_class, spec.loader_input)
        matched = match_installed_model(installed, spec.candidates)
        if matched:
            resolved_models[spec.slot] = matched
        elif spec.required and not (use_h3_img and spec.slot in qwen_slots):
            missing_models.append(spec.slot)

    if use_h3_img:
        if "h3_image_unet" not in resolved_models:
            missing_models.append("h3_image_unet")
        if "h3_image_vae" not in resolved_models:
            missing_models.append("h3_image_vae")

    if h3_cfg.latent_upscale.enabled and "h3_latent_upscaler" not in resolved_models:
        missing_models.append("h3_latent_upscaler")

    # At least one H3 UNet must exist
    if "h3_unet_distilled" not in resolved_models and "h3_unet_base" not in resolved_models:
        missing_models.append("h3_unet_distilled|h3_unet_base")

    warnings: list[str] = []
    h3_plan: ResolvedH3SamplingPlan | None = None
    try:
        h3_plan = resolve_h3_sampling_plan(resolved_models, available_nodes, h3_cfg)
        warnings.extend(h3_plan.notes)
    except PreflightError as exc:
        warnings.append(str(exc))

    has_acestep = (
        all(n in available_nodes for n in OPTIONAL_ACESTEP_NODES)
        and "acestep_checkpoint" in resolved_models
    )

    return PreflightReport(
        comfy_url=comfy_url,
        gpu_devices=devices,
        tts_backend=tts_backend,
        has_acestep=has_acestep,
        missing_nodes=missing_nodes,
        resolved_models=resolved_models,
        missing_models=missing_models,
        h3_plan=h3_plan,
        warnings=warnings,
    )
