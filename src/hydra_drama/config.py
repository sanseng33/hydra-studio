"""Typed, host-agnostic runtime configuration for Hydra."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ComfyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(default="http://127.0.0.1:8188", description="Remote or local ComfyUI HTTP base URL")
    timeout_sec: float = Field(default=3600.0, gt=0)
    poll_interval_sec: float = Field(default=2.0, gt=0)
    connect_timeout_sec: float = Field(default=15.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    free_vram_on_stage_switch: bool = True
    upload_prefix: str = "hydra"


class RenderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    width: int = Field(default=768, ge=256)
    height: int = Field(default=1344, ge=256)
    fps: int = Field(default=24, ge=1)
    seed_base: int = Field(default=2026120401, ge=0)


class TimelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fps: int = Field(default=24, ge=1)
    h3_grid_stride: int = Field(default=17, ge=1)
    h3_grid_offset: int = Field(default=5, ge=0)
    min_frames: int = Field(default=39, ge=5)
    max_frames: int = Field(default=243, ge=22)
    default_pre_roll_sec: float = Field(default=0.45, ge=0.0)
    default_turn_gap_sec: float = Field(default=0.25, ge=0.0)
    default_post_roll_sec: float = Field(default=0.35, ge=0.0)
    min_visual_sec: float = Field(default=2.0, gt=0.0)
    audio_sample_rate: int = Field(default=32000, ge=16000)
    audio_channels: int = Field(default=2, ge=1, le=2)


class KeyframeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["qwen_edit_2511", "minimax_h3_image", "flux_kontext"] = "qwen_edit_2511"
    steps: int = Field(default=20, ge=4)
    cfg: float = Field(default=2.5, ge=1.0)
    photographic_realism: bool = False
    h3_image_unet: str = "minimax_h3_image_pruned_int8_convrot.safetensors"
    h3_image_vae: str = "minimax_h3_image_vae_fp16.safetensors"
    h3_image_width: int = Field(default=1536, ge=512)
    h3_image_height: int = Field(default=2752, ge=512)
    h3_image_steps: int = Field(default=6, ge=4)
    max_carry_hops: int = Field(default=2, ge=0, le=4)
    max_luma_drift: float = Field(default=12.0, gt=0.0)
    max_yellow_drift: float = Field(default=6.0, gt=0.0)
    max_highlight_clip_ratio: float = Field(default=0.03, gt=0.0, le=1.0)
    min_arcface_sim: float = Field(default=0.45, ge=0.0, le=1.0)
    max_retries: int = Field(default=3, ge=0)


class NAGConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    scale: float = Field(default=4.5, ge=0.0)
    alpha: float = Field(default=0.35, ge=0.0, le=1.0)
    tau: float = Field(default=2.5, ge=1.0)


class RealismLoraSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    strength: float = Field(default=0.75, ge=0.0, le=2.0)
    trigger_word: str = ""
    closeup_only: bool = False


class LatentUpscaleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model_name: str = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    width: int = Field(default=768, ge=256)
    height: int = Field(default=1344, ge=256)
    steps: int = Field(default=8, ge=4, le=24)
    denoise: float = Field(default=0.36, gt=0.0, le=1.0)
    scheduler: str = "simple"
    context_length: int = Field(default=90, ge=22)
    context_overlap: int = Field(default=22, ge=5)


class SpeechConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["auto", "dramatic_http", "comfy_t8", "openai_tts", "edge_expressive"] = "auto"
    dramatic_api_url: str | None = None
    voicebank_dir: str = "assets/voices"
    emo_refs_dir: str = "assets/emo_refs"
    indextts_emo_mode: Literal["auto", "emo_ref", "emo_vector", "voicedesign_transfer"] = "auto"
    openai_model: str = "gpt-4o-mini-tts"
    clause_breath_pause: bool = False
    base_clause_gap_sec: float = Field(default=0.10, ge=0.0, le=0.8)
    calibrate_speaking_rate: bool = True
    preserve_natural_pauses: bool = False


class H3EngineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prefer_distilled_omniref: bool = True
    use_turbo_lora: bool = True
    steps_distilled: int = Field(default=8, ge=4, le=16)
    steps_base: int = Field(default=20, ge=12, le=60)
    sampler_name: str = "res_multistep"
    scheduler: str = "simple"
    shift_video: float = Field(default=12.0, gt=0.0)
    shift_audio: float = Field(default=3.0, gt=0.0)
    cfg: float = Field(default=1.0, ge=1.0)
    low_vram_head_chunks: int = Field(default=0, ge=0)
    render_width: int | None = Field(default=None, ge=256)
    render_height: int | None = Field(default=None, ge=256)
    unet_override: str | None = None
    turbo_lora_override: str | None = None
    clip_override: str | None = None
    video_vae_override: str | None = None
    audio_vae_override: str | None = None
    cinematic_realism_prompt: bool = False
    attach_character_ref_cards: bool = False
    lock_tail_frame_scale: bool = True
    tail_guide_pass1_only: bool = False
    strict_constant_focal_length: bool = False
    visual_guide_mode: Literal["none", "opening_only", "dual_bookend"] = "opening_only"
    audio_guide_mode: Literal["timeline_lock", "voice_timbre_act"] = "timeline_lock"
    realism_loras: list[RealismLoraSpec] = Field(default_factory=list)
    latent_upscale: LatentUpscaleConfig = Field(default_factory=LatentUpscaleConfig)
    nag: NAGConfig = Field(default_factory=NAGConfig)


class QAConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_arcface_sim: float = Field(default=0.42, ge=0.0, le=1.0)
    ocr_sample_frames: int = Field(default=10, ge=1)
    ocr_min_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    max_frame_luma_jump: float = Field(default=26.0, gt=0.0)
    max_yellow_burn_ratio: float = Field(default=0.04, gt=0.0, le=1.0)
    max_zoom_creep_scale: float = Field(default=1.18, ge=1.02, le=3.0)
    max_video_retries: int = Field(default=2, ge=0)


class DirectorVLMConfig(BaseModel):
    """Cloud high-VRAM multimodal VLM director & semantic QA plugin (targeted at Qwen4-35B-A3B on A100)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    base_url: str = Field(
        default="http://127.0.0.1:18895/v1",
        description="OpenAI-compatible /v1 endpoint served by vLLM, SGLang, or llama-server on A100",
    )
    api_key: str = "EMPTY"
    model: str = "Qwen/Qwen4-35B-A3B-FP8"
    reasoning_effort: Literal["off", "low", "high", "xhigh"] = "low"
    subtext_reasoning_effort: Literal["off", "low", "high", "xhigh"] = "high"
    timeout_sec: float = Field(default=90.0, gt=0.0)
    video_input_mode: Literal["timestamped_frames", "native_mp4"] = "timestamped_frames"
    video_qa_sample_frames: int = Field(default=8, ge=4, le=24)
    enable_speech_subtext_director: bool = True
    enable_tail_anchor_pair_audit: bool = True
    enable_video_acting_qa: bool = True
    strict_fail_open: bool = True


class MasterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    sample_rate: int = Field(default=48000, ge=16000)
    target_lufs: float = Field(default=-14.0, le=0.0)
    true_peak_db: float = Field(default=-1.5, le=0.0)
    auto_score_bgm: bool = True
    enable_sfx: bool = True
    bgm_backend: Literal["hybrid", "soundbank_only", "acestep_only"] = "hybrid"
    soundbank_dir: str = "assets/soundbank"
    bgm_base_rms_db: float = Field(default=-17.5, le=-6.0)
    bgm_duck_db: float = Field(default=-8.0, le=0.0)
    sfx_gain_db: float = Field(default=-14.0, le=0.0)
    film_grain_strength: float = Field(default=0.0, ge=0.0, le=20.0)
    highlight_rolloff: bool = False
    export_srt: bool = True
    auto_trim_dead_tails: bool = False
    default_trim_head_sec: float = Field(default=0.0, ge=0.0, le=1.5)
    default_post_speech_hold_sec: float = Field(default=0.35, ge=0.05, le=2.0)
    enable_jl_cuts: bool = False
    default_j_cut_sec: float = Field(default=0.30, ge=0.0, le=1.2)


class HydraConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comfy: ComfyConfig = Field(default_factory=ComfyConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    timeline: TimelineConfig = Field(default_factory=TimelineConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)
    keyframe: KeyframeConfig = Field(default_factory=KeyframeConfig)
    h3: H3EngineConfig = Field(default_factory=H3EngineConfig)
    qa: QAConfig = Field(default_factory=QAConfig)
    director_vlm: DirectorVLMConfig = Field(default_factory=DirectorVLMConfig)
    master: MasterConfig = Field(default_factory=MasterConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None, *, comfy_url: str | None = None) -> HydraConfig:
    raw: dict[str, Any] = {}
    base_file = default_config_path()
    if base_file.exists():
        raw = yaml.safe_load(base_file.read_text(encoding="utf-8")) or {}
    if path is not None:
        user_data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        raw = _deep_merge(raw, user_data)

    env_url = os.environ.get("HYDRA_COMFY_URL")
    effective_url = comfy_url or env_url
    if effective_url:
        raw.setdefault("comfy", {})["url"] = effective_url.rstrip("/")
    elif "comfy" in raw and "url" in raw["comfy"]:
        raw["comfy"]["url"] = str(raw["comfy"]["url"]).rstrip("/")

    env_vlm_url = os.environ.get("HYDRA_DIRECTOR_VLM_URL")
    if env_vlm_url:
        vlm_block = raw.setdefault("director_vlm", {})
        vlm_block["base_url"] = env_vlm_url.rstrip("/")
        vlm_block.setdefault("enabled", True)
    env_vlm_model = os.environ.get("HYDRA_DIRECTOR_VLM_MODEL")
    if env_vlm_model:
        raw.setdefault("director_vlm", {})["model"] = env_vlm_model

    return HydraConfig.model_validate(raw)
