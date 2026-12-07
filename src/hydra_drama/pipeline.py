"""Unified End-to-End Hydra Episode DAG Orchestrator (Stage 0 -> Stage 2 -> Stage 3 -> Stage 4/5 -> Stage 6).

Supports:
- Resumable content-addressed incremental execution (`RunManifest`);
- Partial stage targets (`until_stage="s3_keyframe"` for fast Storyboard Contact Sheet review);
- Subset shot filtering (`only_shots={"s1-3", "s1-4"}`);
- Any remote Linux cloud GPU container or local Windows ComfyUI host over pure HTTP.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .comfy.client import ComfyHttpClient
from .comfy.preflight import PreflightError, PreflightReport, inspect_comfy_environment
from .compiler.music_director import plan_episode_music_and_sfx
from .config import HydraConfig
from .gates.identity import ArcFaceIdentityGate
from .gates.ocr_logo import CleanTextGate
from .importers.studio_v1 import import_studio_pack
from .schema.episode import HydraEpisodeSpec
from .schema.manifest import RunManifest
from .stages.s0_assets import run_stage0_assets
from .stages.s2_speech import run_stage2_speech
from .stages.s3_keyframes import run_stage3_keyframes
from .stages.s4_render import run_stage4_and_5_render
from .stages.s6_master import EpisodeMasterResult, run_stage6_master

StopStage = Literal["s0_assets", "s2_speech", "s3_keyframe", "s4_render", "s6_master"]

_STAGE_ORDER: dict[StopStage, int] = {
    "s0_assets": 0,
    "s2_speech": 2,
    "s3_keyframe": 3,
    "s4_render": 4,
    "s6_master": 6,
}


@dataclass(frozen=True)
class PipelineRunResult:
    spec: HydraEpisodeSpec
    preflight: PreflightReport
    manifest_path: Path
    resolved_spec_path: Path
    storyboard_sheet_path: Path | None
    rendered_clips: dict[str, Path]
    master_result: EpisodeMasterResult | None
    audit_report_path: Path


def load_or_import_episode_spec(
    input_path: str | Path,
    cfg: HydraConfig,
    *,
    episode: int = 1,
) -> HydraEpisodeSpec:
    """Load a canonical `HydraEpisodeSpec v1` JSON or auto-import a legacy `video-pipeline@1` pack."""
    raw = json.loads(Path(input_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and raw.get("schema_version") == "hydra.episode/v1":
        return HydraEpisodeSpec.model_validate(raw)
    return import_studio_pack(raw, cfg, episode=episode)


def run_episode_pipeline(
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    run_dir: str | Path,
    *,
    client: ComfyHttpClient | None = None,
    until_stage: StopStage = "s6_master",
    only_shots: set[str] | None = None,
    bgm_wav_path: Path | None = None,
    ocr_gate: CleanTextGate | None = None,
    id_gate: ArcFaceIdentityGate | None = None,
) -> PipelineRunResult:
    """Execute the full Hydra DAG up to `until_stage` with automatic checkpointing & audit reporting."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "run_manifest.json"
    resolved_spec_path = out_dir / "episode_spec.resolved.json"
    audit_path = out_dir / "audit_report.json"

    working_spec = spec.model_copy(deep=True)
    if only_shots:
        filtered = [s for s in working_spec.shots if s.id in only_shots]
        if not filtered:
            raise ValueError(f"None of requested shots {sorted(only_shots)} exist in episode")
        # Clear dangling carry_from_shot_id if predecessor was excluded from subset
        kept_ids = {s.id for s in filtered}
        for s in filtered:
            if s.carry_from_shot_id and s.carry_from_shot_id not in kept_ids:
                s.continuity_mode = "fresh_anchor"
                s.carry_from_shot_id = None
        working_spec.shots = filtered
        used_scenes = {s.scene_id for s in filtered}
        working_spec.scenes = {
            sid: sc for sid, sc in working_spec.scenes.items() if sid in used_scenes
        }
        working_spec.music_cues = []

    if cfg.master.auto_score_bgm or cfg.master.enable_sfx:
        working_spec = plan_episode_music_and_sfx(working_spec)

    manifest = RunManifest.load_or_create(
        manifest_path,
        project_id=working_spec.project_id,
        episode=working_spec.episode,
    )
    target_rank = _STAGE_ORDER[until_stage]

    owns_client = client is None
    active_client = client or ComfyHttpClient(cfg.comfy)

    try:
        stats = active_client.get_system_stats()
        obj_info = active_client.get_object_info()
        preflight = inspect_comfy_environment(
            comfy_url=cfg.comfy.url,
            system_stats=stats,
            object_info=obj_info,
            h3_cfg=cfg.h3,
            keyframe_cfg=cfg.keyframe,
        )
        if not preflight.is_ready_for_full_run:
            raise PreflightError(
                f"GPU host preflight failed: missing_nodes={preflight.missing_nodes}, "
                f"missing_models={preflight.missing_models}"
            )

        # Stage 0: Scene Plates & 6-View Character Reference Sets
        working_spec = run_stage0_assets(working_spec, cfg, preflight, active_client, out_dir, manifest)
        manifest.save(manifest_path)
        resolved_spec_path.write_text(working_spec.model_dump_json(indent=2), encoding="utf-8")

        if target_rank >= 2:
            # Stage 2: Audio-First T8 Speech & 17k+5 Frame Grid WAV Assembly
            working_spec = run_stage2_speech(working_spec, cfg, preflight, active_client, out_dir, manifest)
            manifest.save(manifest_path)
            resolved_spec_path.write_text(working_spec.model_dump_json(indent=2), encoding="utf-8")

        keyframes_by_shot: dict[str, Path] = {}
        storyboard_sheet: Path | None = None
        if target_rank >= 3:
            # Stage 3: Qwen-Image-Edit-2511 9:16 Shot Keyframe Synthesis & Storyboard Sheet
            working_spec, keyframes_by_shot = run_stage3_keyframes(
                working_spec,
                cfg,
                preflight,
                active_client,
                out_dir,
                manifest,
                ocr_gate=ocr_gate,
                id_gate=id_gate,
            )
            sheet_candidate = out_dir / "s3_keyframes" / "storyboard_sheet.png"
            if sheet_candidate.exists():
                storyboard_sheet = sheet_candidate
            manifest.save(manifest_path)
            resolved_spec_path.write_text(working_spec.model_dump_json(indent=2), encoding="utf-8")

        rendered_clips: dict[str, Path] = {}
        if target_rank >= 4:
            # Stage 4 & Stage 5: Multi-Slot FastH3-OmniRef + NAG Joint A/V Render & QA Gates
            rendered_clips = run_stage4_and_5_render(
                working_spec,
                cfg,
                preflight,
                active_client,
                out_dir,
                manifest,
                keyframes_by_shot,
                ocr_gate=ocr_gate,
                id_gate=id_gate,
            )
            manifest.save(manifest_path)

        master_res: EpisodeMasterResult | None = None
        if target_rank >= 6:
            # Stage 6: Zero-Drift 48kHz Master Audio + Multi-Act BGM/SFX + SRT + Final MP4
            master_res = run_stage6_master(
                working_spec,
                cfg,
                rendered_clips,
                out_dir,
                manifest,
                bgm_wav_path=bgm_wav_path,
                client=active_client,
                preflight=preflight,
            )
            manifest.save(manifest_path)

        audit_payload: dict[str, Any] = {
            "project_id": working_spec.project_id,
            "title": working_spec.title,
            "episode": working_spec.episode,
            "until_stage": until_stage,
            "comfy_url": cfg.comfy.url,
            "h3_sampling_plan": preflight.h3_plan.model_dump() if preflight.h3_plan else None,
            "shot_count": len(working_spec.shots),
            "storyboard_sheet": str(storyboard_sheet) if storyboard_sheet else None,
            "master_wav": str(master_res.master_wav_path) if master_res else None,
            "master_mp4": str(master_res.master_mp4_path) if master_res and master_res.master_mp4_path else None,
            "srt": str(master_res.srt_path) if master_res and master_res.srt_path else None,
            "qa_summary": {
                k: v.metrics
                for k, v in manifest.records.items()
                if k.startswith("s5_qa:")
            },
        }
        audit_path.write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return PipelineRunResult(
            spec=working_spec,
            preflight=preflight,
            manifest_path=manifest_path,
            resolved_spec_path=resolved_spec_path,
            storyboard_sheet_path=storyboard_sheet,
            rendered_clips=rendered_clips,
            master_result=master_res,
            audit_report_path=audit_path,
        )
    finally:
        if owns_client:
            active_client.close()
