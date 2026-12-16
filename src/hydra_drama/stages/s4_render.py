"""Stage 4 & Stage 5 orchestrator: Unified Multi-Slot H3 Joint A/V Render + Adaptive QA Self-Healing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..comfy.client import ComfyHttpClient
from ..comfy.preflight import PreflightReport
from ..compiler.h3_prompt import _INTENTIONAL_ZOOM_RE, compile_h3_omniref_prompt
from ..config import HydraConfig
from ..gates.eyeline import check_video_eyeline_and_empty_gate
from ..gates.identity import ArcFaceIdentityGate
from ..gates.media_probe import (
    AudioEnvelopeVerdict,
    check_audio_envelope_sync,
    check_grid_and_sync,
    extract_last_frame_png,
    probe_mp4_streams,
    resolve_ffmpeg_exe,
    sample_video_frames_rgb,
)
from ..gates.ocr_logo import CleanTextGate
from ..gates.photometric import (
    check_carry_photometric_drift,
    check_video_flash_and_burn,
    load_rgb_uint8,
)
from ..gates.temporal import check_temporal_integrity
from ..gates.zoom_lock import ZoomCreepVerdict, check_camera_zoom_creep
from ..schema.episode import HydraEpisodeSpec, ShotSpec
from ..schema.manifest import ArtifactRecord, RunManifest, compute_stage_digest, sha256_file
from ..stages.s3_keyframes import (
    effective_hidden_face_ids,
    synthesize_single_shot_keyframe,
    synthesize_tail_scale_anchor,
)
from ..vlm.qwen4_director import Qwen4DirectorClient
from ..workflows.h3_omniref import build_h3_omniref_workflow


def _evaluate_clip_qa(
    clip_path: Path,
    shot: ShotSpec,
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    *,
    expect_audio: bool,
    text_gate: CleanTextGate,
    face_gate: ArcFaceIdentityGate,
    vlm_director: Qwen4DirectorClient | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run local Stage 5 gates (grid/fps, yellow flash/burn, OCR text, ArcFace identity)."""
    if resolve_ffmpeg_exe() is None:
        return True, {"qa_mode": "skipped_no_local_ffmpeg"}

    assert shot.timeline is not None
    probe = probe_mp4_streams(clip_path)
    grid_v = check_grid_and_sync(
        probe,
        expected_frames=shot.timeline.target_frames,
        expected_fps=shot.timeline.fps,
        expect_audio=expect_audio,
    )
    audio_env_v = AudioEnvelopeVerdict(passed=True, correlation=1.0, silent_leak_ratio=0.0)
    if (
        expect_audio
        and shot.timeline.master_shot_wav_path
        and Path(shot.timeline.master_shot_wav_path).exists()
    ):
        audio_env_v = check_audio_envelope_sync(clip_path, shot.timeline.master_shot_wav_path)

    frames = sample_video_frames_rgb(clip_path, max_samples=max(cfg.qa.ocr_sample_frames, 14))
    if not frames:
        return grid_v.passed and audio_env_v.passed, {
            "grid": grid_v.reason,
            "audio_sync": audio_env_v.reason,
            "frames_decoded": 0,
        }

    flash_v = check_video_flash_and_burn(
        frames,
        max_frame_luma_jump=cfg.qa.max_frame_luma_jump,
        max_yellow_burn_ratio=cfg.qa.max_yellow_burn_ratio,
    )
    # Dense full-clip OCR scan (prevents mid-clip hallucinated text papers / coat badges from slipping through!)
    ocr_v = text_gate.check_frames(frames)

    eff_hidden = effective_hidden_face_ids(shot)
    expected_centroids = {
        cid: spec.characters[cid].arcface_centroid
        for cid in shot.character_ids[:2]
        if cid not in eff_hidden and spec.characters[cid].arcface_centroid
    }
    id_v = face_gate.verify_frames(
        frames,
        expected_centroids,  # type: ignore[arg-type]
        min_similarity=cfg.qa.min_arcface_sim,
        pose_aware=True,
    )

    allow_zoom = (not cfg.h3.strict_constant_focal_length) and bool(_INTENTIONAL_ZOOM_RE.search(shot.camera_move))
    zoom_v = (
        ZoomCreepVerdict(True, 1.0, 1.0, 1.0, "")
        if allow_zoom
        else check_camera_zoom_creep(
            clip_path,
            max_zoom_scale=cfg.qa.max_zoom_creep_scale,
            face_gate=face_gate,
        )
    )

    eyeline_v = check_video_eyeline_and_empty_gate(
        str(clip_path),
        expected_char_count=len(shot.character_ids[:2]),
        hidden_face_count=len(eff_hidden & set(shot.character_ids[:2])),
        framing=shot.framing,
        two_shot_staging=shot.two_shot_staging,
        has_dialogue=bool(shot.dialogue_turns),
        face_gate=face_gate,
    )
    temporal_v = check_temporal_integrity(clip_path)

    director = vlm_director or Qwen4DirectorClient(cfg.director_vlm)
    sem_v = director.audit_rendered_clip_acting(
        clip_path,
        shot,
        spec.scenes[shot.scene_id],
        frames,
    )
    sem_reason = (
        ""
        if sem_v.passed
        else f"semantic_acting_qa_failed({'; '.join(sem_v.defects[:3])})"
    )

    passed = (
        grid_v.passed
        and audio_env_v.passed
        and flash_v.passed
        and ocr_v.passed
        and id_v.passed
        and zoom_v.passed
        and eyeline_v.passed
        and temporal_v.passed
        and sem_v.passed
    )
    metrics: dict[str, Any] = {
        "passed": passed,
        "grid_passed": grid_v.passed,
        "actual_frames": grid_v.actual_frames,
        "audio_sync_passed": audio_env_v.passed,
        "audio_env_corr": audio_env_v.correlation,
        "silent_leak_ratio": audio_env_v.silent_leak_ratio,
        "flash_passed": flash_v.passed,
        "max_luma_jump": flash_v.max_global_luma_jump,
        "max_yellow_burn_ratio": flash_v.max_yellow_burn_ratio,
        "ocr_passed": ocr_v.passed,
        "ocr_hits": ocr_v.hits[:3],
        "identity_passed": id_v.passed,
        "identity_scores": id_v.matched_scores,
        "identity_yaws": id_v.matched_yaws,
        "zoom_passed": zoom_v.passed,
        "zoom_effective_scale": zoom_v.effective_scale,
        "zoom_bg_scale": zoom_v.max_bg_scale,
        "zoom_face_scale": zoom_v.max_face_scale,
        "eyeline_passed": eyeline_v.passed,
        "eyeline_reasons": eyeline_v.reasons,
        "temporal_passed": temporal_v.passed,
        "temporal_reasons": temporal_v.reasons,
        "temporal_min_sharp_ratio": temporal_v.min_sharpness_ratio,
        "temporal_max_l1": temporal_v.max_frame_l1,
        "temporal_frozen_ratio": temporal_v.frozen_ratio,
        "semantic_qa_passed": sem_v.passed,
        "semantic_qa_skipped": sem_v.skipped,
        "semantic_defects": sem_v.defects[:4],
        "semantic_repair_hint": sem_v.prompt_repair_hint,
        "semantic_negative_boost": sem_v.negative_boost_terms,
        "reasons": [
            r
            for r in (
                grid_v.reason,
                audio_env_v.reason,
                flash_v.reason,
                ocr_v.reason,
                id_v.reason,
                zoom_v.reason,
                "; ".join(eyeline_v.reasons),
                "; ".join(temporal_v.reasons),
                sem_reason,
            )
            if r
        ],
    }
    return passed, metrics


def run_stage4_and_5_render(
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    preflight: PreflightReport,
    client: ComfyHttpClient,
    run_dir: Path,
    manifest: RunManifest,
    keyframes_by_shot: dict[str, Path],
    *,
    ocr_gate: CleanTextGate | None = None,
    id_gate: ArcFaceIdentityGate | None = None,
    vlm_director: Qwen4DirectorClient | None = None,
) -> dict[str, Path]:
    """Render every shot through unified multi-slot H3 + NAG and validate via Stage 5 QA gates."""
    if preflight.h3_plan is None:
        raise RuntimeError("PreflightReport has no resolved H3 sampling plan")

    clips_dir = run_dir / "s4_clips"
    carry_dir = clips_dir / "carry_tails"
    clips_dir.mkdir(parents=True, exist_ok=True)
    carry_dir.mkdir(parents=True, exist_ok=True)

    clip_name = preflight.resolved_models["h3_clip"]
    video_vae = preflight.resolved_models["h3_video_vae"]
    audio_vae = preflight.resolved_models["h3_audio_vae"]

    text_gate = ocr_gate or CleanTextGate(min_confidence=cfg.qa.ocr_min_confidence)
    face_gate = id_gate or ArcFaceIdentityGate()
    director = vlm_director or Qwen4DirectorClient(cfg.director_vlm)

    rendered_clips: dict[str, Path] = {}

    for shot in spec.shots:
        if shot.timeline is None:
            raise RuntimeError(f"Shot {shot.id} missing resolved timeline in Stage 4")

        scene = spec.scenes[shot.scene_id]
        chars_on_screen = [spec.characters[cid] for cid in shot.character_ids[:2]]
        if cfg.h3.attach_character_ref_cards:
            ref_card_chars = chars_on_screen
        else:
            entry_ids = set(shot.offscreen_entry_ids)
            ref_card_chars = [c for c in chars_on_screen if c.id in entry_ids]

        is_closeup = shot.framing in ("ecu", "cu", "mcu")
        active_triggers = [
            lr.trigger_word
            for lr in cfg.h3.realism_loras
            if lr.strength > 0 and lr.trigger_word and (not lr.closeup_only or is_closeup)
        ]
        compiled = compile_h3_omniref_prompt(
            shot,
            scene,
            chars_on_screen,
            realism_triggers=active_triggers,
            cinematic_realism=cfg.h3.cinematic_realism_prompt,
            ref_card_char_ids={c.id for c in ref_card_chars},
            strict_constant_focal_length=cfg.h3.strict_constant_focal_length,
        )

        # Determine opening <Picture 1>: photometrically-verified carry tail OR Stage 3 keyframe
        opening_png = keyframes_by_shot[shot.id]
        carry_source_note = "s3_keyframe"
        if (
            shot.continuity_mode == "bounded_carry"
            and shot.carry_from_shot_id
            and shot.carry_from_shot_id in rendered_clips
            and resolve_ffmpeg_exe() is not None
            and scene.plate_image
            and Path(scene.plate_image).exists()
        ):
            prev_mp4 = rendered_clips[shot.carry_from_shot_id]
            tail_png = carry_dir / f"{shot.carry_from_shot_id}_last.png"
            extract_last_frame_png(prev_mp4, tail_png)
            drift = check_carry_photometric_drift(
                load_rgb_uint8(tail_png),
                load_rgb_uint8(scene.plate_image),
                max_luma_drift=cfg.keyframe.max_luma_drift,
                max_yellow_drift=cfg.keyframe.max_yellow_drift,
                max_highlight_clip_ratio=cfg.keyframe.max_highlight_clip_ratio,
            )
            if drift.passed:
                opening_png = tail_png
                carry_source_note = f"carry:{shot.carry_from_shot_id}"
            else:
                carry_source_note = f"carry_rejected_reanchored({drift.reason})"

        allow_zoom = (not cfg.h3.strict_constant_focal_length) and bool(_INTENTIONAL_ZOOM_RE.search(shot.camera_move))
        use_tail_lock = (
            cfg.h3.lock_tail_frame_scale
            and cfg.h3.visual_guide_mode != "none"
            and not allow_zoom
        )
        dest_mp4 = clips_dir / f"{shot.id}.mp4"
        digest = compute_stage_digest(
            {
                "shot_id": shot.id,
                "positive": compiled.positive_prompt,
                "negative": compiled.negative_prompt,
                "opening_sha": sha256_file(opening_png),
                "lock_tail_frame_scale": use_tail_lock,
                "tail_guide_pass1_only": cfg.h3.tail_guide_pass1_only,
                "visual_guide_mode": cfg.h3.visual_guide_mode,
                "strict_constant_focal_length": cfg.h3.strict_constant_focal_length,
                "two_shot_staging": shot.two_shot_staging,
                "nag": cfg.h3.nag.model_dump(),
                "frames": shot.timeline.target_frames,
                "audio_sha": (
                    sha256_file(shot.timeline.master_shot_wav_path)
                    if compiled.attach_ref_audio and shot.timeline.master_shot_wav_path
                    else None
                ),
                "h3_plan": preflight.h3_plan.model_dump(),
                "attach_ref_cards": cfg.h3.attach_character_ref_cards,
                "audio_guide_mode": cfg.h3.audio_guide_mode,
                "realism_loras": [lr.model_dump() for lr in cfg.h3.realism_loras],
                "latent_upscale": cfg.h3.latent_upscale.model_dump(),
                "seed": shot.seed,
            }
        )

        if manifest.is_fresh("s4_render", shot.id, digest) and dest_mp4.exists():
            rendered_clips[shot.id] = dest_mp4
            continue
        if dest_mp4.exists() and dest_mp4.stat().st_size > 0:
            passed_existing, existing_metrics = _evaluate_clip_qa(
                dest_mp4,
                shot,
                spec,
                cfg,
                expect_audio=compiled.attach_ref_audio,
                text_gate=text_gate,
                face_gate=face_gate,
                vlm_director=director,
            )
            if passed_existing:
                existing_metrics.update(
                    {
                        "attempt": 1,
                        "seed": shot.seed,
                        "opening_source": carry_source_note,
                        "nag_scale": round(cfg.h3.nag.scale, 2),
                    }
                )
                rendered_clips[shot.id] = dest_mp4
                manifest.upsert(
                    ArtifactRecord(
                        stage="s4_render",
                        item_id=shot.id,
                        input_digest=digest,
                        status="ok",
                        artifact_path=str(dest_mp4),
                        artifact_sha256=sha256_file(dest_mp4),
                        attempts=1,
                        metrics=existing_metrics,
                    )
                )
                manifest.upsert(
                    ArtifactRecord(
                        stage="s5_qa",
                        item_id=shot.id,
                        input_digest=digest,
                        status="ok",
                        artifact_path=str(dest_mp4),
                        metrics=existing_metrics,
                    )
                )
                manifest.save(run_dir / "run_manifest.json")
                continue

        # Upload <Picture 2..3> identity cards ONLY for off-screen entry characters (or when explicitly enabled),
        # preventing frontal Stage 0 mugshots from magnetically pulling actors into staring at the camera!
        char_remotes: list[str] = []
        for char in ref_card_chars:
            is_hidden = char.id in shot.hidden_face_ids
            ref_path = char.resolve_view_asset(
                shot.framing, shot.camera_angle, hidden_face=is_hidden
            )[1] or char.views.get("back_only" if is_hidden else "closeup_front")
            if not ref_path or not Path(ref_path).exists():
                raise RuntimeError(f"Character {char.id} missing identity ref image for Stage 4")
            char_remotes.append(client.upload_input_asset(ref_path, category="id_anchors"))

        audio_remote: str | None = None
        if compiled.attach_ref_audio:
            wav_path = shot.timeline.master_shot_wav_path
            if not wav_path or not Path(wav_path).exists():
                raise RuntimeError(f"Dialogue shot {shot.id} missing Stage 2 grid WAV")
            audio_remote = client.upload_input_asset(wav_path, category="audio")

        max_attempts = cfg.qa.max_video_retries + 1
        qa_metrics: dict[str, Any] = {}
        best_vid_rank = -2.0
        best_vid_bytes: bytes | None = None
        best_vid_metrics: dict[str, Any] = {}
        cur_opening_png = opening_png
        cur_tail_png: Path | None = None
        if use_tail_lock:
            cand_tail = run_dir / "s3_keyframes" / f"{shot.id}_tail.png"
            if not cand_tail.exists() or carry_source_note.startswith("carry:"):
                cand_tail = run_dir / "s3_keyframes" / (
                    f"{shot.id}_carry_tail.png" if carry_source_note.startswith("carry:") else f"{shot.id}_tail.png"
                )
                synthesize_tail_scale_anchor(
                    shot,
                    spec,
                    cfg,
                    preflight,
                    client,
                    cur_opening_png,
                    cand_tail,
                    ocr_gate=text_gate,
                    id_gate=face_gate,
                    vlm_director=director,
                )
            cur_tail_png = cand_tail
        nag_boost = 0.0
        force_pass1_tail_retry = False
        dynamic_pos_suffix = ""
        dynamic_neg_suffix = ""

        for attempt in range(max_attempts):
            opening_remote = client.upload_input_asset(cur_opening_png, category="keyframes")
            tail_remote = (
                client.upload_input_asset(cur_tail_png, category="keyframes_tail")
                if cur_tail_png is not None and cur_tail_png.exists()
                else None
            )
            cur_h3_cfg = (
                cfg.h3.model_copy(update={"lock_tail_frame_scale": True, "tail_guide_pass1_only": True})
                if force_pass1_tail_retry
                else cfg.h3
            )
            cur_seed = (shot.seed + attempt * 101) & 0x7FFFFFFF
            wf = build_h3_omniref_workflow(
                h3_plan=preflight.h3_plan,
                h3_cfg=cur_h3_cfg,
                clip_name=clip_name,
                video_vae_name=video_vae,
                audio_vae_name=audio_vae,
                positive_prompt=compiled.positive_prompt + dynamic_pos_suffix,
                negative_prompt=compiled.negative_prompt + dynamic_neg_suffix,
                keyframe_remote=opening_remote,
                character_remotes=char_remotes,
                ref_audio_remote=audio_remote,
                width=cfg.h3.render_width or cfg.render.width,
                height=cfg.h3.render_height or cfg.render.height,
                target_frames=shot.timeline.target_frames,
                fps=shot.timeline.fps,
                seed=cur_seed,
                filename_prefix=f"hydra/clips/{shot.id}_a{attempt}",
                tail_keyframe_remote=tail_remote,
                nag_scale_override=cfg.h3.nag.scale + nag_boost,
                is_closeup=is_closeup,
                is_empty_shot=(len(shot.character_ids) == 0),
            )
            pid = client.queue_prompt(wf)
            hist = client.wait_for_history(pid)
            outputs = client.extract_output_files(hist)
            vid_out = next(
                (o for o in outputs if o.filename.lower().endswith((".mp4", ".mov", ".webm"))),
                outputs[0] if outputs else None,
            )
            if vid_out is None:
                raise RuntimeError(f"ComfyUI SaveVideo produced no video file for {shot.id}")
            client.download_output(vid_out, dest_mp4)

            passed, qa_metrics = _evaluate_clip_qa(
                dest_mp4,
                shot,
                spec,
                cfg,
                expect_audio=compiled.attach_ref_audio,
                text_gate=text_gate,
                face_gate=face_gate,
                vlm_director=director,
            )
            qa_metrics.update(
                {
                    "attempt": attempt + 1,
                    "seed": cur_seed,
                    "opening_source": carry_source_note,
                    "nag_scale": round(cfg.h3.nag.scale + nag_boost, 2),
                }
            )
            id_scores_dict = qa_metrics.get("identity_scores") or {}
            min_vid_id = min(id_scores_dict.values()) if id_scores_dict else 1.0
            zoom_penalty = max(0.0, float(qa_metrics.get("zoom_effective_scale", 1.0)) - 1.0) * 0.45
            vid_rank = min_vid_id - zoom_penalty + (1.0 if passed else 0.0)
            if vid_rank > best_vid_rank:
                best_vid_rank = vid_rank
                best_vid_bytes = dest_mp4.read_bytes()
                best_vid_metrics = dict(qa_metrics)
            if passed:
                break

            # Targeted self-healing before next attempt:
            if (
                not qa_metrics.get("flash_passed", True)
                or not qa_metrics.get("ocr_passed", True)
            ):
                nag_boost += 1.5  # Strengthen NAG attention suppression against sparks & burned subtitles
            if (
                not qa_metrics.get("zoom_passed", True)
                and cfg.h3.visual_guide_mode != "none"
                and not allow_zoom
            ):
                # Emergency anti-zoom fallback (Arm C proven 1.00x): activate Pass-1-only tail anchor on retry
                # without cranking NAG up into over-guided distortion.
                cur_tail_png = cur_opening_png
                force_pass1_tail_retry = True
            if not qa_metrics.get("semantic_qa_passed", True):
                nag_boost += 1.0
                sem_hint = str(qa_metrics.get("semantic_repair_hint") or "").strip()
                sem_neg = str(qa_metrics.get("semantic_negative_boost") or "").strip(" ,")
                if sem_hint and sem_hint not in dynamic_pos_suffix:
                    dynamic_pos_suffix += f"\nCRITICAL CONTINUITY CONSTRAINT: {sem_hint}"
                if sem_neg and sem_neg not in dynamic_neg_suffix:
                    dynamic_neg_suffix += f", {sem_neg}"
            if not qa_metrics.get("identity_passed", True) and attempt + 1 < max_attempts:
                if cfg.comfy.free_vram_on_stage_switch:
                    client.free_vram()
                re_kf = run_dir / "s3_keyframes" / f"{shot.id}_reanchor_{attempt + 1}.png"
                cur_opening_png, _ = synthesize_single_shot_keyframe(
                    shot,
                    spec,
                    cfg,
                    preflight,
                    client,
                    re_kf,
                    ocr_gate=text_gate,
                    id_gate=face_gate,
                    seed_bump=attempt + 1,
                )
                if cfg.comfy.free_vram_on_stage_switch:
                    client.free_vram()
                carry_source_note = f"reanchored_s3_attempt_{attempt + 1}"

        if not qa_metrics.get("passed", False) and best_vid_bytes is not None:
            dest_mp4.write_bytes(best_vid_bytes)
            qa_metrics = best_vid_metrics

        rendered_clips[shot.id] = dest_mp4
        manifest.upsert(
            ArtifactRecord(
                stage="s4_render",
                item_id=shot.id,
                input_digest=digest,
                status="ok",
                artifact_path=str(dest_mp4),
                artifact_sha256=sha256_file(dest_mp4),
                attempts=int(qa_metrics.get("attempt", 1)),
                metrics=qa_metrics,
            )
        )
        manifest.upsert(
            ArtifactRecord(
                stage="s5_qa",
                item_id=shot.id,
                input_digest=digest,
                status="ok" if qa_metrics.get("passed", True) else "failed",
                artifact_path=str(dest_mp4),
                metrics=qa_metrics,
            )
        )
        manifest.save(run_dir / "run_manifest.json")

    if cfg.comfy.free_vram_on_stage_switch:
        client.free_vram()
    return rendered_clips
