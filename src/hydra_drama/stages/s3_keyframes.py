"""Stage 3 orchestrator: 9:16 Shot Keyframe Synthesis, Photometric Carry Guard & Storyboard Sheet."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from ..comfy.client import ComfyHttpClient
from ..comfy.preflight import PreflightReport
from ..compiler.h3_prompt import _INTENTIONAL_ZOOM_RE
from ..config import HydraConfig
from ..gates.eyeline import check_eyeline_and_framing
from ..gates.identity import ArcFaceIdentityGate
from ..gates.ocr_logo import CleanTextGate
from ..gates.photometric import check_carry_photometric_drift, load_rgb_uint8
from ..gates.zoom_lock import verify_or_rectify_tail_keyframe_scale
from ..schema.assets import CharacterSpec
from ..schema.episode import HydraEpisodeSpec, ShotSpec
from ..schema.manifest import ArtifactRecord, RunManifest, compute_stage_digest, sha256_file
from ..vlm.qwen4_director import Qwen4DirectorClient
from ..workflows.h3_image_assets import (
    build_h3_image_keyframe_workflow,
    build_h3_image_tail_anchor_workflow,
)
from ..workflows.keyframe_qwen2511 import build_qwen2511_keyframe_workflow


def render_storyboard_contact_sheet(
    shot_keyframes: list[tuple[ShotSpec, Path]],
    dest: Path,
    *,
    thumb_width: int = 256,
    thumb_height: int = 455,
    columns: int = 4,
) -> Path:
    """Compose a visual 9:16 Storyboard Contact Sheet PNG across all shots in the episode."""
    if not shot_keyframes:
        raise ValueError("No keyframes provided for storyboard contact sheet")
    cols = max(1, min(columns, len(shot_keyframes)))
    rows = math.ceil(len(shot_keyframes) / cols)
    pad = 12
    header_h = 26
    cell_w = thumb_width + pad * 2
    cell_h = thumb_height + header_h + pad * 2

    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    for idx, (shot, img_path) in enumerate(shot_keyframes):
        r, c = divmod(idx, cols)
        x0 = c * cell_w + pad
        y0 = r * cell_h + pad
        label = f"{shot.id} [{shot.framing}] {shot.audio_mode[:8]}"
        draw.text((x0, y0), label, fill=(230, 234, 240))
        with Image.open(img_path) as im:
            thumb = im.convert("RGB").resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x0, y0 + header_h))

    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="PNG")
    return dest


def effective_hidden_face_ids(shot: ShotSpec) -> set[str]:
    """Return character IDs whose faces are intentionally turned away/blurred (including OTS foreground)."""
    hidden = set(shot.hidden_face_ids)
    if len(shot.character_ids) >= 2:
        if shot.two_shot_staging == "ots_left_to_right":
            hidden.add(shot.character_ids[0])
        elif shot.two_shot_staging == "ots_right_to_left":
            hidden.add(shot.character_ids[1])
    return hidden


def synthesize_single_shot_keyframe(
    shot: ShotSpec,
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    preflight: PreflightReport,
    client: ComfyHttpClient,
    dest_png: Path,
    *,
    carry_frame_candidate: Path | None = None,
    spatial_anchor_path: Path | None = None,
    ocr_gate: CleanTextGate | None = None,
    id_gate: ArcFaceIdentityGate | None = None,
    seed_bump: int = 0,
) -> tuple[Path, dict[str, object]]:
    """Synthesize or validate a single shot's 9:16 opening keyframe with photometric & preflight gates."""
    scene = spec.scenes[shot.scene_id]
    if not scene.plate_image or not Path(scene.plate_image).exists():
        raise RuntimeError(f"Scene {scene.id} missing plate_image prior to Stage 3 keyframe synthesis")

    # 1. Check `bounded_carry` candidate first if available and no explicit re-seed was forced
    if (
        shot.continuity_mode == "bounded_carry"
        and carry_frame_candidate is not None
        and carry_frame_candidate.exists()
        and seed_bump == 0
    ):
        cand_rgb = load_rgb_uint8(carry_frame_candidate)
        plate_rgb = load_rgb_uint8(scene.plate_image)
        drift = check_carry_photometric_drift(
            cand_rgb,
            plate_rgb,
            max_luma_drift=cfg.keyframe.max_luma_drift,
            max_yellow_drift=cfg.keyframe.max_yellow_drift,
            max_highlight_clip_ratio=cfg.keyframe.max_highlight_clip_ratio,
        )
        if drift.passed:
            dest_png.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(carry_frame_candidate, dest_png)
            return dest_png, {
                "source": "bounded_carry",
                "luma_delta": drift.luma_delta,
                "yellow_b_delta": drift.yellow_b_delta,
            }
        fallback_reason = drift.reason
    else:
        fallback_reason = ""

    # 2. `fresh_anchor` (or spatial-anchored same-room/car cutback) synthesis
    plate_source = (
        spatial_anchor_path
        if (spatial_anchor_path is not None and spatial_anchor_path.exists())
        else Path(scene.plate_image)
    )
    plate_remote = client.upload_input_asset(plate_source, category="plates")
    char_refs_remote: list[tuple[CharacterSpec, str, bool]] = []
    expected_centroids: dict[str, list[float]] = {}

    use_h3_img = cfg.keyframe.backend == "minimax_h3_image"
    eff_hidden = effective_hidden_face_ids(shot)
    for slot_idx, cid in enumerate(shot.character_ids[:2]):
        char = spec.characters[cid]
        is_hidden = cid in eff_hidden
        view_path: str | None = None
        if is_hidden:
            _, view_path = char.resolve_view_asset(shot.framing, shot.camera_angle, hidden_face=True)
            if not view_path or not Path(view_path).exists():
                _, view_path = char.resolve_view_asset(shot.framing, shot.camera_angle, hidden_face=False)
        elif use_h3_img:
            # For 2-person non-OTS shots, prefer directional 3/4 view matching facing side when available
            # so Stage 3 doesn't paste two frontal mugshots into a 45-deg poster stare!
            if len(shot.character_ids) >= 2 and shot.two_shot_staging not in ("ots_left_to_right", "ots_right_to_left"):
                pref_view = "closeup_3q_right" if slot_idx == 0 else "closeup_3q_left"
                if pref_view in char.views and Path(char.views[pref_view]).exists():
                    view_path = char.views[pref_view]
            if not view_path and "closeup_front" in char.views and Path(char.views["closeup_front"]).exists():
                view_path = char.views["closeup_front"]
        if not view_path:
            _, view_path = char.resolve_view_asset(shot.framing, shot.camera_angle, hidden_face=is_hidden)
        if not view_path or not Path(view_path).exists():
            raise RuntimeError(f"Character {cid} has no resolved view image for shot {shot.id}")
        remote_ref = client.upload_input_asset(view_path, category="char_views")
        char_refs_remote.append((char, remote_ref, is_hidden))
        if not is_hidden and char.arcface_centroid:
            expected_centroids[cid] = char.arcface_centroid

    use_h3_img = cfg.keyframe.backend == "minimax_h3_image"
    qwen_unet = (
        preflight.resolved_models.get("h3_image_unet", cfg.keyframe.h3_image_unet)
        if use_h3_img
        else preflight.resolved_models["qwen_edit_unet"]
    )
    qwen_clip = preflight.resolved_models["h3_clip"] if use_h3_img else preflight.resolved_models["qwen_edit_clip"]
    qwen_vae = (
        preflight.resolved_models.get("h3_image_vae", cfg.keyframe.h3_image_vae)
        if use_h3_img
        else preflight.resolved_models["qwen_edit_vae"]
    )

    text_gate = ocr_gate or CleanTextGate(min_confidence=cfg.qa.ocr_min_confidence)
    face_gate = id_gate or ArcFaceIdentityGate()

    last_metrics: dict[str, object] = {}
    best_score = -2.0
    best_bytes: bytes | None = None
    best_metrics: dict[str, object] = {}
    max_attempts = cfg.keyframe.max_retries + 1

    for attempt in range(max_attempts):
        cur_seed = (shot.seed + seed_bump * 997 + attempt * 131) & 0x7FFFFFFF
        if use_h3_img:
            wf = build_h3_image_keyframe_workflow(
                shot=shot,
                scene=scene,
                plate_remote=plate_remote,
                char_refs_remote=char_refs_remote,
                unet_name=qwen_unet,
                clip_name=qwen_clip,
                vae_name=qwen_vae,
                width=cfg.keyframe.h3_image_width,
                height=cfg.keyframe.h3_image_height,
                steps=cfg.keyframe.h3_image_steps,
                seed=cur_seed,
                filename_prefix=f"hydra/keyframes/{shot.id}_a{attempt}",
            )
        else:
            wf = build_qwen2511_keyframe_workflow(
                shot=shot,
                scene=scene,
                plate_remote=plate_remote,
                char_refs_remote=char_refs_remote,
                unet_name=qwen_unet,
                clip_name=qwen_clip,
                vae_name=qwen_vae,
                width=cfg.render.width,
                height=cfg.render.height,
                steps=cfg.keyframe.steps,
                cfg=cfg.keyframe.cfg,
                seed=cur_seed,
                filename_prefix=f"hydra/keyframes/{shot.id}_a{attempt}",
            )
        pid = client.queue_prompt(wf)
        hist = client.wait_for_history(pid)
        outputs = client.extract_output_files(hist)
        if not outputs:
            raise RuntimeError(f"ComfyUI returned no keyframe image for {shot.id}")
        client.download_output(outputs[0], dest_png)

        rgb = load_rgb_uint8(dest_png)
        ocr_verdict = text_gate.check_frames([rgb])
        id_verdict = face_gate.verify_frames(
            [rgb],
            expected_centroids,
            min_similarity=cfg.keyframe.min_arcface_sim,
            pose_aware=True,
        )
        eyeline_verdict = check_eyeline_and_framing(
            rgb,
            expected_char_count=len(shot.character_ids[:2]),
            hidden_face_count=len(eff_hidden & set(shot.character_ids[:2])),
            framing=shot.framing,
            two_shot_staging=shot.two_shot_staging,
            has_dialogue=bool(shot.dialogue_turns),
            face_gate=face_gate,
        )
        min_id_sim = min(id_verdict.matched_scores.values()) if id_verdict.matched_scores else 1.0
        # Prioritize valid 3D eye-line geometry (+2.0) strictly above raw frontal ArcFace similarity so
        # genuine face-to-face profile shots ALWAYS beat camera-facing 45-degree poster stares!
        cand_rank = (
            (2.0 if eyeline_verdict.passed else 0.0)
            + (0.5 if ocr_verdict.passed else 0.0)
            + min_id_sim
        )
        last_metrics = {
            "source": "fresh_anchor_h3_image" if use_h3_img else "fresh_anchor_qwen2511",
            "attempt": attempt + 1,
            "seed": cur_seed,
            "carry_fallback_reason": fallback_reason,
            "ocr_passed": ocr_verdict.passed,
            "identity_passed": id_verdict.passed,
            "identity_scores": id_verdict.matched_scores,
            "identity_yaws": id_verdict.matched_yaws,
            "eyeline_passed": eyeline_verdict.passed,
            "eyeline_reasons": eyeline_verdict.reasons,
            "max_face_h_ratio": eyeline_verdict.max_face_h_ratio,
        }
        if cand_rank > best_score:
            best_score = cand_rank
            best_bytes = dest_png.read_bytes()
            best_metrics = dict(last_metrics)
        if ocr_verdict.passed and id_verdict.passed and eyeline_verdict.passed:
            return dest_png, last_metrics

    if best_bytes is not None:
        dest_png.write_bytes(best_bytes)
    return dest_png, {**(best_metrics or last_metrics), "gate_exhausted_warning": True}


def synthesize_tail_scale_anchor(
    shot: ShotSpec,
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    preflight: PreflightReport,
    client: ComfyHttpClient,
    opening_png: Path,
    dest_tail_png: Path,
    *,
    ocr_gate: CleanTextGate | None = None,
    id_gate: ArcFaceIdentityGate | None = None,
    vlm_director: Qwen4DirectorClient | None = None,
    seed_bump: int = 0,
) -> tuple[Path, dict[str, object]]:
    """Synthesize & geometry-verify `<shot_id>_tail.png` locked to 1.00x camera scale of `opening_png`."""
    dest_tail_png.parent.mkdir(parents=True, exist_ok=True)
    if cfg.keyframe.backend != "minimax_h3_image":
        shutil.copyfile(opening_png, dest_tail_png)
        return dest_tail_png, {
            "source": "opening_tripod_clone",
            "rectified_bg_scale": 1.0,
            "face_scale_ratio": 1.0,
        }

    scene = spec.scenes[shot.scene_id]
    opening_rgb = load_rgb_uint8(opening_png)
    opening_remote = client.upload_input_asset(opening_png, category="keyframes")

    char_refs_remote: list[tuple[CharacterSpec, str, bool]] = []
    expected_centroids: dict[str, list[float]] = {}
    for cid in shot.character_ids[:2]:
        char = spec.characters[cid]
        is_hidden = cid in shot.hidden_face_ids
        if not is_hidden and "closeup_front" in char.views and Path(char.views["closeup_front"]).exists():
            view_path: str | None = char.views["closeup_front"]
        else:
            _, view_path = char.resolve_view_asset(shot.framing, shot.camera_angle, hidden_face=is_hidden)
        if view_path and Path(view_path).exists():
            remote_ref = client.upload_input_asset(view_path, category="char_views")
            char_refs_remote.append((char, remote_ref, is_hidden))
            if not is_hidden and char.arcface_centroid:
                expected_centroids[cid] = char.arcface_centroid

    h3_unet = preflight.resolved_models.get("h3_image_unet", cfg.keyframe.h3_image_unet)
    h3_clip = preflight.resolved_models["h3_clip"]
    h3_vae = preflight.resolved_models.get("h3_image_vae", cfg.keyframe.h3_image_vae)

    text_gate = ocr_gate or CleanTextGate(min_confidence=cfg.qa.ocr_min_confidence)
    face_gate = id_gate or ArcFaceIdentityGate()
    director = vlm_director or Qwen4DirectorClient(cfg.director_vlm)
    max_attempts = max(1, min(2, cfg.keyframe.max_retries + 1))

    for attempt in range(max_attempts):
        cur_seed = (shot.seed + 7919 + seed_bump * 503 + attempt * 173) & 0x7FFFFFFF
        wf = build_h3_image_tail_anchor_workflow(
            shot=shot,
            scene=scene,
            opening_keyframe_remote=opening_remote,
            char_refs_remote=char_refs_remote,
            unet_name=h3_unet,
            clip_name=h3_clip,
            vae_name=h3_vae,
            width=cfg.keyframe.h3_image_width,
            height=cfg.keyframe.h3_image_height,
            steps=cfg.keyframe.h3_image_steps,
            seed=cur_seed,
            filename_prefix=f"hydra/keyframes/{shot.id}_tail_a{attempt}",
        )
        pid = client.queue_prompt(wf)
        hist = client.wait_for_history(pid)
        outputs = client.extract_output_files(hist)
        if not outputs:
            continue
        client.download_output(outputs[0], dest_tail_png)
        cand_rgb = load_rgb_uint8(dest_tail_png)
        scale_res = verify_or_rectify_tail_keyframe_scale(
            opening_rgb,
            cand_rgb,
            face_gate=face_gate,
        )
        rect_rgb = scale_res.rectified_rgb
        ocr_v = text_gate.check_frames([rect_rgb])
        id_v = face_gate.verify_frames(
            [rect_rgb],
            expected_centroids,
            min_similarity=max(0.40, cfg.keyframe.min_arcface_sim - 0.03),
        )
        if scale_res.passed and ocr_v.passed and id_v.passed:
            sem_v = director.audit_opening_and_tail_pair(shot, scene, opening_rgb, rect_rgb)
            if sem_v.passed:
                Image.fromarray(rect_rgb).save(dest_tail_png, format="PNG")
                return dest_tail_png, {
                    "source": "h3_image_tail_anchor",
                    "attempt": attempt + 1,
                    "seed": cur_seed,
                    "raw_bg_scale": scale_res.raw_bg_scale,
                    "rectified_bg_scale": scale_res.rectified_bg_scale,
                    "face_scale_ratio": scale_res.face_scale_ratio,
                    "was_warped": scale_res.was_warped,
                    "identity_scores": id_v.matched_scores,
                    "vlm_tail_passed": sem_v.passed,
                    "vlm_tail_skipped": sem_v.skipped,
                }

    # Deterministic 1.000x geometric safety fallback: clamp final frame to exact opening tripod scale
    shutil.copyfile(opening_png, dest_tail_png)
    return dest_tail_png, {
        "source": "opening_tripod_fallback",
        "rectified_bg_scale": 1.0,
        "face_scale_ratio": 1.0,
    }


def run_stage3_keyframes(
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    preflight: PreflightReport,
    client: ComfyHttpClient,
    run_dir: Path,
    manifest: RunManifest,
    *,
    ocr_gate: CleanTextGate | None = None,
    id_gate: ArcFaceIdentityGate | None = None,
    vlm_director: Qwen4DirectorClient | None = None,
) -> tuple[HydraEpisodeSpec, dict[str, Path]]:
    """Generate verified 9:16 opening keyframes for all `fresh_anchor` shots and export Storyboard Sheet."""
    updated = spec.model_copy(deep=True)
    kf_dir = run_dir / "s3_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    face_gate = id_gate or ArcFaceIdentityGate()
    text_gate = ocr_gate or CleanTextGate(min_confidence=cfg.qa.ocr_min_confidence)

    # Ensure human characters have ArcFace centroids computed strictly from primary `closeup_front` anchor
    # (never diluted by distant `full_body` views) so identity verification stays razor-sharp!
    for char in updated.characters.values():
        if char.entity_kind == "human" and not char.arcface_centroid:
            ref_candidates = [
                char.views[k]
                for k in ("closeup_front", "closeup_3q_left", "closeup_3q_right")
                if k in char.views and Path(char.views[k]).exists()
            ]
            if ref_candidates:
                centroid = face_gate.compute_centroid(ref_candidates[:1])
                if centroid:
                    char.arcface_centroid = centroid

    keyframes_by_shot: dict[str, Path] = {}
    ordered_pairs: list[tuple[ShotSpec, Path]] = []

    for shot in updated.shots:
        dest = kf_dir / f"{shot.id}.png"
        scene = updated.scenes[shot.scene_id]
        active_kf_unet = (
            preflight.resolved_models.get("h3_image_unet", cfg.keyframe.h3_image_unet)
            if cfg.keyframe.backend == "minimax_h3_image"
            else preflight.resolved_models["qwen_edit_unet"]
        )
        char_view_shas: list[str] = []
        for cid in shot.character_ids[:2]:
            c_obj = updated.characters[cid]
            is_hid = cid in shot.hidden_face_ids
            if (
                cfg.keyframe.backend == "minimax_h3_image"
                and not is_hid
                and "closeup_front" in c_obj.views
                and Path(c_obj.views["closeup_front"]).exists()
            ):
                vp: str | None = c_obj.views["closeup_front"]
            else:
                _, vp = c_obj.resolve_view_asset(shot.framing, shot.camera_angle, hidden_face=is_hid)
            if vp and Path(vp).exists():
                char_view_shas.append(sha256_file(vp))
        spatial_anchor_p = (
            keyframes_by_shot.get(shot.spatial_anchor_from_shot_id)
            if shot.spatial_anchor_from_shot_id
            else None
        )
        plate_sha = (
            sha256_file(spatial_anchor_p)
            if spatial_anchor_p is not None and spatial_anchor_p.exists()
            else (
                sha256_file(scene.plate_image)
                if scene.plate_image and Path(scene.plate_image).exists()
                else None
            )
        )
        digest = compute_stage_digest(
            {
                "shot_id": shot.id,
                "backend": cfg.keyframe.backend,
                "scene_plate_sha": plate_sha,
                "spatial_anchor_from": shot.spatial_anchor_from_shot_id,
                "char_view_shas": char_view_shas,
                "chars": shot.character_ids,
                "hidden": sorted(effective_hidden_face_ids(shot)),
                "two_shot_staging": shot.two_shot_staging,
                "framing": shot.framing,
                "angle": shot.camera_angle,
                "action": shot.blocking_and_action,
                "light_override": shot.lighting_override,
                "seed": shot.seed,
                "unet": active_kf_unet,
            }
        )
        if manifest.is_fresh("s3_keyframe", shot.id, digest) and dest.exists():
            keyframes_by_shot[shot.id] = dest
            ordered_pairs.append((shot, dest))
        else:
            # Note: `bounded_carry` shots also synthesize a clean anchor keyframe upfront so the Storyboard
            # Contact Sheet is 100% complete AND Stage 4 has an instant fallback if carry photometrics drift!
            _, metrics = synthesize_single_shot_keyframe(
                shot,
                updated,
                cfg,
                preflight,
                client,
                dest,
                carry_frame_candidate=None,
                spatial_anchor_path=spatial_anchor_p,
                ocr_gate=text_gate,
                id_gate=face_gate,
            )
            keyframes_by_shot[shot.id] = dest
            ordered_pairs.append((shot, dest))
            manifest.upsert(
                ArtifactRecord(
                    stage="s3_keyframe",
                    item_id=shot.id,
                    input_digest=digest,
                    status="ok",
                    artifact_path=str(dest),
                    artifact_sha256=sha256_file(dest),
                    metrics=metrics,
                )
            )
            manifest.save(run_dir / "run_manifest.json")

        # Synthesize tripod-locked `<shot_id>_tail.png` ONLY when legacy dual-guide locking is active
        if (
            cfg.h3.lock_tail_frame_scale
            and cfg.h3.visual_guide_mode != "none"
            and not _INTENTIONAL_ZOOM_RE.search(shot.camera_move)
        ):
            tail_dest = kf_dir / f"{shot.id}_tail.png"
            tail_digest = compute_stage_digest(
                {"shot_id": shot.id, "opening_sha": sha256_file(dest), "backend": cfg.keyframe.backend}
            )
            if not (manifest.is_fresh("s3_tail_anchor", shot.id, tail_digest) and tail_dest.exists()):
                _, tail_metrics = synthesize_tail_scale_anchor(
                    shot,
                    updated,
                    cfg,
                    preflight,
                    client,
                    dest,
                    tail_dest,
                    ocr_gate=text_gate,
                    id_gate=face_gate,
                    vlm_director=vlm_director,
                )
                manifest.upsert(
                    ArtifactRecord(
                        stage="s3_tail_anchor",
                        item_id=shot.id,
                        input_digest=tail_digest,
                        status="ok",
                        artifact_path=str(tail_dest),
                        artifact_sha256=sha256_file(tail_dest),
                        metrics=tail_metrics,
                    )
                )
                manifest.save(run_dir / "run_manifest.json")

    if ordered_pairs:
        render_storyboard_contact_sheet(ordered_pairs, kf_dir / "storyboard_sheet.png")

    if cfg.comfy.free_vram_on_stage_switch:
        client.free_vram()
    return updated, keyframes_by_shot
