"""Stage 0 orchestrator: scene empty plates & 6-view logo-free character reference sets."""

from __future__ import annotations

from pathlib import Path

from ..comfy.client import ComfyHttpClient
from ..comfy.preflight import PreflightReport
from ..config import HydraConfig
from ..schema.assets import ViewType
from ..schema.episode import HydraEpisodeSpec
from ..schema.manifest import ArtifactRecord, RunManifest, compute_stage_digest, sha256_file
from ..workflows.asset_bootstrap import build_character_view_workflow, build_scene_plate_workflow
from ..workflows.h3_image_assets import (
    build_h3_image_character_view_workflow,
    build_h3_image_scene_plate_workflow,
)

CANONICAL_VIEWS: tuple[ViewType, ...] = (
    "closeup_front",
    "closeup_3q_left",
    "closeup_3q_right",
    "medium_front",
    "full_body",
    "back_only",
)


def run_stage0_assets(
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    preflight: PreflightReport,
    client: ComfyHttpClient,
    run_dir: Path,
    manifest: RunManifest,
) -> HydraEpisodeSpec:
    """Ensure every scene has a 9:16 empty plate and every human character has clean multi-view refs."""
    updated = spec.model_copy(deep=True)
    plates_dir = run_dir / "s0_assets" / "plates"
    chars_dir = run_dir / "s0_assets" / "characters"
    plates_dir.mkdir(parents=True, exist_ok=True)
    chars_dir.mkdir(parents=True, exist_ok=True)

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
    img_w = cfg.keyframe.h3_image_width if use_h3_img else cfg.render.width
    img_h = cfg.keyframe.h3_image_height if use_h3_img else cfg.render.height
    img_steps = cfg.keyframe.h3_image_steps if use_h3_img else cfg.keyframe.steps

    # 1. Scene plates (skip synthesis if user already supplied an existing local plate file)
    for idx, scene in enumerate(updated.scenes.values()):
        if scene.plate_image and Path(scene.plate_image).exists():
            continue
        dest = plates_dir / f"{scene.id}.png"
        digest = compute_stage_digest(
            {
                "scene_id": scene.id,
                "backend": cfg.keyframe.backend,
                "env": scene.environment_anchor,
                "light": scene.lighting_rig.model_dump(),
                "unet": qwen_unet,
                "size": [img_w, img_h],
            }
        )
        if manifest.is_fresh("s0_assets", f"plate:{scene.id}", digest) and dest.exists():
            scene.plate_image = str(dest)
            continue

        if use_h3_img:
            wf = build_h3_image_scene_plate_workflow(
                scene,
                unet_name=qwen_unet,
                clip_name=qwen_clip,
                vae_name=qwen_vae,
                width=img_w,
                height=img_h,
                steps=img_steps,
                seed=cfg.render.seed_base + idx * 13,
                filename_prefix=f"hydra/plates/{scene.id}",
            )
        else:
            wf = build_scene_plate_workflow(
                scene,
                unet_name=qwen_unet,
                clip_name=qwen_clip,
                vae_name=qwen_vae,
                width=img_w,
                height=img_h,
                steps=img_steps,
                cfg=cfg.keyframe.cfg,
                seed=cfg.render.seed_base + idx * 13,
                filename_prefix=f"hydra/plates/{scene.id}",
            )
        pid = client.queue_prompt(wf)
        hist = client.wait_for_history(pid)
        outputs = client.extract_output_files(hist)
        if not outputs:
            raise RuntimeError(f"ComfyUI returned no output image for scene plate {scene.id}")
        client.download_output(outputs[0], dest)
        scene.plate_image = str(dest)
        manifest.upsert(
            ArtifactRecord(
                stage="s0_assets",
                item_id=f"plate:{scene.id}",
                input_digest=digest,
                status="ok",
                artifact_path=str(dest),
                artifact_sha256=sha256_file(dest),
            )
        )
        manifest.save(run_dir / "run_manifest.json")

    # 2. Human character reference views (synthesize only views actually needed by episode shots,
    # always starting with `closeup_front` as canonical identity anchor, and sharing `closeup_front`
    # across sibling wardrobe variants that share the same `character_key`!)
    needed_views_by_char: dict[str, list[ViewType]] = {}
    for shot in updated.shots:
        for cid in shot.character_ids:
            char_obj = updated.characters.get(cid)
            if not char_obj or char_obj.entity_kind != "human":
                continue
            bucket = needed_views_by_char.setdefault(cid, ["closeup_front"])
            req_view = char_obj.select_best_view_type(
                shot.framing,
                shot.camera_angle,
                hidden_face=(cid in shot.hidden_face_ids),
            )
            if req_view not in bucket:
                bucket.append(req_view)

    anchor_remote_by_char_key: dict[str, str] = {}

    for c_idx, char in enumerate(updated.characters.values()):
        if char.entity_kind != "human" or char.id not in needed_views_by_char:
            continue
        cdir = chars_dir / char.id
        cdir.mkdir(parents=True, exist_ok=True)

        base_remote: str | None = None
        if char.legacy_ref_image and Path(char.legacy_ref_image).exists():
            base_remote = client.upload_input_asset(char.legacy_ref_image, category="char_seeds")
        elif "closeup_front" in char.views and Path(char.views["closeup_front"]).exists():
            base_remote = client.upload_input_asset(char.views["closeup_front"], category="char_seeds")
        elif char.character_key and char.character_key in anchor_remote_by_char_key:
            base_remote = anchor_remote_by_char_key[char.character_key]

        for v_idx, vt in enumerate(needed_views_by_char[char.id]):
            existing = char.views.get(vt)
            if existing and Path(existing).exists():
                if base_remote is None and vt == "closeup_front":
                    base_remote = client.upload_input_asset(existing, category="char_seeds")
                continue

            dest = cdir / f"{vt}.png"
            digest = compute_stage_digest(
                {
                    "char_id": char.id,
                    "view": vt,
                    "face": char.face_hair_anchor,
                    "upper": char.upper_garment_anchor,
                    "lower": char.lower_garment_anchor,
                    "base_remote": base_remote,
                    "unet": qwen_unet,
                }
            )
            if manifest.is_fresh("s0_assets", f"char:{char.id}:{vt}", digest) and dest.exists():
                char.views[vt] = str(dest)
                if base_remote is None and vt == "closeup_front":
                    base_remote = client.upload_input_asset(dest, category="char_seeds")
                if vt == "closeup_front" and char.character_key and char.character_key not in anchor_remote_by_char_key:
                    anchor_remote_by_char_key[char.character_key] = base_remote or client.upload_input_asset(
                        dest, category="char_seeds"
                    )
                continue

            if use_h3_img:
                wf = build_h3_image_character_view_workflow(
                    char,
                    vt,
                    unet_name=qwen_unet,
                    clip_name=qwen_clip,
                    vae_name=qwen_vae,
                    base_ref_remote=base_remote,
                    width=img_w,
                    height=img_h,
                    steps=img_steps,
                    seed=cfg.render.seed_base + 1000 + c_idx * 97 + v_idx,
                    filename_prefix=f"hydra/chars/{char.id}_{vt}",
                )
            else:
                wf = build_character_view_workflow(
                    char,
                    vt,
                    unet_name=qwen_unet,
                    clip_name=qwen_clip,
                    vae_name=qwen_vae,
                    base_ref_remote=base_remote,
                    width=img_w,
                    height=img_h,
                    steps=img_steps,
                    cfg=cfg.keyframe.cfg,
                    seed=cfg.render.seed_base + 1000 + c_idx * 97 + v_idx,
                    filename_prefix=f"hydra/chars/{char.id}_{vt}",
                )
            pid = client.queue_prompt(wf)
            hist = client.wait_for_history(pid)
            outputs = client.extract_output_files(hist)
            if not outputs:
                raise RuntimeError(f"ComfyUI returned no image for character {char.id} view {vt}")
            client.download_output(outputs[0], dest)
            char.views[vt] = str(dest)

            if base_remote is None and vt == "closeup_front":
                base_remote = client.upload_input_asset(dest, category="char_seeds")
            if vt == "closeup_front" and char.character_key and char.character_key not in anchor_remote_by_char_key:
                anchor_remote_by_char_key[char.character_key] = base_remote or client.upload_input_asset(
                    dest, category="char_seeds"
                )

            manifest.upsert(
                ArtifactRecord(
                    stage="s0_assets",
                    item_id=f"char:{char.id}:{vt}",
                    input_digest=digest,
                    status="ok",
                    artifact_path=str(dest),
                    artifact_sha256=sha256_file(dest),
                )
            )
            manifest.save(run_dir / "run_manifest.json")

    if cfg.comfy.free_vram_on_stage_switch and preflight.tts_backend == "comfy_t8":
        client.free_vram()
    return updated
