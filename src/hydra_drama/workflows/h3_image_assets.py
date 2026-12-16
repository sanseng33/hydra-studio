"""Native 4.2MP 9:16 Photographic Stage 0 & Stage 3 Builders using `MiniMax-H3-Image`.

Eliminates the #1 upstream source of AI plastic/showroom look (`Qwen-Image-Edit-2511` T2I):
- Uses `MiniMaxH3ImageConditioning` + `minimax_h3_image_pruned_int8_convrot` at native 4.2MP
  (`1536x2752`, 6 steps, CFG 1.0, `euler` + `simple`);
- Replaces sterile grey studio beauty lighting and symmetrical CGI room staging with raw 35mm
  ARRI/Cooke documentary photography, natural window light falloff, matte skin pores, vellus hair,
  washed fabric weave, and lived-in architectural imperfections.
"""

from __future__ import annotations

from typing import Any

from ..schema.assets import CharacterSpec, FramingType, SceneSpec, ViewType
from ..schema.episode import ShotSpec
from .keyframe_qwen2511 import FRAMING_CN_LABELS

FRAMING_EN_SPECS: dict[FramingType, str] = {
    "ecu": "extreme macro close-up tightly framing eyes and nose bridge",
    "cu": "collarbone-and-shoulders-up close-up portrait (chest, waist, and hands below chest strictly out of frame)",
    "mcu": "mid-chest-up medium close-up (cropped cleanly at mid-chest/ribcage, waist and legs out of frame)",
    "ms": "waist-up standard medium shot (cropped cleanly at waist/hip level, legs and shoes strictly out of frame)",
    "mfs": "knee-up medium full shot (cropped around knees)",
    "fs": "head-to-toe full-body shot showing complete standing/seated figure",
    "ws": "wide environmental establishing shot with small human figures in spacious room/landscape",
    "empty": "empty architectural/environmental shot with zero human figures",
}

PHOTO_VIEW_DIRECTIVES: dict[ViewType, str] = {
    "closeup_front": (
        "Vertical 9:16 candid 35mm film casting portrait from chest and shoulders up, eye-level camera, "
        "head angled subtly 10-15 degrees off-axis with natural eye-line directed slightly past the lens "
        "(strictly NOT staring into the camera barrel), relaxed candid posture, soft overcast side window light "
        "against an out-of-focus matte warm-grey plaster wall"
    ),
    "closeup_3q_left": (
        "Vertical 9:16 candid 35mm film casting portrait from chest up, three-quarter left profile "
        "(turned 40 degrees toward camera-left, eye-line toward off-screen left partner), consistent jawline "
        "and nose bridge, soft directional side window light against an out-of-focus matte plaster wall"
    ),
    "closeup_3q_right": (
        "Vertical 9:16 candid 35mm film casting portrait from chest up, three-quarter right profile "
        "(turned 40 degrees toward camera-right, eye-line toward off-screen right partner), consistent jawline "
        "and nose bridge, soft directional side window light against an out-of-focus matte plaster wall"
    ),
    "medium_front": (
        "Vertical 9:16 candid 35mm film waist-up medium portrait, relaxed natural mid-scene posture with "
        "eye-line directed 15 degrees off-camera (never staring into the lens), soft directional window light "
        "against an out-of-focus matte plaster wall"
    ),
    "full_body": (
        "Vertical 9:16 candid 35mm film full-body portrait from head to shoes, relaxed natural weight-shifted "
        "stance with off-camera eye-line, soft directional daylight against a neutral matte architectural wall"
    ),
    "back_only": (
        "Vertical 9:16 candid 35mm film rear-view portrait from behind, subject facing away from camera, "
        "face completely out of view, showing back of hair and garment drape"
    ),
}

ANTI_PLASTIC_SKIN_AND_CLOTH_EN = (
    "Shot on 35mm Kodak Vision3 500T film with Cooke S4 50mm lens, f/2.2. Authentic unretouched human skin "
    "with matte finish, visible pores, fine vellus peach fuzz, subtle natural skin tone variation, "
    "diffuse reflection with zero oily plastic shine or beauty-filter smoothing. "
    "Garments show tangible washed cotton/wool weave, natural lived-in creases, and gravity drape, "
    "solid plain unbranded fabric with zero logos, zero text, zero watermarks."
)

ANTI_CGI_ROOM_EN = (
    "Shot on ARRI Alexa Mini LF with Cooke S4 35mm lens, natural 35mm film grain, subtle highlight roll-off. "
    "Authentic lived-in real-world location photography (NOT a 3D architectural render or showroom): "
    "tangible surface micro-scratches, natural wood grain, faint everyday wear, realistic contact shadows "
    "and deep ambient occlusion in corners, natural directional light falloff, zero symmetrical staging, "
    "zero people, zero text, zero signage, zero watermarks."
)


def _build_h3_image_graph(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    filename_prefix: str,
    ref_remotes: list[str] | None = None,
) -> dict[str, Any]:
    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
    }

    cond_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": prompt,
        "width": int(width),
        "height": int(height),
    }
    for idx, remote in enumerate(ref_remotes or []):
        load_id = f"2{idx}"
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": remote}}
        cond_inputs[f"images.image_{idx}"] = [load_id, 0]

    graph["5"] = {"class_type": "MiniMaxH3ImageConditioning", "inputs": cond_inputs}
    graph["6"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}}
    graph["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["5", 0],
            "negative": ["6", 0],
            "latent_image": ["5", 1],
            "denoise": 1.0,
        },
    }
    graph["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}}
    graph["9"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix},
    }
    return graph


def build_h3_image_scene_plate_workflow(
    scene: SceneSpec,
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    width: int = 1536,
    height: int = 2752,
    steps: int = 6,
    seed: int = 1001,
    filename_prefix: str = "hydra/plates_h3img/plate",
) -> dict[str, Any]:
    prompt = (
        f"Vertical 9:16 empty live-action film location plate (strictly empty room/environment, no people, "
        f"no human figures). Location details: {scene.environment_anchor}. "
        f"Lighting setup: {scene.lighting_rig.primary_light}. {ANTI_CGI_ROOM_EN}"
    )
    return _build_h3_image_graph(
        unet_name=unet_name,
        clip_name=clip_name,
        vae_name=vae_name,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        filename_prefix=filename_prefix,
    )


def build_h3_image_character_view_workflow(
    character: CharacterSpec,
    view_type: ViewType,
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    base_ref_remote: str | None = None,
    width: int = 1536,
    height: int = 2752,
    steps: int = 6,
    seed: int = 2001,
    filename_prefix: str = "hydra/chars_h3img/view",
) -> dict[str, Any]:
    directive = PHOTO_VIEW_DIRECTIVES[view_type]
    hidden = view_type == "back_only"
    framing_hint = "fs" if view_type in ("full_body", "back_only") else "cu"
    appearance = character.appearance_description(framing_hint, hidden_face=hidden)

    if base_ref_remote:
        prompt = (
            f"Keep the exact same real human actor from <Picture 1>, preserving identical bone structure, "
            f"facial features, age, hair, and natural matte skin texture. {directive}. "
            f"Subject & wardrobe details: {appearance}. {ANTI_PLASTIC_SKIN_AND_CLOTH_EN}"
        )
        refs = [base_ref_remote]
    else:
        prompt = (
            f"{directive}. Real unretouched East Asian film actor: {appearance}. "
            f"{ANTI_PLASTIC_SKIN_AND_CLOTH_EN}"
        )
        refs = None

    return _build_h3_image_graph(
        unet_name=unet_name,
        clip_name=clip_name,
        vae_name=vae_name,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        filename_prefix=filename_prefix,
        ref_remotes=refs,
    )


def build_h3_image_keyframe_workflow(
    *,
    shot: ShotSpec,
    scene: SceneSpec,
    plate_remote: str,
    char_refs_remote: list[tuple[CharacterSpec, str, bool]],
    unet_name: str,
    clip_name: str,
    vae_name: str,
    width: int = 1536,
    height: int = 2752,
    steps: int = 6,
    seed: int,
    filename_prefix: str,
) -> dict[str, Any]:
    framing_desc = FRAMING_CN_LABELS[shot.framing]
    framing_en = FRAMING_EN_SPECS[shot.framing]
    light_clause = scene.lighting_rig.primary_light
    if shot.lighting_override:
        light_clause = f"{light_clause}, {shot.lighting_override}"

    refs = [plate_remote]
    if not char_refs_remote:
        prompt = (
            f"Edit <Picture 1> into a vertical 9:16 live-action 35mm cinema frame ({framing_en}; {framing_desc}, {shot.camera_angle}). "
            f"Scene action & staging: {shot.blocking_and_action}. Lighting: {light_clause}. {ANTI_CGI_ROOM_EN}"
        )
    else:
        staging = shot.two_shot_staging
        if len(char_refs_remote) >= 2 and staging == "auto":
            staging = "diagonal_depth"

        char_clauses: list[str] = []
        for idx, (char, ref_remote, is_hidden) in enumerate(char_refs_remote[:2], start=2):
            refs.append(ref_remote)
            app = char.appearance_description(shot.framing, hidden_face=is_hidden)
            is_left_slot = idx == 2
            if is_hidden or (staging == "ots_left_to_right" and is_left_slot) or (
                staging == "ots_right_to_left" and not is_left_slot
            ):
                side = "left foreground edge" if is_left_slot else "right foreground edge"
                face_dir = "deep-right toward the midground partner" if is_left_slot else "deep-left toward the midground partner"
                char_clauses.append(
                    f"place {char.display_name} from <Picture {idx}> ({app}) in the {side} as an over-the-shoulder "
                    f"foreground anchor seen from behind (back of head and shoulder softly out of focus, facing {face_dir}, "
                    f"face turned away from camera)"
                )
            elif len(char_refs_remote) >= 2:
                if staging == "ots_left_to_right":
                    pos_hint = (
                        "in the right midground facing 20-30 degrees camera-left, looking straight across into the "
                        "foreground-left partner's eyes"
                    )
                elif staging == "ots_right_to_left":
                    pos_hint = (
                        "in the left midground facing 20-30 degrees camera-right, looking straight across into the "
                        "foreground-right partner's eyes"
                    )
                elif staging == "over_bedside":
                    pos_hint = (
                        "seated/standing higher on the left side leaning gently forward with head tilted clearly "
                        "downward 30-45 degrees looking directly down at the lying partner's face on the pillow"
                        if is_left_slot
                        else "lying resting on the pillow on the lower right side of the frame"
                    )
                elif staging == "profile_face_to_face":
                    pos_hint = (
                        "on the left half turned 75-90 degrees in true right-facing profile looking straight across "
                        "into the right partner's eyes"
                        if is_left_slot
                        else "on the right half turned 75-90 degrees in true left-facing profile looking straight across "
                        "into the left partner's eyes"
                    )
                else:  # diagonal_depth (staggered foreground/background depth so sightlines truly meet!)
                    pos_hint = (
                        "closer to the camera in the left foreground turned 75-88 degrees inward to camera-right, "
                        "facing deep-right directly into the midground partner's eyes"
                        if is_left_slot
                        else "one step deeper in the right midground angled 20-35 degrees camera-left, looking "
                        "directly forward-left into the foreground-left partner's eyes"
                    )
                char_clauses.append(
                    f"place the exact same real human actor from <Picture {idx}> ({char.display_name}, {pos_hint}), "
                    f"strictly preserving <Picture {idx}>'s exact facial bone structure, eye shape, nose bridge, "
                    f"hairstyle, and exact age (zero face blending or age drift between subjects!), dressed in {app}"
                )
            else:
                char_clauses.append(
                    f"place the exact same real human actor from <Picture {idx}> ({char.display_name}, in natural "
                    f"off-axis angle), strictly preserving <Picture {idx}>'s exact facial bone structure, eye shape, "
                    f"nose bridge, hairstyle, and exact age, dressed in {app}"
                )
        joined = "; ".join(char_clauses)
        if shot.eyeline_target:
            gaze_rule = (
                f"Strict 3D eye-line geometry: {shot.eyeline_target}. Eyes and head orientation MUST physically "
                f"align with that target in 3D space (never standing side-by-side staring 45 degrees toward camera)."
            )
        elif len(char_refs_remote) >= 2:
            if staging in ("ots_left_to_right", "ots_right_to_left"):
                gaze_rule = (
                    "Strict 3D over-the-shoulder eye-line: midground actor's eyes lock directly onto the foreground "
                    "partner's eyes across the depth axis (foreground partner is seen from behind; zero side-by-side "
                    "poster pose, never staring into the camera lens)."
                )
            elif staging == "over_bedside":
                gaze_rule = (
                    "Strict 3D vertical bedside eye-line: the seated/standing actor's head is pitched clearly downward "
                    "(30-45 degrees down) with eyes locked directly onto the lying patient's face on the pillow below "
                    "(never level-headed staring forward past the lens)."
                )
            elif staging == "profile_face_to_face":
                gaze_rule = (
                    "Strict 3D face-to-face eye-line: both actors turn 75-90 degrees inward facing each other eye-to-eye "
                    "across the frame (authentic profile eye contact, zero 45-degree camera-facing poster stare)."
                )
            else:
                gaze_rule = (
                    "Strict 3D diagonal-depth eye-line: foreground-left actor stands closer to camera turned 75-88 "
                    "degrees right looking deep-right at the midground-right actor, while the midground-right actor "
                    "looks directly forward-left into the foreground actor's eyes (staggered depth, zero shoulder-to-shoulder "
                    "45-degree camera-facing poster stare)."
                )
        else:
            gaze_rule = (
                "Eye-line & fourth-wall rule: actor's eye-line is directed naturally toward an off-screen partner or "
                "physical prop, strictly never staring straight into the camera lens."
            )
        skin_cloth_en = (
            ANTI_PLASTIC_SKIN_AND_CLOTH_EN
            if shot.framing in ("ecu", "cu")
            else (
                "Shot on 35mm Kodak Vision3 500T film with Cooke S4 35mm lens. Authentic unretouched matte human skin "
                "tone with zero oily plastic shine or beauty-filter smoothing; garments show tangible washed cotton/wool "
                "weave and natural creases, plain unbranded fabric with zero logos, zero text, zero watermarks."
            )
        )
        prompt = (
            f"Vertical 9:16 live-action 35mm film still in the exact location of <Picture 1>. "
            f"Strict framing & crop: {framing_en} ({framing_desc}, {shot.camera_angle}). "
            f"In <Picture 1>'s space, {joined}. Candid mid-action staging: {shot.blocking_and_action}, "
            f"lips naturally closed or subtly poised before speaking. {gaze_rule} "
            f"Relight skin and clothing physically to match <Picture 1>'s directional environment light ({light_clause}) "
            f"with authentic contact shadows and ambient occlusion where subjects touch furniture. "
            f"{skin_cloth_en}"
        )

    return _build_h3_image_graph(
        unet_name=unet_name,
        clip_name=clip_name,
        vae_name=vae_name,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        filename_prefix=filename_prefix,
        ref_remotes=refs,
    )


def build_h3_image_tail_anchor_workflow(
    *,
    shot: ShotSpec,
    scene: SceneSpec,
    opening_keyframe_remote: str,
    char_refs_remote: list[tuple[CharacterSpec, str, bool]],
    unet_name: str,
    clip_name: str,
    vae_name: str,
    width: int = 1536,
    height: int = 2752,
    steps: int = 6,
    seed: int,
    filename_prefix: str,
) -> dict[str, Any]:
    """Synthesize a tripod-locked post-dialogue tail keyframe `<shot_id>_tail.png` from `<Picture 1>`.

    Locks 100% identical camera tripod position, focal length, room architecture boundaries, and
    actor-to-frame scale ratio relative to `<Picture 1>`, while advancing ONLY the actor's subtle
    settled end-of-shot reaction beat so dual-guide video rendering (`frame_idx=0` + `frame_idx=-1`)
    has natural forward acting motion with zero camera zoom-in and zero boomerang snap.
    """
    framing_en = FRAMING_EN_SPECS[shot.framing]
    refs = [opening_keyframe_remote]
    id_clauses: list[str] = []
    for idx, (char, ref_remote, is_hidden) in enumerate(char_refs_remote[:2], start=2):
        if is_hidden:
            continue
        refs.append(ref_remote)
        id_clauses.append(
            f"preserve {char.display_name}'s exact facial identity from <Picture {idx}>"
        )
    id_note = (" (" + "; ".join(id_clauses) + ")") if id_clauses else ""

    if not shot.character_ids or shot.framing == "empty":
        end_pose = (
            "keep the exact identical room/street composition and camera framing of <Picture 1> "
            "with only subtle natural ambient lighting continuity"
        )
    elif any("双眼完全紧闭" in shot.blocking_and_action or "昏迷" in shot.blocking_and_action for _ in (0,)):
        end_pose = (
            f"subtle post-dialogue settled beat of ({shot.blocking_and_action}){id_note}: "
            "unconscious patient on pillow keeps eyes strictly shut, bedside speaker settles "
            "head angle by 4-6 degrees with closed lips and emotional gaze on partner"
        )
    else:
        end_pose = (
            f"subtle settled post-dialogue reaction beat following ({shot.blocking_and_action}){id_note}: "
            "gently shift head/gaze angle by 5-8 degrees and relax speaking hands/props into their "
            "natural end-of-line resting position, lips naturally closed after finishing the line, "
            "eye-line strictly off-camera (never looking at the lens)"
        )

    prompt = (
        f"Edit <Picture 1> into the final frame of the exact same locked-tripod cinema shot ({framing_en}). "
        f"CRITICAL GEOMETRY LOCK: 100% preserve <Picture 1>'s exact camera tripod position, lens focal length, "
        f"room walls, doorframes, window edges, furniture pixel coordinates, lighting ({scene.lighting_rig.primary_light}), "
        f"and exact subject body size ratio in the frame (strictly ZERO camera zoom-in, ZERO dolly push-in, "
        f"ZERO close-up re-cropping, ZERO face magnification!). "
        f"Only update the actor's subtle end-of-shot pose in place: {end_pose}."
    )
    return _build_h3_image_graph(
        unet_name=unet_name,
        clip_name=clip_name,
        vae_name=vae_name,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        filename_prefix=filename_prefix,
        ref_remotes=refs,
    )
