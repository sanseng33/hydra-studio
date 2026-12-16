"""MiniMax H3 Official Multi-Modal `<Subject N>` + `<Picture 1>` + `<Audio 1>` + `<d>` Compiler.

Enforces four core production invariants:
1. Pure Keyframe I2VA by default (`ref_card_char_ids=set()`): binds `<Subject 1..2>` directly to
   `<Picture 1>` without frontal Stage 0 mugshot `<Picture 2..3>` cards;
2. Strict Framing-Scale & Focal-Length Lock (`防突然推进/缓慢怼脸`):
   - Never emits a conflicting Stage-4 framing label (`面部特写` / `中景`) when `<Picture 1>` already
     defines the exact shot composition;
   - Locks constant focal length and subject-to-frame scale (`定焦稳固机位`) and bans `zoom in / dolly in`
     in NAG negative conditioning whenever `camera_move` does not explicitly request a push/pull;
   - Gates macro skin words (`visible pores / vellus hair / 毛孔绒毛`) strictly to `ecu` shots so medium
     and full shots are never pulled into facial close-ups to render cheek pores;
3. Action-Through-Dialogue (`边演边说`) choreography & Cinema Fourth-Wall off-axis eye-lines;
4. Explicit `<d>[Language] ...</d>` speech tokens (`151669`/`151670`) locked to Stage 2 windows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..schema.assets import CharacterSpec, SceneSpec
from ..schema.episode import ShotSpec
from ..workflows.keyframe_qwen2511 import FRAMING_CN_LABELS

_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CLAUSE_SPLIT_RE = re.compile(r"[，；;]+")
_INTENTIONAL_ZOOM_RE = re.compile(r"推|拉|变焦|靠近|zoom|dolly\s*in|push\s*in|pull\s*back", re.IGNORECASE)
_MACRO_PORE_RE = re.compile(
    r"(?:近看可见)?(?:细腻|细微|细小|粗大|真实)?毛孔(?:纹理|皮肤)?|(?:面颊|嘴角)?(?:极细|细)?绒毛|"
    r"with\s+(?:natural\s+)?(?:visible|fine)\s+pores(?:\s+and\s+fine\s+vellus\s+hair)?|"
    r"visible\s+pores|fine\s+vellus\s+(?:peach\s+fuzz|hair)",
    re.IGNORECASE,
)
_WIDE_SHOT_MICRO_FACE_RE = re.compile(
    r"一滴眼泪顺着[^，。；]*滑落|眼角渗出泪珠|顺着苍白脸颊滑落|长睫[^，。；]*|睫毛[^，。；]*|"
    r"瞳孔(?:猛然|剧烈|骤)?(?:收缩|缩)|眉头随话语层层拧紧|下颌紧绷|轻微眨眼|自然眨眼",
)

ZOOM_CREEP_NEGATIVE_BAN = (
    ", camera zoom in, dolly in, camera push-in, creeping zoom into face, sudden close-up crop, "
    "extreme facial macro, focal length drift, 镜头推近, 缓慢拉近脸部特写, 突然怼脸放大, 景别跳切"
)

EMPTY_SHOT_NO_HUMAN_NEGATIVE_BAN = (
    ", person, human, man, woman, doctor, nurse, pedestrian, silhouette, face, hand, figure walking into frame, "
    "人物, 人脸, 陌生人, 医生, 护士, 闯入镜头, 阴影人影"
)


@dataclass(frozen=True)
class CompiledH3Prompt:
    positive_prompt: str
    negative_prompt: str
    attach_ref_audio: bool
    subject_slot_map: dict[str, int]  # char_id -> Subject index (1 or 2)


def _language_tag_for_line(text: str) -> str:
    return "Chinese" if _HAS_CJK_RE.search(text) else "English"


def _sanitize_spoken_line_for_d_tag(text: str) -> str:
    cleaned = text.replace("“", "").replace("”", "").replace('"', "").replace("「", "").replace("」", "")
    cleaned = cleaned.replace("……", "，").replace("...", ", ").replace("——", "，").replace("--", ", ")
    return cleaned.strip()


def _filter_macro_skin_terms(desc: str, framing: str) -> str:
    """Strip extreme macro pore/vellus-hair words on non-ECU shots so DiT doesn't zoom in to draw pores."""
    if framing == "ecu":
        return desc
    cleaned = _MACRO_PORE_RE.sub("自然真实肤质", desc)
    cleaned = re.sub(r"(?:自然真实肤质[与和、，,\s]*)+", "自然真实肤质，", cleaned)
    cleaned = re.sub(r"，\s*，", "，", cleaned)
    return cleaned.strip(" ，,")


def _filter_wide_shot_micro_face_cues(action_text: str, framing: str) -> str:
    """On non-closeup (`ls`/`fs`/`ms`/`mcu`) shots, replace microscopic eyelash/teardrop/pupil cues
    with body/posture acting so H3 does not dolly into a facial close-up to render tiny organ details."""
    if framing in ("ecu", "cu"):
        return action_text
    cleaned = _WIDE_SHOT_MICRO_FACE_RE.sub("神态自然微变", action_text)
    cleaned = re.sub(r"(?:神态自然微变[，、\s]*)+", "神态自然微变，", cleaned)
    return cleaned.strip(" ，")


def _distribute_blocking_across_turns(blocking: str, n_turns: int) -> list[str]:
    """Split shot-level `blocking_and_action` across speaking turns so actors move WHILE speaking."""
    clauses = [c.strip(" 。！") for c in _CLAUSE_SPLIT_RE.split(blocking) if c.strip(" 。！")]
    if not clauses:
        return ["伴随自然的头部微转、眼神交流与手部微动作"] * max(1, n_turns)
    if n_turns <= 1 or len(clauses) == 1:
        joined = "，".join(clauses)
        return [joined] * max(1, n_turns)

    buckets: list[list[str]] = [[] for _ in range(n_turns)]
    for idx, cl in enumerate(clauses):
        buckets[min(idx, n_turns - 1)].append(cl)
    for b_idx in range(n_turns):
        if not buckets[b_idx]:
            buckets[b_idx].append(clauses[-1])
    return ["，".join(b) for b in buckets]


def compile_h3_omniref_prompt(
    shot: ShotSpec,
    scene: SceneSpec,
    characters_on_screen: list[CharacterSpec],
    *,
    include_verbatim_d_tag: bool = True,
    realism_triggers: list[str] | None = None,
    cinematic_realism: bool = False,
    ref_card_char_ids: set[str] | None = None,
    strict_constant_focal_length: bool = False,
) -> CompiledH3Prompt:
    """Compile positive & negative prompts and audio-attachment decision for `MiniMaxH3ReferenceToVideo`."""
    if shot.timeline is None:
        raise ValueError(f"Shot {shot.id} must have a resolved `timeline` before compiling H3 prompt")

    mode = shot.audio_mode
    attach_audio = mode in ("onscreen_dialogue", "alternating_dialogue")
    grid_sec = shot.timeline.grid_duration_sec
    card_ids = ref_card_char_ids if ref_card_char_ids is not None else set()
    allow_zoom = (not strict_constant_focal_length) and bool(_INTENTIONAL_ZOOM_RE.search(shot.camera_move))

    subject_map: dict[str, int] = {}
    subj_def_lines = [
        f"<Picture 1> is the exact master composition frame of [Shot 1] in {scene.label} ({scene.environment_anchor})."
    ]
    if allow_zoom:
        retention_lines = [
            (
                "<Picture 1> ([Shot 1] opening frame): scene_and_actors_preserved - start directly from <Picture 1>'s "
                "exact actors, wardrobe, lighting, and spatial blocking, evolving their posture and eye-lines fluidly."
            )
        ]
    else:
        retention_lines = [
            (
                "<Picture 1> ([Shot 1] master frame): framing_scale_and_actors_locked - strictly maintain <Picture 1>'s "
                "exact stationary tripod position, constant prime focal length, fixed framing boundaries, furniture/room "
                "visible area, subject-to-frame scale, and actor identities from 0.00s to the final frame."
            )
        ]

    next_pic_slot = 2
    for idx, char in enumerate(characters_on_screen[:2], start=1):
        subject_map[char.id] = idx
        is_hidden = char.id in shot.hidden_face_ids
        raw_app = char.appearance_description(shot.framing, hidden_face=is_hidden)
        app = _filter_macro_skin_terms(raw_app, shot.framing)
        if char.id in card_ids:
            pic_idx = next_pic_slot
            next_pic_slot += 1
            if is_hidden:
                subj_def_lines.append(
                    f"<Subject {idx}>（{char.display_name}）in <Picture {pic_idx}>：{app}，仅以背影或肩背入画，面部不朝镜头。"
                )
            else:
                subj_def_lines.append(
                    f"<Subject {idx}>（{char.display_name}）is the character in <Picture {pic_idx}>：{app}。"
                )
            retention_lines.append(
                f"<Subject {idx}>（{char.display_name}，from <Picture {pic_idx}>）: identity_and_wardrobe_preserved - "
                "maintain facial bone structure and outfit while acting naturally inside <Picture 1>'s space."
            )
        else:
            if is_hidden:
                subj_def_lines.append(
                    f"<Subject {idx}>（{char.display_name}，already present in <Picture 1>）：{app}，仅以背影或肩背入画。"
                )
            else:
                subj_def_lines.append(
                    f"<Subject {idx}>（{char.display_name}，the actor already shown in <Picture 1>）：{app}。"
                )
            retention_lines.append(
                f"<Subject {idx}>（{char.display_name}，in <Picture 1>）: natural_in_place_acting - "
                "keep the actor at the exact same stationary camera distance and body scale as <Picture 1>, performing "
                "natural head turns, blinks, breathing, and hand/prop interactions inside the locked tripod frame."
            )

    if attach_audio:
        retention_lines.append(
            "<Audio 1>: fully_copy - synchronize vocal timbre, emotional prosody, breath pauses, and natural lip/jaw articulation."
        )

    light_str = scene.lighting_rig.primary_light
    if shot.lighting_override:
        light_str = f"{light_str}，{shot.lighting_override}"

    if allow_zoom:
        cam_clause = f"运镜采用{shot.camera_move}"
        scale_clause = f"景别为{FRAMING_CN_LABELS[shot.framing]}"
    else:
        if shot.camera_move in ("固定机位", "定焦稳固机位", "") or (
            strict_constant_focal_length and _INTENTIONAL_ZOOM_RE.search(shot.camera_move)
        ):
            cam_clause = "采用重型三脚架定焦固定机位（摄影机位置、定焦镜头焦距与画幅边界全程静止恒定）"
        else:
            # Strip misleading "跟拍" which H3 interprets as dolly-tracking into the speaker's face
            clean_move = shot.camera_move.replace("跟拍", "定焦微呼吸感")
            cam_clause = f"运镜为{clean_move}（定焦镜头原地保持稳定构图与人物占画幅比例恒定）"
        scale_clause = (
            f"景别为{FRAMING_CN_LABELS[shot.framing]}"
            if card_ids
            else "全程严格保持与<Picture 1>完全一致的景别画幅比例与环境露出范围"
        )

    if shot.eyeline_target:
        eyeline_rule = (
            f"视线调度：{shot.eyeline_target}（视线始终锚定在该真实物理目标上，台词结束后顺着情绪自然呼吸收尾，绝不突然僵硬甩头看向无关空处，绝不看镜头）。"
        )
    elif len(characters_on_screen) >= 2:
        if shot.two_shot_staging == "over_bedside":
            eyeline_rule = (
                "视线调度：床边坐立角色保持低头俯视角度，目光始终温柔定格在病枕上卧床角色的眉眼处，绝不抬头平视镜头或看向无关空处。"
            )
        elif shot.two_shot_staging in ("ots_left_to_right", "ots_right_to_left"):
            eyeline_rule = (
                "视线调度：过肩纵深对视，前景角色背侧入画，中景角色目光始终直视前景对手的眼睛交流，绝不偏头看镜头或空处。"
            )
        else:
            eyeline_rule = (
                "视线调度：两位角色保持真实的错位对视交流，目光始终直视对方眼睛或共同注视的物理目标，台词结束后目光自然留在对方脸上，绝不并排朝镜头前45度看空气。"
            )
    elif len(characters_on_screen) == 1:
        eyeline_rule = (
            "视线调度：角色目光始终锁定画内道具或固定方位的画外对手方向，台词结束后目光自然沉静收回或轻眨眼延续情绪，绝不僵硬甩头看向无关方向或镜头。"
        )
    else:
        eyeline_rule = ""

    visual_header = (
        f"[Shot 1] 竖屏9:16真人实拍电影感单镜头，自<Picture 1>自然延续。{scale_clause}，"
        f"{shot.camera_angle}，{cam_clause}。场景位于{scene.environment_anchor}，{light_str}。{eyeline_rule}"
    )

    beat_cam_prefix = ""

    if attach_audio:
        onscreen_turns = [
            t
            for t in shot.dialogue_turns
            if t.delivery == "onscreen" and t.speaker_id in subject_map
        ]
        fallback_beats = _distribute_blocking_across_turns(
            shot.blocking_and_action, len(onscreen_turns)
        )
        timeline_beats: list[str] = []
        first_start = onscreen_turns[0].resolved_start_sec or 0.0
        if first_start > 0.08:
            lead_speaker = subject_map[onscreen_turns[0].speaker_id]
            timeline_beats.append(
                f"0.00s–{first_start:.2f}s：<Subject {lead_speaker}>承接画面动作自然起势、呼吸起伏，目光锁定注视目标"
            )

        for pos, turn in enumerate(onscreen_turns):
            st = turn.resolved_start_sec or 0.0
            en = turn.resolved_end_sec or grid_sec
            subj_no = subject_map[turn.speaker_id]
            lang = _language_tag_for_line(turn.text)
            line_clean = _sanitize_spoken_line_for_d_tag(turn.text)
            emo_hint = f"带着{turn.emotion}的神态，" if turn.emotion else ""
            co_action = _filter_wide_shot_micro_face_cues(
                turn.concurrent_action.strip(" 。")
                if turn.concurrent_action.strip()
                else f"{fallback_beats[pos]}，说话同时伴随自然的头颈微转与身体重心微动",
                shot.framing,
            )

            other_subjs = [no for cid, no in subject_map.items() if cid != turn.speaker_id]
            if other_subjs:
                react_desc = _filter_wide_shot_micro_face_cues(
                    turn.listener_reaction.strip(" 。")
                    if turn.listener_reaction.strip()
                    else f"<Subject {other_subjs[0]}>目光注视<Subject {subj_no}>或手边物件，做出自然姿态与呼吸回应，双唇自然闭合",
                    shot.framing,
                )
                listener_clause = f"（与此同时{react_desc}）"
            else:
                listener_clause = ""

            if include_verbatim_d_tag:
                speech_clause = f"边做动作边自然说出对白 <d>[{lang}] {line_clean}</d>"
            else:
                speech_clause = "边做动作边跟随<Audio 1>节奏自然说话"
            timeline_beats.append(
                f"{st:.2f}s–{en:.2f}s：{beat_cam_prefix}<Subject {subj_no}>{emo_hint}{co_action}，{speech_clause}{listener_clause}"
            )

            if pos + 1 < len(onscreen_turns):
                next_st = onscreen_turns[pos + 1].resolved_start_sec or en
                if next_st - en > 0.08:
                    timeline_beats.append(
                        f"{en:.2f}s–{next_st:.2f}s：对白气口间隙，双方眼神自然交接、轻微眨眼换气"
                    )

        last_end = onscreen_turns[-1].resolved_end_sec or grid_sec
        if grid_sec - last_end > 0.08:
            tail_scale_note = "" if allow_zoom else "保持稳定定焦构图，"
            timeline_beats.append(
                f"{last_end:.2f}s–{grid_sec:.2f}s：话音落下后{tail_scale_note}双唇自然收拢，沿着动作惯性与视线目标自然呼吸延续余韵"
            )
        action_body = "；".join(timeline_beats) + "。"
        soundscape = "自然松弛的真实现场同期戏剧对白、细微衣物摩擦与环境底噪，无任何播音腔念白或多余杂音。"
    elif mode == "offscreen_vo":
        vo_act = _filter_wide_shot_micro_face_cues(shot.blocking_and_action, shot.framing)
        action_body = f"0.00s–{grid_sec:.2f}s：{beat_cam_prefix}{vo_act}。" + (
            "画面内角色双唇自然闭合不说话，伴随真实呼吸起伏与自然视线过渡。" if subject_map else ""
        )
        soundscape = "安静克制的室内外自然环境声，画面内无人开口说话。"
    else:
        sil_act = _filter_wide_shot_micro_face_cues(shot.blocking_and_action, shot.framing)
        mouth_note = "角色双唇自然闭合不说话，肢体动作连贯松弛真实。" if subject_map else ""
        action_body = f"0.00s–{grid_sec:.2f}s：{beat_cam_prefix}{sil_act}。{mouth_note}"
        soundscape = "真实克制的自然环境声效，无任何说话人声。"

    is_empty = not characters_on_screen

    triggers_prefix = ""
    if realism_triggers and not is_empty:
        uniq = [t.strip() for t in realism_triggers if t.strip()]
        if uniq:
            triggers_prefix = ", ".join(uniq) + ". "

    skin_clause_en = (
        "matte unretouched skin texture with visible pores and fine vellus hair"
        if shot.framing == "ecu"
        else "natural matte unretouched human skin tone with zero plastic shine or beauty-filter smoothing"
    )
    lock_clause_en = (
        ""
        if allow_zoom
        else "Locked constant focal length on a static locked-off heavy tripod camera, stationary viewpoint, "
        "and stable composition matching <Picture 1> from start to finish. "
    )

    if is_empty:
        realism_tail = (
            f"Single continuous unbroken empty architectural shot on a static locked-off tripod. {lock_clause_en}"
            f"Shot on ARRI Alexa Mini LF with Cooke S4 35mm prime lens, Kodak Vision3 500T film stock. "
            f"Pure uninhabited atmospheric location with subtle environmental motion only (rain streaks, distant "
            f"window reflections, soft light shimmer), authentic lived-in surfaces and natural shadows."
        )
        extra_neg = (
            ", 3D CGI architectural render, sterile showroom staging, 3D样板间效果图"
            if cinematic_realism
            else ""
        )
    elif cinematic_realism:
        realism_tail = (
            f"Single continuous unbroken camera take with zero internal jump cuts and strict fourth-wall eye-lines "
            f"(actors NEVER look into the camera lens). {lock_clause_en}"
            f"Shot on ARRI Alexa Mini LF with Cooke S4 35mm prime lens, Kodak Vision3 500T film stock. "
            f"Natural candid live-action performance with organic head turns, natural blinks, breathing shoulder motion, "
            f"and tactile prop interaction; {skin_clause_en}; washed natural fabric weave; authentic room contact shadows "
            f"and directional light falloff."
        )
        extra_neg = (
            ", looking at camera, staring into lens, passport photo pose, news anchor stare, stiff talking head, "
            "frozen torso, plastic skin, waxy face, oily forehead shine, airbrushed beauty filter, porcelain doll skin, "
            "3D CGI architectural render, sterile showroom staging, "
            "直视镜头, 盯着摄像机, 证件照站桩, 僵硬播音念稿, 磨皮塑料感, 油光满面, 3D样板间效果图"
        )
    else:
        realism_tail = f"{lock_clause_en}真人实拍自然肢体表演与亚光真实肤色，严守第四面墙不看镜头，纯色净版服装面料，光影稳定连续。"
        extra_neg = ""

    zoom_neg = "" if allow_zoom else ZOOM_CREEP_NEGATIVE_BAN
    empty_face_neg = EMPTY_SHOT_NO_HUMAN_NEGATIVE_BAN if is_empty else ""

    positive = (
        "subject_definitions:\n"
        + "\n".join(subj_def_lines)
        + "\n\nretention_analysis:\n"
        + "\n".join(retention_lines)
        + "\n\ndetailed_description:\n"
        + triggers_prefix
        + visual_header
        + action_body
        + realism_tail
        + f"\n\noverall_soundscape:\n{soundscape}\n\nnon_diegetic_music:\nN/A"
    )
    return CompiledH3Prompt(
        positive_prompt=positive,
        negative_prompt=shot.compiled_negative_prompt() + extra_neg + zoom_neg + empty_face_neg,
        attach_ref_audio=attach_audio,
        subject_slot_map=subject_map,
    )
