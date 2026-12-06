"""MiniMax H3 Official Multi-Modal `<Subject N>` + `<Picture 1>` + `<Audio 1>` + `<d>` Compiler.

Eliminates both "babbling meta-words" AND "stiff passport-stare teleprompter acting":
1. Pure Keyframe I2VA by default (`ref_card_char_ids=set()`): binds `<Subject 1..2>` directly to
   their natural in-scene posture inside `<Picture 1>` (4.2MP Stage 3 keyframe), avoiding frontal
   Stage 0 mugshot `<Picture 2..3>` cards that magnetically pull actors into staring at the lens;
2. Action-Through-Dialogue (`边演边说`) choreography: distributes physical business, prop handling,
   head micro-turns, and active listener reactions *across* the speaking `[start..end]s` windows
   rather than cramming all movement into `0.00–0.35s` and freezing during speech;
3. Strict Cinema Fourth-Wall & 180-Degree Eye-Line Rule: enforces interpersonal gaze (2-shot) or
   20–35 deg off-lens gaze (1-shot), banning direct lens staring in both positive & NAG prompts;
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
) -> CompiledH3Prompt:
    """Compile positive & negative prompts and audio-attachment decision for `MiniMaxH3ReferenceToVideo`."""
    if shot.timeline is None:
        raise ValueError(f"Shot {shot.id} must have a resolved `timeline` before compiling H3 prompt")

    mode = shot.audio_mode
    attach_audio = mode in ("onscreen_dialogue", "alternating_dialogue")
    grid_sec = shot.timeline.grid_duration_sec
    card_ids = ref_card_char_ids if ref_card_char_ids is not None else set()

    subject_map: dict[str, int] = {}
    subj_def_lines = [
        f"<Picture 1> is the opening cinema frame of [Shot 1] in {scene.label} ({scene.environment_anchor})."
    ]
    retention_lines = [
        (
            "<Picture 1> ([Shot 1] opening frame): scene_and_actors_preserved - start directly from <Picture 1>'s "
            "exact actors, wardrobe, lighting, and spatial blocking, letting their body posture, head angles, and "
            "eye-lines evolve fluidly and naturally throughout the take (never snapping to a frontal mugshot pose)."
        )
    ]

    next_pic_slot = 2
    for idx, char in enumerate(characters_on_screen[:2], start=1):
        subject_map[char.id] = idx
        is_hidden = char.id in shot.hidden_face_ids
        app = char.appearance_description(shot.framing, hidden_face=is_hidden)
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
                f"<Subject {idx}>（{char.display_name}，in <Picture 1>）: natural_in_scene_acting - "
                "preserve exact facial identity and outfit from <Picture 1> with organic head movement, blinking, "
                "breathing shoulder motion, and natural off-camera dramatic eye-line."
            )

    if attach_audio:
        retention_lines.append(
            "<Audio 1>: fully_copy - synchronize vocal timbre, emotional prosody, breath pauses, and natural lip/jaw articulation."
        )

    framing_label = FRAMING_CN_LABELS[shot.framing]
    light_str = scene.lighting_rig.primary_light
    if shot.lighting_override:
        light_str = f"{light_str}，{shot.lighting_override}"

    cam_move = shot.camera_move
    if cam_move == "固定机位" and characters_on_screen and shot.framing != "empty":
        cam_move = "克制自然的肩扛微呼吸感机位"

    if shot.eyeline_target:
        eyeline_rule = f"视线调度：{shot.eyeline_target}（严守第四面墙，绝不直视摄影机镜头）。"
    elif len(characters_on_screen) >= 2:
        eyeline_rule = "视线调度：角色目光始终在彼此眉眼或手中道具之间自然流转交流，严守第四面墙，绝不转头直视摄影机镜头。"
    elif len(characters_on_screen) == 1:
        eyeline_rule = "视线调度：角色目光始终投向画外对手或现场物件（偏离摄影机光轴20至35度），严守第四面墙，绝不死盯镜头。"
    else:
        eyeline_rule = ""

    visual_header = (
        f"[Shot 1] 竖屏9:16真人实拍电影感单镜头，自<Picture 1>流畅展开。景别为{framing_label}，"
        f"{shot.camera_angle}，运镜采用{cam_move}。场景位于{scene.environment_anchor}，{light_str}。{eyeline_rule}"
    )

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
                f"0.00s–{first_start:.2f}s：承接<Picture 1>姿态，<Subject {lead_speaker}>眼神微动投向目标、胸腔自然轻吸气起势"
            )

        for pos, turn in enumerate(onscreen_turns):
            st = turn.resolved_start_sec or 0.0
            en = turn.resolved_end_sec or grid_sec
            subj_no = subject_map[turn.speaker_id]
            lang = _language_tag_for_line(turn.text)
            line_clean = _sanitize_spoken_line_for_d_tag(turn.text)
            emo_hint = f"带着{turn.emotion}的神态，" if turn.emotion else ""
            co_action = (
                turn.concurrent_action.strip(" 。")
                if turn.concurrent_action.strip()
                else f"{fallback_beats[pos]}，说话同时伴随自然的头颈微转、眉眼情绪变化与重心微动"
            )

            other_subjs = [no for cid, no in subject_map.items() if cid != turn.speaker_id]
            if other_subjs:
                react_desc = (
                    turn.listener_reaction.strip(" 。")
                    if turn.listener_reaction.strip()
                    else f"<Subject {other_subjs[0]}>目光注视<Subject {subj_no}>或手边物件，做出细微眼神与呼吸回应，双唇自然闭合"
                )
                listener_clause = f"（与此同时{react_desc}）"
            else:
                listener_clause = ""

            if include_verbatim_d_tag:
                speech_clause = f"边做动作边自然说出对白 <d>[{lang}] {line_clean}</d>"
            else:
                speech_clause = "边做动作边跟随<Audio 1>节奏自然说话"
            timeline_beats.append(
                f"{st:.2f}s–{en:.2f}s：<Subject {subj_no}>{emo_hint}{co_action}，{speech_clause}{listener_clause}"
            )

            if pos + 1 < len(onscreen_turns):
                next_st = onscreen_turns[pos + 1].resolved_start_sec or en
                if next_st - en > 0.08:
                    timeline_beats.append(
                        f"{en:.2f}s–{next_st:.2f}s：对白气口间隙，双方眼神自然交接、轻微眨眼换气"
                    )

        last_end = onscreen_turns[-1].resolved_end_sec or grid_sec
        if grid_sec - last_end > 0.08:
            timeline_beats.append(
                f"{last_end:.2f}s–{grid_sec:.2f}s：话音落下后双唇自然收拢，眼神保留未尽情绪余韵与轻微呼吸起伏"
            )
        action_body = "；".join(timeline_beats) + "。"
        soundscape = "自然松弛的真实现场同期戏剧对白、细微衣物摩擦与环境底噪，无任何播音腔念白或多余杂音。"
    elif mode == "offscreen_vo":
        action_body = f"0.00s–{grid_sec:.2f}s：{shot.blocking_and_action}。" + (
            "画面内角色双唇自然闭合不说话，伴随真实呼吸起伏与细腻眼神微表情。" if subject_map else ""
        )
        soundscape = "安静克制的室内外自然环境声，画面内无人开口说话。"
    else:
        mouth_note = "角色双唇自然闭合不说话，肢体动作连贯松弛真实。" if subject_map else ""
        action_body = f"0.00s–{grid_sec:.2f}s：{shot.blocking_and_action}。{mouth_note}"
        soundscape = "真实克制的自然环境声效，无任何说话人声。"

    triggers_prefix = ""
    if realism_triggers:
        uniq = [t.strip() for t in realism_triggers if t.strip()]
        if uniq:
            triggers_prefix = ", ".join(uniq) + ". "

    if cinematic_realism:
        realism_tail = (
            "Single continuous unbroken camera take from start to finish with zero internal jump cuts and strict "
            "fourth-wall eye-lines (actors NEVER look into the camera lens). "
            "Shot on ARRI Alexa Mini LF with Cooke S4 35mm T2.0 prime lens, Kodak Vision3 500T film stock. "
            "Natural candid live-action performance with organic head turns, natural blinks, breathing shoulder motion, "
            "and tactile prop interaction; matte unretouched skin texture with visible pores and fine vellus hair; "
            "washed natural fabric weave; authentic room contact shadows and directional light falloff."
        )
        extra_neg = (
            ", looking at camera, staring into lens, passport photo pose, news anchor stare, stiff talking head, "
            "frozen torso, plastic skin, waxy face, oily forehead shine, airbrushed beauty filter, porcelain doll skin, "
            "3D CGI architectural render, sterile showroom staging, "
            "直视镜头, 盯着摄像机, 证件照站桩, 僵硬播音念稿, 磨皮塑料感, 油光满面, 3D样板间效果图"
        )
    else:
        realism_tail = "真人实拍自然肢体表演与真实肤质纹理，严守第四面墙不看镜头，纯色净版服装面料，光影稳定连续。"
        extra_neg = ""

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
        negative_prompt=shot.compiled_negative_prompt() + extra_neg,
        attach_ref_audio=attach_audio,
        subject_slot_map=subject_map,
    )
