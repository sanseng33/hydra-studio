"""MiniMax H3 Official 6-Section `<Subject N>` + `<Picture M>` + `<Audio 1>` Prompt Compiler.

Enforces:
- Multi-slot separation: `<Picture 1>` = 9:16 scene keyframe, `<Picture 2..3>` = character identity closeups;
- Exact millisecond-aligned `[start..end]s` `<d>[Chinese] ...</d>` windows solved in Stage 2;
- Zero `<d>` speech tags and explicit closed-mouth acting on `offscreen_vo` & `ambient_silent` shots;
- Zero negated ban words in positive prompt (all bans live strictly in `negative_prompt` via NAG).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..schema.assets import CharacterSpec, SceneSpec
from ..schema.episode import ShotSpec
from ..workflows.keyframe_qwen2511 import FRAMING_CN_LABELS

_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass(frozen=True)
class CompiledH3Prompt:
    positive_prompt: str
    negative_prompt: str
    attach_ref_audio: bool
    subject_slot_map: dict[str, int]  # char_id -> Subject index (1 or 2)


def _language_tag_for_line(text: str) -> str:
    return "Chinese" if _HAS_CJK_RE.search(text) else "English"


def _sanitize_spoken_line_for_d_tag(text: str) -> str:
    # Remove quotes, ellipses, and dashes inside <d> that trigger H3's burned-in subtitle prior
    cleaned = text.replace("“", "").replace("”", "").replace('"', "").replace("「", "").replace("」", "")
    cleaned = cleaned.replace("……", "").replace("...", "").replace("——", "，").replace("--", ", ")
    return cleaned.strip(" ，。！？!?")


def compile_h3_omniref_prompt(
    shot: ShotSpec,
    scene: SceneSpec,
    characters_on_screen: list[CharacterSpec],
    *,
    include_verbatim_d_tag: bool = False,
) -> CompiledH3Prompt:
    """Compile positive & negative prompts and audio-attachment decision for `MiniMaxH3ReferenceToVideo`."""
    if shot.timeline is None:
        raise ValueError(f"Shot {shot.id} must have a resolved `timeline` before compiling H3 prompt")

    mode = shot.audio_mode
    attach_audio = mode in ("onscreen_dialogue", "alternating_dialogue")
    grid_sec = shot.timeline.grid_duration_sec

    # Map up to 2 on-screen characters to <Subject 1> (<Picture 2>) and <Subject 2> (<Picture 3>)
    subject_map: dict[str, int] = {}
    retention_clauses = ["首帧环境构图与光影基调参考<Picture 1>（retention_analysis: fully_preserved）"]
    subject_desc_clauses: list[str] = []

    for idx, char in enumerate(characters_on_screen[:2], start=1):
        pic_idx = idx + 1
        subject_map[char.id] = idx
        is_hidden = char.id in shot.hidden_face_ids
        retention_clauses.append(
            f"<Subject {idx}>（{char.display_name}）身份特征与服装保持参考<Picture {pic_idx}>"
            "（retention_analysis: fully_preserved）"
        )
        app = char.appearance_description(shot.framing, hidden_face=is_hidden)
        if is_hidden:
            subject_desc_clauses.append(
                f"<Subject {idx}>：{app}，面部始终不入画，不露侧颜，肩背自然虚化"
            )
        else:
            subject_desc_clauses.append(f"<Subject {idx}>：{app}")

    if attach_audio:
        retention_clauses.append("对白语音与口型严格同步<Audio 1>: fully_copy")

    # Section 1: Retention Header
    sec1_header = "；".join(retention_clauses) + "。"

    # Section 2: Framing & Camera
    framing_label = FRAMING_CN_LABELS[shot.framing]
    sec2_camera = (
        f"景别与运镜：竖屏9:16，{framing_label}，{shot.camera_angle}，{shot.camera_move}，"
        "单一连续镜头一镜到底。"
    )

    # Section 3: Canonical Scene & Lighting (never mixing contradictory canned daylight)
    light_str = scene.lighting_rig.primary_light
    if shot.lighting_override:
        light_str = f"{light_str}，{shot.lighting_override}"
    sec3_env = f"场景与光线：{scene.environment_anchor}；{light_str}。"

    # Section 4: Full Subject Appearance
    sec4_subjects = (
        f"人物造型锁定：{'；'.join(subject_desc_clauses)}。" if subject_desc_clauses else ""
    )

    # Section 5: Time-Coded Action & Lip-Sync Schedule
    if attach_audio:
        onscreen_turns = [
            t
            for t in shot.dialogue_turns
            if t.delivery == "onscreen" and t.speaker_id in subject_map
        ]
        segments: list[str] = []
        first_start = onscreen_turns[0].resolved_start_sec or 0.0
        if first_start > 0.08:
            segments.append(
                f"0.00s–{first_start:.2f}s：{shot.blocking_and_action}，人物先做眼神与呼吸预备反应，双唇自然闭合"
            )

        for pos, turn in enumerate(onscreen_turns):
            st = turn.resolved_start_sec or 0.0
            en = turn.resolved_end_sec or grid_sec
            subj_no = subject_map[turn.speaker_id]
            lang = _language_tag_for_line(turn.text)
            line_clean = _sanitize_spoken_line_for_d_tag(turn.text)
            emo_hint = f"以{turn.emotion}的语气" if turn.emotion else "神态自然投入地"

            other_subjs = [no for cid, no in subject_map.items() if cid != turn.speaker_id]
            listener_clause = (
                f"（同时<Subject {other_subjs[0]}>保持倾听微反应，双唇闭合）" if other_subjs else ""
            )
            if include_verbatim_d_tag:
                speech_clause = f"自然发声 <d>[{lang}] {line_clean}</d>"
            else:
                # When `<Audio 1>: fully_copy` is attached via AudioVAE, withholding literal Hanzi
                # from the visual prompt makes burned-in Chinese subtitles impossible while keeping
                # 100% waveform-driven phonetic lip-sync.
                speech_clause = "双唇与面部肌肉严格跟随<Audio 1>的语音波形节奏自然开口说话（lip-sync strictly to <Audio 1>）"
            segments.append(
                f"{st:.2f}s–{en:.2f}s：<Subject {subj_no}>{emo_hint}{speech_clause}{listener_clause}"
            )

            if pos + 1 < len(onscreen_turns):
                next_st = onscreen_turns[pos + 1].resolved_start_sec or en
                if next_st - en > 0.08:
                    segments.append(f"{en:.2f}s–{next_st:.2f}s：短暂停顿换气，双唇微合，眼神交锋")

        last_end = onscreen_turns[-1].resolved_end_sec or grid_sec
        if grid_sec - last_end > 0.08:
            segments.append(
                f"{last_end:.2f}s–{grid_sec:.2f}s：话音落下后自然收口闭唇，维持当前情绪余韵与微表情"
            )
        sec5_timeline = "动作与口型时刻表：" + "；".join(segments) + "。"
    elif mode == "offscreen_vo":
        # Crucial fix: NO <d> speech block when line is off-screen VO!
        sec5_timeline = (
            f"动作演进（0.00s–{grid_sec:.2f}s）：{shot.blocking_and_action}。"
            + ("画面内角色全程双唇自然闭合，仅以眼神与肢体微动作表演。" if subject_map else "")
        )
    else:
        mouth_note = "角色双唇自然闭合，动作克制真实。" if subject_map else ""
        sec5_timeline = f"动作演进（0.00s–{grid_sec:.2f}s）：{shot.blocking_and_action}。{mouth_note}"

    # Section 6: Clean Positive Aesthetic Closure (affirmative wording only, zero negated trigger words!)
    sec6_style = "质感要求：真人实拍电影级摄影，自然真实皮肤纹理，纯色净版织物，光影连续稳定。"

    positive = f"{sec1_header}{sec2_camera}{sec3_env}{sec4_subjects}{sec5_timeline}{sec6_style}"
    return CompiledH3Prompt(
        positive_prompt=positive,
        negative_prompt=shot.compiled_negative_prompt(),
        attach_ref_audio=attach_audio,
        subject_slot_map=subject_map,
    )
