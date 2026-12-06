"""MiniMax H3 Official Multi-Modal `<Subject N>` + `<Picture M>` + `<Audio 1>` + `<d>` Compiler.

Follows Comfy-Org / MiniMax H3 official prompt structure (`subject_definitions`, `retention_analysis`,
`detailed_description`, `overall_soundscape`, `non_diegetic_music`) and tokenizer contract
(`MINIMAX_EXTRA_TOKENS = {"<d>": 151669, "</d>": 151670}`):
- Multi-slot separation: `<Picture 1>` = 9:16 opening keyframe, `<Picture 2..3>` = character identity refs;
- Explicit `<d>...</d>` special speech tokens at exact Stage 2 `[start..end]s` windows so H3's joint
  audio-video DiT speaks ONLY the scripted lines (never reading visual/camera descriptions aloud!);
- Zero Chinese camera/pipeline meta-jargon (`首帧`, `一镜到底`, etc.) in prompt text;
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
    # Strip typographic quotation marks & decorative dashes while keeping clean spoken phrasing inside <d>...</d>
    cleaned = text.replace("“", "").replace("”", "").replace('"', "").replace("「", "").replace("」", "")
    cleaned = cleaned.replace("……", "，").replace("...", ", ").replace("——", "，").replace("--", ", ")
    return cleaned.strip()


def compile_h3_omniref_prompt(
    shot: ShotSpec,
    scene: SceneSpec,
    characters_on_screen: list[CharacterSpec],
    *,
    include_verbatim_d_tag: bool = True,
    realism_triggers: list[str] | None = None,
    cinematic_realism: bool = False,
) -> CompiledH3Prompt:
    """Compile positive & negative prompts and audio-attachment decision for `MiniMaxH3ReferenceToVideo`."""
    if shot.timeline is None:
        raise ValueError(f"Shot {shot.id} must have a resolved `timeline` before compiling H3 prompt")

    mode = shot.audio_mode
    attach_audio = mode in ("onscreen_dialogue", "alternating_dialogue")
    grid_sec = shot.timeline.grid_duration_sec

    subject_map: dict[str, int] = {}
    subj_def_lines = [
        f"<Picture 1> is the opening frame of [Shot 1] in {scene.label} ({scene.environment_anchor})."
    ]
    retention_lines = [
        "<Picture 1> ([Shot 1] opening frame): fully_preserved - the shot starts directly from <Picture 1>'s exact scene background, lighting, and spatial composition, keeping this environment continuous throughout."
    ]

    for idx, char in enumerate(characters_on_screen[:2], start=1):
        pic_idx = idx + 1
        subject_map[char.id] = idx
        is_hidden = char.id in shot.hidden_face_ids
        app = char.appearance_description(shot.framing, hidden_face=is_hidden)
        if is_hidden:
            subj_def_lines.append(
                f"<Subject {idx}>（{char.display_name}）in <Picture {pic_idx}>：{app}，仅以背影或肩背入画，面部不朝镜头。"
            )
        else:
            subj_def_lines.append(
                f"<Subject {idx}>（{char.display_name}）is the character in <Picture {pic_idx}>：{app}。"
            )
        retention_lines.append(
            f"<Subject {idx}>（{char.display_name}，from <Picture {pic_idx}>）: identity_and_wardrobe_preserved - maintain facial identity and outfit while keeping <Picture 1>'s scene background."
        )

    if attach_audio:
        retention_lines.append(
            "<Audio 1>: fully_copy - synchronize vocal timbre, speech cadence, and lip movements strictly to the anchored soundtrack."
        )

    framing_label = FRAMING_CN_LABELS[shot.framing]
    light_str = scene.lighting_rig.primary_light
    if shot.lighting_override:
        light_str = f"{light_str}，{shot.lighting_override}"

    visual_header = (
        f"[Shot 1] 竖屏9:16真人实拍电影感画面，自<Picture 1>自然展开。景别为{framing_label}，"
        f"{shot.camera_angle}，运镜采用{shot.camera_move}。场景位于{scene.environment_anchor}，{light_str}。"
    )

    if attach_audio:
        onscreen_turns = [
            t
            for t in shot.dialogue_turns
            if t.delivery == "onscreen" and t.speaker_id in subject_map
        ]
        timeline_beats: list[str] = []
        first_start = onscreen_turns[0].resolved_start_sec or 0.0
        if first_start > 0.08:
            timeline_beats.append(
                f"0.00s–{first_start:.2f}s：{shot.blocking_and_action}，角色双唇自然闭合，做呼吸与神态预备反应"
            )

        for pos, turn in enumerate(onscreen_turns):
            st = turn.resolved_start_sec or 0.0
            en = turn.resolved_end_sec or grid_sec
            subj_no = subject_map[turn.speaker_id]
            lang = _language_tag_for_line(turn.text)
            line_clean = _sanitize_spoken_line_for_d_tag(turn.text)
            emo_hint = f"神情{turn.emotion}，" if turn.emotion else ""

            other_subjs = [no for cid, no in subject_map.items() if cid != turn.speaker_id]
            listener_clause = (
                f"（同时<Subject {other_subjs[0]}>安静倾听，双唇闭合）" if other_subjs else ""
            )
            if include_verbatim_d_tag:
                speech_clause = f"自然开口说出对白 <d>[{lang}] {line_clean}</d>"
            else:
                speech_clause = "跟随<Audio 1>节奏开口说话"
            timeline_beats.append(
                f"{st:.2f}s–{en:.2f}s：<Subject {subj_no}>{emo_hint}{speech_clause}{listener_clause}"
            )

            if pos + 1 < len(onscreen_turns):
                next_st = onscreen_turns[pos + 1].resolved_start_sec or en
                if next_st - en > 0.08:
                    timeline_beats.append(f"{en:.2f}s–{next_st:.2f}s：对白间隙自然换气停顿，双唇闭合")

        last_end = onscreen_turns[-1].resolved_end_sec or grid_sec
        if grid_sec - last_end > 0.08:
            timeline_beats.append(
                f"{last_end:.2f}s–{grid_sec:.2f}s：话音结束后双唇自然闭合，保持情绪余韵与眼神微表情"
            )
        action_body = "；".join(timeline_beats) + "。"
        soundscape = "清晰自然的现场同期人声对白与轻微环境底噪，无任何多余杂音或旁白念词。"
    elif mode == "offscreen_vo":
        action_body = f"0.00s–{grid_sec:.2f}s：{shot.blocking_and_action}。" + (
            "画面内角色全程双唇自然闭合不说话，仅以眼神与微表情表演。" if subject_map else ""
        )
        soundscape = "安静克制的室内外自然环境声，画面内无人开口说话。"
    else:
        mouth_note = "角色全程双唇自然闭合不说话，动作克制真实。" if subject_map else ""
        action_body = f"0.00s–{grid_sec:.2f}s：{shot.blocking_and_action}。{mouth_note}"
        soundscape = "真实克制的自然环境声效，无任何说话人声。"

    triggers_prefix = ""
    if realism_triggers:
        uniq = [t.strip() for t in realism_triggers if t.strip()]
        if uniq:
            triggers_prefix = ", ".join(uniq) + ". "

    if cinematic_realism:
        realism_tail = (
            "Single continuous unbroken camera take from start to finish with zero internal jump cuts. "
            "Shot on ARRI Alexa Mini LF with Cooke S4 35mm T2.0 prime lens, Kodak Vision3 500T film stock. "
            "Natural matte skin texture with visible pores, fine vellus hair, subtle skin tone variation, "
            "diffuse light reflection without oily specular shine; washed natural fabric weave with lived-in "
            "creases; authentic room contact shadows, ambient occlusion, and natural directional light falloff."
        )
        extra_neg = (
            ", plastic skin, waxy face, oily forehead shine, airbrushed beauty filter, porcelain doll skin, "
            "3D CGI architectural render, sterile showroom staging, oversaturated orange-teal LUT, "
            "磨皮塑料感, 油光满面, 蜡像假脸, 3D样板间效果图"
        )
    else:
        realism_tail = "真人实拍自然肤质纹理，纯色净版服装面料，光影稳定连续。"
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
