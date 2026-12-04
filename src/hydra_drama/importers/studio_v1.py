"""Lossless sanitizer & upgrader from legacy `short-drama-studio/video-pipeline@1` packs to Hydra v1.

Repairs legacy anti-patterns automatically during import:
- Strips meta-parentheticals like `（变帅前）`, `（梦中）` from character names & visual descriptions;
- Isolates non-human UI entities (e.g. holographic `系统`) out of human `<Subject>` anchors;
- Preserves full `visualLock` without 3-token truncation and retains upper-body wardrobe in CU/MCU;
- Removes contradictory canned lighting (`自然柔和的现场光`) and misplaced `蓝光映在角色脸上` on empty shots;
- Strips positive negated ban clauses (`不出现文字...`, `禁止...`) and routes all bans to `negative_constraints`;
- Solves Audio-First `17k+5` timelines and enforces `max_carry_hops` continuity limits.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ..compiler.continuity import plan_episode_continuity
from ..compiler.timeline import solve_episode_timelines
from ..config import HydraConfig
from ..schema.assets import CharacterSpec, FramingType, LightingRig, SceneSpec, VoiceSpec
from ..schema.episode import CANONICAL_NEGATIVE_CLAUSES, DialogueTurn, HydraEpisodeSpec, ShotSpec

_META_NAME_PAREN_RE = re.compile(r"\s*[（(][^）)]*(?:变帅|变身|前|后|状态|形态|版|时期|梦中|回忆)[^）)]*[）)]\s*")
_DREAM_VISUAL_PAREN_RE = re.compile(
    r"[（(]\s*(?:梦境中|白日梦|梦境|梦里|梦中|幻梦|回忆中|回忆|in\s+a\s+dream|dream\s*state)(?:状态|形象|版|态)?\s*[）)]",
    re.IGNORECASE,
)
_NON_HUMAN_HINT_RE = re.compile(r"无实体|全息面板|系统界面|人脸不可见|非人类|弹窗界面")
_LOWER_GARMENT_RE = re.compile(r"裤|裙|鞋|靴|袜|trousers|pants|jeans|skirt|shoes|sneakers|boots", re.IGNORECASE)

_FRAMING_MAP: list[tuple[re.Pattern[str], FramingType]] = [
    (re.compile(r"大特写|极特写|ecu", re.IGNORECASE), "ecu"),
    (re.compile(r"closeup_dialogue|^特写$|面部特写|\bcu\b", re.IGNORECASE), "cu"),
    (re.compile(r"中近景|近景|\bmcu\b", re.IGNORECASE), "mcu"),
    (re.compile(r"中全景|\bmfs\b", re.IGNORECASE), "mfs"),
    (re.compile(r"中景|medium|\bms\b", re.IGNORECASE), "ms"),
    (re.compile(r"全景|全身|full|\bfs\b", re.IGNORECASE), "fs"),
    (re.compile(r"远景|大远景|wide|\bws\b", re.IGNORECASE), "ws"),
    (re.compile(r"空镜|empty", re.IGNORECASE), "empty"),
]

_POLLUTED_POSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"自然柔和的现场光[，。；,\s]*"),
    re.compile(r"（剧情主动作唯一[^）]*）"),
    re.compile(r"表情与身体符合情绪，避免冻脸[。；，,\s]*"),
    re.compile(r"(?:限制：)?(?:手部有目的的小动作，)?禁止无意义乱摸[；。，,\s]*"),
    re.compile(r"禁止从画框边缘突然闯入[；。，,\s]*"),
    re.compile(r"保持角色五官与服装一致[；。，,\s]*"),
    re.compile(r"(?:画面)?无字幕无水印[^。；]*[。；]?"),
    re.compile(r"不出现(?:任何)?(?:文字|界面|水印|字幕|第二个人物|人物)[^。；]*[。；]?"),
    re.compile(r"禁止(?:装饰性金色火花|二次元漫画脸)[^。；]*[。；]?"),
    re.compile(r"服装无任何标志[^。；]*[。；]?"),
    re.compile(r"[【】]"),
)

_INDIRECT_BLUE_CUE_RE = re.compile(r"^[，,\s]*蓝光映在角色脸上\s*[，,]\s*神情专注\s*[，,；。]?\s*")
_SPEAKER_PREFIX_RE = re.compile(
    r"^[\u4e00-\u9fffA-Za-z0-9_]{1,10}(?:\s*[（(][^）)]*[）)])*\s*[：:]\s*"
)
_LEADING_DIRECTION_PAREN_RE = re.compile(r"^\s*[（(]([^）)]{1,12})[）)]\s*")


def _sanitize_raw_dialogue_line(raw_line: str) -> tuple[str, str]:
    """Strip accidental `角色名（状态）（语气）：` prefixes from legacy Studio dialogue strings."""
    txt = raw_line.strip()
    extracted_dir = ""
    parens_in_prefix = re.findall(r"[（(]([^）)]+)[）)]", txt.split("：", 1)[0] if "：" in txt else "")
    txt = _SPEAKER_PREFIX_RE.sub("", txt)
    while True:
        m = _LEADING_DIRECTION_PAREN_RE.match(txt)
        if not m:
            break
        parens_in_prefix.append(m.group(1))
        txt = txt[m.end() :]
    for p in parens_in_prefix:
        if not re.search(r"变帅|变身|前|后|状态|形态|版", p):
            extracted_dir = p.strip()
    return txt.strip().strip("“”\"'「」『』"), extracted_dir


def _deterministic_seed(project_id: str, shot_id: str) -> int:
    digest = hashlib.sha256(f"{project_id}:{shot_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _split_wardrobe(costume: str) -> tuple[str, str]:
    if not costume.strip():
        return "", ""
    clauses = [c.strip() for c in re.split(r"[，,；;。]+", costume) if c.strip()]
    upper: list[str] = []
    lower: list[str] = []
    for clause in clauses:
        if _LOWER_GARMENT_RE.search(clause):
            lower.append(clause)
        else:
            upper.append(clause)
    return "，".join(upper), "，".join(lower)


def _parse_voice(raw_voice: Any, fallback_id: str) -> VoiceSpec | None:
    if isinstance(raw_voice, str) and raw_voice.strip():
        return VoiceSpec(library=raw_voice.strip())
    if isinstance(raw_voice, dict):
        lib = raw_voice.get("library") or raw_voice.get("t8Library") or raw_voice.get("name")
        desc = raw_voice.get("description")
        spk = raw_voice.get("id") or raw_voice.get("speaker_tag") or fallback_id
        if lib or desc:
            return VoiceSpec(
                library=str(lib).strip() if lib else None,
                description=str(desc).strip() if desc else None,
                speaker_tag=str(spk) if desc else None,
            )
    return None


def _map_framing(raw_size: Any, raw_framing: Any, char_ids: list[str]) -> FramingType:
    for candidate in (raw_framing, raw_size):
        text = str(candidate or "").strip()
        if not text:
            continue
        for pat, mapped in _FRAMING_MAP:
            if pat.search(text):
                return mapped
    return "empty" if not char_ids else "ms"


def _extract_camera_angle_and_move(raw_camera: str) -> tuple[str, str]:
    cam = (raw_camera or "").strip()
    if not cam:
        return "平视", "固定机位"
    angle = "平视"
    for token in ("仰拍", "俯拍", "略俯", "略仰", "过肩", "侧面", "侧拍", "背面", "正面"):
        if token in cam:
            angle = token
            break
    return angle, cam.replace("【", "").replace("】", "")


def _infer_lighting_rig(text_blob: str) -> LightingRig:
    if re.search(r"深夜|夜空|夜色|夜景|昏暗|全黑|昏黄台灯|路灯", text_blob):
        return LightingRig(
            time_of_day="night",
            primary_light="写实都市夜景暗调环境光，局部暖色实用光源与冷蓝夜色自然过渡",
            color_temp_kelvin=3600,
            mood_contrast="low_key_dark",
        )
    if re.search(r"傍晚|黄昏|夕阳|落日", text_blob):
        return LightingRig(
            time_of_day="dusk",
            primary_light="傍晚低角度暖金夕照与柔和阴影层次",
            color_temp_kelvin=4200,
            mood_contrast="natural_balanced",
        )
    if re.search(r"清晨|日光|白天|阳光|户外晴", text_blob):
        return LightingRig(
            time_of_day="day",
            primary_light="写实自然日光环境，明暗过渡干净克制",
            color_temp_kelvin=5600,
            mood_contrast="natural_balanced",
        )
    return LightingRig(
        time_of_day="interior_controlled",
        primary_light="写实室内电影级克制布光，肤质与环境光比自然统一",
        color_temp_kelvin=4800,
        mood_contrast="natural_balanced",
    )


def _clean_visual_text(text: str) -> str:
    s = _DREAM_VISUAL_PAREN_RE.sub("", text or "")
    s = _META_NAME_PAREN_RE.sub("", s)
    for pat in _POLLUTED_POSITIVE_PATTERNS:
        s = pat.sub("", s)
    s = re.sub(r"[；;。]{2,}", "。", s)
    s = re.sub(r"\s+", " ", s).strip(" ，,；;。")
    return s


def import_studio_pack(
    source: str | Path | dict[str, Any],
    cfg: HydraConfig | None = None,
    *,
    episode: int = 1,
) -> HydraEpisodeSpec:
    """Import a legacy `short-drama-studio` or `h3-ambient-pipeline` JSON pack into `HydraEpisodeSpec`."""
    config = cfg or HydraConfig()
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source

    warnings: list[str] = []
    proj = raw.get("project") if isinstance(raw.get("project"), dict) else {}
    project_id = str(proj.get("id") or raw.get("projectId") or "imported_project")
    title = str(proj.get("title") or raw.get("title") or project_id)

    # 1. Normalize characters (handling meta-parentheticals & non-human UI entities)
    raw_chars = raw.get("characters") or []
    if isinstance(raw_chars, dict):
        raw_chars = list(raw_chars.values())

    characters: dict[str, CharacterSpec] = {}
    for rc in raw_chars:
        if not isinstance(rc, dict):
            continue
        cid = str(rc.get("id") or rc.get("characterId") or "").strip()
        if not cid:
            continue
        raw_name = str(rc.get("name") or cid).strip()
        base_name = str(rc.get("baseName") or _META_NAME_PAREN_RE.sub("", raw_name) or raw_name).strip()
        char_key = str(rc.get("characterKey") or base_name)

        vlock = str(rc.get("visualLock") or "").strip()
        costume = str(rc.get("costume") or rc.get("costumePrompt") or "").strip()
        role_str = str(rc.get("role") or "")

        is_non_human = bool(_NON_HUMAN_HINT_RE.search(f"{raw_name} {role_str} {vlock} {costume}"))
        if is_non_human:
            warnings.append(
                f"Character {cid} ({raw_name}) classified as non_human_fx; excluded from human <Subject> anchors."
            )

        upper_garment, lower_garment = _split_wardrobe(costume)
        characters[cid] = CharacterSpec(
            id=cid,
            display_name=base_name,
            character_key=char_key,
            entity_kind="non_human_fx" if is_non_human else "human",
            face_hair_anchor=_clean_visual_text(vlock) if not is_non_human else "",
            upper_garment_anchor=_clean_visual_text(upper_garment) if not is_non_human else "",
            lower_garment_anchor=_clean_visual_text(lower_garment) if not is_non_human else "",
            signature_prop=_clean_visual_text(str(rc.get("signatureProp") or "")),
            voice=_parse_voice(rc.get("voice"), cid),
            legacy_ref_image=str(rc["refImage"]) if rc.get("refImage") else None,
        )

    # 2. Gather raw shots for target episode
    raw_shots: list[dict[str, Any]] = []
    if isinstance(raw.get("episodes"), dict):
        ep_bucket = raw["episodes"].get(str(episode)) or raw["episodes"].get(episode) or []
        raw_shots = [s for s in ep_bucket if isinstance(s, dict)]
    elif isinstance(raw.get("storyboards"), dict):
        ep_bucket = raw["storyboards"].get(str(episode)) or raw["storyboards"].get(episode) or []
        raw_shots = [s for s in ep_bucket if isinstance(s, dict)]
    elif isinstance(raw.get("shots"), list):
        for s in raw["shots"]:
            if isinstance(s, dict) and int(s.get("episode") or 1) == int(episode):
                raw_shots.append(s)

    if not raw_shots:
        raise ValueError(f"No shots found for episode={episode} in studio pack {project_id!r}")

    # 3. Build SceneSpecs and ShotSpecs
    scenes: dict[str, SceneSpec] = {}
    shots: list[ShotSpec] = []

    for idx, rs in enumerate(raw_shots):
        sid = str(rs.get("id") or rs.get("shotId") or f"s{episode}-{idx + 1}").strip()
        shot_no = int(rs.get("shotNo") or (idx + 1))
        seg = rs.get("segment") if isinstance(rs.get("segment"), dict) else None
        sub_index = int(seg.get("index") or 0) if seg else 0

        raw_cids = [str(x) for x in (rs.get("characterIds") or []) if x]
        human_cids: list[str] = []
        for cid in raw_cids:
            if cid not in characters:
                characters[cid] = CharacterSpec(id=cid, display_name=cid)
                warnings.append(f"Shot {sid}: auto-registered undeclared character {cid!r}")
            if characters[cid].entity_kind == "human" and cid not in human_cids:
                human_cids.append(cid)

        raw_prompt = str(rs.get("prompt") or rs.get("seedancePrompt") or "")
        raw_visual = str(rs.get("visual") or "")
        raw_action = str(rs.get("action") or "")

        # Detect and clean INDIRECT_UI_CUE ("蓝光映在角色脸上，神情专注")
        lighting_override = ""
        if _INDIRECT_BLUE_CUE_RE.search(raw_prompt):
            raw_prompt = _INDIRECT_BLUE_CUE_RE.sub("", raw_prompt)
            if human_cids:
                lighting_override = "手机或屏幕微弱冷蓝光自然映在角色面部"
            else:
                warnings.append(
                    f"Shot {sid}: stripped contradictory '蓝光映在角色脸上' cue from characterless shot"
                )

        if "自然柔和的现场光" in raw_prompt:
            warnings.append(f"Shot {sid}: stripped hardcoded '自然柔和的现场光' suffix")

        # Group or infer SceneSpec
        explicit_scene = str(rs.get("sceneId") or rs.get("placeKey") or "").strip()
        rig = _infer_lighting_rig(f"{raw_visual} {raw_prompt}")
        if explicit_scene:
            scene_id = explicit_scene
        else:
            scene_id = f"sc_{rig.time_of_day}_{(idx // 4) + 1}"

        if scene_id not in scenes:
            env_desc = _clean_visual_text(raw_visual or raw_prompt) or f"{title} 场景 {len(scenes) + 1}"
            scenes[scene_id] = SceneSpec(
                id=scene_id,
                label=str(rs.get("sceneLabel") or f"场景 {len(scenes) + 1} ({rig.time_of_day})"),
                environment_anchor=env_desc,
                lighting_rig=rig,
            )

        framing = _map_framing(rs.get("size"), rs.get("framing"), human_cids)
        camera_angle, camera_move = _extract_camera_angle_and_move(str(rs.get("camera") or ""))

        # Hidden-face detection
        hidden_face_ids: list[str] = []
        if re.search(r"不露正脸|面部始终不入画|面部不入画|只露肩背|背影", f"{raw_prompt} {raw_visual}"):
            hidden_face_ids = list(human_cids)

        # Clean primary physical action
        action_core = _clean_visual_text(raw_action or raw_visual or raw_prompt)
        if not action_core:
            action_core = "画面平稳推进，光影自然流动"

        # Parse dialogue turns (both Contract `dialogueLines` and Studio `dialogue` + `voiceOnly`)
        turns: list[DialogueTurn] = []
        voice_only_ids = {str(x) for x in (rs.get("voiceOnly") or []) if x}
        voice_mode = str(rs.get("voiceMode") or "").strip().lower()

        if isinstance(rs.get("dialogueLines"), list) and rs["dialogueLines"]:
            for t_i, dl in enumerate(rs["dialogueLines"]):
                if not isinstance(dl, dict):
                    continue
                txt, dir_emo = _sanitize_raw_dialogue_line(str(dl.get("text") or ""))
                if not txt:
                    continue
                spk = str(dl.get("speaker") or rs.get("speaker") or (human_cids[0] if human_cids else "vo_narrator"))
                if spk not in characters:
                    characters[spk] = CharacterSpec(id=spk, display_name=str(rs.get("speakerName") or spk))
                is_vo = (
                    bool(dl.get("voiceOnly"))
                    or voice_mode == "offscreen"
                    or spk in voice_only_ids
                    or spk not in human_cids
                    or spk in hidden_face_ids
                )
                turns.append(
                    DialogueTurn(
                        index=t_i,
                        speaker_id=spk,
                        text=txt,
                        delivery="offscreen_vo" if is_vo else "onscreen",
                        emotion=str(dl.get("emotion") or dir_emo or rs.get("emotion") or ""),
                        voice_override=_parse_voice(dl.get("voice"), spk),
                    )
                )
        else:
            line_txt, dir_emo = _sanitize_raw_dialogue_line(str(rs.get("dialogue") or ""))
            if line_txt:
                spk = str(rs.get("speaker") or (human_cids[0] if human_cids else "vo_narrator"))
                if spk not in characters:
                    characters[spk] = CharacterSpec(
                        id=spk,
                        display_name=_META_NAME_PAREN_RE.sub("", str(rs.get("speakerName") or spk)).strip() or spk,
                    )
                is_vo = (
                    voice_mode == "offscreen"
                    or spk in voice_only_ids
                    or bool(voice_only_ids and spk in voice_only_ids)
                    or spk not in human_cids
                    or spk in hidden_face_ids
                )
                turns.append(
                    DialogueTurn(
                        index=0,
                        speaker_id=spk,
                        text=line_txt,
                        delivery="offscreen_vo" if is_vo else "onscreen",
                        emotion=str(dir_emo or rs.get("emotion") or ""),
                    )
                )

        # Preserve explicit negativePrompt onto structured negative_constraints
        neg_list = list(CANONICAL_NEGATIVE_CLAUSES)
        raw_neg = str(rs.get("negativePrompt") or rs.get("negative_prompt") or "").strip()
        if raw_neg:
            neg_list.append(raw_neg)

        # Segment continuations request `bounded_carry` (capped later by plan_episode_continuity)
        want_carry = bool(
            (seg and sub_index > 0)
            or (isinstance(rs.get("carryFromShotId"), str) and rs.get("carryFromShotId"))
        )

        seed_val = int(rs["seed"]) if rs.get("seed") is not None else _deterministic_seed(project_id, sid)
        dur_val = max(0.5, float(rs.get("durationSec") or 4.0))

        shots.append(
            ShotSpec(
                id=sid,
                episode=int(episode),
                shot_no=shot_no,
                sub_index=sub_index,
                scene_id=scene_id,
                framing=framing,
                camera_angle=camera_angle,
                camera_move=camera_move,
                character_ids=human_cids[:2],
                hidden_face_ids=[c for c in hidden_face_ids if c in human_cids[:2]],
                blocking_and_action=action_core,
                lighting_override=lighting_override,
                emotion=str(rs.get("emotion") or ""),
                sfx_cues=[str(x) for x in (rs.get("sfx") or []) if str(x).strip()],
                subtitle_overlays=[str(x) for x in (rs.get("overlayText") or []) if str(x).strip()],
                dialogue_turns=turns,
                continuity_mode="bounded_carry" if want_carry else "fresh_anchor",
                nominal_duration_sec=dur_val,
                seed=seed_val,
                negative_constraints=neg_list,
            )
        )

    spec = HydraEpisodeSpec(
        project_id=project_id,
        title=title,
        episode=int(episode),
        characters=characters,
        scenes=scenes,
        shots=shots,
        import_warnings=warnings,
    )
    spec = plan_episode_continuity(spec, max_carry_hops=config.keyframe.max_carry_hops)
    spec = solve_episode_timelines(spec, config.timeline)
    return spec
