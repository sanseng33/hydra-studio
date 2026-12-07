"""Native Stage 1 LLM Script-to-Storyboard Compiler (`hydra compile`).

Compiles raw Chinese novel chapters, synopses, or screenplays directly into a clean
`HydraEpisodeSpec v1`:
- Enforces single-truth `SceneSpec.lighting_rig` (no conflicting lighting words);
- Preserves full untruncated `face_hair_anchor` + `upper_garment_anchor` + `lower_garment_anchor`;
- Automatically splits >2-turn two-person conversations into crisp shot/reverse-shot cuts;
- Runs `plan_episode_continuity` and `solve_episode_timelines` immediately.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from typing import Any

import httpx

from ..config import HydraConfig
from ..schema.assets import CharacterSpec, LightingRig, SceneSpec, VoiceSpec
from ..schema.episode import DialogueTurn, HydraEpisodeSpec, ShotSpec
from .continuity import plan_episode_continuity
from .music_director import plan_episode_music_and_sfx
from .timeline import solve_episode_timelines

LLMCompletionFn = Callable[[str, str], str]

COMPILER_SYSTEM_PROMPT = """你是一位资深的真人竖屏9:16短剧导演与分镜编译器。
请将用户提供的剧本或故事梗概编译为严格的 JSON 对象（不要输出 Markdown 代码块以外的解释）。
必须遵守以下硬性工业规范：
1. 只注册真实人类角色到 `characters`（严禁把“系统面板/弹窗/旁白音效”注册为角色；脑内系统音请用主角内心独白 `inner_monologue` 表达）。
2. 每个角色的 `face_hair_anchor` 必须完整描述年龄、脸型、五官与发型；`upper_garment_anchor` 必须是无任何Logo/字母/印花的纯色净版上装；`lower_garment_anchor` 描述下装与鞋履。
3. 每个场景 `scenes` 设定唯一的 `lighting_rig`（`time_of_day`: day/dusk/night/interior_controlled，`primary_light`: 统一主光色温描述），镜头动作里绝不掺杂与之矛盾的光线词，也绝不写“无字幕、禁止火花”等否定词（负向词由下游自动注入）。
4. 单个镜头最多允许 2 名在场角色 (`character_ids`)，且单镜对话不超过 2 轮；长对话请拆分为正反打特写/中近景 (`cu` / `mcu`)。
5. 【防僵硬念词与防乱推脸铁律】严守影视第四面墙，所有镜头必须给出明确的 `eyeline_target`（双人戏视线落在对方眼睛或共同道具上；单人戏视线偏离镜头20-35度投向画外对手或物件，严禁直视镜头）；`camera_move` 90%以上对话镜头必须使用 `"固定机位"`（三脚架定焦稳固构图，严禁滥用 `"缓慢推近"` 或 `"跟拍"` 导致每个镜头都往人物脸上怼！仅全集极个别情绪最高潮镜头才允许推镜）；每一轮台词必须填写 `concurrent_action`（边说话边做的视线转移、转头、手部道具交互动作）与双人戏的 `listener_reaction`（倾听者的眼神/微点头反应），绝不允许站桩干念台词！
6. JSON 顶层结构：
{
  "project_id": "slug",
  "title": "剧名",
  "episode": 1,
  "characters": [
    {
      "id": "c1",
      "display_name": "姓名（不含括号状态词）",
      "character_key": "同名多造型共享key",
      "face_hair_anchor": "...",
      "upper_garment_anchor": "...",
      "lower_garment_anchor": "...",
      "voice_description": "音色年龄质感描述"
    }
  ],
  "scenes": [
    {
      "id": "sc_1",
      "label": "场景名",
      "environment_anchor": "纯空间结构与陈设描述（不含人物）",
      "time_of_day": "night",
      "primary_light": "统一现场光源与色温描述"
    }
  ],
  "shots": [
    {
      "id": "s1-1",
      "shot_no": 1,
      "scene_id": "sc_1",
      "framing": "cu|mcu|ms|fs|ws|empty",
      "camera_angle": "平视微侧|略俯|仰拍|过肩",
      "camera_move": "固定机位|平稳横移",
      "character_ids": ["c1"],
      "blocking_and_action": "单一连贯的肢体与微表情动作（不含台词引号或【】）",
      "eyeline_target": "明确的画内对手或画外偏轴25度视线落点（严禁看镜头）",
      "emotion": "情绪词",
      "continuity_mode": "fresh_anchor|bounded_carry",
      "nominal_duration_sec": 3.5,
      "dialogue_turns": [
        {
          "speaker_id": "c1",
          "text": "纯净台词文本",
          "delivery": "onscreen|offscreen_vo|inner_monologue",
          "emotion": "语气",
          "concurrent_action": "说话同时进行的转头、眼神变化或手部道具动作",
          "listener_reaction": "同场另一名角色倾听时的视线与微表情反应（单人镜留空）",
          "pre_pause_sec": 0.5
        }
      ]
    }
  ]
}
"""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw_text, re.DOTALL)
    candidate = fenced.group(1) if fenced else raw_text.strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM output did not contain a valid JSON object: {raw_text[:300]!r}")
    return json.loads(candidate[start : end + 1])


def split_overlong_dialogue_shots(shots: list[ShotSpec], *, max_turns_per_shot: int = 2) -> list[ShotSpec]:
    """Automatically split >2-turn dialogue shots into clean Shot / Reverse-Shot cuts."""
    result: list[ShotSpec] = []
    for shot in shots:
        if len(shot.dialogue_turns) <= max_turns_per_shot:
            result.append(shot)
            continue

        chunks = [
            shot.dialogue_turns[i : i + max_turns_per_shot]
            for i in range(0, len(shot.dialogue_turns), max_turns_per_shot)
        ]
        for part_idx, chunk in enumerate(chunks):
            reindexed = [
                turn.model_copy(update={"index": local_i}) for local_i, turn in enumerate(chunk)
            ]
            # Focus tight shot-reverse-shot on active speakers when splitting long exchanges
            part_speakers = []
            for t in reindexed:
                if (
                    t.delivery == "onscreen"
                    and t.speaker_id in shot.character_ids
                    and t.speaker_id not in part_speakers
                ):
                    part_speakers.append(t.speaker_id)

            sub_id = f"{shot.id}-p{part_idx + 1}"
            result.append(
                shot.model_copy(
                    update={
                        "id": sub_id,
                        "sub_index": part_idx,
                        "framing": "mcu" if len(part_speakers) == 1 and shot.framing == "ms" else shot.framing,
                        "character_ids": part_speakers or shot.character_ids,
                        "dialogue_turns": reindexed,
                        "continuity_mode": "fresh_anchor",
                        "carry_from_shot_id": None,
                        "seed": (shot.seed + part_idx * 17) & 0x7FFFFFFF,
                    }
                )
            )
    return result


def openai_compatible_completion(
    system_prompt: str,
    user_prompt: str,
    *,
    api_base: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    base = (api_base or os.environ.get("HYDRA_LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    key = api_key or os.environ.get("HYDRA_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "Missing LLM API key: set `HYDRA_LLM_API_KEY` (or `OPENAI_API_KEY`) to run `hydra compile`."
        )
    chosen_model = model or os.environ.get("HYDRA_LLM_MODEL") or "gpt-4o"

    resp = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": chosen_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
        },
        timeout=180.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return str(data["choices"][0]["message"]["content"])


def compile_script_to_episode_spec(
    script_text: str,
    cfg: HydraConfig | None = None,
    *,
    episode: int = 1,
    completion_fn: LLMCompletionFn | None = None,
) -> HydraEpisodeSpec:
    """Compile raw story/script markdown into a validated, timeline-solved `HydraEpisodeSpec v1`."""
    config = cfg or HydraConfig()
    call_llm = completion_fn or openai_compatible_completion
    user_msg = f"请将以下第 {episode} 集剧本/梗概编译为 Hydra 标准分镜 JSON：\n\n{script_text.strip()}"
    raw_reply = call_llm(COMPILER_SYSTEM_PROMPT, user_msg)
    payload = _extract_json_object(raw_reply)

    project_id = str(payload.get("project_id") or "hydra_project")
    title = str(payload.get("title") or project_id)

    characters: dict[str, CharacterSpec] = {}
    for rc in payload.get("characters") or []:
        cid = str(rc["id"])
        v_desc = str(rc.get("voice_description") or "").strip()
        characters[cid] = CharacterSpec(
            id=cid,
            display_name=str(rc.get("display_name") or cid).strip(),
            character_key=str(rc.get("character_key") or rc.get("display_name") or cid).strip(),
            face_hair_anchor=str(rc.get("face_hair_anchor") or ""),
            upper_garment_anchor=str(rc.get("upper_garment_anchor") or ""),
            lower_garment_anchor=str(rc.get("lower_garment_anchor") or ""),
            voice=VoiceSpec(description=v_desc, speaker_tag=cid) if v_desc else None,
        )

    scenes: dict[str, SceneSpec] = {}
    for sc in payload.get("scenes") or []:
        sid = str(sc["id"])
        tod = str(sc.get("time_of_day") or "interior_controlled")
        if tod not in ("day", "dusk", "night", "interior_controlled"):
            tod = "interior_controlled"
        scenes[sid] = SceneSpec(
            id=sid,
            label=str(sc.get("label") or sid),
            environment_anchor=str(sc.get("environment_anchor") or sid),
            lighting_rig=LightingRig(
                time_of_day=tod,  # type: ignore[arg-type]
                primary_light=str(sc.get("primary_light") or "写实影视克制布光"),
            ),
        )

    shots: list[ShotSpec] = []
    for idx, rs in enumerate(payload.get("shots") or []):
        shot_id = str(rs.get("id") or f"s{episode}-{idx + 1}")
        seed = int.from_bytes(
            hashlib.sha256(f"{project_id}:{shot_id}".encode()).digest()[:4], "big"
        ) & 0x7FFFFFFF
        turns = [
            DialogueTurn(
                index=t_i,
                speaker_id=str(t["speaker_id"]),
                text=str(t["text"]),
                delivery=str(t.get("delivery") or "onscreen"),  # type: ignore[arg-type]
                emotion=str(t.get("emotion") or ""),
                concurrent_action=str(t.get("concurrent_action") or "").replace("【", "").replace("】", ""),
                listener_reaction=str(t.get("listener_reaction") or "").replace("【", "").replace("】", ""),
                pre_pause_sec=float(t["pre_pause_sec"]) if t.get("pre_pause_sec") is not None else None,
            )
            for t_i, t in enumerate(rs.get("dialogue_turns") or [])
        ]
        shots.append(
            ShotSpec(
                id=shot_id,
                episode=episode,
                shot_no=int(rs.get("shot_no") or (idx + 1)),
                scene_id=str(rs["scene_id"]),
                framing=str(rs.get("framing") or "ms"),  # type: ignore[arg-type]
                camera_angle=str(rs.get("camera_angle") or "平视微侧"),
                camera_move=str(rs.get("camera_move") or "固定机位"),
                character_ids=[str(c) for c in (rs.get("character_ids") or [])][:2],
                blocking_and_action=str(rs.get("blocking_and_action") or "自然表演").replace("【", "").replace("】", ""),
                eyeline_target=str(rs.get("eyeline_target") or "").replace("【", "").replace("】", ""),
                emotion=str(rs.get("emotion") or ""),
                dialogue_turns=turns,
                continuity_mode=(
                    "bounded_carry" if rs.get("continuity_mode") == "bounded_carry" else "fresh_anchor"
                ),
                nominal_duration_sec=float(rs.get("nominal_duration_sec") or 3.5),
                seed=seed,
            )
        )

    shots = split_overlong_dialogue_shots(shots, max_turns_per_shot=2)
    spec = HydraEpisodeSpec(
        project_id=project_id,
        title=title,
        episode=episode,
        characters=characters,
        scenes=scenes,
        shots=shots,
    )
    spec = plan_episode_continuity(spec, max_carry_hops=config.keyframe.max_carry_hops)
    spec = solve_episode_timelines(spec, config.timeline)
    return plan_episode_music_and_sfx(spec)
