"""Cloud High-VRAM `Qwen4-35B-A3B` Multimodal Director & Semantic Video QA Client.

Designed specifically for co-deployment on A100 (40GB/80GB) cloud instances alongside ComfyUI:
1. **Stage 2 Subtext & Breath Acting Director (`direct_episode_dialogue_subtext`)**:
   Reads the entire episode screenplay & character dynamics in one context window (`reasoning_effort="high"`)
   to synthesize nuanced per-line acting instructions (`instruct_cn`), breath-pause punctuation (`……`),
   and target speaking rates (`target_cps_min..max`) for `VoxCPM2` / `IndexTTS-2`, guarded by a strict
   lexical-identity verifier so script words can never be mutated.
2. **Stage 3 Opening-vs-Tail Anchor Pair Auditor (`audit_opening_and_tail_pair`)**:
   Inspects `<shot_id>.png` (`frame_idx=0`) and `<shot_id>_tail.png` (`frame_idx=-1`) side-by-side to ensure
   unconscious characters keep eyes shut, props/wardrobe stay consistent, and camera framing scale matches.
3. **Stage 5 Video Acting & Continuity Semantic QA (`audit_rendered_clip_acting`)**:
   Audits rendered H3 video clips (via native MP4 `video_url` or timestamped keyframe sequence) for semantic
   acting bugs invisible to pixel/optical gates: unconscious actors opening eyes, silent listeners mouthing
   the speaker's words (lip crosstalk), extra hands/props, 180-degree axis flips, or fourth-wall lens stares,
   emitting actionable `prompt_repair_hint` & `negative_boost_terms` for Stage 4 closed-loop self-healing.
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from ..config import DirectorVLMConfig
from ..schema.assets import SceneSpec
from ..schema.episode import HydraEpisodeSpec, ShotSpec

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_LEXICAL_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


@dataclass(frozen=True)
class SubtextActingDirective:
    shot_id: str
    turn_index: int
    emo_category: str
    instruct_cn: str
    paced_text: str
    target_cps_min: float
    target_cps_max: float
    emo_alpha: float = 0.85


@dataclass(frozen=True)
class TailPairSemanticVerdict:
    passed: bool
    issues: list[str] = field(default_factory=list)
    repair_hint: str = ""
    skipped: bool = False


@dataclass(frozen=True)
class VideoActingVerdict:
    passed: bool
    defects: list[str] = field(default_factory=list)
    prompt_repair_hint: str = ""
    negative_boost_terms: str = ""
    skipped: bool = False


def strip_thinking_and_parse_json(raw_text: str) -> dict[str, Any]:
    """Strip Qwen4 `<think>...</think>` reasoning trace and parse structured JSON object."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    m_fence = _FENCED_JSON_RE.search(cleaned)
    if m_fence:
        return json.loads(m_fence.group(1))

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return json.loads(cleaned[first_brace : last_brace + 1])
    raise ValueError(f"No valid JSON object found in VLM response: {cleaned[:240]}")


def preserve_verbatim_lexical_tokens(original_text: str, candidate_paced_text: str) -> str:
    """Accept breath-punctuation refinement (`……`/`，`) ONLY if every spoken character is identical."""
    cand = candidate_paced_text.strip()
    if not cand:
        return original_text
    orig_tokens = "".join(_LEXICAL_CHAR_RE.findall(original_text))
    cand_tokens = "".join(_LEXICAL_CHAR_RE.findall(cand))
    if orig_tokens and orig_tokens == cand_tokens:
        return cand
    return original_text


def _encode_rgb_jpeg_data_url(
    rgb: np.ndarray,
    *,
    max_edge: int = 768,
    stamp_label: str | None = None,
    quality: int = 86,
) -> str:
    """Resize RGB frame and encode as `data:image/jpeg;base64,...` for VLM vision input."""
    h, w = rgb.shape[:2]
    scale = min(1.0, float(max_edge) / float(max(h, w, 1)))
    canvas = (
        cv2.resize(rgb, (max(16, round(w * scale)), max(16, round(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else rgb.copy()
    )
    if stamp_label:
        cv2.rectangle(canvas, (6, 6), (min(canvas.shape[1] - 6, 175), 32), (12, 14, 18), -1)
        cv2.putText(
            canvas,
            stamp_label,
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (245, 248, 252),
            1,
            cv2.LINE_AA,
        )
    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed encoding RGB frame to JPEG for Director VLM")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class Qwen4DirectorClient:
    """OpenAI-compatible multimodal client tailored for `Qwen4-35B-A3B` on cloud A100 GPUs."""

    def __init__(
        self,
        cfg: DirectorVLMConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self._transport = transport

    @property
    def is_enabled(self) -> bool:
        return bool(self.cfg.enabled)

    def _resolve_api_key(self) -> str:
        return os.environ.get("HYDRA_DIRECTOR_VLM_API_KEY") or self.cfg.api_key or "EMPTY"

    def _chat_json(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str | None = None,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        effort = reasoning_effort or self.cfg.reasoning_effort
        url = f"{self.cfg.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": 0.15,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "chat_template_kwargs": {
                "reasoning_effort": effort,
                "enable_thinking": effort != "off",
            },
        }
        headers = {"Authorization": f"Bearer {self._resolve_api_key()}"}
        with httpx.Client(timeout=self.cfg.timeout_sec, transport=self._transport) as http:
            resp = http.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return strip_thinking_and_parse_json(str(content))

    def direct_episode_dialogue_subtext(
        self,
        spec: HydraEpisodeSpec,
    ) -> dict[tuple[str, int], SubtextActingDirective]:
        """Compile episode-wide subtext acting instructions & short-drama CPS bands via Qwen4-35B-A3B."""
        if not (self.cfg.enabled and self.cfg.enable_speech_subtext_director):
            return {}

        turns_manifest: list[dict[str, Any]] = []
        for shot in spec.shots:
            scene = spec.scenes[shot.scene_id]
            for turn in shot.dialogue_turns:
                char = spec.characters.get(turn.speaker_id)
                turns_manifest.append(
                    {
                        "shot_id": shot.id,
                        "turn_index": turn.index,
                        "scene": scene.label,
                        "blocking": shot.blocking_and_action,
                        "speaker_id": turn.speaker_id,
                        "speaker_persona": char.face_hair_anchor if char else turn.speaker_id,
                        "delivery": turn.delivery,
                        "script_emotion": turn.emotion,
                        "text": turn.text,
                    }
                )
        if not turns_manifest:
            return {}

        sys_prompt = (
            "你是竖屏真人精品短剧的资深声音导演与表演指导。请通读全集分镜与前后剧情潜台词，"
            "为每一句对白生成精细的可控神经语音表演指令（用于 VoxCPM2 / IndexTTS-2 录音棚级合成）。\n"
            "严格要求：\n"
            "1. `instruct_cn` 必须写出具体的气息、嗓音质感、潜台词重音与情绪层次（如“劫后余生虚弱发抖的气声哭腔，句尾哽咽破碎”"
            "或“急诊走廊十万火急下令，吐字如刀干脆利落”），绝不用空泛套话；\n"
            "2. `paced_text` 绝对禁止增删或改写原台词的任何一个汉字/字母/数字！仅允许在确需深呼吸哽咽处将逗号微调为 `……`；\n"
            "3. `target_cps_min` 与 `target_cps_max`（每秒汉字数）须贴合爆款短剧节奏：紧急下令/惊恐疾呼 5.2~6.4，"
            "日常对白/怒斥 4.7~5.6，悲怆哭诉/阴冷低语 3.8~4.6；\n"
            "4. 仅输出合法 JSON 对象：{\"directives\": [{\"shot_id\": \"...\", \"turn_index\": 0, "
            "\"emo_category\": \"...\", \"instruct_cn\": \"...\", \"paced_text\": \"...\", "
            "\"target_cps_min\": 4.8, \"target_cps_max\": 5.6, \"emo_alpha\": 0.85}]}"
        )
        user_prompt = json.dumps(
            {"episode": spec.episode, "title": spec.title, "turns": turns_manifest},
            ensure_ascii=False,
        )

        try:
            parsed = self._chat_json(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                reasoning_effort=self.cfg.subtext_reasoning_effort,
                max_tokens=3072,
            )
        except (httpx.HTTPError, ValueError, KeyError):
            if self.cfg.strict_fail_open:
                return {}
            raise

        orig_lookup = {
            (s.id, t.index): t.text for s in spec.shots for t in s.dialogue_turns
        }
        out: dict[tuple[str, int], SubtextActingDirective] = {}
        for item in parsed.get("directives", []):
            key = (str(item.get("shot_id", "")), int(item.get("turn_index", -1)))
            if key not in orig_lookup:
                continue
            cps_min = max(3.2, min(6.6, float(item.get("target_cps_min", 4.6))))
            cps_max = max(cps_min + 0.3, min(7.0, float(item.get("target_cps_max", cps_min + 0.8))))
            safe_text = preserve_verbatim_lexical_tokens(
                orig_lookup[key], str(item.get("paced_text", orig_lookup[key]))
            )
            instruct_cn = str(item.get("instruct_cn", "")).strip()
            if not instruct_cn:
                continue
            out[key] = SubtextActingDirective(
                shot_id=key[0],
                turn_index=key[1],
                emo_category=str(item.get("emo_category", "vlm_directed")),
                instruct_cn=instruct_cn,
                paced_text=safe_text,
                target_cps_min=round(cps_min, 2),
                target_cps_max=round(cps_max, 2),
                emo_alpha=max(0.5, min(1.0, float(item.get("emo_alpha", 0.85)))),
            )
        return out

    def audit_opening_and_tail_pair(
        self,
        shot: ShotSpec,
        scene: SceneSpec,
        opening_rgb: np.ndarray,
        tail_rgb: np.ndarray,
    ) -> TailPairSemanticVerdict:
        """Verify semantic & state continuity between `<shot_id>.png` (`f0`) and `<shot_id>_tail.png` (`f-1`)."""
        if not (self.cfg.enabled and self.cfg.enable_tail_anchor_pair_audit):
            return TailPairSemanticVerdict(passed=True, skipped=True)

        open_url = _encode_rgb_jpeg_data_url(opening_rgb, stamp_label="Frame 0 (Opening)")
        tail_url = _encode_rgb_jpeg_data_url(tail_rgb, stamp_label="Frame -1 (Tail)")

        prompt = (
            f"请对比同一固定机位镜头的首帧（图1）与尾帧锚点（图2）。\n"
            f"- 场景：{scene.label}（{scene.environment_anchor}）\n"
            f"- 调度与状态要求：{shot.blocking_and_action}\n"
            "请核查以下3项致命穿帮：\n"
            "1. 镜头景别与人物占画面比例是否完全一致（图2绝不能推近放大变成大脸特写）；\n"
            "2. 若调度要求某角色“昏迷 / 双目紧闭 / unconscious”，图2中该角色双眼是否依然严格紧闭；\n"
            "3. 角色服装、五官年龄及主要家具结构是否无突变或畸形。\n"
            "仅输出 JSON：{\"passed\": true/false, \"issues\": [\"...\"], \"repair_hint\": \"...\"}"
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": open_url}},
                    {"type": "image_url", "image_url": {"url": tail_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            parsed = self._chat_json(messages, reasoning_effort=self.cfg.reasoning_effort, max_tokens=768)
            passed = bool(parsed.get("passed", True))
            issues = [str(x) for x in (parsed.get("issues") or []) if str(x).strip()]
            hint = str(parsed.get("repair_hint", "")).strip()
            return TailPairSemanticVerdict(passed=passed, issues=issues, repair_hint=hint)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            if self.cfg.strict_fail_open:
                return TailPairSemanticVerdict(
                    passed=True, issues=[f"vlm_skipped:{type(exc).__name__}"], skipped=True
                )
            raise

    def audit_rendered_clip_acting(
        self,
        clip_path: Path,
        shot: ShotSpec,
        scene: SceneSpec,
        frames_rgb: list[np.ndarray],
    ) -> VideoActingVerdict:
        """Run Stage 5 semantic acting, lip-attribution & continuity QA on rendered MP4 clip."""
        if not (self.cfg.enabled and self.cfg.enable_video_acting_qa):
            return VideoActingVerdict(passed=True, skipped=True)
        if not frames_rgb and not clip_path.exists():
            return VideoActingVerdict(passed=True, skipped=True)

        onscreen_lines = [
            f"{t.speaker_id}({t.resolved_start_sec or 0:.1f}s-{t.resolved_end_sec or 0:.1f}s): 「{t.text}」"
            for t in shot.dialogue_turns
            if t.delivery == "onscreen"
        ]
        vo_lines = [
            f"{t.speaker_id}[画外音/内心独白，画面内不张嘴]: 「{t.text}」"
            for t in shot.dialogue_turns
            if t.delivery != "onscreen"
        ]
        dur_sec = shot.timeline.grid_duration_sec if shot.timeline else 5.0

        rubric = (
            f"你是真人影视短剧成片质检导演。请严格审查该镜头（时长 {dur_sec:.2f}s）：\n"
            f"- 镜号：{shot.id} ｜ 景别：{shot.framing} ｜ 运镜：{shot.camera_move}\n"
            f"- 场景：{scene.label}（{scene.environment_anchor}）\n"
            f"- 角色动作与状态要求：{shot.blocking_and_action}\n"
            f"- 同期开口台词：{'; '.join(onscreen_lines) if onscreen_lines else '无（画面内所有人必须闭嘴）'}\n"
            f"- 画外音/独白：{'; '.join(vo_lines) if vo_lines else '无'}\n\n"
            "重点排查以下 5 类传统像素算法查不出的语义穿帮（仅在明显严重穿帮时判 `passed: false`）：\n"
            "1. 状态违背：明确写了“双目紧闭/深度昏迷”的角色中途睁开眼睛或坐起；或者写明“画外音/无同期对白”但角色在画面里大张嘴念词；\n"
            "2. 串嘴穿帮：双人镜头中，非说话方（倾听者）跟着说话方同步乱张嘴念词；\n"
            "3. 肢体与道具畸变：出现第三只手、杯子/手机/病历夹凭空穿模分裂或严重面部崩坏；\n"
            "4. 破第四面墙：角色突然扭头死盯摄影机镜头像拍证件照；\n"
            "5. 镜头内部硬跳切或猛烈怼脸推镜：单镜头中途突然跳切成另一个机位，或明显推近成大脸特写。\n"
            "若 `passed` 为 `false`，请在 `prompt_repair_hint` 给出 1 句简短精准的英文/中文正向约束指令，"
            "在 `negative_boost_terms` 给出逗号分隔的负向屏蔽词。\n"
            "仅输出 JSON：{\"passed\": true/false, \"defects\": [\"...\"], "
            "\"prompt_repair_hint\": \"...\", \"negative_boost_terms\": \"...\"}"
        )

        content_blocks: list[dict[str, Any]] = []
        if self.cfg.video_input_mode == "native_mp4" and clip_path.exists():
            mp4_b64 = base64.b64encode(clip_path.read_bytes()).decode("ascii")
            content_blocks.append(
                {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{mp4_b64}"}}
            )
        else:
            n_pick = min(len(frames_rgb), self.cfg.video_qa_sample_frames)
            idxs = np.linspace(0, len(frames_rgb) - 1, num=n_pick, dtype=int)
            for rank, f_idx in enumerate(idxs):
                t_stamp = (rank / max(1, n_pick - 1)) * dur_sec
                url = _encode_rgb_jpeg_data_url(
                    frames_rgb[int(f_idx)],
                    max_edge=640,
                    stamp_label=f"t={t_stamp:.2f}s",
                )
                content_blocks.append({"type": "image_url", "image_url": {"url": url}})

        content_blocks.append({"type": "text", "text": rubric})

        try:
            parsed = self._chat_json(
                [{"role": "user", "content": content_blocks}],
                reasoning_effort=self.cfg.reasoning_effort,
                max_tokens=1024,
            )
            passed = bool(parsed.get("passed", True))
            defects = [str(d) for d in (parsed.get("defects") or []) if str(d).strip()]
            repair = str(parsed.get("prompt_repair_hint", "")).strip()
            neg_boost = str(parsed.get("negative_boost_terms", "")).strip(" ,")
            return VideoActingVerdict(
                passed=passed,
                defects=defects,
                prompt_repair_hint=repair,
                negative_boost_terms=neg_boost,
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            if self.cfg.strict_fail_open:
                return VideoActingVerdict(
                    passed=True,
                    defects=[f"vlm_skipped:{type(exc).__name__}"],
                    skipped=True,
                )
            raise
