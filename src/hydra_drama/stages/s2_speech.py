"""Stage 2 orchestrator: Expressive Drama Speech (`comfy_t8` | `openai_tts` | `edge_expressive`) & Grid WAV.

Eliminates flat "news-anchor / teleprompter" prosody that locks H3 actors into stiff recitation:
1. Uses `MiniMaxH3SpeechStudioT8` natively when installed on the GPU host;
2. Supports expressive actor-directed `gpt-4o-mini-tts` (`/v1/audio/speech` with `instructions`)
   when `HYDRA_TTS_API_KEY` is set;
3. Upgrades zero-key local fallback (`edge_expressive`) to:
   - Ban broadcast news-anchor voices (`zh-CN-YunyangNeural`) in favor of novel/conversational voices;
   - Map character age & `turn.emotion` / `turn.delivery` to dynamic `(rate, pitch)` contours;
   - Split multi-clause lines at dramatic punctuation (`，`, `；`, `……`, `——`, `？`, `！`) and stitch
     desilenced clauses with organic human thought/breath micro-pauses (`0.14s–0.30s`) so H3's face
     and head have natural breathing beats to turn, blink, and react!
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from ..comfy.client import ComfyHttpClient
from ..comfy.preflight import PreflightReport
from ..compiler.audio_track import (
    assemble_grid_aligned_wav,
    desilence_audio,
    match_channels,
    read_wav_float32,
    write_wav_pcm16,
)
from ..compiler.timeline import solve_shot_timeline
from ..config import HydraConfig
from ..schema.assets import CharacterSpec, VoiceSpec
from ..schema.episode import DialogueTurn, HydraEpisodeSpec
from ..schema.manifest import ArtifactRecord, RunManifest, compute_stage_digest, sha256_file
from ..vlm.qwen4_director import Qwen4DirectorClient, SubtextActingDirective
from ..workflows.t8_speech import build_t8_shot_speech_workflow

# Exclude `zh-CN-YunyangNeural` (CCTV News Anchor) from dramatic acting pools!
_MALE_DRAMA_VOICES: tuple[str, ...] = (
    "zh-CN-YunxiNeural",
    "zh-CN-YunjianNeural",
)
_FEMALE_DRAMA_VOICES: tuple[str, ...] = (
    "zh-CN-XiaoyiNeural",
    "zh-CN-XiaoxiaoNeural",
)
_FEMALE_HINT_RE = re.compile(r"女|姐|妹|姨|婆|娘|护|female|woman|girl|nurse|薇|苏|晴|雪|娜", re.IGNORECASE)
_AGE_NUM_RE = re.compile(r"(\d{1,2})\s*(?:岁|yo|year)", re.IGNORECASE)
_CLAUSE_KEEP_PUNCT_RE = re.compile(r"[^，,；;！？!?…—]+[，,；;！？!?…—]*")
_SPOKEN_UNIT_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


# IndexTTS-2 official 8-dim emotion direction vectors (unit-scale before `emo_alpha` & `max_sum` clamp):
# Order: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
# CRITICAL IndexTTS-2 invariant (verified in `indextts/infer_v2.py` L570):
#   `emovec = sum(w_i * E_i) + (1 - sum(w)) * E_spk`
# `infer()` does NOT auto-call `normalize_emo_vec` and ignores `emo_alpha` when `emo_vector` is passed!
# Therefore if `sum(w) > 1.0`, `(1 - sum(w))` becomes NEGATIVE and pushes the model into extreme shouting!
# Calibrated film-acting targets keep `sum(effective_w) in [0.22, 0.44]` for normal drama dialogue
# (preserving 56%–78% natural speaker baseline) and `[0.55, 0.76]` ONLY for extreme sob/crisis beats.
INDEXTTS2_EMO_BIAS: tuple[float, ...] = (0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625)

EMO_CATEGORY_VECTORS: dict[str, tuple[float, float, float, float, float, float, float, float]] = {
    "panic_scream": (0.0, 0.16, 0.10, 0.58, 0.0, 0.0, 0.22, 0.0),
    "urgent_command": (0.0, 0.34, 0.0, 0.22, 0.0, 0.0, 0.12, 0.0),
    "urgent_plea": (0.0, 0.06, 0.48, 0.28, 0.0, 0.14, 0.0, 0.0),
    "worried_ask": (0.0, 0.0, 0.36, 0.22, 0.0, 0.14, 0.0, 0.0),
    "angry_firm": (0.0, 0.52, 0.0, 0.0, 0.22, 0.0, 0.0, 0.0),
    "cheerful_bright": (0.62, 0.0, 0.0, 0.0, 0.0, 0.0, 0.16, 0.0),
    "tragic_sob": (0.0, 0.0, 0.58, 0.08, 0.0, 0.28, 0.0, 0.0),
    "cold_menace": (0.0, 0.14, 0.0, 0.0, 0.42, 0.22, 0.0, 0.0),
    "intimate_murmur": (0.0, 0.0, 0.22, 0.0, 0.0, 0.42, 0.0, 0.0),
    "warm_gentle": (0.46, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}


def scale_indextts2_emo_vector(
    raw_vec: tuple[float, ...] | list[float],
    emo_alpha: float,
    *,
    max_sum: float = 0.78,
    apply_bias: bool = True,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Scale raw 8-dim emotion direction by `emo_alpha` and clamp strictly inside convex hull (`sum <= max_sum`)."""
    alpha = max(0.0, min(1.0, float(emo_alpha)))
    vec = [max(0.0, float(v)) * alpha for v in raw_vec[:8]]
    while len(vec) < 8:
        vec.append(0.0)
    if apply_bias:
        vec = [v * b for v, b in zip(vec, INDEXTTS2_EMO_BIAS, strict=True)]
    total = sum(vec)
    if total > max_sum and total > 0.0:
        factor = max_sum / total
        vec = [v * factor for v in vec]
    return tuple(round(v, 4) for v in vec)  # type: ignore[return-value]


@dataclass(frozen=True)
class DramaticActingPlan:
    emo_category: str
    instruct_cn: str
    target_cps_min: float
    target_cps_max: float
    emo_alpha: float
    emo_vector: tuple[float, float, float, float, float, float, float, float] = (
        0.22,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


def resolve_emo_vector(
    emo_category: str,
    *,
    emo_alpha: float = 0.55,
) -> tuple[float, float, float, float, float, float, float, float]:
    base = EMO_CATEGORY_VECTORS.get(emo_category, EMO_CATEGORY_VECTORS["warm_gentle"])
    return scale_indextts2_emo_vector(base, emo_alpha)


def compile_dramatic_acting_direction(
    turn: DialogueTurn,
    char: CharacterSpec | None,
    voice: VoiceSpec,
) -> DramaticActingPlan:
    """Compile rich acting instruction and target Mandarin short-drama speaking rate (chars/sec)."""
    emo = f"{turn.emotion} {turn.delivery} {turn.text}".lower()
    if any(k in emo for k in ("惊恐", "哭喊", "尖叫", "绝望喊", "抓紧", "panic", "scream")):
        alpha = 0.76
        return DramaticActingPlan(
            emo_category="panic_scream",
            instruct_cn="极度惊恐危急地失声疾呼哭喊，气息剧烈紧绷带颤音与破音感，语速极快急促有力",
            target_cps_min=5.2,
            target_cps_max=6.6,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("panic_scream", emo_alpha=alpha),
        )
    if any(k in emo for k in ("严厉", "急喊", "果断", "干脆", "紧迫", "警觉", "低喝", "站住", "立刻", "马上去")):
        alpha = 0.62
        return DramaticActingPlan(
            emo_category="urgent_command",
            instruct_cn="在紧急现场果断干脆、语速紧凑急促有力地发号施令或警觉喝问，重音利落绝不拖沓",
            target_cps_min=5.1,
            target_cps_max=6.4,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("urgent_command", emo_alpha=alpha),
        )
    if any(k in emo for k in ("关切", "担忧", "急事", "出什么事", "询问")):
        alpha = 0.52
        return DramaticActingPlan(
            emo_category="worried_ask",
            instruct_cn="居家实拍克制轻声地带着担忧与关切轻问，语气真实柔和贴近日常对话，绝不大喊大叫",
            target_cps_min=4.5,
            target_cps_max=5.5,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("worried_ask", emo_alpha=alpha),
        )
    if any(k in emo for k in ("焦灼", "急促", "沉痛", "呼唤", "醒过来", "千万别放弃")):
        alpha = 0.66
        return DramaticActingPlan(
            emo_category="urgent_plea",
            instruct_cn="情绪焦灼紧迫又饱含深情与痛惜，气息急促带轻微颤抖，克制而充满感染力",
            target_cps_min=5.0,
            target_cps_max=6.0,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("urgent_plea", emo_alpha=alpha),
        )
    if any(k in emo for k in ("严词", "回绝", "愤怒", "怒斥", "绝不会碰")):
        alpha = 0.54
        return DramaticActingPlan(
            emo_category="angry_firm",
            instruct_cn="神情冷峻威严、压住怒火沉稳有力地严词回绝，低沉克制掷地有声，绝不嘶吼大喊",
            target_cps_min=4.7,
            target_cps_max=5.6,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("angry_firm", emo_alpha=alpha),
        )
    if any(k in emo for k in ("兴奋", "雀跃", "欢快", "开心", "海边")):
        alpha = 0.55
        return DramaticActingPlan(
            emo_category="cheerful_bright",
            instruct_cn="自然充满阳光朝气与轻快笑意，语调自然上扬、节奏松弛灵动",
            target_cps_min=5.1,
            target_cps_max=6.1,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("cheerful_bright", emo_alpha=alpha),
        )
    if any(k in emo for k in ("悲怆", "凄楚", "哽咽", "悲伤", "哀伤", "碎在路上", "好冷")):
        alpha = 0.64
        return DramaticActingPlan(
            emo_category="tragic_sob",
            instruct_cn="克制悲痛、嗓音微颤带着压抑哽咽与脆弱呼吸气声轻声倾诉，真实破碎感",
            target_cps_min=3.8,
            target_cps_max=4.6,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("tragic_sob", emo_alpha=alpha),
        )
    if any(k in emo for k in ("阴冷", "威胁", "狠辣", "杀", "活口", "小心刹车", "低语", "敷衍")):
        alpha = 0.52
        return DramaticActingPlan(
            emo_category="cold_menace",
            instruct_cn="压低嗓音、漫不经心带着阴冷蔑视与危险压迫感的低沉气声冷冷开口，绝不高声喊叫",
            target_cps_min=4.1,
            target_cps_max=4.9,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("cold_menace", emo_alpha=alpha),
        )
    if any(k in emo for k in ("深情", "轻喃", "熟悉", "inner_monologue")):
        alpha = 0.52
        return DramaticActingPlan(
            emo_category="intimate_murmur",
            instruct_cn="带着细腻颤动的心绪与恍惚深情的轻柔气声低喃，呼吸自然贴耳",
            target_cps_min=4.1,
            target_cps_max=4.9,
            emo_alpha=alpha,
            emo_vector=resolve_emo_vector("intimate_murmur", emo_alpha=alpha),
        )
    alpha = 0.48
    return DramaticActingPlan(
        emo_category="warm_gentle",
        instruct_cn="自然松弛的真人影视实拍生活化口语，带着温和真挚的情感温度与真实气口，严禁播音朗诵腔",
        target_cps_min=4.7,
        target_cps_max=5.6,
        emo_alpha=alpha,
        emo_vector=resolve_emo_vector("warm_gentle", emo_alpha=alpha),
    )


def compact_internal_dead_pauses(
    pcm: np.ndarray,
    sample_rate: int,
    *,
    has_ellipsis: bool = False,
) -> np.ndarray:
    """Trim unnatural internal dead-zero gaps (>130ms, or >260ms with `……`) while keeping natural breath."""
    if len(pcm) == 0:
        return pcm
    arr = match_channels(pcm, 2)
    hop = max(1, round(0.015 * sample_rate))
    max_pause_hops = round((0.26 if has_ellipsis else 0.11) / 0.015)
    keep_chunks: list[np.ndarray] = []
    silent_run = 0
    for pos in range(0, len(arr), hop):
        blk = arr[pos : pos + hop]
        rms = float(np.sqrt(np.mean(blk**2) + 1e-12))
        if rms < 0.008:
            silent_run += 1
            if silent_run <= max_pause_hops:
                keep_chunks.append(blk)
        else:
            silent_run = 0
            keep_chunks.append(blk)
    return np.concatenate(keep_chunks, axis=0) if keep_chunks else arr


def calibrate_dramatic_speaking_rate(
    clean_wav: Path,
    text: str,
    acting_plan: DramaticActingPlan,
    *,
    sample_rate: int = 32000,
) -> tuple[Path, float]:
    """Ensure active spoken pace matches Mandarin short-drama CPS target via pitch-preserving WSOLA."""
    arr, sr = read_wav_float32(clean_wav)
    has_ellipsis = "……" in text or "..." in text
    compacted = compact_internal_dead_pauses(arr, sr, has_ellipsis=has_ellipsis)
    trimmed, stats = desilence_audio(compacted, sr)
    write_wav_pcm16(clean_wav, match_channels(trimmed, 2), sr)
    dur_sec = max(0.20, stats.output_sec)

    n_units = len(_SPOKEN_UNIT_RE.findall(text))
    if n_units < 2:
        return clean_wav, dur_sec

    raw_cps = n_units / dur_sec
    if acting_plan.target_cps_min <= raw_cps <= acting_plan.target_cps_max:
        return clean_wav, dur_sec

    ffmpeg = _resolve_ffmpeg_bin()
    if not ffmpeg:
        return clean_wav, dur_sec

    target_mid = 0.5 * (acting_plan.target_cps_min + acting_plan.target_cps_max)
    tempo = max(0.74, min(1.38, target_mid / max(raw_cps, 0.5)))
    if abs(tempo - 1.0) < 0.04:
        return clean_wav, dur_sec

    stretched = clean_wav.with_name(clean_wav.stem + "_paced.wav")
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(clean_wav),
            "-filter:a",
            f"atempo={tempo:.4f}",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(stretched),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and stretched.exists():
        s_arr, s_sr = read_wav_float32(stretched)
        s_trim, s_stats = desilence_audio(s_arr, s_sr)
        write_wav_pcm16(clean_wav, match_channels(s_trim, 2), s_sr)
        stretched.unlink(missing_ok=True)
        return clean_wav, max(0.20, s_stats.output_sec)
    return clean_wav, dur_sec


@dataclass(frozen=True)
class ProsodyPlan:
    rate_pct: int
    pitch_hz: int
    clause_gap_sec: float

    @property
    def rate_str(self) -> str:
        return f"{self.rate_pct:+d}%"

    @property
    def pitch_str(self) -> str:
        return f"{self.pitch_hz:+d}Hz"


def _resolve_ffmpeg_bin() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        return None


def _infer_character_age(char: CharacterSpec | None, voice: VoiceSpec) -> int | None:
    blob = " ".join(filter(None, [char.face_hair_anchor if char else "", voice.description or ""]))
    m = _AGE_NUM_RE.search(blob)
    return int(m.group(1)) if m else None


def _select_edge_neural_voice(char: CharacterSpec | None, voice: VoiceSpec, speaker_id: str) -> str:
    if voice.library and voice.library.startswith(("zh-", "en-")):
        # Auto-replace broadcast news anchor `zh-CN-YunyangNeural` with conversational `zh-CN-YunxiNeural`
        if voice.library == "zh-CN-YunyangNeural":
            return "zh-CN-YunxiNeural"
        return voice.library

    hint_blob = " ".join(
        filter(
            None,
            [
                char.display_name if char else "",
                char.face_hair_anchor if char else "",
                voice.description or "",
            ],
        )
    )
    age = _infer_character_age(char, voice)
    if _FEMALE_HINT_RE.search(hint_blob):
        if age is not None and age <= 22:
            return "zh-CN-XiaoyiNeural"
        return "zh-CN-XiaoxiaoNeural"

    if age is not None and age >= 38:
        return "zh-CN-YunjianNeural"
    if age is not None and age <= 32:
        return "zh-CN-YunxiNeural"
    idx = int.from_bytes(hashlib.sha256(speaker_id.encode("utf-8")).digest()[:2], "big") % len(
        _MALE_DRAMA_VOICES
    )
    return _MALE_DRAMA_VOICES[idx]


def resolve_dramatic_prosody(
    turn: DialogueTurn,
    char: CharacterSpec | None,
    voice: VoiceSpec,
    *,
    base_gap_sec: float = 0.16,
) -> ProsodyPlan:
    """Derive natural dramatic speaking rate, pitch offset, and inter-clause breath pause."""
    age = _infer_character_age(char, voice)
    rate = 0
    pitch = 0
    gap = base_gap_sec

    # Age / persona baseline register
    if age is not None:
        if age <= 18:
            rate += 5
            pitch += 3
        elif age >= 42:
            rate -= 4
            pitch -= 6
        elif 24 <= age <= 32 and not _FEMALE_HINT_RE.search(char.face_hair_anchor if char else ""):
            pitch -= 2

    emo = f"{turn.emotion} {turn.delivery}".lower()
    if any(k in emo for k in ("惊恐", "急喊", "哭喊", "焦灼", "panic", "urgent")):
        rate += 22
        pitch += 6
        gap = max(0.05, base_gap_sec * 0.45)
    elif any(k in emo for k in ("严厉", "果断", "干脆", "紧迫", "警觉", "低喝")):
        rate += 18
        pitch += 2
        gap = max(0.05, base_gap_sec * 0.50)
    elif any(k in emo for k in ("悲怆", "轻喃", "绝望", "凄楚", "inner_monologue", "offscreen_vo")):
        rate -= 4
        pitch -= 3
        gap = base_gap_sec * 1.15
    elif any(k in emo for k in ("阴冷", "威胁", "狠辣", "严词", "凝重")):
        rate += 4
        pitch -= 4
        gap = base_gap_sec * 0.90
    elif any(k in emo for k in ("兴奋", "雀跃", "欢快", "开心")):
        rate += 16
        pitch += 4
        gap = max(0.06, base_gap_sec * 0.65)
    elif any(k in emo for k in ("温柔", "宠溺", "安抚", "轻柔", "关切")):
        rate += 6
        pitch += 0
        gap = base_gap_sec * 0.85

    return ProsodyPlan(
        rate_pct=max(-25, min(28, rate)),
        pitch_hz=max(-14, min(12, pitch)),
        clause_gap_sec=round(max(0.06, min(0.42, gap)), 3),
    )


def split_dramatic_clauses(text: str) -> list[tuple[str, float]]:
    """Split spoken line into clauses + relative pause multiplier after each clause."""
    normalized = text.replace("……", "…").replace("——", "—").strip()
    raw_parts = [p.strip() for p in _CLAUSE_KEEP_PUNCT_RE.findall(normalized) if p.strip()]
    if len(raw_parts) <= 1:
        return [(text.strip(), 1.0)]

    clauses: list[tuple[str, float]] = []
    for part in raw_parts:
        clean_alpha = re.sub(r"[，,；;！？!?…—\s]", "", part)
        if not clean_alpha:
            continue
        # Short 1-2 char interjections ("爸！", "姐，") take a quick crisp beat; ellipses/questions take a deeper breath
        if part.endswith(("…", "—")):
            mult = 1.45
        elif part.endswith(("？", "?", "！", "!")):
            mult = 1.25 if len(clean_alpha) >= 3 else 0.90
        elif len(clean_alpha) <= 2:
            mult = 0.75
        else:
            mult = 1.0
        clauses.append((part, mult))
    return clauses or [(text.strip(), 1.0)]


def _synthesize_edge_tts_mp3(
    text: str,
    neural_voice: str,
    dest_mp3: Path,
    *,
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> Path:
    import edge_tts

    dest_mp3.parent.mkdir(parents=True, exist_ok=True)

    async def _run() -> None:
        comm = edge_tts.Communicate(text=text, voice=neural_voice, rate=rate, pitch=pitch)
        await comm.save(str(dest_mp3))

    asyncio.run(_run())
    return dest_mp3


def _ensure_pcm_wav(src: Path, dest_wav: Path, sample_rate: int = 32000) -> Path:
    if src.suffix.lower() == ".wav":
        if src != dest_wav:
            shutil.copyfile(src, dest_wav)
        return dest_wav

    ffmpeg = _resolve_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError(
            f"Cannot decode compressed audio {src.name}: neither `ffmpeg` nor `imageio-ffmpeg` found."
        )
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dest_wav),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not dest_wav.exists():
        raise RuntimeError(f"Failed converting {src} to WAV: {proc.stderr[-500:]}")
    return dest_wav


def synthesize_expressive_edge_take(
    turn: DialogueTurn,
    char: CharacterSpec | None,
    voice: VoiceSpec,
    speaker_id: str,
    takes_dir: Path,
    shot_id: str,
    *,
    sample_rate: int = 32000,
    clause_breath_pause: bool = False,
    base_clause_gap_sec: float = 0.10,
    calibrate_speaking_rate: bool = True,
    acting_override: DramaticActingPlan | None = None,
    paced_text_override: str | None = None,
) -> tuple[Path, float]:
    """Synthesize an emotion-modulated stereo WAV take with full-sentence prosodic flow."""
    neural_name = _select_edge_neural_voice(char, voice, speaker_id)
    prosody = resolve_dramatic_prosody(turn, char, voice, base_gap_sec=base_clause_gap_sec)
    acting_plan = acting_override or compile_dramatic_acting_direction(turn, char, voice)
    spoken_text = paced_text_override or turn.text
    clauses = split_dramatic_clauses(spoken_text) if clause_breath_pause else [(spoken_text, 1.0)]

    segments: list[np.ndarray] = []
    for c_idx, (clause_text, gap_mult) in enumerate(clauses):
        c_mp3 = _synthesize_edge_tts_mp3(
            clause_text,
            neural_name,
            takes_dir / f"{shot_id}_t{turn.index}_c{c_idx}_edge.mp3",
            rate=prosody.rate_str,
            pitch=prosody.pitch_str,
        )
        c_pcm = _ensure_pcm_wav(
            c_mp3,
            takes_dir / f"{shot_id}_t{turn.index}_c{c_idx}_pcm.wav",
            sample_rate,
        )
        arr, sr = read_wav_float32(c_pcm)
        trimmed, _ = desilence_audio(arr, sr)
        trimmed = match_channels(trimmed, 2)
        segments.append(trimmed)
        if c_idx + 1 < len(clauses):
            pause_samples = round(prosody.clause_gap_sec * gap_mult * sample_rate)
            if pause_samples > 0:
                segments.append(np.zeros((pause_samples, 2), dtype=np.float32))

    combined = np.concatenate(segments, axis=0) if segments else np.zeros((round(0.25 * sample_rate), 2), dtype=np.float32)
    clean_take = write_wav_pcm16(takes_dir / f"{shot_id}_t{turn.index}_clean.wav", combined, sample_rate)
    if calibrate_speaking_rate:
        return calibrate_dramatic_speaking_rate(clean_take, turn.text, acting_plan, sample_rate=sample_rate)
    dur_sec = max(0.20, round(len(combined) / float(sample_rate), 4))
    return clean_take, dur_sec


def _synthesize_dramatic_http_take(
    turn: DialogueTurn,
    char: CharacterSpec | None,
    voice: VoiceSpec,
    speaker_id: str,
    takes_dir: Path,
    shot_id: str,
    *,
    api_url: str,
    voicebank_dir: str = "assets/voices",
    emo_refs_dir: str = "assets/emo_refs",
    indextts_emo_mode: str = "auto",
    sample_rate: int = 32000,
    calibrate_speaking_rate: bool = True,
    preserve_natural_pauses: bool = False,
    acting_override: DramaticActingPlan | None = None,
    paced_text_override: str | None = None,
) -> tuple[Path, float]:
    """Synthesize genuine emotional acting speech via GPU Dramatic Neural TTS endpoint (IndexTTS-2)."""
    acting_plan = acting_override or compile_dramatic_acting_direction(turn, char, voice)
    spoken_text = paced_text_override or turn.text
    vb_root = Path(voicebank_dir)
    # Canonical character base id (e.g. `c_linwei_icu` shares `c_linwei`'s vocal cords!)
    canonical_spk = speaker_id.removesuffix("_icu")
    ref_wav_path = vb_root / f"{canonical_spk}_ref.wav"
    if not ref_wav_path.exists() and (vb_root / f"{speaker_id}_ref.wav").exists():
        ref_wav_path = vb_root / f"{speaker_id}_ref.wav"

    ref_b64: str | None = None
    if ref_wav_path.exists():
        ref_b64 = base64.b64encode(ref_wav_path.read_bytes()).decode("ascii")

    emo_ref_b64: str | None = None
    emo_ref_path = Path(emo_refs_dir) / f"{acting_plan.emo_category}.wav"
    if emo_ref_path.exists() and emo_ref_path.stat().st_size > 1024:
        emo_ref_b64 = base64.b64encode(emo_ref_path.read_bytes()).decode("ascii")

    persona = " ".join(
        filter(
            None,
            [
                char.display_name if char else speaker_id,
                char.face_hair_anchor if char else "",
                voice.description or "",
            ],
        )
    )
    endpoint = api_url.rstrip("/")
    if not endpoint.endswith("/synthesize"):
        endpoint = f"{endpoint}/synthesize"

    resp = httpx.post(
        endpoint,
        json={
            "speaker_id": canonical_spk,
            "text": spoken_text,
            "emotion": turn.emotion,
            "delivery": turn.delivery,
            "emo_category": acting_plan.emo_category,
            "instruct_cn": acting_plan.instruct_cn,
            "emo_alpha": acting_plan.emo_alpha,
            "emo_vector": list(acting_plan.emo_vector),
            "emo_mode": indextts_emo_mode,
            "target_cps_min": acting_plan.target_cps_min,
            "target_cps_max": acting_plan.target_cps_max,
            "persona": persona,
            "ref_wav_b64": ref_b64,
            "emo_ref_wav_b64": emo_ref_b64,
        },
        timeout=180.0,
    )
    resp.raise_for_status()
    raw_out = takes_dir / f"{shot_id}_t{turn.index}_dramatic_raw.wav"
    raw_out.write_bytes(resp.content)
    # Fetch and cache newly minted canonical voiceprint into local voicebank
    if resp.headers.get("X-Voice-Minted") == "1" and not ref_wav_path.exists():
        base_api = endpoint.removesuffix("/synthesize")
        v_resp = httpx.get(f"{base_api}/voice/{canonical_spk}", timeout=30.0)
        if v_resp.status_code == 200 and len(v_resp.content) > 1024:
            ref_wav_path.parent.mkdir(parents=True, exist_ok=True)
            ref_wav_path.write_bytes(v_resp.content)

    pcm_wav = _ensure_pcm_wav(raw_out, takes_dir / f"{shot_id}_t{turn.index}_pcm.wav", sample_rate)
    arr, sr = read_wav_float32(pcm_wav)
    trimmed, stats = desilence_audio(arr, sr)
    clean_take = write_wav_pcm16(takes_dir / f"{shot_id}_t{turn.index}_clean.wav", match_channels(trimmed, 2), sr)
    # In v6 cinema mode (`preserve_natural_pauses=True`), NEVER run destructive 110ms pause-chopping
    # or mechanical `ffmpeg atempo` stretching — preserve genuine human breaths & emotional tempo!
    if calibrate_speaking_rate and not preserve_natural_pauses:
        return calibrate_dramatic_speaking_rate(clean_take, turn.text, acting_plan, sample_rate=sample_rate)
    return clean_take, max(0.20, stats.output_sec)


def _synthesize_openai_expressive_take(
    turn: DialogueTurn,
    char: CharacterSpec | None,
    voice: VoiceSpec,
    takes_dir: Path,
    shot_id: str,
    *,
    model: str = "gpt-4o-mini-tts",
    sample_rate: int = 32000,
) -> tuple[Path, float]:
    api_key = os.environ.get("HYDRA_TTS_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing HYDRA_TTS_API_KEY / OPENAI_API_KEY for `openai_tts` speech backend")
    base_url = (os.environ.get("HYDRA_TTS_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    is_female = bool(_FEMALE_HINT_RE.search(f"{char.display_name if char else ''} {char.face_hair_anchor if char else ''}"))
    oai_voice = "coral" if is_female else "ash"
    instructions = (
        f"请用完全贴近真实现场电影实拍的中文生活化口语演绎这句台词（严禁播音腔、朗诵腔或字正腔圆的配音感）。"
        f"角色特征：{char.face_hair_anchor if char else '青年演员'}。"
        f"当前情绪与潜台词：{turn.emotion or '自然生活化交流'}。"
        f"保留真实的呼吸气口、细微停顿与情绪松弛感。"
    )
    raw_mp3 = takes_dir / f"{shot_id}_t{turn.index}_oai.mp3"
    resp = httpx.post(
        f"{base_url}/audio/speech",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "voice": oai_voice,
            "input": turn.text,
            "instructions": instructions,
            "response_format": "mp3",
        },
        timeout=90.0,
    )
    resp.raise_for_status()
    raw_mp3.write_bytes(resp.content)
    pcm_wav = _ensure_pcm_wav(raw_mp3, takes_dir / f"{shot_id}_t{turn.index}_pcm.wav", sample_rate)
    arr, sr = read_wav_float32(pcm_wav)
    trimmed, stats = desilence_audio(arr, sr)
    clean_take = write_wav_pcm16(takes_dir / f"{shot_id}_t{turn.index}_clean.wav", trimmed, sr)
    return clean_take, max(0.20, stats.output_sec)


def run_stage2_speech(
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    preflight: PreflightReport,
    client: ComfyHttpClient,
    run_dir: Path,
    manifest: RunManifest,
    *,
    vlm_director: Qwen4DirectorClient | None = None,
) -> HydraEpisodeSpec:
    """Synthesize speech takes, measure real speech durations, and build grid-aligned stereo WAVs."""
    import json

    updated = spec.model_copy(deep=True)
    speech_dir = run_dir / "s2_speech"
    takes_dir = speech_dir / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)

    director = vlm_director or Qwen4DirectorClient(cfg.director_vlm)
    subtext_map: dict[tuple[str, int], SubtextActingDirective] = (
        director.direct_episode_dialogue_subtext(updated) if director.is_enabled else {}
    )
    if subtext_map:
        (speech_dir / "qwen4_subtext_directives.json").write_text(
            json.dumps(
                {
                    f"{sid}#t{tidx}": {
                        "emo_category": d.emo_category,
                        "instruct_cn": d.instruct_cn,
                        "paced_text": d.paced_text,
                        "target_cps_min": d.target_cps_min,
                        "target_cps_max": d.target_cps_max,
                        "emo_alpha": d.emo_alpha,
                    }
                    for (sid, tidx), d in subtext_map.items()
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    dramatic_url = cfg.speech.dramatic_api_url or os.environ.get("HYDRA_DRAMATIC_TTS_URL")
    has_tts_key = bool(os.environ.get("HYDRA_TTS_API_KEY"))
    if cfg.speech.backend == "dramatic_http" or (cfg.speech.backend == "auto" and bool(dramatic_url)):
        if not dramatic_url:
            raise RuntimeError("Missing `speech.dramatic_api_url` or `HYDRA_DRAMATIC_TTS_URL` for `dramatic_http`")
        active_tts = "dramatic_http"
    elif cfg.speech.backend == "comfy_t8" or (cfg.speech.backend == "auto" and preflight.tts_backend == "comfy_t8"):
        active_tts = "comfy_t8"
    elif cfg.speech.backend == "openai_tts" or (cfg.speech.backend == "auto" and has_tts_key):
        active_tts = "openai_tts"
    else:
        active_tts = "edge_expressive"

    unet_name = (
        preflight.resolved_models.get("h3_unet_base")
        or preflight.resolved_models.get("h3_unet_distilled")
    )

    resolved_shots = []
    for shot in updated.shots:
        if not shot.dialogue_turns:
            resolved_shots.append(solve_shot_timeline(shot, cfg.timeline, measured_takes={}))
            continue

        turns_with_voices: list[tuple[DialogueTurn, VoiceSpec]] = []
        for turn in shot.dialogue_turns:
            voice = updated.resolve_speaker_voice(turn.speaker_id, turn)
            if voice is None:
                char = updated.characters.get(turn.speaker_id)
                desc = char.face_hair_anchor if char and char.face_hair_anchor else "清晰自然青年人声"
                voice = VoiceSpec(description=desc, speaker_tag=turn.speaker_id)
            turns_with_voices.append((turn, voice))

        master_wav = speech_dir / f"{shot.id}_grid.wav"
        digest = compute_stage_digest(
            {
                "shot_id": shot.id,
                "backend": active_tts,
                "clause_pause": cfg.speech.clause_breath_pause,
                "gap": cfg.speech.base_clause_gap_sec,
                "calibrate_rate": cfg.speech.calibrate_speaking_rate,
                "preserve_natural_pauses": cfg.speech.preserve_natural_pauses,
                "indextts_emo_mode": cfg.speech.indextts_emo_mode,
                "seed": shot.seed,
                "turns": [
                    {
                        "i": t.index,
                        "text": t.text,
                        "emotion": t.emotion,
                        "pre": t.pre_pause_sec,
                        "voice": v.model_dump(),
                        "vlm_instruct": (
                            subtext_map[(shot.id, t.index)].instruct_cn
                            if (shot.id, t.index) in subtext_map
                            else None
                        ),
                    }
                    for t, v in turns_with_voices
                ],
                "timeline_cfg": cfg.timeline.model_dump(),
            }
        )

        if (
            manifest.is_fresh("s2_speech", shot.id, digest)
            and master_wav.exists()
            and shot.timeline is not None
            and shot.timeline.timing_source == "measured_t8_takes"
        ):
            shot.timeline.master_shot_wav_path = str(master_wav)
            resolved_shots.append(shot)
            continue

        measured: dict[int, float] = {}
        desilenced_paths: dict[int, Path] = {}

        if active_tts == "comfy_t8":
            if not unet_name:
                raise RuntimeError("Stage 2 T8 speech requires an installed MiniMax H3 UNet")
            wf, save_nodes = build_t8_shot_speech_workflow(
                shot_id=shot.id,
                turns_with_voices=turns_with_voices,
                unet_name=unet_name,
                clip_name=preflight.resolved_models["h3_clip"],
                video_vae_name=preflight.resolved_models["h3_video_vae"],
                audio_vae_name=preflight.resolved_models["h3_audio_vae"],
                seed=shot.seed,
                steps=cfg.h3.steps_base,
                shift_video=cfg.h3.shift_video,
                shift_audio=cfg.h3.shift_audio,
            )
            pid = client.queue_prompt(wf)
            hist = client.wait_for_history(pid)
            outputs = client.extract_output_files(hist)

            for turn, _ in turns_with_voices:
                expected_node = save_nodes[turn.index]
                remote_audio = next((o for o in outputs if o.node_id == expected_node), None)
                if remote_audio is None:
                    raise RuntimeError(
                        f"SaveAudio node {expected_node} produced no file for {shot.id} turn {turn.index}"
                    )
                ext = Path(remote_audio.filename).suffix or ".wav"
                raw_dl = takes_dir / f"{shot.id}_t{turn.index}_raw{ext}"
                client.download_output(remote_audio, raw_dl)
                pcm_wav = _ensure_pcm_wav(
                    raw_dl,
                    takes_dir / f"{shot.id}_t{turn.index}_pcm.wav",
                    cfg.timeline.audio_sample_rate,
                )
                audio_arr, sr = read_wav_float32(pcm_wav)
                trimmed_arr, stats = desilence_audio(audio_arr, sr)
                clean_take = write_wav_pcm16(
                    takes_dir / f"{shot.id}_t{turn.index}_clean.wav", trimmed_arr, sr
                )
                measured[turn.index] = max(0.20, stats.output_sec)
                desilenced_paths[turn.index] = clean_take
        elif active_tts == "dramatic_http":
            assert dramatic_url is not None
            for turn, voice in turns_with_voices:
                char = updated.characters.get(turn.speaker_id)
                sub_dir = subtext_map.get((shot.id, turn.index))
                plan_ov = (
                    DramaticActingPlan(
                        emo_category=sub_dir.emo_category,
                        instruct_cn=sub_dir.instruct_cn,
                        target_cps_min=sub_dir.target_cps_min,
                        target_cps_max=sub_dir.target_cps_max,
                        emo_alpha=min(sub_dir.emo_alpha, 0.72),
                        emo_vector=resolve_emo_vector(sub_dir.emo_category, emo_alpha=min(sub_dir.emo_alpha, 0.72)),
                    )
                    if sub_dir
                    else None
                )
                clean_take, dur_sec = _synthesize_dramatic_http_take(
                    turn,
                    char,
                    voice,
                    turn.speaker_id,
                    takes_dir,
                    shot.id,
                    api_url=dramatic_url,
                    voicebank_dir=cfg.speech.voicebank_dir,
                    emo_refs_dir=cfg.speech.emo_refs_dir,
                    indextts_emo_mode=cfg.speech.indextts_emo_mode,
                    sample_rate=cfg.timeline.audio_sample_rate,
                    calibrate_speaking_rate=cfg.speech.calibrate_speaking_rate,
                    preserve_natural_pauses=cfg.speech.preserve_natural_pauses,
                    acting_override=plan_ov,
                    paced_text_override=sub_dir.paced_text if sub_dir else None,
                )
                measured[turn.index] = dur_sec
                desilenced_paths[turn.index] = clean_take
        elif active_tts == "openai_tts":
            for turn, voice in turns_with_voices:
                char = updated.characters.get(turn.speaker_id)
                clean_take, dur_sec = _synthesize_openai_expressive_take(
                    turn,
                    char,
                    voice,
                    takes_dir,
                    shot.id,
                    model=cfg.speech.openai_model,
                    sample_rate=cfg.timeline.audio_sample_rate,
                )
                measured[turn.index] = dur_sec
                desilenced_paths[turn.index] = clean_take
        else:
            for turn, voice in turns_with_voices:
                char = updated.characters.get(turn.speaker_id)
                sub_dir = subtext_map.get((shot.id, turn.index))
                plan_ov = (
                    DramaticActingPlan(
                        emo_category=sub_dir.emo_category,
                        instruct_cn=sub_dir.instruct_cn,
                        target_cps_min=sub_dir.target_cps_min,
                        target_cps_max=sub_dir.target_cps_max,
                        emo_alpha=sub_dir.emo_alpha,
                    )
                    if sub_dir
                    else None
                )
                clean_take, dur_sec = synthesize_expressive_edge_take(
                    turn,
                    char,
                    voice,
                    turn.speaker_id,
                    takes_dir,
                    shot.id,
                    sample_rate=cfg.timeline.audio_sample_rate,
                    clause_breath_pause=cfg.speech.clause_breath_pause,
                    base_clause_gap_sec=cfg.speech.base_clause_gap_sec,
                    calibrate_speaking_rate=cfg.speech.calibrate_speaking_rate,
                    acting_override=plan_ov,
                    paced_text_override=sub_dir.paced_text if sub_dir else None,
                )
                measured[turn.index] = dur_sec
                desilenced_paths[turn.index] = clean_take

        solved_shot = solve_shot_timeline(shot, cfg.timeline, measured_takes=measured)
        assert solved_shot.timeline is not None

        placements: list[tuple[Path, float]] = []
        for turn in solved_shot.dialogue_turns:
            take_file = desilenced_paths[turn.index]
            turn.take_wav_path = str(take_file)
            assert turn.resolved_start_sec is not None
            placements.append((take_file, turn.resolved_start_sec))

        assemble_grid_aligned_wav(
            placements,
            target_frames=solved_shot.timeline.target_frames,
            fps=solved_shot.timeline.fps,
            sample_rate=cfg.timeline.audio_sample_rate,
            channels=cfg.timeline.audio_channels,
            dest=master_wav,
        )
        solved_shot.timeline.master_shot_wav_path = str(master_wav)
        resolved_shots.append(solved_shot)

        manifest.upsert(
            ArtifactRecord(
                stage="s2_speech",
                item_id=shot.id,
                input_digest=digest,
                status="ok",
                artifact_path=str(master_wav),
                artifact_sha256=sha256_file(master_wav),
                metrics={
                    "tts_backend": active_tts,
                    "target_frames": solved_shot.timeline.target_frames,
                    "grid_duration_sec": solved_shot.timeline.grid_duration_sec,
                    "measured_takes": measured,
                },
            )
        )

    updated.shots = resolved_shots
    if active_tts == "comfy_t8" and cfg.comfy.free_vram_on_stage_switch:
        client.free_vram()
    return updated
