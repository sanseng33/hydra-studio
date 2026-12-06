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
_FEMALE_HINT_RE = re.compile(r"女|姐|妹|姨|婆|娘|female|woman|girl|薇|苏|晴|雪|娜", re.IGNORECASE)
_AGE_NUM_RE = re.compile(r"(\d{1,2})\s*(?:岁|yo|year)", re.IGNORECASE)
_CLAUSE_KEEP_PUNCT_RE = re.compile(r"[^，,；;！？!?…—]+[，,；;！？!?…—]*")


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
        rate += 14
        pitch += 5
        gap = max(0.07, base_gap_sec * 0.55)
    elif any(k in emo for k in ("悲怆", "轻喃", "绝望", "凄楚", "inner_monologue", "offscreen_vo")):
        rate -= 11
        pitch -= 3
        gap = base_gap_sec * 1.45
    elif any(k in emo for k in ("阴冷", "威胁", "狠辣", "严词", "凝重")):
        rate -= 7
        pitch -= 4
        gap = base_gap_sec * 1.35
    elif any(k in emo for k in ("兴奋", "雀跃", "欢快", "开心")):
        rate += 8
        pitch += 3
        gap = max(0.10, base_gap_sec * 0.80)
    elif any(k in emo for k in ("温柔", "宠溺", "安抚", "轻柔", "关切")):
        rate -= 4
        pitch -= 1
        gap = base_gap_sec * 1.15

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
    clause_breath_pause: bool = True,
    base_clause_gap_sec: float = 0.16,
) -> tuple[Path, float]:
    """Synthesize an emotion-modulated, clause-paced stereo WAV take free of flat newsreader cadence."""
    neural_name = _select_edge_neural_voice(char, voice, speaker_id)
    prosody = resolve_dramatic_prosody(turn, char, voice, base_gap_sec=base_clause_gap_sec)
    clauses = split_dramatic_clauses(turn.text) if clause_breath_pause else [(turn.text, 1.0)]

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
    dur_sec = max(0.20, round(len(combined) / float(sample_rate), 4))
    return clean_take, dur_sec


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
) -> HydraEpisodeSpec:
    """Synthesize speech takes, measure real speech durations, and build grid-aligned stereo WAVs."""
    updated = spec.model_copy(deep=True)
    speech_dir = run_dir / "s2_speech"
    takes_dir = speech_dir / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)

    has_tts_key = bool(os.environ.get("HYDRA_TTS_API_KEY"))
    if cfg.speech.backend == "comfy_t8" or (cfg.speech.backend == "auto" and preflight.tts_backend == "comfy_t8"):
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
                "seed": shot.seed,
                "turns": [
                    {
                        "i": t.index,
                        "text": t.text,
                        "emotion": t.emotion,
                        "pre": t.pre_pause_sec,
                        "voice": v.model_dump(),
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
