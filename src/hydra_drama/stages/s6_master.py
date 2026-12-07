"""Stage 6 Episode Masterer: Multi-Act BGM, Foley SFX Bus, Vocal-Pocket Ducking, SRT & MP4 Mux.

Eliminates:
1. Legacy `concat_audio.enabled: false` silent final episodes;
2. The `-43.5 dBFS` inaudible BGM bug (normalizes each cue stem to `bgm_base_rms_db = -19.0 dBFS`
   before mixing, carves a `-3.5 dB` vocal-clarity EQ pocket around `1.65 kHz`, and applies
   asymmetric `65ms` attack / `680ms` release sidechain ducking);
3. Monotonous single-drone BGM (scores multi-act emotional cues via local mood soundbank or
   ComfyUI native `ACE-Step`, with equal-power crossfades and crash `hard_cut_out` stops);
4. Cumulative per-shot rounding drift across cuts (exact integer `frames * (sr // fps)` samples).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..comfy.client import ComfyHttpClient
from ..comfy.preflight import PreflightReport
from ..compiler.audio_track import (
    match_channels,
    read_wav_float32,
    resample_linear,
    write_wav_pcm16,
)
from ..compiler.music_director import plan_episode_music_and_sfx
from ..compiler.soundbank import ONESHOT_SFX_TAGS, resolve_cue_audio, resolve_sfx_audio
from ..config import HydraConfig
from ..gates.media_probe import resolve_ffmpeg_exe
from ..schema.episode import HydraEpisodeSpec
from ..schema.manifest import ArtifactRecord, RunManifest, compute_stage_digest, sha256_file


@dataclass(frozen=True)
class EpisodeMasterResult:
    master_wav_path: Path
    srt_path: Path | None
    master_mp4_path: Path | None
    total_frames: int
    total_duration_sec: float
    bgm_sources: list[str] = field(default_factory=list)
    sfx_sources: list[str] = field(default_factory=list)


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, round(seconds * 1000.0))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def export_episode_srt(spec: HydraEpisodeSpec, dest_srt: str | Path) -> Path:
    """Export millisecond-accurate UTF-8 `.srt` subtitles from resolved Stage 2 shot timelines."""
    blocks: list[str] = []
    cue_no = 1
    ep_offset_sec = 0.0

    for shot in spec.shots:
        if shot.timeline is None:
            raise ValueError(f"Shot {shot.id} has no resolved timeline for SRT export")

        for overlay in shot.subtitle_overlays:
            st = ep_offset_sec + 0.10
            en = ep_offset_sec + min(shot.timeline.grid_duration_sec - 0.10, 2.20)
            if en > st:
                blocks.append(
                    f"{cue_no}\n{_format_srt_timestamp(st)} --> {_format_srt_timestamp(en)}\n{overlay}\n"
                )
                cue_no += 1

        for turn in shot.dialogue_turns:
            st = ep_offset_sec + (turn.resolved_start_sec or 0.0)
            en = ep_offset_sec + (turn.resolved_end_sec or shot.timeline.grid_duration_sec)
            blocks.append(
                f"{cue_no}\n{_format_srt_timestamp(st)} --> {_format_srt_timestamp(en)}\n{turn.text}\n"
            )
            cue_no += 1

        ep_offset_sec += shot.timeline.grid_duration_sec

    out = Path(dest_srt)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(blocks), encoding="utf-8")
    return out


def _rms_normalize_stem(stem: np.ndarray, target_rms_db: float) -> np.ndarray:
    """Normalize active RMS of a stereo music stem to `target_rms_db` before mixing."""
    if len(stem) == 0:
        return stem.astype(np.float32)
    rms = float(np.sqrt(np.mean(stem**2)))
    if rms <= 1e-6:
        return stem.astype(np.float32)
    cur_db = 20.0 * float(np.log10(rms))
    gain_db = max(-24.0, min(28.0, float(target_rms_db) - cur_db))
    out = stem * float(10.0 ** (gain_db / 20.0))
    return np.clip(out, -0.95, 0.95).astype(np.float32)


def _loop_stem_crossfade(stem: np.ndarray, target_samples: int, sample_rate: int) -> np.ndarray:
    """Loop or trim a stereo stem to `target_samples` with smooth 0.45s crossfades."""
    if target_samples <= 0 or len(stem) == 0:
        return np.zeros((max(0, target_samples), 2), dtype=np.float32)
    if len(stem) >= target_samples:
        return stem[:target_samples].astype(np.float32, copy=True)

    xfade = min(len(stem) // 4, round(0.45 * sample_rate))
    if xfade < 32:
        reps = (target_samples // len(stem)) + 1
        return np.tile(stem, (reps, 1))[:target_samples].astype(np.float32)

    out = np.zeros((target_samples, 2), dtype=np.float32)
    write_pos = 0
    chunk_idx = 0
    fade_in = np.sin(np.linspace(0.0, np.pi * 0.5, xfade, dtype=np.float32))[:, None]
    fade_out = np.cos(np.linspace(0.0, np.pi * 0.5, xfade, dtype=np.float32))[:, None]

    while write_pos < target_samples:
        piece = stem.copy()
        if chunk_idx == 0:
            n_copy = min(target_samples, len(piece))
            out[:n_copy] = piece[:n_copy]
            write_pos = n_copy
        else:
            ov_start = max(0, write_pos - xfade)
            ov_len = write_pos - ov_start
            if ov_len == xfade:
                out[ov_start:write_pos] = out[ov_start:write_pos] * fade_out + piece[:xfade] * fade_in
                rem = piece[xfade:]
                n_rem = min(target_samples - write_pos, len(rem))
                if n_rem > 0:
                    out[write_pos : write_pos + n_rem] = rem[:n_rem]
                    write_pos += n_rem
                else:
                    break
            else:
                n_copy = min(target_samples - write_pos, len(piece))
                out[write_pos : write_pos + n_copy] = piece[:n_copy]
                write_pos += n_copy
        chunk_idx += 1
    return out


def _carve_vocal_pocket_eq(bgm_bus: np.ndarray, sample_rate: int, *, dip_db: float = -3.5) -> np.ndarray:
    """Apply a gentle `-3.5 dB` presence-band dip around `1.65 kHz` so speech stays crystal clear."""
    if len(bgm_bus) == 0 or dip_db >= 0.0:
        return bgm_bus.astype(np.float32)
    freqs = np.fft.rfftfreq(len(bgm_bus), d=1.0 / float(sample_rate))
    safe_f = np.maximum(freqs, 20.0)
    oct_dist = np.log2(safe_f / 1650.0)
    bell = np.exp(-0.5 * (oct_dist / 0.85) ** 2)
    gain = (10.0 ** ((dip_db * bell) / 20.0)).astype(np.float32)
    spec = np.fft.rfft(bgm_bus, axis=0) * gain[:, None]
    return np.fft.irfft(spec, n=len(bgm_bus), axis=0).astype(np.float32)


def _compute_speech_duck_gain(
    dialogue_bus: np.ndarray,
    sample_rate: int,
    *,
    duck_db: float = -8.5,
    attack_ms: float = 65.0,
    release_ms: float = 680.0,
) -> np.ndarray:
    """Compute asymmetric fast-attack / musical-release speech sidechain ducking gain curve."""
    total = len(dialogue_bus)
    if total == 0 or duck_db >= 0.0:
        return np.ones(total, dtype=np.float32)

    hop_sec = 0.025
    win = max(1, round(sample_rate * hop_sec))
    n_blocks = total // win
    if n_blocks == 0:
        return np.ones(total, dtype=np.float32)

    mono_sq = (dialogue_bus[: n_blocks * win].mean(axis=1) ** 2).reshape(n_blocks, win).mean(axis=1)
    active = (np.sqrt(mono_sq) > 0.010).astype(np.float32)

    alpha_att = float(np.exp(-hop_sec / max(0.010, attack_ms / 1000.0)))
    alpha_rel = float(np.exp(-hop_sec / max(0.050, release_ms / 1000.0)))
    env_blocks = np.zeros(n_blocks, dtype=np.float32)
    cur = 0.0
    for i in range(n_blocks):
        target = float(active[i])
        if target > cur:
            cur = alpha_att * cur + (1.0 - alpha_att) * target
        else:
            cur = alpha_rel * cur + (1.0 - alpha_rel) * target
        env_blocks[i] = cur

    env = np.interp(
        np.linspace(0.0, float(n_blocks - 1), num=total),
        np.arange(n_blocks, dtype=np.float32),
        env_blocks,
    ).astype(np.float32)
    duck_linear = float(10.0 ** (duck_db / 20.0))
    return (1.0 - env * (1.0 - duck_linear)).astype(np.float32)


def _apply_bgm_sidechain_ducking(
    dialogue_bus: np.ndarray,
    bgm_raw: np.ndarray,
    sample_rate: int,
    *,
    duck_db: float = -8.5,
    bgm_base_db: float = -19.0,
) -> np.ndarray:
    """Normalize a single BGM stem to `bgm_base_db` RMS, carve vocal pocket, and sidechain-duck."""
    total = len(dialogue_bus)
    if total == 0 or len(bgm_raw) == 0:
        return dialogue_bus
    looped = _loop_stem_crossfade(match_channels(bgm_raw, 2), total, sample_rate)
    norm_bgm = _rms_normalize_stem(looped, bgm_base_db)
    eq_bgm = _carve_vocal_pocket_eq(norm_bgm, sample_rate)
    gain = _compute_speech_duck_gain(dialogue_bus, sample_rate, duck_db=duck_db)
    return (dialogue_bus + eq_bgm * gain[:, None]).astype(np.float32)


def _normalize_loudness_and_true_peak(
    bus: np.ndarray,
    *,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.5,
) -> np.ndarray:
    if len(bus) == 0:
        return bus
    rms = float(np.sqrt(np.mean(bus**2)))
    if rms > 1e-6:
        current_db = 20.0 * float(np.log10(rms))
        # Speech/drama crest offset (~ -14 LUFS corresponds closely to -17 dBFS gated RMS)
        desired_rms_db = target_lufs - 3.0
        gain_db = min(12.0, max(-18.0, desired_rms_db - current_db))
        bus = bus * float(10.0 ** (gain_db / 20.0))

    peak_limit = float(10.0 ** (true_peak_db / 20.0))
    peak = float(np.abs(bus).max())
    if peak > peak_limit and peak > 0:
        bus = np.tanh(bus / peak_limit) * peak_limit
    return bus.astype(np.float32)


def build_episode_master_wav(
    spec: HydraEpisodeSpec,
    dest_wav: str | Path,
    *,
    sample_rate: int = 48000,
    bgm_wav_path: str | Path | None = None,
    auto_score_bgm: bool = False,
    enable_sfx: bool = False,
    bgm_backend: str = "hybrid",
    soundbank_dir: str | Path | None = None,
    bgm_base_rms_db: float = -17.5,
    bgm_duck_db: float = -8.0,
    sfx_gain_db: float = -14.0,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.5,
    client: ComfyHttpClient | None = None,
    preflight: PreflightReport | None = None,
    cache_dir: Path | None = None,
) -> tuple[Path, int]:
    """Assemble sample-exact 48kHz stereo episode audio track (dialogue + multi-act BGM + Foley SFX)."""
    scored_spec = (
        plan_episode_music_and_sfx(spec)
        if (auto_score_bgm or enable_sfx) and (not spec.music_cues or any(not s.sfx_cues for s in spec.shots))
        else spec
    )

    total_frames = 0
    segments: list[np.ndarray] = []
    shot_windows: dict[str, tuple[int, int]] = {}
    cursor = 0

    for shot in scored_spec.shots:
        if shot.timeline is None:
            raise ValueError(f"Shot {shot.id} missing resolved timeline in Stage 6")
        shot_samples = round(shot.timeline.target_frames * float(sample_rate) / float(shot.timeline.fps))
        shot_windows[shot.id] = (cursor, cursor + shot_samples)
        cursor += shot_samples
        total_frames += shot.timeline.target_frames

        wav_path = shot.timeline.master_shot_wav_path
        if wav_path and Path(wav_path).exists():
            pcm, sr = read_wav_float32(wav_path)
            pcm = resample_linear(pcm, sr, sample_rate)
            pcm = match_channels(pcm, 2)
            seg = np.zeros((shot_samples, 2), dtype=np.float32)
            copy_n = min(shot_samples, len(pcm))
            seg[:copy_n] = pcm[:copy_n]
            segments.append(seg)
        else:
            segments.append(np.zeros((shot_samples, 2), dtype=np.float32))

    dialogue_bus = (
        np.concatenate(segments, axis=0) if segments else np.zeros((0, 2), dtype=np.float32)
    )
    total_samples = len(dialogue_bus)

    # 1. Build BGM Bus (explicit WAV override OR multi-act `MusicCueSpec` engine)
    if bgm_wav_path and Path(bgm_wav_path).exists():
        bgm_pcm, bgm_sr = read_wav_float32(bgm_wav_path)
        bgm_pcm = match_channels(resample_linear(bgm_pcm, bgm_sr, sample_rate), 2)
        mixed = _apply_bgm_sidechain_ducking(
            dialogue_bus,
            bgm_pcm,
            sample_rate,
            duck_db=bgm_duck_db,
            bgm_base_db=bgm_base_rms_db,
        )
    elif (auto_score_bgm or bool(scored_spec.music_cues)) and total_samples > 0:
        bgm_bus = np.zeros((total_samples, 2), dtype=np.float32)
        xfade_tail = round(0.45 * sample_rate)
        n_cues = len(scored_spec.music_cues)

        for c_idx, cue in enumerate(scored_spec.music_cues):
            st_samp = shot_windows[cue.start_shot_id][0]
            en_samp = shot_windows[cue.end_shot_id][1]
            # Extend slightly into next cue for smooth crossfade unless dramatic hard-cut is requested
            if not cue.hard_cut_out and c_idx < n_cues - 1:
                en_samp = min(total_samples, en_samp + xfade_tail)
            cue_len = en_samp - st_samp
            if cue_len <= 0:
                continue

            cue_dur_sec = cue_len / float(sample_rate)
            raw_stem, _src = resolve_cue_audio(
                cue,
                cue_dur_sec,
                soundbank_dir=soundbank_dir,
                bgm_backend=bgm_backend,
                episode=scored_spec.episode,
                cue_index=c_idx,
                sample_rate=sample_rate,
                client=client,
                preflight=preflight,
                cache_dir=cache_dir,
            )
            cue_pcm = _loop_stem_crossfade(raw_stem, cue_len, sample_rate)
            cue_pcm = _rms_normalize_stem(cue_pcm, bgm_base_rms_db + cue.gain_db)

            fi_n = min(cue_len // 4, round(cue.fade_in_sec * sample_rate))
            if fi_n > 1:
                fi_curve = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fi_n, dtype=np.float32))
                cue_pcm[:fi_n] *= fi_curve[:, None]

            fo_sec = 0.045 if cue.hard_cut_out else cue.fade_out_sec
            fo_n = min(cue_len // 4, round(fo_sec * sample_rate))
            if fo_n > 1:
                fo_curve = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fo_n, dtype=np.float32))
                cue_pcm[-fo_n:] *= fo_curve[:, None]

            bgm_bus[st_samp:en_samp] += cue_pcm

        bgm_bus = _carve_vocal_pocket_eq(bgm_bus, sample_rate)
        duck_gain = _compute_speech_duck_gain(dialogue_bus, sample_rate, duck_db=bgm_duck_db)
        mixed = (dialogue_bus + bgm_bus * duck_gain[:, None]).astype(np.float32)
    else:
        mixed = dialogue_bus.copy()

    # 2. Build Diegetic Foley SFX Bus
    if enable_sfx and total_samples > 0:
        sfx_bus = np.zeros((total_samples, 2), dtype=np.float32)
        for shot in scored_spec.shots:
            if not shot.sfx_cues:
                continue
            st_samp, en_samp = shot_windows[shot.id]
            shot_len = en_samp - st_samp
            shot_dur_sec = shot_len / float(sample_rate)
            for tag in shot.sfx_cues:
                sfx_pcm, _sfx_src = resolve_sfx_audio(
                    tag,
                    shot_dur_sec,
                    shot=shot,
                    soundbank_dir=soundbank_dir,
                    sample_rate=sample_rate,
                )
                peak = float(np.abs(sfx_pcm).max())
                if peak > 1e-6:
                    if tag in ("crash_impact", "tire_screech"):
                        target_peak_db = max(-9.0, sfx_gain_db + 7.5)
                        sfx_pcm = sfx_pcm * (float(10.0 ** (target_peak_db / 20.0)) / peak)
                    elif tag in ONESHOT_SFX_TAGS:
                        target_peak_db = sfx_gain_db
                        sfx_pcm = sfx_pcm * (float(10.0 ** (target_peak_db / 20.0)) / peak)
                    elif tag == "wind_siren":
                        sfx_pcm = _rms_normalize_stem(sfx_pcm, bgm_base_rms_db - 8.5)
                    else:
                        # Subtle discrete room cues (e.g. ICU monitor pip)
                        sfx_pcm = sfx_pcm * (float(10.0 ** ((sfx_gain_db - 3.0) / 20.0)) / peak)
                sfx_bus[st_samp:en_samp] += sfx_pcm[:shot_len]
        mixed = (mixed + sfx_bus).astype(np.float32)

    mastered = _normalize_loudness_and_true_peak(
        mixed,
        target_lufs=target_lufs,
        true_peak_db=true_peak_db,
    )
    out_path = write_wav_pcm16(dest_wav, mastered, sample_rate)
    return out_path, total_frames


def run_stage6_master(
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    rendered_clips: dict[str, Path],
    run_dir: Path,
    manifest: RunManifest,
    *,
    bgm_wav_path: Path | None = None,
    client: ComfyHttpClient | None = None,
    preflight: PreflightReport | None = None,
    output_mp4_name: str | None = None,
) -> EpisodeMasterResult:
    """Master full episode audio, export `.srt`, and mux constant-24fps final voiced episode MP4."""
    master_dir = run_dir / "s6_master"
    master_dir.mkdir(parents=True, exist_ok=True)
    bgm_cache_dir = master_dir / "bgm_cues"

    scored_spec = (
        plan_episode_music_and_sfx(spec)
        if (cfg.master.auto_score_bgm or cfg.master.enable_sfx)
        else spec
    )

    sb_dir = Path(cfg.master.soundbank_dir)
    if not sb_dir.is_absolute():
        repo_candidate = Path(__file__).resolve().parents[3] / sb_dir
        if repo_candidate.exists():
            sb_dir = repo_candidate

    master_wav = master_dir / f"ep{scored_spec.episode}_master_audio.wav"
    master_wav, total_frames = build_episode_master_wav(
        scored_spec,
        master_wav,
        sample_rate=cfg.master.sample_rate,
        bgm_wav_path=bgm_wav_path,
        auto_score_bgm=cfg.master.auto_score_bgm,
        enable_sfx=cfg.master.enable_sfx,
        bgm_backend=cfg.master.bgm_backend,
        soundbank_dir=sb_dir,
        bgm_base_rms_db=cfg.master.bgm_base_rms_db,
        bgm_duck_db=cfg.master.bgm_duck_db,
        sfx_gain_db=cfg.master.sfx_gain_db,
        target_lufs=cfg.master.target_lufs,
        true_peak_db=cfg.master.true_peak_db,
        client=client,
        preflight=preflight,
        cache_dir=bgm_cache_dir,
    )

    srt_path: Path | None = None
    if cfg.master.export_srt:
        srt_path = export_episode_srt(scored_spec, master_dir / f"ep{scored_spec.episode}.srt")

    fps = (
        scored_spec.shots[0].timeline.fps
        if scored_spec.shots and scored_spec.shots[0].timeline
        else cfg.render.fps
    )
    total_sec = round(total_frames / float(fps), 4)

    ffmpeg = resolve_ffmpeg_exe()
    master_mp4: Path | None = None

    if ffmpeg and rendered_clips and all(s.id in rendered_clips for s in scored_spec.shots):
        concat_list = master_dir / "concat_inputs.txt"
        lines = []
        for s in scored_spec.shots:
            escaped = str(rendered_clips[s.id].resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        mp4_filename = output_mp4_name or f"{scored_spec.project_id}_ep{scored_spec.episode}_master.mp4"
        out_mp4 = master_dir / mp4_filename
        vf_filters: list[str] = []
        if cfg.master.highlight_rolloff:
            # Gentle Rec.709 filmic highlight roll-off + slight warm-orange desaturation
            vf_filters.append("curves=all='0/0 0.78/0.77 1/0.95',eq=saturation=0.94")
        if cfg.master.film_grain_strength > 0:
            g_val = round(cfg.master.film_grain_strength, 2)
            vf_filters.append(f"noise=c0s={g_val}:c0f=t+u")

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-i",
            str(master_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
        ]
        if vf_filters:
            cmd += ["-vf", ",".join(vf_filters)]
        cmd += [
            "-c:v",
            "libx264",
            "-r",
            str(fps),
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_mp4.exists():
            raise RuntimeError(f"Episode MP4 master mux failed: {proc.stderr[-800:]}")
        master_mp4 = out_mp4

    bgm_summary = [f"{c.id}:{c.mood}({c.start_shot_id}..{c.end_shot_id})" for c in scored_spec.music_cues]
    sfx_summary = [f"{s.id}:{','.join(s.sfx_cues)}" for s in scored_spec.shots if s.sfx_cues]

    digest = compute_stage_digest(
        {
            "episode": scored_spec.episode,
            "clips": [sha256_file(rendered_clips[s.id]) for s in scored_spec.shots if s.id in rendered_clips],
            "master_wav_sha": sha256_file(master_wav),
        }
    )
    manifest.upsert(
        ArtifactRecord(
            stage="s6_master",
            item_id=f"ep{scored_spec.episode}",
            input_digest=digest,
            status="ok",
            artifact_path=str(master_mp4 or master_wav),
            artifact_sha256=sha256_file(master_mp4 or master_wav),
            metrics={
                "total_frames": total_frames,
                "total_duration_sec": total_sec,
                "music_cue_count": len(scored_spec.music_cues),
                "sfx_shot_count": len(sfx_summary),
            },
        )
    )

    return EpisodeMasterResult(
        master_wav_path=master_wav,
        srt_path=srt_path,
        master_mp4_path=master_mp4,
        total_frames=total_frames,
        total_duration_sec=total_sec,
        bgm_sources=bgm_summary,
        sfx_sources=sfx_summary,
    )
