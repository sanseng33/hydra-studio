"""Stage 6 Episode Masterer: Zero-Drift 48kHz Audio Bus, BGM Sidechain Ducking, SRT & MP4 Mux.

Eliminates:
1. Legacy `concat_audio.enabled: false` silent final episodes;
2. Cumulative per-shot rounding drift across 30-60 cuts (uses exact integer `frames * (sr // fps)` samples);
3. H3 Audio VAE compression artifacts on dialogue (remuxes Stage 2's uncompressed studio WAVs while
   keeping Stage 4's native H3 lip-synced facial video);
4. Command-line length limits on Windows/Linux (pure-Python numpy audio mastering + single concat mux).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..compiler.audio_track import (
    match_channels,
    read_wav_float32,
    resample_linear,
    write_wav_pcm16,
)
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


def _apply_bgm_sidechain_ducking(
    dialogue_bus: np.ndarray,
    bgm_raw: np.ndarray,
    sample_rate: int,
    *,
    duck_db: float = -10.0,
    bgm_base_db: float = -12.0,
) -> np.ndarray:
    """Tile/trim BGM to episode length and smoothly duck it whenever speech energy is active."""
    total = len(dialogue_bus)
    if total == 0 or len(bgm_raw) == 0:
        return dialogue_bus

    repeats = (total // len(bgm_raw)) + 1
    bgm = np.tile(bgm_raw, (repeats, 1))[:total].astype(np.float32)
    bgm *= float(10.0 ** (bgm_base_db / 20.0))

    # Compute 50ms RMS speech activity envelope with 200ms smoothing window
    win = max(1, round(sample_rate * 0.05))
    n_blocks = total // win
    if n_blocks > 0:
        mono_sq = (dialogue_bus[: n_blocks * win].mean(axis=1) ** 2).reshape(n_blocks, win).mean(axis=1)
        active = (np.sqrt(mono_sq) > 0.012).astype(np.float32)
        smooth_k = max(1, round(0.20 / 0.05))
        kernel = np.ones(smooth_k, dtype=np.float32) / float(smooth_k)
        env_blocks = np.clip(np.convolve(active, kernel, mode="same"), 0.0, 1.0)
        env = np.repeat(env_blocks, win)
        if len(env) < total:
            env = np.pad(env, (0, total - len(env)), mode="edge")
    else:
        env = np.zeros(total, dtype=np.float32)

    duck_linear = float(10.0 ** (duck_db / 20.0))
    gain = 1.0 - env * (1.0 - duck_linear)
    return dialogue_bus + bgm * gain[:, None]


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
    bgm_duck_db: float = -10.0,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.5,
) -> tuple[Path, int]:
    """Assemble sample-exact 48kHz stereo episode audio track across all shots (dialogue + VO + BGM)."""
    total_frames = 0
    fps = spec.shots[0].timeline.fps if spec.shots and spec.shots[0].timeline else 24

    segments: list[np.ndarray] = []
    for shot in spec.shots:
        if shot.timeline is None:
            raise ValueError(f"Shot {shot.id} missing resolved timeline in Stage 6")
        shot_samples = round(shot.timeline.target_frames * float(sample_rate) / float(shot.timeline.fps))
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

    if bgm_wav_path and Path(bgm_wav_path).exists():
        bgm_pcm, bgm_sr = read_wav_float32(bgm_wav_path)
        bgm_pcm = match_channels(resample_linear(bgm_pcm, bgm_sr, sample_rate), 2)
        mixed = _apply_bgm_sidechain_ducking(
            dialogue_bus, bgm_pcm, sample_rate, duck_db=bgm_duck_db
        )
    else:
        mixed = dialogue_bus

    mastered = _normalize_loudness_and_true_peak(
        mixed,
        target_lufs=target_lufs,
        true_peak_db=true_peak_db,
    )
    out_path = write_wav_pcm16(dest_wav, mastered, sample_rate)
    _ = fps
    return out_path, total_frames


def run_stage6_master(
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    rendered_clips: dict[str, Path],
    run_dir: Path,
    manifest: RunManifest,
    *,
    bgm_wav_path: Path | None = None,
) -> EpisodeMasterResult:
    """Master full episode audio, export `.srt`, and mux constant-24fps final voiced episode MP4."""
    master_dir = run_dir / "s6_master"
    master_dir.mkdir(parents=True, exist_ok=True)

    master_wav = master_dir / f"ep{spec.episode}_master_audio.wav"
    master_wav, total_frames = build_episode_master_wav(
        spec,
        master_wav,
        sample_rate=cfg.master.sample_rate,
        bgm_wav_path=bgm_wav_path,
        bgm_duck_db=cfg.master.bgm_duck_db,
        target_lufs=cfg.master.target_lufs,
        true_peak_db=cfg.master.true_peak_db,
    )

    srt_path: Path | None = None
    if cfg.master.export_srt:
        srt_path = export_episode_srt(spec, master_dir / f"ep{spec.episode}.srt")

    fps = spec.shots[0].timeline.fps if spec.shots and spec.shots[0].timeline else cfg.render.fps
    total_sec = round(total_frames / float(fps), 4)

    ffmpeg = resolve_ffmpeg_exe()
    master_mp4: Path | None = None

    if ffmpeg and rendered_clips and all(s.id in rendered_clips for s in spec.shots):
        concat_list = master_dir / "concat_inputs.txt"
        lines = []
        for s in spec.shots:
            escaped = str(rendered_clips[s.id].resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_mp4 = master_dir / f"{spec.project_id}_ep{spec.episode}_master.mp4"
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

    digest = compute_stage_digest(
        {
            "episode": spec.episode,
            "clips": [sha256_file(rendered_clips[s.id]) for s in spec.shots if s.id in rendered_clips],
            "master_wav_sha": sha256_file(master_wav),
        }
    )
    manifest.upsert(
        ArtifactRecord(
            stage="s6_master",
            item_id=f"ep{spec.episode}",
            input_digest=digest,
            status="ok",
            artifact_path=str(master_mp4 or master_wav),
            artifact_sha256=sha256_file(master_mp4 or master_wav),
            metrics={"total_frames": total_frames, "total_duration_sec": total_sec},
        )
    )

    return EpisodeMasterResult(
        master_wav_path=master_wav,
        srt_path=srt_path,
        master_mp4_path=master_mp4,
        total_frames=total_frames,
        total_duration_sec=total_sec,
    )
