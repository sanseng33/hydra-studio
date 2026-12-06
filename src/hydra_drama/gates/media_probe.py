"""Media probe, sampled frame decoder, and clean last-frame extractor for Hydra."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class VideoStreamProbe:
    width: int
    height: int
    fps: float
    nb_frames: int
    video_duration_sec: float
    audio_duration_sec: float | None


@dataclass(frozen=True)
class GridSyncVerdict:
    passed: bool
    actual_frames: int
    actual_fps: float
    av_drift_ms: float
    reason: str = ""


@dataclass(frozen=True)
class AudioEnvelopeVerdict:
    passed: bool
    correlation: float
    silent_leak_ratio: float
    reason: str = ""


def resolve_ffmpeg_exe() -> str | None:
    env_bin = os.environ.get("HYDRA_FFMPEG_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    sys_bin = shutil.which("ffmpeg")
    if sys_bin:
        return sys_bin
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        return None


def resolve_ffprobe_exe() -> str | None:
    env_bin = os.environ.get("HYDRA_FFPROBE_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    return shutil.which("ffprobe")


def probe_mp4_streams(video_path: str | Path) -> VideoStreamProbe:
    ffprobe = resolve_ffprobe_exe()
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height,r_frame_rate,nb_frames,duration:format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(proc.stdout)
        streams = info.get("streams") or []
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if not v_stream:
            raise RuntimeError(f"No video stream in {video_path}")
        num, den = (str(v_stream.get("r_frame_rate") or "24/1").split("/") + ["1"])[:2]
        fps = float(num) / max(1.0, float(den))
        v_dur = float(v_stream.get("duration") or (info.get("format") or {}).get("duration") or 0.0)
        nb_frames = int(v_stream.get("nb_frames") or round(v_dur * fps))
        a_dur = float(a_stream["duration"]) if a_stream and a_stream.get("duration") else None
        return VideoStreamProbe(
            width=int(v_stream["width"]),
            height=int(v_stream["height"]),
            fps=round(fps, 3),
            nb_frames=nb_frames,
            video_duration_sec=round(v_dur, 4),
            audio_duration_sec=round(a_dur, 4) if a_dur is not None else None,
        )

    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg:
        raise RuntimeError("Neither `ffprobe` nor `ffmpeg`/`imageio-ffmpeg` available to probe MP4")

    # Fallback header & frame counter via bundled imageio-ffmpeg binary
    import re

    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = proc.stderr
    m_dim = re.search(r"Video:.*?,\s*(\d+)x(\d+)", stderr)
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
    m_frm = re.findall(r"frame=\s*(\d+)", stderr)
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)

    width = int(m_dim.group(1)) if m_dim else 0
    height = int(m_dim.group(2)) if m_dim else 0
    fps = float(m_fps.group(1)) if m_fps else 24.0
    dur = (
        int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
        if m_dur
        else 0.0
    )
    nb_frames = int(m_frm[-1]) if m_frm else round(dur * fps)
    has_audio = "Audio:" in stderr
    return VideoStreamProbe(
        width=width,
        height=height,
        fps=round(fps, 3),
        nb_frames=nb_frames,
        video_duration_sec=round(nb_frames / fps if nb_frames else dur, 4),
        audio_duration_sec=round(dur, 4) if has_audio else None,
    )


def check_grid_and_sync(
    probe: VideoStreamProbe,
    *,
    expected_frames: int,
    expected_fps: int = 24,
    expect_audio: bool = False,
    max_av_drift_ms: float = 45.0,
) -> GridSyncVerdict:
    reasons: list[str] = []
    if abs(probe.fps - float(expected_fps)) > 0.15:
        reasons.append(f"fps={probe.fps} != {expected_fps}")
    if abs(probe.nb_frames - expected_frames) > 1:
        reasons.append(f"frames={probe.nb_frames} != {expected_frames}")

    drift_ms = 0.0
    if expect_audio:
        if probe.audio_duration_sec is None:
            reasons.append("missing_audio_stream")
        else:
            drift_ms = abs(probe.video_duration_sec - probe.audio_duration_sec) * 1000.0
            if drift_ms > max_av_drift_ms:
                reasons.append(f"av_drift={drift_ms:.1f}ms > {max_av_drift_ms}ms")

    return GridSyncVerdict(
        passed=not reasons,
        actual_frames=probe.nb_frames,
        actual_fps=probe.fps,
        av_drift_ms=round(drift_ms, 2),
        reason="; ".join(reasons),
    )


def sample_video_frames_rgb(video_path: str | Path, *, max_samples: int = 12) -> list[np.ndarray]:
    """Decode up to `max_samples` evenly-spaced RGB frames from an MP4 via ffmpeg pipe."""
    probe = probe_mp4_streams(video_path)
    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg or probe.width <= 0 or probe.height <= 0:
        raise RuntimeError(f"Cannot decode frames from {video_path}")

    step = max(1, probe.nb_frames // max(1, max_samples))
    vf = f"select='not(mod(n\\,{step}))'"
    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-fps_mode",
            "vfr",
            "-frames:v",
            str(max_samples),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    frame_bytes = probe.width * probe.height * 3
    if frame_bytes == 0 or len(proc.stdout) < frame_bytes:
        return []
    count = len(proc.stdout) // frame_bytes
    arr = np.frombuffer(proc.stdout[: count * frame_bytes], dtype=np.uint8)
    return list(arr.reshape(count, probe.height, probe.width, 3))


def extract_last_frame_png(video_path: str | Path, dest_png: str | Path) -> Path:
    """Extract the final clean RGB frame of an MP4 into a lossless PNG for `bounded_carry`."""
    frames = sample_video_frames_rgb(video_path, max_samples=24)
    if not frames:
        raise RuntimeError(f"Failed to decode any frame from {video_path}")
    out = Path(dest_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frames[-1]).save(out, format="PNG")
    return out


def _decode_audio_mono_16k(media_path: str | Path) -> np.ndarray:
    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg:
        return np.zeros(0, dtype=np.float32)
    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _rms_envelope_40hz(pcm_16k: np.ndarray) -> np.ndarray:
    hop = 400  # 25ms @ 16kHz = MiniMax H3 40Hz audio latent rate
    n_bins = len(pcm_16k) // hop
    if n_bins <= 0:
        return np.zeros(0, dtype=np.float32)
    blocks = pcm_16k[: n_bins * hop].reshape(n_bins, hop)
    return np.sqrt((blocks * blocks).mean(axis=1)).astype(np.float32)


def check_audio_envelope_sync(
    video_path: str | Path,
    reference_wav_path: str | Path,
    *,
    min_correlation: float = 0.45,
    max_silent_leak_ratio: float = 0.25,
) -> AudioEnvelopeVerdict:
    """Verify rendered MP4 speech envelope matches Stage 2 `grid.wav` (catches unscripted H3 babble)."""
    vid_env = _rms_envelope_40hz(_decode_audio_mono_16k(video_path))
    ref_env = _rms_envelope_40hz(_decode_audio_mono_16k(reference_wav_path))
    n = min(len(vid_env), len(ref_env))
    if n < 6 or float(ref_env[:n].std()) < 1e-4:
        return AudioEnvelopeVerdict(passed=True, correlation=1.0, silent_leak_ratio=0.0)

    v = vid_env[:n]
    r = ref_env[:n]
    if float(v.std()) < 1e-5:
        return AudioEnvelopeVerdict(
            passed=False,
            correlation=0.0,
            silent_leak_ratio=0.0,
            reason="rendered_audio_silent_despite_dialogue",
        )

    corr = float(np.corrcoef(v, r)[0, 1])
    silent_mask = r < 0.005
    leak_ratio = float((v[silent_mask] > 0.025).mean()) if bool(silent_mask.any()) else 0.0

    reasons: list[str] = []
    if corr < min_correlation:
        reasons.append(f"audio_env_corr={corr:.3f} < {min_correlation}")
    if leak_ratio > max_silent_leak_ratio:
        reasons.append(f"unscripted_speech_leak={leak_ratio:.3f} > {max_silent_leak_ratio}")

    return AudioEnvelopeVerdict(
        passed=not reasons,
        correlation=round(corr, 4),
        silent_leak_ratio=round(leak_ratio, 4),
        reason="; ".join(reasons),
    )
