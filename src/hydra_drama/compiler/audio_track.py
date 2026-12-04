"""Sample-exact pure-Python PCM WAV desilencer & H3 frame-grid stereo track assembler.

Operates natively via stdlib `wave` + `numpy` so unit tests and remote orchestrators
work identically on macOS, Linux cloud containers, and Windows without requiring local ffmpeg
just to inspect, trim, or place WAV dialogue tracks.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DesilenceStats:
    input_sec: float
    output_sec: float
    compressed_pauses: int


def read_wav_float32(path: str | Path) -> tuple[np.ndarray, int]:
    """Read 16-bit or 32-bit PCM WAV into float32 array of shape `(samples, channels)` in `[-1, 1]`."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if nframes == 0:
        return np.zeros((0, max(1, channels)), dtype=np.float32), sr

    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} bytes in {path}")

    return pcm.reshape(-1, channels), sr


def write_wav_pcm16(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write `(samples, channels)` float32 array in `[-1, 1]` as 16-bit PCM WAV."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim == 1:
        audio = audio[:, None]
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(int(pcm16.shape[1]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return dest


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    dst_len = max(1, round(len(audio) * float(dst_sr) / float(src_sr)))
    src_x = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    cols = [np.interp(dst_x, src_x, audio[:, ch]) for ch in range(audio.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def match_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    if audio.shape[1] == channels:
        return audio
    if audio.shape[1] == 1 and channels == 2:
        return np.repeat(audio, 2, axis=1)
    if channels == 1:
        return audio.mean(axis=1, keepdims=True).astype(np.float32)
    raise ValueError(f"Cannot convert {audio.shape[1]} channels to {channels}")


def desilence_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    gate_db: float = -40.0,
    relative_db: float = -35.0,
    frame_ms: float = 20.0,
    pad_ms: float = 60.0,
    max_pause_ms: float = 350.0,
    min_speech_ms: float = 60.0,
) -> tuple[np.ndarray, DesilenceStats]:
    """Trim leading/trailing silence and cap excessive internal pauses without stretching speech."""
    in_sec = len(audio) / float(sample_rate) if sample_rate > 0 else 0.0
    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    n_frames = len(audio) // hop
    if n_frames == 0:
        return audio, DesilenceStats(round(in_sec, 4), round(in_sec, 4), 0)

    mono = audio[: n_frames * hop].mean(axis=1).reshape(n_frames, hop)
    rms_db = 20.0 * np.log10(np.sqrt((mono**2).mean(axis=1)) + 1e-9)
    threshold = max(gate_db, float(rms_db.max()) + relative_db)
    active = rms_db > threshold

    min_samples = round(sample_rate * min_speech_ms / 1000.0)
    regions: list[list[int]] = []
    idx = 0
    while idx < n_frames:
        if active[idx]:
            end = idx
            while end < n_frames and active[end]:
                end += 1
            if (end - idx) * hop >= min_samples:
                regions.append([idx * hop, end * hop])
            idx = end
        else:
            idx += 1

    if not regions:
        return audio, DesilenceStats(round(in_sec, 4), round(in_sec, 4), 0)

    pad = round(sample_rate * pad_ms / 1000.0)
    max_pause = round(sample_rate * max_pause_ms / 1000.0)
    chunks: list[np.ndarray] = []
    compressed = 0

    cur_start = max(0, regions[0][0] - pad)
    cur_end = regions[0][1]
    for reg_start, reg_end in regions[1:]:
        gap = reg_start - cur_end
        if gap > max_pause:
            half = max_pause // 2
            chunks.append(audio[cur_start : cur_end + half])
            cur_start = reg_start - (max_pause - half)
            cur_end = reg_end
            compressed += 1
        else:
            cur_end = reg_end

    chunks.append(audio[cur_start : min(len(audio), cur_end + pad)])
    out = np.concatenate(chunks, axis=0).astype(np.float32)
    return out, DesilenceStats(round(in_sec, 4), round(len(out) / float(sample_rate), 4), compressed)


def expected_grid_samples(target_frames: int, fps: int = 24, sample_rate: int = 32000) -> int:
    """Exact sample count matching `target_frames / fps`."""
    return round(float(target_frames) * float(sample_rate) / float(fps))


def assemble_grid_aligned_wav(
    takes: list[tuple[str | Path, float]],
    *,
    target_frames: int,
    fps: int = 24,
    sample_rate: int = 32000,
    channels: int = 2,
    dest: str | Path,
    peak_ceiling_dbfs: float = -1.0,
) -> Path:
    """Place `(wav_path, start_sec)` takes onto a silent master track of exact `target_frames / fps` length."""
    total_samples = expected_grid_samples(target_frames, fps=fps, sample_rate=sample_rate)
    canvas = np.zeros((total_samples, channels), dtype=np.float32)

    for wav_path, start_sec in takes:
        if start_sec < 0:
            raise ValueError(f"Negative start_sec={start_sec} for {wav_path}")
        pcm, sr = read_wav_float32(wav_path)
        pcm = resample_linear(pcm, sr, sample_rate)
        pcm = match_channels(pcm, channels)

        offset = round(start_sec * float(sample_rate))
        if offset >= total_samples:
            raise ValueError(
                f"Take {wav_path} start_sec={start_sec}s exceeds grid track ({total_samples / sample_rate:.3f}s)"
            )
        end = min(total_samples, offset + len(pcm))
        canvas[offset:end] += pcm[: end - offset]

    peak = float(np.abs(canvas).max()) if len(canvas) else 0.0
    ceiling = float(10.0 ** (peak_ceiling_dbfs / 20.0))
    if peak > ceiling and peak > 0:
        canvas *= ceiling / peak

    return write_wav_pcm16(dest, canvas, sample_rate)
