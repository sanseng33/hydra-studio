"""Dual-Mode Narrative Soundtrack & Foley Soundbank Engine (`soundbank.py`).

Resolution hierarchy for each `MusicCueSpec`:
1. Explicit `cue.audio_path` override;
2. Local tagged mood library (`<soundbank_dir>/bgm/<mood>/*.{wav,mp3,flac,m4a,ogg}`);
3. ComfyUI Native `ACE-Step` (`ace_step_v1_3.5b.safetensors` / `ace_step_v1.5`) when connected;
4. Multi-instrument 48kHz stereo studio score synthesizer (felt piano, fingerstyle acoustic guitar,
   expressive solo cello, thriller staccato strings & velvet-noise concert hall reverb).

Resolution hierarchy for each `shot.sfx_cues` tag:
1. Local Foley library (`<soundbank_dir>/sfx/<tag>/*.{wav,mp3,flac,m4a,ogg}`) placed at motivated
   action onset (`compute_sfx_onset_sec`);
2. Procedural 48kHz stereo Foley synthesizer (`icu_monitor`, `teacup_set`, `tire_screech`,
   `crash_impact`, `wind_siren`).
"""

from __future__ import annotations

import hashlib
import subprocess
import wave
from pathlib import Path

import numpy as np

from ..comfy.client import ComfyHttpClient
from ..comfy.preflight import PreflightReport
from ..gates.media_probe import resolve_ffmpeg_exe
from ..schema.episode import MusicCueSpec, MusicMood, ShotSpec
from ..workflows.acestep_bgm import build_acestep_bgm_workflow
from .audio_track import match_channels, read_wav_float32, resample_linear, write_wav_pcm16
from .music_director import DEFAULT_ACE_STEP_PROMPTS

AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".flac", ".m4a", ".ogg")
ONESHOT_SFX_TAGS: frozenset[str] = frozenset(
    {"teacup_set", "tire_screech", "crash_impact", "wechat_pop", "comedy_freeze"}
)


def load_any_audio_stereo(path: str | Path, sample_rate: int = 48000) -> np.ndarray:
    """Decode WAV/MP3/FLAC/M4A/OGG into `(samples, 2)` float32 stereo PCM at `sample_rate`."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    if src.suffix.lower() == ".wav":
        try:
            pcm, sr = read_wav_float32(src)
            return match_channels(resample_linear(pcm, sr, sample_rate), 2)
        except (wave.Error, ValueError, EOFError) as wav_err:
            # 24-bit or IEEE float WAVs fall through to ffmpeg decoder below
            _ = wav_err

    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg:
        raise RuntimeError(f"ffmpeg required to decode compressed audio {src}")
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-f",
            "s16le",
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(f"Failed decoding audio {src}: {err}")
    pcm = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
    return pcm.reshape(-1, 2)


def _fft_lowpass(sig: np.ndarray, sr: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    if len(sig) == 0:
        return sig
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / float(sr))
    gain = 1.0 / np.sqrt(1.0 + (freqs / max(20.0, float(cutoff_hz))) ** (2 * order))
    if sig.ndim == 1:
        spec = np.fft.rfft(sig) * gain
        return np.fft.irfft(spec, n=len(sig)).astype(np.float32)
    spec = np.fft.rfft(sig, axis=0) * gain[:, None]
    return np.fft.irfft(spec, n=len(sig), axis=0).astype(np.float32)


def _fft_bandpass(sig: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    if len(sig) == 0:
        return sig
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / float(sr))
    safe_f = np.maximum(freqs, 1e-3)
    hp = 1.0 / np.sqrt(1.0 + (max(10.0, low_hz) / safe_f) ** 4)
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(low_hz + 20.0, high_hz)) ** 4)
    gain = (hp * lp).astype(np.float32)
    gain[0] = 0.0
    if sig.ndim == 1:
        return np.fft.irfft(np.fft.rfft(sig) * gain, n=len(sig)).astype(np.float32)
    return np.fft.irfft(np.fft.rfft(sig, axis=0) * gain[:, None], n=len(sig), axis=0).astype(np.float32)


def _apply_hall_reverb(
    dry: np.ndarray,
    sr: int,
    *,
    rt60_sec: float = 1.85,
    wet: float = 0.28,
    highcut_hz: float = 3400.0,
    seed: int = 101,
) -> np.ndarray:
    """Fast FFT velvet-noise stereo concert hall reverb with warm HF air damping."""
    if len(dry) == 0 or wet <= 0.0:
        return dry.astype(np.float32)
    rng = np.random.default_rng(seed)
    ir_len = max(64, round(rt60_sec * sr))
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.91 * t / max(0.2, rt60_sec)).astype(np.float32)

    ir = np.zeros((ir_len, 2), dtype=np.float32)
    # Distinct early reflections L/R (18ms..75ms) + diffuse velvet tail
    for delay_ms, amp_l, amp_r in (
        (19.0, 0.42, 0.18),
        (28.5, 0.16, 0.40),
        (41.2, 0.31, 0.24),
        (57.8, 0.20, 0.33),
        (73.4, 0.22, 0.19),
    ):
        idx = round(delay_ms * 0.001 * sr)
        if idx < ir_len:
            ir[idx, 0] += amp_l
            ir[idx, 1] += amp_r

    density = max(8, round(sr / 1800.0))
    for ch in (0, 1):
        pulses = np.zeros(ir_len, dtype=np.float32)
        positions = np.arange(round(0.025 * sr), ir_len, density)
        jitter = rng.integers(0, max(1, density // 2), size=len(positions))
        pos = np.clip(positions + jitter, 0, ir_len - 1)
        pulses[pos] = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=len(pos))
        ir[:, ch] += pulses * decay * 0.26

    ir = _fft_lowpass(ir, sr, highcut_hz)
    ir_norm = float(np.sqrt(np.mean(ir**2)) * np.sqrt(ir_len)) + 1e-6
    ir /= ir_norm * 1.4

    n_fft = 1 << int(np.ceil(np.log2(len(dry) + ir_len)))
    wet_sig = np.fft.irfft(
        np.fft.rfft(dry, n=n_fft, axis=0) * np.fft.rfft(ir, n=n_fft, axis=0),
        n=n_fft,
        axis=0,
    )[: len(dry)].astype(np.float32)
    return ((1.0 - wet) * dry + wet * wet_sig).astype(np.float32)


def _pan_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Equal-power stereo panner (`pan` in `[-1.0, +1.0]`)."""
    angle = (np.clip(pan, -1.0, 1.0) + 1.0) * (np.pi / 4.0)
    left = mono * float(np.cos(angle))
    right = mono * float(np.sin(angle))
    return np.stack([left, right], axis=1).astype(np.float32)


def _add_note(canvas: np.ndarray, note_stereo: np.ndarray, start_sec: float, sr: int) -> None:
    st = max(0, round(start_sec * sr))
    if st >= len(canvas):
        return
    en = min(len(canvas), st + len(note_stereo))
    canvas[st:en] += note_stereo[: en - st]


def _midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def _felt_piano_note(freq: float, dur_sec: float, sr: int, *, velocity: float = 0.75) -> np.ndarray:
    n = max(16, round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = np.zeros(n, dtype=np.float32)
    inharmonic = 0.00014
    for k, amp in enumerate((1.0, 0.56, 0.29, 0.15, 0.08, 0.04, 0.02), start=1):
        fk = freq * k * float(np.sqrt(1.0 + inharmonic * (k**2)))
        if fk >= sr * 0.44:
            break
        tau = max(0.18, (2.2 / (1.0 + 0.55 * (k - 1))) * min(1.3, dur_sec / 2.0))
        env = np.exp(-t / tau)
        # Dual unison strings (+/- 0.45 cents) for organic piano warmth
        detune = 2.0 ** (0.45 / 1200.0)
        wave_k = 0.5 * (np.sin(2.0 * np.pi * fk * t) + np.sin(2.0 * np.pi * fk * detune * t + 0.3 * k))
        sig += float(amp) * wave_k.astype(np.float32) * env.astype(np.float32)

    # Soft felt hammer thud (first 14ms)
    hammer_env = np.exp(-t / 0.0055).astype(np.float32)
    sig += 0.08 * np.sin(2.0 * np.pi * 135.0 * t).astype(np.float32) * hammer_env

    attack = np.minimum(1.0, t / 0.009).astype(np.float32)
    rel_len = min(n // 3, round(0.12 * sr))
    if rel_len > 1:
        attack[-rel_len:] *= np.linspace(1.0, 0.0, rel_len, dtype=np.float32)
    return (sig * attack * float(velocity) * 0.24).astype(np.float32)


def _guitar_pluck(freq: float, dur_sec: float, sr: int, *, velocity: float = 0.75) -> np.ndarray:
    n = max(16, round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 10):
        fk = freq * k
        if fk >= sr * 0.44:
            break
        # Acoustic spruce top body resonance around 185Hz & 390Hz
        body_boost = 1.28 if (150.0 <= fk <= 430.0) else 1.0
        amp = (1.0 / (k**1.32)) * body_boost
        tau = max(0.12, 1.85 / (1.0 + 0.48 * (k - 1)))
        sig += float(amp) * np.sin(2.0 * np.pi * fk * t + 0.15 * k).astype(np.float32) * np.exp(-t / tau).astype(np.float32)

    attack = np.minimum(1.0, t / 0.0045).astype(np.float32)
    rel_len = min(n // 4, round(0.08 * sr))
    if rel_len > 1:
        attack[-rel_len:] *= np.linspace(1.0, 0.0, rel_len, dtype=np.float32)
    return (sig * attack * float(velocity) * 0.24).astype(np.float32)


def _bowed_string_note(
    freq: float,
    dur_sec: float,
    sr: int,
    *,
    velocity: float = 0.7,
    attack_sec: float = 0.24,
    vibrato_hz: float = 5.1,
    vibrato_cents: float = 13.0,
    tremolo_hz: float = 0.0,
) -> np.ndarray:
    n = max(32, round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    vib_depth = (2.0 ** (vibrato_cents / 1200.0) - 1.0) * np.clip((t - 0.18) / 0.35, 0.0, 1.0)
    inst_freq = freq * (1.0 + vib_depth * np.sin(2.0 * np.pi * vibrato_hz * t))
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)

    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 9):
        if freq * k >= sr * 0.42:
            break
        formant = 1.35 if (210.0 <= freq * k <= 680.0) else (0.72 if freq * k > 1800.0 else 1.0)
        amp = (1.0 / (k**1.12)) * formant
        sig += float(amp) * np.sin(k * phase + 0.2 * k).astype(np.float32)

    att = np.clip(t / max(0.015, attack_sec), 0.0, 1.0)
    rel = np.clip((dur_sec - t) / max(0.04, min(0.32, dur_sec * 0.32)), 0.0, 1.0)
    env = (0.5 - 0.5 * np.cos(np.pi * att)) * (0.5 - 0.5 * np.cos(np.pi * rel))
    if tremolo_hz > 0.0:
        env = env * (0.68 + 0.32 * np.sin(2.0 * np.pi * tremolo_hz * t))
    return (sig * env.astype(np.float32) * float(velocity) * 0.18).astype(np.float32)


def synthesize_mood_stem(
    mood: MusicMood,
    duration_sec: float,
    *,
    sample_rate: int = 48000,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a rich, emotionally tailored 48kHz stereo instrumental score stem."""
    dur = max(2.0, float(duration_sec))
    n = round(dur * sample_rate)
    canvas = np.zeros((n, 2), dtype=np.float32)

    if mood == "tragic_piano":
        # D minor 64 BPM: felt piano broken chords + mournful low cello pedal
        beat = 60.0 / 64.0
        prog = [
            (50, [57, 62, 65, 64]),  # Dm9 (D2, A3, D4, F4, E4)
            (46, [58, 62, 65, 69]),  # Bbmaj7
            (43, [55, 58, 62, 65]),  # Gm7
            (45, [57, 62, 64, 61]),  # A7sus4 -> A7
        ]
        bar_dur = 4.0 * beat
        t_cur = 0.0
        idx = 0
        while t_cur < dur:
            bass_m, arp_m = prog[idx % len(prog)]
            cello = _bowed_string_note(_midi_to_hz(bass_m), bar_dur + 0.4, sample_rate, velocity=0.58)
            _add_note(canvas, _pan_stereo(cello, -0.18), t_cur, sample_rate)
            bass_p = _felt_piano_note(_midi_to_hz(bass_m + 12), bar_dur, sample_rate, velocity=0.68)
            _add_note(canvas, _pan_stereo(bass_p, -0.25), t_cur, sample_rate)
            for step_i, m_note in enumerate(arp_m):
                nt = t_cur + (step_i + 0.5) * beat * 0.85
                pn = _felt_piano_note(_midi_to_hz(m_note), beat * 2.4, sample_rate, velocity=0.64)
                _add_note(canvas, _pan_stereo(pn, 0.12 * (step_i - 1.5)), nt, sample_rate)
            t_cur += bar_dur
            idx += 1
        return _apply_hall_reverb(canvas, sample_rate, rt60_sec=2.3, wet=0.36, highcut_hz=2900.0, seed=seed)

    if mood == "warm_acoustic":
        # G major 84 BPM: fingerstyle acoustic guitar Travis-style arpeggios + warm string pad
        beat = 60.0 / 84.0
        prog = [
            (43, [55, 59, 62, 67, 62, 59]),  # G
            (42, [54, 57, 62, 66, 62, 57]),  # D/F#
            (40, [52, 55, 59, 64, 59, 55]),  # Em7
            (48, [55, 60, 62, 67, 62, 60]),  # Cadd9
        ]
        bar_dur = 4.0 * beat
        t_cur = 0.0
        idx = 0
        while t_cur < dur:
            bass_m, pick_m = prog[idx % len(prog)]
            pad = _bowed_string_note(_midi_to_hz(bass_m + 12), bar_dur + 0.3, sample_rate, velocity=0.34, vibrato_cents=8.0)
            _add_note(canvas, _pan_stereo(pad, 0.20), t_cur, sample_rate)
            thumb = _guitar_pluck(_midi_to_hz(bass_m), bar_dur * 0.9, sample_rate, velocity=0.78)
            _add_note(canvas, _pan_stereo(thumb, -0.22), t_cur, sample_rate)
            sub = beat * 0.5
            for s_i in range(7):
                m_note = pick_m[s_i % len(pick_m)]
                plk = _guitar_pluck(_midi_to_hz(m_note), sub * 2.8, sample_rate, velocity=0.66)
                _add_note(canvas, _pan_stereo(plk, -0.15 + 0.08 * (s_i % 4)), t_cur + (s_i + 1) * sub, sample_rate)
            t_cur += bar_dur
            idx += 1
        return _apply_hall_reverb(canvas, sample_rate, rt60_sec=1.55, wet=0.25, highcut_hz=3800.0, seed=seed)

    if mood == "dark_suspense":
        # C minor 72 BPM: ominous low double-bass fifths + minor-second cello tremolo + sparse low piano
        beat = 60.0 / 72.0
        bar_dur = 4.0 * beat
        roots = [36, 36, 39, 38]  # C2, C2, Eb2, D2
        t_cur = 0.0
        idx = 0
        while t_cur < dur:
            r_m = roots[idx % len(roots)]
            drone = _bowed_string_note(_midi_to_hz(r_m), bar_dur + 0.5, sample_rate, velocity=0.78, vibrato_cents=6.0)
            _add_note(canvas, _pan_stereo(drone, 0.0), t_cur, sample_rate)
            # Tense semitone G3 / Ab3 tremolo
            trem_a = _bowed_string_note(
                _midi_to_hz(55), bar_dur, sample_rate, velocity=0.38, tremolo_hz=9.5, vibrato_cents=5.0
            )
            trem_b = _bowed_string_note(
                _midi_to_hz(56), bar_dur, sample_rate, velocity=0.34, tremolo_hz=10.2, vibrato_cents=5.0
            )
            _add_note(canvas, _pan_stereo(trem_a, -0.35), t_cur, sample_rate)
            _add_note(canvas, _pan_stereo(trem_b, 0.35), t_cur, sample_rate)
            # Sparse prepared-piano low pulse on beat 1 & beat 3.5
            p1 = _felt_piano_note(_midi_to_hz(r_m + 12), beat * 1.8, sample_rate, velocity=0.62)
            p2 = _felt_piano_note(_midi_to_hz(r_m + 19), beat * 1.4, sample_rate, velocity=0.50)
            _add_note(canvas, _pan_stereo(p1, -0.15), t_cur, sample_rate)
            _add_note(canvas, _pan_stereo(p2, 0.18), t_cur + 2.5 * beat, sample_rate)
            t_cur += bar_dur
            idx += 1
        return _apply_hall_reverb(canvas, sample_rate, rt60_sec=2.4, wet=0.34, highcut_hz=2200.0, seed=seed)

    if mood == "crisis_thriller":
        # D minor 132 BPM: fast driving 16th staccato ostinato + heartbeat sub-pulse + rising tension sweep
        step = (60.0 / 132.0) * 0.5
        ostinato = [50, 53, 57, 58, 57, 53, 50, 49]  # D3, F3, A3, Bb3, A3, F3, D3, C#3
        t_cur = 0.0
        s_idx = 0
        while t_cur < dur:
            prog_ratio = min(1.0, t_cur / max(1.0, dur))
            m_note = ostinato[s_idx % len(ostinato)]
            vel = 0.62 + 0.28 * prog_ratio
            stac = _bowed_string_note(
                _midi_to_hz(m_note), step * 0.88, sample_rate, velocity=vel, attack_sec=0.018, vibrato_cents=4.0
            )
            _add_note(canvas, _pan_stereo(stac, -0.28 if s_idx % 2 == 0 else 0.28), t_cur, sample_rate)
            if s_idx % 4 == 0:
                # Lub-dub sub-bass heartbeat
                hb_t = np.arange(round(0.28 * sample_rate), dtype=np.float32) / float(sample_rate)
                lub = np.sin(2.0 * np.pi * 56.0 * hb_t) * np.exp(-hb_t / 0.055)
                dub_t = np.clip(hb_t - 0.13, 0.0, None)
                dub = (hb_t >= 0.13) * np.sin(2.0 * np.pi * 64.0 * dub_t) * np.exp(-dub_t / 0.045)
                hb = ((lub + 0.85 * dub) * (0.28 + 0.15 * prog_ratio)).astype(np.float32)
                _add_note(canvas, _pan_stereo(hb, 0.0), t_cur, sample_rate)
            t_cur += step
            s_idx += 1

        # Continuous rising Shepard/string riser across the cue
        t_all = np.arange(n, dtype=np.float32) / float(sample_rate)
        f_sweep = 220.0 * (2.0 ** (1.6 * (t_all / max(1.0, dur))))
        riser_phase = 2.0 * np.pi * np.cumsum(f_sweep) / float(sample_rate)
        riser_env = ((t_all / max(1.0, dur)) ** 1.6) * 0.14
        riser = (np.sin(riser_phase) * riser_env).astype(np.float32)
        canvas += _pan_stereo(riser, 0.0)
        return _apply_hall_reverb(canvas, sample_rate, rt60_sec=1.25, wet=0.22, highcut_hz=4200.0, seed=seed)

    if mood == "silent_tension":
        # Post-crash desolate hollow fifths (A3 + E4) breathing slowly
        pad_a = _bowed_string_note(_midi_to_hz(57), dur, sample_rate, velocity=0.34, attack_sec=0.9, vibrato_cents=4.0)
        pad_e = _bowed_string_note(_midi_to_hz(64), dur, sample_rate, velocity=0.26, attack_sec=1.2, vibrato_cents=5.0)
        canvas += _pan_stereo(pad_a, -0.3) + _pan_stereo(pad_e, 0.3)
        return _apply_hall_reverb(canvas, sample_rate, rt60_sec=2.8, wet=0.48, highcut_hz=1900.0, seed=seed)

    # Default / "emotional_hook": A minor 76 BPM soaring cello melody + rolling warm piano arpeggios
    beat = 60.0 / 76.0
    chords = [
        (45, [57, 60, 64, 69]),  # Am
        (41, [53, 57, 60, 64]),  # Fmaj7
        (50, [57, 62, 65, 69]),  # Dm9
        (40, [52, 56, 59, 64]),  # E7
    ]
    melody = [64, 69, 72, 71, 69, 67, 65, 64]  # E4 -> A4 -> C5 -> B4 -> A4 -> G4 -> F4 -> E4
    bar_dur = 4.0 * beat
    t_cur = 0.0
    idx = 0
    while t_cur < dur:
        bass_m, arp_m = chords[idx % len(chords)]
        bass_p = _felt_piano_note(_midi_to_hz(bass_m), bar_dur, sample_rate, velocity=0.72)
        _add_note(canvas, _pan_stereo(bass_p, -0.22), t_cur, sample_rate)
        for s_i in range(8):
            pn = _felt_piano_note(_midi_to_hz(arp_m[s_i % len(arp_m)]), beat * 1.6, sample_rate, velocity=0.60)
            _add_note(canvas, _pan_stereo(pn, -0.18 + 0.09 * (s_i % 4)), t_cur + s_i * beat * 0.5, sample_rate)
        # Expressive solo cello 2 notes per bar (dropped 1 octave into rich tenor register)
        for m_slot in (0, 1):
            mel_m = melody[(idx * 2 + m_slot) % len(melody)] - 12
            swell = 0.78 + 0.20 * min(1.0, (t_cur + m_slot * 2.0 * beat) / max(2.0, dur))
            cello = _bowed_string_note(
                _midi_to_hz(mel_m),
                2.0 * beat + 0.25,
                sample_rate,
                velocity=swell,
                attack_sec=0.18,
                vibrato_hz=5.4,
                vibrato_cents=16.0,
            )
            _add_note(canvas, _pan_stereo(cello, 0.08), t_cur + m_slot * 2.0 * beat, sample_rate)
        t_cur += bar_dur
        idx += 1
    return _apply_hall_reverb(canvas, sample_rate, rt60_sec=2.2, wet=0.35, highcut_hz=3600.0, seed=seed)


def compute_sfx_onset_sec(sfx_tag: str, shot: ShotSpec | None, duration_sec: float) -> float:
    """Compute dramatic onset timestamp inside `shot` for one-shot Foley actions."""
    if sfx_tag not in ONESHOT_SFX_TAGS:
        return 0.0
    turns = shot.dialogue_turns if shot else []
    last_end = max((t.resolved_end_sec or 0.0 for t in turns), default=0.0)
    if sfx_tag == "teacup_set":
        return min(max(0.2, duration_sec * 0.15), 0.55)
    if sfx_tag == "tire_screech":
        onset = (last_end - 0.35) if last_end > 0.6 else 0.55
        return max(0.30, min(max(0.35, duration_sec - 1.35), onset))
    if sfx_tag == "crash_impact":
        onset = (last_end + 0.12) if last_end > 0.3 else 1.15
        return max(0.55, min(max(0.60, duration_sec - 1.05), onset))
    if sfx_tag == "wechat_pop":
        return min(0.14, max(0.05, duration_sec * 0.06))
    if sfx_tag == "comedy_freeze":
        return min(0.20, max(0.08, duration_sec * 0.08))
    return 0.0


def synthesize_sfx_clip(
    sfx_tag: str,
    duration_sec: float,
    *,
    sample_rate: int = 48000,
    seed: int = 707,
) -> np.ndarray:
    """Synthesize a clean 48kHz stereo Foley asset (one-shot clip or ambient bed)."""
    rng = np.random.default_rng(seed)
    if sfx_tag == "teacup_set":
        dur = 0.55
        n = round(dur * sample_rate)
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        # Ceramic porcelain ping + solid walnut desk thump
        wood = 0.48 * np.sin(2.0 * np.pi * 168.0 * t) * np.exp(-t / 0.022)
        ring1 = 0.26 * np.sin(2.0 * np.pi * 1890.0 * t) * np.exp(-t / 0.038)
        ring2 = 0.16 * np.sin(2.0 * np.pi * 2960.0 * t) * np.exp(-t / 0.024)
        scrape = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sample_rate, 600.0, 2400.0) * np.exp(-t / 0.018) * 0.12
        mono = (wood + ring1 + ring2 + scrape).astype(np.float32)
        return _apply_hall_reverb(_pan_stereo(mono, 0.12), sample_rate, rt60_sec=0.65, wet=0.18, seed=seed)

    if sfx_tag == "tire_screech":
        dur = max(1.4, min(2.2, duration_sec))
        n = round(dur * sample_rate)
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        jitter = 18.0 * np.sin(2.0 * np.pi * 23.0 * t) + 9.0 * np.sin(2.0 * np.pi * 61.0 * t)
        f1 = 1140.0 + 180.0 * np.sin(np.pi * t / dur) + jitter
        f2 = 2290.0 + 260.0 * np.sin(np.pi * t / dur) + 1.6 * jitter
        ph1 = 2.0 * np.pi * np.cumsum(f1) / float(sample_rate)
        ph2 = 2.0 * np.pi * np.cumsum(f2) / float(sample_rate)
        rub = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sample_rate, 750.0, 3600.0)
        env = np.clip(t / 0.08, 0.0, 1.0) * np.clip((dur - t) / 0.18, 0.0, 1.0)
        squeal = (0.36 * np.tanh(1.8 * np.sin(ph1)) + 0.22 * np.sin(ph2) + 0.28 * rub) * env
        return _pan_stereo(squeal.astype(np.float32) * 0.72, -0.15)

    if sfx_tag == "crash_impact":
        dur = 1.75
        n = round(dur * sample_rate)
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        # Sub-bass chassis punch + metallic body crunch + tempered safety glass shatter tinkles
        boom = 0.85 * np.sin(2.0 * np.pi * (95.0 * np.exp(-t / 0.16) + 42.0) * t) * np.exp(-t / 0.24)
        crunch_noise = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sample_rate, 180.0, 2600.0)
        crunch = crunch_noise * np.exp(-t / 0.28) * 0.65
        glass = np.zeros(n, dtype=np.float32)
        for shard_i in range(22):
            st_s = 0.04 + float(rng.uniform(0.0, 0.85))
            idx = round(st_s * sample_rate)
            g_len = min(n - idx, round(0.14 * sample_rate))
            if g_len > 16:
                gt = np.arange(g_len, dtype=np.float32) / float(sample_rate)
                gf = float(rng.uniform(3400.0, 7600.0))
                glass[idx : idx + g_len] += (
                    float(rng.uniform(0.08, 0.22))
                    * np.sin(2.0 * np.pi * gf * gt)
                    * np.exp(-gt / float(rng.uniform(0.018, 0.045)))
                ).astype(np.float32)
        left = (boom + crunch + glass).astype(np.float32)
        right = (boom + 0.9 * crunch + np.roll(glass, 180)).astype(np.float32)
        stereo = np.tanh(np.stack([left, right], axis=1) * 0.88).astype(np.float32)
        return _apply_hall_reverb(stereo, sample_rate, rt60_sec=1.1, wet=0.22, seed=seed)

    if sfx_tag == "icu_monitor":
        dur = max(2.0, duration_sec)
        n = round(dur * sample_rate)
        canvas = np.zeros((n, 2), dtype=np.float32)
        pip_len = round(0.095 * sample_rate)
        pt = np.arange(pip_len, dtype=np.float32) / float(sample_rate)
        env = np.clip(pt / 0.008, 0.0, 1.0) * np.clip((0.095 - pt) / 0.022, 0.0, 1.0)
        pip = (0.34 * np.sin(2.0 * np.pi * 988.0 * pt) * env).astype(np.float32)
        pip_st = _pan_stereo(pip, 0.28)
        t_cur = 0.42
        while t_cur < dur - 0.12:
            _add_note(canvas, pip_st, t_cur, sample_rate)
            t_cur += 1.18
        return _apply_hall_reverb(canvas, sample_rate, rt60_sec=0.95, wet=0.20, seed=seed)

    if sfx_tag == "wind_siren":
        dur = max(2.0, duration_sec)
        n = round(dur * sample_rate)
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        # Howling cold highway dusk wind + distant Doppler two-tone ambulance siren
        wind_l = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sample_rate, 180.0, 680.0)
        wind_r = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sample_rate, 210.0, 720.0)
        gust = (0.55 + 0.45 * np.sin(2.0 * np.pi * 0.28 * t + 0.6)).astype(np.float32)
        wind = np.stack([wind_l * gust, wind_r * gust], axis=1) * 0.24

        # Distant muted Hi-Lo ambulance siren (650Hz / 860Hz, heavily low-passed so it feels far away)
        hi_lo = np.where((np.floor(t * 1.45) % 2) == 0, 650.0, 860.0)
        doppler = 1.0 - 0.03 * (t / max(1.0, dur))
        ph = 2.0 * np.pi * np.cumsum(hi_lo * doppler) / float(sample_rate)
        siren_raw = (0.12 * np.sin(ph) + 0.04 * np.sin(2.0 * ph)).astype(np.float32)
        siren_lp = _fft_lowpass(siren_raw, sample_rate, 1250.0)
        siren_env = np.clip(t / 0.6, 0.0, 1.0) * np.clip((dur - t) / 0.7, 0.2, 1.0)
        siren = _pan_stereo(siren_lp * siren_env.astype(np.float32), 0.38)
        return _apply_hall_reverb(wind + siren, sample_rate, rt60_sec=2.1, wet=0.38, seed=seed)

    return np.zeros((round(max(0.5, duration_sec) * sample_rate), 2), dtype=np.float32)


def _list_library_tracks(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def resolve_cue_audio(
    cue: MusicCueSpec,
    duration_sec: float,
    *,
    soundbank_dir: str | Path | None = None,
    bgm_backend: str = "hybrid",
    episode: int = 1,
    cue_index: int = 0,
    sample_rate: int = 48000,
    client: ComfyHttpClient | None = None,
    preflight: PreflightReport | None = None,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Resolve a `MusicCueSpec` into 48kHz stereo float32 PCM + provenance tag."""
    if cue.audio_path and Path(cue.audio_path).exists():
        return load_any_audio_stereo(cue.audio_path, sample_rate=sample_rate), f"explicit:{cue.audio_path}"

    if soundbank_dir and bgm_backend in ("hybrid", "soundbank_only"):
        mood_dir = Path(soundbank_dir) / "bgm" / cue.mood
        tracks = _list_library_tracks(mood_dir)
        if tracks:
            picked = tracks[(episode + cue_index) % len(tracks)]
            return load_any_audio_stereo(picked, sample_rate=sample_rate), f"soundbank:{picked.name}"

    if (
        bgm_backend in ("hybrid", "acestep_only")
        and client is not None
        and preflight is not None
        and preflight.has_acestep
    ):
        ckpt = preflight.resolved_models["acestep_checkpoint"]
        prompt_text = cue.prompt or DEFAULT_ACE_STEP_PROMPTS[cue.mood]
        key_hash = hashlib.sha256(
            f"{ckpt}|{cue.mood}|{prompt_text}|{round(duration_sec, 1)}".encode()
        ).hexdigest()[:12]
        seed = int(key_hash[:8], 16) % 2_000_000_000
        cached_wav = (cache_dir / f"{cue.id}_{key_hash}.wav") if cache_dir else None
        if cached_wav and cached_wav.exists():
            return load_any_audio_stereo(cached_wav, sample_rate=sample_rate), f"acestep_cache:{cached_wav.name}"

        wf = build_acestep_bgm_workflow(
            ckpt_name=ckpt,
            prompt=prompt_text,
            seconds=max(6.0, duration_sec + 1.5),
            seed=seed,
            filename_prefix=f"hydra/s6_bgm/{cue.id}",
        )
        prompt_id = client.queue_prompt(wf)
        hist = client.wait_for_history(prompt_id)
        files = client.extract_output_files(hist)
        audio_files = [
            f for f in files if f.filename.lower().endswith(AUDIO_EXTENSIONS)
        ] or files
        if audio_files:
            dl_dir = cache_dir or Path(".")
            dl_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(audio_files[0].filename).suffix or ".wav"
            raw_dl = dl_dir / f"{cue.id}_{key_hash}_raw{ext}"
            client.download_output(audio_files[0], raw_dl)
            pcm = load_any_audio_stereo(raw_dl, sample_rate=sample_rate)
            if cached_wav:
                write_wav_pcm16(cached_wav, pcm, sample_rate)
            return pcm, f"acestep:{ckpt}"

    seed = (episode * 1009 + cue_index * 131 + sum(ord(c) for c in cue.mood)) % 100_000
    return (
        synthesize_mood_stem(cue.mood, max(duration_sec + 1.0, 8.0), sample_rate=sample_rate, seed=seed),
        f"procedural:{cue.mood}",
    )


def resolve_sfx_audio(
    sfx_tag: str,
    duration_sec: float,
    *,
    shot: ShotSpec | None = None,
    soundbank_dir: str | Path | None = None,
    sample_rate: int = 48000,
) -> tuple[np.ndarray, str]:
    """Resolve a shot Foley cue onto a sample-exact `(round(duration_sec * sr), 2)` stereo canvas."""
    total_samples = max(1, round(duration_sec * sample_rate))
    canvas = np.zeros((total_samples, 2), dtype=np.float32)

    clip: np.ndarray | None = None
    source = f"procedural:{sfx_tag}"
    if soundbank_dir:
        sfx_dir = Path(soundbank_dir) / "sfx" / sfx_tag
        tracks = _list_library_tracks(sfx_dir)
        if tracks:
            picked = tracks[(shot.shot_no if shot else 0) % len(tracks)]
            clip = load_any_audio_stereo(picked, sample_rate=sample_rate)
            source = f"soundbank:{picked.name}"

    if clip is None:
        clip = synthesize_sfx_clip(sfx_tag, duration_sec, sample_rate=sample_rate)

    if sfx_tag in ONESHOT_SFX_TAGS:
        onset_sec = compute_sfx_onset_sec(sfx_tag, shot, duration_sec)
        _add_note(canvas, clip, onset_sec, sample_rate)
    else:
        # Ambient/bed cue: loop or trim smoothly across the shot duration
        if len(clip) > 0:
            reps = (total_samples // len(clip)) + 1
            bed = np.tile(clip, (reps, 1))[:total_samples].astype(np.float32)
            fade = min(total_samples // 4, round(0.18 * sample_rate))
            if fade > 1:
                bed[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
                bed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
            canvas += bed
    return canvas, source


def seed_default_soundbank(soundbank_dir: str | Path, *, sample_rate: int = 48000) -> dict[str, Path]:
    """Populate `<soundbank_dir>/bgm/<mood>/` and `<soundbank_dir>/sfx/<tag>/` with 48kHz stereo stems."""
    root = Path(soundbank_dir)
    written: dict[str, Path] = {}
    moods: tuple[MusicMood, ...] = (
        "tragic_piano",
        "warm_acoustic",
        "dark_suspense",
        "crisis_thriller",
        "silent_tension",
        "emotional_hook",
    )
    for m_idx, mood in enumerate(moods):
        dest = root / "bgm" / mood / f"default_{mood}.wav"
        if not dest.exists():
            stem = synthesize_mood_stem(mood, 20.0, sample_rate=sample_rate, seed=2026 + m_idx * 37)
            peak = float(np.abs(stem).max()) or 1.0
            stem = stem * (0.82 / peak)
            write_wav_pcm16(dest, stem, sample_rate)
        written[f"bgm/{mood}"] = dest

    for tag, dur in (
        ("icu_monitor", 8.0),
        ("teacup_set", 0.6),
        ("tire_screech", 1.8),
        ("crash_impact", 1.75),
        ("wind_siren", 8.0),
    ):
        dest = root / "sfx" / tag / f"default_{tag}.wav"
        if not dest.exists():
            clip = synthesize_sfx_clip(tag, dur, sample_rate=sample_rate)
            peak = float(np.abs(clip).max()) or 1.0
            clip = clip * (0.85 / peak)
            write_wav_pcm16(dest, clip, sample_rate)
        written[f"sfx/{tag}"] = dest
    return written
