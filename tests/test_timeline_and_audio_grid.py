from __future__ import annotations

from pathlib import Path

import numpy as np

from hydra_drama.compiler.audio_track import (
    assemble_grid_aligned_wav,
    desilence_audio,
    expected_grid_samples,
    read_wav_float32,
    write_wav_pcm16,
)
from hydra_drama.compiler.timeline import snap_h3_frames_cover, solve_shot_timeline
from hydra_drama.config import TimelineConfig
from hydra_drama.schema.episode import DialogueTurn, ShotSpec


def test_h3_frame_grid_cover_invariants() -> None:
    for tenths in range(5, 110):
        req_sec = tenths / 10.0
        frames = snap_h3_frames_cover(req_sec, fps=24)
        assert frames >= 39
        assert (frames - 5) % 17 == 0
        assert frames / 24.0 >= req_sec - 1e-9


def test_audio_first_timeline_expands_on_long_measured_tts() -> None:
    cfg = TimelineConfig()
    shot = ShotSpec(
        id="s1-10",
        shot_no=10,
        scene_id="sc_1",
        framing="cu",
        character_ids=["c1", "c2"],
        blocking_and_action="两人对视交锋",
        nominal_duration_sec=3.0,
        seed=42,
        dialogue_turns=[
            DialogueTurn(index=0, speaker_id="c1", text="你以为这样就能赢？", pre_pause_sec=0.6),
            DialogueTurn(index=1, speaker_id="c2", text="我们走着瞧。", pre_pause_sec=0.3),
        ],
    )

    # Measured TTS turns out longer than nominal 3.0s -> timeline must expand without overlap!
    solved = solve_shot_timeline(shot, cfg, measured_takes={0: 2.40, 1: 1.85})
    assert solved.audio_mode == "alternating_dialogue"
    assert solved.timeline is not None
    assert solved.timeline.timing_source == "measured_t8_takes"

    t0, t1 = solved.dialogue_turns
    assert t0.resolved_start_sec == 0.60
    assert t0.resolved_end_sec == 3.00
    assert t1.resolved_start_sec == 3.30
    assert t1.resolved_end_sec == 5.15
    assert solved.timeline.grid_duration_sec >= 5.15 + cfg.default_post_roll_sec
    assert (solved.timeline.target_frames - 5) % 17 == 0


def test_desilence_and_sample_exact_grid_wav(tmp_path: Path) -> None:
    sr = 32000
    # Build synthetic raw TTS: 0.4s silence + 0.5s 440Hz tone + 0.8s pause + 0.4s tone + 0.5s silence
    t_a = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    t_b = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)
    tone_a = (0.5 * np.sin(2 * np.pi * 440.0 * t_a))[:, None]
    tone_b = (0.5 * np.sin(2 * np.pi * 550.0 * t_b))[:, None]
    raw = np.concatenate(
        [
            np.zeros((int(sr * 0.4), 1), dtype=np.float32),
            tone_a.astype(np.float32),
            np.zeros((int(sr * 0.8), 1), dtype=np.float32),
            tone_b.astype(np.float32),
            np.zeros((int(sr * 0.5), 1), dtype=np.float32),
        ],
        axis=0,
    )

    trimmed, stats = desilence_audio(raw, sr, pad_ms=50.0, max_pause_ms=300.0)
    assert stats.compressed_pauses == 1
    # 0.5 + 0.4 + 0.3(max_pause) + 0.1(2*pad) = ~1.30s (much shorter than 2.60s raw)
    assert 1.20 <= stats.output_sec <= 1.40

    take_path = write_wav_pcm16(tmp_path / "take0.wav", trimmed, sr)
    master_path = assemble_grid_aligned_wav(
        [(take_path, 0.75)],
        target_frames=124,
        fps=24,
        sample_rate=sr,
        channels=2,
        dest=tmp_path / "shot_master.wav",
    )

    master_pcm, out_sr = read_wav_float32(master_path)
    assert out_sr == sr
    assert master_pcm.shape == (expected_grid_samples(124, 24, sr), 2)
    # Leading 0.70s must be pure silence (proving pre-speech prompt reaction beat is respected!)
    leading_samples = int(0.70 * sr)
    assert float(np.abs(master_pcm[:leading_samples]).max()) == 0.0
    # Speech region after 0.80s must carry non-zero energy
    assert float(np.abs(master_pcm[int(0.85 * sr) : int(1.10 * sr)]).max()) > 0.2
