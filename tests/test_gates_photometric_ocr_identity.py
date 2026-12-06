from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from hydra_drama.compiler.audio_track import write_wav_pcm16
from hydra_drama.gates.identity import ArcFaceIdentityGate, l2_normalize
from hydra_drama.gates.media_probe import check_audio_envelope_sync
from hydra_drama.gates.ocr_logo import CleanTextGate
from hydra_drama.gates.photometric import (
    check_carry_photometric_drift,
    check_video_flash_and_burn,
)


def test_photometric_carry_drift_catches_yellow_burn() -> None:
    # Neutral dim interior anchor (RGB ~ [55, 58, 65])
    anchor = np.full((64, 64, 3), [55, 58, 65], dtype=np.uint8)
    clean_carry = np.full((64, 64, 3), [58, 60, 66], dtype=np.uint8)
    yellow_burned = np.full((64, 64, 3), [95, 88, 35], dtype=np.uint8)

    ok_verdict = check_carry_photometric_drift(clean_carry, anchor)
    assert ok_verdict.passed

    bad_verdict = check_carry_photometric_drift(yellow_burned, anchor)
    assert not bad_verdict.passed
    assert bad_verdict.yellow_b_delta > 6.0


def test_video_flash_gate_catches_single_frame_yellow_lightning_spike() -> None:
    steady_night = [np.full((64, 64, 3), [32, 36, 48], dtype=np.uint8) for _ in range(8)]
    assert check_video_flash_and_burn(steady_night).passed

    flashed = [f.copy() for f in steady_night]
    # Inject a bright yellow electric flash across 10% of frame 4
    flashed[4][:24, :24] = np.array([252, 238, 40], dtype=np.uint8)
    verdict = check_video_flash_and_burn(flashed)
    assert not verdict.passed
    assert verdict.worst_frame_index == 4


def test_clean_text_gate_flags_subtitles_and_ignores_noise() -> None:
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)

    clean_gate = CleanTextGate(detector_fn=lambda _: [("...", 0.91), ("a", 0.90)])
    assert clean_gate.check_frames([dummy]).passed

    dirty_gate = CleanTextGate(detector_fn=lambda _: [("每天只能变帅一次", 0.88)])
    verdict = dirty_gate.check_frames([dummy])
    assert not verdict.passed
    assert "每天只能变帅一次" in verdict.reason


def test_arcface_gate_enforces_distinct_two_person_matching() -> None:
    vec_c1 = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    vec_c2 = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    # Frame only contains c1's face -> must FAIL when both c1 and c2 are expected on screen!
    single_face_gate = ArcFaceIdentityGate(embedder_fn=lambda _: [vec_c1])
    v_fail = single_face_gate.verify_frames(
        [frame],
        {"c1": vec_c1.tolist(), "c2": vec_c2.tolist()},
        min_similarity=0.45,
    )
    assert not v_fail.passed
    assert "c2" in v_fail.reason

    # Frame contains both c1 and c2 -> PASSES!
    dual_face_gate = ArcFaceIdentityGate(embedder_fn=lambda _: [vec_c1, vec_c2])
    v_ok = dual_face_gate.verify_frames(
        [frame],
        {"c1": vec_c1.tolist(), "c2": vec_c2.tolist()},
        min_similarity=0.45,
    )
    assert v_ok.passed
    assert v_ok.matched_scores["c1"] > 0.99
    assert v_ok.matched_scores["c2"] > 0.99


def test_video_flash_gate_catches_studio_background_chroma_cut() -> None:
    # Warm golden room frames (RGB [150, 120, 75]) abruptly cutting to neutral grey backdrop ([128, 128, 130])
    warm_frames = [np.full((64, 64, 3), [150, 120, 75], dtype=np.uint8) for _ in range(5)]
    cut_frames = warm_frames + [np.full((64, 64, 3), [128, 128, 130], dtype=np.uint8) for _ in range(2)]
    verdict = check_video_flash_and_burn(cut_frames)
    assert not verdict.passed
    assert "scene_chroma_cut_jump" in verdict.reason


def test_audio_envelope_sync_catches_unscripted_babble(tmp_path: Path) -> None:
    sr = 32000
    dur = 3.0
    t = np.linspace(0.0, dur, round(sr * dur), endpoint=False)
    # Reference grid WAV: silent 0.0..0.6s, active speech 0.6..1.8s, silent 1.8..3.0s
    ref_pcm = np.zeros((len(t), 2), dtype=np.float32)
    active = (t >= 0.6) & (t < 1.8)
    ref_pcm[active] = (0.35 * np.sin(2 * np.pi * 260.0 * t[active]))[:, None]
    ref_wav = write_wav_pcm16(tmp_path / "ref_grid.wav", ref_pcm, sr)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    good_mp4 = tmp_path / "good.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=24:d={dur}",
            "-i", str(ref_wav),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(good_mp4),
        ],
        check=True,
    )
    assert check_audio_envelope_sync(good_mp4, ref_wav).passed

    # Babbling MP4: speaks continuously across 0.0..3.0s including all silent pauses!
    babble_pcm = (0.35 * np.sin(2 * np.pi * 260.0 * t))[:, None].astype(np.float32)
    babble_wav = write_wav_pcm16(tmp_path / "babble.wav", babble_pcm, sr)
    bad_mp4 = tmp_path / "bad.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=24:d={dur}",
            "-i", str(babble_wav),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(bad_mp4),
        ],
        check=True,
    )
    bad_v = check_audio_envelope_sync(bad_mp4, ref_wav)
    assert not bad_v.passed
