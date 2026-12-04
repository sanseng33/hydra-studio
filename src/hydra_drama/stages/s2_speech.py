"""Stage 2 orchestrator: Audio-First T8 synthesis, energy desilence & sample-exact grid WAV assembly."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..comfy.client import ComfyHttpClient
from ..comfy.preflight import PreflightReport
from ..compiler.audio_track import (
    assemble_grid_aligned_wav,
    desilence_audio,
    read_wav_float32,
    write_wav_pcm16,
)
from ..compiler.timeline import solve_shot_timeline
from ..config import HydraConfig
from ..schema.assets import VoiceSpec
from ..schema.episode import HydraEpisodeSpec
from ..schema.manifest import ArtifactRecord, RunManifest, compute_stage_digest, sha256_file
from ..workflows.t8_speech import build_t8_shot_speech_workflow


def _resolve_ffmpeg_bin() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        return None


def _ensure_pcm_wav(src: Path, dest_wav: Path, sample_rate: int = 32000) -> Path:
    if src.suffix.lower() == ".wav":
        if src != dest_wav:
            shutil.copyfile(src, dest_wav)
        return dest_wav

    ffmpeg = _resolve_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError(
            f"Received compressed audio {src.name} from ComfyUI SaveAudio, "
            "but neither system `ffmpeg` nor `imageio-ffmpeg` is installed."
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


def run_stage2_speech(
    spec: HydraEpisodeSpec,
    cfg: HydraConfig,
    preflight: PreflightReport,
    client: ComfyHttpClient,
    run_dir: Path,
    manifest: RunManifest,
) -> HydraEpisodeSpec:
    """Synthesize T8 speech takes, measure real speech durations, and build grid-aligned stereo WAVs."""
    updated = spec.model_copy(deep=True)
    speech_dir = run_dir / "s2_speech"
    takes_dir = speech_dir / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)

    unet_name = (
        preflight.resolved_models.get("h3_unet_base")
        or preflight.resolved_models.get("h3_unet_distilled")
    )
    if not unet_name:
        raise RuntimeError("Stage 2 T8 speech requires an installed MiniMax H3 UNet")
    clip_name = preflight.resolved_models["h3_clip"]
    video_vae = preflight.resolved_models["h3_video_vae"]
    audio_vae = preflight.resolved_models["h3_audio_vae"]

    resolved_shots = []
    for shot in updated.shots:
        if not shot.dialogue_turns:
            resolved_shots.append(solve_shot_timeline(shot, cfg.timeline, measured_takes={}))
            continue

        turns_with_voices: list[tuple] = []
        for turn in shot.dialogue_turns:
            voice = updated.resolve_speaker_voice(turn.speaker_id, turn)
            if voice is None:
                # Fallback deterministic voice description from CharacterSpec so runs never hard-stall
                char = updated.characters.get(turn.speaker_id)
                desc = char.face_hair_anchor if char and char.face_hair_anchor else "清晰自然青年人声"
                voice = VoiceSpec(description=desc, speaker_tag=turn.speaker_id)
            turns_with_voices.append((turn, voice))

        master_wav = speech_dir / f"{shot.id}_grid.wav"
        digest = compute_stage_digest(
            {
                "shot_id": shot.id,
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
                "unet": unet_name,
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

        wf, save_nodes = build_t8_shot_speech_workflow(
            shot_id=shot.id,
            turns_with_voices=turns_with_voices,
            unet_name=unet_name,
            clip_name=clip_name,
            video_vae_name=video_vae,
            audio_vae_name=audio_vae,
            seed=shot.seed,
            steps=cfg.h3.steps_base,
            shift_video=cfg.h3.shift_video,
            shift_audio=cfg.h3.shift_audio,
        )
        pid = client.queue_prompt(wf)
        hist = client.wait_for_history(pid)
        outputs = client.extract_output_files(hist)

        measured: dict[int, float] = {}
        desilenced_paths: dict[int, Path] = {}

        for turn, _ in turns_with_voices:
            expected_node = save_nodes[turn.index]
            remote_audio = next((o for o in outputs if o.node_id == expected_node), None)
            if remote_audio is None:
                raise RuntimeError(
                    f"ComfyUI SaveAudio node {expected_node} produced no file for {shot.id} turn {turn.index}"
                )
            ext = Path(remote_audio.filename).suffix or ".wav"
            raw_dl = takes_dir / f"{shot.id}_t{turn.index}_raw{ext}"
            client.download_output(remote_audio, raw_dl)

            pcm_wav = _ensure_pcm_wav(raw_dl, takes_dir / f"{shot.id}_t{turn.index}_pcm.wav", cfg.timeline.audio_sample_rate)
            audio_arr, sr = read_wav_float32(pcm_wav)
            trimmed_arr, stats = desilence_audio(audio_arr, sr)
            clean_take = write_wav_pcm16(takes_dir / f"{shot.id}_t{turn.index}_clean.wav", trimmed_arr, sr)

            measured[turn.index] = max(0.20, stats.output_sec)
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
                    "target_frames": solved_shot.timeline.target_frames,
                    "grid_duration_sec": solved_shot.timeline.grid_duration_sec,
                    "measured_takes": measured,
                },
            )
        )

    updated.shots = resolved_shots
    if cfg.comfy.free_vram_on_stage_switch:
        client.free_vram()
    return updated
