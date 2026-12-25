#!/usr/bin/env python3
"""Turnkey Runner for `圣诞节的迟来奶茶` (auto-adapts to A100 864x1536 or L4 480x864).

Runs:
1. Stage 2: Assembles calibrated IndexTTS-2 17k+5 grid WAVs from `runs/christmas_milktea_ep1/s2_speech/takes/`;
2. Stage 3: Spatial-anchored keyframes with 3D eyeline + framing + pose-aware ArcFace gates;
3. Stage 4/5: MiniMax-H3 (20-step, NAG=1.5, LoRA=0.72, opening_only + Pass-1 tail fallback, temporal/zoom/eyeline/OCR gates);
4. Stage 6: Cinema NLE Master with Christmas light-comedy BGM, WeChat pop & freeze SFX, and SRT subtitles;
5. Mandatory 6-dimension offline forensic audit (`scripts/audit_episode.py`).

Usage:
    .venv/bin/python scripts/run_christmas_milktea.py <COMFY_URL> [--profile a100|l4]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from hydra_drama.comfy.client import ComfyHttpClient
from hydra_drama.comfy.preflight import inspect_comfy_environment
from hydra_drama.compiler.audio_track import (
    assemble_grid_aligned_wav,
    desilence_audio,
    match_channels,
    read_wav_float32,
    resample_linear,
    write_wav_pcm16,
)
from hydra_drama.compiler.timeline import solve_shot_timeline
from hydra_drama.config import load_config
from hydra_drama.gates.identity import ArcFaceIdentityGate
from hydra_drama.gates.ocr_logo import CleanTextGate
from hydra_drama.schema.episode import HydraEpisodeSpec
from hydra_drama.schema.manifest import (
    ArtifactRecord,
    RunManifest,
    compute_stage_digest,
    sha256_file,
)
from hydra_drama.stages.s3_keyframes import run_stage3_keyframes
from hydra_drama.stages.s4_render import run_stage4_and_5_render
from hydra_drama.stages.s6_master import run_stage6_master


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Christmas Milk Tea light-comedy short drama.")
    parser.add_argument("comfy_url", help="Reachable ComfyUI base URL (e.g. trycloudflare / pinggy)")
    parser.add_argument("--profile", choices=("auto", "a100", "l4"), default="auto")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/christmas_milktea_ep1"))
    args = parser.parse_args()

    cf_url = args.comfy_url.strip()
    run_dir: Path = args.run_dir
    speech_dir = run_dir / "s2_speech"
    takes_dir = speech_dir / "takes"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect A100 (>=32GB) vs L4 (<32GB) from ComfyUI /system_stats
    profile_path = "configs/profiles/colab_l4_v7_480p.yaml"
    if args.profile == "a100":
        profile_path = "configs/profiles/colab_a100_v7_continuity.yaml"
    elif args.profile == "auto":
        probe_cfg = load_config("configs/profiles/colab_l4_v7_480p.yaml", comfy_url=cf_url)
        with ComfyHttpClient(probe_cfg.comfy) as c_probe:
            stats = c_probe.get_system_stats()
            devs = stats.get("devices") or []
            vram_gb = max((float(d.get("vram_total", 0)) / (1024**3) for d in devs), default=0.0)
            if vram_gb >= 32.0:
                profile_path = "configs/profiles/colab_a100_v7_continuity.yaml"
            print(f"[AUTO-GPU] Detected VRAM={vram_gb:.1f}GB -> profile={profile_path}", flush=True)

    cfg = load_config(profile_path, comfy_url=cf_url)
    cfg.master.bgm_backend = "soundbank_only"

    spec_src = Path("projects/christmas_milktea/ep1_christmas_milktea.json")
    spec_dst = run_dir / "episode_spec.json"
    spec = HydraEpisodeSpec.model_validate_json(
        (spec_dst if spec_dst.exists() else spec_src).read_text(encoding="utf-8")
    )
    manifest_path = run_dir / "run_manifest.json"
    manifest = (
        RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else RunManifest(project_id=spec.project_id, episode=spec.episode)
    )

    print("=== Stage 2: Building calibrated IndexTTS-2 17k+5 grid WAVs ===", flush=True)
    resolved_shots = []
    for shot in spec.shots:
        if not shot.dialogue_turns:
            solved = solve_shot_timeline(shot, cfg.timeline, measured_takes={})
            resolved_shots.append(solved)
            print(f"  [S2] {shot.id}: silent -> {solved.timeline.target_frames}f ({solved.timeline.grid_duration_sec:.2f}s)", flush=True)
            continue

        measured: dict[int, float] = {}
        clean_paths: dict[int, Path] = {}
        raw_shas: dict[int, str] = {}
        for turn in shot.dialogue_turns:
            raw_wav = takes_dir / f"{shot.id}_t{turn.index}_indextts2_raw.wav"
            if not raw_wav.exists():
                raise FileNotFoundError(f"Missing calibrated IndexTTS-2 take: {raw_wav}")
            raw_shas[turn.index] = sha256_file(raw_wav)
            arr, sr = read_wav_float32(raw_wav)
            arr = match_channels(resample_linear(arr, sr, cfg.timeline.audio_sample_rate), 2)
            trimmed, stats = desilence_audio(arr, cfg.timeline.audio_sample_rate)
            clean_wav = write_wav_pcm16(
                takes_dir / f"{shot.id}_t{turn.index}_clean.wav",
                match_channels(trimmed, 2),
                cfg.timeline.audio_sample_rate,
            )
            measured[turn.index] = max(0.25, stats.output_sec)
            clean_paths[turn.index] = clean_wav

        solved = solve_shot_timeline(shot, cfg.timeline, measured_takes=measured)
        assert solved.timeline is not None
        placements = []
        for turn in solved.dialogue_turns:
            turn.take_wav_path = str(clean_paths[turn.index])
            placements.append((clean_paths[turn.index], turn.resolved_start_sec or 0.0))

        grid_wav = speech_dir / f"{shot.id}_grid.wav"
        assemble_grid_aligned_wav(
            placements,
            target_frames=solved.timeline.target_frames,
            fps=solved.timeline.fps,
            sample_rate=cfg.timeline.audio_sample_rate,
            channels=cfg.timeline.audio_channels,
            dest=grid_wav,
        )
        solved.timeline.master_shot_wav_path = str(grid_wav)
        resolved_shots.append(solved)
        manifest.upsert(
            ArtifactRecord(
                stage="s2_speech",
                item_id=shot.id,
                input_digest=compute_stage_digest({"shot": shot.id, "raw_shas": raw_shas}),
                status="ok",
                artifact_path=str(grid_wav),
                artifact_sha256=sha256_file(grid_wav),
                metrics={
                    "tts_backend": "indextts2_calibrated",
                    "measured_takes": {k: round(v, 3) for k, v in measured.items()},
                    "target_frames": solved.timeline.target_frames,
                    "grid_duration_sec": solved.timeline.grid_duration_sec,
                },
            )
        )
        print(f"  [S2] {shot.id}: {measured} -> {solved.timeline.target_frames}f ({solved.timeline.grid_duration_sec:.2f}s)", flush=True)

    spec.shots = resolved_shots
    spec_dst.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    manifest.save(manifest_path)

    t0 = time.time()
    with ComfyHttpClient(cfg.comfy) as client:
        preflight = inspect_comfy_environment(
            comfy_url=cf_url,
            system_stats=client.get_system_stats(),
            object_info=client.get_object_info(),
            h3_cfg=cfg.h3,
            keyframe_cfg=cfg.keyframe,
        )
        assert preflight.h3_plan is not None, f"Preflight failed: {preflight}"
        print(f"=== Preflight OK: {preflight.h3_plan.unet_name} ({preflight.h3_plan.steps} steps) ===", flush=True)

        text_gate = CleanTextGate(min_confidence=cfg.qa.ocr_min_confidence)
        face_gate = ArcFaceIdentityGate()

        print("=== Stage 3: Synthesizing 9 spatial-anchored keyframes ===", flush=True)
        spec, keyframes_by_shot = run_stage3_keyframes(
            spec,
            cfg,
            preflight,
            client,
            run_dir,
            manifest,
            ocr_gate=text_gate,
            id_gate=face_gate,
        )
        spec_dst.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        manifest.save(manifest_path)
        print(f"=== Stage 3 complete in {time.time() - t0:.1f}s ===", flush=True)

        t4 = time.time()
        print("=== Stage 4/5: Rendering 9 shots with full v8 hard gates ===", flush=True)
        rendered = run_stage4_and_5_render(
            spec,
            cfg,
            preflight,
            client,
            run_dir,
            manifest,
            keyframes_by_shot,
            ocr_gate=text_gate,
            id_gate=face_gate,
        )
        manifest.save(manifest_path)
        print(f"=== Stage 4/5 complete in {(time.time() - t4) / 60:.1f} min ===", flush=True)

        res = run_stage6_master(
            spec,
            cfg,
            rendered,
            run_dir,
            manifest,
            output_mp4_name="christmas_milktea_ep1_master.mp4",
        )
        manifest.save(manifest_path)
        print(
            f"=== Stage 6 Mastered: {res.master_mp4_path} ({res.total_duration_sec:.2f}s, {res.total_frames}f) ===",
            flush=True,
        )

    subprocess.run([sys.executable, "scripts/audit_episode.py", str(run_dir)], check=True)
    print(f"=== CHRISTMAS_MILKTEA_DONE TOTAL_MIN={(time.time() - t0) / 60:.1f} ===", flush=True)


if __name__ == "__main__":
    main()
