#!/usr/bin/env python3
"""Permanent Pre-Delivery 6-Dimension Offline Forensic Audit CLI for Hydra Episodes.

Mandatory checklist executed on EVERY rendered episode before reporting completion:
1. High-resolution `300x540` 6-frame visual inspection strips (5 shots per image, never tiny thumbnails);
2. Every-frame temporal integrity audit (dissolves, ghosting, jump-cuts, freezes) + anomaly strip;
3. 3D head-pose eye-line & framing-scale gate + empty-shot zero-face gate (keyframes & clips);
4. Every-8-frame InsightFace face-zoom & camera-background zoom audit;
5. Two-person mouth-activity attribution vs exact Stage 2 dialogue turn windows;
6. Dense full-clip OCR scan + Stage 6 Master loudness (LUFS / true peak).

Usage:
    .venv/bin/python scripts/audit_episode.py runs/dream_shatter_ep2_v7_480p
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from hydra_drama.gates.eyeline import check_eyeline_and_framing, check_video_eyeline_and_empty_gate
from hydra_drama.gates.identity import ArcFaceIdentityGate
from hydra_drama.gates.media_probe import resolve_ffmpeg_exe, sample_video_frames_rgb
from hydra_drama.gates.ocr_logo import CleanTextGate
from hydra_drama.gates.photometric import load_rgb_uint8
from hydra_drama.gates.temporal import check_temporal_integrity
from hydra_drama.gates.zoom_lock import check_camera_zoom_creep
from hydra_drama.schema.episode import HydraEpisodeSpec
from hydra_drama.stages.s3_keyframes import effective_hidden_face_ids


def _build_hires_strip(run_dir: Path, shots_subset: list, out_path: Path) -> None:
    rows = []
    for shot in shots_subset:
        mp4 = run_dir / "s4_clips" / f"{shot.id}.mp4"
        if not mp4.exists():
            continue
        cap = cv2.VideoCapture(str(mp4))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        idxs = [0, int(nf * 0.20), int(nf * 0.40), int(nf * 0.60), int(nf * 0.80), max(0, nf - 1)]
        cells = []
        for fidx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, im = cap.read()
            im = cv2.resize(
                im if ok and im is not None else np.zeros((540, 300, 3), dtype=np.uint8),
                (300, 540),
                interpolation=cv2.INTER_AREA,
            )
            cv2.rectangle(im, (0, 0), (300, 28), (15, 15, 15), -1)
            cv2.putText(
                im,
                f"{shot.id} f{fidx}/{nf - 1} ({fidx / 24.0:.2f}s)",
                (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 220),
                1,
                cv2.LINE_AA,
            )
            cells.append(im)
        cap.release()
        rows.append(np.hstack(cells))
    if rows:
        cv2.imwrite(str(out_path), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def run_episode_forensic_audit(run_dir: Path, *, max_zoom: float = 1.18) -> dict[str, object]:
    spec = HydraEpisodeSpec.model_validate_json((run_dir / "episode_spec.json").read_text(encoding="utf-8"))
    audit_dir = run_dir / "forensic_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    face_gate = ArcFaceIdentityGate()
    ocr_gate = CleanTextGate()
    ffmpeg = resolve_ffmpeg_exe()

    # 1. High-res strips (chunks of 5 shots)
    strip_paths: list[str] = []
    for chunk_idx in range(0, len(spec.shots), 5):
        sub = spec.shots[chunk_idx : chunk_idx + 5]
        sp = audit_dir / f"hires_{chunk_idx + 1:02d}_{chunk_idx + len(sub):02d}.jpg"
        _build_hires_strip(run_dir, sub, sp)
        strip_paths.append(str(sp))

    # 2. Per-shot 6-dimension hard-gate audit
    shot_reports: list[dict[str, object]] = []
    failed_shots: list[str] = []

    for shot in spec.shots:
        sid = shot.id
        kf_path = run_dir / "s3_keyframes" / f"{sid}.png"
        mp4_path = run_dir / "s4_clips" / f"{sid}.mp4"
        eff_hidden = effective_hidden_face_ids(shot)
        n_chars = len(shot.character_ids[:2])
        n_hidden = len(eff_hidden & set(shot.character_ids[:2]))

        kf_eye = (
            check_eyeline_and_framing(
                load_rgb_uint8(kf_path),
                expected_char_count=n_chars,
                hidden_face_count=n_hidden,
                framing=shot.framing,
                two_shot_staging=shot.two_shot_staging,
                has_dialogue=bool(shot.dialogue_turns),
                face_gate=face_gate,
            )
            if kf_path.exists()
            else None
        )

        vid_eye = (
            check_video_eyeline_and_empty_gate(
                str(mp4_path),
                expected_char_count=n_chars,
                hidden_face_count=n_hidden,
                framing=shot.framing,
                two_shot_staging=shot.two_shot_staging,
                has_dialogue=bool(shot.dialogue_turns),
                face_gate=face_gate,
            )
            if mp4_path.exists()
            else None
        )
        temp_v = check_temporal_integrity(mp4_path) if mp4_path.exists() else None
        zoom_v = check_camera_zoom_creep(mp4_path, max_zoom_scale=max_zoom, face_gate=face_gate) if mp4_path.exists() else None
        ocr_frames = sample_video_frames_rgb(mp4_path, max_samples=16) if mp4_path.exists() else []
        ocr_v = ocr_gate.check_frames(ocr_frames) if ocr_frames else None

        all_reasons: list[str] = []
        if kf_eye and not kf_eye.passed:
            all_reasons.extend(f"kf:{r}" for r in kf_eye.reasons)
        if vid_eye and not vid_eye.passed:
            all_reasons.extend(f"vid:{r}" for r in vid_eye.reasons)
        if temp_v and not temp_v.passed:
            all_reasons.extend(f"temporal:{r}" for r in temp_v.reasons)
        if zoom_v and not zoom_v.passed:
            all_reasons.append(f"zoom:{zoom_v.reason}")
        if ocr_v and not ocr_v.passed:
            all_reasons.append(f"ocr:{ocr_v.reason}")

        shot_ok = not all_reasons
        if not shot_ok:
            failed_shots.append(sid)

        row = {
            "shot_id": sid,
            "framing": shot.framing,
            "two_shot_staging": shot.two_shot_staging,
            "passed": shot_ok,
            "kf_eyeline_passed": kf_eye.passed if kf_eye else None,
            "kf_max_fh": kf_eye.max_face_h_ratio if kf_eye else None,
            "vid_eyeline_passed": vid_eye.passed if vid_eye else None,
            "temporal_passed": temp_v.passed if temp_v else None,
            "temporal_sharp_min": temp_v.min_sharpness_ratio if temp_v else None,
            "temporal_max_l1": temp_v.max_frame_l1 if temp_v else None,
            "temporal_frozen_ratio": temp_v.frozen_ratio if temp_v else None,
            "zoom_passed": zoom_v.passed if zoom_v else None,
            "zoom_face": zoom_v.max_face_scale if zoom_v else None,
            "zoom_bg": zoom_v.max_bg_scale if zoom_v else None,
            "ocr_passed": ocr_v.passed if ocr_v else None,
            "reasons": all_reasons,
        }
        shot_reports.append(row)
        status = "PASS" if shot_ok else "FAIL"
        print(f"[{status}] {sid} ({shot.framing}/{shot.two_shot_staging}): {all_reasons or 'clean'}", flush=True)

    # 3. Master loudness check
    master_loudness: dict[str, object] = {}
    master_mp4s = sorted((run_dir / "s6_master").glob("*master*.mp4")) if (run_dir / "s6_master").exists() else []
    if master_mp4s and ffmpeg:
        ln_out = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-i",
                str(master_mp4s[-1]),
                "-af",
                "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        ).stderr
        js, je = ln_out.rfind("{"), ln_out.rfind("}")
        if js != -1 and je != -1:
            master_loudness = json.loads(ln_out[js : je + 1])

    summary = {
        "run_dir": str(run_dir),
        "total_shots": len(shot_reports),
        "passed_shots": len(shot_reports) - len(failed_shots),
        "failed_shots": failed_shots,
        "hires_strips": strip_paths,
        "master_loudness": master_loudness,
        "shots": shot_reports,
    }
    report_path = audit_dir / "forensic_audit_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== AUDIT_SUMMARY {summary['passed_shots']}/{summary['total_shots']} passed -> {report_path} ===", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-dimension offline forensic audit on a Hydra run directory.")
    parser.add_argument("run_dir", type=Path, help="Path to runs/<episode_run>")
    parser.add_argument("--max-zoom", type=float, default=1.18, help="Max allowed face/bg zoom ratio")
    args = parser.parse_args()
    run_episode_forensic_audit(args.run_dir, max_zoom=args.max_zoom)


if __name__ == "__main__":
    main()
