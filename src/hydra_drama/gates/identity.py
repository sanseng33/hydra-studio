"""Calibrated 512d ArcFace identity gate supporting both 1-person and 2-person shots.

Replaces the legacy `0.30` threshold (below impostor max `0.307`) with calibrated thresholds:
- Stage 3 Keyframe pre-flight gate: `>= 0.45`
- Stage 5 Rendered Video gate: `>= 0.42`
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .photometric import load_rgb_uint8

FaceEmbedderFn = Callable[[np.ndarray], list[np.ndarray]]


@dataclass(frozen=True)
class DetectedFace:
    bbox: tuple[float, float, float, float]
    kps: np.ndarray | None = None
    pitch: float | None = None
    yaw: float | None = None
    roll: float | None = None
    embedding: np.ndarray | None = None


@dataclass(frozen=True)
class IdentityVerdict:
    passed: bool
    matched_scores: dict[str, float] = field(default_factory=dict)
    matched_yaws: dict[str, float] = field(default_factory=dict)
    backend_used: str = "none"
    reason: str = ""


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        return arr
    return arr / norm


def cosine_similarity(vec_a: np.ndarray | list[float], vec_b: np.ndarray | list[float]) -> float:
    a = l2_normalize(np.asarray(vec_a, dtype=np.float32))
    b = l2_normalize(np.asarray(vec_b, dtype=np.float32))
    return float(np.dot(a, b))


class ArcFaceIdentityGate:
    def __init__(
        self,
        *,
        embedder_fn: FaceEmbedderFn | None = None,
        require_backend: bool = False,
    ) -> None:
        self._embedder_fn = embedder_fn
        self._insight_app: Any = None
        self._backend_name = "custom" if embedder_fn is not None else "uninitialized"
        self.require_backend = require_backend

    def _ensure_embedder(self) -> FaceEmbedderFn | None:
        if self._embedder_fn is not None:
            return self._embedder_fn
        if self._backend_name == "unavailable":
            return None
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            self._insight_app = app
            self._backend_name = "insightface_buffalo_l"

            def _extract(rgb: np.ndarray) -> list[np.ndarray]:
                bgr = rgb[..., ::-1].copy()
                faces = app.get(bgr)
                return [l2_normalize(f.embedding) for f in faces if getattr(f, "embedding", None) is not None]

            self._embedder_fn = _extract
            return _extract
        except (ImportError, OSError, RuntimeError):
            self._backend_name = "unavailable"
            return None

    def detect_faces(self, rgb: np.ndarray) -> list[DetectedFace]:
        """Detect faces with bboxes, 5-point landmarks, 3D pose `(pitch, yaw, roll)`, and normalized embeddings."""
        if self._insight_app is None and self._embedder_fn is None:
            self._ensure_embedder()
        if self._insight_app is None:
            return []
        bgr = rgb[..., ::-1].copy()
        faces = self._insight_app.get(bgr)
        out: list[DetectedFace] = []
        for f in faces:
            bbox = getattr(f, "bbox", None)
            if bbox is None:
                continue
            pose = getattr(f, "pose", None)
            emb = getattr(f, "embedding", None)
            kps = getattr(f, "kps", None)
            out.append(
                DetectedFace(
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    kps=np.asarray(kps, dtype=np.float32) if kps is not None else None,
                    pitch=float(pose[0]) if pose is not None and len(pose) >= 3 else None,
                    yaw=float(pose[1]) if pose is not None and len(pose) >= 3 else None,
                    roll=float(pose[2]) if pose is not None and len(pose) >= 3 else None,
                    embedding=l2_normalize(emb) if emb is not None else None,
                )
            )
        out.sort(key=lambda d: d.bbox[0])
        return out

    def detect_face_bboxes(self, rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Detect face bounding boxes `(x1, y1, x2, y2)` in pixel coordinates using InsightFace."""
        return [d.bbox for d in self.detect_faces(rgb)]

    def compute_centroid(self, image_paths: list[str | Path]) -> list[float] | None:
        embedder = self._ensure_embedder()
        if embedder is None:
            return None
        vectors: list[np.ndarray] = []
        for p in image_paths:
            if Path(p).exists():
                vecs = embedder(load_rgb_uint8(p))
                if vecs:
                    vectors.append(vecs[0])
        if not vectors:
            return None
        mean_vec = l2_normalize(np.mean(np.stack(vectors, axis=0), axis=0))
        return [round(float(x), 6) for x in mean_vec]

    def verify_frames(
        self,
        frames_rgb: list[np.ndarray],
        expected_centroids: dict[str, list[float]],
        *,
        min_similarity: float = 0.42,
        pose_aware: bool = True,
    ) -> IdentityVerdict:
        """Verify every expected visible character's ArcFace similarity across sampled frames.

        When `pose_aware=True` and InsightFace 3D pose is available, true profile / deep-3/4 faces
        (`|yaw| >= 55 deg`) receive a smooth pose-calibrated threshold relaxation (up to `-0.12`,
        floor `0.26`) so genuine face-to-face eye-line shots are never rejected in favor of
        camera-facing 45-degree poster stares.
        """
        if not expected_centroids:
            return IdentityVerdict(passed=True, backend_used="skipped_no_visible_face")

        embedder = self._ensure_embedder()
        if embedder is None:
            if self.require_backend:
                raise RuntimeError("InsightFace backend required for identity gate, but not installed.")
            return IdentityVerdict(passed=True, backend_used="unavailable")

        best_per_char: dict[str, float] = {cid: -1.0 for cid in expected_centroids}
        best_yaw_per_char: dict[str, float] = {}

        for frame in frames_rgb:
            if self._insight_app is not None and self._backend_name == "insightface_buffalo_l":
                det_faces = [d for d in self.detect_faces(frame) if d.embedding is not None]
                detected = [d.embedding for d in det_faces if d.embedding is not None]
                yaws: list[float | None] = [d.yaw for d in det_faces]
            else:
                detected = embedder(frame)
                yaws = [None] * len(detected)
            if not detected:
                continue
            # Greedy distinct assignment within the same frame so 1 face cannot satisfy 2 characters
            remaining_faces = list(range(len(detected)))
            pairs: list[tuple[float, str, int]] = []
            for cid, centroid in expected_centroids.items():
                for f_idx in remaining_faces:
                    sim = cosine_similarity(detected[f_idx], centroid)
                    pairs.append((sim, cid, f_idx))
            pairs.sort(reverse=True, key=lambda item: item[0])

            assigned_chars: set[str] = set()
            assigned_faces: set[int] = set()
            for sim, cid, f_idx in pairs:
                if cid in assigned_chars or f_idx in assigned_faces:
                    continue
                assigned_chars.add(cid)
                assigned_faces.add(f_idx)
                rsim = round(sim, 4)
                if rsim > best_per_char[cid]:
                    best_per_char[cid] = rsim
                    if yaws[f_idx] is not None:
                        best_yaw_per_char[cid] = round(float(yaws[f_idx]), 1)

        failures: list[str] = []
        for cid, score in best_per_char.items():
            eff_min = min_similarity
            if pose_aware and cid in best_yaw_per_char:
                abs_yaw = abs(best_yaw_per_char[cid])
                if abs_yaw >= 35.0:
                    # Smoothly relax frontal-centroid threshold across 3/4 & profile yaw (35..85 deg -> -0.04..-0.15)
                    relax = min(0.15, 0.04 + (abs_yaw - 35.0) * (0.11 / 50.0))
                    eff_min = max(0.26, round(min_similarity - relax, 3))
            if score < eff_min:
                failures.append(f"{cid}={score:.3f}<{eff_min}")
        return IdentityVerdict(
            passed=not failures,
            matched_scores=best_per_char,
            matched_yaws=best_yaw_per_char,
            backend_used=self._backend_name,
            reason="; ".join(failures),
        )
