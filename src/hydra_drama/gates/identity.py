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
class IdentityVerdict:
    passed: bool
    matched_scores: dict[str, float] = field(default_factory=dict)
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

    def detect_face_bboxes(self, rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Detect face bounding boxes `(x1, y1, x2, y2)` in pixel coordinates using InsightFace."""
        if self._insight_app is None and self._embedder_fn is None:
            self._ensure_embedder()
        if self._insight_app is None:
            return []
        bgr = rgb[..., ::-1].copy()
        faces = self._insight_app.get(bgr)
        return [
            (float(f.bbox[0]), float(f.bbox[1]), float(f.bbox[2]), float(f.bbox[3]))
            for f in faces
            if getattr(f, "bbox", None) is not None
        ]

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
    ) -> IdentityVerdict:
        """Verify every expected visible character's ArcFace similarity across sampled frames."""
        if not expected_centroids:
            return IdentityVerdict(passed=True, backend_used="skipped_no_visible_face")

        embedder = self._ensure_embedder()
        if embedder is None:
            if self.require_backend:
                raise RuntimeError("InsightFace backend required for identity gate, but not installed.")
            return IdentityVerdict(passed=True, backend_used="unavailable")

        best_per_char: dict[str, float] = {cid: -1.0 for cid in expected_centroids}

        for frame in frames_rgb:
            detected = embedder(frame)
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
                best_per_char[cid] = max(best_per_char[cid], round(sim, 4))

        failures = [
            f"{cid}={score:.3f}<{min_similarity}"
            for cid, score in best_per_char.items()
            if score < min_similarity
        ]
        return IdentityVerdict(
            passed=not failures,
            matched_scores=best_per_char,
            backend_used=self._backend_name,
            reason="; ".join(failures),
        )
