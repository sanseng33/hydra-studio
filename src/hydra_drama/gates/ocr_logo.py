"""Local OCR gate catching burned-in subtitles, UI panels, watermarks, and garment text."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .photometric import load_rgb_uint8

_READABLE_GLYPH_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")

OcrDetectorFn = Callable[[np.ndarray], list[tuple[str, float]]]


@dataclass(frozen=True)
class OcrGateVerdict:
    passed: bool
    hits: list[tuple[str, float]] = field(default_factory=list)
    backend_used: str = "none"
    reason: str = ""


class CleanTextGate:
    """Evaluates frames or still images for unwanted rendered text/subtitles."""

    def __init__(
        self,
        *,
        min_confidence: float = 0.55,
        min_glyph_chars: int = 2,
        detector_fn: OcrDetectorFn | None = None,
        require_backend: bool = False,
    ) -> None:
        self.min_confidence = min_confidence
        self.min_glyph_chars = min_glyph_chars
        self._detector_fn = detector_fn
        self._backend_name = "custom" if detector_fn is not None else "uninitialized"
        self.require_backend = require_backend
        self._rapid_ocr: object | None = None

    def _ensure_backend(self) -> OcrDetectorFn | None:
        if self._detector_fn is not None:
            return self._detector_fn
        if self._backend_name == "unavailable":
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR

            engine = RapidOCR()
            self._rapid_ocr = engine
            self._backend_name = "rapidocr_onnxruntime"

            def _run(rgb: np.ndarray) -> list[tuple[str, float]]:
                result, _ = engine(rgb)
                if not result:
                    return []
                out: list[tuple[str, float]] = []
                for row in result:
                    if len(row) >= 3:
                        out.append((str(row[1]), float(row[2])))
                return out

            self._detector_fn = _run
            return _run
        except (ImportError, OSError, RuntimeError):
            self._backend_name = "unavailable"
            return None

    def check_frames(self, frames_rgb: list[np.ndarray]) -> OcrGateVerdict:
        detector = self._ensure_backend()
        if detector is None:
            if self.require_backend:
                raise RuntimeError(
                    "OCR backend required (`rapidocr-onnxruntime`), but not installed in environment."
                )
            return OcrGateVerdict(passed=True, backend_used="unavailable")

        flagged: list[tuple[str, float]] = []
        for frame in frames_rgb:
            for text, conf in detector(frame):
                glyphs = _READABLE_GLYPH_RE.findall(text)
                if conf >= self.min_confidence and len(glyphs) >= self.min_glyph_chars:
                    flagged.append((text, round(conf, 3)))

        if flagged:
            preview = ", ".join(f"{t!r}({c:.2f})" for t, c in flagged[:4])
            return OcrGateVerdict(
                passed=False,
                hits=flagged,
                backend_used=self._backend_name,
                reason=f"Detected unwanted rendered text: {preview}",
            )
        return OcrGateVerdict(passed=True, backend_used=self._backend_name)

    def check_image_file(self, path: str | Path) -> OcrGateVerdict:
        return self.check_frames([load_rgb_uint8(path)])
