"""Audio-First timeline solver & MiniMax H3 17k+5 latent frame grid arithmetic.

Eliminates:
1. Pre-speech timing mismatch (0.0s dry WAV vs 1.5s prompt delay);
2. WAV length vs H3 17k+5 frame grid drift;
3. Single-line TTS slot spillover / overlapping dialogue lines.
"""

from __future__ import annotations

import math
import re

from ..config import TimelineConfig
from ..schema.episode import HydraEpisodeSpec, ResolvedTimeline, ShotSpec

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CLAUSE_PAUSE_RE = re.compile(r"[，、；,;—…]+")
_SENTENCE_PAUSE_RE = re.compile(r"[。！？!?]+")


def snap_h3_frames_cover(
    required_sec: float,
    *,
    fps: int = 24,
    stride: int = 17,
    offset: int = 5,
    min_frames: int = 39,
) -> int:
    """Snap `required_sec` UP to the smallest `stride * k + offset` frame count covering it."""
    if required_sec <= 0:
        raise ValueError(f"required_sec must be positive, got {required_sec}")
    raw_frames = math.ceil(required_sec * float(fps) - 1e-9)
    needed = max(int(min_frames), raw_frames, int(offset))
    k = max(0, math.ceil((needed - offset) / float(stride)))
    return int(stride * k + offset)


def estimate_utterance_sec(text: str, *, cjk_per_sec: float = 4.2, words_per_sec: float = 2.6) -> float:
    """Conservative pre-TTS speech duration estimate (replaced by real T8 durations in Stage 2)."""
    cjk_count = len(_CJK_RE.findall(text))
    word_count = len(_WORD_RE.findall(text))
    clause_pauses = len(_CLAUSE_PAUSE_RE.findall(text)) * 0.14
    end_pauses = max(0, len(_SENTENCE_PAUSE_RE.findall(text)) - 1) * 0.22
    spoken = (cjk_count / cjk_per_sec) + (word_count / words_per_sec) + clause_pauses + end_pauses
    return round(max(0.45, spoken), 3)


def solve_shot_timeline(
    shot: ShotSpec,
    cfg: TimelineConfig,
    *,
    measured_takes: dict[int, float] | None = None,
) -> ShotSpec:
    """Solve turn-by-turn `[start_sec, end_sec]` and snap shot length to H3 `17k+5` grid.

    When `measured_takes` is provided (mapping `turn.index -> actual_desilenced_sec`),
    every turn receives its exact non-overlapping `[start, end]` window and the shot's
    `target_frames` expands automatically so speech is NEVER clipped or squeezed.
    """
    updated = shot.model_copy(deep=True)
    fps = cfg.fps

    if not updated.dialogue_turns:
        raw_sec = max(cfg.min_visual_sec, float(updated.nominal_duration_sec))
        frames = snap_h3_frames_cover(
            raw_sec,
            fps=fps,
            stride=cfg.h3_grid_stride,
            offset=cfg.h3_grid_offset,
            min_frames=cfg.min_frames,
        )
        updated.timeline = ResolvedTimeline(
            fps=fps,
            raw_required_sec=round(raw_sec, 4),
            target_frames=frames,
            grid_duration_sec=round(frames / float(fps), 6),
            timing_source="measured_t8_takes" if measured_takes is not None else "estimated_pre_tts",
        )
        return updated

    cursor = 0.0
    all_measured = True
    for idx, turn in enumerate(updated.dialogue_turns):
        if turn.pre_pause_sec is not None:
            gap = float(turn.pre_pause_sec)
        else:
            gap = cfg.default_pre_roll_sec if idx == 0 else cfg.default_turn_gap_sec

        if measured_takes and turn.index in measured_takes:
            dur = float(measured_takes[turn.index])
            turn.measured_take_sec = round(dur, 4)
        elif turn.measured_take_sec is not None:
            dur = float(turn.measured_take_sec)
        else:
            all_measured = False
            dur = estimate_utterance_sec(turn.text)

        start = round(cursor + gap, 4)
        end = round(start + dur, 4)
        turn.resolved_start_sec = start
        turn.resolved_end_sec = end
        cursor = end

    # On-screen speech needs mouth-settle post-roll; VO needs a minimal tail cushion
    post_roll = (
        cfg.default_post_roll_sec
        if updated.audio_mode in ("onscreen_dialogue", "alternating_dialogue")
        else 0.20
    )
    speech_span = cursor + post_roll
    raw_sec = max(cfg.min_visual_sec, float(updated.nominal_duration_sec), speech_span)
    frames = snap_h3_frames_cover(
        raw_sec,
        fps=fps,
        stride=cfg.h3_grid_stride,
        offset=cfg.h3_grid_offset,
        min_frames=cfg.min_frames,
    )
    updated.timeline = ResolvedTimeline(
        fps=fps,
        raw_required_sec=round(raw_sec, 4),
        target_frames=frames,
        grid_duration_sec=round(frames / float(fps), 6),
        timing_source="measured_t8_takes" if all_measured else "estimated_pre_tts",
    )
    return updated


def solve_episode_timelines(spec: HydraEpisodeSpec, cfg: TimelineConfig) -> HydraEpisodeSpec:
    out = spec.model_copy(deep=True)
    out.shots = [solve_shot_timeline(s, cfg) for s in out.shots]
    return out
