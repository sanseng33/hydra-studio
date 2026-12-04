"""Hydra compilers: LLM script compiler, timeline solver, H3 prompt compiler & WAV grid assembler."""

from .audio_track import (
    DesilenceStats,
    assemble_grid_aligned_wav,
    desilence_audio,
    expected_grid_samples,
    read_wav_float32,
    write_wav_pcm16,
)
from .continuity import plan_episode_continuity
from .h3_prompt import CompiledH3Prompt, compile_h3_omniref_prompt
from .script_llm import compile_script_to_episode_spec, split_overlong_dialogue_shots
from .timeline import (
    estimate_utterance_sec,
    snap_h3_frames_cover,
    solve_episode_timelines,
    solve_shot_timeline,
)

__all__ = [
    "CompiledH3Prompt",
    "DesilenceStats",
    "assemble_grid_aligned_wav",
    "compile_h3_omniref_prompt",
    "compile_script_to_episode_spec",
    "desilence_audio",
    "estimate_utterance_sec",
    "expected_grid_samples",
    "plan_episode_continuity",
    "read_wav_float32",
    "snap_h3_frames_cover",
    "solve_episode_timelines",
    "solve_shot_timeline",
    "split_overlong_dialogue_shots",
    "write_wav_pcm16",
]
