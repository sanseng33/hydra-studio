"""Programmatic ComfyUI workflow builders for Hydra."""

from .asset_bootstrap import build_character_view_workflow, build_scene_plate_workflow
from .h3_omniref import build_h3_omniref_workflow
from .keyframe_qwen2511 import build_qwen2511_keyframe_workflow, compile_keyframe_edit_instruction
from .t8_speech import build_t8_shot_speech_workflow

__all__ = [
    "build_character_view_workflow",
    "build_h3_omniref_workflow",
    "build_qwen2511_keyframe_workflow",
    "build_scene_plate_workflow",
    "build_t8_shot_speech_workflow",
    "compile_keyframe_edit_instruction",
]
