"""Programmatic ComfyUI workflow builders for Stage 0 scene plates & 6-view character sets.

Synthesizes crisp native-resolution (`768x1344`) clean plates and 6 canonical logo-free character
views (`closeup_front`, `closeup_3q_left`, `closeup_3q_right`, `medium_front`, `full_body`, `back_only`)
using Qwen-Image-Edit-2511 (`ModelSamplingAuraFlow` + `CFGNorm` + `EmptySD3LatentImage`).
"""

from __future__ import annotations

from typing import Any

from ..schema.assets import CharacterSpec, SceneSpec, ViewType

VIEW_COMPOSITION_DIRECTIVES: dict[ViewType, str] = {
    "closeup_front": (
        "竖屏9:16胸肩以上影视剧照特写定妆照，平视机位，人物头部微偏10至15度、视线自然落在镜头光轴侧方画外对手处（严禁死盯镜头），"
        "面部五官清晰锐利，神态松弛自然，露出完整头型与上衣领口肩线，浅灰中性漫反射纯净背景"
    ),
    "closeup_3q_left": (
        "竖屏9:16胸肩以上左侧45度四分之三侧面特写定妆照，平视机位，人物朝画面左前方45度、视线投向左侧画外，"
        "鼻梁下颌与侧脸轮廓清晰一致，露出上衣领口肩线，浅灰中性漫反射纯净背景"
    ),
    "closeup_3q_right": (
        "竖屏9:16胸肩以上右侧45度四分之三侧面特写定妆照，平视机位，人物朝画面右前方45度、视线投向右侧画外，"
        "鼻梁下颌与侧脸轮廓清晰一致，露出上衣领口肩线，浅灰中性漫反射纯净背景"
    ),
    "medium_front": (
        "竖屏9:16腰部以上半身定妆照，平视机位，人物重心自然放松站立，视线微偏离镜头15度（不直视镜头），"
        "五官、发型与上衣版型完整呈现，浅灰中性漫反射纯净背景"
    ),
    "full_body": (
        "竖屏9:16从头顶到鞋底全身定妆照，平视机位，人物姿态松弛自然站立，视线微偏画外，完整呈现头身比例、上装、下装与鞋履，"
        "浅灰中性漫反射纯净背景"
    ),
    "back_only": (
        "竖屏9:16人物正背面半身至全身定妆照，人物背对镜头，面部完全不入画，清晰呈现后脑发型轮廓与上衣后背纯色面料，"
        "浅灰中性漫反射纯净背景"
    ),
}

PLAIN_FABRIC_CLAUSE = (
    "全身衣物均为无字无标纯色净版面料，胸口、袖口、后背没有任何Logo、徽章、字母、印花或刺绣图案，"
    "画面无任何文字、水印或边框。"
)


def build_scene_plate_workflow(
    scene: SceneSpec,
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    width: int = 768,
    height: int = 1344,
    steps: int = 20,
    cfg: float = 2.5,
    seed: int = 1001,
    filename_prefix: str = "hydra/plates/plate",
) -> dict[str, Any]:
    """Build a person-free, text-free 9:16 architectural scene plate workflow."""
    positive_prompt = (
        f"竖屏9:16写实影视空镜场景底板（无人空镜，画面中绝对不出现任何人物、人脸或身体部位）。"
        f"空间环境：{scene.environment_anchor}。"
        f"固定主光与色温基调：{scene.lighting_rig.primary_light}。"
        "真实摄影机镜头景深与材质肌理，画面中无任何招牌汉字、英文、字幕、台标或发光粒子。"
    )
    negative_prompt = (
        "person, human, face, silhouette, crowd, text, Chinese characters, letters, signage, "
        "watermark, logo, subtitle, sparks, lens flare, 人物, 人影, 文字, 招牌字, 水印, 字幕"
    )

    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "3": {"class_type": "CFGNorm", "inputs": {"model": ["2", 0], "strength": 1.0}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": positive_prompt}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": negative_prompt}},
        "8": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["8", 0],
                "denoise": 1.0,
            },
        },
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["5", 0]}},
        "11": {
            "class_type": "SaveImage",
            "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
        },
    }


def build_character_view_workflow(
    character: CharacterSpec,
    view_type: ViewType,
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    base_ref_remote: str | None = None,
    width: int = 768,
    height: int = 1344,
    steps: int = 20,
    cfg: float = 2.5,
    seed: int = 2001,
    filename_prefix: str = "hydra/char_views/view",
) -> dict[str, Any]:
    """Build a native-resolution clean character view workflow (from base image ref or text lock)."""
    directive = VIEW_COMPOSITION_DIRECTIVES[view_type]
    hidden = view_type == "back_only"
    framing_hint = "fs" if view_type in ("full_body", "back_only") else "cu"
    appearance = character.appearance_description(framing_hint, hidden_face=hidden)

    if base_ref_remote:
        prompt = (
            f"严格保持图1人物的面部骨相五官、肤色、年龄感、发型与服装款式配色完全一致。"
            f"生成该角色的{directive}。外貌与服装细节：{appearance}。{PLAIN_FABRIC_CLAUSE}"
        )
    else:
        prompt = f"写实真人影视演员定妆照。{directive}。人物特征：{appearance}。{PLAIN_FABRIC_CLAUSE}"

    negative_prompt = (
        "logo, chest print, brand mark, text, letters, Chinese characters, watermark, anime, "
        "illustration, deformed face, asymmetrical eyes, 胸口印花, 校徽, 字母, 文字, 水印, 动漫脸"
    )

    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "3": {"class_type": "CFGNorm", "inputs": {"model": ["2", 0], "strength": 1.0}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": negative_prompt}},
        "8": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["8", 0],
                "denoise": 1.0,
            },
        },
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["5", 0]}},
        "11": {
            "class_type": "SaveImage",
            "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
        },
    }

    if base_ref_remote:
        graph["12"] = {"class_type": "LoadImage", "inputs": {"image": base_ref_remote}}
        graph["6"] = {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {
                "clip": ["4", 0],
                "vae": ["5", 0],
                "image1": ["12", 0],
                "prompt": prompt,
            },
        }
    else:
        graph["6"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": prompt}}

    return graph
