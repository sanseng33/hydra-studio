"""Programmatic ComfyUI workflow builder for Stage 3 9:16 Shot Keyframe Synthesis.

Primary engine: `Qwen-Image-Edit-2511` via `TextEncodeQwenImageEditPlus` + `ModelSamplingAuraFlow(3.1)`
+ `CFGNorm(1.0)` + `EmptySD3LatentImage(768, 1344)` locking strict 9:16 vertical aspect ratio.
Fuses:
  - `image1`: Scene empty plate (`ScenePlate` with canonical room geometry & lighting color temp)
  - `image2`: Character A angle-matched high-res clean reference (optional)
  - `image3`: Character B angle-matched high-res clean reference (optional)
"""

from __future__ import annotations

from typing import Any

from ..schema.assets import CharacterSpec, FramingType, SceneSpec
from ..schema.episode import ShotSpec

FRAMING_CN_LABELS: dict[FramingType, str] = {
    "ecu": "极近面部大特写",
    "cu": "胸肩以上面部特写",
    "mcu": "胸部以上中近景",
    "ms": "腰部以上标准中景",
    "mfs": "膝盖以上中全景",
    "fs": "全身景别",
    "ws": "环境远景",
    "empty": "无人环境空镜或局部物件特写",
}


def compile_keyframe_edit_instruction(
    shot: ShotSpec,
    scene: SceneSpec,
    bound_characters: list[tuple[CharacterSpec, bool]],
) -> str:
    """Compile a clear Chinese multi-image fusion instruction for `TextEncodeQwenImageEditPlus`."""
    framing_desc = FRAMING_CN_LABELS[shot.framing]
    light_clause = scene.lighting_rig.primary_light
    if shot.lighting_override:
        light_clause = f"{light_clause}，{shot.lighting_override}"

    if not bound_characters:
        return (
            f"基于图1的空间环境与光影色温，生成一张竖屏9:16写实影视分镜首帧（{framing_desc}，{shot.camera_angle}）。"
            f"画面内容与静态起始构图：{shot.blocking_and_action}。"
            f"现场光线严格保持：{light_clause}。画面中不出现无关人物、任何文字字幕、水印或金色火花粒子。"
        )

    char_clauses: list[str] = []
    for idx, (char, is_hidden) in enumerate(bound_characters, start=2):
        app = char.appearance_description(shot.framing, hidden_face=is_hidden)
        if is_hidden:
            char_clauses.append(
                f"将图{idx}的角色（{char.display_name}）以背影或遮挡不露正脸姿态自然融入图1场景（{app}）"
            )
        else:
            char_clauses.append(
                f"将图{idx}的角色（{char.display_name}）放入图1场景中，严格保持图{idx}人物的五官骨相、发型与净色服装一致（{app}）"
            )

    mouth_clause = "人物双唇自然闭合或处于开口前的预备神态，表情符合当前戏剧张力"
    eyeline_clause = (
        f"视线与第四面墙规则：{shot.eyeline_target}"
        if shot.eyeline_target
        else (
            "视线与第四面墙规则：角色之间眼神自然交流或落向现场道具，严禁直视摄像机镜头"
            if len(bound_characters) >= 2
            else "视线与第四面墙规则：角色视线自然偏离镜头光轴20至30度投向画外对手或物件，严禁死盯镜头"
        )
    )
    joined_chars = "；".join(char_clauses)
    return (
        f"基于图1的真实房间结构、透视与环境光色温，生成竖屏9:16真人实拍短剧分镜首帧（{framing_desc}，{shot.camera_angle}）。"
        f"{joined_chars}。"
        f"起始姿态与场面调度：{shot.blocking_and_action}。{mouth_clause}。{eyeline_clause}。"
        f"人物皮肤与衣物受光必须完全匹配图1现场光线（{light_clause}），严禁保留灰底影棚生硬抠图边缘，"
        "衣物纯色无任何Logo印字，画面无任何字幕、界面文字或魔法火花光斑。"
    )


def build_qwen2511_keyframe_workflow(
    *,
    shot: ShotSpec,
    scene: SceneSpec,
    plate_remote: str,
    char_refs_remote: list[tuple[CharacterSpec, str, bool]],
    unet_name: str,
    clip_name: str,
    vae_name: str,
    width: int = 768,
    height: int = 1344,
    steps: int = 20,
    cfg: float = 2.5,
    seed: int,
    filename_prefix: str,
) -> dict[str, Any]:
    """Construct ComfyUI API graph for `Qwen-Image-Edit-2511` multi-reference keyframe composition."""
    bound_meta = [(c, hidden) for c, _, hidden in char_refs_remote[:2]]
    prompt = compile_keyframe_edit_instruction(shot, scene, bound_meta)
    negative = shot.compiled_negative_prompt()

    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "3": {"class_type": "CFGNorm", "inputs": {"model": ["2", 0], "strength": 1.0}},
        "4": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
        },
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "10": {"class_type": "LoadImage", "inputs": {"image": plate_remote}},
    }

    encode_inputs: dict[str, Any] = {
        "clip": ["4", 0],
        "vae": ["5", 0],
        "image1": ["10", 0],
        "prompt": prompt,
    }

    for slot_idx, (_, ref_remote, _) in enumerate(char_refs_remote[:2], start=2):
        load_id = f"1{slot_idx - 1}"  # "11" for image2, "12" for image3
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": ref_remote}}
        encode_inputs[f"image{slot_idx}"] = [load_id, 0]

    graph["6"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": encode_inputs}
    graph["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": negative}}
    graph["8"] = {
        "class_type": "EmptySD3LatentImage",
        "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
    }
    graph["9"] = {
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
    }
    graph["13"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["5", 0]}}
    graph["14"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["13", 0], "filename_prefix": filename_prefix},
    }
    return graph
