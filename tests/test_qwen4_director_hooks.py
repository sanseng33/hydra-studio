"""Unit tests for Cloud A100 `Qwen4-35B-A3B` Director & Semantic Video QA Hooks."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np

from hydra_drama.config import DirectorVLMConfig, load_config
from hydra_drama.schema.assets import CharacterSpec, LightingRig, SceneSpec
from hydra_drama.schema.episode import DialogueTurn, HydraEpisodeSpec, ResolvedTimeline, ShotSpec
from hydra_drama.vlm.qwen4_director import (
    Qwen4DirectorClient,
    preserve_verbatim_lexical_tokens,
    strip_thinking_and_parse_json,
)


def _sample_spec() -> HydraEpisodeSpec:
    return HydraEpisodeSpec(
        project_id="dream_shatter",
        episode=1,
        title="碎梦重圆 第一集",
        characters={
            "c_linwei": CharacterSpec(
                id="c_linwei",
                display_name="林薇",
                face_hair_anchor="25岁中国年轻女性，清瘦柔和鹅蛋脸",
                upper_garment_anchor="浅灰纯棉针织开衫",
            )
        },
        scenes={
            "sc_icu": SceneSpec(
                id="sc_icu",
                label="重症病房",
                environment_anchor="单人重症监护病房，冷白监护仪旁白色病床",
                lighting_rig=LightingRig(primary_light="冷蓝色夜灯"),
            )
        },
        shots=[
            ShotSpec(
                id="s1-01",
                shot_no=1,
                seed=1001,
                scene_id="sc_icu",
                framing="mcu",
                camera_angle="俯拍四分之三",
                camera_move="固定机位",
                character_ids=["c_linwei"],
                blocking_and_action="林薇双目紧闭深度昏迷躺在白色病枕上",
                dialogue_turns=[
                    DialogueTurn(
                        index=0,
                        speaker_id="c_linwei",
                        delivery="inner_monologue",
                        emotion="悲怆轻喃",
                        text="如果那天没有出门，我们一家人，是不是就不会碎在路上？",
                    )
                ],
                timeline=ResolvedTimeline(
                    raw_required_sec=4.95,
                    target_frames=124,
                    fps=24,
                    grid_duration_sec=round(124 / 24.0, 6),
                    timing_source="measured_t8_takes",
                ),
            )
        ],
    )


def test_strip_thinking_and_lexical_guard() -> None:
    raw = (
        "<think>\nLet me analyze the ICU shot continuity...\n</think>\n"
        "```json\n{\"passed\": false, \"defects\": [\"unconscious actor opened eyes\"]}\n```"
    )
    parsed = strip_thinking_and_parse_json(raw)
    assert parsed["passed"] is False
    assert parsed["defects"] == ["unconscious actor opened eyes"]

    orig = "如果那天没有出门，我们一家人，是不是就不会碎在路上？"
    # Breath ellipsis modification keeps exact lexical characters -> accepted
    valid_paced = "如果那天没有出门，我们一家人……是不是就不会碎在路上？"
    assert preserve_verbatim_lexical_tokens(orig, valid_paced) == valid_paced

    # Hallucinated extra character -> rejected, falls back to verbatim script
    mutated = "如果那一天没有出门，我们一家人，是不是就不会碎在路上？"
    assert preserve_verbatim_lexical_tokens(orig, mutated) == orig


def test_qwen4_subtext_director_and_reasoning_payload() -> None:
    captured_payloads: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        reply = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "<think>Analyzing emotional arc across Episode 1...</think>\n"
                            + json.dumps(
                                {
                                    "directives": [
                                        {
                                            "shot_id": "s1-01",
                                            "turn_index": 0,
                                            "emo_category": "tragic_sob",
                                            "instruct_cn": "劫后余生虚弱颤抖的气声哭腔，句尾压抑哽咽破碎",
                                            "paced_text": "如果那天没有出门，我们一家人……是不是就不会碎在路上？",
                                            "target_cps_min": 3.9,
                                            "target_cps_max": 4.5,
                                            "emo_alpha": 0.91,
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=reply)

    cfg = DirectorVLMConfig(enabled=True, model="Qwen/Qwen4-35B-A3B-FP8")
    client = Qwen4DirectorClient(cfg, transport=httpx.MockTransport(_handler))
    directives = client.direct_episode_dialogue_subtext(_sample_spec())

    assert ("s1-01", 0) in directives
    d = directives[("s1-01", 0)]
    assert "虚弱颤抖" in d.instruct_cn
    assert d.paced_text == "如果那天没有出门，我们一家人……是不是就不会碎在路上？"
    assert d.target_cps_min == 3.9
    assert d.target_cps_max == 4.5
    assert captured_payloads[0]["reasoning_effort"] == "high"


def test_qwen4_tail_pair_and_video_acting_semantic_qa(tmp_path: Path) -> None:
    call_count = 0
    seen_block_types: list[list[str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        content = body["messages"][0]["content"]
        seen_block_types.append([blk["type"] for blk in content])
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "passed": False,
                                        "issues": ["图2尾帧中昏迷角色睁开了眼睛"],
                                        "repair_hint": "keep unconscious patient's eyes strictly shut",
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "passed": False,
                                    "defects": ["画外音独白镜头中昏迷角色张嘴说话并睁眼"],
                                    "prompt_repair_hint": "patient remains strictly unconscious with eyes closed and lips sealed",
                                    "negative_boost_terms": "open eyes, moving mouth, talking patient",
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    spec = _sample_spec()
    shot = spec.shots[0]
    scene = spec.scenes["sc_icu"]
    frames = [np.full((128, 96, 3), i * 20, dtype=np.uint8) for i in range(6)]
    dummy_mp4 = tmp_path / "s1-01.mp4"
    dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    cfg_frames = DirectorVLMConfig(
        enabled=True,
        video_input_mode="timestamped_frames",
        video_qa_sample_frames=4,
    )
    client = Qwen4DirectorClient(cfg_frames, transport=httpx.MockTransport(_handler))

    tail_v = client.audit_opening_and_tail_pair(shot, scene, frames[0], frames[-1])
    assert tail_v.passed is False
    assert "睁开了眼睛" in tail_v.issues[0]
    assert seen_block_types[0] == ["image_url", "image_url", "text"]

    vid_v = client.audit_rendered_clip_acting(dummy_mp4, shot, scene, frames)
    assert vid_v.passed is False
    assert "eyes closed" in vid_v.prompt_repair_hint
    assert "open eyes" in vid_v.negative_boost_terms
    assert seen_block_types[1] == ["image_url", "image_url", "image_url", "image_url", "text"]

    # Also verify native_mp4 mode sends `video_url` block and A100 profile parses cleanly
    cfg_native = DirectorVLMConfig(enabled=True, video_input_mode="native_mp4")
    client_native = Qwen4DirectorClient(cfg_native, transport=httpx.MockTransport(_handler))
    vid_native = client_native.audit_rendered_clip_acting(dummy_mp4, shot, scene, frames)
    assert vid_native.passed is False
    assert seen_block_types[2] == ["video_url", "text"]

    loaded_profile = load_config("configs/profiles/colab_a100_qwen4_director.yaml")
    assert loaded_profile.director_vlm.enabled is True
    assert loaded_profile.director_vlm.model == "Qwen/Qwen4-35B-A3B-FP8"
