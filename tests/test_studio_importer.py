from __future__ import annotations

from hydra_drama.config import HydraConfig
from hydra_drama.importers.studio_v1 import import_studio_pack


def test_studio_importer_sanitizes_legacy_defects_and_bounds_carry() -> None:
    legacy_pack = {
        "schema": "short-drama-studio/video-pipeline@1",
        "project": {"id": "p_demo", "title": "每天只能变帅一次"},
        "characters": [
            {
                "id": "c1",
                "name": "白朴（变帅前）",
                "baseName": "白朴",
                "visualLock": "17岁少年，身高175cm，圆脸软下巴，塌鼻梁，单眼皮小眼睛，平头略炸毛",
                "costume": "宽松的浅灰色连帽卫衣，外罩深蓝色校服外套，黑色束脚运动裤，白色旧球鞋",
                "voice": "t8_young_male_01",
            },
            {
                "id": "c2",
                "name": "白朴（变帅后）",
                "baseName": "白朴",
                "visualLock": "脸型收窄，下颌线清晰，双眼皮，黑色短碎发",
                "costume": "干净挺括的白衬衫，黑色直筒长裤",
            },
            {
                "id": "c4",
                "name": "系统",
                "role": "只存在于脑内",
                "visualLock": "无实体，半透明蓝色全息面板悬浮视野下缘，人脸不可见",
                "costume": "无实体服装",
            },
        ],
        "shots": [
            {
                "episode": 1,
                "shotNo": 1,
                "id": "s1-1",
                "characterIds": ["c1", "c4"],
                "sceneId": "room_night",
                "prompt": "蓝光映在角色脸上，神情专注，深夜房间，白朴（变帅前）（梦中）抬头看前方，自然柔和的现场光，不出现文字、界面、水印。",
                "action": "白朴（变帅前）（梦中）猛然抬头看向前方【重点】",
                "size": "近景",
                "camera": "固定机位仰拍",
                "durationSec": 3.0,
                "dialogue": "“这是什么东西？”",
                "speaker": "c1",
                "negativePrompt": "extra custom artifact ban",
            },
            {
                "episode": 1,
                "shotNo": 2,
                "id": "s1-2",
                "characterIds": [],
                "sceneId": "window_ext",
                "prompt": "蓝光映在角色脸上，神情专注，老旧居民楼窗玻璃特写，一颗石子砸上去炸出裂纹；不出现文字、界面、人物。",
                "action": "石子砸在窗玻璃上炸出裂纹。",
                "size": "特写",
                "durationSec": 2.0,
                "dialogue": "第十年了。",
                "speaker": "c2",
                "voiceOnly": ["c2"],
                "overlayText": ["第一年"],
            },
            # 4-part split to verify max_carry_hops = 2 cap
            *[
                {
                    "episode": 1,
                    "shotNo": 3,
                    "id": f"s1-3-{part}",
                    "characterIds": ["c1"],
                    "sceneId": "room_night",
                    "prompt": "深夜房间，白朴坐在床边沉默。",
                    "action": "白朴坐在床边低头沉默",
                    "size": "中景",
                    "durationSec": 2.5,
                    "segment": {"index": idx, "total": 4, "parentId": "s1-3"},
                }
                for idx, part in enumerate(["a", "b", "c", "d"])
            ],
        ],
    }

    spec = import_studio_pack(legacy_pack, HydraConfig(), episode=1)

    # 1. Meta-parentheticals stripped; full facial & upper garment locks retained; voice inherited via character_key
    c1 = spec.characters["c1"]
    assert c1.display_name == "白朴"
    assert "单眼皮小眼睛" in c1.face_hair_anchor
    assert "平头略炸毛" in c1.face_hair_anchor  # Not truncated at 3 tokens!
    assert "深蓝色校服外套" in c1.upper_garment_anchor
    assert "黑色束脚运动裤" in c1.lower_garment_anchor
    assert "深蓝色校服外套" in c1.appearance_description("mcu")  # Upper garment kept in MCU!
    assert spec.resolve_speaker_voice("c2") is not None  # Inherited from c1 via character_key="白朴"

    # 2. Non-human `c4` excluded from Shot 1's human character_ids
    s1 = spec.shots[0]
    assert s1.character_ids == ["c1"]
    assert "（变帅前）" not in s1.blocking_and_action
    assert "（梦中）" not in s1.blocking_and_action
    assert "【" not in s1.blocking_and_action
    assert s1.dialogue_turns[0].text == "这是什么东西？"  # Quotes stripped!
    assert s1.audio_mode == "onscreen_dialogue"
    assert "extra custom artifact ban" in s1.compiled_negative_prompt()

    # 3. Empty window shot stripped contradictory face-blue-light cue and routed voiceOnly to offscreen_vo
    s2 = spec.shots[1]
    assert s2.character_ids == []
    assert s2.lighting_override == ""
    assert s2.audio_mode == "offscreen_vo"
    assert s2.subtitle_overlays == ["第一年"]

    # 4. Bounded carry capped strictly at max_carry_hops = 2 (fresh -> carry -> carry -> fresh!)
    modes = [s.continuity_mode for s in spec.shots[2:6]]
    assert modes == ["fresh_anchor", "bounded_carry", "bounded_carry", "fresh_anchor"]
