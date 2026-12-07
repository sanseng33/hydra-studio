from __future__ import annotations

from hydra_drama.comfy.preflight import ResolvedH3SamplingPlan
from hydra_drama.compiler.h3_prompt import compile_h3_omniref_prompt
from hydra_drama.compiler.timeline import solve_shot_timeline
from hydra_drama.config import H3EngineConfig, LatentUpscaleConfig, RealismLoraSpec, TimelineConfig
from hydra_drama.schema.assets import CharacterSpec, LightingRig, SceneSpec, VoiceSpec
from hydra_drama.schema.episode import DialogueTurn, ShotSpec
from hydra_drama.stages.s2_speech import (
    _select_edge_neural_voice,
    resolve_dramatic_prosody,
    split_dramatic_clauses,
)
from hydra_drama.workflows.h3_image_assets import (
    build_h3_image_character_view_workflow,
    build_h3_image_keyframe_workflow,
    build_h3_image_scene_plate_workflow,
)
from hydra_drama.workflows.h3_omniref import build_h3_omniref_workflow
from hydra_drama.workflows.keyframe_qwen2511 import build_qwen2511_keyframe_workflow


def _sample_scene_and_cast() -> tuple[SceneSpec, CharacterSpec, CharacterSpec]:
    scene = SceneSpec(
        id="sc_night",
        label="老楼卧室夜",
        environment_anchor="老旧居民楼狭窄卧室，木桌与旧窗台",
        lighting_rig=LightingRig(time_of_day="night", primary_light="昏黄台灯侧光与窗外冷蓝夜色"),
    )
    c1 = CharacterSpec(
        id="c1",
        display_name="白朴",
        face_hair_anchor="17岁少年，圆脸单眼皮，平头略炸毛",
        upper_garment_anchor="纯色浅灰连帽卫衣",
        lower_garment_anchor="黑色运动裤",
    )
    c2 = CharacterSpec(
        id="c2",
        display_name="吴耐",
        face_hair_anchor="18岁少年，瘦高剑眉星目，黑碎发",
        upper_garment_anchor="深蓝纯色夹克",
        lower_garment_anchor="灰色帆布鞋",
    )
    return scene, c1, c2


def test_qwen2511_keyframe_workflow_wires_three_images_and_locks_9_16() -> None:
    scene, c1, c2 = _sample_scene_and_cast()
    shot = ShotSpec(
        id="s1-5",
        shot_no=5,
        scene_id="sc_night",
        framing="ms",
        character_ids=["c1", "c2"],
        blocking_and_action="两人隔着书桌对视",
        seed=101,
    )
    wf = build_qwen2511_keyframe_workflow(
        shot=shot,
        scene=scene,
        plate_remote="hydra_plates/sc_night.png",
        char_refs_remote=[(c1, "hydra_views/c1.png", False), (c2, "hydra_views/c2.png", False)],
        unet_name="qwen_image_edit_2511_bf16.safetensors",
        clip_name="qwen_2.5_vl_7b_bf16.safetensors",
        vae_name="qwen_image_vae.safetensors",
        width=768,
        height=1344,
        seed=101,
        filename_prefix="hydra/kf/s1-5",
    )
    assert wf["2"]["class_type"] == "ModelSamplingAuraFlow"
    assert wf["3"]["class_type"] == "CFGNorm"
    assert wf["8"]["inputs"] == {"width": 768, "height": 1344, "batch_size": 1}
    enc_in = wf["6"]["inputs"]
    assert enc_in["image1"] == ["10", 0]
    assert enc_in["image2"] == ["11", 0]
    assert enc_in["image3"] == ["12", 0]


def test_h3_prompt_and_graph_across_dialogue_and_offscreen_vo() -> None:
    scene, c1, c2 = _sample_scene_and_cast()
    tcfg = TimelineConfig()
    plan = ResolvedH3SamplingPlan(
        mode="distilled_omniref_8step",
        unet_name="fasth3_omniref_r2v_bf16.safetensors",
        steps=8,
        shift_video=12.0,
        shift_audio=3.0,
        nag_backend="core_nag_patcher",
    )

    # Case A: Two-person alternating dialogue in pure Keyframe I2VA mode (no <Picture 2/3> mugshot magnet!)
    dlg_shot = solve_shot_timeline(
        ShotSpec(
            id="s1-6",
            shot_no=6,
            scene_id="sc_night",
            framing="mcu",
            character_ids=["c1", "c2"],
            blocking_and_action="白朴握紧手机看向吴耐，吴耐抬手抛过钥匙",
            eyeline_target="两人目光始终落在对方眉眼与手中钥匙上",
            seed=202,
            dialogue_turns=[
                DialogueTurn(
                    index=0,
                    speaker_id="c1",
                    text="是你扔的？",
                    concurrent_action="低头看了一眼手机屏幕随即抬眼紧盯吴耐眼睛",
                    listener_reaction="吴耐微微挑眉迎上白朴目光，手指轻转钥匙",
                    pre_pause_sec=0.5,
                ),
                DialogueTurn(
                    index=1,
                    speaker_id="c2",
                    text="接着。",
                    concurrent_action="手腕轻抬把钥匙递到白朴面前，下巴微扬示意",
                    listener_reaction="白朴视线顺着钥匙移动，抬手准备接住",
                    pre_pause_sec=0.25,
                ),
            ],
        ),
        tcfg,
        measured_takes={0: 1.1, 1: 0.8},
    )
    comp_dlg = compile_h3_omniref_prompt(dlg_shot, scene, [c1, c2])
    assert comp_dlg.attach_ref_audio is True
    assert "<Picture 1>" in comp_dlg.positive_prompt
    assert "<Subject 1>（白朴，the actor already shown in <Picture 1>）" in comp_dlg.positive_prompt
    assert "<Subject 2>（吴耐，the actor already shown in <Picture 1>）" in comp_dlg.positive_prompt
    assert "<Picture 2>" not in comp_dlg.positive_prompt
    assert "<Picture 3>" not in comp_dlg.positive_prompt
    assert "<Audio 1>: fully_copy" in comp_dlg.positive_prompt
    assert "边做动作边自然说出对白 <d>[Chinese] 是你扔的？</d>" in comp_dlg.positive_prompt
    assert "边做动作边自然说出对白 <d>[Chinese] 接着。</d>" in comp_dlg.positive_prompt
    assert "紧盯吴耐眼睛" in comp_dlg.positive_prompt
    assert "严守第四面墙" in comp_dlg.positive_prompt
    assert "looking directly at camera" in comp_dlg.negative_prompt
    assert "首帧" not in comp_dlg.positive_prompt
    assert "一镜到底" not in comp_dlg.positive_prompt

    # Also verify off-screen entry mode (`ref_card_char_ids={"c1", "c2"}`) binds <Picture 2> and <Picture 3>
    comp_multi_ref = compile_h3_omniref_prompt(
        dlg_shot, scene, [c1, c2], ref_card_char_ids={"c1", "c2"}
    )
    assert "<Picture 2>" in comp_multi_ref.positive_prompt
    assert "<Picture 3>" in comp_multi_ref.positive_prompt

    wf_dlg = build_h3_omniref_workflow(
        h3_plan=plan,
        h3_cfg=H3EngineConfig(),
        clip_name="qwen3vl.safetensors",
        video_vae_name="vvae.safetensors",
        audio_vae_name="avae.safetensors",
        positive_prompt=comp_dlg.positive_prompt,
        negative_prompt=comp_dlg.negative_prompt,
        keyframe_remote="kf/s1-6.png",
        character_remotes=["id/c1_cu.png", "id/c2_cu.png"],
        ref_audio_remote="audio/s1-6.wav",
        width=768,
        height=1344,
        target_frames=dlg_shot.timeline.target_frames,  # type: ignore[union-attr]
        fps=24,
        seed=202,
        filename_prefix="hydra/clips/s1-6",
    )
    # Verify SigmaShift + NAGuidance + 3 Picture slots + Timeline AddGuide(frame_idx=0, image+audio)
    assert wf_dlg["102"]["class_type"] == "MiniMaxH3SigmaShift"
    assert wf_dlg["102"]["inputs"]["shift_video"] == 12.0
    assert wf_dlg["104"]["class_type"] == "NAGuidance"
    assert wf_dlg["118"]["class_type"] == "MiniMaxH3AddGuide"
    assert wf_dlg["118"]["inputs"]["frame_idx"] == 0
    assert wf_dlg["118"]["inputs"]["image"] == ["110", 0]
    assert wf_dlg["118"]["inputs"]["audio"] == ["115", 0]
    assert wf_dlg["122"]["class_type"] == "CFGGuider"
    assert wf_dlg["122"]["inputs"]["positive"] == ["118", 0]
    r2v_in = wf_dlg["120"]["inputs"]
    assert "ref_images.ref_image_0" in r2v_in
    assert "ref_images.ref_image_1" in r2v_in
    assert "ref_images.ref_image_2" in r2v_in
    assert "ref_audios.ref_audio_0" in r2v_in
    assert "audio" in wf_dlg["129"]["inputs"]

    # Case B: Off-screen VO shot -> NO <d>, NO LoadAudio, NO VAEDecodeAudio!
    vo_shot = solve_shot_timeline(
        ShotSpec(
            id="s1-7",
            shot_no=7,
            scene_id="sc_night",
            framing="cu",
            character_ids=["c1"],
            blocking_and_action="白朴低头盯着窗台小黄鸭",
            seed=203,
            dialogue_turns=[
                DialogueTurn(
                    index=0,
                    speaker_id="c1",
                    text="整整十年了。",
                    delivery="inner_monologue",
                )
            ],
        ),
        tcfg,
        measured_takes={0: 1.3},
    )
    comp_vo = compile_h3_omniref_prompt(vo_shot, scene, [c1])
    assert comp_vo.attach_ref_audio is False
    assert "<d>" not in comp_vo.positive_prompt
    assert "双唇自然闭合" in comp_vo.positive_prompt

    wf_vo = build_h3_omniref_workflow(
        h3_plan=plan,
        h3_cfg=H3EngineConfig(),
        clip_name="qwen3vl.safetensors",
        video_vae_name="vvae.safetensors",
        audio_vae_name="avae.safetensors",
        positive_prompt=comp_vo.positive_prompt,
        negative_prompt=comp_vo.negative_prompt,
        keyframe_remote="kf/s1-7.png",
        character_remotes=["id/c1_cu.png"],
        ref_audio_remote=None,
        width=768,
        height=1344,
        target_frames=vo_shot.timeline.target_frames,  # type: ignore[union-attr]
        fps=24,
        seed=203,
        filename_prefix="hydra/clips/s1-7",
    )
    assert "ref_audios.ref_audio_0" not in wf_vo["120"]["inputs"]
    assert wf_vo["118"]["class_type"] == "MiniMaxH3AddGuide"
    assert "audio" not in wf_vo["118"]["inputs"]
    assert "128" not in wf_vo
    assert "audio" not in wf_vo["129"]["inputs"]


def test_h3_image_assets_and_two_pass_latent_upscale_realism_stack() -> None:
    scene, c1, c2 = _sample_scene_and_cast()
    tcfg = TimelineConfig()

    plate_wf = build_h3_image_scene_plate_workflow(
        scene,
        unet_name="minimax_h3_image_pruned_int8_convrot.safetensors",
        clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        vae_name="minimax_h3_image_vae_fp16.safetensors",
        seed=11,
    )
    assert plate_wf["5"]["class_type"] == "MiniMaxH3ImageConditioning"
    assert plate_wf["5"]["inputs"]["width"] == 1536
    assert plate_wf["5"]["inputs"]["height"] == 2752
    assert "images.image_0" not in plate_wf["5"]["inputs"]

    char_wf = build_h3_image_character_view_workflow(
        c1,
        "closeup_3q_left",
        unet_name="minimax_h3_image_pruned_int8_convrot.safetensors",
        clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        vae_name="minimax_h3_image_vae_fp16.safetensors",
        base_ref_remote="char_seeds/c1_front.png",
        seed=22,
    )
    assert char_wf["5"]["inputs"]["images.image_0"] == ["20", 0]
    assert "<Picture 1>" in char_wf["5"]["inputs"]["prompt"]

    shot = solve_shot_timeline(
        ShotSpec(
            id="s1-8",
            shot_no=8,
            scene_id="sc_night",
            framing="ms",
            character_ids=["c1", "c2"],
            blocking_and_action="两人隔着旧木桌相对而坐",
            seed=303,
            dialogue_turns=[DialogueTurn(index=0, speaker_id="c1", text="走吧。")],
        ),
        tcfg,
        measured_takes={0: 0.9},
    )
    kf_wf = build_h3_image_keyframe_workflow(
        shot=shot,
        scene=scene,
        plate_remote="plates/sc_night.png",
        char_refs_remote=[(c1, "views/c1.png", False), (c2, "views/c2.png", False)],
        unet_name="minimax_h3_image_pruned_int8_convrot.safetensors",
        clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        vae_name="minimax_h3_image_vae_fp16.safetensors",
        seed=303,
        filename_prefix="hydra/kf/s1-8",
    )
    assert kf_wf["5"]["inputs"]["images.image_0"] == ["20", 0]
    assert kf_wf["5"]["inputs"]["images.image_1"] == ["21", 0]
    assert kf_wf["5"]["inputs"]["images.image_2"] == ["22", 0]

    h3_cfg = H3EngineConfig(
        cinematic_realism_prompt=True,
        realism_loras=[
            RealismLoraSpec(
                name="h3-realism-people-t2v-i2v-r2v.safetensors",
                strength=0.75,
                trigger_word="r34l1sm",
            ),
            RealismLoraSpec(
                name="minimax-h3-facial-realism-closeup-cp2000.safetensors",
                strength=0.28,
                trigger_word="Facial Realism",
                closeup_only=True,
            ),
        ],
        latent_upscale=LatentUpscaleConfig(enabled=True, width=768, height=1344, steps=8, denoise=0.36),
    )
    comp = compile_h3_omniref_prompt(
        shot,
        scene,
        [c1, c2],
        realism_triggers=["r34l1sm"],
        cinematic_realism=True,
    )
    assert "r34l1sm." in comp.positive_prompt
    assert "Cooke S4" in comp.positive_prompt
    assert "plastic skin" in comp.negative_prompt

    plan = ResolvedH3SamplingPlan(
        mode="base_20step_safe_fallback",
        unet_name="minimax_h3_ref2va_int8_convrot.safetensors",
        steps=20,
        shift_video=12.0,
        shift_audio=3.0,
        nag_backend="core_nag_patcher",
    )
    wf_ms = build_h3_omniref_workflow(
        h3_plan=plan,
        h3_cfg=h3_cfg,
        clip_name="qwen3vl.safetensors",
        video_vae_name="vvae.safetensors",
        audio_vae_name="avae.safetensors",
        positive_prompt=comp.positive_prompt,
        negative_prompt=comp.negative_prompt,
        keyframe_remote="kf/s1-8.png",
        character_remotes=["id/c1.png", "id/c2.png"],
        ref_audio_remote="audio/s1-8.wav",
        width=544,
        height=960,
        target_frames=shot.timeline.target_frames,  # type: ignore[union-attr]
        fps=24,
        seed=303,
        filename_prefix="hydra/clips/s1-8",
        is_closeup=False,
    )
    assert "101r0" in wf_ms
    assert "101r1" not in wf_ms  # closeup_only skipped on medium shot `ms`
    assert wf_ms["141"]["class_type"] == "MiniMaxH3LatentUpscaleWithModel"
    assert wf_ms["142"]["class_type"] == "MiniMaxH3ContextWindows"
    assert wf_ms["143"]["inputs"]["width"] == 768
    assert wf_ms["143"]["inputs"]["height"] == 1344
    assert wf_ms["144"]["inputs"]["latent"] == ["141", 0]
    assert wf_ms["127"]["inputs"]["samples"] == ["149", 0]
    assert wf_ms["128"]["inputs"]["samples"] == ["149", 0]


def test_expressive_speech_prosody_and_news_anchor_ban() -> None:
    teen = CharacterSpec(id="c_boy", display_name="小宇", face_hair_anchor="16岁高中少年")
    dad = CharacterSpec(id="c_dad", display_name="林父", face_hair_anchor="48岁中年父亲")

    # News anchor `zh-CN-YunyangNeural` must be auto-remapped to conversational `zh-CN-YunxiNeural`
    remapped = _select_edge_neural_voice(teen, VoiceSpec(library="zh-CN-YunyangNeural"), "c_boy")
    assert remapped == "zh-CN-YunxiNeural"

    clauses = split_dramatic_clauses("货运招标按规矩走，你们那笔黑钱，我林天成绝不会碰。")
    assert len(clauses) == 3

    panic_p = resolve_dramatic_prosody(
        DialogueTurn(index=0, speaker_id="c_dad", text="薇薇，抓紧扶手！", emotion="惊恐急喊"),
        dad,
        VoiceSpec(),
    )
    calm_p = resolve_dramatic_prosody(
        DialogueTurn(index=0, speaker_id="c_dad", text="货运招标按规矩走。", emotion="阴冷威胁"),
        dad,
        VoiceSpec(),
    )
    assert panic_p.rate_pct > calm_p.rate_pct
    assert panic_p.clause_gap_sec < calm_p.clause_gap_sec


def test_anti_zoom_framing_lock_and_macro_pore_filtering() -> None:
    scene, _, c2 = _sample_scene_and_cast()
    c_pore = CharacterSpec(
        id="c_pore",
        display_name="林薇",
        face_hair_anchor="20岁女大学生，近看可见细腻真实毛孔与面颊极细绒毛，零磨皮",
        upper_garment_anchor="燕麦色针织开衫",
    )
    tcfg = TimelineConfig()

    ms_shot = solve_shot_timeline(
        ShotSpec(
            id="s1-2",
            shot_no=2,
            scene_id="sc_night",
            framing="ms",
            camera_move="固定机位",
            character_ids=["c_pore", "c2"],
            blocking_and_action="两人隔桌递过水杯交谈",
            seed=12,
            dialogue_turns=[DialogueTurn(index=0, speaker_id="c_pore", text="先喝水吧。")],
        ),
        tcfg,
        measured_takes={0: 1.2},
    )
    comp_ms = compile_h3_omniref_prompt(ms_shot, scene, [c_pore, c2], cinematic_realism=True)
    # Must strip macro pore/vellus words on MS so video DiT doesn't zoom into cheeks!
    assert "毛孔" not in comp_ms.positive_prompt
    assert "绒毛" not in comp_ms.positive_prompt
    assert "visible pores" not in comp_ms.positive_prompt
    assert "framing_scale_and_actors_locked" in comp_ms.positive_prompt
    assert "Locked constant focal length" in comp_ms.positive_prompt
    assert "camera zoom in" in comp_ms.negative_prompt

    # True ECU shot retains macro pore detail
    ecu_shot = ms_shot.model_copy(update={"framing": "ecu"})
    comp_ecu = compile_h3_omniref_prompt(ecu_shot, scene, [c_pore], cinematic_realism=True)
    assert "visible pores" in comp_ecu.positive_prompt
