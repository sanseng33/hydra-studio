from __future__ import annotations

from hydra_drama.comfy.preflight import ResolvedH3SamplingPlan
from hydra_drama.compiler.h3_prompt import compile_h3_omniref_prompt
from hydra_drama.compiler.timeline import solve_shot_timeline
from hydra_drama.config import H3EngineConfig, TimelineConfig
from hydra_drama.schema.assets import CharacterSpec, LightingRig, SceneSpec
from hydra_drama.schema.episode import DialogueTurn, ShotSpec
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

    # Case A: Two-person alternating dialogue
    dlg_shot = solve_shot_timeline(
        ShotSpec(
            id="s1-6",
            shot_no=6,
            scene_id="sc_night",
            framing="mcu",
            character_ids=["c1", "c2"],
            blocking_and_action="白朴握紧手机看向吴耐",
            seed=202,
            dialogue_turns=[
                DialogueTurn(index=0, speaker_id="c1", text="是你扔的？", pre_pause_sec=0.5),
                DialogueTurn(index=1, speaker_id="c2", text="接着。", pre_pause_sec=0.25),
            ],
        ),
        tcfg,
        measured_takes={0: 1.1, 1: 0.8},
    )
    comp_dlg = compile_h3_omniref_prompt(dlg_shot, scene, [c1, c2])
    assert comp_dlg.attach_ref_audio is True
    assert "<Picture 1>" in comp_dlg.positive_prompt
    assert "<Subject 1>（白朴）" in comp_dlg.positive_prompt
    assert "<Picture 2>" in comp_dlg.positive_prompt
    assert "<Subject 2>（吴耐）" in comp_dlg.positive_prompt
    assert "<Picture 3>" in comp_dlg.positive_prompt
    assert "<Audio 1>: fully_copy" in comp_dlg.positive_prompt
    # Must wrap spoken lines in MiniMax's dedicated <d>...</d> speech tokens and omit meta-jargon!
    assert "<d>[Chinese] 是你扔的？</d>" in comp_dlg.positive_prompt
    assert "<d>[Chinese] 接着。</d>" in comp_dlg.positive_prompt
    assert "首帧" not in comp_dlg.positive_prompt
    assert "一镜到底" not in comp_dlg.positive_prompt
    assert "自然柔和的现场光" not in comp_dlg.positive_prompt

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
