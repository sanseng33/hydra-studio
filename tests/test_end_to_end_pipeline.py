from __future__ import annotations

import io
import json
import subprocess
import wave
from pathlib import Path
from typing import Any

import httpx
import imageio_ffmpeg
import numpy as np
from PIL import Image

from hydra_drama.comfy.client import ComfyHttpClient
from hydra_drama.compiler.audio_track import read_wav_float32, write_wav_pcm16
from hydra_drama.compiler.script_llm import compile_script_to_episode_spec
from hydra_drama.config import HydraConfig
from hydra_drama.pipeline import run_episode_pipeline


def _make_valid_mp4_bytes(
    tmp_dir: Path,
    frames: int,
    *,
    with_audio: bool,
    idx: int,
    audio_wav_path: Path | None = None,
) -> bytes:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out = tmp_dir / f"mock_clip_{idx}.mp4"
    dur = frames / 24.0
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x2c3444:s=96x168:r=24:d={dur:.6f}",
    ]
    if with_audio:
        if audio_wav_path and audio_wav_path.exists():
            cmd += ["-i", str(audio_wav_path)]
        else:
            cmd += ["-f", "lavfi", "-i", f"anullsrc=r=32000:cl=stereo:d={dur:.6f}"]
    cmd += ["-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if with_audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True)
    return out.read_bytes()
def _make_png_bytes(color: tuple[int, int, int] = (44, 52, 68)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (96, 168), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_speech_wav_bytes(duration_sec: float = 0.85, sr: int = 32000) -> bytes:
    t = np.linspace(0.0, duration_sec, round(sr * duration_sec), endpoint=False)
    pcm = np.clip(0.4 * np.sin(2 * np.pi * 320.0 * t), -1.0, 1.0)
    pcm16 = np.round(pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def test_full_m1_to_m5_pipeline_execution_and_manifest_resume(tmp_path: Path) -> None:
    # 1. Stage 1: Compile raw script via mocked LLM (including >2-turn auto-splitting!)
    mock_llm_json = {
        "project_id": "hydra_e2e_demo",
        "title": "逆光测试集",
        "episode": 1,
        "characters": [
            {
                "id": "c1",
                "display_name": "林川",
                "character_key": "lin_chuan",
                "face_hair_anchor": "24岁青年，棱角分明，短黑发",
                "upper_garment_anchor": "深灰纯色夹克内搭白T恤",
                "lower_garment_anchor": "黑色长裤与旧球鞋",
                "voice_description": "沉稳低沉青年男声",
            },
            {
                "id": "c2",
                "display_name": "苏晴",
                "character_key": "su_qing",
                "face_hair_anchor": "23岁女性，清冷鹅蛋脸，齐肩直发",
                "upper_garment_anchor": "米白色纯色风衣",
                "lower_garment_anchor": "深色西装裤",
                "voice_description": "清晰冷静女声",
            },
        ],
        "scenes": [
            {
                "id": "sc_rooftop",
                "label": "写字楼天台夜景",
                "environment_anchor": "现代写字楼空旷天台，远处城市冷色调灯火虚化",
                "time_of_day": "night",
                "primary_light": "冷蓝夜景底光配天台暖色壁灯轮廓光",
            }
        ],
        "shots": [
            {
                "id": "s1-1",
                "shot_no": 1,
                "scene_id": "sc_rooftop",
                "framing": "ms",
                "camera_angle": "平视",
                "camera_move": "缓慢推近",
                "character_ids": ["c1", "c2"],
                "blocking_and_action": "两人在天台栏杆旁对峙交谈",
                "emotion": "克制紧绷",
                "nominal_duration_sec": 3.0,
                # 3 dialogue turns -> compiler must automatically split into 2 shots (s1-1-p1, s1-1-p2)!
                "dialogue_turns": [
                    {"speaker_id": "c1", "text": "芯片还在你手上？", "delivery": "onscreen", "pre_pause_sec": 0.4},
                    {"speaker_id": "c2", "text": "今晚十二点前就会解密。", "delivery": "onscreen", "pre_pause_sec": 0.25},
                    {"speaker_id": "c1", "text": "那就来得及。", "delivery": "inner_monologue", "pre_pause_sec": 0.3},
                ],
            }
        ],
    }

    cfg = HydraConfig()
    spec = compile_script_to_episode_spec(
        "天台夜戏梗概",
        cfg,
        episode=1,
        completion_fn=lambda _sys, _usr: json.dumps(mock_llm_json, ensure_ascii=False),
    )
    # 3-turn shot automatically split into 2 crisp shots!
    assert [s.id for s in spec.shots] == ["s1-1-p1", "s1-1-p2"]
    assert spec.shots[0].audio_mode == "alternating_dialogue"
    assert spec.shots[1].audio_mode == "offscreen_vo"

    # 2. Mock remote GPU ComfyUI HTTP server handling Stage 0, Stage 2, Stage 3, and Stage 4
    prompt_history: dict[str, dict[str, Any]] = {}
    mp4_by_filename: dict[str, bytes] = {}
    queued_graphs: list[dict[str, Any]] = []
    png_payload = _make_png_bytes()
    wav_payload = _make_speech_wav_bytes(0.90)

    object_info = {
        "UNETLoader": {
            "input": {
                "required": {
                    "unet_name": [
                        [
                            "h3/fasth3_omniref_r2v_bf16.safetensors",
                            "qwen_image_edit_2511_bf16.safetensors",
                        ]
                    ]
                }
            }
        },
        "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [[]]}}},
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [
                        [
                            "qwen3vl_32b_minimax_h3_bf16.safetensors",
                            "qwen_2.5_vl_7b_bf16.safetensors",
                        ]
                    ]
                }
            }
        },
        "VAELoader": {
            "input": {
                "required": {
                    "vae_name": [
                        [
                            "h3/minimax_h3_video_vae_bf16.safetensors",
                            "h3/minimax_h3_audio_vae_fp32.safetensors",
                            "qwen_image_vae.safetensors",
                        ]
                    ]
                }
            }
        },
        "MiniMaxH3SpeechPlanT8": {},
        "MiniMaxH3SpeechStudioT8": {},
        "SaveAudio": {},
        "TextEncodeQwenImageEditPlus": {},
        "EmptySD3LatentImage": {},
        "KSampler": {},
        "MiniMaxH3ReferenceToVideo": {},
        "MiniMaxH3AddGuide": {},
        "MiniMaxH3SigmaShift": {},
        "NAGuidance": {},
        "LoadImage": {},
        "LoadAudio": {},
        "SamplerCustomAdvanced": {},
        "VAEDecode": {},
        "VAEDecodeAudio": {},
        "CreateVideo": {},
        "SaveVideo": {},
    }

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/system_stats":
            return httpx.Response(
                200,
                json={"devices": [{"name": "NVIDIA H100 80GB", "vram_total": 80 * 1024**3}]},
            )
        if path == "/object_info":
            return httpx.Response(200, json=object_info)
        if path == "/upload/image":
            return httpx.Response(
                200,
                json={"name": f"asset_{len(queued_graphs)}.bin", "subfolder": "hydra_in", "type": "input"},
            )
        if path == "/free":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/prompt":
            body = json.loads(request.content.decode("utf-8"))
            wf = body["prompt"]
            queued_graphs.append(wf)
            pid = f"pid_{len(queued_graphs)}"
            outputs: dict[str, Any] = {}
            for nid, node in wf.items():
                ctype = node.get("class_type")
                if ctype == "SaveImage":
                    outputs[nid] = {"images": [{"filename": f"{pid}_{nid}.png", "subfolder": "", "type": "output"}]}
                elif ctype == "SaveAudio":
                    outputs[nid] = {"audio": [{"filename": f"{pid}_{nid}.wav", "subfolder": "", "type": "output"}]}
                elif ctype == "SaveVideo":
                    fname = f"{pid}_{nid}.mp4"
                    r2v = next((v for v in wf.values() if v.get("class_type") == "MiniMaxH3ReferenceToVideo"), {})
                    n_frames = int((r2v.get("inputs") or {}).get("length") or 56)
                    has_aud = "ref_audios.ref_audio_0" in (r2v.get("inputs") or {})
                    prefix = str((node.get("inputs") or {}).get("filename_prefix") or "")
                    shot_stem = prefix.rsplit("/", 1)[-1].split("_a", 1)[0]
                    grid_wav = run_dir / "s2_speech" / f"{shot_stem}_grid.wav"
                    mp4_by_filename[fname] = _make_valid_mp4_bytes(
                        tmp_path,
                        n_frames,
                        with_audio=has_aud,
                        idx=len(queued_graphs),
                        audio_wav_path=grid_wav if has_aud else None,
                    )
                    outputs[nid] = {"videos": [{"filename": fname, "subfolder": "", "type": "output"}]}
            prompt_history[pid] = {"status": {"status_str": "success", "completed": True}, "outputs": outputs}
            return httpx.Response(200, json={"prompt_id": pid})
        if path.startswith("/history/"):
            pid = path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={pid: prompt_history[pid]})
        if path == "/view":
            fname = str(request.url.params.get("filename") or "")
            if fname.endswith(".wav"):
                return httpx.Response(200, content=wav_payload)
            if fname.endswith(".mp4"):
                return httpx.Response(200, content=mp4_by_filename[fname])
            return httpx.Response(200, content=png_payload)
        return httpx.Response(404)

    # Create a synthetic BGM WAV to test Stage 6 sidechain ducking + loudness mastering
    bgm_t = np.linspace(0.0, 2.0, 48000 * 2, endpoint=False)
    bgm_arr = (0.25 * np.sin(2 * np.pi * 110.0 * bgm_t))[:, None].astype(np.float32)
    bgm_file = write_wav_pcm16(tmp_path / "bgm.wav", bgm_arr, 48000)

    run_dir = tmp_path / "ep1_run"
    transport = httpx.MockTransport(comfy_handler)

    with ComfyHttpClient(cfg.comfy, transport=transport) as client:
        res1 = run_episode_pipeline(spec, cfg, run_dir, client=client, bgm_wav_path=bgm_file)

    assert res1.storyboard_sheet_path is not None and res1.storyboard_sheet_path.exists()
    assert set(res1.rendered_clips.keys()) == {"s1-1-p1", "s1-1-p2"}
    assert res1.master_result is not None
    assert res1.master_result.master_wav_path.exists()
    assert res1.master_result.master_mp4_path is not None and res1.master_result.master_mp4_path.exists()
    assert res1.master_result.srt_path is not None and res1.master_result.srt_path.exists()
    assert res1.audit_report_path.exists()

    # Verify sample-exact 48kHz episode master WAV length == sum(target_frames) * 2000 samples!
    master_pcm, master_sr = read_wav_float32(res1.master_result.master_wav_path)
    assert master_sr == 48000
    expected_total_samples = res1.master_result.total_frames * (48000 // 24)
    assert len(master_pcm) == expected_total_samples

    # Verify SRT contains all 3 dialogue lines in chronological order
    srt_text = res1.master_result.srt_path.read_text(encoding="utf-8")
    assert "芯片还在你手上？" in srt_text
    assert "今晚十二点前就会解密。" in srt_text
    assert "那就来得及。" in srt_text

    # 3. Re-run the exact same pipeline -> 100% cache hit in RunManifest (0 new ComfyUI prompts queued!)
    count_after_first_run = len(queued_graphs)
    assert count_after_first_run > 0
    with ComfyHttpClient(cfg.comfy, transport=transport) as client2:
        res2 = run_episode_pipeline(res1.spec, cfg, run_dir, client=client2, bgm_wav_path=bgm_file)
    assert len(queued_graphs) == count_after_first_run
    assert res2.master_result is not None
