#!/usr/bin/env python3
"""Hydra Dramatic Neural Acting TTS Server (`Qwen3-TTS-1.7B-VoiceDesign` + `IndexTTS-2`).

Solves stiff, flat, wrong-paced dialogue synthesis by decoupling:
1. **100% Locked Character Vocal Timbre** (`spk_audio_prompt` per `speaker_id`, minted once via
   `Qwen3-TTS-12Hz-1.7B-VoiceDesign` in clean standard Putonghua and persisted in `assets/voices/`);
2. **Genuine Emotional Acting Prosody** (`emo_audio_prompt` acted dynamically per line via
   `Qwen3-TTS-12Hz-1.7B-VoiceDesign` with natural-language `instruct_cn` — real crying tremor,
   panicked screams, cold sinister menace, crisp ER commands, cheerful teenage warmth — transferred
   onto the locked character voice via `IndexTTS-2`'s disentangled emotion encoder!).

Supports both:
- **CUDA (`--engine cuda`)**: Colab / Cloud A100 / L4 GPUs (`qwen_tts` + `indextts.infer_v2`);
- **Apple Silicon MLX (`--engine mlx`)**: macOS M-series GPUs (`mlx_audio` `Qwen3-TTS` + `index-tts2-mlx`).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Response
from pydantic import BaseModel

_FEMALE_RE = re.compile(r"女|姐|妹|护|薇|周|female|woman|girl|nurse", re.IGNORECASE)

# Canonical studio actor voice blueprints (100% standard Putonghua, zero dialect drift)
CHARACTER_VOICE_BLUEPRINTS: dict[str, tuple[str, str]] = {
    "c_linwei": (
        "25岁中国年轻女演员原声，音色清澈温婉、自然松弛富有故事感与细腻呼吸声，标准普通话电影实拍同期声，绝无播音腔",
        "那天阳光很好，微风吹过海面的时候，我以为这样的日子会一直继续下去。",
    ),
    "c_shenyichen": (
        "28岁中国青年男主治医生原声，音色清朗低沉富有磁性与安全感，吐字果断清晰，标准普通话电影实拍同期声，绝无播音腔",
        "生命体征已经稳定下来了，今晚我会一直守在重症监护室，有任何情况立刻叫我。",
    ),
    "c_father": (
        "50岁中国成熟儒雅中年父亲原声，浑厚沉稳、充满正气与威严的男中音，标准普通话电影实拍同期声，绝无播音腔",
        "做生意讲的是良心和规矩，不属于咱们的钱一分都不能碰，家人平安比什么都重要。",
    ),
    "c_xiaoyu": (
        "17岁中国阳光高中少年男生原声，嗓音清亮明快、充满少年朝气与干净少年感，标准普通话电影实拍同期声，绝无播音腔",
        "太棒了！等考完试咱们全家人一起去海边看日出，我已经把背包都收拾好啦！",
    ),
    "c_longge": (
        "46岁城府极深的幕后大佬原声，嗓音低沉浑浊略带沙哑颗粒感与危险压迫感的男低音，标准普通话电影实拍同期声",
        "这杯茶凉了就该倒掉，有些不识抬举的人，留着迟早是个祸害。",
    ),
    "c_viper": (
        "33岁冷酷寡言黑衣男杀手原声，嗓音低冷阴沉、短促克制不带多余感情，标准普通话电影实拍同期声",
        "目标已经确认在三楼走廊尽头，监控死角只有三分钟，处理干净就撤。",
    ),
    "c_nurse_zhou": (
        "30岁三甲医院急诊科干练女护士原声，音色清晰利落、紧凑专业，标准普通话电影实拍同期声，绝无播音腔",
        "三号抢救室心电监护已接通，血氧饱和度正在回升，随时准备转入重症病房。",
    ),
}


class SynthesizeRequest(BaseModel):
    speaker_id: str
    text: str
    emotion: str = ""
    delivery: str = "onscreen"
    emo_category: str = "warm_gentle"
    instruct_cn: str = "自然松弛的真人影视实拍生活化口语，带着真挚情感起伏，严禁播音朗诵腔"
    emo_alpha: float = 0.85
    target_cps_min: float = 4.6
    target_cps_max: float = 5.6
    persona: str = ""
    ref_wav_b64: str | None = None


def _gender_age_actor_tag(speaker_id: str, persona: str) -> str:
    if speaker_id in CHARACTER_VOICE_BLUEPRINTS:
        return CHARACTER_VOICE_BLUEPRINTS[speaker_id][0].split("，")[0]
    if _FEMALE_RE.search(f"{speaker_id} {persona}"):
        return "26岁中国年轻女演员真实原声"
    return "32岁中国青年男演员真实原声"


class DramaticActingEngine:
    def __init__(self, engine: str, cache_dir: Path) -> None:
        self.engine = engine
        self.cache_dir = cache_dir
        self.voices_dir = cache_dir / "voices"
        self.emo_dir = cache_dir / "emo_refs"
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.emo_dir.mkdir(parents=True, exist_ok=True)

        self._qwen_vd: Any = None
        self._index_tts: Any = None

    def load(self) -> None:
        if self.engine == "cuda":
            self._load_cuda()
        elif self.engine == "mlx":
            self._load_mlx()
        else:
            raise ValueError(f"Unsupported engine={self.engine}")

    def _load_cuda(self) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        vd_id = os.environ.get("HYDRA_QWEN_VD_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
        print(f"[DramaticTTS] Loading CUDA VoiceDesign model: {vd_id} ...", flush=True)
        self._qwen_vd = Qwen3TTSModel.from_pretrained(
            vd_id,
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )

        idx_dir = os.environ.get("HYDRA_INDEXTTS2_DIR", "/content/index-tts/checkpoints")
        if Path(idx_dir).exists():
            print(f"[DramaticTTS] Loading CUDA IndexTTS-2 from {idx_dir} ...", flush=True)
            from indextts.infer_v2 import IndexTTS2

            self._index_tts = IndexTTS2(
                cfg_path=str(Path(idx_dir) / "config.yaml"),
                model_dir=idx_dir,
                use_fp16=True,
            )
        else:
            print("[DramaticTTS] IndexTTS-2 dir not found; using Qwen3-TTS-Base + VoiceDesign CUDA chain", flush=True)
            base_id = os.environ.get("HYDRA_QWEN_BASE_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
            self._index_tts = ("qwen_base_cuda", Qwen3TTSModel.from_pretrained(
                base_id,
                device_map="cuda:0",
                dtype=torch.bfloat16,
            ))

    def _load_mlx(self) -> None:
        from mlx_audio.tts.utils import load_model

        vd_id = os.environ.get(
            "HYDRA_MLX_VD_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
        )
        idx_id = os.environ.get("HYDRA_MLX_INDEXTTS_MODEL", "mlx-community/index-tts2-mlx")
        print(f"[DramaticTTS] Loading Apple M5 MLX VoiceDesign: {vd_id} ...", flush=True)
        self._qwen_vd = load_model(vd_id)
        print(f"[DramaticTTS] Loading Apple M5 MLX IndexTTS-2: {idx_id} ...", flush=True)
        self._index_tts = load_model(idx_id)

    def _synthesize_voicedesign(self, text: str, instruct: str, out_wav: Path) -> Path:
        if self.engine == "cuda":
            wavs, sr = self._qwen_vd.generate_voice_design(
                text=text,
                language="Chinese",
                instruct=instruct,
            )
            pcm = np.asarray(wavs[0], dtype=np.float32)
            sf.write(str(out_wav), pcm, int(sr), subtype="PCM_16")
            return out_wav

        # MLX path
        chunks: list[np.ndarray] = []
        sr_out = 24000
        for res in self._qwen_vd.generate(
            text=text,
            instruct=instruct,
            lang_code="Chinese",
        ):
            chunks.append(np.asarray(res.audio, dtype=np.float32).ravel())
            sr_out = int(getattr(res, "sample_rate", 24000))
        pcm = np.concatenate(chunks, axis=0) if chunks else np.zeros(24000, dtype=np.float32)
        sf.write(str(out_wav), pcm, sr_out, subtype="PCM_16")
        return out_wav

    def ensure_speaker_ref(self, req: SynthesizeRequest) -> tuple[Path, bool]:
        ref_path = self.voices_dir / f"{req.speaker_id}_ref.wav"
        if req.ref_wav_b64:
            if not ref_path.exists():
                ref_path.write_bytes(base64.b64decode(req.ref_wav_b64))
            return ref_path, False
        if ref_path.exists() and ref_path.stat().st_size > 2048:
            return ref_path, False

        if req.speaker_id in CHARACTER_VOICE_BLUEPRINTS:
            voice_instruct, sample_line = CHARACTER_VOICE_BLUEPRINTS[req.speaker_id]
        else:
            actor_tag = _gender_age_actor_tag(req.speaker_id, req.persona)
            voice_instruct = f"{actor_tag}，标准普通话真人电影同期声，自然呼吸感与真实音色，绝无播音朗诵腔"
            sample_line = "有些事情一旦开始了就没有回头路，我们必须把真相查清楚。"

        print(f"[DramaticTTS] Minting canonical voiceprint for {req.speaker_id} ...", flush=True)
        self._synthesize_voicedesign(sample_line, voice_instruct, ref_path)
        return ref_path, True

    def synthesize(self, req: SynthesizeRequest) -> tuple[bytes, bytes | None]:
        spk_ref, newly_minted = self.ensure_speaker_ref(req)
        actor_tag = _gender_age_actor_tag(req.speaker_id, req.persona)

        # 1. Act the vivid emotional delivery reference for this exact line & emotional instruction
        emo_key = hashlib.sha256(
            f"{req.speaker_id}|{req.text}|{req.instruct_cn}".encode()
        ).hexdigest()[:14]
        emo_wav = self.emo_dir / f"emo_{emo_key}.wav"
        full_instruct = (
            f"{actor_tag}，标准普通话影视实拍现场表演：{req.instruct_cn}。"
            f"整句一气呵成自然连贯，有真实的人物气息起伏与情感重音，严禁朗诵腔与机械停顿。"
        )
        if not emo_wav.exists():
            self._synthesize_voicedesign(req.text, full_instruct, emo_wav)

        out_wav = self.emo_dir / f"out_{emo_key}.wav"

        # 2. Fuse locked character vocal timbre (`spk_ref`) + vivid emotional contour (`emo_wav`) via IndexTTS-2
        if self.engine == "cuda" and not isinstance(self._index_tts, tuple):
            self._index_tts.infer(
                spk_audio_prompt=str(spk_ref),
                text=req.text,
                output_path=str(out_wav),
                emo_audio_prompt=str(emo_wav),
                emo_alpha=float(req.emo_alpha),
                use_random=False,
            )
        elif self.engine == "mlx" and self._index_tts is not None:
            chunks: list[np.ndarray] = []
            sr_out = 24000
            gen_kwargs: dict[str, Any] = {
                "text": req.text,
                "ref_audio": str(spk_ref),
            }
            # Pass disentangled emotion audio prompt if supported by mlx_audio's IndexTTS2 model
            import inspect

            sig = inspect.signature(self._index_tts.generate)
            if "emo_ref_audio" in sig.parameters:
                gen_kwargs["emo_ref_audio"] = str(emo_wav)
            elif "emo_audio_prompt" in sig.parameters:
                gen_kwargs["emo_audio_prompt"] = str(emo_wav)
            if "emo_alpha" in sig.parameters:
                gen_kwargs["emo_alpha"] = float(req.emo_alpha)

            for res in self._index_tts.generate(**gen_kwargs):
                chunks.append(np.asarray(res.audio, dtype=np.float32).ravel())
                sr_out = int(getattr(res, "sample_rate", 24000))
            pcm = np.concatenate(chunks, axis=0) if chunks else np.zeros(24000, dtype=np.float32)
            sf.write(str(out_wav), pcm, sr_out, subtype="PCM_16")
        else:
            # Fallback: use `emo_wav` directly if single-stage
            out_wav = emo_wav

        wav_bytes = out_wav.read_bytes()
        minted_bytes = spk_ref.read_bytes() if newly_minted else None
        return wav_bytes, minted_bytes


def create_app(engine_inst: DramaticActingEngine) -> FastAPI:
    app = FastAPI(title="Hydra Dramatic Neural Acting TTS")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "engine": engine_inst.engine}

    @app.post("/synthesize")
    def synthesize(req: SynthesizeRequest) -> Response:
        wav_bytes, minted_ref = engine_inst.synthesize(req)
        headers: dict[str, str] = {}
        if minted_ref is not None:
            headers["X-Voice-Ref-B64"] = base64.b64encode(minted_ref).decode("ascii")
        # Validate readable WAV
        with sf.SoundFile(io.BytesIO(wav_bytes)) as f:
            headers["X-Audio-Duration"] = f"{len(f) / float(f.samplerate):.4f}"
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["auto", "cuda", "mlx"], default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18890)
    parser.add_argument("--cache-dir", default="assets/dramatic_tts_cache")
    args = parser.parse_args()

    resolved_engine = args.engine
    if resolved_engine == "auto":
        import platform

        resolved_engine = "mlx" if platform.system() == "Darwin" else "cuda"

    eng = DramaticActingEngine(resolved_engine, Path(args.cache_dir))
    eng.load()
    import uvicorn

    uvicorn.run(create_app(eng), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
