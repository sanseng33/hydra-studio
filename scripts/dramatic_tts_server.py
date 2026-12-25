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
_SPOKEN_CHAR_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")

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
    "c_wife": (
        "25岁娇俏灵动中国年轻女演员原声，嗓音清甜软糯、自然生活化，笑起来甜美但阴阳怪气时又带点傲娇小作的清脆感，标准普通话轻喜剧实拍同期声，绝无播音腔",
        "今天外面下了点小雪呢，我刚在窗边看到一棵很可爱的小圣诞树，突然好想喝一杯热乎乎的奶茶呀。",
    ),
    "c_husband": (
        "27岁韩范阳光青年男演员原声，嗓音清朗干净富有少年感与温柔磁性，说话自然松弛带一点直男憨萌反差感，标准普通话都市轻喜剧实拍同期声，绝无播音腔",
        "早知道你今天想喝热奶茶，我上午就不顺手买这杯冰美式了，我现在马上给你点一杯最甜的。",
    ),
}


# IndexTTS-2 official 8-dim emotion vectors (`[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`).
# IMPORTANT: `IndexTTS2.infer` computes `emovec = sum(w_i * E_i) + (1 - sum(w)) * E_spk` WITHOUT calling
# `normalize_emo_vec` and ignores `emo_alpha` when `emo_vector` is provided! Always clamp `sum(w) <= 0.78`
# so `(1 - sum(w))` stays strictly positive (preventing shouting/extrapolation)!
INDEXTTS2_EMO_BIAS: list[float] = [0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625]

EMO_CATEGORY_VECTORS: dict[str, list[float]] = {
    "panic_scream": [0.0, 0.12, 0.08, 0.44, 0.0, 0.0, 0.11, 0.0],
    "urgent_command": [0.0, 0.18, 0.0, 0.14, 0.0, 0.0, 0.05, 0.0],
    "urgent_plea": [0.0, 0.04, 0.32, 0.18, 0.0, 0.09, 0.0, 0.0],
    "worried_ask": [0.0, 0.0, 0.19, 0.11, 0.0, 0.07, 0.0, 0.0],
    "angry_firm": [0.0, 0.25, 0.0, 0.0, 0.11, 0.0, 0.0, 0.0],
    "cheerful_bright": [0.32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06, 0.0],
    "tragic_sob": [0.0, 0.0, 0.37, 0.05, 0.0, 0.17, 0.0, 0.0],
    "cold_menace": [0.0, 0.06, 0.0, 0.0, 0.20, 0.11, 0.0, 0.0],
    "intimate_murmur": [0.0, 0.0, 0.11, 0.0, 0.0, 0.20, 0.0, 0.0],
    "warm_gentle": [0.21, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}


class SynthesizeRequest(BaseModel):
    speaker_id: str
    text: str
    emotion: str = ""
    delivery: str = "onscreen"
    emo_category: str = "warm_gentle"
    instruct_cn: str = "自然松弛的真人影视实拍生活化口语，带着真挚情感起伏，严禁播音朗诵腔"
    emo_alpha: float = 0.85
    emo_vector: list[float] | None = None
    emo_mode: str = "auto"  # auto | emo_ref | emo_vector | voicedesign_transfer
    target_cps_min: float = 4.6
    target_cps_max: float = 5.6
    persona: str = ""
    ref_wav_b64: str | None = None
    emo_ref_wav_b64: str | None = None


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
        self._whisper: Any = None

    def load(self) -> None:
        if self.engine == "cuda":
            self._load_cuda()
        elif self.engine == "mlx":
            self._load_mlx()
        else:
            raise ValueError(f"Unsupported engine={self.engine}")

    def _load_cuda(self) -> None:
        import torch

        skip_qwen = os.environ.get("HYDRA_SKIP_QWEN_VD", "").lower() in ("1", "true", "yes")
        idx_dir = os.environ.get("HYDRA_INDEXTTS2_DIR", "/content/index-tts/checkpoints")

        if Path(idx_dir).exists():
            print(f"[DramaticTTS] Loading CUDA IndexTTS-2 from {idx_dir} ...", flush=True)
            from indextts.infer_v2 import IndexTTS2

            self._index_tts = IndexTTS2(
                cfg_path=str(Path(idx_dir) / "config.yaml"),
                model_dir=idx_dir,
                use_fp16=True,
            )

        if not skip_qwen or self._index_tts is None:
            from qwen_tts import Qwen3TTSModel

            vd_id = os.environ.get("HYDRA_QWEN_VD_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
            print(f"[DramaticTTS] Loading CUDA VoiceDesign model: {vd_id} ...", flush=True)
            self._qwen_vd = Qwen3TTSModel.from_pretrained(
                vd_id,
                device_map="cuda:0",
                dtype=torch.bfloat16,
            )

        if self._index_tts is None:
            from qwen_tts import Qwen3TTSModel

            print("[DramaticTTS] IndexTTS-2 dir not found; using Qwen3-TTS-Base + VoiceDesign CUDA chain", flush=True)
            base_id = os.environ.get("HYDRA_QWEN_BASE_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
            self._index_tts = (
                "qwen_base_cuda",
                Qwen3TTSModel.from_pretrained(
                    base_id,
                    device_map="cuda:0",
                    dtype=torch.bfloat16,
                ),
            )

    def _load_mlx(self) -> None:
        from mlx_audio.tts.utils import load_model

        vox_id = os.environ.get("HYDRA_MLX_VOXCPM2_MODEL", "")
        default_local = Path(
            "/Users/chengshuo/.gemini/antigravity-cli/brain/0598957d-f689-48cd-8351-21be820b7cea/scratch/models/VoxCPM2-8bit"
        )
        if not vox_id:
            vox_id = (
                str(default_local)
                if (default_local / "model.safetensors").exists()
                else "mlx-community/VoxCPM2-8bit"
            )
        print(f"[DramaticTTS] Loading Apple Silicon MLX VoxCPM2-8bit (48kHz): {vox_id} ...", flush=True)
        self._qwen_vd = load_model(vox_id)
        self._index_tts = None
        self._init_whisper_guard()

    def _init_whisper_guard(self) -> None:
        try:
            from faster_whisper import WhisperModel

            snap_root = (
                Path.home()
                / ".cache/huggingface/hub/models--Systran--faster-whisper-base/snapshots"
            )
            snaps = sorted(snap_root.glob("*")) if snap_root.exists() else []
            model_arg = str(snaps[-1]) if snaps else "base"
            self._whisper = WhisperModel(model_arg, device="cpu", compute_type="int8")
            print("[DramaticTTS] Faster-Whisper word-boundary tail guard active.", flush=True)
        except (ImportError, OSError, RuntimeError) as exc:
            print(f"[DramaticTTS] Whisper tail guard unavailable ({exc}); using energy VAD only.", flush=True)
            self._whisper = None

    def _trim_autoregressive_tail(self, pcm: np.ndarray, sr: int, text: str) -> np.ndarray:
        """Cut trailing autoregressive breath/babble past the final recognized spoken word."""
        if len(pcm) == 0 or self._whisper is None:
            return pcm
        from scipy.signal import resample_poly

        arr16 = resample_poly(pcm, 16000, sr).astype(np.float32)
        segs, _ = self._whisper.transcribe(arr16, language="zh", word_timestamps=True)
        seg_list = list(segs)
        if not seg_list:
            return pcm
        n_expected = max(1, len(_SPOKEN_CHAR_RE.findall(text)))
        # Accumulate words/segments up to expected character budget (+35% tolerance for homophones)
        char_budget = max(n_expected + 2, round(n_expected * 1.35))
        seen_chars = 0
        cutoff_sec = seg_list[-1].end
        words_all = [w for s in seg_list for w in (s.words or [])]
        if words_all:
            for w in words_all:
                w_chars = len(_SPOKEN_CHAR_RE.findall(w.word))
                seen_chars += max(1, w_chars)
                cutoff_sec = w.end
                if seen_chars >= char_budget:
                    break
        # Keep natural 0.20s acoustic release after last word end, with smooth 40ms fade-out
        max_end_samp = min(len(pcm), round((cutoff_sec + 0.20) * sr))
        if max_end_samp < len(pcm) - round(0.18 * sr) and max_end_samp > round(0.25 * sr):
            trimmed = pcm[:max_end_samp].copy()
            fade_n = min(len(trimmed) // 4, round(0.04 * sr))
            if fade_n > 4:
                trimmed[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            return trimmed
        return pcm

    def _synthesize_voicedesign(
        self,
        text: str,
        instruct: str,
        out_wav: Path,
        *,
        ref_audio: Path | None = None,
    ) -> Path:
        if self.engine == "cuda":
            wavs, sr = self._qwen_vd.generate_voice_design(
                text=text,
                language="Chinese",
                instruct=instruct,
            )
            pcm = np.asarray(wavs[0], dtype=np.float32)
            sf.write(str(out_wav), pcm, int(sr), subtype="PCM_16")
            return out_wav

        # MLX VoxCPM2 path: native 48kHz controllable voice design & controllable emotional voice cloning
        n_units = max(2, len(_SPOKEN_CHAR_RE.findall(text)))
        # ~6.25 patches/sec in VoxCPM2: cap tightly so short exclamations never run on
        max_toks = max(16, n_units * 3 + 12)
        chunks: list[np.ndarray] = []
        sr_out = 48000
        for res in self._qwen_vd.generate(
            text=text,
            instruct=instruct,
            ref_audio=str(ref_audio) if ref_audio is not None else None,
            cfg_value=2.15,
            inference_timesteps=10,
            max_tokens=max_toks,
        ):
            chunks.append(np.asarray(res.audio, dtype=np.float32).ravel())
            sr_out = int(getattr(res, "sample_rate", 48000))
        pcm = np.concatenate(chunks, axis=0) if chunks else np.zeros(48000, dtype=np.float32)
        pcm = self._trim_autoregressive_tail(pcm, sr_out, text)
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

    def _resolve_emo_vector(self, req: SynthesizeRequest) -> list[float]:
        if req.emo_vector and len(req.emo_vector) == 8:
            vec = [max(0.0, min(1.0, float(x))) for x in req.emo_vector]
        else:
            vec = list(EMO_CATEGORY_VECTORS.get(req.emo_category, EMO_CATEGORY_VECTORS["warm_gentle"]))
        # Hard convex-hull safety cap (`sum <= 0.78`) so `(1 - sum(w))` NEVER goes negative in IndexTTS-2!
        total = sum(vec)
        if total > 0.78:
            scale = 0.78 / total
            vec = [round(v * scale, 4) for v in vec]
        return vec

    def synthesize(self, req: SynthesizeRequest) -> tuple[bytes, bytes | None, str]:
        spk_ref, newly_minted = self.ensure_speaker_ref(req)
        actor_tag = _gender_age_actor_tag(req.speaker_id, req.persona)
        emo_vec = self._resolve_emo_vector(req)
        emo_ref_hash = hashlib.sha256(req.emo_ref_wav_b64.encode()).hexdigest()[:8] if req.emo_ref_wav_b64 else "none"

        emo_key = hashlib.sha256(
            f"{req.speaker_id}|{req.text}|{req.instruct_cn}|{req.emo_mode}|{emo_vec}|{req.emo_alpha:.2f}|{emo_ref_hash}".encode()
        ).hexdigest()[:14]
        out_wav = self.emo_dir / f"out_{emo_key}.wav"
        used_mode = "mlx_voxcpm2"

        if self.engine == "mlx":
            # MLX offline fallback only; production dramatic acting runs IndexTTS-2 on CUDA A100.
            if not out_wav.exists():
                self._synthesize_voicedesign(
                    req.text,
                    req.instruct_cn,
                    out_wav,
                    ref_audio=spk_ref,
                )
        elif not isinstance(self._index_tts, tuple) and self._index_tts is not None:
            # True IndexTTS-2 disentangled timbre (`spk_audio_prompt`) + emotional performance!
            # Priority:
            # 1. Explicit curated human emotional reference (`emo_ref_wav_b64` / `assets/emo_refs/<cat>.wav`);
            # 2. Direct 8-dim `emo_vector` (fast, deterministic, zero calm-ref collapse, works standalone without Qwen-VD);
            # 3. VoiceDesign-acted `emo_audio_prompt` transfer (when `emo_mode="voicedesign_transfer"` and Qwen-VD loaded).
            local_emo_ref: Path | None = None
            if req.emo_ref_wav_b64:
                local_emo_ref = self.emo_dir / f"human_emo_{emo_ref_hash}.wav"
                if not local_emo_ref.exists():
                    local_emo_ref.write_bytes(base64.b64decode(req.emo_ref_wav_b64))
            else:
                server_emo_dir = Path(os.environ.get("HYDRA_EMO_REFS_DIR", "assets/emo_refs"))
                cand = server_emo_dir / f"{req.emo_category}.wav"
                if cand.exists() and cand.stat().st_size > 1024:
                    local_emo_ref = cand

            if local_emo_ref is not None and req.emo_mode in ("auto", "emo_ref"):
                used_mode = "indextts2_emo_ref"
                if not out_wav.exists():
                    self._index_tts.infer(
                        spk_audio_prompt=str(spk_ref),
                        text=req.text,
                        output_path=str(out_wav),
                        emo_audio_prompt=str(local_emo_ref),
                        emo_alpha=float(req.emo_alpha),
                        use_random=False,
                    )
            elif req.emo_mode == "voicedesign_transfer" and self._qwen_vd is not None:
                used_mode = "indextts2_voicedesign_transfer"
                emo_wav = self.emo_dir / f"emo_{emo_key}.wav"
                full_instruct = (
                    f"{actor_tag}，标准普通话影视实拍现场表演：{req.instruct_cn}。"
                    f"整句一气呵成自然连贯，有真实的人物气息起伏与情感重音，严禁朗诵腔与机械停顿。"
                )
                if not emo_wav.exists():
                    self._synthesize_voicedesign(req.text, full_instruct, emo_wav)
                if not out_wav.exists():
                    self._index_tts.infer(
                        spk_audio_prompt=str(spk_ref),
                        text=req.text,
                        output_path=str(out_wav),
                        emo_audio_prompt=str(emo_wav),
                        emo_alpha=float(req.emo_alpha),
                        use_random=False,
                    )
            else:
                used_mode = "indextts2_emo_vector"
                if not out_wav.exists():
                    self._index_tts.infer(
                        spk_audio_prompt=str(spk_ref),
                        text=req.text,
                        output_path=str(out_wav),
                        emo_vector=emo_vec,
                        emo_alpha=float(req.emo_alpha),
                        use_random=False,
                    )
        else:
            used_mode = "cuda_voicedesign_only"
            emo_wav = self.emo_dir / f"emo_{emo_key}.wav"
            full_instruct = (
                f"{actor_tag}，标准普通话影视实拍现场表演：{req.instruct_cn}。"
                f"整句一气呵成自然连贯，有真实的人物气息起伏与情感重音，严禁朗诵腔与机械停顿。"
            )
            if not emo_wav.exists():
                self._synthesize_voicedesign(req.text, full_instruct, emo_wav)
            out_wav = emo_wav

        wav_bytes = out_wav.read_bytes()
        minted_bytes = spk_ref.read_bytes() if newly_minted else None
        return wav_bytes, minted_bytes, used_mode


def create_app(engine_inst: DramaticActingEngine) -> FastAPI:
    app = FastAPI(title="Hydra Dramatic Neural Acting TTS")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "engine": engine_inst.engine}

    @app.get("/voice/{speaker_id}")
    async def get_voice_ref(speaker_id: str) -> Response:
        ref_p = engine_inst.voices_dir / f"{speaker_id}_ref.wav"
        if not ref_p.exists():
            return Response(status_code=404)
        return Response(content=ref_p.read_bytes(), media_type="audio/wav")

    @app.post("/synthesize")
    async def synthesize(req: SynthesizeRequest) -> Response:
        wav_bytes, minted_ref, used_mode = engine_inst.synthesize(req)
        headers: dict[str, str] = {"X-Acting-Mode": used_mode}
        if minted_ref is not None:
            headers["X-Voice-Minted"] = "1"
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
