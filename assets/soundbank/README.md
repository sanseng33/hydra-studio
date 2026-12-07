# Hydra Dual-Mode Narrative Soundbank (`assets/soundbank/`)

Hydra Stage 6 (`s6_master.py`) uses a **dual-mode soundtrack & Foley engine**:

1. **Priority 1 — Local Tagged Mood Soundbank (`assets/soundbank/`)**:
   Drop any commercial/royalty-free short-drama tracks or Foley `.wav` / `.mp3` / `.flac` / `.m4a` / `.ogg` files into the corresponding mood or SFX subfolder below. Stage 6 automatically decodes them to **48kHz stereo**, RMS-normalizes each cue to `-19.0 dBFS`, carves a gentle vocal-clarity EQ pocket around `1–2.8 kHz`, and applies smooth asymmetric speech-envelope sidechain ducking (`-8.5 dB`, `70ms` attack / `650ms` release).
2. **Priority 2 — ComfyUI Native `ACE-Step` (`ace_step_v1_3.5b.safetensors` / `ace_step_v1.5`)**:
   When a mood directory is empty (or `master.bgm_backend: "acestep_only"`) and the connected ComfyUI host has `ACE-Step` installed (`models/checkpoints/ace_step_v1_3.5b.safetensors`), Hydra automatically synthesizes custom instrumental cues per `MusicCueSpec.prompt`.
3. **Priority 3 — Built-in 48kHz Multi-Instrument Studio Synthesizer**:
   Offline fallback generating felt piano, fingerstyle acoustic guitar, solo cello, thriller ostinato strings, concert hall reverb, and realistic Foley cues with zero external dependencies.

## Directory Layout

```text
assets/soundbank/
├── bgm/
│   ├── tragic_piano/     # 凄楚/悲怆/病床独白 (64 BPM D minor felt piano & cello)
│   ├── warm_acoustic/    # 温馨家庭/清晨阳光/日常温情 (84 BPM G major fingerstyle guitar)
│   ├── dark_suspense/    # 暗调茶室/黑帮威胁/阴谋对峙 (72 BPM C minor bass & tremolo)
│   ├── crisis_thriller/  # 高速急刹/车祸惊魂/突发危机 (132 BPM urgent staccato riser)
│   ├── silent_tension/   # 事故废墟/死寂空镜/余波寒意 (sparse hollow ambient pad)
│   └── emotional_hook/   # 集尾高潮/深情呼唤/悬念卡点 (76 BPM A minor soaring cello & piano)
└── sfx/
    ├── icu_monitor/      # 医院重症监护心电脉冲滴答声
    ├── teacup_set/       # 茶盏落案瓷木轻响
    ├── tire_screech/     # 高速猛打方向盘轮胎摩擦尖啸
    ├── crash_impact/     # 车辆碰撞低频冲击与钢化玻璃碎裂声
    └── wind_siren/       # 暮色寒风呼啸与远景救护车双音警笛
```
