# Curated Dramatic Emotion Reference Clips for IndexTTS-2 (`emo_audio_prompt`)

Optional directory for 3–5 second real human dramatic acting reference clips (any actor gender/voice — IndexTTS-2 decouples speaker timbre `assets/voices/<speaker_id>_ref.wav` from emotional prosody!).

Supported emotion categories (auto-detected by `s2_speech.py` and `scripts/dramatic_tts_server.py`):
- `angry_firm.wav` — 严词回绝 / 压抑怒火
- `cold_menace.wav` — 阴冷威胁 / 低声狠辣
- `tragic_sob.wav` — 悲怆哭腔 / 压抑哽咽
- `panic_scream.wav` — 危急惊恐哭喊
- `urgent_plea.wav` — 焦灼急促深情呼唤
- `urgent_command.wav` — 急诊/现场干脆指令
- `cheerful_bright.wav` — 少年/阳光雀跃
- `intimate_murmur.wav` — 轻喃低语
- `warm_gentle.wav` — 温和生活化对白

When a category `.wav` is not present here, `dramatic_tts_server.py` automatically drives `IndexTTS-2` using its deterministic 8-dim `emo_vector` (`[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`) with zero extra setup required.
