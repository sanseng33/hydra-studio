"""Narrative Short-Drama Music Cue & Foley SFX Director (`plan_episode_music_and_sfx`).

Replaces single-loop episode drones with multi-act dramatic scoring:
1. Classifies each shot's dramatic mood (`tragic_piano`, `warm_acoustic`, `dark_suspense`,
   `crisis_thriller`, `silent_tension`, `emotional_hook`);
2. Groups consecutive shots of compatible mood into smooth multi-shot `MusicCueSpec` acts with
   motivated transitions (equal-power crossfades OR abrupt `hard_cut_out` on crash/shock impacts);
3. Infers diegetic `sfx_cues` (`icu_monitor`, `teacup_set`, `tire_screech`, `crash_impact`,
   `wind_siren`) from shot action & scene anchors whenever `shot.sfx_cues` is empty.
"""

from __future__ import annotations

from ..schema.episode import HydraEpisodeSpec, MusicCueSpec, MusicMood, ShotSpec

DEFAULT_ACE_STEP_PROMPTS: dict[MusicMood, str] = {
    "tragic_piano": (
        "cinematic solo felt piano with delicate mournful cello pad, 66 BPM, D minor, melancholic, "
        "intimate film score, sparse emotional notes, instrumental only, no vocals, no drums"
    ),
    "warm_acoustic": (
        "warm fingerstyle acoustic guitar and soft chamber strings, 84 BPM, G major, gentle sunlit "
        "family morning mood, heartwarming indie film soundtrack, instrumental only, no vocals"
    ),
    "dark_suspense": (
        "dark crime thriller score, low bowed double bass drone, subtle tense cello tremolo and sparse "
        "prepared piano pulse, 74 BPM, C minor, ominous underworld tension, instrumental only, no vocals"
    ),
    "crisis_thriller": (
        "urgent cinematic suspense riser, fast staccato strings ostinato and sub-bass heartbeat pulse, "
        "128 BPM, minor key, imminent collision danger, high tension film score, instrumental only, no vocals"
    ),
    "silent_tension": (
        "minimalist eerie cold ambient wind pad with distant hollow harmonic resonance, 60 BPM, "
        "aftermath desolation, ultra sparse atmospheric texture, instrumental only, no vocals"
    ),
    "emotional_hook": (
        "soaring emotional East Asian drama cliffhanger score, expressive solo cello melody building "
        "with warm piano arpeggios and lush string swell, 76 BPM, A minor, deep longing, instrumental only"
    ),
}


def classify_shot_mood(shot: ShotSpec, *, is_final_shot: bool = False) -> MusicMood:
    blob = f"{shot.emotion} {shot.blocking_and_action} {shot.scene_id}".lower()
    if is_final_shot and any(k in blob for k in ("深情", "呼唤", "悬念", "泪", "握住", "醒")):
        return "emotional_hook"
    if any(k in blob for k in ("惊骇", "惊恐", "急喊", "哭喊", "猛打方向盘", "急刹")):
        return "crisis_thriller"
    if shot.framing == "empty" and any(k in blob for k in ("死寂", "凄凉", "碎玻璃", "事故", "wreck")):
        return "silent_tension"
    if any(k in blob for k in ("阴鸷", "狠辣", "威胁", "凝重", "黑钱", "严词", "boss", "暗调")):
        return "dark_suspense"
    if any(k in blob for k in ("凄楚", "绝望", "悲怆", "昏迷", "病枕", "重症")):
        return "tragic_piano"
    if any(k in blob for k in ("温馨", "欢快", "宠溺", "幸福", "温情", "安抚", "早餐", "出游")):
        return "warm_acoustic"
    return "emotional_hook" if is_final_shot else "tragic_piano"


def infer_shot_sfx_cues(shot: ShotSpec) -> list[str]:
    if shot.sfx_cues:
        return list(shot.sfx_cues)
    blob = f"{shot.scene_id} {shot.blocking_and_action} {shot.emotion}".lower()
    cues: list[str] = []
    if any(k in blob for k in ("重症", "监护", "病床", "icu")) and not any(
        ex in blob for ex in ("走廊", "corridor", "后街", "车内")
    ):
        cues.append("icu_monitor")
    if any(k in blob for k in ("放下手中茶盏", "搁回", "茶盏")):
        cues.append("teacup_set")
    if any(k in blob for k in ("猛打方向盘", "急刹", "抓紧扶手")):
        cues.append("tire_screech")
    if any(k in blob for k in ("扑身", "扑向", "惊恐睁大", "撕心哭喊", "撞击")) and "suv" in blob:
        cues.append("crash_impact")
    if any(k in blob for k in ("碎玻璃", "寒风", "警示光斑", "wreck")):
        cues.append("wind_siren")
    return cues


def plan_episode_music_and_sfx(spec: HydraEpisodeSpec) -> HydraEpisodeSpec:
    """Populate multi-act `music_cues` and diegetic `sfx_cues` if not already specified."""
    updated = spec.model_copy(deep=True)
    if not updated.shots:
        return updated

    for shot in updated.shots:
        if not shot.sfx_cues:
            shot.sfx_cues = infer_shot_sfx_cues(shot)

    if updated.music_cues:
        for cue in updated.music_cues:
            if not cue.prompt:
                cue.prompt = DEFAULT_ACE_STEP_PROMPTS[cue.mood]
        return updated

    n_shots = len(updated.shots)
    mood_per_shot = [
        classify_shot_mood(s, is_final_shot=(idx == n_shots - 1))
        for idx, s in enumerate(updated.shots)
    ]

    # Merge contiguous shots sharing the same mood into unified musical acts
    spans: list[tuple[int, int, MusicMood]] = []
    for idx, mood in enumerate(mood_per_shot):
        if spans and spans[-1][2] == mood:
            spans[-1] = (spans[-1][0], idx, mood)
        else:
            spans.append((idx, idx, mood))

    cues: list[MusicCueSpec] = []
    for c_idx, (st_i, en_i, mood) in enumerate(spans, start=1):
        next_mood = spans[c_idx][2] if c_idx < len(spans) else None
        hard_cut = mood == "crisis_thriller" and next_mood == "silent_tension"
        fade_in = 0.25 if mood == "crisis_thriller" else 0.65
        fade_out = 0.06 if hard_cut else (1.1 if c_idx == len(spans) else 0.75)
        gain_db = -2.5 if mood == "silent_tension" else (1.5 if mood in ("crisis_thriller", "emotional_hook") else 0.0)
        cues.append(
            MusicCueSpec(
                id=f"bgm_act_{c_idx:02d}_{mood}",
                start_shot_id=updated.shots[st_i].id,
                end_shot_id=updated.shots[en_i].id,
                mood=mood,
                prompt=DEFAULT_ACE_STEP_PROMPTS[mood],
                fade_in_sec=fade_in,
                fade_out_sec=fade_out,
                hard_cut_out=hard_cut,
                gain_db=gain_db,
            )
        )

    updated.music_cues = cues
    return updated
