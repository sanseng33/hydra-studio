"""Canonical HydraEpisodeSpec v1 schema enforcing audio-visual & negative-prompt invariants."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .assets import CharacterSpec, FramingType, SceneSpec, VoiceSpec

AudioMode = Literal[
    "onscreen_dialogue",
    "alternating_dialogue",
    "offscreen_vo",
    "ambient_silent",
]

ContinuityMode = Literal["fresh_anchor", "bounded_carry"]

TwoShotStaging = Literal[
    "auto",
    "ots_left_to_right",
    "ots_right_to_left",
    "diagonal_depth",
    "profile_face_to_face",
    "over_bedside",
]

MusicMood = Literal[
    "tragic_piano",
    "warm_acoustic",
    "dark_suspense",
    "crisis_thriller",
    "emotional_hook",
    "silent_tension",
]

DEFAULT_SPARK_FX_BAN = (
    "decorative gold sparks, starbursts, lightning arcs, magic particles, glowing embers, "
    "glowing lines, light streaks on clothing, neon fabric patterns, lens flare burn, yellow flash, "
    "金色火花, 闪电特效, 星芒, 魔法粒子, 发光线条, 黄色闪光, 局部过曝灼烧"
)

DEFAULT_SUBTITLE_UI_BAN = (
    "subtitles, captions, Chinese characters, Hanzi, English letters, watermark, TV logo, HUD, "
    "UI panel, holographic text, speech bubble, 字幕, 汉字, 台标, 水印, 系统面板, 烧录文字"
)

DEFAULT_IDENTITY_DRIFT_BAN = (
    "face morphing, identity swap, deformed hands, extra fingers, chest logo, brand emblem, "
    "anime face, 2D illustration, 换脸, 五官畸变, 胸口印花标志"
)

DEFAULT_STIFF_GAZE_BAN = (
    "looking directly at camera, staring into lens, breaking fourth wall, passport mugshot pose, "
    "news anchor teleprompter stare, frozen mannequin torso, stiff talking head, "
    "直视镜头, 死盯摄像机, 证件照站桩, 僵硬播音念稿"
)

CANONICAL_NEGATIVE_CLAUSES: tuple[str, ...] = (
    DEFAULT_SPARK_FX_BAN,
    DEFAULT_SUBTITLE_UI_BAN,
    DEFAULT_IDENTITY_DRIFT_BAN,
    DEFAULT_STIFF_GAZE_BAN,
)


class DialogueTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    speaker_id: str
    text: str
    delivery: Literal["onscreen", "offscreen_vo", "inner_monologue"] = "onscreen"
    emotion: str = ""
    concurrent_action: str = Field(
        default="",
        description="Physical business, head/body shift, prop interaction & eye-line change performed WHILE speaking",
    )
    listener_reaction: str = Field(
        default="",
        description="Active listening micro-acting & eye-line reaction of non-speaking on-screen partner",
    )
    voice_override: VoiceSpec | None = None
    pre_pause_sec: float | None = Field(default=None, ge=0.0)
    measured_take_sec: float | None = Field(default=None, gt=0.0)
    resolved_start_sec: float | None = Field(default=None, ge=0.0)
    resolved_end_sec: float | None = Field(default=None, gt=0.0)
    take_wav_path: str | None = None

    @field_validator("text")
    @classmethod
    def _clean_dialogue_text(cls, v: str) -> str:
        # Remove outer quotation marks that H3 tends to paint literally as subtitles
        cleaned = v.strip().strip("“”\"'「」『』")
        if not cleaned:
            raise ValueError("DialogueTurn.text cannot be empty after stripping quotes")
        return cleaned


class ResolvedTimeline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fps: int = Field(default=24, ge=1)
    raw_required_sec: float = Field(gt=0.0)
    target_frames: int = Field(ge=5)
    grid_duration_sec: float = Field(gt=0.0)
    timing_source: Literal["estimated_pre_tts", "measured_t8_takes"] = "estimated_pre_tts"
    master_shot_wav_path: str | None = None

    @model_validator(mode="after")
    def _validate_h3_grid_invariant(self) -> ResolvedTimeline:
        if (self.target_frames - 5) % 17 != 0:
            raise ValueError(
                f"target_frames={self.target_frames} violates MiniMax H3 17k+5 latent frame grid"
            )
        expected_sec = round(self.target_frames / float(self.fps), 6)
        if abs(self.grid_duration_sec - expected_sec) > 1e-4:
            raise ValueError(
                f"grid_duration_sec={self.grid_duration_sec} does not match target_frames/fps={expected_sec}"
            )
        return self


class ShotSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    episode: int = Field(default=1, ge=1)
    shot_no: int = Field(ge=1)
    sub_index: int = Field(default=0, ge=0)
    scene_id: str
    framing: FramingType = "ms"
    camera_angle: str = "平视"
    camera_move: str = "固定机位"
    character_ids: list[str] = Field(
        default_factory=list,
        description="On-screen human characters ordered by prominence (max 2 bound to <Subject 1..2>)",
    )
    hidden_face_ids: list[str] = Field(default_factory=list)
    offscreen_entry_ids: list[str] = Field(
        default_factory=list,
        description="Characters NOT visible in opening keyframe who enter mid-shot (require <Picture 2..3> ref card)",
    )
    blocking_and_action: str = Field(
        description="Single coherent physical action & micro-acting, free of meta labels or negated bans"
    )
    eyeline_target: str = Field(
        default="",
        description="Explicit cinema fourth-wall eye-line target (interpersonal partner gaze or 15-35 deg off-lens target)",
    )
    two_shot_staging: TwoShotStaging = Field(
        default="auto",
        description=(
            "3D-consistent vertical 9:16 two-person staging mode: "
            "ots_left_to_right / ots_right_to_left (over-the-shoulder, foreground rear-3/4 blurred edge), "
            "diagonal_depth (foreground turned 75-90 deg inward toward background facing 20-35 deg straight at foreground), "
            "profile_face_to_face (true 75-90 deg opposing profiles), or over_bedside (seated/standing looking clearly down at lying partner)"
        ),
    )
    lighting_override: str = Field(
        default="",
        description="Optional shot-local motivated light (e.g. phone screen glow on face when character present)",
    )
    emotion: str = ""
    sfx_cues: list[str] = Field(default_factory=list)
    subtitle_overlays: list[str] = Field(
        default_factory=list,
        description="Post-production text overlays / SRT cards; never injected into diffusion prompt",
    )
    dialogue_turns: list[DialogueTurn] = Field(default_factory=list)
    continuity_mode: ContinuityMode = "fresh_anchor"
    carry_from_shot_id: str | None = None
    spatial_anchor_from_shot_id: str | None = Field(
        default=None,
        description=(
            "Reuse an earlier shot's verified Stage 3 keyframe as <Picture 1> spatial reference so "
            "same-room/same-car cutbacks preserve exact furniture, seating layout, lighting, and props"
        ),
    )
    nominal_duration_sec: float = Field(default=4.0, gt=0.0)
    edit_trim_head_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Stage 6 NLE Trim-on-Action: trim stiff opening seconds before visual cut-in",
    )
    edit_trim_tail_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=3.0,
        description="Stage 6 NLE Trim-on-Action: trim dead tail seconds before visual cut-out",
    )
    audio_lead_in_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=1.5,
        description="Stage 6 J-cut: start this shot's audio N seconds BEFORE its visual cut-in",
    )
    audio_trail_out_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=1.5,
        description="Stage 6 L-cut: trail this shot's audio N seconds AFTER its visual cut-out",
    )
    seed: int = Field(ge=0)
    negative_constraints: list[str] = Field(
        default_factory=lambda: list(CANONICAL_NEGATIVE_CLAUSES)
    )
    timeline: ResolvedTimeline | None = None

    @field_validator(
        "blocking_and_action",
        "eyeline_target",
        "lighting_override",
        "camera_angle",
        "camera_move",
    )
    @classmethod
    def _reject_lenticular_brackets(cls, v: str) -> str:
        if "【" in v or "】" in v:
            raise ValueError(f"Visual prompt field contains forbidden bracket tag 【/】: {v!r}")
        return v.strip()

    @model_validator(mode="after")
    def _validate_shot_consistency(self) -> ShotSpec:
        has_face_cue = (
            "角色脸上" in self.lighting_override or "人物脸上" in self.lighting_override
        )
        if not self.character_ids and self.framing != "empty" and has_face_cue:
            raise ValueError(
                f"Shot {self.id} has no on-screen characters but specifies face lighting override: "
                f"{self.lighting_override!r}"
            )
        return self

    @property
    def visible_speaking_character_ids(self) -> list[str]:
        visible = set(self.character_ids) - set(self.hidden_face_ids)
        speakers: list[str] = []
        for turn in self.dialogue_turns:
            if (
                turn.delivery == "onscreen"
                and turn.speaker_id in visible
                and turn.speaker_id not in speakers
            ):
                speakers.append(turn.speaker_id)
        return speakers

    @property
    def audio_mode(self) -> AudioMode:
        """Deterministically route every shot to one of Hydra's 4 canonical audio-visual modes."""
        if not self.dialogue_turns:
            return "ambient_silent"
        onscreen_speakers = self.visible_speaking_character_ids
        if not onscreen_speakers:
            return "offscreen_vo"
        if len(onscreen_speakers) == 1:
            return "onscreen_dialogue"
        return "alternating_dialogue"

    def compiled_negative_prompt(self) -> str:
        seen: list[str] = []
        for item in (*CANONICAL_NEGATIVE_CLAUSES, *self.negative_constraints):
            clause = item.strip().strip("，。,;")
            if clause and clause not in seen:
                seen.append(clause)
        return ", ".join(seen)


class MusicCueSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    start_shot_id: str
    end_shot_id: str
    mood: MusicMood = "warm_acoustic"
    prompt: str = Field(
        default="",
        description="English instrumental style/BPM/key tags for ACE-Step 1.5 when no local stem overrides",
    )
    fade_in_sec: float = Field(default=0.6, ge=0.0, le=5.0)
    fade_out_sec: float = Field(default=1.0, ge=0.0, le=6.0)
    hard_cut_out: bool = Field(
        default=False,
        description="Abrupt dramatic stop at end of cue (e.g. crash impact) without slow fade-out",
    )
    gain_db: float = Field(default=0.0, ge=-24.0, le=12.0)
    audio_path: str | None = None


class HydraEpisodeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["hydra.episode/v1"] = "hydra.episode/v1"
    project_id: str
    title: str
    style_preset: str = "真人实拍都市短剧质感，自然真实肤质，电影级克制布光，竖屏9:16摄影"
    episode: int = Field(default=1, ge=1)
    characters: dict[str, CharacterSpec] = Field(default_factory=dict)
    scenes: dict[str, SceneSpec] = Field(default_factory=dict)
    shots: list[ShotSpec] = Field(default_factory=list)
    music_cues: list[MusicCueSpec] = Field(default_factory=list)
    import_warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_references(self) -> HydraEpisodeSpec:
        seen_ids: set[str] = set()
        for shot in self.shots:
            if shot.id in seen_ids:
                raise ValueError(f"Duplicate shot id: {shot.id}")
            seen_ids.add(shot.id)
            if shot.scene_id not in self.scenes:
                raise ValueError(f"Shot {shot.id} references unknown scene_id={shot.scene_id!r}")
            for cid in shot.character_ids:
                if cid not in self.characters:
                    raise ValueError(f"Shot {shot.id} references unknown character_id={cid!r}")
                if self.characters[cid].entity_kind != "human":
                    raise ValueError(
                        f"Shot {shot.id} binds non-human entity {cid!r} in character_ids; "
                        "non-human FX must not be bound as human <Subject> anchors"
                    )
            for turn in shot.dialogue_turns:
                if turn.speaker_id not in self.characters:
                    raise ValueError(
                        f"Shot {shot.id} turn {turn.index} references unknown speaker_id={turn.speaker_id!r}"
                    )
        shot_order = {shot.id: i for i, shot in enumerate(self.shots)}
        for shot in self.shots:
            if shot.carry_from_shot_id and shot.carry_from_shot_id not in seen_ids:
                raise ValueError(
                    f"Shot {shot.id} carry_from_shot_id={shot.carry_from_shot_id!r} does not exist in episode"
                )
            if shot.spatial_anchor_from_shot_id:
                if shot.spatial_anchor_from_shot_id not in seen_ids:
                    raise ValueError(
                        f"Shot {shot.id} spatial_anchor_from_shot_id={shot.spatial_anchor_from_shot_id!r} "
                        "does not exist in episode"
                    )
                if shot_order[shot.spatial_anchor_from_shot_id] >= shot_order[shot.id]:
                    raise ValueError(
                        f"Shot {shot.id} spatial_anchor_from_shot_id={shot.spatial_anchor_from_shot_id!r} "
                        "must reference an earlier shot"
                    )
        for cue in self.music_cues:
            if cue.start_shot_id not in shot_order or cue.end_shot_id not in shot_order:
                raise ValueError(
                    f"MusicCue {cue.id} references unknown shot range {cue.start_shot_id}..{cue.end_shot_id}"
                )
            if shot_order[cue.start_shot_id] > shot_order[cue.end_shot_id]:
                raise ValueError(
                    f"MusicCue {cue.id} has start_shot_id={cue.start_shot_id} after end_shot_id={cue.end_shot_id}"
                )
        return self

    def resolve_speaker_voice(self, speaker_id: str, turn: DialogueTurn | None = None) -> VoiceSpec | None:
        if turn and turn.voice_override and turn.voice_override.is_configured():
            return turn.voice_override
        char = self.characters.get(speaker_id)
        if not char:
            return None
        if char.voice and char.voice.is_configured():
            return char.voice
        if char.character_key:
            for sib in self.characters.values():
                if sib.character_key == char.character_key and sib.voice and sib.voice.is_configured():
                    return sib.voice
        return None
