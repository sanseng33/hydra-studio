"""Asset schemas: multi-view character sets, lighting rigs, scene plates, and T8 voices."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ViewType = Literal[
    "closeup_front",
    "closeup_3q_left",
    "closeup_3q_right",
    "medium_front",
    "full_body",
    "back_only",
]

FramingType = Literal["ecu", "cu", "mcu", "ms", "mfs", "fs", "ws", "empty"]


class VoiceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    library: str | None = Field(default=None, description="T8 voice library profile name")
    description: str | None = Field(default=None, description="T8 described_voice natural description")
    speaker_tag: str | None = Field(default=None, description="Stable speaker identifier for described_voice")
    language: str = "Chinese"

    @field_validator("library", "description")
    @classmethod
    def _strip_empty(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        return s or None

    def is_configured(self) -> bool:
        return bool(self.library or self.description)


class CharacterSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str = Field(description="Clean human name without meta-parentheticals like （变帅前）")
    character_key: str | None = Field(
        default=None,
        description="Canonical identity group key across wardrobe/state variants (e.g. bai_pu)",
    )
    entity_kind: Literal["human", "non_human_fx"] = "human"
    face_hair_anchor: str = Field(
        default="",
        description="Full untruncated facial features, age, skin tone, and hairstyle lock",
    )
    upper_garment_anchor: str = Field(
        default="",
        description="Plain unadorned upper garment/collar/shoulder lock (kept even in CU/MCU shots)",
    )
    lower_garment_anchor: str = Field(
        default="",
        description="Lower garment and footwear lock (included in MS/MFS/FS/WS shots)",
    )
    signature_prop: str = ""
    voice: VoiceSpec | None = None
    views: dict[ViewType, str] = Field(default_factory=dict)
    legacy_ref_image: str | None = None
    arcface_centroid: list[float] | None = None

    def select_best_view_type(
        self,
        framing: FramingType,
        camera_angle: str = "",
        *,
        hidden_face: bool = False,
    ) -> ViewType:
        """Select the angle- and scale-matched reference view to eliminate 2.5x tiny-crop upscaling."""
        if hidden_face or re.search(r"背影|背面|后脑|back", camera_angle, re.IGNORECASE):
            return "back_only"
        if re.search(r"过肩|侧拍|四分之三|45度|左前|left|ots", camera_angle, re.IGNORECASE):
            return "closeup_3q_left"
        if re.search(r"右前|右侧|right", camera_angle, re.IGNORECASE):
            return "closeup_3q_right"
        if framing in ("ecu", "cu", "mcu"):
            return "closeup_front"
        if framing == "ms":
            return "medium_front"
        return "full_body"

    def resolve_view_asset(
        self,
        framing: FramingType,
        camera_angle: str = "",
        *,
        hidden_face: bool = False,
    ) -> tuple[ViewType, str | None]:
        preferred = self.select_best_view_type(framing, camera_angle, hidden_face=hidden_face)
        fallback_chain: tuple[ViewType, ...] = (
            preferred,
            "closeup_front",
            "medium_front",
            "full_body",
            "closeup_3q_left",
            "closeup_3q_right",
            "back_only",
        )
        for vt in fallback_chain:
            if self.views.get(vt):
                return vt, self.views[vt]
        return preferred, self.legacy_ref_image

    def appearance_description(self, framing: FramingType, *, hidden_face: bool = False) -> str:
        """Build complete untruncated appearance lock tailored to shot scale without dropping collars."""
        parts: list[str] = []
        if not hidden_face and self.face_hair_anchor:
            parts.append(self.face_hair_anchor.strip("，。 "))
        elif hidden_face and self.face_hair_anchor:
            # Keep hair/build cues without forcing visible front facial features
            parts.append("人物背面入画，面部不露")
        if self.upper_garment_anchor:
            parts.append(self.upper_garment_anchor.strip("，。 "))
        if framing in ("ms", "mfs", "fs", "ws") and self.lower_garment_anchor:
            parts.append(self.lower_garment_anchor.strip("，。 "))
        return "，".join(p for p in parts if p)


class LightingRig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_of_day: Literal["day", "dusk", "night", "interior_controlled"] = "interior_controlled"
    primary_light: str = Field(
        default="写实室内环境光，主辅光层次自然克制",
        description="Single canonical scene light description; never mixed with contradictory canned daylight",
    )
    color_temp_kelvin: int | None = Field(default=None, ge=1800, le=12000)
    mood_contrast: Literal["low_key_dark", "natural_balanced", "high_key_bright"] = "natural_balanced"


class SceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    environment_anchor: str = Field(
        description="Clean architectural and spatial description with zero embedded dialogue or meta tags"
    )
    lighting_rig: LightingRig = Field(default_factory=LightingRig)
    plate_image: str | None = Field(
        default=None,
        description="9:16 clean person-free, text-free background plate PNG path or asset URI",
    )
