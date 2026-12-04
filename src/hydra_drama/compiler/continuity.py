"""Bounded frame-carry planner (`max_carry_hops <= 2`) preventing cumulative yellow color burn."""

from __future__ import annotations

from ..schema.episode import HydraEpisodeSpec, ShotSpec


def plan_episode_continuity(spec: HydraEpisodeSpec, *, max_carry_hops: int = 2) -> HydraEpisodeSpec:
    """Enforce bounded carry chains across an episode.

    A shot may use `bounded_carry` from the immediately preceding shot ONLY when:
    1. `max_carry_hops > 0` and current hop count `< max_carry_hops`;
    2. Both shots are in the exact same `scene_id`;
    3. Both shots share the exact same visible `character_ids` and `framing`;
    4. The shot explicitly requested `bounded_carry` (or share a multi-segment split).
    Otherwise it resets cleanly to `fresh_anchor` (synthesized via Qwen-Image-Edit-2511).
    """
    out = spec.model_copy(deep=True)
    hops = 0
    prev: ShotSpec | None = None

    for shot in out.shots:
        can_carry = (
            prev is not None
            and max_carry_hops > 0
            and hops < max_carry_hops
            and shot.continuity_mode == "bounded_carry"
            and shot.scene_id == prev.scene_id
            and shot.character_ids == prev.character_ids
            and shot.framing == prev.framing
        )
        if can_carry and prev is not None:
            shot.continuity_mode = "bounded_carry"
            shot.carry_from_shot_id = prev.id
            hops += 1
        else:
            shot.continuity_mode = "fresh_anchor"
            shot.carry_from_shot_id = None
            hops = 0
        prev = shot

    return out
