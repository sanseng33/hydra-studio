"""Content-addressed DAG manifest for deterministic incremental runs across stages."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

StageName = Literal[
    "s0_assets",
    "s2_speech",
    "s3_keyframe",
    "s3_tail_anchor",
    "s4_render",
    "s5_qa",
    "s6_master",
]
StageStatus = Literal["pending", "ok", "failed", "skipped"]


def compute_stage_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ArtifactRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: StageName
    item_id: str
    input_digest: str
    status: StageStatus = "pending"
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    attempts: int = 0
    error: str | None = None
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str
    episode: int
    records: dict[str, ArtifactRecord] = Field(default_factory=dict)

    @staticmethod
    def record_key(stage: StageName, item_id: str) -> str:
        return f"{stage}:{item_id}"

    def is_fresh(self, stage: StageName, item_id: str, input_digest: str) -> bool:
        rec = self.records.get(self.record_key(stage, item_id))
        if not rec or rec.status != "ok" or rec.input_digest != input_digest:
            return False
        return not (rec.artifact_path and not Path(rec.artifact_path).exists())

    def upsert(self, record: ArtifactRecord) -> None:
        record.updated_at = datetime.now(UTC).isoformat()
        self.records[self.record_key(record.stage, record.item_id)] = record

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load_or_create(cls, path: str | Path, *, project_id: str, episode: int) -> RunManifest:
        p = Path(path)
        if p.exists():
            return cls.model_validate_json(p.read_text(encoding="utf-8"))
        return cls(project_id=project_id, episode=episode)
