"""Compile-time ground-truth manifest schema emitted alongside every World Bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ObjectGroundTruth(BaseModel):
    object_id: str
    prim_path: str
    asset_id: str
    category: str
    room_id: str
    pose_xyz: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    canonical_front_w: tuple[float, float, float]
    aabb_min: tuple[float, float, float]
    aabb_max: tuple[float, float, float]
    physics_mode: str
    attributes: dict[str, Any] = Field(default_factory=dict)


class RoomTopologyNode(BaseModel):
    room_id: str
    room_type: str
    neighbors: list[str] = Field(default_factory=list)
    safe_spawn_xyz: list[tuple[float, float, float]] = Field(default_factory=list)


class VerificationReport(BaseModel):
    physx_settle_passed: bool | None = None
    bodies: dict[str, Any] = Field(default_factory=dict)
    max_object_drift_m: float = 0.0
    connectivity_ratio: float = 0.0
    vlm_score: float | None = None
    vlm_notes: str = ""


class WorldManifest(BaseModel):
    world_id: str
    schema_version: str = "0.1.0"
    spec_sha256: str
    compiled_at: str
    usd_root: str = "world.usda"
    layers: list[str] = Field(
        default_factory=lambda: [
            "01_architecture.usd",
            "02_interactive_props.usd",
            "03_dynamic_actors.usd",
            "04_disturbance_env.usda",
            "05_physics_overrides.usda",
        ]
    )
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    components: list[list[str]] = Field(default_factory=list)
    rooms: list[RoomTopologyNode] = Field(default_factory=list)
    objects: list[ObjectGroundTruth] = Field(default_factory=list)
    verification: VerificationReport = Field(default_factory=VerificationReport)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> WorldManifest:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
