"""Compile-time ground-truth manifest schema emitted alongside every World Bundle."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, Field


def rotation_from_row_matrix4d(
    flat16: Sequence[float],
) -> tuple[tuple[float, float, float, float], tuple[float, float, float]]:
    """Extract scale-free `(quat_wxyz, canonical_front_w)` from a row-vector 4x4 matrix.

    Follows USD `Gf.Matrix4d` row-vector convention where rows 0, 1, 2 are the transformed
    local +X, +Y, +Z basis vectors in world coordinates.
    """
    r0 = [float(flat16[0]), float(flat16[1]), float(flat16[2])]
    r1 = [float(flat16[4]), float(flat16[5]), float(flat16[6])]
    r2 = [float(flat16[8]), float(flat16[9]), float(flat16[10])]

    def _norm(v: list[float]) -> list[float]:
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if n < 1e-12:
            return [1.0, 0.0, 0.0]
        return [v[0] / n, v[1] / n, v[2] / n]

    def _dot(a: list[float], b: list[float]) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def _cross(a: list[float], b: list[float]) -> list[float]:
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    # Orthonormalize basis (Gram-Schmidt) to remove scale/shear cleanly
    ex = _norm(r0)
    proj = _dot(r1, ex)
    ey_raw = [r1[i] - proj * ex[i] for i in range(3)]
    ey = _norm(ey_raw)
    ez = _cross(ex, ey)
    # Preserve handedness if determinant was negative (reflection)
    if _dot(ez, r2) < 0.0:
        ez = [-ez[0], -ez[1], -ez[2]]

    # Column-vector rotation matrix M = R_row^T, so M[i][j] = [ex, ey, ez][j][i]
    m00, m01, m02 = ex[0], ey[0], ez[0]
    m10, m11, m12 = ex[1], ey[1], ez[1]
    m20, m21, m22 = ex[2], ey[2], ez[2]

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = 2.0 * math.sqrt(max(1e-12, trace + 1.0))
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22))
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22))
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11))
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s

    qnorm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qnorm > 1e-12:
        qw, qx, qy, qz = qw / qnorm, qx / qnorm, qy / qnorm, qz / qnorm
    # Canonical sign: keep qw >= 0 when non-zero for deterministic serialization
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz

    quat = (round(qw, 5), round(qx, 5), round(qy, 5), round(qz, 5))
    front = (round(ex[0], 5), round(ex[1], 5), round(ex[2], 5))
    return quat, front


def infer_geometry_stage(spec: Any, objects: Sequence[ObjectGroundTruth] | None = None) -> str:
    """Infer whether a world bundle is intact, live_snapshot, pre_bake_planned, or physx_baked."""
    tags = set(getattr(getattr(spec, "meta", None), "tags", []) or [])
    props = getattr(spec, "props", []) or []
    has_baked = "physx_baked" in tags or any(
        isinstance(getattr(p, "attributes", None), dict) and "baked_matrix" in p.attributes
        for p in props
    )
    if not has_baked and objects:
        has_baked = any("baked_matrix" in o.attributes for o in objects)
    if has_baked:
        return "physx_baked"

    has_planned = "causal_disaster_m5" in tags or any(
        isinstance(getattr(p, "attributes", None), dict) and "bake_impulse_Ns" in p.attributes
        for p in props
    )
    if not has_planned and objects:
        has_planned = any("bake_impulse_Ns" in o.attributes for o in objects)
    if has_planned:
        return "pre_bake_planned"

    if any(t.startswith("l2_from:") for t in tags):
        return "live_snapshot"
    return "intact"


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
    geometry_stage: str | None = None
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
