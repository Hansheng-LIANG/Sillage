"""Typed WorldSpec v0 schema for Code-as-World Data Infra."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from .structure import FloorSpec, RegionSpec, AnchorSpec, Point, check_polygon
import re


class WorldMeta(BaseModel):
    world_id: str
    schema_version: str = "0.2.0"
    seed: int = 0
    domain: Literal["indoor", "outdoor", "hybrid"] = "indoor"
    theme: str = "residential"
    building_archetype: str = "corridor_suite"
    num_floors: int = Field(default=1, ge=1, le=60)
    streaming_enabled: bool = False
    tags: list[str] = Field(default_factory=list)


class RoomSpec(BaseModel):
    room_id: str
    room_type: str
    bounds_xy: tuple[tuple[float, float], tuple[float, float]]
    polygon: list[Point] | None = None

    @model_validator(mode="after")
    def geometry(self):
        (x, y), (u, v) = self.bounds_xy
        if x >= u or y >= v or self.ceiling_height <= 0:
            raise ValueError("Invalid room dimensions")
        if self.polygon and check_polygon(self.polygon) != ((x, u), (y, v)):
            raise ValueError("Polygon and bounds disagree")
        return self

    floor_index: int = 0
    elevation_z: float = 0.0
    ceiling_height: float = 3.0
    floor_material: str = "default/concrete"
    wall_material: str = "default/plaster"
    style: str = "modern"
    density: Literal["sparse", "normal", "cluttered"] = "normal"
    allowed_asset_sources: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class OpeningSpec(BaseModel):
    opening_id: str
    connects: tuple[str, str]
    center_xy: tuple[float, float]
    width_m: float = Field(gt=0.4)
    height_m: float = Field(default=2.2, gt=1.0)
    automatic: bool = False
    hinge_side: Literal["left", "right"] = "left"
    initial_angle_deg: float = Field(default=0, ge=-105, le=105)
    damping: float = Field(default=3, ge=0)
    door_mode: Literal["none", "open", "ajar", "closed_pushable"] = "none"


class ElevationTransitionSpec(BaseModel):
    transition_id: str
    kind: Literal["stairs", "ramp"] = "stairs"
    from_room: str
    to_room: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    width_m: float = Field(default=1.4, gt=0.5)
    step_height_m: float = Field(default=0.20, gt=0.0, le=0.25)
    num_steps: int = Field(default=2, ge=1)
    stair_shape: Literal["straight", "L_landing", "U_landing"] = "straight"
    floor_cutout_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    include_guardrails: bool = True


class ElevatorCoreSpec(BaseModel):
    """Multi-floor vertical elevator shaft, hall doors, and movable cabin specification."""

    elevator_id: str
    kind: Literal["passenger", "freight", "hospital"] = "passenger"
    shaft_bounds_xy: tuple[tuple[float, float], tuple[float, float]]
    door_side: Literal["N", "S", "E", "W"] = "S"
    door_width_m: float = Field(default=1.10, gt=0.6, le=2.4)
    door_height_m: float = Field(default=2.15, gt=1.8, le=2.8)
    floor_indices: list[int] = Field(default_factory=lambda: [0, 1])
    room_ids_by_floor: dict[int, str] = Field(default_factory=dict)
    initial_floor: int = 0
    speed_mps: float = Field(default=1.4, gt=0.2, le=4.0)
    fault_mode: Literal[
        "normal", "jammed_half_open", "stalled_between_floors", "power_off"
    ] = "normal"
    fault_floor: int | None = None


class StructureSpec(BaseModel):
    floors: list[FloorSpec] = Field(default_factory=list)
    regions: list[RegionSpec] = Field(default_factory=list)
    anchors: list[AnchorSpec] = Field(default_factory=list)
    min_clearance_m: float = Field(default=0.85, gt=0.4)
    # Aligned with S10 v7/v8 locomotion training friction (static/dynamic = 2.0)
    default_floor_friction_static: float = 2.0
    default_floor_friction_dynamic: float = 2.0
    rooms: list[RoomSpec] = Field(default_factory=list)
    openings: list[OpeningSpec] = Field(default_factory=list)
    elevation_transitions: list[ElevationTransitionSpec] = Field(default_factory=list)
    elevators: list[ElevatorCoreSpec] = Field(default_factory=list)


class PropSpec(BaseModel):
    prop_id: str
    category: str
    room_id: str
    asset_id: str | None = None
    placement: Literal[
        "explicit",
        "against_wall",
        "center_room",
        "on_surface",
        "blocking_corridor_partial",
    ] = "against_wall"
    pose_xyz_yaw: tuple[float, float, float, float] | None = None
    parent_prop_id: str | None = None
    group_id: str | None = None
    allowed_sources: list[str] = Field(default_factory=list)
    physics_mode: Literal["static", "dynamic_pushable", "articulated"] = "static"
    mass_kg: float | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class ActorSpec(BaseModel):
    actor_id: str
    source: Literal["isaac_people", "mixamo"] = "isaac_people"
    asset_id: str | None = None
    behavior: Literal["patrol", "cross_path", "stop_in_doorway", "social_orca"] = (
        "social_orca"
    )
    animation: Literal["walk", "idle", "wave", "look_around", "sit"] = "walk"
    floor_index: int = 0
    elevation_z: float = 0.0
    initial_yaw_rad: float | None = None
    transit_zone: str | None = None
    transit_facility_id: str | None = None
    transit_from_floor: int | None = None
    transit_to_floor: int | None = None
    home_room_id: str | None = None
    avoid_robot: bool = True
    speed_mps: float = Field(default=1.0, ge=0.0, le=3.0)
    waypoints_xy: list[tuple[float, float]] = Field(default_factory=list)
    waypoints_xyz: list[tuple[float, float, float]] = Field(default_factory=list)
    role: str | None = None
    routine: list[dict[str, Any]] = Field(default_factory=list)
    dwell_by_wp: dict[int, float] = Field(default_factory=dict)
    activity_by_wp: dict[int, str] = Field(default_factory=dict)


class LightingDisturbanceSpec(BaseModel):
    hdri_asset: str | None = None
    sun_azimuth_deg: float = 180.0
    sun_elevation_deg: float = 45.0
    sun_intensity: float = 2000.0
    exposure_ev: float = 0.0
    flicker_rooms: list[str] = Field(default_factory=list)


class SmokeDustZoneSpec(BaseModel):
    zone_id: str
    vdb_asset: str = "openvdb/smoke2.vdb"
    center_xyz: tuple[float, float, float]
    scale_xyz: tuple[float, float, float] = (2.0, 2.0, 2.0)
    density: float = Field(default=0.4, ge=0.0, le=2.0)
    depth_beta: float = Field(default=0.3, ge=0.0)


class OcclusionSpec(BaseModel):
    occlusion_id: str
    kind: Literal["hanging_curtain", "partial_barrier", "lens_smudge"] = (
        "hanging_curtain"
    )
    anchor_xyz: tuple[float, float, float] = (0.0, 0.0, 2.0)
    coverage_ratio: float = Field(default=0.3, ge=0.0, le=1.0)


class PhysicsForceSpec(BaseModel):
    event_id: str
    kind: Literal[
        "base_impulse", "sustained_wind", "friction_patch", "loose_debris"
    ] = "base_impulse"
    trigger_time_s: float | None = None
    force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    body: str | None = None
    point: tuple[float, float, float] | None = None
    frame: Literal["body", "world"] = "body"
    profile: Literal["constant", "sine"] = "constant"
    duration_s: float = Field(default=0.25, gt=0)
    bounds_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    bounds_z: tuple[float, float] | None = None
    floor_index: int | None = None
    room_id: str | None = None
    friction_static: float | None = None
    friction_dynamic: float | None = None


class SpatialFieldSpec(BaseModel):
    """Unified environment-intrinsic 3D spatial disturbance field bound to a floor & architectural unit."""

    field_id: str
    channel: Literal[
        "wind_force",
        "surface_friction",
        "smoke_diffusion",
        "window_glare",
        "room_flicker",
        "flood_water",
        "fire_glow",
        "power_circuit",
        "char_decal",
        "emergency_light",
        "thermal_fire",
        "acoustic_source",
    ]
    floor_index: int = 0
    host_unit_id: str  # room_id, opening_id, or elevator/stair shaft id
    bounds_xyz: tuple[tuple[float, float, float], tuple[float, float, float]]
    polygon_xy: list[tuple[float, float]] | None = None
    gate_opening_ids: list[str] = Field(default_factory=list)
    active_window_s: tuple[float, float] | None = None
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_spatial_polygon(self):
        if self.polygon_xy is not None:
            (px_lo, px_hi), (py_lo, py_hi) = check_polygon(self.polygon_xy)
            (b0x, b0y, _b0z), (b1x, b1y, _b1z) = self.bounds_xyz
            lo_x, hi_x = min(float(b0x), float(b1x)), max(float(b0x), float(b1x))
            lo_y, hi_y = min(float(b0y), float(b1y)), max(float(b0y), float(b1y))
            if px_hi < lo_x - 0.05 or px_lo > hi_x + 0.05 or py_hi < lo_y - 0.05 or py_lo > hi_y + 0.05:
                raise ValueError(
                    f"SpatialFieldSpec {self.field_id} polygon_xy bbox ({px_lo}..{px_hi}, {py_lo}..{py_hi}) conflicts with bounds_xyz {self.bounds_xyz}"
                )
        return self


class DisturbanceSpec(BaseModel):
    lighting: LightingDisturbanceSpec = Field(default_factory=LightingDisturbanceSpec)
    smoke_dust: list[SmokeDustZoneSpec] = Field(default_factory=list)
    occlusions: list[OcclusionSpec] = Field(default_factory=list)
    physics_forces: list[PhysicsForceSpec] = Field(default_factory=list)
    spatial_fields: list[SpatialFieldSpec] = Field(default_factory=list)
    hazard_dag: dict[str, Any] | None = None


class WorldSpec(BaseModel):
    """Canonical declarative specification for a compiled OpenUSD World Bundle."""

    meta: WorldMeta
    structure: StructureSpec
    props: list[PropSpec] = Field(default_factory=list)
    actors: list[ActorSpec] = Field(default_factory=list)
    disturbances: DisturbanceSpec = Field(default_factory=DisturbanceSpec)

    @model_validator(mode="after")
    def references(self):
        st = self.structure
        rooms = {r.room_id for r in st.rooms}
        props = {p.prop_id for p in self.props}
        if not rooms or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*", self.meta.world_id
        ):
            raise ValueError("Missing rooms or invalid world id")
        for items, field in [
            (st.rooms, "room_id"),
            (st.openings, "opening_id"),
            (self.props, "prop_id"),
            (st.elevation_transitions, "transition_id"),
            (st.elevators, "elevator_id"),
            (self.actors, "actor_id"),
            (st.anchors, "anchor_id"),
            (st.regions, "region_id"),
            (st.floors, "floor_id"),
        ]:
            ids = [getattr(x, field) for x in items]
            if len(set(ids)) != len(ids) or any(
                not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", x) for x in ids
            ):
                raise ValueError(f"Duplicate or invalid {field}")
        for op in st.openings:
            if op.automatic and (
                op.door_mode != "closed_pushable" or "exterior" in op.connects
            ):
                raise ValueError(
                    f"Automatic door {op.opening_id} requires an interior hinged leaf"
                )
            if len(set(op.connects)) != 2 or set(op.connects) - rooms - {"exterior"}:
                raise ValueError(f"Invalid opening {op.opening_id}")
        for t in st.elevation_transitions:
            if {t.from_room, t.to_room} - rooms or t.from_room == t.to_room:
                raise ValueError(t.transition_id)
        if self.meta.schema_version.startswith("0.3"):
            from .structure import validate_layout

            validate_layout(st)
        for p in self.props:
            if p.room_id not in rooms or (
                p.placement == "on_surface"
                and p.parent_prop_id not in props - {p.prop_id}
            ):
                raise ValueError(p.prop_id)
        if any(a.room_id not in rooms for a in st.anchors):
            raise ValueError("Unknown anchor room")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> WorldSpec:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(
                self.model_dump(mode="json"), sort_keys=False, allow_unicode=True
            ),
            encoding="utf-8",
        )
