"""ProcTHOR-inspired data-driven furniture group recipes and receptacle small-object placement.

Key invariants:
- Strict separation between semantic grouping (`group_id`) and physical support
  (`parent_prop_id` / `supported_by`).
- Every floor-standing member is validated against the room's true 2D polygon
  contour (including concave/L-shaped rooms) and interior door sweep zones.
- Receptacle small-object placement is driven by `configs/assets/receptacle_priors.json`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.world_spec import OpeningSpec
from sillage.worldgen.rng import entity_rng
from sillage.worldgen.room_furnisher import furnishing_group

from .geometry_utils import (
    door_sweep_clearance_ok,
    footprint_inside_polygon,
    polygon_area_and_centroid,
)

Point2D = tuple[float, float]


@dataclass(frozen=True)
class GroupMemberSpec:
    """One member inside a reusable FurnitureGroupRecipe."""

    name: str
    category: str
    local_xyz: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    local_yaw_deg: float = 0.0
    material_hint: str | None = None
    mass_kg: float | None = None
    support_member: str | None = None  # Physical support parent within the same group (None for chairs!)
    resource_type: str | None = None   # Optional SimLife contendable resource tag (e.g. "crash_cart")
    movable_by_actor: bool = False
    is_receptacle: bool = False
    receptacle_kind: str | None = None
    probe_impulse_local: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class FurnitureGroupRecipe:
    """Declarative furniture group with relative anchors and clear group-vs-support semantics."""

    recipe_id: str
    room_roles: tuple[str, ...]
    members: tuple[GroupMemberSpec, ...]
    anchor_local_xy: Point2D = (0.0, -1.15)
    anchor_yaw_deg: float = 90.0


HOSPITAL_GROUP_RECIPES: dict[str, FurnitureGroupRecipe] = {
    "exam_desk_group": FurnitureGroupRecipe(
        recipe_id="exam_desk_group",
        room_roles=("clinic_exam",),
        members=(
            GroupMemberSpec(
                "exam_desk", "desk", (0.0, 0.35, 0.0), (1.36, 0.68, 0.75), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="desk",
                resource_type="exam_desk",
            ),
            GroupMemberSpec(
                "doctor_chair", "chair", (0.0, 1.02, 0.002), (0.48, 0.48, 0.88), -90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, 5.6, 0.0),
            ),
            GroupMemberSpec(
                "patient_chair", "chair", (-0.36, -0.36, 0.002), (0.46, 0.46, 0.86), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
            GroupMemberSpec(
                "exam_cabinet", "cabinet", (1.05, 0.35, 0.0), (0.48, 0.48, 0.72), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="cabinet",
            ),
        ),
        anchor_local_xy=(0.25, -0.95),
    ),
    "ward_bed_group": FurnitureGroupRecipe(
        recipe_id="ward_bed_group",
        room_roles=("inpatient_ward",),
        members=(
            GroupMemberSpec(
                "patient_bed", "bed", (0.0, 0.15, 0.0), (1.02, 2.04, 0.74), 0.0,
                material_hint="frost", resource_type="hospital_bed",
            ),
            GroupMemberSpec(
                "bedside_cab", "cabinet", (0.86, 0.62, 0.0), (0.46, 0.46, 0.62), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="cabinet",
            ),
            GroupMemberSpec(
                "vital_mon", "medical_monitor", (-0.82, 0.62, 0.0), (0.52, 0.48, 1.48), 20.0,
                material_hint="frost",
            ),
            GroupMemberSpec(
                "visitor_chair", "chair", (0.88, -0.45, 0.002), (0.46, 0.46, 0.86), 180.0,
                mass_kg=5.5, probe_impulse_local=(5.5, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(0.0, -1.25),
    ),
    "nurse_station_group": FurnitureGroupRecipe(
        recipe_id="nurse_station_group",
        room_roles=("nurse_station",),
        members=(
            GroupMemberSpec(
                "station_counter", "counter", (0.0, 0.45, 0.0), (2.10, 0.68, 1.00), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="counter",
                resource_type="nurse_desk",
            ),
            GroupMemberSpec(
                "nurse_chair", "chair", (-0.35, 1.12, 0.002), (0.48, 0.48, 0.88), -90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, 5.6, 0.0),
            ),
            GroupMemberSpec(
                "shared_crash_cart", "crash_cart", (1.42, 0.10, 0.002), (0.68, 0.50, 0.96), -90.0,
                mass_kg=16.0, resource_type="crash_cart", movable_by_actor=True,
                is_receptacle=True, receptacle_kind="crash_cart",
            ),
        ),
        anchor_local_xy=(0.0, -0.80),
    ),
    "pharmacy_dispense_group": FurnitureGroupRecipe(
        recipe_id="pharmacy_dispense_group",
        room_roles=("pharmacy_lab",),
        members=(
            GroupMemberSpec(
                "dispense_counter", "counter", (0.0, 0.45, 0.0), (1.95, 0.68, 0.96), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="counter",
                resource_type="pharmacy_counter",
            ),
            GroupMemberSpec(
                "pharma_shelf", "bookshelf", (-1.15, 0.45, 0.0), (0.42, 1.40, 1.85), 0.0,
                material_hint="frost",
            ),
            GroupMemberSpec(
                "pharma_chair", "chair", (0.25, -0.35, 0.002), (0.46, 0.46, 0.86), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
        ),
        anchor_local_xy=(0.0, -1.05),
    ),
    "emergency_bay_group": FurnitureGroupRecipe(
        recipe_id="emergency_bay_group",
        room_roles=("emergency_bay",),
        members=(
            GroupMemberSpec(
                "er_bed", "bed", (-0.25, 0.15, 0.0), (1.02, 2.04, 0.74), 0.0,
                material_hint="frost", resource_type="emergency_bed",
            ),
            GroupMemberSpec(
                "er_monitor", "medical_monitor", (-1.05, 0.58, 0.0), (0.52, 0.48, 1.48), 20.0,
                material_hint="frost",
            ),
            GroupMemberSpec(
                "er_crash_cart", "crash_cart", (0.78, 0.25, 0.002), (0.68, 0.50, 0.96), 180.0,
                mass_kg=16.0, resource_type="crash_cart", movable_by_actor=True,
                is_receptacle=True, receptacle_kind="crash_cart",
            ),
        ),
        anchor_local_xy=(0.15, -1.25),
    ),
    "triage_lobby_group": FurnitureGroupRecipe(
        recipe_id="triage_lobby_group",
        room_roles=("triage_lobby",),
        members=(
            GroupMemberSpec(
                "triage_counter", "counter", (-0.25, 0.55, 0.0), (1.90, 0.68, 1.00), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="counter",
                resource_type="triage_desk",
            ),
            GroupMemberSpec(
                "wait_bench", "couch", (0.95, -0.35, 0.0), (0.78, 1.60, 0.84), 180.0,
                material_hint="linen",
            ),
            GroupMemberSpec(
                "lobby_wheelchair", "wheelchair", (-1.15, -0.45, 0.002), (0.68, 0.86, 0.92), 45.0,
                mass_kg=14.0, resource_type="wheelchair", movable_by_actor=True,
            ),
        ),
        anchor_local_xy=(-0.25, -0.95),
    ),
}

OFFICE_LAB_GROUP_RECIPES: dict[str, FurnitureGroupRecipe] = {
    "office_lobby_group": FurnitureGroupRecipe(
        recipe_id="office_lobby_group",
        room_roles=("lobby",),
        members=(
            GroupMemberSpec(
                "reception_desk", "counter", (-0.20, 0.55, 0.0), (2.00, 0.68, 1.00), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="counter",
                resource_type="reception_desk",
            ),
            GroupMemberSpec(
                "lobby_sofa", "couch", (1.05, -0.35, 0.0), (0.82, 1.65, 0.84), 180.0,
                material_hint="denim",
            ),
            GroupMemberSpec(
                "lobby_chair", "chair", (-1.10, -0.45, 0.002), (0.48, 0.48, 0.86), 45.0,
                mass_kg=5.5, resource_type="office_chair", movable_by_actor=True,
                probe_impulse_local=(0.0, -5.6, 0.0),
            ),
        ),
        anchor_local_xy=(-0.20, -0.95),
    ),
    "open_office_group": FurnitureGroupRecipe(
        recipe_id="open_office_group",
        room_roles=("open_office",),
        members=(
            GroupMemberSpec(
                "work_desk_a", "desk", (-0.75, 0.35, 0.0), (1.36, 0.68, 0.75), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="desk",
                resource_type="workstation",
            ),
            GroupMemberSpec(
                "work_chair_a", "chair", (-0.75, 1.02, 0.002), (0.48, 0.48, 0.88), -90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, 5.6, 0.0),
            ),
            GroupMemberSpec(
                "work_desk_b", "desk", (0.78, 0.35, 0.0), (1.36, 0.68, 0.75), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="desk",
            ),
            GroupMemberSpec(
                "work_chair_b", "chair", (0.78, -0.34, 0.002), (0.48, 0.48, 0.88), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
        ),
        anchor_local_xy=(0.0, -1.05),
    ),
    "wet_lab_group": FurnitureGroupRecipe(
        recipe_id="wet_lab_group",
        room_roles=("wet_lab",),
        members=(
            GroupMemberSpec(
                "lab_bench", "counter", (-0.20, 0.45, 0.0), (2.05, 0.72, 0.96), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="counter",
                resource_type="lab_bench",
            ),
            GroupMemberSpec(
                "reagent_cart", "crash_cart", (1.25, 0.15, 0.002), (0.68, 0.50, 0.96), -90.0,
                mass_kg=16.0, resource_type="reagent_cart", movable_by_actor=True,
                is_receptacle=True, receptacle_kind="crash_cart",
            ),
            GroupMemberSpec(
                "lab_stool", "chair", (-0.30, -0.35, 0.002), (0.46, 0.46, 0.84), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
        ),
        anchor_local_xy=(0.0, -1.05),
    ),
    "meeting_room_group": FurnitureGroupRecipe(
        recipe_id="meeting_room_group",
        room_roles=("meeting_room",),
        members=(
            GroupMemberSpec(
                "conf_table", "table", (0.0, 0.25, 0.0), (1.85, 0.95, 0.75), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="table",
                resource_type="meeting_table",
            ),
            GroupMemberSpec(
                "conf_chair_n", "chair", (-0.42, 0.98, 0.002), (0.48, 0.48, 0.86), -90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, 5.6, 0.0),
            ),
            GroupMemberSpec(
                "conf_chair_s", "chair", (0.42, -0.50, 0.002), (0.48, 0.48, 0.86), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
            GroupMemberSpec(
                "conf_cart", "crash_cart", (1.35, 0.20, 0.002), (0.68, 0.50, 0.96), 180.0,
                mass_kg=15.0, resource_type="reagent_cart", movable_by_actor=True,
                is_receptacle=True, receptacle_kind="crash_cart",
            ),
        ),
        anchor_local_xy=(0.0, -1.15),
    ),
    "exec_office_group": FurnitureGroupRecipe(
        recipe_id="exec_office_group",
        room_roles=("exec_office",),
        members=(
            GroupMemberSpec(
                "exec_desk", "desk", (0.0, 0.35, 0.0), (1.55, 0.76, 0.76), 0.0,
                material_hint="walnut", is_receptacle=True, receptacle_kind="desk",
                resource_type="exec_desk",
            ),
            GroupMemberSpec(
                "exec_chair", "chair", (0.0, 1.05, 0.002), (0.50, 0.50, 0.92), -90.0,
                mass_kg=6.0, probe_impulse_local=(0.0, 5.8, 0.0),
            ),
            GroupMemberSpec(
                "guest_chair", "chair", (-0.40, -0.38, 0.002), (0.46, 0.46, 0.86), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
            GroupMemberSpec(
                "exec_bookshelf", "bookshelf", (1.20, 0.40, 0.0), (0.42, 1.30, 1.80), 0.0,
                material_hint="walnut",
            ),
        ),
        anchor_local_xy=(0.15, -1.00),
    ),
    "break_lounge_group": FurnitureGroupRecipe(
        recipe_id="break_lounge_group",
        room_roles=("break_lounge",),
        members=(
            GroupMemberSpec(
                "pantry_counter", "counter", (-0.30, 0.65, 0.0), (1.75, 0.64, 0.95), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="counter",
            ),
            GroupMemberSpec(
                "lounge_table", "table", (0.20, -0.35, 0.0), (1.05, 0.68, 0.72), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="table",
            ),
            GroupMemberSpec(
                "lounge_chair", "chair", (1.05, -0.35, 0.002), (0.48, 0.48, 0.86), 180.0,
                mass_kg=5.5, resource_type="office_chair", movable_by_actor=True,
                probe_impulse_local=(5.5, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(-0.60, -0.95),
    ),
}

DORM_APARTMENT_GROUP_RECIPES: dict[str, FurnitureGroupRecipe] = {
    "dorm_lobby_group": FurnitureGroupRecipe(
        recipe_id="dorm_lobby_group",
        room_roles=("dorm_lobby",),
        members=(
            GroupMemberSpec(
                "warden_counter", "counter", (-0.15, 0.50, 0.0), (1.70, 0.64, 0.98), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="counter",
                resource_type="warden_desk",
            ),
            GroupMemberSpec(
                "lobby_bench", "couch", (0.95, -0.35, 0.0), (0.76, 1.45, 0.82), 180.0,
                material_hint="sage",
            ),
            GroupMemberSpec(
                "rolling_luggage", "box", (-0.95, -0.35, 0.002), (0.46, 0.34, 0.64), 30.0,
                material_hint="denim", mass_kg=12.0, resource_type="luggage_case",
                movable_by_actor=True,
            ),
        ),
        anchor_local_xy=(-0.15, -0.90),
    ),
    "dorm_quad_group": FurnitureGroupRecipe(
        recipe_id="dorm_quad_group",
        room_roles=("dorm_quad",),
        members=(
            GroupMemberSpec(
                "dorm_bed_a", "bed", (-0.75, 0.15, 0.0), (0.96, 1.95, 0.68), 0.0,
                material_hint="oak", resource_type="dorm_bed",
            ),
            GroupMemberSpec(
                "dorm_desk_a", "desk", (0.55, 0.45, 0.0), (1.15, 0.60, 0.75), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="desk",
            ),
            GroupMemberSpec(
                "dorm_chair_a", "chair", (0.55, -0.22, 0.002), (0.46, 0.46, 0.84), 90.0,
                mass_kg=5.2, resource_type="study_chair", movable_by_actor=True,
                probe_impulse_local=(0.0, -5.5, 0.0),
            ),
        ),
        anchor_local_xy=(0.20, -1.00),
    ),
    "dorm_double_group": FurnitureGroupRecipe(
        recipe_id="dorm_double_group",
        room_roles=("dorm_double",),
        members=(
            GroupMemberSpec(
                "double_bed", "bed", (-0.65, 0.15, 0.0), (1.05, 1.98, 0.68), 0.0,
                material_hint="oak",
            ),
            GroupMemberSpec(
                "study_desk", "desk", (0.65, 0.40, 0.0), (1.18, 0.62, 0.75), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="desk",
            ),
            GroupMemberSpec(
                "study_chair", "chair", (0.65, -0.25, 0.002), (0.46, 0.46, 0.84), 90.0,
                mass_kg=5.2, probe_impulse_local=(0.0, -5.5, 0.0),
            ),
            GroupMemberSpec(
                "dorm_luggage", "box", (0.65, 1.00, 0.002), (0.46, 0.34, 0.64), 0.0,
                material_hint="steel", mass_kg=12.0, resource_type="luggage_case",
                movable_by_actor=True,
            ),
        ),
        anchor_local_xy=(0.10, -1.00),
    ),
    "apt_living_group": FurnitureGroupRecipe(
        recipe_id="apt_living_group",
        room_roles=("apt_living",),
        members=(
            GroupMemberSpec(
                "living_sofa", "couch", (0.0, 0.55, 0.0), (1.75, 0.82, 0.84), 0.0,
                material_hint="linen",
            ),
            GroupMemberSpec(
                "coffee_table", "table", (0.0, -0.25, 0.0), (1.05, 0.60, 0.48), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="table",
            ),
            GroupMemberSpec(
                "side_chair", "chair", (1.05, -0.25, 0.002), (0.48, 0.48, 0.84), 180.0,
                mass_kg=5.5, probe_impulse_local=(5.5, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(-0.60, -0.95),
    ),
    "study_lounge_group": FurnitureGroupRecipe(
        recipe_id="study_lounge_group",
        room_roles=("study_lounge",),
        members=(
            GroupMemberSpec(
                "study_table", "table", (0.0, 0.25, 0.0), (1.60, 0.85, 0.75), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="table",
                resource_type="study_table",
            ),
            GroupMemberSpec(
                "study_chair_n", "chair", (-0.35, 0.92, 0.002), (0.46, 0.46, 0.84), -90.0,
                mass_kg=5.2, resource_type="study_chair", movable_by_actor=True,
                probe_impulse_local=(0.0, 5.5, 0.0),
            ),
            GroupMemberSpec(
                "study_chair_s", "chair", (0.35, -0.42, 0.002), (0.46, 0.46, 0.84), 90.0,
                mass_kg=5.2, probe_impulse_local=(0.0, -5.5, 0.0),
            ),
            GroupMemberSpec(
                "study_shelf", "bookshelf", (1.20, 0.35, 0.0), (0.40, 1.25, 1.75), 0.0,
                material_hint="oak",
            ),
        ),
        anchor_local_xy=(0.0, -1.05),
    ),
    "washroom_group": FurnitureGroupRecipe(
        recipe_id="washroom_group",
        room_roles=("washroom",),
        members=(
            GroupMemberSpec(
                "vanity_counter", "counter", (0.0, 0.55, 0.0), (1.65, 0.58, 0.88), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="counter",
            ),
            GroupMemberSpec(
                "linen_cabinet", "cabinet", (1.10, 0.45, 0.0), (0.48, 0.48, 0.78), 0.0,
                material_hint="frost",
            ),
        ),
        anchor_local_xy=(0.0, -0.85),
    ),
}

WAREHOUSE_FACTORY_GROUP_RECIPES: dict[str, FurnitureGroupRecipe] = {
    "loading_bay_group": FurnitureGroupRecipe(
        recipe_id="loading_bay_group",
        room_roles=("loading_bay",),
        members=(
            GroupMemberSpec(
                "bay_pallet_stack", "pallet_stack", (-0.85, 0.45, 0.0), (1.20, 1.00, 1.12), 0.0,
                material_hint="wood",
            ),
            GroupMemberSpec(
                "bay_pallet_jack", "pallet_jack", (0.55, 0.10, 0.002), (0.68, 1.48, 1.18), 0.0,
                material_hint="steel", mass_kg=38.0, resource_type="pallet_jack",
                movable_by_actor=True,
            ),
            GroupMemberSpec(
                "bay_cone", "safety_cone", (1.35, -0.55, 0.002), (0.36, 0.36, 0.72), 0.0,
                material_hint="frost", mass_kg=2.4, resource_type="safety_cone",
                movable_by_actor=True, probe_impulse_local=(3.2, 0.0, 0.0),
            ),
            GroupMemberSpec(
                "dispatch_table", "table", (-0.85, -0.75, 0.0), (1.10, 0.64, 0.82), 0.0,
                material_hint="steel", is_receptacle=True, receptacle_kind="table",
            ),
        ),
        anchor_local_xy=(0.25, -1.15),
    ),
    "high_rack_storage_group": FurnitureGroupRecipe(
        recipe_id="high_rack_storage_group",
        room_roles=("high_rack_storage",),
        members=(
            GroupMemberSpec(
                "rack_shelf_a", "bookshelf", (-0.95, 0.45, 0.0), (0.55, 1.85, 2.20), 0.0,
                material_hint="steel",
            ),
            GroupMemberSpec(
                "rack_pallet", "pallet_stack", (0.35, 0.45, 0.0), (1.20, 1.00, 1.12), 0.0,
                material_hint="wood",
            ),
            GroupMemberSpec(
                "rack_table", "table", (0.35, -0.75, 0.0), (1.15, 0.62, 0.80), 0.0,
                material_hint="steel", is_receptacle=True, receptacle_kind="table",
            ),
            GroupMemberSpec(
                "rack_cone", "safety_cone", (-0.85, -0.75, 0.002), (0.36, 0.36, 0.72), 0.0,
                material_hint="frost", mass_kg=2.4, resource_type="safety_cone",
                movable_by_actor=True, probe_impulse_local=(-3.2, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(-0.15, -1.25),
    ),
    "packing_floor_group": FurnitureGroupRecipe(
        recipe_id="packing_floor_group",
        room_roles=("packing_floor",),
        members=(
            GroupMemberSpec(
                "packing_bench", "counter", (-0.25, 0.45, 0.0), (2.00, 0.78, 0.92), 0.0,
                material_hint="steel", is_receptacle=True, receptacle_kind="counter",
                resource_type="packing_bench",
            ),
            GroupMemberSpec(
                "packing_jack", "pallet_jack", (1.20, 0.15, 0.002), (0.68, 1.48, 1.18), 0.0,
                material_hint="steel", mass_kg=38.0, resource_type="pallet_jack",
                movable_by_actor=True,
            ),
            GroupMemberSpec(
                "packing_stool", "chair", (-0.25, -0.35, 0.002), (0.46, 0.46, 0.84), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
        ),
        anchor_local_xy=(-0.25, -1.10),
    ),
    "assembly_line_group": FurnitureGroupRecipe(
        recipe_id="assembly_line_group",
        room_roles=("assembly_line",),
        members=(
            GroupMemberSpec(
                "assembly_bench", "counter", (-0.20, 0.40, 0.0), (2.10, 0.78, 0.92), 0.0,
                material_hint="steel", is_receptacle=True, receptacle_kind="counter",
                resource_type="assembly_bench",
            ),
            GroupMemberSpec(
                "plc_cabinet", "control_cabinet", (1.28, 0.45, 0.0), (0.85, 0.52, 1.82), 0.0,
                material_hint="steel",
            ),
            GroupMemberSpec(
                "tech_chair", "chair", (-0.20, -0.38, 0.002), (0.46, 0.46, 0.84), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
        ),
        anchor_local_xy=(-0.20, -1.10),
    ),
    "qc_office_group": FurnitureGroupRecipe(
        recipe_id="qc_office_group",
        room_roles=("qc_office",),
        members=(
            GroupMemberSpec(
                "qc_desk", "desk", (0.0, 0.35, 0.0), (1.40, 0.70, 0.75), 0.0,
                material_hint="steel", is_receptacle=True, receptacle_kind="desk",
                resource_type="qc_desk",
            ),
            GroupMemberSpec(
                "qc_chair", "chair", (0.0, 1.02, 0.002), (0.48, 0.48, 0.88), -90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, 5.6, 0.0),
            ),
            GroupMemberSpec(
                "qc_cabinet", "control_cabinet", (1.15, 0.40, 0.0), (0.80, 0.50, 1.78), 0.0,
                material_hint="steel",
            ),
        ),
        anchor_local_xy=(0.0, -0.95),
    ),
    "tool_locker_group": FurnitureGroupRecipe(
        recipe_id="tool_locker_group",
        room_roles=("tool_locker",),
        members=(
            GroupMemberSpec(
                "tool_cabinet", "cabinet", (-0.45, 0.45, 0.0), (0.78, 0.54, 0.92), 0.0,
                material_hint="steel", is_receptacle=True, receptacle_kind="cabinet",
            ),
            GroupMemberSpec(
                "locker_shelf", "bookshelf", (0.65, 0.45, 0.0), (0.45, 1.35, 1.85), 0.0,
                material_hint="steel",
            ),
            GroupMemberSpec(
                "locker_cone", "safety_cone", (-0.50, -0.45, 0.002), (0.36, 0.36, 0.72), 0.0,
                material_hint="frost", mass_kg=2.4, resource_type="safety_cone",
                movable_by_actor=True, probe_impulse_local=(3.0, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(0.0, -0.95),
    ),
}

RETAIL_MALL_GROUP_RECIPES: dict[str, FurnitureGroupRecipe] = {
    "atrium_plaza_group": FurnitureGroupRecipe(
        recipe_id="atrium_plaza_group",
        room_roles=("atrium_plaza",),
        members=(
            GroupMemberSpec(
                "concierge_counter", "counter", (-0.30, 0.55, 0.0), (1.90, 0.68, 1.00), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="counter",
                resource_type="concierge_desk",
            ),
            GroupMemberSpec(
                "atrium_bench", "couch", (0.95, -0.40, 0.0), (0.80, 1.60, 0.84), 180.0,
                material_hint="linen",
            ),
            GroupMemberSpec(
                "atrium_vending", "vending_machine", (-1.45, 0.45, 0.0), (0.96, 0.80, 1.88), 0.0,
                material_hint="steel",
            ),
        ),
        anchor_local_xy=(-0.20, -1.00),
    ),
    "fashion_boutique_group": FurnitureGroupRecipe(
        recipe_id="fashion_boutique_group",
        room_roles=("fashion_boutique",),
        members=(
            GroupMemberSpec(
                "boutique_counter", "checkout_counter", (-0.35, 0.55, 0.0), (1.65, 0.78, 0.96), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="counter",
                resource_type="boutique_pos",
            ),
            GroupMemberSpec(
                "boutique_mannequin", "mannequin", (1.05, 0.40, 0.0), (0.52, 0.44, 1.76), 180.0,
                material_hint="frost",
            ),
            GroupMemberSpec(
                "boutique_chair", "chair", (0.85, -0.45, 0.002), (0.48, 0.48, 0.86), 90.0,
                mass_kg=5.5, resource_type="mall_chair", movable_by_actor=True,
                probe_impulse_local=(0.0, -5.6, 0.0),
            ),
        ),
        anchor_local_xy=(-0.20, -1.00),
    ),
    "convenience_mart_group": FurnitureGroupRecipe(
        recipe_id="convenience_mart_group",
        room_roles=("convenience_mart",),
        members=(
            GroupMemberSpec(
                "mart_checkout", "checkout_counter", (-0.45, 0.55, 0.0), (1.65, 0.78, 0.96), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="counter",
                resource_type="mart_checkout",
            ),
            GroupMemberSpec(
                "mart_fridge", "display_fridge", (1.05, 0.55, 0.0), (0.78, 0.72, 1.96), 0.0,
                material_hint="glass",
            ),
            GroupMemberSpec(
                "restock_cart", "crash_cart", (0.20, -0.45, 0.002), (0.68, 0.50, 0.96), 0.0,
                mass_kg=16.0, resource_type="restock_cart", movable_by_actor=True,
                is_receptacle=True, receptacle_kind="crash_cart",
            ),
        ),
        anchor_local_xy=(-0.45, -1.05),
    ),
    "cafe_bistro_group": FurnitureGroupRecipe(
        recipe_id="cafe_bistro_group",
        room_roles=("cafe_bistro",),
        members=(
            GroupMemberSpec(
                "barista_counter", "counter", (-0.30, 0.65, 0.0), (1.85, 0.68, 1.00), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="counter",
                resource_type="cafe_bar",
            ),
            GroupMemberSpec(
                "bistro_table", "table", (0.20, -0.35, 0.0), (1.00, 0.80, 0.74), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="table",
            ),
            GroupMemberSpec(
                "bistro_chair", "chair", (1.02, -0.35, 0.002), (0.46, 0.46, 0.84), 180.0,
                mass_kg=5.5, resource_type="mall_chair", movable_by_actor=True,
                probe_impulse_local=(5.5, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(-0.55, -1.00),
    ),
    "food_court_group": FurnitureGroupRecipe(
        recipe_id="food_court_group",
        room_roles=("food_court",),
        members=(
            GroupMemberSpec(
                "fc_table_a", "table", (-0.65, 0.25, 0.0), (1.15, 0.80, 0.74), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="table",
            ),
            GroupMemberSpec(
                "fc_chair_a", "chair", (-0.65, -0.45, 0.002), (0.46, 0.46, 0.84), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
            GroupMemberSpec(
                "fc_vending", "vending_machine", (0.95, 0.50, 0.0), (0.96, 0.80, 1.88), 0.0,
                material_hint="steel",
            ),
            GroupMemberSpec(
                "fc_restock_cart", "crash_cart", (0.85, -0.45, 0.002), (0.68, 0.50, 0.96), 180.0,
                mass_kg=16.0, resource_type="restock_cart", movable_by_actor=True,
                is_receptacle=True, receptacle_kind="crash_cart",
            ),
        ),
        anchor_local_xy=(0.0, -1.10),
    ),
    "book_showroom_group": FurnitureGroupRecipe(
        recipe_id="book_showroom_group",
        room_roles=("book_showroom",),
        members=(
            GroupMemberSpec(
                "book_table", "table", (-0.15, 0.20, 0.0), (1.45, 0.85, 0.76), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="table",
            ),
            GroupMemberSpec(
                "book_shelf", "bookshelf", (1.15, 0.35, 0.0), (0.42, 1.50, 1.85), 0.0,
                material_hint="oak",
            ),
            GroupMemberSpec(
                "reader_chair", "chair", (-0.25, -0.55, 0.002), (0.48, 0.48, 0.86), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
        ),
        anchor_local_xy=(-0.25, -1.10),
    ),
}

HOTEL_RESIDENCE_GROUP_RECIPES: dict[str, FurnitureGroupRecipe] = {
    "hotel_lobby_group": FurnitureGroupRecipe(
        recipe_id="hotel_lobby_group",
        room_roles=("hotel_lobby",),
        members=(
            GroupMemberSpec(
                "front_desk", "counter", (-0.30, 0.55, 0.0), (2.05, 0.68, 1.02), 0.0,
                material_hint="walnut", is_receptacle=True, receptacle_kind="counter",
                resource_type="front_desk",
            ),
            GroupMemberSpec(
                "lobby_lounge_sofa", "couch", (1.05, -0.40, 0.0), (0.82, 1.65, 0.84), 180.0,
                material_hint="linen",
            ),
            GroupMemberSpec(
                "bellhop_cart", "luggage_cart", (-1.20, -0.35, 0.002), (0.68, 1.12, 1.82), 0.0,
                material_hint="steel", mass_kg=24.0, resource_type="luggage_cart",
                movable_by_actor=True,
            ),
        ),
        anchor_local_xy=(-0.20, -1.05),
    ),
    "all_day_dining_group": FurnitureGroupRecipe(
        recipe_id="all_day_dining_group",
        room_roles=("all_day_dining",),
        members=(
            GroupMemberSpec(
                "dining_table", "table", (0.0, 0.25, 0.0), (1.50, 0.90, 0.75), 0.0,
                material_hint="walnut", is_receptacle=True, receptacle_kind="table",
                resource_type="dining_table",
            ),
            GroupMemberSpec(
                "dining_chair_n", "chair", (-0.35, 0.95, 0.002), (0.46, 0.46, 0.86), -90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, 5.6, 0.0),
            ),
            GroupMemberSpec(
                "dining_chair_s", "chair", (0.35, -0.45, 0.002), (0.46, 0.46, 0.86), 90.0,
                mass_kg=5.5, probe_impulse_local=(0.0, -5.6, 0.0),
            ),
            GroupMemberSpec(
                "dining_minibar", "minibar_cabinet", (1.25, 0.35, 0.0), (1.05, 0.54, 0.86), 0.0,
                material_hint="walnut",
            ),
        ),
        anchor_local_xy=(0.0, -1.10),
    ),
    "fitness_lounge_group": FurnitureGroupRecipe(
        recipe_id="fitness_lounge_group",
        room_roles=("fitness_lounge",),
        members=(
            GroupMemberSpec(
                "towel_cabinet", "cabinet", (-0.60, 0.50, 0.0), (0.78, 0.52, 0.86), 0.0,
                material_hint="oak", is_receptacle=True, receptacle_kind="cabinet",
            ),
            GroupMemberSpec(
                "rest_sofa", "couch", (0.75, 0.35, 0.0), (0.80, 1.50, 0.84), 0.0,
                material_hint="linen",
            ),
            GroupMemberSpec(
                "fitness_rack", "luggage_rack", (-0.55, -0.45, 0.002), (0.68, 0.46, 0.54), 0.0,
                material_hint="walnut", mass_kg=6.5, resource_type="luggage_rack",
                movable_by_actor=True, probe_impulse_local=(4.8, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(0.10, -1.00),
    ),
    "guest_king_group": FurnitureGroupRecipe(
        recipe_id="guest_king_group",
        room_roles=("guest_king",),
        members=(
            GroupMemberSpec(
                "king_bed", "bed", (-0.25, 0.25, 0.0), (1.50, 2.02, 0.70), 0.0,
                material_hint="linen", resource_type="guest_bed",
            ),
            GroupMemberSpec(
                "king_minibar", "minibar_cabinet", (1.05, 0.55, 0.0), (1.05, 0.54, 0.86), 0.0,
                material_hint="walnut", is_receptacle=True, receptacle_kind="cabinet",
            ),
            GroupMemberSpec(
                "king_luggage_rack", "luggage_rack", (1.00, -0.45, 0.002), (0.68, 0.46, 0.54), 180.0,
                material_hint="walnut", mass_kg=6.5, resource_type="luggage_rack",
                movable_by_actor=True, probe_impulse_local=(4.8, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(-0.25, -1.20),
    ),
    "exec_suite_group": FurnitureGroupRecipe(
        recipe_id="exec_suite_group",
        room_roles=("exec_suite",),
        members=(
            GroupMemberSpec(
                "suite_sofa", "couch", (-0.30, 0.55, 0.0), (1.80, 0.82, 0.84), 0.0,
                material_hint="linen",
            ),
            GroupMemberSpec(
                "suite_table", "table", (-0.30, -0.30, 0.0), (1.10, 0.65, 0.50), 0.0,
                material_hint="walnut", is_receptacle=True, receptacle_kind="table",
            ),
            GroupMemberSpec(
                "suite_minibar", "minibar_cabinet", (1.05, 0.45, 0.0), (1.05, 0.54, 0.86), 0.0,
                material_hint="walnut",
            ),
            GroupMemberSpec(
                "suite_chair", "chair", (0.85, -0.40, 0.002), (0.48, 0.48, 0.86), 180.0,
                mass_kg=5.5, probe_impulse_local=(5.5, 0.0, 0.0),
            ),
        ),
        anchor_local_xy=(-0.30, -1.10),
    ),
    "linen_service_group": FurnitureGroupRecipe(
        recipe_id="linen_service_group",
        room_roles=("linen_service",),
        members=(
            GroupMemberSpec(
                "linen_counter", "counter", (-0.25, 0.45, 0.0), (1.75, 0.65, 0.95), 0.0,
                material_hint="frost", is_receptacle=True, receptacle_kind="counter",
                resource_type="linen_station",
            ),
            GroupMemberSpec(
                "linen_cart", "luggage_cart", (1.05, 0.10, 0.002), (0.68, 1.12, 1.82), 0.0,
                material_hint="steel", mass_kg=24.0, resource_type="luggage_cart",
                movable_by_actor=True,
            ),
        ),
        anchor_local_xy=(-0.25, -1.00),
    ),
}

# Complementary secondary add-on recipes automatically placed in large rooms (area > 28 m2)
SECONDARY_GROUP_RECIPES: dict[str, FurnitureGroupRecipe] = {
    "seating_corner_addon": FurnitureGroupRecipe(
        recipe_id="seating_corner_addon",
        room_roles=(),
        members=(
            GroupMemberSpec(
                "corner_sofa", "couch", (0.0, 0.35, 0.0), (1.45, 0.78, 0.84), 0.0,
                material_hint="linen",
            ),
            GroupMemberSpec(
                "corner_table", "table", (0.0, -0.45, 0.0), (0.85, 0.55, 0.48), 0.0,
                material_hint="oak",
            ),
        ),
        anchor_local_xy=(0.0, -0.95),
    ),
    "storage_shelf_addon": FurnitureGroupRecipe(
        recipe_id="storage_shelf_addon",
        room_roles=(),
        members=(
            GroupMemberSpec(
                "addon_shelf", "bookshelf", (0.0, 0.25, 0.0), (0.45, 1.35, 1.80), 0.0,
                material_hint="frost",
            ),
            GroupMemberSpec(
                "addon_cabinet", "cabinet", (0.82, 0.25, 0.0), (0.52, 0.52, 0.76), 0.0,
                material_hint="frost",
            ),
        ),
        anchor_local_xy=(0.0, -0.80),
    ),
    "workstation_addon": FurnitureGroupRecipe(
        recipe_id="workstation_addon",
        room_roles=(),
        members=(
            GroupMemberSpec(
                "addon_desk", "desk", (0.0, 0.25, 0.0), (1.20, 0.62, 0.75), 0.0,
                material_hint="oak",
            ),
            GroupMemberSpec(
                "addon_chair", "chair", (0.0, -0.40, 0.002), (0.46, 0.46, 0.86), 90.0,
                mass_kg=5.5,
            ),
        ),
        anchor_local_xy=(0.0, -0.95),
    ),
}

ALL_GROUP_RECIPES: dict[str, FurnitureGroupRecipe] = {
    **HOSPITAL_GROUP_RECIPES,
    **OFFICE_LAB_GROUP_RECIPES,
    **DORM_APARTMENT_GROUP_RECIPES,
    **WAREHOUSE_FACTORY_GROUP_RECIPES,
    **RETAIL_MALL_GROUP_RECIPES,
    **HOTEL_RESIDENCE_GROUP_RECIPES,
}

ROLE_TO_RECIPE: dict[str, str] = {
    role: recipe_id
    for recipe_id, rec in ALL_GROUP_RECIPES.items()
    for role in rec.room_roles
}

ROLE_TO_SECONDARY_RECIPE: dict[str, str] = {
    # Large lounges / lobbies / suites / wards get a seating corner; labs / offices / warehouses get storage or workstation
    "triage_lobby": "seating_corner_addon",
    "inpatient_ward": "storage_shelf_addon",
    "nurse_station": "workstation_addon",
    "clinic_exam": "storage_shelf_addon",
    "pharmacy_lab": "storage_shelf_addon",
    "emergency_bay": "storage_shelf_addon",
    "lobby": "seating_corner_addon",
    "open_office": "workstation_addon",
    "wet_lab": "storage_shelf_addon",
    "meeting_room": "seating_corner_addon",
    "exec_office": "seating_corner_addon",
    "break_lounge": "seating_corner_addon",
    "dorm_lobby": "seating_corner_addon",
    "dorm_quad": "storage_shelf_addon",
    "dorm_double": "storage_shelf_addon",
    "apt_living": "storage_shelf_addon",
    "study_lounge": "workstation_addon",
    "washroom": "storage_shelf_addon",
    "loading_bay": "storage_shelf_addon",
    "high_rack_storage": "storage_shelf_addon",
    "packing_floor": "storage_shelf_addon",
    "assembly_line": "storage_shelf_addon",
    "qc_office": "workstation_addon",
    "tool_locker": "storage_shelf_addon",
    "atrium_plaza": "seating_corner_addon",
    "fashion_boutique": "seating_corner_addon",
    "convenience_mart": "storage_shelf_addon",
    "cafe_bistro": "seating_corner_addon",
    "food_court": "seating_corner_addon",
    "book_showroom": "storage_shelf_addon",
    "hotel_lobby": "seating_corner_addon",
    "all_day_dining": "seating_corner_addon",
    "fitness_lounge": "seating_corner_addon",
    "guest_king": "workstation_addon",
    "exec_suite": "workstation_addon",
    "linen_service": "storage_shelf_addon",
}


def recipe_for_role(role: str) -> FurnitureGroupRecipe:
    """Resolve the primary `FurnitureGroupRecipe` for any of the 36 room roles."""
    rid = ROLE_TO_RECIPE.get(role)
    if rid is not None and rid in ALL_GROUP_RECIPES:
        return ALL_GROUP_RECIPES[rid]
    return ALL_GROUP_RECIPES["exam_desk_group"]


def secondary_recipe_for_role(role: str) -> FurnitureGroupRecipe | None:
    """Resolve an optional complementary recipe for large rooms (`area_m2 > 28`)."""
    rid = ROLE_TO_SECONDARY_RECIPE.get(role)
    return SECONDARY_GROUP_RECIPES.get(rid) if rid else None


def load_receptacle_priors(path: str | Path | None = None) -> dict[str, Any]:
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Receptacle priors file not found: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    try:
        from importlib import resources

        res = resources.files("sillage.data").joinpath("receptacle_priors.json")
        if res.is_file():
            return json.loads(res.read_text(encoding="utf-8"))
    except (ModuleNotFoundError, FileNotFoundError, AttributeError):
        pass

    repo_fallback = Path(__file__).resolve().parents[4] / "configs" / "assets" / "receptacle_priors.json"
    if repo_fallback.is_file():
        return json.loads(repo_fallback.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "Bundled receptacle_priors.json not found in package data or configs/assets/receptacle_priors.json"
    )


def _local_to_world(origin: Point2D, yaw_deg: float, local_xy: Point2D) -> Point2D:
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    return (
        round(origin[0] + c * local_xy[0] - s * local_xy[1], 4),
        round(origin[1] + s * local_xy[0] + c * local_xy[1], 4),
    )


def _overlaps_placed(
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    placed: list[tuple[float, float, float, float]],
    pad: float = 0.06,
) -> bool:
    hx, hy = sx * 0.5 + pad, sy * 0.5 + pad
    for px, py, phx, phy in placed:
        if abs(cx - px) < (hx + phx) and abs(cy - py) < (hy + phy):
            return True
    return False


def place_furniture_group(
    w: WorldBuilder,
    choose: Callable | None,
    *,
    room_id: str,
    room_role: str,
    room_polygon: Sequence[Point2D],
    elevation_z: float,
    door_side: str,
    door_openings: Sequence[OpeningSpec],
    recipe: FurnitureGroupRecipe,
    seed: int = 0,
    priors: dict[str, Any] | None = None,
    state: str = "normal",
    placed_footprints: list[tuple[float, float, float, float]] | None = None,
    emit_anchor: bool = True,
) -> dict[str, Any]:
    """Place a FurnitureGroupRecipe cleanly inside any (including concave) room polygon.

    Returns dict containing `group_id`, `placed_props`, `impulses`, `anchor_xyz`, and `resources`.
    """
    rng = entity_rng(seed, "furniture_group", f"{room_id}:{recipe.recipe_id}")
    poly = list(room_polygon)
    _, centroid = polygon_area_and_centroid(poly)
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    bx0, bx1 = min(xs), max(xs)
    by0, by1 = min(ys), max(ys)

    base_yaw = {"S": 0.0, "N": 180.0, "E": 90.0, "W": -90.0}.get(door_side, 0.0)
    candidate_yaws = [base_yaw, (base_yaw + 180.0) % 360.0, (base_yaw + 90.0) % 360.0, (base_yaw - 90.0) % 360.0]

    # Sample candidate origins centered around polygon centroid & grid offsets inside bbox
    candidate_origins: list[Point2D] = [centroid]
    for dx in (0.0, -0.5, 0.5, -1.0, 1.0, -1.5, 1.5):
        for dy in (0.0, -0.5, 0.5, -1.0, 1.0):
            ox, oy = centroid[0] + dx, centroid[1] + dy
            if bx0 + 0.5 <= ox <= bx1 - 0.5 and by0 + 0.5 <= oy <= by1 - 0.5:
                candidate_origins.append((round(ox, 3), round(oy, 3)))

    existing = list(placed_footprints or [])
    chosen_origin: Point2D | None = None
    chosen_yaw: float = base_yaw
    best_count = -1

    floor_members = [m for m in recipe.members if m.support_member is None]

    for yaw_deg in candidate_yaws:
        for origin in candidate_origins:
            ok_count = 0
            local_fp: list[tuple[float, float, float, float]] = []
            for m in floor_members:
                wx, wy = _local_to_world(origin, yaw_deg, (m.local_xyz[0], m.local_xyz[1]))
                wyaw = math.radians(yaw_deg + m.local_yaw_deg)
                if not footprint_inside_polygon(poly, wx, wy, m.size_xyz[0], m.size_xyz[1], wyaw, wall_margin_m=0.06):
                    continue
                if not door_sweep_clearance_ok(door_openings, room_id, wx, wy, m.size_xyz[0], m.size_xyz[1], wyaw, extra_margin_m=0.06):
                    continue
                c_a, s_a = abs(math.cos(wyaw)), abs(math.sin(wyaw))
                eff_x = m.size_xyz[0] * c_a + m.size_xyz[1] * s_a
                eff_y = m.size_xyz[0] * s_a + m.size_xyz[1] * c_a
                if _overlaps_placed(wx, wy, eff_x, eff_y, existing + local_fp, pad=0.03):
                    continue
                ok_count += 1
                local_fp.append((wx, wy, eff_x * 0.5, eff_y * 0.5))
            if ok_count > best_count:
                best_count = ok_count
                chosen_origin = origin
                chosen_yaw = yaw_deg
            if ok_count == len(floor_members):
                break
        if best_count == len(floor_members):
            break

    if chosen_origin is None:
        chosen_origin = centroid

    group_id = f"{room_id}_grp_{recipe.recipe_id}"
    prefix = f"{room_id}_{recipe.recipe_id}"
    raw_put = (
        furnishing_group(w, choose, room_id, prefix, (chosen_origin[0], chosen_origin[1], chosen_yaw), rng.randint(0, 5))
        if choose is not None
        else None
    )

    placed_props: dict[str, Any] = {}
    impulses: dict[str, list[float]] = {}
    resources: list[dict[str, Any]] = []
    receptacle_placements: list[tuple[GroupMemberSpec, str, Point2D, float]] = []

    def _emit_prop(
        name: str,
        category: str,
        local_xyz: tuple[float, float, float],
        size_xyz: tuple[float, float, float],
        local_yaw_deg: float,
        *,
        material_hint: str | None = None,
        mass_kg: float | None = None,
        support_prop_id: str | None = None,
        extra_attrs: dict[str, Any] | None = None,
    ) -> str:
        wx, wy = _local_to_world(chosen_origin, chosen_yaw, (local_xyz[0], local_xyz[1]))
        wz = round(elevation_z + local_xyz[2], 4)
        wyaw = math.radians(chosen_yaw + local_yaw_deg)
        prop_id = f"{prefix}_{name}"
        attrs = dict(extra_attrs or {})
        attrs["size_xyz"] = list(size_xyz)
        if support_prop_id:
            # Strict physical support relation (distinct from semantic group_id)
            attrs["supported_by"] = support_prop_id
            attrs["snap_to_support"] = True
        if raw_put is not None and not attrs.get("force_procedural"):
            pool = choose(category, tuple(size_xyz)) if choose is not None else []
            mat = None if pool else (material_hint or "frost")
            raw_put(
                name,
                category,
                (local_xyz[0], local_xyz[1], wz),
                size_xyz,
                material=mat,
                rotation=local_yaw_deg,
                mass=mass_kg,
                support=support_prop_id.removeprefix(f"{prefix}_") if support_prop_id and support_prop_id.startswith(f"{prefix}_") else None,
                **{k: v for k, v in attrs.items() if k not in ("size_xyz", "supported_by")},
            )
            p = w.props[-1]
            p.group_id = group_id
            p.attributes["size_xyz"] = list(size_xyz)
            if support_prop_id:
                p.parent_prop_id = support_prop_id
                p.attributes["supported_by"] = support_prop_id
            else:
                p.parent_prop_id = None
                p.attributes.pop("supported_by", None)
            placed_props[prop_id] = p
            return prop_id

        attrs["material_hint"] = material_hint or "frost"
        attrs["procedural"] = True
        w.add_object(
            prop_id,
            room_id,
            category,
            asset_id=None,
            placement="explicit",
            group_id=group_id,
            parent_prop_id=support_prop_id,
            pose_xyz_yaw=(wx, wy, wz, wyaw),
            physics_mode="dynamic_pushable" if mass_kg else "static",
            mass_kg=mass_kg,
            attributes=attrs,
        )
        p = w.props[-1]
        placed_props[prop_id] = p
        return prop_id

    # 1. Place floor-standing group members with strict polygon + door-sweep check
    member_prop_ids: dict[str, str] = {}
    for m in floor_members:
        wx, wy = _local_to_world(chosen_origin, chosen_yaw, (m.local_xyz[0], m.local_xyz[1]))
        wyaw = math.radians(chosen_yaw + m.local_yaw_deg)
        if not footprint_inside_polygon(poly, wx, wy, m.size_xyz[0], m.size_xyz[1], wyaw, wall_margin_m=0.05):
            continue
        if not door_sweep_clearance_ok(door_openings, room_id, wx, wy, m.size_xyz[0], m.size_xyz[1], wyaw, extra_margin_m=0.05):
            continue
        c_a, s_a = abs(math.cos(wyaw)), abs(math.sin(wyaw))
        eff_x = m.size_xyz[0] * c_a + m.size_xyz[1] * s_a
        eff_y = m.size_xyz[0] * s_a + m.size_xyz[1] * c_a
        if _overlaps_placed(wx, wy, eff_x, eff_y, existing, pad=0.02):
            continue
        extra: dict[str, Any] = {
            "group_recipe": recipe.recipe_id,
            "support_top_z": round(elevation_z + m.local_xyz[2] + m.size_xyz[2], 4),
        }
        if m.resource_type:
            extra["resource_type"] = m.resource_type
            extra["home_room_id"] = room_id
        if m.movable_by_actor:
            extra["movable_by_actor"] = True
        pid = _emit_prop(
            m.name,
            m.category,
            m.local_xyz,
            m.size_xyz,
            m.local_yaw_deg,
            material_hint=m.material_hint,
            mass_kg=m.mass_kg,
            support_prop_id=None,
            extra_attrs=extra,
        )
        member_prop_ids[m.name] = pid
        existing.append((wx, wy, eff_x * 0.5, eff_y * 0.5))
        if m.probe_impulse_local is not None:
            rad = math.radians(chosen_yaw)
            c, s = math.cos(rad), math.sin(rad)
            ix, iy, iz = m.probe_impulse_local
            impulses[pid] = [round(c * ix - s * iy, 3), round(s * ix + c * iy, 3), round(iz, 3)]
        if m.resource_type:
            resources.append(
                {
                    "prop_id": pid,
                    "resource_type": m.resource_type,
                    "room_id": room_id,
                    "movable_by_actor": m.movable_by_actor,
                    "xyz": [wx, wy, round(elevation_z + m.local_xyz[2], 4)],
                }
            )
        if m.is_receptacle and m.receptacle_kind:
            receptacle_placements.append((m, pid, (wx, wy), elevation_z + m.local_xyz[2] + m.size_xyz[2]))

    # 2. Populate tabletop / receptacle small objects from ProcTHOR-style receptacle_priors.json
    priors_data = priors if priors is not None else load_receptacle_priors()
    role_table = priors_data.get("room_role_priors", {}).get(room_role, {})
    rec_defs = priors_data.get("receptacles", {})

    for m, parent_pid, _, top_z in receptacle_placements:
        rec_kind = m.receptacle_kind or m.category
        cand_items = list(role_table.get(rec_kind, ()))
        if not cand_items:
            continue
        slots = list(rec_defs.get(rec_kind, {}).get("slots_local_xy", [[0.0, 0.0]]))
        max_items = len(cand_items) if state == "cluttered" else max(1, min(2, len(cand_items)))
        m_rad = math.radians(m.local_yaw_deg)
        mc, ms = math.cos(m_rad), math.sin(m_rad)
        placed_on_rec: list[tuple[float, float, float, float]] = []
        used_slots: set[int] = set()
        for idx_item, item in enumerate(cand_items[:max_items]):
            sz = tuple(float(v) for v in item["size_xyz"])
            ihx, ihy = sz[0] * 0.5, sz[1] * 0.5
            chosen_slot: tuple[float, float] | None = None
            for s_idx, (sx_off, sy_off) in enumerate(slots):
                if s_idx in used_slots:
                    continue
                # Ensure item stays within receptacle footprint & clears all previously placed items
                if abs(sx_off) + ihx > m.size_xyz[0] * 0.5 + 0.04 or abs(sy_off) + ihy > m.size_xyz[1] * 0.5 + 0.04:
                    continue
                if all(
                    abs(sx_off - ox) >= (ihx + ohx + 0.03) or abs(sy_off - oy) >= (ihy + ohy + 0.03)
                    for ox, oy, ohx, ohy in placed_on_rec
                ):
                    chosen_slot = (sx_off, sy_off)
                    used_slots.add(s_idx)
                    placed_on_rec.append((sx_off, sy_off, ihx, ihy))
                    break
            if chosen_slot is None:
                continue
            sx_off, sy_off = chosen_slot
            lx = m.local_xyz[0] + mc * sx_off - ms * sy_off
            ly = m.local_xyz[1] + ms * sx_off + mc * sy_off
            lz = m.local_xyz[2] + m.size_xyz[2]
            tag = str(item.get("tag", f"item{idx_item}"))
            _emit_prop(
                f"{m.name}_{tag}",
                str(item["category"]),
                (lx, ly, lz),
                sz,
                m.local_yaw_deg,
                material_hint=item.get("material", "frost"),
                mass_kg=None,
                support_prop_id=parent_pid,
                extra_attrs={
                    "receptacle_prior_tag": tag,
                    "group_recipe": recipe.recipe_id,
                },
            )

    # 3. Safe semantic POI anchor inside polygon
    ax, ay = _local_to_world(chosen_origin, chosen_yaw, recipe.anchor_local_xy)
    if not footprint_inside_polygon(poly, ax, ay, 0.45, 0.45, 0.0, wall_margin_m=0.10):
        ax, ay = centroid
    anchor_id = f"poi_{room_id}"
    if emit_anchor:
        w.anchor(
            anchor_id,
            room_id,
            (round(ax, 4), round(ay, 4), float(elevation_z)),
            yaw=math.radians(chosen_yaw + recipe.anchor_yaw_deg),
        )

    if placed_footprints is not None:
        placed_footprints[:] = existing

    return {
        "group_id": group_id,
        "placed_prop_ids": list(placed_props.keys()),
        "impulses": impulses,
        "anchor_id": anchor_id,
        "anchor_xyz": [round(ax, 4), round(ay, 4), float(elevation_z)],
        "resources": resources,
    }
