"""Unified modular building v2 generator supporting 6 non-isomorphic multi-floor skeletons (1-5F).

Unites:
- Empty-shell reverse inference (or explicit theme-guided planning) via `program_planner`.
- 6 genuinely non-isomorphic multi-floor architectural skeletons (`1-5F`):
    1. `single_corridor`  (default: `dorm_apartment`)
    2. `l_wing`           (default: `office_lab`)
    3. `u_courtyard`      (default: `warehouse_factory`)
    4. `loop_ring`        (default: `hotel_residence`)
    5. `atrium_gallery`   (default: `retail_mall`)
    6. `dual_core_split`  (default: `hospital_clinic`)
- Irregular interlocking wing partitioning + 3-layer topology graphs via `wing_partition`.
- Data-driven `FurnitureGroupRecipe` placement + `receptacle_priors.json` across all 36 room roles,
  with automatic complementary secondary furniture groups for large rooms (`area_m2 > 28`).
- Theme-appropriate vertical cores: single or dual U-landing stairwells + optional elevator
  (hospital / freight / passenger) + multi-floor open atrium lightwell.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.structure import edges
from sillage.specs.world_spec import ElevatorCoreSpec, WorldSpec
from sillage.worldgen.modular.furniture_groups import (
    load_receptacle_priors,
    place_furniture_group,
    recipe_for_role,
    secondary_recipe_for_role,
)
from sillage.worldgen.modular.geometry_utils import (
    exterior_wall_outward_normal,
    polygon_area_and_centroid,
)
from sillage.worldgen.modular.hospital_flagship import (
    compute_world_layered_fingerprints,
)
from sillage.worldgen.modular.interior_dresser import dress_building_interiors
from sillage.worldgen.modular.program_planner import (
    ALL_SKELETON_TYPES,
    EmptyShellSpec,
    RoomProgramSlot,
    default_shell_for_theme,
    plan_building_program,
)
from sillage.worldgen.modular.styles import TIME_OF_DAY_LIGHTING, get_building_style
from sillage.worldgen.modular.wing_partition import (
    PartitionedRoom,
    WingPartitionResult,
    WingRoomRequest,
    partition_wing,
)

_OPEN_PORTAL_ROLES = frozenset(
    {
        "triage_lobby",
        "lobby",
        "dorm_lobby",
        "atrium_plaza",
        "hotel_lobby",
        "loading_bay",
    }
)

_ELEVATOR_KIND_BY_THEME = {
    "hospital_clinic": "hospital",
    "warehouse_factory": "freight",
    "office_lab": "passenger",
    "retail_mall": "passenger",
    "hotel_residence": "passenger",
    "dorm_apartment": "passenger",
}


def _wing_summary(part: WingPartitionResult) -> dict[str, Any]:
    return {
        "all_corridor_access_satisfied": part.all_corridor_access_satisfied,
        "used_fallback": part.used_fallback,
        "shared_wall_graph": part.shared_wall_graph,
        "passable_opening_graph": part.passable_opening_graph,
        "required_adjacency": [list(p) for p in part.required_adjacency],
    }


def _rect_partitioned_room(
    room_id: str,
    slot: RoomProgramSlot,
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    door_side: str,
) -> PartitionedRoom:
    (x0, y0), (x1, y1) = bounds_xy
    poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    area = round((x1 - x0) * (y1 - y0), 2)
    if door_side == "N":
        door_xy = (round(0.5 * (x0 + x1), 3), y1)
        span = round(x1 - x0, 3)
    elif door_side == "S":
        door_xy = (round(0.5 * (x0 + x1), 3), y0)
        span = round(x1 - x0, 3)
    elif door_side == "E":
        door_xy = (x1, round(0.5 * (y0 + y1), 3))
        span = round(y1 - y0, 3)
    else:
        door_xy = (x0, round(0.5 * (y0 + y1), 3))
        span = round(y1 - y0, 3)
    dw = round(min(slot.door_width_m, max(0.95, span - 0.5)), 2)
    return PartitionedRoom(
        room_id=room_id,
        role=slot.role,
        room_type=slot.room_type,
        polygon=poly,
        bounds_xy=bounds_xy,
        area_m2=area,
        corridor_edge_span_m=span,
        corridor_door_xy=door_xy,
        door_side=door_side,
        door_width_m=dw,
    )


def _clamp_portal_w(span: float, target: float) -> float:
    return round(max(1.0, min(target, span - 0.30)), 2)


def build_v2_building(
    *,
    theme: str | None = None,
    shell: EmptyShellSpec | None = None,
    world_id: str | None = None,
    style_id: str | None = None,
    seed: int = 8001,
    state: str = "normal",
    choose: Callable | None = None,
    reverse_infer_from_shell: bool = True,
    priors_path: str | Path | None = None,
    skeleton_type: str | None = None,
    num_floors: int | None = None,
    dressing: str = "standard",
    time_of_day: str | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Build any of the 6 building themes end-to-end from an `EmptyShellSpec` (1-5 floors).

    Supports 6 non-isomorphic multi-floor skeletons:
      `single_corridor`, `l_wing`, `u_courtyard`, `loop_ring`, `atrium_gallery`, `dual_core_split`.
    """
    base_theme = theme or "hospital_clinic"
    wid = world_id or f"v2_{base_theme}_s{seed}"
    if shell is not None:
        eff_shell = shell
        if skeleton_type is not None or num_floors is not None:
            eff_shell = replace(
                eff_shell,
                skeleton_type=skeleton_type or eff_shell.skeleton_type,
                num_floors=int(num_floors) if num_floors is not None else eff_shell.num_floors,
            )
    else:
        eff_shell = default_shell_for_theme(
            base_theme,
            shell_id=f"{wid}_shell",
            skeleton_type=skeleton_type,
            num_floors=num_floors,
        )

    eff_num_floors = max(1, min(5, int(eff_shell.num_floors)))
    if eff_num_floors != eff_shell.num_floors:
        eff_shell = replace(eff_shell, num_floors=eff_num_floors)

    skel = eff_shell.skeleton_type or "single_corridor"
    if skel not in ALL_SKELETON_TYPES:
        raise ValueError(f"Unknown skeleton_type: {skel!r}. Expected one of {ALL_SKELETON_TYPES}")

    program = plan_building_program(
        eff_shell,
        theme=None if reverse_infer_from_shell else base_theme,
        style_id=style_id,
        seed=seed,
    )
    inferred_theme = program.inferred_theme
    style = get_building_style(inferred_theme, style_id=program.style_id, seed=seed)
    priors = load_receptacle_priors(priors_path)

    ceiling_h = round(max(style.ceiling_height_m, eff_shell.ceiling_height_m), 3)
    floor_step_z = round(ceiling_h + 0.16, 4)

    w = WorldBuilder(wid, seed=seed)
    w.meta.theme = inferred_theme
    w.meta.building_archetype = f"v2_{inferred_theme}_{skel}"
    w.meta.num_floors = eff_shell.num_floors
    vcore_tag = (
        "vcore:dual_stairs_and_elevator"
        if skel == "dual_core_split" and eff_shell.has_elevator
        else ("vcore:stairs_and_elevator" if eff_shell.has_elevator else "vcore:stairs_only")
    )
    w.meta.tags.extend(
        [
            "modular_v2",
            f"skeleton:{skel}",
            f"program_mode:{program.mode}",
            f"style:{style.style_id}",
            f"state:{state}",
            vcore_tag,
        ]
    )

    foot_x0, foot_x1 = 0.0, round(max(16.0, eff_shell.footprint_length_m), 3)
    foot_y0, foot_y1 = 0.0, round(max(11.4, eff_shell.footprint_depth_m), 3)
    if skel in ("loop_ring", "atrium_gallery") and foot_y1 < 15.8:
        foot_y1 = 16.4
    if skel in ("l_wing", "u_courtyard", "dual_core_split") and foot_x1 < 21.0:
        foot_x1 = 22.0
    if skel in ("l_wing", "u_courtyard") and foot_y1 < 14.4:
        foot_y1 = 15.2

    corr_w = round(eff_shell.corridor_width_m, 3)
    elev_w = 2.2 if (eff_shell.has_elevator and eff_shell.num_floors >= 2) else 0.0
    stair_w = 4.2

    # Shared geometry placeholders filled per skeleton
    has_atrium_bay = False
    elev_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None
    elev_room_prefix = "corridor_f"
    stair_specs: list[tuple[str, tuple[tuple[float, float], tuple[float, float]], tuple[tuple[float, float], tuple[float, float]]]] = []
    courtyard_box: tuple[tuple[float, float], tuple[float, float]] | None = None

    # Pre-compute skeleton coordinates (consistent across all floors for exact vertical core alignment)
    if skel == "single_corridor":
        corr_y0 = round(0.5 * (foot_y1 - corr_w), 3)
        corr_y1 = round(corr_y0 + corr_w, 3)
        stair_x1 = round(foot_x1 - elev_w, 3)
        stair_x0 = round(stair_x1 - stair_w, 3)
        stair_bounds = ((stair_x0, corr_y1), (stair_x1, foot_y1))
        stair_cutout = (
            (round(stair_x0 + 0.30, 3), round(corr_y1 + 0.30, 3)),
            (round(stair_x1 - 0.30, 3), round(foot_y1 - 0.30, 3)),
        )
        stair_specs.append(("stair", stair_bounds, stair_cutout))
        if elev_w > 0:
            elev_bounds = ((stair_x1, corr_y1), (foot_x1, round(corr_y1 + 2.4, 3)))
        has_atrium_bay = bool(eff_shell.has_atrium and stair_x0 >= 14.0)
        atrium_x0 = round(stair_x0 - (3.8 if has_atrium_bay else 0.0), 3)
        atrium_x1 = stair_x0
        atrium_cutout = (
            (round(atrium_x0 + 0.55, 3), round(corr_y1 + 0.65, 3)),
            (round(atrium_x1 - 0.55, 3), round(foot_y1 - 0.65, 3)),
        )

    elif skel == "l_wing":
        east_wing_d = round(max(4.2, min(4.8, foot_x1 * 0.21)), 3)
        turn_x1 = round(foot_x1 - east_wing_d, 3)
        turn_x0 = round(turn_x1 - corr_w, 3)
        corr_y0 = round(0.5 * (foot_y1 - corr_w), 3)
        corr_y1 = round(corr_y0 + corr_w, 3)
        wing_y1 = round(foot_y1 - (2.4 if elev_w > 0 else 0.0), 3)
        stair_x1 = turn_x0
        stair_x0 = round(stair_x1 - stair_w, 3)
        stair_bounds = ((stair_x0, corr_y1), (stair_x1, foot_y1))
        stair_cutout = (
            (round(stair_x0 + 0.30, 3), round(corr_y1 + 0.30, 3)),
            (round(stair_x1 - 0.30, 3), round(foot_y1 - 0.30, 3)),
        )
        stair_specs.append(("stair", stair_bounds, stair_cutout))
        if elev_w > 0:
            elev_bounds = ((turn_x0, wing_y1), (round(turn_x0 + 2.2, 3), foot_y1))
            elev_room_prefix = "corridor_wing_f"

    elif skel == "u_courtyard":
        corr_y0 = round(max(4.6, foot_y1 * 0.36), 3)
        corr_y1 = round(corr_y0 + corr_w, 3)
        stair_x1 = round(foot_x1 - elev_w, 3)
        stair_x0 = round(stair_x1 - stair_w, 3)
        stair_bounds = ((stair_x0, corr_y1), (stair_x1, foot_y1))
        stair_cutout = (
            (round(stair_x0 + 0.30, 3), round(corr_y1 + 0.30, 3)),
            (round(stair_x1 - 0.30, 3), round(foot_y1 - 0.30, 3)),
        )
        stair_specs.append(("stair", stair_bounds, stair_cutout))
        if elev_w > 0:
            elev_bounds = ((stair_x1, corr_y1), (foot_x1, round(corr_y1 + 2.4, 3)))
        west_bay_x1 = round(max(4.6, foot_x1 * 0.22), 3)
        west_corr_x1 = round(west_bay_x1 + 2.1, 3)
        east_corr_x0 = round(stair_x0 - 2.1, 3)
        courtyard_box = ((west_corr_x1, corr_y1), (east_corr_x0, foot_y1))

    elif skel == "loop_ring":
        wing_d = round(max(4.1, foot_y1 * 0.255), 3)
        cw = round(min(2.2, corr_w), 3)
        corr_y0 = wing_d
        corr_y1 = round(wing_d + cw, 3)
        n_corr_y1 = round(foot_y1 - wing_d, 3)
        n_corr_y0 = round(n_corr_y1 - cw, 3)
        w_corr_x1 = cw
        e_corr_x0 = round(foot_x1 - cw, 3)
        stair_x1 = round(e_corr_x0 - elev_w, 3)
        stair_x0 = round(stair_x1 - stair_w, 3)
        stair_bounds = ((stair_x0, corr_y1), (stair_x1, n_corr_y0))
        stair_cutout = (
            (round(stair_x0 + 0.30, 3), round(corr_y1 + 0.30, 3)),
            (round(stair_x1 - 0.30, 3), round(n_corr_y0 - 0.30, 3)),
        )
        stair_specs.append(("stair", stair_bounds, stair_cutout))
        if elev_w > 0:
            elev_bounds = ((stair_x1, corr_y1), (e_corr_x0, round(corr_y1 + 2.4, 3)))

    elif skel == "atrium_gallery":
        has_atrium_bay = True
        wing_d = round(max(4.1, foot_y1 * 0.255), 3)
        cw_s = round(min(2.5, corr_w), 3)
        cw_n = 2.2
        corr_y0 = wing_d
        corr_y1 = round(wing_d + cw_s, 3)
        n_corr_y1 = round(foot_y1 - wing_d, 3)
        n_corr_y0 = round(n_corr_y1 - cw_n, 3)
        w_corr_x1 = 2.4
        stair_x1 = round(foot_x1 - elev_w, 3)
        stair_x0 = round(stair_x1 - stair_w, 3)
        e_bridge_x0 = round(stair_x0 - 2.4, 3)
        atrium_x0 = w_corr_x1
        atrium_x1 = e_bridge_x0
        atrium_cutout = (
            (round(atrium_x0 + 0.90, 3), round(corr_y1 + 0.65, 3)),
            (round(atrium_x1 - 0.90, 3), round(n_corr_y0 - 0.65, 3)),
        )
        stair_bounds = ((stair_x0, corr_y1), (stair_x1, n_corr_y0))
        stair_cutout = (
            (round(stair_x0 + 0.30, 3), round(corr_y1 + 0.30, 3)),
            (round(stair_x1 - 0.30, 3), round(n_corr_y0 - 0.30, 3)),
        )
        stair_specs.append(("stair", stair_bounds, stair_cutout))
        if elev_w > 0:
            elev_bounds = ((stair_x1, corr_y1), (foot_x1, round(corr_y1 + 2.4, 3)))

    elif skel == "dual_core_split":
        corr_y0 = round(0.5 * (foot_y1 - corr_w), 3)
        corr_y1 = round(corr_y0 + corr_w, 3)
        concourse_x0 = round(foot_x1 * 0.43, 3)
        concourse_x1 = round(foot_x1 * 0.57, 3)
        stair_w_x0, stair_w_x1 = 0.0, stair_w
        stair_x1 = round(foot_x1 - elev_w, 3)
        stair_x0 = round(stair_x1 - stair_w, 3)
        stair_e_bounds = ((stair_x0, corr_y1), (stair_x1, foot_y1))
        stair_e_cutout = (
            (round(stair_x0 + 0.30, 3), round(corr_y1 + 0.30, 3)),
            (round(stair_x1 - 0.30, 3), round(foot_y1 - 0.30, 3)),
        )
        stair_w_bounds = ((stair_w_x0, corr_y1), (stair_w_x1, foot_y1))
        stair_w_cutout = (
            (round(stair_w_x0 + 0.30, 3), round(corr_y1 + 0.30, 3)),
            (round(stair_w_x1 - 0.30, 3), round(foot_y1 - 0.30, 3)),
        )
        stair_specs.append(("stair", stair_e_bounds, stair_e_cutout))
        stair_specs.append(("stair_west", stair_w_bounds, stair_w_cutout))
        if elev_w > 0:
            elev_bounds = ((stair_x1, corr_y1), (foot_x1, round(corr_y1 + 2.4, 3)))
            elev_room_prefix = "corridor_east_f"

    if has_atrium_bay:
        w.meta.tags.append("feature:open_atrium")
    if courtyard_box is not None:
        w.meta.tags.append("feature:exterior_courtyard")

    topology_reports: dict[str, Any] = {}
    all_impulses: dict[str, list[float]] = {}
    all_resources: list[dict[str, Any]] = []
    irregular_room_ids: list[str] = []
    secondary_groups_placed: list[str] = []
    views: dict[str, Any] = {}

    def _add_corridor_room(floor_builder, rid: str, bounds: tuple[tuple[float, float], tuple[float, float]], fl_label: str, role: str = "corridor"):
        floor_builder.add_room(
            rid,
            "corridor",
            bounds_xy=bounds,
            floor_material=style.floor_material_for("corridor"),
            wall_material=style.wall_material_for("corridor"),
            style=style.style_id,
            density="cluttered" if state == "cluttered" else "normal",
            attributes={
                "role": role,
                "lighting": dict(style.lighting),
                "floor_program_label": fl_label,
                "skeleton_type": skel,
            },
        )

    def _add_stair_room(floor_builder, stair_id: str, bounds: tuple[tuple[float, float], tuple[float, float]], corr_target: str):
        (sx0, sy0), (sx1, sy1) = bounds
        floor_builder.add_room(
            stair_id,
            "stairwell",
            bounds_xy=bounds,
            floor_material=style.floor_material_for("stairwell"),
            wall_material=style.wall_material_for("stairwell"),
            style=style.style_id,
            attributes={"role": "stairwell", "lighting": dict(style.lighting)},
        )
        floor_builder.connect(
            corr_target,
            stair_id,
            (round(0.5 * (sx0 + sx1), 3), sy0),
            width_m=2.0,
            door_mode="open",
            opening_id=f"open_{corr_target}_{stair_id}",
        )

    def _register_partition_rooms(
        floor_builder,
        part: WingPartitionResult,
        corr_target: str,
        door_side: str,
        placed_out: list[tuple[PartitionedRoom, str]],
    ) -> None:
        for pr in part.rooms:
            if len(pr.polygon) > 4:
                irregular_room_ids.append(pr.room_id)
            floor_builder.add_room(
                pr.room_id,
                pr.room_type,
                polygon=pr.polygon,
                floor_material=style.floor_material_for(pr.role),
                wall_material=style.wall_material_for(pr.role),
                style=style.style_id,
                density="cluttered" if state == "cluttered" else "normal",
                attributes={
                    "role": pr.role,
                    "lighting": dict(style.lighting),
                    "area_m2": pr.area_m2,
                    "is_irregular_polygon": len(pr.polygon) > 4,
                    "skeleton_type": skel,
                },
            )
            d_mode = "open" if pr.role in _OPEN_PORTAL_ROLES else "closed_pushable"
            assert pr.corridor_door_xy is not None
            floor_builder.connect(
                corr_target,
                pr.room_id,
                pr.corridor_door_xy,
                width_m=pr.door_width_m,
                door_mode=d_mode,
                initial_angle_deg=0.0,
                opening_id=f"door_{pr.room_id}",
            )
            placed_out.append((pr, door_side))

    def _register_single_rect_room(
        floor_builder,
        pr: PartitionedRoom,
        corr_target: str,
        door_side: str,
        placed_out: list[tuple[PartitionedRoom, str]],
        extra_connects: list[tuple[str, tuple[float, float], float, str]] | None = None,
    ) -> None:
        floor_builder.add_room(
            pr.room_id,
            pr.room_type,
            polygon=pr.polygon,
            floor_material=style.floor_material_for(pr.role),
            wall_material=style.wall_material_for(pr.role),
            style=style.style_id,
            density="cluttered" if state == "cluttered" else "normal",
            attributes={
                "role": pr.role,
                "lighting": dict(style.lighting),
                "area_m2": pr.area_m2,
                "is_irregular_polygon": False,
                "skeleton_type": skel,
            },
        )
        d_mode = "open" if pr.role in _OPEN_PORTAL_ROLES else "closed_pushable"
        assert pr.corridor_door_xy is not None
        floor_builder.connect(
            corr_target,
            pr.room_id,
            pr.corridor_door_xy,
            width_m=pr.door_width_m,
            door_mode=d_mode,
            initial_angle_deg=0.0,
            opening_id=f"door_{pr.room_id}",
        )
        for target_c, cxy, cw_m, oid in (extra_connects or []):
            floor_builder.connect(
                target_c,
                pr.room_id,
                cxy,
                width_m=cw_m,
                door_mode=d_mode,
                initial_angle_deg=0.0,
                opening_id=oid,
            )
        placed_out.append((pr, door_side))

    for fl_prog in program.floors:
        fl = fl_prog.floor_index
        elev_z = round(fl * floor_step_z, 4)
        corr_id = f"corridor_f{fl}"
        floor_builder = w.add_floor(f"floor_{fl}", elevation_z=elev_z, height=ceiling_h)

        south_slots = [s for s in fl_prog.slots if s.wing == "south"]
        north_slots = [s for s in fl_prog.slots if s.wing == "north"]
        if not south_slots:
            south_slots = list(fl_prog.slots[: max(1, len(fl_prog.slots) // 2)])
        if not north_slots:
            north_slots = list(fl_prog.slots[len(south_slots) :]) or [south_slots[-1]]

        floor_rooms_placed: list[tuple[PartitionedRoom, str]] = []
        fl_topo: dict[str, Any] = {}
        first_south_room: PartitionedRoom | None = None

        if skel == "single_corridor":
            _add_corridor_room(floor_builder, corr_id, ((foot_x0, corr_y0), (foot_x1, corr_y1)), fl_prog.label)
            _add_stair_room(floor_builder, f"stair_f{fl}", stair_specs[0][1], corr_id)

            north_wing_x1 = stair_specs[0][1][0][0]
            if has_atrium_bay:
                atrium_id = f"atrium_well_f{fl}"
                atrium_attrs: dict[str, Any] = {"role": "atrium_well", "lighting": dict(style.lighting)}
                if fl > 0:
                    atrium_attrs["floor_cutouts"] = [{"bounds_xy": [list(atrium_cutout[0]), list(atrium_cutout[1])], "kind": "atrium_void", "guardrail": True}]
                if fl < eff_shell.num_floors - 1:
                    atrium_attrs["ceiling_cutouts"] = [{"bounds_xy": [list(atrium_cutout[0]), list(atrium_cutout[1])], "kind": "atrium_void", "guardrail": False}]
                floor_builder.add_room(
                    atrium_id,
                    "lobby",
                    bounds_xy=((atrium_x0, corr_y1), (atrium_x1, foot_y1)),
                    floor_material=style.floor_material_for("atrium_plaza"),
                    wall_material=style.wall_material_for("atrium_plaza"),
                    style=style.style_id,
                    attributes=atrium_attrs,
                )
                floor_builder.connect(corr_id, atrium_id, (round(0.5 * (atrium_x0 + atrium_x1), 3), corr_y1), width_m=2.6, door_mode="open", opening_id=f"open_{corr_id}_{atrium_id}")
                north_wing_x1 = atrium_x0

            s_reqs = [WingRoomRequest(f"f{fl}_s{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(south_slots)]
            south_part = partition_wing(f"f{fl}_south_wing", ((foot_x0, foot_y0), (foot_x1, corr_y0)), s_reqs, corridor_side="N", corridor_room_id=corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=36, seed=seed + fl * 17, prefer_irregular=True)
            n_reqs = [WingRoomRequest(f"f{fl}_n{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(north_slots)]
            north_part = partition_wing(f"f{fl}_north_wing", ((foot_x0, corr_y1), (north_wing_x1, foot_y1)), n_reqs, corridor_side="S", corridor_room_id=corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=28, seed=seed + fl * 17 + 101, prefer_irregular=(fl == 0))
            fl_topo["south_wing"] = _wing_summary(south_part)
            fl_topo["north_wing"] = _wing_summary(north_part)
            _register_partition_rooms(floor_builder, south_part, corr_id, "N", floor_rooms_placed)
            _register_partition_rooms(floor_builder, north_part, corr_id, "S", floor_rooms_placed)
            first_south_room = south_part.rooms[0] if south_part.rooms else None

        elif skel == "l_wing":
            wing_corr_id = f"corridor_wing_f{fl}"
            _add_corridor_room(floor_builder, corr_id, ((foot_x0, corr_y0), (turn_x0, corr_y1)), fl_prog.label)
            _add_corridor_room(floor_builder, wing_corr_id, ((turn_x0, foot_y0), (turn_x1, wing_y1)), fl_prog.label)
            floor_builder.connect(
                corr_id,
                wing_corr_id,
                (turn_x0, round(0.5 * (corr_y0 + corr_y1), 3)),
                width_m=_clamp_portal_w(corr_w, corr_w - 0.2),
                door_mode="open",
                opening_id=f"open_{corr_id}_{wing_corr_id}",
            )
            _add_stair_room(floor_builder, f"stair_f{fl}", stair_specs[0][1], corr_id)

            s_reqs = [WingRoomRequest(f"f{fl}_s{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(south_slots)]
            south_part = partition_wing(f"f{fl}_south_wing", ((foot_x0, foot_y0), (turn_x0, corr_y0)), s_reqs, corridor_side="N", corridor_room_id=corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=36, seed=seed + fl * 17, prefer_irregular=True)
            n_reqs = [WingRoomRequest(f"f{fl}_n{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(north_slots)]
            north_part = partition_wing(f"f{fl}_north_wing", ((foot_x0, corr_y1), (stair_x0, foot_y1)), n_reqs, corridor_side="S", corridor_room_id=corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=28, seed=seed + fl * 17 + 101, prefer_irregular=(fl == 0))
            east_slots = [north_slots[0], south_slots[-1]]
            e_reqs = [WingRoomRequest(f"f{fl}_e{i}_{s.role}", s.role, s.room_type, 0.5, s.door_width_m, 3.0) for i, s in enumerate(east_slots)]
            east_part = partition_wing(f"f{fl}_east_wing", ((turn_x1, foot_y0), (foot_x1, wing_y1)), e_reqs, corridor_side="W", corridor_room_id=wing_corr_id, required_adjacency=[], grid_size_m=0.5, candidates=24, seed=seed + fl * 17 + 203, prefer_irregular=True)
            fl_topo["south_wing"] = _wing_summary(south_part)
            fl_topo["north_wing"] = _wing_summary(north_part)
            fl_topo["east_wing"] = _wing_summary(east_part)
            _register_partition_rooms(floor_builder, south_part, corr_id, "N", floor_rooms_placed)
            _register_partition_rooms(floor_builder, north_part, corr_id, "S", floor_rooms_placed)
            _register_partition_rooms(floor_builder, east_part, wing_corr_id, "W", floor_rooms_placed)
            first_south_room = south_part.rooms[0] if south_part.rooms else None

        elif skel == "u_courtyard":
            west_corr_id = f"corridor_west_f{fl}"
            east_corr_id = f"corridor_east_f{fl}"
            _add_corridor_room(floor_builder, corr_id, ((foot_x0, corr_y0), (foot_x1, corr_y1)), fl_prog.label)
            _add_corridor_room(floor_builder, west_corr_id, ((west_bay_x1, corr_y1), (west_corr_x1, foot_y1)), fl_prog.label)
            _add_corridor_room(floor_builder, east_corr_id, ((east_corr_x0, corr_y1), (stair_x0, foot_y1)), fl_prog.label)
            floor_builder.connect(corr_id, west_corr_id, (round(0.5 * (west_bay_x1 + west_corr_x1), 3), corr_y1), width_m=_clamp_portal_w(west_corr_x1 - west_bay_x1, 1.8), door_mode="open", opening_id=f"open_{corr_id}_{west_corr_id}")
            floor_builder.connect(corr_id, east_corr_id, (round(0.5 * (east_corr_x0 + stair_x0), 3), corr_y1), width_m=_clamp_portal_w(stair_x0 - east_corr_x0, 1.8), door_mode="open", opening_id=f"open_{corr_id}_{east_corr_id}")
            _add_stair_room(floor_builder, f"stair_f{fl}", stair_specs[0][1], corr_id)

            # Courtyard daylight windows on inward-facing corridor walls
            assert courtyard_box is not None
            (cyx0, cyy0), (cyx1, cyy1) = courtyard_box
            floor_builder.window(corr_id, (round(0.5 * (cyx0 + cyx1), 3), cyy0), width_m=round(min(3.2, (cyx1 - cyx0) * 0.55), 2), height_m=1.55, opening_id=f"win_f{fl}_courtyard_s")
            floor_builder.window(west_corr_id, (cyx0, round(0.5 * (cyy0 + cyy1), 3)), width_m=round(min(2.6, (cyy1 - cyy0) * 0.45), 2), height_m=1.50, opening_id=f"win_f{fl}_courtyard_w")
            floor_builder.window(east_corr_id, (cyx1, round(0.5 * (cyy0 + cyy1), 3)), width_m=round(min(2.6, (cyy1 - cyy0) * 0.45), 2), height_m=1.50, opening_id=f"win_f{fl}_courtyard_e")

            s_reqs = [WingRoomRequest(f"f{fl}_s{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(south_slots)]
            south_part = partition_wing(f"f{fl}_south_wing", ((foot_x0, foot_y0), (foot_x1, corr_y0)), s_reqs, corridor_side="N", corridor_room_id=corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=36, seed=seed + fl * 17, prefer_irregular=True)
            n_reqs = [WingRoomRequest(f"f{fl}_n{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, min(2.8, s.min_width_m)) for i, s in enumerate(north_slots)]
            north_part = partition_wing(f"f{fl}_north_wing", ((foot_x0, corr_y1), (west_bay_x1, foot_y1)), n_reqs, corridor_side="E", corridor_room_id=west_corr_id, required_adjacency=[], grid_size_m=0.5, candidates=28, seed=seed + fl * 17 + 101, prefer_irregular=True)
            fl_topo["south_wing"] = _wing_summary(south_part)
            fl_topo["north_wing"] = _wing_summary(north_part)
            _register_partition_rooms(floor_builder, south_part, corr_id, "N", floor_rooms_placed)
            _register_partition_rooms(floor_builder, north_part, west_corr_id, "E", floor_rooms_placed)
            first_south_room = south_part.rooms[0] if south_part.rooms else None

        elif skel == "loop_ring":
            n_corr_id = f"corridor_north_f{fl}"
            w_corr_id = f"corridor_west_f{fl}"
            e_corr_id = f"corridor_east_f{fl}"
            _add_corridor_room(floor_builder, corr_id, ((foot_x0, corr_y0), (foot_x1, corr_y1)), fl_prog.label)
            _add_corridor_room(floor_builder, n_corr_id, ((foot_x0, n_corr_y0), (foot_x1, n_corr_y1)), fl_prog.label)
            _add_corridor_room(floor_builder, w_corr_id, ((foot_x0, corr_y1), (w_corr_x1, n_corr_y0)), fl_prog.label)
            _add_corridor_room(floor_builder, e_corr_id, ((e_corr_x0, corr_y1), (foot_x1, n_corr_y0)), fl_prog.label)
            # Closed 4-edge ring cycle
            pw = _clamp_portal_w(w_corr_x1, 1.9)
            floor_builder.connect(corr_id, w_corr_id, (round(0.5 * w_corr_x1, 3), corr_y1), width_m=pw, door_mode="open", opening_id=f"open_{corr_id}_{w_corr_id}")
            floor_builder.connect(n_corr_id, w_corr_id, (round(0.5 * w_corr_x1, 3), n_corr_y0), width_m=pw, door_mode="open", opening_id=f"open_{n_corr_id}_{w_corr_id}")
            floor_builder.connect(corr_id, e_corr_id, (round(0.5 * (e_corr_x0 + foot_x1), 3), corr_y1), width_m=pw, door_mode="open", opening_id=f"open_{corr_id}_{e_corr_id}")
            floor_builder.connect(n_corr_id, e_corr_id, (round(0.5 * (e_corr_x0 + foot_x1), 3), n_corr_y0), width_m=pw, door_mode="open", opening_id=f"open_{n_corr_id}_{e_corr_id}")
            _add_stair_room(floor_builder, f"stair_f{fl}", stair_specs[0][1], corr_id)

            # Central island core room accessible from BOTH south and north ring corridors
            core_slot = north_slots[0]
            core_pr = _rect_partitioned_room(f"f{fl}_c0_{core_slot.role}", core_slot, ((w_corr_x1, corr_y1), (stair_x0, n_corr_y0)), "S")
            _register_single_rect_room(
                floor_builder,
                core_pr,
                corr_id,
                "S",
                floor_rooms_placed,
                extra_connects=[(n_corr_id, (round(0.5 * (w_corr_x1 + stair_x0), 3), n_corr_y0), core_pr.door_width_m, f"door_{core_pr.room_id}_north")],
            )

            s_reqs = [WingRoomRequest(f"f{fl}_s{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(south_slots)]
            south_part = partition_wing(f"f{fl}_south_wing", ((foot_x0, foot_y0), (foot_x1, corr_y0)), s_reqs, corridor_side="N", corridor_room_id=corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=36, seed=seed + fl * 17, prefer_irregular=True)
            n_reqs = [WingRoomRequest(f"f{fl}_n{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(north_slots)]
            north_part = partition_wing(f"f{fl}_north_wing", ((foot_x0, n_corr_y1), (foot_x1, foot_y1)), n_reqs, corridor_side="S", corridor_room_id=n_corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=28, seed=seed + fl * 17 + 101, prefer_irregular=True)
            fl_topo["south_wing"] = _wing_summary(south_part)
            fl_topo["north_wing"] = _wing_summary(north_part)
            _register_partition_rooms(floor_builder, south_part, corr_id, "N", floor_rooms_placed)
            _register_partition_rooms(floor_builder, north_part, n_corr_id, "S", floor_rooms_placed)
            first_south_room = south_part.rooms[0] if south_part.rooms else None

        elif skel == "atrium_gallery":
            n_corr_id = f"corridor_north_f{fl}"
            w_corr_id = f"corridor_west_f{fl}"
            e_corr_id = f"corridor_east_f{fl}"
            atrium_id = f"atrium_well_f{fl}"
            _add_corridor_room(floor_builder, corr_id, ((foot_x0, corr_y0), (foot_x1, corr_y1)), fl_prog.label)
            _add_corridor_room(floor_builder, n_corr_id, ((foot_x0, n_corr_y0), (foot_x1, n_corr_y1)), fl_prog.label)
            _add_corridor_room(floor_builder, w_corr_id, ((foot_x0, corr_y1), (w_corr_x1, n_corr_y0)), fl_prog.label)
            _add_corridor_room(floor_builder, e_corr_id, ((e_bridge_x0, corr_y1), (stair_x0, n_corr_y0)), fl_prog.label)
            pw = _clamp_portal_w(w_corr_x1, 2.0)
            floor_builder.connect(corr_id, w_corr_id, (round(0.5 * w_corr_x1, 3), corr_y1), width_m=pw, door_mode="open", opening_id=f"open_{corr_id}_{w_corr_id}")
            floor_builder.connect(n_corr_id, w_corr_id, (round(0.5 * w_corr_x1, 3), n_corr_y0), width_m=pw, door_mode="open", opening_id=f"open_{n_corr_id}_{w_corr_id}")
            floor_builder.connect(corr_id, e_corr_id, (round(0.5 * (e_bridge_x0 + stair_x0), 3), corr_y1), width_m=pw, door_mode="open", opening_id=f"open_{corr_id}_{e_corr_id}")
            floor_builder.connect(n_corr_id, e_corr_id, (round(0.5 * (e_bridge_x0 + stair_x0), 3), n_corr_y0), width_m=pw, door_mode="open", opening_id=f"open_{n_corr_id}_{e_corr_id}")

            atrium_attrs = {"role": "atrium_well", "lighting": dict(style.lighting), "skeleton_type": skel}
            if fl > 0:
                atrium_attrs["floor_cutouts"] = [{"bounds_xy": [list(atrium_cutout[0]), list(atrium_cutout[1])], "kind": "atrium_void", "guardrail": True}]
            if fl < eff_shell.num_floors - 1:
                atrium_attrs["ceiling_cutouts"] = [{"bounds_xy": [list(atrium_cutout[0]), list(atrium_cutout[1])], "kind": "atrium_void", "guardrail": False}]
            floor_builder.add_room(
                atrium_id,
                "lobby",
                bounds_xy=((atrium_x0, corr_y1), (atrium_x1, n_corr_y0)),
                floor_material=style.floor_material_for("atrium_plaza"),
                wall_material=style.wall_material_for("atrium_plaza"),
                style=style.style_id,
                attributes=atrium_attrs,
            )
            atrium_cx = round(0.5 * (atrium_x0 + atrium_x1), 3)
            atrium_cy = round(0.5 * (corr_y1 + n_corr_y0), 3)
            floor_builder.connect(corr_id, atrium_id, (atrium_cx, corr_y1), width_m=3.6, door_mode="open", opening_id=f"open_{corr_id}_{atrium_id}")
            floor_builder.connect(n_corr_id, atrium_id, (atrium_cx, n_corr_y0), width_m=3.6, door_mode="open", opening_id=f"open_{n_corr_id}_{atrium_id}")
            floor_builder.connect(w_corr_id, atrium_id, (atrium_x0, atrium_cy), width_m=2.0, door_mode="open", opening_id=f"open_{w_corr_id}_{atrium_id}")
            floor_builder.connect(e_corr_id, atrium_id, (atrium_x1, atrium_cy), width_m=2.0, door_mode="open", opening_id=f"open_{e_corr_id}_{atrium_id}")
            _add_stair_room(floor_builder, f"stair_f{fl}", stair_specs[0][1], corr_id)

            s_reqs = [WingRoomRequest(f"f{fl}_s{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(south_slots)]
            south_part = partition_wing(f"f{fl}_south_wing", ((foot_x0, foot_y0), (foot_x1, corr_y0)), s_reqs, corridor_side="N", corridor_room_id=corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=36, seed=seed + fl * 17, prefer_irregular=True)
            n_reqs = [WingRoomRequest(f"f{fl}_n{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, s.min_width_m) for i, s in enumerate(north_slots)]
            north_part = partition_wing(f"f{fl}_north_wing", ((foot_x0, n_corr_y1), (foot_x1, foot_y1)), n_reqs, corridor_side="S", corridor_room_id=n_corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=28, seed=seed + fl * 17 + 101, prefer_irregular=True)
            fl_topo["south_wing"] = _wing_summary(south_part)
            fl_topo["north_wing"] = _wing_summary(north_part)
            _register_partition_rooms(floor_builder, south_part, corr_id, "N", floor_rooms_placed)
            _register_partition_rooms(floor_builder, north_part, n_corr_id, "S", floor_rooms_placed)
            first_south_room = south_part.rooms[0] if south_part.rooms else None

        elif skel == "dual_core_split":
            conc_id = f"concourse_f{fl}"
            east_corr_id = f"corridor_east_f{fl}"
            _add_corridor_room(floor_builder, corr_id, ((foot_x0, corr_y0), (concourse_x0, corr_y1)), fl_prog.label)
            _add_corridor_room(floor_builder, conc_id, ((concourse_x0, corr_y0), (concourse_x1, corr_y1)), fl_prog.label, role="concourse")
            _add_corridor_room(floor_builder, east_corr_id, ((concourse_x1, corr_y0), (foot_x1, corr_y1)), fl_prog.label)
            pw = _clamp_portal_w(corr_w, corr_w - 0.3)
            cy_c = round(0.5 * (corr_y0 + corr_y1), 3)
            floor_builder.connect(corr_id, conc_id, (concourse_x0, cy_c), width_m=pw, door_mode="open", opening_id=f"open_{corr_id}_{conc_id}")
            floor_builder.connect(conc_id, east_corr_id, (concourse_x1, cy_c), width_m=pw, door_mode="open", opening_id=f"open_{conc_id}_{east_corr_id}")
            # Dual independent vertical stairwells
            _add_stair_room(floor_builder, f"stair_f{fl}", stair_specs[0][1], east_corr_id)
            _add_stair_room(floor_builder, f"stair_west_f{fl}", stair_specs[1][1], corr_id)

            # South split: SW wing on corridor_f, SC hub on concourse_f, SE wing on corridor_east_f
            sw_slots = south_slots[: max(1, len(south_slots) - 1)]
            sc_slot = south_slots[-1]
            se_slots = [south_slots[min(1, len(south_slots) - 1)], south_slots[-1]]
            sw_reqs = [WingRoomRequest(f"f{fl}_s{i}_{s.role}", s.role, s.room_type, s.area_ratio, s.door_width_m, min(3.4, s.min_width_m)) for i, s in enumerate(sw_slots)]
            south_part = partition_wing(f"f{fl}_south_wing", ((foot_x0, foot_y0), (concourse_x0, corr_y0)), sw_reqs, corridor_side="N", corridor_room_id=corr_id, required_adjacency=fl_prog.required_adjacencies, grid_size_m=0.5, candidates=36, seed=seed + fl * 17, prefer_irregular=True)
            se_reqs = [WingRoomRequest(f"f{fl}_se{i}_{s.role}", s.role, s.room_type, 0.5, s.door_width_m, min(3.4, s.min_width_m)) for i, s in enumerate(se_slots)]
            se_part = partition_wing(f"f{fl}_south_east_wing", ((concourse_x1, foot_y0), (foot_x1, corr_y0)), se_reqs, corridor_side="N", corridor_room_id=east_corr_id, required_adjacency=[], grid_size_m=0.5, candidates=28, seed=seed + fl * 17 + 41, prefer_irregular=True)
            sc_pr = _rect_partitioned_room(f"f{fl}_sc0_{sc_slot.role}", sc_slot, ((concourse_x0, foot_y0), (concourse_x1, corr_y0)), "N")

            # North split: NW wing on corridor_f, NC hub on concourse_f, NE room on corridor_east_f
            nw_slot = north_slots[0]
            ne_slot = north_slots[-1]
            nc_slot = north_slots[min(1, len(north_slots) - 1)]
            nw_reqs = [WingRoomRequest(f"f{fl}_n0_{nw_slot.role}", nw_slot.role, nw_slot.room_type, 1.0, nw_slot.door_width_m, 3.0)]
            north_part = partition_wing(f"f{fl}_north_wing", ((stair_w, corr_y1), (concourse_x0, foot_y1)), nw_reqs, corridor_side="S", corridor_room_id=corr_id, required_adjacency=[], grid_size_m=0.5, candidates=16, seed=seed + fl * 17 + 101, prefer_irregular=False)
            nc_pr = _rect_partitioned_room(f"f{fl}_nc0_{nc_slot.role}", nc_slot, ((concourse_x0, corr_y1), (concourse_x1, foot_y1)), "S")
            ne_pr = _rect_partitioned_room(f"f{fl}_n1_{ne_slot.role}", ne_slot, ((concourse_x1, corr_y1), (stair_x0, foot_y1)), "S")

            fl_topo["south_wing"] = _wing_summary(south_part)
            fl_topo["south_east_wing"] = _wing_summary(se_part)
            fl_topo["north_wing"] = _wing_summary(north_part)
            _register_partition_rooms(floor_builder, south_part, corr_id, "N", floor_rooms_placed)
            _register_single_rect_room(floor_builder, sc_pr, conc_id, "N", floor_rooms_placed)
            _register_partition_rooms(floor_builder, se_part, east_corr_id, "N", floor_rooms_placed)
            _register_partition_rooms(floor_builder, north_part, corr_id, "S", floor_rooms_placed)
            _register_single_rect_room(floor_builder, nc_pr, conc_id, "S", floor_rooms_placed)
            _register_single_rect_room(floor_builder, ne_pr, east_corr_id, "S", floor_rooms_placed)
            first_south_room = south_part.rooms[0] if south_part.rooms else sc_pr

        topology_reports[f"floor_{fl}"] = fl_topo

        # Exterior windows only on verified outer daylight boundary walls
        win_idx = 0
        for pr, _door_side in floor_rooms_placed:
            room_obj = next(r for r in w.structure.rooms if r.room_id == pr.room_id)
            for (ax, ay), (bx, by) in edges(pr.polygon):
                seg_len = math.hypot(bx - ax, by - ay)
                if seg_len < 2.2:
                    continue
                is_s = abs(ay - foot_y0) < 0.03 and abs(by - foot_y0) < 0.03 and "S" in eff_shell.daylight_sides
                is_n = abs(ay - foot_y1) < 0.03 and abs(by - foot_y1) < 0.03 and "N" in eff_shell.daylight_sides
                is_w = abs(ax - foot_x0) < 0.03 and abs(bx - foot_x0) < 0.03 and "W" in eff_shell.daylight_sides
                is_e = abs(ax - foot_x1) < 0.03 and abs(bx - foot_x1) < 0.03 and "E" in eff_shell.daylight_sides
                if not (is_s or is_n or is_w or is_e):
                    continue
                mid = (round(0.5 * (ax + bx), 3), round(0.5 * (ay + by), 3))
                if exterior_wall_outward_normal(room_obj, mid) is None:
                    continue
                win_w = round(min(2.0, max(1.1, seg_len - 1.2)), 2)
                floor_builder.window(
                    pr.room_id,
                    mid,
                    width_m=win_w,
                    height_m=1.45,
                    opening_id=f"win_f{fl}_{win_idx:02d}",
                )
                win_idx += 1
                break

        # Furnish every room with primary group + complementary secondary group if area_m2 > 28
        for pr, door_side in floor_rooms_placed:
            room_fp: list[tuple[float, float, float, float]] = []
            recipe = recipe_for_role(pr.role)
            res = place_furniture_group(
                w,
                choose,
                room_id=pr.room_id,
                room_role=pr.role,
                room_polygon=pr.polygon,
                elevation_z=elev_z,
                door_side=door_side,
                door_openings=w.structure.openings,
                recipe=recipe,
                seed=seed + fl * 31,
                priors=priors,
                state=state,
                placed_footprints=room_fp,
                emit_anchor=True,
            )
            all_impulses.update(res["impulses"])
            all_resources.extend(res["resources"])

            if pr.area_m2 > 28.0:
                sec_recipe = secondary_recipe_for_role(pr.role)
                if sec_recipe is not None:
                    sec_res = place_furniture_group(
                        w,
                        choose,
                        room_id=pr.room_id,
                        room_role=pr.role,
                        room_polygon=pr.polygon,
                        elevation_z=elev_z,
                        door_side=door_side,
                        door_openings=w.structure.openings,
                        recipe=sec_recipe,
                        seed=seed + fl * 31 + 7,
                        priors=priors,
                        state=state,
                        placed_footprints=room_fp,
                        emit_anchor=False,
                    )
                    if sec_res["placed_prop_ids"]:
                        secondary_groups_placed.append(f"{pr.room_id}:{sec_recipe.recipe_id}")
                        all_impulses.update(sec_res["impulses"])
                        all_resources.extend(sec_res["resources"])

        # Corridor semantic waypoints & multi-view camera specs
        corr_room = next(r for r in w.structure.rooms if r.room_id == corr_id)
        (cx0, cy0), (cx1, cy1) = corr_room.bounds_xy
        cy_mid = round(0.5 * (cy0 + cy1), 3)
        w.anchor(f"poi_{corr_id}_west", corr_id, (round(cx0 + min(2.4, (cx1 - cx0) * 0.2), 3), cy_mid, elev_z), yaw=0.0)
        w.anchor(f"poi_{corr_id}_mid", corr_id, (round(0.5 * (cx0 + cx1), 3), cy_mid, elev_z), yaw=0.0)

        views[f"f{fl}_corridor"] = [
            [round(cx0 + 1.2, 3), cy_mid, round(elev_z + 1.65, 3)],
            [round(cx1 - 1.2, 3), cy_mid, round(elev_z + 1.45, 3)],
        ]
        st0_b = stair_specs[0][1]
        views[f"f{fl}_core_view"] = [
            [round(max(1.5, st0_b[0][0] - 0.8), 3), round(corr_y0 + 0.55, 3), round(elev_z + 1.70, 3)],
            [round(min(foot_x1 - 0.5, st0_b[1][0] + 0.4), 3), round(st0_b[0][1] + 0.40, 3), round(elev_z + 1.25, 3)],
        ]
        if first_south_room is not None:
            _, (scx, scy) = polygon_area_and_centroid(first_south_room.polygon)
            views[f"f{fl}_{first_south_room.role}"] = [
                [round(first_south_room.bounds_xy[0][0] + 0.65, 3), round(first_south_room.bounds_xy[1][1] - 0.55, 3), round(elev_z + 1.75, 3)],
                [round(scx, 3), round(scy, 3), round(elev_z + 0.85, 3)],
            ]

    # Vertical U-landing Stairwell transitions across all floors (1 or 2 cores)
    if eff_shell.num_floors >= 2:
        rise_m = floor_step_z
        n_steps = max(16, int(math.ceil(rise_m / 0.21)))
        step_h = round(rise_m / n_steps, 4)
        for st_prefix, _st_bounds, st_cutout in stair_specs:
            for fl in range(eff_shell.num_floors - 1):
                w.transition(
                    transition_id=f"{st_prefix}_f{fl}_to_f{fl + 1}",
                    kind="stairs",
                    from_room=f"{st_prefix}_f{fl}",
                    to_room=f"{st_prefix}_f{fl + 1}",
                    start_xy=(round(st_cutout[0][0] + 0.65, 3), st_cutout[0][1]),
                    end_xy=(round(st_cutout[1][0] - 0.65, 3), st_cutout[0][1]),
                    width_m=1.25,
                    step_height_m=step_h,
                    num_steps=n_steps,
                    stair_shape="U_landing",
                    floor_cutout_xy=st_cutout,
                    include_guardrails=True,
                )

    # Multi-floor Elevator Core (when enabled by shell and num_floors >= 2)
    if elev_bounds is not None and eff_shell.num_floors >= 2:
        elev_kind = _ELEVATOR_KIND_BY_THEME.get(inferred_theme, "passenger")
        w.structure.elevators.append(
            ElevatorCoreSpec(
                elevator_id="elev_main",
                kind=elev_kind,
                shaft_bounds_xy=elev_bounds,
                door_side="S",
                door_width_m=1.35 if elev_kind in ("hospital", "freight") else 1.15,
                door_height_m=2.15,
                floor_indices=list(range(eff_shell.num_floors)),
                room_ids_by_floor={fl: f"{elev_room_prefix}{fl}" for fl in range(eff_shell.num_floors)},
                initial_floor=0,
                speed_mps=1.5,
            )
        )

    c0 = next(r for r in w.structure.rooms if r.room_id == "corridor_f0")
    w.anchor(
        "spawn",
        "corridor_f0",
        (round(c0.bounds_xy[0][0] + 1.8, 3), round(0.5 * (c0.bounds_xy[0][1] + c0.bounds_xy[1][1]), 3), 0.0),
        yaw=0.0,
    )
    spec = w.build()
    dressing_summary = dress_building_interiors(
        spec,
        choose=choose,
        seed=seed + 777,
        dressing_level=dressing,
        glass_partition_roles=style.glass_partition_roles,
    )
    if dressing == "rich" and "dressing:rich_4tier" not in spec.meta.tags:
        spec.meta.tags.append("dressing:rich_4tier")
    if time_of_day and time_of_day in TIME_OF_DAY_LIGHTING:
        tod = TIME_OF_DAY_LIGHTING[time_of_day]
        spec.disturbances.lighting.hdri_asset = tod["hdri_asset"]
        spec.disturbances.lighting.sun_intensity = float(tod["sun_intensity"])
        spec.disturbances.lighting.sun_azimuth_deg = float(tod["sun_azimuth_deg"])
        spec.disturbances.lighting.sun_elevation_deg = float(tod["sun_elevation_deg"])
        spec.disturbances.lighting.exposure_ev = float(tod["exposure_ev"])
        spec.meta.tags.append(f"time_of_day:{time_of_day}")
    else:
        spec.disturbances.lighting.hdri_asset = style.hdri_asset
        spec.disturbances.lighting.sun_intensity = float(style.lighting.get("sun", 3600))
        spec.disturbances.lighting.sun_azimuth_deg = float(style.lighting.get("azimuth", -60))
        spec.disturbances.lighting.sun_elevation_deg = 24.0

    meta = {
        "world_id": wid,
        "theme": inferred_theme,
        "skeleton_type": skel,
        "dressing_summary": dressing_summary,
        "shell": {
            "shell_id": eff_shell.shell_id,
            "skeleton_type": skel,
            "footprint_length_m": foot_x1,
            "footprint_depth_m": foot_y1,
            "num_floors": eff_shell.num_floors,
            "ceiling_height_m": ceiling_h,
            "has_elevator": elev_bounds is not None,
            "has_atrium": has_atrium_bay,
            "has_courtyard": courtyard_box is not None,
            "num_stair_cores": len(stair_specs),
            "corridor_width_m": eff_shell.corridor_width_m,
        },
        "program_plan": program.to_dict(),
        "topology_reports": topology_reports,
        "irregular_room_ids": irregular_room_ids,
        "secondary_groups_placed": secondary_groups_placed,
        "layered_fingerprints": compute_world_layered_fingerprints(spec),
        "resources": all_resources,
        "chair_impulses_Ns": all_impulses,
        "views": views,
        "probe_door": next(
            (op.opening_id for op in spec.structure.openings if op.door_mode == "closed_pushable"),
            None,
        ),
    }
    return spec, meta
