"""M7 3-Floor Hospital Flagship builder uniting empty-shell planning, irregular wing partitioning,
data-driven furniture groups, aligned stairwell + hospital elevator core, and 3-layer topology graphs.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.structure import edges
from sillage.specs.world_spec import ElevatorCoreSpec, WorldSpec
from sillage.worldgen.modular.furniture_groups import (
    HOSPITAL_GROUP_RECIPES,
    load_receptacle_priors,
    place_furniture_group,
)
from sillage.worldgen.modular.geometry_utils import (
    exterior_wall_outward_normal,
    polygon_area_and_centroid,
)
from sillage.worldgen.modular.program_planner import (
    EmptyShellSpec,
    plan_building_program,
)
from sillage.worldgen.modular.styles import get_building_style
from sillage.worldgen.modular.wing_partition import (
    WingRoomRequest,
    partition_wing,
)


_ROLE_TO_RECIPE = {
    "triage_lobby": "triage_lobby_group",
    "emergency_bay": "emergency_bay_group",
    "pharmacy_lab": "pharmacy_dispense_group",
    "nurse_station": "nurse_station_group",
    "clinic_exam": "exam_desk_group",
    "inpatient_ward": "ward_bed_group",
}


def compute_world_layered_fingerprints(spec: WorldSpec) -> dict[str, str]:
    """Compute 4 independent structural/program/furniture/style hashes directly from any WorldSpec."""
    floors = sorted({r.floor_index for r in spec.structure.rooms})
    topo_floors = []
    prog_floors = []
    for fl in floors:
        rms = [r for r in spec.structure.rooms if r.floor_index == fl]
        fl_ids = {r.room_id for r in rms}
        ops = [
            op for op in spec.structure.openings
            if any(c in fl_ids for c in op.connects) and "exterior" not in op.connects
        ]
        deg = sorted(sum(1 for op in ops if r.room_id in op.connects) for r in rms)
        shapes = sorted("poly" if r.polygon and len(r.polygon) > 4 else "rect" for r in rms)
        topo_floors.append({"n_rooms": len(rms), "n_openings": len(ops), "degrees": deg, "shapes": shapes})

        areas = []
        roles = []
        for r in rms:
            if r.room_type in ("corridor", "stairwell"):
                continue
            if r.polygon:
                a, _ = polygon_area_and_centroid(r.polygon)
            else:
                (x0, y0), (x1, y1) = r.bounds_xy
                a = (x1 - x0) * (y1 - y0)
            areas.append(a)
            roles.append(str(r.attributes.get("role") or r.room_type))
        tot = max(sum(areas), 1e-6)
        prog_floors.append(sorted((role, round(a / tot, 2)) for role, a in zip(roles, areas)))

    topo_payload = {
        "num_floors": spec.meta.num_floors,
        "n_stairs": len(spec.structure.elevation_transitions),
        "n_elevators": len(spec.structure.elevators),
        "floors": topo_floors,
    }
    prog_payload = {"theme": spec.meta.theme, "num_floors": spec.meta.num_floors, "floors": prog_floors}
    furn_payload = sorted(
        (
            str(p.attributes.get("group_recipe") or p.group_id or ""),
            p.category,
            bool(p.parent_prop_id or p.attributes.get("supported_by")),
        )
        for p in spec.props
    )
    style_payload = {
        "theme": spec.meta.theme,
        "styles": sorted({r.style for r in spec.structure.rooms}),
        "mats": sorted({(r.floor_material, r.wall_material) for r in spec.structure.rooms}),
    }

    def _h(obj: Any) -> str:
        return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]

    return {
        "topology_graph_hash": _h(topo_payload),
        "program_hash": _h(prog_payload),
        "furniture_group_hash": _h(furn_payload),
        "style_hash": _h(style_payload),
    }


def build_m7_hospital_flagship(
    *,
    world_id: str = "m7_hospital_flagship",
    seed: int = 7001,
    state: str = "normal",
    choose: Callable | None = None,
    reverse_infer_from_shell: bool = True,
    priors_path: str | Path | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Build the 3-floor M7 Hospital Flagship end-to-end from an EmptyShellSpec.

    Architecture:
    - 3 floors (21.0 m x 13.6 m footprint), ceiling 3.2 m, floor-to-floor 3.36 m.
    - Central corridor (y in [5.4, 8.2], width 2.8 m) across all 3 floors.
    - Aligned U-landing stairwell (x in [14.6, 18.8], y in [8.2, 13.6]) and
      hospital elevator core (x in [18.8, 21.0], y in [8.2, 10.6]) on north-east core.
    - South wing (x in [0, 21.0], y in [0, 5.4]) partitioned via `partition_wing`
      with irregular interlocking non-rectangular rooms + verified 3-layer topology.
    - North wing (x in [0, 14.6], y in [8.2, 13.6]) partitioned into 2 clinical/service
      rooms adjacent to the nurse/elevator/stair vertical core.
    """
    shell = EmptyShellSpec(
        shell_id=f"{world_id}_shell",
        footprint_length_m=21.0,
        footprint_depth_m=13.6,
        num_floors=3,
        ceiling_height_m=3.2,
        has_stairs=True,
        has_elevator=True,
        has_atrium=False,
        daylight_sides=("N", "S", "E", "W"),
        entry_side="S",
        corridor_width_m=2.8,
    )
    program = plan_building_program(
        shell,
        theme=None if reverse_infer_from_shell else "hospital_clinic",
        style_id="hospital_clinical_white",
        seed=seed,
    )
    style = get_building_style(program.inferred_theme, style_id=program.style_id, seed=seed)
    priors = load_receptacle_priors(priors_path)

    w = WorldBuilder(world_id, seed=seed)
    w.meta.theme = program.inferred_theme
    w.meta.building_archetype = "m7_hospital_irregular_wing"
    w.meta.num_floors = shell.num_floors
    w.meta.tags.extend(
        [
            "m7_flagship",
            f"program_mode:{program.mode}",
            f"style:{style.style_id}",
            f"state:{state}",
            "vcore:stairs_and_elevator",
        ]
    )

    corr_y0, corr_y1 = 5.4, 8.2
    foot_x0, foot_x1 = 0.0, 21.0
    foot_y0, foot_y1 = 0.0, 13.6
    stair_x0, stair_x1 = 14.6, 18.8
    elev_bounds = ((18.8, 8.2), (21.0, 10.6))
    stair_cutout = ((stair_x0 + 0.30, corr_y1 + 0.30), (stair_x1 - 0.30, foot_y1 - 0.30))

    floor_step_z = style.ceiling_height_m + 0.16  # 3.36 m
    topology_reports: dict[str, Any] = {}
    all_impulses: dict[str, list[float]] = {}
    all_resources: list[dict[str, Any]] = []
    irregular_room_ids: list[str] = []
    views: dict[str, Any] = {}

    for fl_prog in program.floors:
        fl = fl_prog.floor_index
        elev_z = round(fl * floor_step_z, 4)
        corr_id = f"corridor_f{fl}"
        stair_id = f"stair_f{fl}"
        floor_builder = w.add_floor(f"floor_{fl}", elevation_z=elev_z, height=style.ceiling_height_m)

        # Central corridor & aligned stairwell
        floor_builder.add_room(
            corr_id,
            "corridor",
            bounds_xy=((foot_x0, corr_y0), (foot_x1, corr_y1)),
            floor_material=style.floor_material_for("corridor"),
            wall_material=style.wall_material_for("corridor"),
            style=style.style_id,
            density="cluttered" if state == "cluttered" else "normal",
            attributes={
                "role": "corridor",
                "lighting": dict(style.lighting),
                "floor_program_label": fl_prog.label,
            },
        )
        stair_attrs: dict[str, Any] = {
            "role": "stairwell",
            "lighting": dict(style.lighting),
        }
        if fl > 0:
            stair_attrs["floor_cutout_xy"] = [list(stair_cutout[0]), list(stair_cutout[1])]
        if fl < shell.num_floors - 1:
            stair_attrs["ceiling_cutout_xy"] = [list(stair_cutout[0]), list(stair_cutout[1])]
        floor_builder.add_room(
            stair_id,
            "stairwell",
            bounds_xy=((stair_x0, corr_y1), (stair_x1, foot_y1)),
            floor_material=style.floor_material_for("stairwell"),
            wall_material=style.wall_material_for("stairwell"),
            style=style.style_id,
            attributes=stair_attrs,
        )
        floor_builder.connect(
            corr_id,
            stair_id,
            (round(0.5 * (stair_x0 + stair_x1), 3), corr_y1),
            width_m=2.0,
            door_mode="open",
            opening_id=f"open_{corr_id}_{stair_id}",
        )

        # South wing: irregular wing partitioning (3 interlocking rooms)
        south_slots = [s for s in fl_prog.slots if s.wing == "south"]
        south_reqs = [
            WingRoomRequest(
                room_id=f"f{fl}_s{i}_{s.role}",
                role=s.role,
                room_type=s.room_type,
                area_ratio=s.area_ratio,
                door_width_m=s.door_width_m,
                min_width_m=s.min_width_m,
            )
            for i, s in enumerate(south_slots)
        ]
        south_part = partition_wing(
            f"f{fl}_south_wing",
            ((foot_x0, foot_y0), (foot_x1, corr_y0)),
            south_reqs,
            corridor_side="N",
            corridor_room_id=corr_id,
            required_adjacency=fl_prog.required_adjacencies,
            grid_size_m=0.5,
            candidates=36,
            seed=seed + fl * 17,
            prefer_irregular=True,
        )

        # North wing west of stairwell core (x in [0, 14.6], y in [8.2, 13.6])
        north_slots = [s for s in fl_prog.slots if s.wing == "north"]
        north_reqs = [
            WingRoomRequest(
                room_id=f"f{fl}_n{i}_{s.role}",
                role=s.role,
                room_type=s.room_type,
                area_ratio=s.area_ratio,
                door_width_m=s.door_width_m,
                min_width_m=s.min_width_m,
            )
            for i, s in enumerate(north_slots)
        ]
        north_part = partition_wing(
            f"f{fl}_north_wing",
            ((foot_x0, corr_y1), (stair_x0, foot_y1)),
            north_reqs,
            corridor_side="S",
            corridor_room_id=corr_id,
            required_adjacency=fl_prog.required_adjacencies,
            grid_size_m=0.5,
            candidates=28,
            seed=seed + fl * 17 + 101,
            prefer_irregular=(fl == 0),
        )

        topology_reports[f"floor_{fl}"] = {
            "south_wing": {
                "all_corridor_access_satisfied": south_part.all_corridor_access_satisfied,
                "used_fallback": south_part.used_fallback,
                "shared_wall_graph": south_part.shared_wall_graph,
                "passable_opening_graph": south_part.passable_opening_graph,
                "required_adjacency": [list(p) for p in south_part.required_adjacency],
            },
            "north_wing": {
                "all_corridor_access_satisfied": north_part.all_corridor_access_satisfied,
                "used_fallback": north_part.used_fallback,
                "shared_wall_graph": north_part.shared_wall_graph,
                "passable_opening_graph": north_part.passable_opening_graph,
                "required_adjacency": [list(p) for p in north_part.required_adjacency],
            },
        }

        floor_rooms_placed = []
        for part, door_side in ((south_part, "N"), (north_part, "S")):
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
                    },
                )
                # Connect to corridor with hinged pushable door (or open portal for triage lobby)
                d_mode = "open" if pr.role == "triage_lobby" else "closed_pushable"
                assert pr.corridor_door_xy is not None
                floor_builder.connect(
                    corr_id,
                    pr.room_id,
                    pr.corridor_door_xy,
                    width_m=pr.door_width_m,
                    door_mode=d_mode,
                    initial_angle_deg=0.0,
                    opening_id=f"door_{pr.room_id}",
                )
                floor_rooms_placed.append((pr, door_side))

        # Add exterior windows on verified exterior boundary segments only (y==0, y==13.6, x==0, x==21.0)
        win_idx = 0
        for pr, _door_side in floor_rooms_placed:
            room_obj = next(r for r in w.structure.rooms if r.room_id == pr.room_id)
            for (ax, ay), (bx, by) in edges(pr.polygon):
                seg_len = math.hypot(bx - ax, by - ay)
                if seg_len < 2.2:
                    continue
                is_ext = (
                    (abs(ay - foot_y0) < 0.03 and abs(by - foot_y0) < 0.03)
                    or (abs(ay - foot_y1) < 0.03 and abs(by - foot_y1) < 0.03)
                    or (abs(ax - foot_x0) < 0.03 and abs(bx - foot_x0) < 0.03)
                    or (abs(ax - foot_x1) < 0.03 and abs(bx - foot_x1) < 0.03)
                )
                if not is_ext:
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
                break  # 1 clean exterior window per exterior room

        # Furnish every partitioned room using data-driven FurnitureGroupRecipes + receptacle_priors.json
        for pr, door_side in floor_rooms_placed:
            recipe_key = _ROLE_TO_RECIPE.get(pr.role, "exam_desk_group")
            recipe = HOSPITAL_GROUP_RECIPES[recipe_key]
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
            )
            all_impulses.update(res["impulses"])
            all_resources.extend(res["resources"])

        # Corridor semantic waypoints (west, center, elevator lobby)
        cy_mid = round(0.5 * (corr_y0 + corr_y1), 3)
        w.anchor(f"poi_{corr_id}_west", corr_id, (3.2, cy_mid, elev_z), yaw=0.0)
        w.anchor(f"poi_{corr_id}_mid", corr_id, (10.2, cy_mid, elev_z), yaw=0.0)
        w.anchor(f"poi_{corr_id}_elev", corr_id, (19.6, round(corr_y1 - 0.85, 3), elev_z), yaw=math.pi / 2)

        views[f"f{fl}_corridor"] = [
            [1.6, cy_mid, round(elev_z + 1.65, 3)],
            [18.5, cy_mid, round(elev_z + 1.45, 3)],
        ]
        views[f"f{fl}_elevator_lobby"] = [
            [15.2, round(corr_y0 + 0.65, 3), round(elev_z + 1.70, 3)],
            [19.9, round(corr_y1 + 0.35, 3), round(elev_z + 1.25, 3)],
        ]
        if south_part.rooms:
            s0 = south_part.rooms[0]
            _, (scx, scy) = polygon_area_and_centroid(s0.polygon)
            views[f"f{fl}_{s0.role}"] = [
                [round(s0.bounds_xy[0][0] + 0.65, 3), round(s0.bounds_xy[1][1] - 0.55, 3), round(elev_z + 1.75, 3)],
                [round(scx, 3), round(scy, 3), round(elev_z + 0.85, 3)],
            ]

    # Vertical U-landing Stairwell transitions across 3 floors
    rise_m = floor_step_z
    n_steps = max(16, int(math.ceil(rise_m / 0.21)))
    step_h = round(rise_m / n_steps, 4)
    for fl in range(shell.num_floors - 1):
        w.transition(
            transition_id=f"stair_f{fl}_to_f{fl + 1}",
            kind="stairs",
            from_room=f"stair_f{fl}",
            to_room=f"stair_f{fl + 1}",
            start_xy=(round(stair_cutout[0][0] + 0.65, 3), stair_cutout[0][1]),
            end_xy=(round(stair_cutout[1][0] - 0.65, 3), stair_cutout[0][1]),
            width_m=1.25,
            step_height_m=step_h,
            num_steps=n_steps,
            stair_shape="U_landing",
            floor_cutout_xy=stair_cutout,
            include_guardrails=True,
        )

    # Multi-floor Hospital Elevator Core
    w.structure.elevators.append(
        ElevatorCoreSpec(
            elevator_id="elev_main",
            kind="hospital",
            shaft_bounds_xy=elev_bounds,
            door_side="S",
            door_width_m=1.35,
            door_height_m=2.15,
            floor_indices=list(range(shell.num_floors)),
            room_ids_by_floor={fl: f"corridor_f{fl}" for fl in range(shell.num_floors)},
            initial_floor=0,
            speed_mps=1.5,
        )
    )

    w.anchor("spawn", "corridor_f0", (2.2, round(0.5 * (corr_y0 + corr_y1), 3), 0.0), yaw=0.0)
    spec = w.build()
    spec.disturbances.lighting.hdri_asset = style.hdri_asset
    spec.disturbances.lighting.sun_intensity = float(style.lighting.get("sun", 3600))
    spec.disturbances.lighting.sun_azimuth_deg = float(style.lighting.get("azimuth", -60))
    spec.disturbances.lighting.sun_elevation_deg = 24.0

    meta = {
        "world_id": world_id,
        "program_plan": program.to_dict(),
        "topology_reports": topology_reports,
        "irregular_room_ids": irregular_room_ids,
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
