"""Unified M8 modular building v2 generator for all 6 themes at M7 hospital parity.

Unites:
- Empty-shell reverse inference (or explicit theme-guided planning) via `program_planner`.
- Irregular interlocking wing partitioning + 3-layer topology graphs via `wing_partition`.
- Data-driven `FurnitureGroupRecipe` placement + `receptacle_priors.json` across all 36 room roles,
  with automatic complementary secondary furniture groups for large rooms (`area_m2 > 28`).
- Theme-appropriate vertical cores: U-landing stairwell + optional elevator (hospital / freight /
  passenger) + dedicated multi-floor open atrium lightwell for `retail_mall`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
    EmptyShellSpec,
    default_shell_for_theme,
    plan_building_program,
)
from sillage.worldgen.modular.styles import TIME_OF_DAY_LIGHTING, get_building_style
from sillage.worldgen.modular.wing_partition import (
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
    dressing: str = "rich",
    time_of_day: str | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Build any of the 6 building themes end-to-end from an `EmptyShellSpec`.

    When `reverse_infer_from_shell=True`, the building purpose is inferred purely from `shell`
    geometry (defaulting `shell` to the canonical shell for `theme` if omitted).
    When `reverse_infer_from_shell=False`, `theme` constrains the program planner explicitly.
    """
    base_theme = theme or "hospital_clinic"
    wid = world_id or f"v2_{base_theme}_s{seed}"
    eff_shell = shell if shell is not None else default_shell_for_theme(base_theme, shell_id=f"{wid}_shell")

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
    w.meta.building_archetype = f"v2_{inferred_theme}_irregular_wing"
    w.meta.num_floors = eff_shell.num_floors
    vcore_tag = "vcore:stairs_and_elevator" if eff_shell.has_elevator else "vcore:stairs_only"
    w.meta.tags.extend(
        [
            "modular_v2",
            f"program_mode:{program.mode}",
            f"style:{style.style_id}",
            f"state:{state}",
            vcore_tag,
        ]
    )
    if eff_shell.has_atrium:
        w.meta.tags.append("feature:open_atrium")

    foot_x0, foot_x1 = 0.0, round(eff_shell.footprint_length_m, 3)
    foot_y0, foot_y1 = 0.0, round(eff_shell.footprint_depth_m, 3)
    corr_w = round(eff_shell.corridor_width_m, 3)
    corr_y0 = round(0.5 * (foot_y1 - corr_w), 3)
    corr_y1 = round(corr_y0 + corr_w, 3)

    # Vertical cores along north-east quadrant
    elev_w = 2.2 if eff_shell.has_elevator else 0.0
    stair_w = 4.2
    stair_x1 = round(foot_x1 - elev_w, 3)
    stair_x0 = round(stair_x1 - stair_w, 3)
    elev_bounds = ((stair_x1, corr_y1), (foot_x1, round(corr_y1 + 2.4, 3)))
    stair_cutout = ((round(stair_x0 + 0.30, 3), round(corr_y1 + 0.30, 3)), (round(stair_x1 - 0.30, 3), round(foot_y1 - 0.30, 3)))

    # Optional dedicated open multi-floor atrium lightwell west of stairwell (retail_mall)
    has_atrium_bay = bool(eff_shell.has_atrium and stair_x0 >= 14.0)
    atrium_w = 3.8 if has_atrium_bay else 0.0
    atrium_x0 = round(stair_x0 - atrium_w, 3)
    atrium_x1 = stair_x0
    north_wing_x1 = atrium_x0 if has_atrium_bay else stair_x0
    atrium_cutout = (
        (round(atrium_x0 + 0.55, 3), round(corr_y1 + 0.65, 3)),
        (round(atrium_x1 - 0.55, 3), round(foot_y1 - 0.65, 3)),
    )

    topology_reports: dict[str, Any] = {}
    all_impulses: dict[str, list[float]] = {}
    all_resources: list[dict[str, Any]] = []
    irregular_room_ids: list[str] = []
    secondary_groups_placed: list[str] = []
    views: dict[str, Any] = {}

    for fl_prog in program.floors:
        fl = fl_prog.floor_index
        elev_z = round(fl * floor_step_z, 4)
        corr_id = f"corridor_f{fl}"
        stair_id = f"stair_f{fl}"
        floor_builder = w.add_floor(f"floor_{fl}", elevation_z=elev_z, height=ceiling_h)

        # Central corridor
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

        # Aligned U-landing stairwell
        stair_attrs: dict[str, Any] = {
            "role": "stairwell",
            "lighting": dict(style.lighting),
        }
        if fl > 0:
            stair_attrs["floor_cutout_xy"] = [list(stair_cutout[0]), list(stair_cutout[1])]
        if fl < eff_shell.num_floors - 1:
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

        # Optional open multi-floor atrium bay (retail_mall)
        if has_atrium_bay:
            atrium_id = f"atrium_well_f{fl}"
            atrium_attrs: dict[str, Any] = {
                "role": "atrium_well",
                "lighting": dict(style.lighting),
            }
            if fl > 0:
                atrium_attrs["floor_cutout_xy"] = [list(atrium_cutout[0]), list(atrium_cutout[1])]
            if fl < eff_shell.num_floors - 1:
                atrium_attrs["ceiling_cutout_xy"] = [list(atrium_cutout[0]), list(atrium_cutout[1])]
            floor_builder.add_room(
                atrium_id,
                "lobby",
                bounds_xy=((atrium_x0, corr_y1), (atrium_x1, foot_y1)),
                floor_material=style.floor_material_for("atrium_plaza"),
                wall_material=style.wall_material_for("atrium_plaza"),
                style=style.style_id,
                attributes=atrium_attrs,
            )
            floor_builder.connect(
                corr_id,
                atrium_id,
                (round(0.5 * (atrium_x0 + atrium_x1), 3), corr_y1),
                width_m=2.6,
                door_mode="open",
                opening_id=f"open_{corr_id}_{atrium_id}",
            )

        # South wing: irregular interlocking wing partitioning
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

        # North wing west of stairwell / atrium core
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
            ((foot_x0, corr_y1), (north_wing_x1, foot_y1)),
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
                d_mode = "open" if pr.role in _OPEN_PORTAL_ROLES else "closed_pushable"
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

        # Corridor semantic waypoints
        cy_mid = round(0.5 * (corr_y0 + corr_y1), 3)
        w.anchor(f"poi_{corr_id}_west", corr_id, (min(3.2, foot_x1 * 0.18), cy_mid, elev_z), yaw=0.0)
        w.anchor(f"poi_{corr_id}_mid", corr_id, (round(foot_x1 * 0.48, 3), cy_mid, elev_z), yaw=0.0)
        if eff_shell.has_elevator:
            w.anchor(
                f"poi_{corr_id}_elev",
                corr_id,
                (round(stair_x1 + 0.85, 3), round(corr_y1 - 0.80, 3), elev_z),
                yaw=math.pi / 2,
            )

        views[f"f{fl}_corridor"] = [
            [1.6, cy_mid, round(elev_z + 1.65, 3)],
            [round(foot_x1 - 2.2, 3), cy_mid, round(elev_z + 1.45, 3)],
        ]
        views[f"f{fl}_core_view"] = [
            [round(max(2.0, stair_x0 - 0.8), 3), round(corr_y0 + 0.55, 3), round(elev_z + 1.70, 3)],
            [round(min(foot_x1 - 0.5, stair_x1 + 0.9), 3), round(corr_y1 + 0.40, 3), round(elev_z + 1.25, 3)],
        ]
        if south_part.rooms:
            s0 = south_part.rooms[0]
            _, (scx, scy) = polygon_area_and_centroid(s0.polygon)
            views[f"f{fl}_{s0.role}"] = [
                [round(s0.bounds_xy[0][0] + 0.65, 3), round(s0.bounds_xy[1][1] - 0.55, 3), round(elev_z + 1.75, 3)],
                [round(scx, 3), round(scy, 3), round(elev_z + 0.85, 3)],
            ]

    # Vertical U-landing Stairwell transitions across all floors
    rise_m = floor_step_z
    n_steps = max(16, math.ceil(rise_m / 0.21))
    step_h = round(rise_m / n_steps, 4)
    for fl in range(eff_shell.num_floors - 1):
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

    # Multi-floor Elevator Core (when enabled by shell)
    if eff_shell.has_elevator and eff_shell.num_floors >= 2:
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
                room_ids_by_floor={fl: f"corridor_f{fl}" for fl in range(eff_shell.num_floors)},
                initial_floor=0,
                speed_mps=1.5,
            )
        )

    w.anchor("spawn", "corridor_f0", (2.0, round(0.5 * (corr_y0 + corr_y1), 3), 0.0), yaw=0.0)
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
        "dressing_summary": dressing_summary,
        "shell": {
            "shell_id": eff_shell.shell_id,
            "footprint_length_m": eff_shell.footprint_length_m,
            "footprint_depth_m": eff_shell.footprint_depth_m,
            "num_floors": eff_shell.num_floors,
            "ceiling_height_m": ceiling_h,
            "has_elevator": eff_shell.has_elevator,
            "has_atrium": has_atrium_bay,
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
