"""W2 · Compound Skyscraper Architectural Grammar (10-40+ Story Setback Towers).

Generates realistic mixed-use high-rise towers with:
  - Wide-footprint Podium (Retail Atrium & Grand Lobby, tall 4.2m ceilings)
  - Mechanical / Fire-Refuge Transfer Floors
  - Stepped Setback Mid-Rise Office Tower (dual-monitor pods, glass meeting rooms)
  - Narrower Upper Sky-Crown Hotel Suites (warm oak king suites & exec lounges)
  - Multi-Core Vertical Circulation: Dual U-Stairwells + Low-Zone & Express High-Zone Elevator Banks
  - Curtain-Wall Perimeter Glazing on all setback tiers
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.world_spec import ElevatorCoreSpec, WorldSpec
from sillage.worldgen.modular.furniture_groups import (
    load_receptacle_priors,
    place_furniture_group,
    recipe_for_role,
)
from sillage.worldgen.modular.interior_dresser import dress_building_interiors
from sillage.worldgen.modular.styles import get_building_style


@dataclass(frozen=True)
class TowerZoneSpec:
    zone_name: str
    floor_start: int
    floor_end: int  # inclusive
    footprint_length_m: float
    footprint_depth_m: float
    ceiling_height_m: float
    roles_south: tuple[str, ...]
    roles_north: tuple[str, ...]
    zone_theme: str


@dataclass(frozen=True)
class CompoundTowerSpec:
    tower_id: str
    num_floors: int = 20
    podium_floors: int = 3
    refuge_floors: tuple[int, ...] = (3, 13)
    base_length_m: float = 28.0
    base_depth_m: float = 18.0
    mid_length_m: float = 23.0
    mid_depth_m: float = 15.2
    crown_length_m: float = 19.0
    crown_depth_m: float = 13.4

    def zone_for_floor(self, fl: int) -> TowerZoneSpec:
        if fl < self.podium_floors:
            return TowerZoneSpec(
                zone_name="podium_retail_atrium",
                floor_start=0,
                floor_end=self.podium_floors - 1,
                footprint_length_m=self.base_length_m,
                footprint_depth_m=self.base_depth_m,
                ceiling_height_m=4.2,
                roles_south=("atrium_plaza" if fl == 0 else "fashion_boutique", "fashion_boutique", "convenience_mart"),
                roles_north=("cafe_bistro", "book_showroom"),
                zone_theme="retail_mall",
            )
        if fl in self.refuge_floors:
            is_upper = fl >= (self.num_floors // 2)
            L = self.crown_length_m if is_upper else self.mid_length_m
            D = self.crown_depth_m if is_upper else self.mid_depth_m
            return TowerZoneSpec(
                zone_name="refuge_mechanical",
                floor_start=fl,
                floor_end=fl,
                footprint_length_m=L,
                footprint_depth_m=D,
                ceiling_height_m=3.8,
                roles_south=("lobby", "tool_locker"),
                roles_north=("qc_office",),
                zone_theme="warehouse_factory",
            )
        crown_start = max(self.podium_floors + 2, int(round(self.num_floors * 0.68)))
        if fl < crown_start:
            return TowerZoneSpec(
                zone_name="midrise_office_tower",
                floor_start=self.podium_floors,
                floor_end=crown_start - 1,
                footprint_length_m=self.mid_length_m,
                footprint_depth_m=self.mid_depth_m,
                ceiling_height_m=3.4,
                roles_south=("open_office", "meeting_room", "exec_office"),
                roles_north=("wet_lab" if fl % 3 == 0 else "open_office", "break_lounge"),
                zone_theme="office_lab",
            )
        return TowerZoneSpec(
            zone_name="highrise_hotel_crown",
            floor_start=crown_start,
            floor_end=self.num_floors - 1,
            footprint_length_m=self.crown_length_m,
            footprint_depth_m=self.crown_depth_m,
            ceiling_height_m=3.25,
            roles_south=("guest_king", "exec_suite"),
            roles_north=("guest_king", "all_day_dining" if fl == self.num_floors - 1 else "fitness_lounge"),
            zone_theme="hotel_residence",
        )


def build_skyscraper(
    *,
    num_floors: int = 20,
    world_id: str | None = None,
    seed: int = 9200,
    choose: Callable | None = None,
    dressing: str = "rich",
    dress_key_floors_only: bool = False,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Build a multi-zone setback skyscraper (default 20 floors) with dual elevator banks & dual stairs.

    All setback tiers stay centered around the vertical structural core `(cx = base_L/2, cy = base_D/2)`
    so elevator shafts and dual fire-escape stairwells align continuously from Floor 0 to Roof!
    """
    nf = max(6, min(60, int(num_floors)))
    wid = world_id or f"sillage_skyscraper_{nf}f_s{seed}"
    refuges = tuple(sorted({3, max(6, int(round(nf * 0.65)))}))
    tower = CompoundTowerSpec(tower_id=wid, num_floors=nf, podium_floors=3, refuge_floors=refuges)
    style = get_building_style("skyscraper_mixed", style_id="skyscraper_mixed_glass", seed=seed)
    priors = load_receptacle_priors(None)

    w = WorldBuilder(wid, seed=seed)
    w.meta.theme = "skyscraper_mixed"
    w.meta.building_archetype = f"compound_setback_skyscraper_{nf}f"
    w.meta.num_floors = nf
    w.meta.streaming_enabled = True
    w.meta.tags.extend(
        [
            "skyscraper_v02",
            "streaming_payloads",
            "vcore:dual_elevator_banks_dual_stairs",
            f"floors:{nf}",
        ]
    )

    # Fixed central spine coordinates so all setback tiers share continuous vertical cores!
    cx_tower = tower.base_length_m * 0.5  # 14.0 m
    cy_tower = tower.base_depth_m * 0.5   # 9.0 m
    corr_w = 2.6
    corr_y0 = round(cy_tower - corr_w * 0.5, 3)  # 7.7 m
    corr_y1 = round(cy_tower + corr_w * 0.5, 3)  # 10.3 m

    # Continuous vertical cores sitting inside crown footprint (X in [4.5..23.5], Y in [2.3..15.7])
    # West Fire Stairwell: X=[5.0..8.6], East Fire Stairwell: X=[19.4..23.0]
    stair_w_bounds = ((5.0, corr_y1), (8.6, round(corr_y1 + 4.8, 3)))
    stair_e_bounds = ((19.4, corr_y1), (23.0, round(corr_y1 + 4.8, 3)))
    # Dual Elevator Banks directly adjacent to corridor center:
    # Low-Zone Bank (0..mid_top): X=[11.4..13.6], High-Zone Express Bank (0 + refuge + crown): X=[14.4..16.6]
    elev_low_bounds = ((11.4, corr_y1), (13.6, round(corr_y1 + 2.3, 3)))
    elev_high_bounds = ((14.4, corr_y1), (16.6, round(corr_y1 + 2.3, 3)))
    stair_w_cut = ((5.3, round(corr_y1 + 1.15, 3)), (8.05, round(corr_y1 + 4.65, 3)))
    stair_e_cut = ((19.7, round(corr_y1 + 1.15, 3)), (22.45, round(corr_y1 + 4.65, 3)))

    z_cursor = 0.0
    floor_elevations: list[float] = []
    floor_zones: list[dict[str, Any]] = []
    key_floors = {0, 1, 2, refuges[0], min(nf - 1, 8), refuges[-1], nf - 1}

    for fl in range(nf):
        zone = tower.zone_for_floor(fl)
        z_fl = round(z_cursor, 4)
        floor_elevations.append(z_fl)
        h_fl = zone.ceiling_height_m
        z_cursor += h_fl + 0.16

        x0 = round(cx_tower - zone.footprint_length_m * 0.5, 3)
        x1 = round(cx_tower + zone.footprint_length_m * 0.5, 3)
        y0 = round(cy_tower - zone.footprint_depth_m * 0.5, 3)
        y1 = round(cy_tower + zone.footprint_depth_m * 0.5, 3)

        floor_zones.append(
            {
                "floor_index": fl,
                "zone_name": zone.zone_name,
                "zone_theme": zone.zone_theme,
                "elevation_z": z_fl,
                "ceiling_height_m": h_fl,
                "bounds_xy": [[x0, y0], [x1, y1]],
            }
        )

        fb = w.add_floor(f"floor_{fl:02d}", elevation_z=z_fl, height=h_fl)
        corr_id = f"corridor_f{fl:02d}"
        fb.add_room(
            corr_id,
            "corridor",
            bounds_xy=((x0, corr_y0), (x1, corr_y1)),
            floor_material=style.floor_material_for("corridor"),
            wall_material=style.wall_material_for("corridor"),
            style=style.style_id,
            attributes={
                "role": "corridor",
                "zone_name": zone.zone_name,
                "floor_program_label": f"{fl + 1}F {zone.zone_name.replace('_', ' ').title()}",
                "lighting": dict(style.lighting),
            },
        )

        # Dual fire-escape stairwells (West + East)
        for stag, sbounds, scut in (("w", stair_w_bounds, stair_w_cut), ("e", stair_e_bounds, stair_e_cut)):
            sid = f"stair_{stag}_f{fl:02d}"
            s_attrs: dict[str, Any] = {"role": "stairwell", "lighting": dict(style.lighting)}
            if fl > 0:
                s_attrs["floor_cutout_xy"] = [list(scut[0]), list(scut[1])]
            if fl < nf - 1:
                s_attrs["ceiling_cutout_xy"] = [list(scut[0]), list(scut[1])]
            fb.add_room(
                sid,
                "stairwell",
                bounds_xy=sbounds,
                floor_material=style.floor_material_for("stairwell"),
                wall_material=style.wall_material_for("stairwell"),
                style=style.style_id,
                attributes=s_attrs,
            )
            fb.connect(
                corr_id,
                sid,
                (round(0.5 * (sbounds[0][0] + sbounds[1][0]), 3), corr_y1),
                width_m=1.6,
                door_mode="open",
                opening_id=f"open_{corr_id}_{sid}",
            )

        # South wing rooms along full setback width [x0..x1]
        n_s = len(zone.roles_south)
        sw = (x1 - x0) / n_s
        rooms_this_floor: list[tuple[str, str, tuple[tuple[float, float], tuple[float, float]], str]] = []
        for si, role in enumerate(zone.roles_south):
            rx0 = round(x0 + si * sw, 3)
            rx1 = round(x0 + (si + 1) * sw, 3)
            rid = f"f{fl:02d}_s{si}_{role}"
            fb.add_room(
                rid,
                "lobby" if "lobby" in role or "plaza" in role else "office",
                bounds_xy=((rx0, y0), (rx1, corr_y0)),
                floor_material=style.floor_material_for(role),
                wall_material=style.wall_material_for(role),
                style=style.style_id,
                attributes={"role": role, "zone_name": zone.zone_name, "lighting": dict(style.lighting)},
            )
            door_x = round(0.5 * (rx0 + rx1), 3)
            fb.connect(
                corr_id,
                rid,
                (door_x, corr_y0),
                width_m=1.4 if role in ("atrium_plaza", "lobby") else 1.05,
                door_mode="open" if role in ("atrium_plaza", "lobby") else "closed_pushable",
                opening_id=f"door_{rid}",
            )
            # Curtain-wall facade windows along South exterior
            if (rx1 - rx0) >= 2.4:
                fb.window(rid, (door_x, y0), width_m=round(min(3.2, (rx1 - rx0) - 1.1), 2), height_m=round(min(2.1, h_fl - 1.1), 2), opening_id=f"win_{rid}_s")
            rooms_this_floor.append((rid, role, ((rx0, y0), (rx1, corr_y0)), "N"))

        # North wing rooms flanking the stairwells & elevator shafts (West bay + Center-North bay + East bay where width permits)
        north_bays = []
        if stair_w_bounds[0][0] - x0 >= 3.0:
            north_bays.append((x0, stair_w_bounds[0][0]))
        if stair_e_bounds[0][0] - stair_w_bounds[1][0] >= 3.2:
            # North of elevator shaft [y_elev_top .. y1] if podium wide enough, else central north bay between stairs
            if y1 - elev_low_bounds[1][1] >= 2.6:
                north_bays.append((stair_w_bounds[1][0], stair_e_bounds[0][0]))
        if x1 - stair_e_bounds[1][0] >= 3.0:
            north_bays.append((stair_e_bounds[1][0], x1))

        for ni, (bx0, bx1) in enumerate(north_bays):
            role = zone.roles_north[ni % len(zone.roles_north)]
            by0 = elev_low_bounds[1][1] if (bx0 >= stair_w_bounds[1][0] - 0.1 and bx1 <= stair_e_bounds[0][0] + 0.1) else corr_y1
            if y1 - by0 < 2.2:
                continue
            rid = f"f{fl:02d}_n{ni}_{role}"
            fb.add_room(
                rid,
                "office",
                bounds_xy=((round(bx0, 3), round(by0, 3)), (round(bx1, 3), y1)),
                floor_material=style.floor_material_for(role),
                wall_material=style.wall_material_for(role),
                style=style.style_id,
                attributes={"role": role, "zone_name": zone.zone_name, "lighting": dict(style.lighting)},
            )
            door_x = round(0.5 * (bx0 + bx1), 3)
            if abs(by0 - corr_y1) < 0.05:
                fb.connect(corr_id, rid, (door_x, corr_y1), width_m=1.05, door_mode="closed_pushable", opening_id=f"door_{rid}")
            else:
                # Connect central north bay strictly along shared vertical wall overlap with stair_w_f{fl}
                ov_y0 = max(by0, stair_w_bounds[0][1])
                ov_y1 = min(y1, stair_w_bounds[1][1])
                door_y = round(0.5 * (ov_y0 + ov_y1), 3)
                dw = round(min(1.05, max(0.75, (ov_y1 - ov_y0) - 0.35)), 2)
                fb.connect(f"stair_w_f{fl:02d}", rid, (round(bx0, 3), door_y), width_m=dw, door_mode="closed_pushable", opening_id=f"door_{rid}")
            if (bx1 - bx0) >= 2.4:
                fb.window(rid, (door_x, y1), width_m=round(min(3.0, (bx1 - bx0) - 1.1), 2), height_m=round(min(2.0, h_fl - 1.1), 2), opening_id=f"win_{rid}_n")
            rooms_this_floor.append((rid, role, ((round(bx0, 3), round(by0, 3)), (round(bx1, 3), y1)), "S"))

        # Populate furniture groups on every floor (fast & collision-free)
        if not dress_key_floors_only or fl in key_floors:
            for rid, role, rbounds, dside in rooms_this_floor:
                (rx0, ry0), (rx1, ry1) = rbounds
                poly = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)]
                recipe = recipe_for_role(role)
                place_furniture_group(
                    w,
                    choose,
                    room_id=rid,
                    room_role=role,
                    room_polygon=poly,
                    elevation_z=z_fl,
                    door_side=dside,
                    door_openings=w.structure.openings,
                    recipe=recipe,
                    seed=seed + fl * 41,
                    priors=priors,
                    state="normal",
                    placed_footprints=[],
                    emit_anchor=(fl == 0),
                )

    # Vertical U-landing stair flights on BOTH West and East fire stairwells across ALL floors
    for fl in range(nf - 1):
        rise = round(floor_elevations[fl + 1] - floor_elevations[fl], 4)
        n_steps = max(16, math.ceil(rise / 0.21))
        step_h = round(rise / n_steps, 4)
        for stag, scut in (("w", stair_w_cut), ("e", stair_e_cut)):
            w.transition(
                transition_id=f"stair_{stag}_f{fl:02d}_to_f{fl + 1:02d}",
                kind="stairs",
                from_room=f"stair_{stag}_f{fl:02d}",
                to_room=f"stair_{stag}_f{fl + 1:02d}",
                start_xy=(round(scut[0][0] + 0.55, 3), scut[0][1]),
                end_xy=(round(scut[1][0] - 0.55, 3), scut[0][1]),
                width_m=1.05,
                step_height_m=step_h,
                num_steps=n_steps,
                stair_shape="U_landing",
                floor_cutout_xy=scut,
                include_guardrails=True,
            )

    # Multi-Core Dual Elevator Banks: Low-Zone Bank + High-Zone Express Bank!
    mid_top = min(nf - 1, refuges[-1])
    low_floors = list(range(0, mid_top + 1))
    high_floors = sorted({0, *range(mid_top, nf)})
    w.structure.elevators.append(
        ElevatorCoreSpec(
            elevator_id="elev_low_bank",
            kind="passenger",
            shaft_bounds_xy=elev_low_bounds,
            door_side="S",
            door_width_m=1.20,
            door_height_m=2.15,
            floor_indices=low_floors,
            room_ids_by_floor={fl: f"corridor_f{fl:02d}" for fl in low_floors},
            initial_floor=0,
            speed_mps=2.2,
        )
    )
    w.structure.elevators.append(
        ElevatorCoreSpec(
            elevator_id="elev_high_express",
            kind="passenger",
            shaft_bounds_xy=elev_high_bounds,
            door_side="S",
            door_width_m=1.20,
            door_height_m=2.15,
            floor_indices=high_floors,
            room_ids_by_floor={fl: f"corridor_f{fl:02d}" for fl in high_floors},
            initial_floor=0,
            speed_mps=3.5,
        )
    )

    w.anchor("spawn", "corridor_f00", (round(cx_tower - 6.0, 3), cy_tower, 0.0), yaw=0.0)
    spec = w.build()

    # Run 4-tier dressing cleanly (glass partitions + rugs + curtains + wall signs + clutter)
    dressing_summary = dress_building_interiors(
        spec,
        choose=choose,
        seed=seed + 503,
        dressing_level=dressing,
        glass_partition_roles=style.glass_partition_roles,
    )
    spec.disturbances.lighting.hdri_asset = style.hdri_asset
    spec.disturbances.lighting.sun_intensity = 3400.0
    spec.disturbances.lighting.sun_azimuth_deg = -50.0
    spec.disturbances.lighting.sun_elevation_deg = 28.0

    total_h = round(z_cursor, 2)
    meta = {
        "world_id": wid,
        "num_floors": nf,
        "total_height_m": total_h,
        "podium_floors": tower.podium_floors,
        "refuge_floors": list(refuges),
        "elevator_banks": [
            {"elevator_id": "elev_low_bank", "floors": low_floors},
            {"elevator_id": "elev_high_express", "floors": high_floors},
        ],
        "stairwell_cores": 2,
        "zones": floor_zones,
        "rooms_count": len(spec.structure.rooms),
        "props_count": len(spec.props),
        "dressing_summary": dressing_summary,
    }
    return spec, meta
