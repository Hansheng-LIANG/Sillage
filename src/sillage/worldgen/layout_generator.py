"""Parametric Multi-Archetype & Multi-Story Indoor WorldSpec Generator (M2.5).

Supports:
  - 6 rich building archetypes:
      * apartment_suite       (living + dining + kitchen + bedroom + study + hallway)
      * office_floor          (lobby + offices + conference + lounge + spine corridor)
      * warehouse_complex     (loading_zone + high-bay storage + packing_room; strictly industrial assets)
      * commercial_mall       (atrium + cafe + retail + showroom + wide concourse)
      * clinic_wing           (lobby + long corridor + bilateral clinic/ward/classroom suites)
      * multi_story_building  (2-3 stacked floors with stairwell floor cutouts, L-landing 20cm stairs & guardrails)
  - Full backward compatibility with linear / L_turn / T_junction / cross_hub topologies
  - Room-Attribute-First Functional Grouping Furnisher + A* collision-free Social ORCA actors.
"""

from __future__ import annotations

import random
from typing import Literal

from sillage.specs.world_spec import (
    DisturbanceSpec,
    ElevationTransitionSpec,
    LightingDisturbanceSpec,
    OcclusionSpec,
    OpeningSpec,
    PhysicsForceSpec,
    RoomSpec,
    SmokeDustZoneSpec,
    StructureSpec,
    WorldMeta,
    WorldSpec,
)
from sillage.worldgen.room_furnisher import (
    furnish_rooms_with_groups,
    plan_collision_free_actors,
)

ThemeType = Literal[
    "residential", "office_corridor", "warehouse", "commercial", "clinic"
]
TopologyType = Literal[
    "linear",
    "L_turn",
    "T_junction",
    "cross_hub",
    "apartment_suite",
    "office_floor",
    "warehouse_complex",
    "commercial_mall",
    "clinic_wing",
    "multi_story_building",
]
DisturbancePreset = Literal[
    "clean", "backlight", "smoke_haze", "physics_stress", "hard_mixed"
]

THEME_CONFIGS: dict[str, dict] = {
    "residential": {
        "room_types": ["living_room", "dining_room", "bedroom", "study", "kitchen"],
        "floors": [
            "polyhaven/wood_floor",
            "polyhaven/laminate_floor_02",
            "polyhaven/marble_01",
        ],
        "corridor_floors": ["polyhaven/wood_floor", "polyhaven/brown_floor_tiles"],
        "walls": ["polyhaven/painted_plaster_wall", "polyhaven/beige_wall_001"],
        "allowed_sources": ["grscenes_home"],
        "ceiling_range": (2.8, 3.1),
    },
    "office_corridor": {
        "room_types": ["lobby", "office", "meeting_room", "lounge"],
        "floors": [
            "polyhaven/marble_01",
            "polyhaven/concrete_floor_01",
            "polyhaven/laminate_floor_02",
        ],
        "corridor_floors": ["polyhaven/concrete_floor_01", "polyhaven/marble_01"],
        "walls": ["polyhaven/painted_plaster_wall", "polyhaven/beige_wall_001"],
        "allowed_sources": ["grscenes_commercial"],
        "ceiling_range": (2.9, 3.3),
    },
    "warehouse": {
        "room_types": ["loading_zone", "storage_bay", "packing_room", "utility_room"],
        "floors": ["polyhaven/concrete_floor_01", "polyhaven/concrete_floor_worn_001"],
        "corridor_floors": [
            "polyhaven/concrete_floor_worn_001",
            "polyhaven/asphalt_02",
        ],
        "walls": ["polyhaven/concrete", "polyhaven/red_brick"],
        "allowed_sources": ["isaac_props", "grscenes_commercial"],
        "ceiling_range": (3.4, 4.2),
    },
    "commercial": {
        "room_types": ["atrium", "retail_hall", "cafe_area", "showroom"],
        "floors": [
            "polyhaven/marble_01",
            "polyhaven/brown_floor_tiles",
            "polyhaven/wood_floor",
        ],
        "corridor_floors": ["polyhaven/marble_01", "polyhaven/concrete_tiles_02"],
        "walls": ["polyhaven/painted_plaster_wall", "polyhaven/beige_wall_001"],
        "allowed_sources": ["grscenes_commercial"],
        "ceiling_range": (3.2, 3.8),
    },
    "clinic": {
        "room_types": ["lobby", "clinic_room", "ward", "classroom"],
        "floors": ["polyhaven/marble_01", "polyhaven/concrete_tiles_02"],
        "corridor_floors": ["polyhaven/marble_01", "polyhaven/concrete_floor_01"],
        "walls": ["polyhaven/painted_plaster_wall", "polyhaven/beige_wall_001"],
        "allowed_sources": ["grscenes_commercial", "grscenes_home"],
        "ceiling_range": (2.9, 3.3),
    },
}

HDRIS_BY_PRESET: dict[str, list[str]] = {
    "clean": ["polyhaven/cayley_interior_2k.exr", "polyhaven/paul_lobe_haus_2k.exr"],
    "backlight": [
        "polyhaven/spruit_sunrise_2k.exr",
        "polyhaven/venice_sunset_2k.exr",
        "polyhaven/belfast_sunset_puresky_2k.exr",
    ],
    "smoke_haze": [
        "polyhaven/empty_warehouse_01_2k.exr",
        "polyhaven/kiara_1_dawn_2k.exr",
    ],
    "physics_stress": [
        "polyhaven/autoshop_01_2k.exr",
        "polyhaven/artist_workshop_2k.exr",
    ],
    "hard_mixed": [
        "polyhaven/spruit_sunrise_2k.exr",
        "polyhaven/dikhololo_night_2k.exr",
        "polyhaven/venice_sunset_2k.exr",
    ],
}


def _rect_center(
    bounds: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[float, float]:
    (x0, y0), (x1, y1) = bounds
    return ((x0 + x1) * 0.5, (y0 + y1) * 0.5)


def _build_disturbance_bundle(
    rooms: list[RoomSpec],
    openings: list[OpeningSpec],
    disturbance_preset: DisturbancePreset,
    rng: random.Random,
) -> DisturbanceSpec:
    corridor_rooms = [
        r for r in rooms if r.room_type == "corridor" and r.floor_index == 0
    ]
    hdri = rng.choice(HDRIS_BY_PRESET[disturbance_preset])
    if disturbance_preset == "clean":
        return DisturbanceSpec(
            lighting=LightingDisturbanceSpec(
                hdri_asset=hdri,
                sun_azimuth_deg=135.0,
                sun_elevation_deg=55.0,
                sun_intensity=1800.0,
            )
        )

    is_backlight = disturbance_preset in ("backlight", "hard_mixed")
    is_smoke = disturbance_preset in ("smoke_haze", "hard_mixed")
    is_phys = disturbance_preset in ("physics_stress", "hard_mixed")

    flicker = (
        [corridor_rooms[0].room_id]
        if (disturbance_preset == "hard_mixed" and corridor_rooms)
        else []
    )
    lighting = LightingDisturbanceSpec(
        hdri_asset=hdri,
        sun_azimuth_deg=180.0 if is_backlight else round(rng.uniform(110.0, 250.0), 1),
        sun_elevation_deg=round(rng.uniform(7.0, 16.0), 1) if is_backlight else 35.0,
        sun_intensity=4500.0 if is_backlight else 2200.0,
        exposure_ev=0.25 if is_backlight else 0.0,
        flicker_rooms=flicker,
    )

    smoke_zones: list[SmokeDustZoneSpec] = []
    if is_smoke and corridor_rooms:
        cr = corridor_rooms[0]
        scx, scy = _rect_center(cr.bounds_xy)
        (sx0, sy0), (sx1, sy1) = cr.bounds_xy
        smoke_zones.append(
            SmokeDustZoneSpec(
                zone_id="corridor_smoke_01",
                vdb_asset="openvdb/smoke2.vdb",
                center_xyz=(
                    round(scx, 2),
                    round(scy, 2),
                    round(cr.elevation_z + 1.0, 2),
                ),
                scale_xyz=(round((sx1 - sx0) * 0.55, 2), round(sy1 - sy0, 2), 1.8),
                density=round(rng.uniform(0.35, 0.65), 2),
                depth_beta=round(rng.uniform(0.28, 0.50), 2),
            )
        )

    occlusions: list[OcclusionSpec] = []
    interior_ops = [op for op in openings if "exterior" not in op.connects]
    if interior_ops:
        op0 = interior_ops[0]
        occlusions.append(
            OcclusionSpec(
                occlusion_id="doorway_curtain_01",
                kind="hanging_curtain",
                anchor_xyz=(op0.center_xy[0], op0.center_xy[1], 2.2),
                coverage_ratio=round(rng.uniform(0.24, 0.38), 2),
            )
        )
    if disturbance_preset == "hard_mixed":
        occlusions.append(
            OcclusionSpec(
                occlusion_id="lens_dust_01",
                kind="lens_smudge",
                coverage_ratio=0.18,
            )
        )

    physics_forces: list[PhysicsForceSpec] = []
    if is_phys and corridor_rooms:
        cr = corridor_rooms[0]
        (cx0, cy0), (cx1, cy1) = cr.bounds_xy
        physics_forces.append(
            PhysicsForceSpec(
                event_id="wet_patch_01",
                kind="friction_patch",
                bounds_xy=(
                    (round(cx0 + (cx1 - cx0) * 0.20, 2), round(cy0 + 0.08, 2)),
                    (round(cx0 + (cx1 - cx0) * 0.65, 2), round(cy1 - 0.08, 2)),
                ),
                friction_static=round(rng.uniform(0.28, 0.42), 2),
                friction_dynamic=round(rng.uniform(0.20, 0.32), 2),
            )
        )
        physics_forces.append(
            PhysicsForceSpec(
                event_id="lateral_impulse_01",
                kind="base_impulse",
                trigger_time_s=round(rng.uniform(7.0, 10.0), 1),
                force_n=(
                    0.0,
                    round(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 55.0), 1),
                    0.0,
                ),
                duration_s=0.25,
            )
        )
        physics_forces.append(
            PhysicsForceSpec(
                event_id="loose_debris_01",
                kind="loose_debris",
                bounds_xy=(
                    (round(cx0 + 0.8, 2), round(cy0 + 0.2, 2)),
                    (round(cx1 - 0.8, 2), round(cy1 - 0.2, 2)),
                ),
            )
        )

    return DisturbanceSpec(
        lighting=lighting,
        smoke_dust=smoke_zones,
        occlusions=occlusions,
        physics_forces=physics_forces,
    )


def generate_indoor_world_spec(
    world_id: str,
    seed: int = 0,
    theme: ThemeType = "office_corridor",
    topology: TopologyType = "L_turn",
    corridor_width_m: float | None = None,
    include_stairs: bool = True,
    num_floors: int = 1,
    num_props: int | None = None,
    num_actors: int = 2,
    density: Literal["sparse", "normal", "cluttered"] = "normal",
    disturbance_preset: DisturbancePreset = "hard_mixed",
) -> WorldSpec:
    """Deterministically generate a semantically furnished, multi-archetype or multi-story WorldSpec."""
    rng = random.Random(seed)

    # Auto-align theme when specific archetype is explicitly requested
    if topology == "apartment_suite" and theme not in ("residential",):
        theme = "residential"
    elif topology == "warehouse_complex":
        theme = "warehouse"
    elif topology == "commercial_mall":
        theme = "commercial"
    elif topology == "clinic_wing":
        theme = "clinic"
    elif topology == "multi_story_building" and num_floors < 2:
        num_floors = 2

    tcfg = THEME_CONFIGS[theme]
    cw = round(
        corridor_width_m if corridor_width_m is not None else rng.uniform(1.65, 2.65), 2
    )
    ceil_h = round(rng.uniform(*tcfg["ceiling_range"]), 2)
    door_w = round(min(max(1.10, cw * 0.72), 1.45), 2)
    stair_steps = rng.choice([2, 3]) if include_stairs else 0
    upper_z = round(0.20 * stair_steps, 2)

    rooms: list[RoomSpec] = []
    openings: list[OpeningSpec] = []
    transitions: list[ElevationTransitionSpec] = []

    def _mk_room(
        rid: str,
        rtype: str,
        bounds: tuple[tuple[float, float], tuple[float, float]],
        floor_idx: int = 0,
        elev_z: float = 0.0,
        ch: float | None = None,
    ) -> RoomSpec:
        is_corr = rtype == "corridor"
        r = RoomSpec(
            room_id=rid,
            room_type=rtype,
            bounds_xy=bounds,
            floor_index=floor_idx,
            elevation_z=round(elev_z, 3),
            ceiling_height=round(
                ch if ch is not None else (min(ceil_h, 2.95) if is_corr else ceil_h), 2
            ),
            floor_material=rng.choice(
                tcfg["corridor_floors"] if is_corr else tcfg["floors"]
            ),
            wall_material=rng.choice(tcfg["walls"]),
            density=density,
            allowed_asset_sources=list(tcfg["allowed_sources"]),
        )
        rooms.append(r)
        return r

    def _add_door(
        oid: str, a: str, b: str, xy: tuple[float, float], mode: str = "open"
    ) -> None:
        openings.append(
            OpeningSpec(
                opening_id=oid,
                connects=(a, b),
                center_xy=(round(xy[0], 2), round(xy[1], 2)),
                width_m=door_w,
                height_m=2.2,
                door_mode=mode,  # type: ignore[arg-type]
            )
        )

    def _add_window(
        oid: str, room_id: str, xy: tuple[float, float], width: float = 2.4
    ) -> None:
        openings.append(
            OpeningSpec(
                opening_id=oid,
                connects=(room_id, "exterior"),
                center_xy=(round(xy[0], 2), round(xy[1], 2)),
                width_m=width,
                height_m=1.9,
                door_mode="none",
            )
        )

    # ------------------------------------------------------------------
    # ARCHETYPE A: TRUE MULTI-STORY BUILDING (2-3 stacked floors)
    # ------------------------------------------------------------------
    if topology == "multi_story_building" or num_floors >= 2:
        n_fl = max(2, min(3, num_floors))
        floor_h = 3.20  # 16 steps * 0.20 m = 3.20 m floor-to-floor (S10-climbable!)
        ceil_h = 3.04  # leaves 0.16 m structural floor slab between stories
        st_w, st_h = 5.6, 5.2
        corr_len = 5.4
        hall_w, hall_h = 5.2, 5.2  # stairwell hall (east side)
        cy = round(st_h * 0.5, 2)
        cx1 = round(st_w + corr_len, 2)
        hx1 = round(cx1 + hall_w, 2)

        floor_room_sets = {
            "residential": [
                ("living_room", "dining_room", "kitchen"),
                ("bedroom", "study", "lounge"),
                ("bedroom", "study", "living_room"),
            ],
            "office_corridor": [
                ("lobby", "office", "meeting_room"),
                ("office", "meeting_room", "lounge"),
                ("office", "lounge", "meeting_room"),
            ],
            "warehouse": [
                ("loading_zone", "storage_bay", "packing_room"),
                ("office", "packing_room", "storage_bay"),
                ("office", "storage_bay", "utility_room"),
            ],
            "commercial": [
                ("atrium", "retail_hall", "cafe_area"),
                ("showroom", "cafe_area", "retail_hall"),
                ("lounge", "showroom", "office"),
            ],
            "clinic": [
                ("lobby", "clinic_room", "ward"),
                ("ward", "clinic_room", "classroom"),
                ("office", "classroom", "ward"),
            ],
        }[theme]

        for fl in range(n_fl):
            fz = round(fl * floor_h, 2)
            r_west, r_north, r_east_type = floor_room_sets[fl % len(floor_room_sets)]
            sid = "start_hall" if fl == 0 else f"west_suite_f{fl}"
            cid = "corridor_east" if fl == 0 else f"corridor_f{fl}"
            hid = f"stair_hall_f{fl}"
            nid = f"north_suite_f{fl}"

            _mk_room(
                sid,
                r_west,
                ((0.0, 0.0), (st_w, st_h)),
                floor_idx=fl,
                elev_z=fz,
                ch=ceil_h,
            )
            _mk_room(
                cid,
                "corridor",
                ((st_w, round(cy - cw / 2.0, 2)), (cx1, round(cy + cw / 2.0, 2))),
                floor_idx=fl,
                elev_z=fz,
                ch=min(ceil_h, 2.85),
            )
            _mk_room(
                hid,
                r_east_type if fl == n_fl - 1 else "lobby",
                ((cx1, -1.7), (hx1, hall_h)),
                floor_idx=fl,
                elev_z=fz,
                ch=ceil_h,
            )
            # North wing attached to corridor
            nw, nh = 5.0, 4.4
            nx0 = round(st_w + (corr_len - nw) * 0.5, 2)
            _mk_room(
                nid,
                r_north,
                (
                    (nx0, round(cy + cw / 2.0, 2)),
                    (round(nx0 + nw, 2), round(cy + cw / 2.0 + nh, 2)),
                ),
                floor_idx=fl,
                elev_z=fz,
                ch=ceil_h,
            )

            _add_door(
                f"door_s_c_f{fl}",
                sid,
                cid,
                (st_w, cy),
                mode="ajar" if fl == 0 else "open",
            )
            _add_door(f"door_c_h_f{fl}", cid, hid, (cx1, cy), mode="open")
            _add_door(
                f"door_c_n_f{fl}",
                cid,
                nid,
                (st_w + corr_len * 0.5, cy + cw / 2.0),
                mode="open",
            )
            _add_window(f"win_west_f{fl}", sid, (0.0, cy), width=2.4)
            _add_window(f"win_east_f{fl}", hid, (hx1, cy), width=2.4)
            _add_window(
                f"win_north_f{fl}", nid, (nx0 + nw * 0.5, cy + cw / 2.0 + nh), width=2.2
            )

            if fl < n_fl - 1:
                # U-landing staircase rising 3.20 m (16 * 0.20 m steps) inside stair_hall
                cutout = (
                    (round(cx1 + 1.35, 2), 0.30),
                    (round(hx1 - 0.30, 2), round(hall_h - 0.30, 2)),
                )
                transitions.append(
                    ElevationTransitionSpec(
                        transition_id=f"stairs_f{fl}_to_f{fl + 1}",
                        kind="stairs",
                        from_room=hid,
                        to_room=f"stair_hall_f{fl + 1}",
                        start_xy=(round(cx1 + 1.95, 2), 0.85),
                        end_xy=(round(cx1 + 1.95, 2), round(hall_h - 0.90, 2)),
                        width_m=1.35,
                        step_height_m=0.20,
                        num_steps=16,
                        stair_shape="U_landing",
                        floor_cutout_xy=cutout,
                        include_guardrails=True,
                    )
                )

    # ------------------------------------------------------------------
    # ARCHETYPE B: FULL SINGLE-STORY BUILDING ARCHETYPES (6 rooms each)
    # ------------------------------------------------------------------
    elif topology in (
        "apartment_suite",
        "office_floor",
        "warehouse_complex",
        "commercial_mall",
        "clinic_wing",
    ):
        w0, h0 = round(rng.uniform(5.4, 6.4), 2), round(rng.uniform(4.8, 5.8), 2)
        cy = round(h0 * 0.5, 2)
        c_len = round(rng.uniform(8.2, 10.2), 2)
        c_y0, c_y1 = round(cy - cw / 2.0, 2), round(cy + cw / 2.0, 2)
        cx1 = round(w0 + c_len, 2)
        ew, eh = round(rng.uniform(5.2, 6.2), 2), round(rng.uniform(4.8, 5.8), 2)

        archetype_rooms = {
            "apartment_suite": (
                "living_room",
                "bedroom",
                "study",
                "dining_room",
                "kitchen",
            ),
            "office_floor": ("lobby", "office", "office", "meeting_room", "lounge"),
            "warehouse_complex": (
                "loading_zone",
                "storage_bay",
                "storage_bay",
                "packing_room",
                "utility_room",
            ),
            "commercial_mall": (
                "atrium",
                "retail_hall",
                "cafe_area",
                "showroom",
                "retail_hall",
            ),
            "clinic_wing": ("lobby", "clinic_room", "clinic_room", "ward", "classroom"),
        }[topology]
        rt_start, rt_n1, rt_n2, rt_s1, rt_east = archetype_rooms

        _mk_room("start_hall", rt_start, ((0.0, 0.0), (w0, h0)))
        _mk_room("corridor_east", "corridor", ((w0, c_y0), (cx1, c_y1)))
        _add_door(
            "door_start_corr", "start_hall", "corridor_east", (w0, cy), mode="ajar"
        )
        _add_window("win_start_west", "start_hall", (0.0, cy))

        # Bilateral rooms branching NORTH and SOUTH off the main corridor spine
        half_c = round(c_len * 0.5, 2)
        n_depth = round(rng.uniform(4.2, 5.0), 2)
        s_depth = round(rng.uniform(4.2, 5.0), 2)

        _mk_room(
            "north_room_1",
            rt_n1,
            ((w0, c_y1), (round(w0 + half_c, 2), round(c_y1 + n_depth, 2))),
        )
        _mk_room(
            "north_room_2",
            rt_n2,
            ((round(w0 + half_c, 2), c_y1), (cx1, round(c_y1 + n_depth, 2))),
        )
        _mk_room(
            "south_room_1",
            rt_s1,
            ((w0 + 0.6, round(c_y0 - s_depth, 2)), (round(cx1 - 0.6, 2), c_y0)),
        )

        _add_door(
            "door_corr_n1",
            "corridor_east",
            "north_room_1",
            (w0 + half_c * 0.5, c_y1),
            mode="open",
        )
        _add_door(
            "door_corr_n2",
            "corridor_east",
            "north_room_2",
            (w0 + half_c * 1.5, c_y1),
            mode="ajar",
        )
        _add_door(
            "door_corr_s1",
            "corridor_east",
            "south_room_1",
            (w0 + c_len * 0.5, c_y0),
            mode="open",
        )
        _add_window(
            "win_n1", "north_room_1", (w0 + half_c * 0.5, c_y1 + n_depth), width=2.0
        )
        _add_window(
            "win_n2", "north_room_2", (w0 + half_c * 1.5, c_y1 + n_depth), width=2.0
        )
        _add_window(
            "win_s1", "south_room_1", (w0 + c_len * 0.5, c_y0 - s_depth), width=2.4
        )

        # East end goal room (optionally split-level with 20 cm stairs)
        _mk_room(
            "goal_room",
            rt_east,
            (
                (cx1, round(cy - eh * 0.5, 2)),
                (round(cx1 + ew, 2), round(cy + eh * 0.5, 2)),
            ),
            elev_z=upper_z,
        )
        if stair_steps > 0:
            stair_len = round(0.42 * stair_steps, 2)
            transitions.append(
                ElevationTransitionSpec(
                    transition_id="stairs_to_goal",
                    kind="stairs",
                    from_room="corridor_east",
                    to_room="goal_room",
                    start_xy=(round(cx1 - stair_len, 2), cy),
                    end_xy=(cx1, cy),
                    width_m=round(max(1.15, cw - 0.16), 2),
                    step_height_m=0.20,
                    num_steps=stair_steps,
                )
            )
        else:
            _add_door(
                "door_corr_goal", "corridor_east", "goal_room", (cx1, cy), mode="open"
            )
        _add_window("win_goal_east", "goal_room", (cx1 + ew, cy), width=2.6)

    # ------------------------------------------------------------------
    # LEGACY TOPOLOGIES (linear / L_turn / T_junction / cross_hub)
    # ------------------------------------------------------------------
    else:

        def _pick_rtype(idx: int) -> str:
            return tcfg["room_types"][idx % len(tcfg["room_types"])]

        w1 = round(rng.uniform(5.2, 6.6), 2)
        h1 = round(rng.uniform(4.8, 5.8), 2)
        cy = round(h1 * 0.5, 2)
        c1_len = round(rng.uniform(4.8, 6.8), 2)
        c1_y0, c1_y1 = round(cy - cw / 2.0, 2), round(cy + cw / 2.0, 2)
        c1_x1 = round(w1 + c1_len, 2)

        _mk_room("start_hall", _pick_rtype(0), ((0.0, 0.0), (w1, h1)))
        _mk_room("corridor_east", "corridor", ((w1, c1_y0), (c1_x1, c1_y1)))
        _add_door(
            "door_start_to_corr",
            "start_hall",
            "corridor_east",
            (w1, cy),
            mode=rng.choice(["ajar", "open"]),
        )

        if topology == "linear":
            w2, h2 = round(rng.uniform(5.0, 6.4), 2), round(rng.uniform(4.8, 5.8), 2)
            _mk_room(
                "goal_room",
                _pick_rtype(1),
                ((c1_x1, 0.0), (round(c1_x1 + w2, 2), h2)),
                elev_z=upper_z,
            )
            if stair_steps > 0:
                stair_len = round(0.42 * stair_steps, 2)
                transitions.append(
                    ElevationTransitionSpec(
                        transition_id="stairs_to_goal",
                        kind="stairs",
                        from_room="corridor_east",
                        to_room="goal_room",
                        start_xy=(round(c1_x1 - stair_len, 2), cy),
                        end_xy=(c1_x1, cy),
                        width_m=round(max(1.15, cw - 0.16), 2),
                        step_height_m=0.20,
                        num_steps=stair_steps,
                    )
                )
            else:
                _add_door(
                    "door_corr_to_goal",
                    "corridor_east",
                    "goal_room",
                    (c1_x1, cy),
                    mode="open",
                )
            _add_window("window_goal_east", "goal_room", (c1_x1 + w2, cy))

        elif topology == "L_turn":
            hub_w = round(max(cw + 1.8, 3.8), 2)
            hub_h = round(max(cw + 1.8, 3.8), 2)
            hub_y0, hub_y1 = round(cy - hub_h / 2.0, 2), round(cy + hub_h / 2.0, 2)
            hub_x1 = round(c1_x1 + hub_w, 2)
            hub_cx = round((c1_x1 + hub_x1) * 0.5, 2)
            _mk_room("corner_hub", _pick_rtype(1), ((c1_x1, hub_y0), (hub_x1, hub_y1)))
            _add_door(
                "door_corr_to_hub",
                "corridor_east",
                "corner_hub",
                (c1_x1, cy),
                mode="open",
            )

            cn_len = round(rng.uniform(4.0, 5.4), 2)
            cn_x0, cn_x1 = round(hub_cx - cw / 2.0, 2), round(hub_cx + cw / 2.0, 2)
            cn_y1 = round(hub_y1 + cn_len, 2)
            _mk_room("corridor_north", "corridor", ((cn_x0, hub_y1), (cn_x1, cn_y1)))
            _add_door(
                "door_hub_to_north",
                "corner_hub",
                "corridor_north",
                (hub_cx, hub_y1),
                mode=rng.choice(["ajar", "open"]),
            )

            gw, gh = round(rng.uniform(5.2, 6.2), 2), round(rng.uniform(4.6, 5.6), 2)
            _mk_room(
                "goal_room",
                _pick_rtype(2),
                (
                    (round(hub_cx - gw / 2.0, 2), cn_y1),
                    (round(hub_cx + gw / 2.0, 2), round(cn_y1 + gh, 2)),
                ),
                elev_z=upper_z,
            )
            if stair_steps > 0:
                stair_len = round(0.42 * stair_steps, 2)
                transitions.append(
                    ElevationTransitionSpec(
                        transition_id="stairs_to_goal",
                        kind="stairs",
                        from_room="corridor_north",
                        to_room="goal_room",
                        start_xy=(hub_cx, round(cn_y1 - stair_len, 2)),
                        end_xy=(hub_cx, cn_y1),
                        width_m=round(max(1.15, cw - 0.16), 2),
                        step_height_m=0.20,
                        num_steps=stair_steps,
                    )
                )
            else:
                _add_door(
                    "door_north_to_goal",
                    "corridor_north",
                    "goal_room",
                    (hub_cx, cn_y1),
                    mode="open",
                )
            _add_window(
                "window_goal_north", "goal_room", (hub_cx, cn_y1 + gh), width=2.6
            )
            _add_window("window_hub_east", "corner_hub", (hub_x1, cy), width=2.0)

        else:
            # T_junction or cross_hub
            hub_w, hub_h = (
                round(rng.uniform(4.6, 5.4), 2),
                round(rng.uniform(4.6, 5.4), 2),
            )
            hub_y0, hub_y1 = round(cy - hub_h / 2.0, 2), round(cy + hub_h / 2.0, 2)
            hub_x1 = round(c1_x1 + hub_w, 2)
            hub_cx = round((c1_x1 + hub_x1) * 0.5, 2)
            _mk_room("central_hub", _pick_rtype(1), ((c1_x1, hub_y0), (hub_x1, hub_y1)))
            _add_door(
                "door_corr_to_hub",
                "corridor_east",
                "central_hub",
                (c1_x1, cy),
                mode="open",
            )

            nw, nh = round(rng.uniform(4.6, 5.6), 2), round(rng.uniform(4.2, 5.0), 2)
            _mk_room(
                "north_wing",
                _pick_rtype(2),
                (
                    (round(hub_cx - nw / 2.0, 2), hub_y1),
                    (round(hub_cx + nw / 2.0, 2), round(hub_y1 + nh, 2)),
                ),
            )
            _add_door(
                "door_hub_to_north",
                "central_hub",
                "north_wing",
                (hub_cx, hub_y1),
                mode=rng.choice(["ajar", "open"]),
            )

            sw, sh = round(rng.uniform(4.6, 5.6), 2), round(rng.uniform(4.2, 5.0), 2)
            _mk_room(
                "south_wing",
                _pick_rtype(3),
                (
                    (round(hub_cx - sw / 2.0, 2), round(hub_y0 - sh, 2)),
                    (round(hub_cx + sw / 2.0, 2), hub_y0),
                ),
            )
            _add_door(
                "door_hub_to_south",
                "central_hub",
                "south_wing",
                (hub_cx, hub_y0),
                mode="open",
            )

            if topology == "cross_hub":
                ew, eh = (
                    round(rng.uniform(4.8, 5.8), 2),
                    round(rng.uniform(4.6, 5.4), 2),
                )
                _mk_room(
                    "east_upper_suite",
                    _pick_rtype(0),
                    (
                        (hub_x1, round(cy - eh / 2.0, 2)),
                        (round(hub_x1 + ew, 2), round(cy + eh / 2.0, 2)),
                    ),
                    elev_z=upper_z,
                )
                if stair_steps > 0:
                    stair_len = round(0.42 * stair_steps, 2)
                    transitions.append(
                        ElevationTransitionSpec(
                            transition_id="stairs_hub_to_east",
                            kind="stairs",
                            from_room="central_hub",
                            to_room="east_upper_suite",
                            start_xy=(round(hub_x1 - stair_len, 2), cy),
                            end_xy=(hub_x1, cy),
                            width_m=1.45,
                            step_height_m=0.20,
                            num_steps=stair_steps,
                        )
                    )
                else:
                    _add_door(
                        "door_hub_to_east",
                        "central_hub",
                        "east_upper_suite",
                        (hub_x1, cy),
                        mode="open",
                    )
                _add_window("window_east_suite", "east_upper_suite", (hub_x1 + ew, cy))
            else:
                _add_window("window_hub_east", "central_hub", (hub_x1, cy))

    # Stage 1 -> 2 -> 3: Room-Attribute Functional Grouping + Enrichment
    props, placed_boxes = furnish_rooms_with_groups(
        rooms=rooms,
        openings=openings,
        transitions=transitions,
        seed=seed,
        theme=theme,
    )

    if num_props is not None:
        if num_props < 0:
            raise ValueError("Negative object count")
        # Round robin avoids exhausting the budget on the first room.
        queues = [[p for p in props if p.room_id == r.room_id] for r in rooms]
        props = [
            q[i]
            for i in range(max(map(len, queues), default=0))
            for q in queues
            if i < len(q)
        ][:num_props]
        for r in rooms:
            r.attributes.update(requested_total=num_props, placed_total=len(props))

    # Stage 4: Collision-Free Multi-Waypoint Social Actors (across all floors)
    actors = plan_collision_free_actors(
        rooms=rooms,
        openings=openings,
        transitions=transitions,
        placed_boxes=placed_boxes,
        num_actors=num_actors,
        seed=seed,
    )

    disturbances = _build_disturbance_bundle(rooms, openings, disturbance_preset, rng)
    actual_floors = max((r.floor_index for r in rooms), default=0) + 1

    return WorldSpec(
        meta=WorldMeta(
            world_id=world_id,
            schema_version="0.2.0",
            seed=seed,
            domain="indoor",
            theme=theme,
            building_archetype=topology,
            num_floors=actual_floors,
            tags=[
                topology,
                disturbance_preset,
                f"floors_{actual_floors}",
                f"cw_{cw:.1f}m",
                "functional_grouped",
            ],
        ),
        structure=StructureSpec(
            min_clearance_m=min(0.85, round(cw * 0.6, 2)),
            rooms=rooms,
            openings=openings,
            elevation_transitions=transitions,
        ),
        props=props,
        actors=actors,
        disturbances=disturbances,
    )
