"""W1 · Fast-Forward Living Entropy Engine (Circadian Aging Synthesizer).

Instead of requiring 24 hours of real-time physics simulation to accumulate authentic human
living traces, `apply_living_entropy` deterministically fast-forwards an intact `L1` WorldSpec
to a realistic lived-in `L2` state for a requested `(time_of_day, aging_days, entropy_level)`:

  1. Collision-checked chair pull-out & yaw scatter (seats left slightly askew after use)
  2. Circadian room door-ajar distribution & room-lighting occupancy patterns
  3. Accumulated lived-in floor/corridor traces (delivery boxes, relocated carts, wet spills)
  4. Emits a schema-compliant `L1 -> L2` change ledger fully interoperable with `diff_lifecycle`
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any

from sillage.specs.structure import contains, rectangles
from sillage.specs.world_spec import PhysicsForceSpec, PropSpec, RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline


CIRCADIAN_PROFILES: dict[str, dict[str, Any]] = {
    "morning_rush": {
        "door_open_prob": 0.65,
        "chair_pull_prob": 0.45,
        "lights_on_prob": 0.90,
        "spill_multiplier": 0.8,
        "delivery_boxes": 2,
    },
    "midday_busy": {
        "door_open_prob": 0.80,
        "chair_pull_prob": 0.70,
        "lights_on_prob": 0.95,
        "spill_multiplier": 1.2,
        "delivery_boxes": 3,
    },
    "afternoon_cluttered": {
        "door_open_prob": 0.72,
        "chair_pull_prob": 0.85,
        "lights_on_prob": 0.85,
        "spill_multiplier": 1.4,
        "delivery_boxes": 4,
    },
    "night_shift": {
        "door_open_prob": 0.30,
        "chair_pull_prob": 0.60,
        "lights_on_prob": 0.32,
        "spill_multiplier": 0.5,
        "delivery_boxes": 2,
    },
}


def _room_poly(room: RoomSpec) -> list[tuple[float, float]]:
    return outline(room)


def _sample_corridor_xy(
    room: RoomSpec,
    poly: list[tuple[float, float]],
    door_centers: list[tuple[float, float]],
    rng: random.Random,
    *,
    wall_margin_m: float = 0.34,
    door_clearance_m: float = 0.72,
    prefer_edge: bool = False,
) -> tuple[float, float]:
    from sillage.specs.structure import (
        edges as _poly_edges,
        is_axis_aligned,
        point_min_distance_to_boundary,
        polygon_interior_point,
        polygon_safe_interior_point,
    )

    b_edges = _poly_edges(poly)
    if is_axis_aligned(poly):
        rects = [
            rc
            for rc in rectangles(poly)
            if (rc[1][0] - rc[0][0]) >= 2.0 * wall_margin_m + 0.1
            and (rc[1][1] - rc[0][1]) >= 2.0 * wall_margin_m + 0.1
        ]
        if not rects:
            rects = list(rectangles(poly)) or [room.bounds_xy]
    else:
        rects = [room.bounds_xy]

    for _ in range(64):
        (rx0, ry0), (rx1, ry1) = rng.choice(rects)
        lo_x = min(0.5 * (rx0 + rx1), rx0 + wall_margin_m)
        hi_x = max(0.5 * (rx0 + rx1), rx1 - wall_margin_m)
        lo_y = min(0.5 * (ry0 + ry1), ry0 + wall_margin_m)
        hi_y = max(0.5 * (ry0 + ry1), ry1 - wall_margin_m)
        cx = rng.uniform(lo_x, hi_x)
        if prefer_edge and is_axis_aligned(poly) and (hi_y - lo_y) > 0.15:
            cy = lo_y if rng.random() < 0.5 else hi_y
        else:
            cy = rng.uniform(lo_y, hi_y)
        if not contains(poly, cx, cy):
            continue
        if point_min_distance_to_boundary(cx, cy, b_edges) < wall_margin_m - 1e-4:
            continue
        if any(math.hypot(cx - dx, cy - dy) < door_clearance_m for dx, dy in door_centers):
            continue
        return (round(cx, 3), round(cy, 3))

    safe_pt = polygon_safe_interior_point(poly, min_margin=wall_margin_m)
    if safe_pt is not None:
        return (round(safe_pt[0], 3), round(safe_pt[1], 3))
    ix, iy = polygon_interior_point(poly)
    return (round(ix, 3), round(iy, 3))


def apply_living_entropy(
    l1_spec: WorldSpec,
    *,
    time_of_day: str = "afternoon_cluttered",
    aging_days: int = 7,
    entropy_level: float = 0.65,
    seed: int = 42,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Fast-forward `l1_spec` to a lived-in `L2` state with a complete `L1 -> L2` ledger."""
    if time_of_day not in CIRCADIAN_PROFILES:
        raise ValueError(f"Unknown time_of_day {time_of_day!r}; valid={sorted(CIRCADIAN_PROFILES)}")
    entropy = max(0.0, min(1.0, float(entropy_level)))
    days_scale = min(1.0, 0.35 + 0.65 * math.log1p(max(0, aging_days)) / math.log1p(14.0))
    eff = entropy * days_scale
    prof = CIRCADIAN_PROFILES[time_of_day]

    digest = hashlib.sha256(f"entropy:{l1_spec.meta.world_id}:{time_of_day}:{aging_days}:{seed}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))

    l2 = l1_spec.model_copy(deep=True)
    l2.meta.world_id = f"{l1_spec.meta.world_id}_l2_entropy_{time_of_day}"
    for tag in ("lifecycle:L2_entropy", f"time_of_day:{time_of_day}", f"aging_days:{aging_days}"):
        if tag not in l2.meta.tags:
            l2.meta.tags.append(tag)

    polys = {r.room_id: _room_poly(r) for r in l2.structure.rooms}

    # 1. Circadian door-ajar distributions
    doors_changed: list[dict[str, Any]] = []
    for op in l2.structure.openings:
        if "exterior" in op.connects or op.door_mode in ("open", "none"):
            continue
        if rng.random() < prof["door_open_prob"] * (0.5 + 0.5 * eff):
            angle = round(rng.uniform(18.0, 82.0), 1)
            op.door_mode = "ajar"
            op.initial_angle_deg = angle
            doors_changed.append({"opening_id": op.opening_id, "angle_deg": angle})

    # 2. Collision-checked chair pull-out & yaw scatter (authentic human usage traces!)
    props_moved: list[dict[str, Any]] = []
    existing_by_room: dict[str, list[tuple[str, float, float, float]]] = {}
    for p in l2.props:
        if p.parent_prop_id is not None or p.pose_xyz_yaw is None or p.attributes.get("visual_only"):
            continue
        sz = p.attributes.get("size_xyz", (0.55, 0.55, 0.55))
        existing_by_room.setdefault(p.room_id, []).append(
            (p.prop_id, float(p.pose_xyz_yaw[0]), float(p.pose_xyz_yaw[1]), max(float(sz[0]), float(sz[1])) * 0.45)
        )

    for p in l2.props:
        if p.category not in ("chair", "office_chair", "stool") or p.pose_xyz_yaw is None or p.parent_prop_id is not None:
            continue
        if rng.random() > prof["chair_pull_prob"] * eff:
            continue
        px, py, pz, yaw = [float(v) for v in p.pose_xyz_yaw]
        pull_m = rng.uniform(0.10, 0.26) * max(0.4, eff)
        dyaw = math.radians(rng.uniform(-24.0, 24.0))
        nx = px - math.cos(yaw) * pull_m
        ny = py - math.sin(yaw) * pull_m
        poly = polys.get(p.room_id)
        if poly is None or not contains(poly, nx, ny):
            continue
        # Ensure chair does not collide with another prop in the same room
        others = existing_by_room.get(p.room_id, [])
        if any(oid != p.prop_id and math.hypot(nx - ox, ny - oy) < (orad + 0.30) for oid, ox, oy, orad in others):
            continue
        p.pose_xyz_yaw = (round(nx, 4), round(ny, 4), round(pz, 4), round(yaw + dyaw, 4))
        p.attributes["entropy_perturbed"] = True
        props_moved.append(
            {
                "prop_id": p.prop_id,
                "category": p.category,
                "room_id": p.room_id,
                "delta_m": round(pull_m, 3),
                "reason": "chair_pullout_after_use",
            }
        )

    # 3. Relocate 1-2 mobile carts/wheelchairs slightly along room/corridor (collision-safe)
    mobile_cats = {"wheelchair", "crash_cart", "luggage_cart", "pallet_jack", "cart"}
    for p in l2.props:
        if p.category not in mobile_cats or p.pose_xyz_yaw is None:
            continue
        if rng.random() > 0.65 * max(0.4, eff):
            continue
        px, py, pz, yaw = [float(v) for v in p.pose_xyz_yaw]
        poly = polys.get(p.room_id)
        if poly is None:
            continue
        for _ in range(12):
            ang = rng.uniform(-math.pi, math.pi)
            step = rng.uniform(0.35, 0.95)
            nx, ny = px + math.cos(ang) * step, py + math.sin(ang) * step
            if not contains(poly, nx, ny):
                continue
            others = existing_by_room.get(p.room_id, [])
            if any(oid != p.prop_id and math.hypot(nx - ox, ny - oy) < (orad + 0.55) for oid, ox, oy, orad in others):
                continue
            dx_shift = round(nx, 4) - px
            dy_shift = round(ny, 4) - py
            p.pose_xyz_yaw = (round(nx, 4), round(ny, 4), round(pz, 4), round(yaw + rng.uniform(-0.4, 0.4), 4))
            p.attributes["entropy_perturbed"] = True
            for child in l2.props:
                if (
                    child.parent_prop_id == p.prop_id
                    or child.attributes.get("supported_by") == p.prop_id
                ) and child.pose_xyz_yaw is not None:
                    cx_c, cy_c, cz_c, cyaw_c = [float(v) for v in child.pose_xyz_yaw]
                    child.pose_xyz_yaw = (
                        round(cx_c + dx_shift, 4),
                        round(cy_c + dy_shift, 4),
                        round(cz_c, 4),
                        round(cyaw_c, 4),
                    )
            props_moved.append(
                {
                    "prop_id": p.prop_id,
                    "category": p.category,
                    "room_id": p.room_id,
                    "delta_m": round(step, 3),
                    "reason": "daily_mobile_equipment_shift",
                }
            )
            break

    # 4. Corridor delivery packages / floor wet spills (floor-isolated!)
    props_added: list[dict[str, Any]] = []
    spills_added: list[dict[str, Any]] = []
    corridors = [r for r in l2.structure.rooms if r.room_type == "corridor"]
    existing_ids = {p.prop_id for p in l2.props}
    doors_by_room: dict[str, list[tuple[float, float]]] = {}
    for op in l2.structure.openings:
        for rid_c in op.connects:
            if rid_c != "exterior":
                doors_by_room.setdefault(rid_c, []).append(
                    (float(op.center_xy[0]), float(op.center_xy[1]))
                )

    n_boxes = max(1, int(round(prof["delivery_boxes"] * eff)))
    for b_idx in range(n_boxes):
        if not corridors:
            break
        cr = corridors[b_idx % len(corridors)]
        bx, by = _sample_corridor_xy(
            cr,
            polys[cr.room_id],
            doors_by_room.get(cr.room_id, []),
            rng,
            wall_margin_m=0.34,
            door_clearance_m=0.72,
            prefer_edge=True,
        )
        pid = f"entropy_delivery_box_{b_idx:02d}"
        while pid in existing_ids:
            pid += "_x"
        existing_ids.add(pid)
        l2.props.append(
            PropSpec(
                prop_id=pid,
                category="cardboard_box",
                room_id=cr.room_id,
                placement="explicit",
                pose_xyz_yaw=(bx, by, round(cr.elevation_z, 4), round(rng.uniform(-0.35, 0.35), 4)),
                physics_mode="dynamic_pushable",
                mass_kg=3.2,
                attributes={"size_xyz": [0.44, 0.36, 0.34], "material_hint": "cardboard", "entropy_spawned": True},
            )
        )
        props_added.append({"prop_id": pid, "room_id": cr.room_id, "category": "cardboard_box"})

    n_spills = max(1, int(round(1.5 * prof["spill_multiplier"] * max(0.4, eff))))
    for s_idx in range(min(n_spills, len(corridors))):
        cr = corridors[s_idx % len(corridors)]
        sx, sy = _sample_corridor_xy(
            cr,
            polys[cr.room_id],
            doors_by_room.get(cr.room_id, []),
            rng,
            wall_margin_m=0.58,
            door_clearance_m=0.75,
            prefer_edge=False,
        )
        ev_id = f"entropy_spill_f{cr.floor_index}_{s_idx:02d}"
        l2.disturbances.physics_forces.append(
            PhysicsForceSpec(
                event_id=ev_id,
                kind="friction_patch",
                bounds_xy=((round(sx - 0.55, 3), round(sy - 0.45, 3)), (round(sx + 0.55, 3), round(sy + 0.45, 3))),
                bounds_z=(round(cr.elevation_z - 0.15, 3), round(cr.elevation_z + 0.35, 3)),
                floor_index=cr.floor_index,
                room_id=cr.room_id,
                friction_static=0.24,
                friction_dynamic=0.20,
            )
        )
        spills_added.append({"event_id": ev_id, "floor_index": cr.floor_index, "room_id": cr.room_id})

    # 5. Circadian room lighting occupancy state
    lights_toggled: list[dict[str, Any]] = []
    for r in l2.structure.rooms:
        if r.room_type in ("corridor", "stairwell"):
            continue
        is_on = rng.random() < prof["lights_on_prob"]
        r.attributes["entropy_light_on"] = is_on
        if not is_on:
            r.attributes["l2_light_factor"] = 0.18
            lights_toggled.append({"room_id": r.room_id, "state": "dimmed_unoccupied"})
        else:
            r.attributes.pop("l2_light_factor", None)

    ledger: dict[str, Any] = {
        "schema": "sillage.living_entropy_ledger.v1",
        "source_world_id": l1_spec.meta.world_id,
        "target_world_id": l2.meta.world_id,
        "time_of_day": time_of_day,
        "aging_days": aging_days,
        "entropy_level": round(entropy, 3),
        "effective_entropy": round(eff, 3),
        "doors_changed_count": len(doors_changed),
        "props_moved_count": len(props_moved),
        "props_added_count": len(props_added),
        "spills_added_count": len(spills_added),
        "lights_dimmed_count": len(lights_toggled),
        "doors_changed": doors_changed,
        "props_moved": props_moved,
        "props_added": props_added,
        "spills_added": spills_added,
        "lights_dimmed": lights_toggled,
    }
    return l2, ledger
