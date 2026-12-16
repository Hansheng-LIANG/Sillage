"""DisasterWorld-inspired L4 survivor/occupant variant generator over frozen L3 post-disaster geometry.

Supports both provenance modes:
1. `continuous_from_L2`: inherits actual actors from the L2 daily-life snapshot at disaster time `t`,
   measuring proximity to collapsed zones and checking whether their L2 pose became obstructed/trapped.
2. `frozen_variant_L4`: reuses the exact frozen L3 rubble geometry to cheaply sample N independent
   survivor/occupant configurations (standing, crouching, seated/supine) with verified full-body
   3D clearance (OBB-aware so survivors can legally occupy crawlable under-slab void pockets without
   clipping into walls or rubble).
"""

from __future__ import annotations

import math
from typing import Any

from sillage.specs.manifest import ObjectGroundTruth, WorldManifest, infer_geometry_stage
from sillage.specs.structure import contains
from sillage.specs.world_spec import RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.modular.geometry_utils import footprint_inside_polygon
from sillage.worldgen.navigation.traversability3d import (
    classify_point_3d,
    point_in_floor_cutout,
)
from sillage.worldgen.rng import entity_rng


POSTURE_PROFILES: dict[str, dict[str, float]] = {
    "standing": {"radius_m": 0.28, "height_m": 1.72, "min_headroom_m": 1.72, "length_m": 0.56, "width_m": 0.56},
    "crouching": {"radius_m": 0.30, "height_m": 1.10, "min_headroom_m": 1.05, "length_m": 0.60, "width_m": 0.60},
    "seated": {"radius_m": 0.34, "height_m": 0.95, "min_headroom_m": 0.90, "length_m": 0.68, "width_m": 0.68},
    "supine_sheltered": {"radius_m": 0.38, "height_m": 0.45, "min_headroom_m": 0.46, "length_m": 0.76, "width_m": 0.76},
}


def _find_room(spec: WorldSpec, x: float, y: float, z: float) -> RoomSpec | None:
    best = None
    for r in spec.structure.rooms:
        if not (r.elevation_z - 0.3 <= z <= r.elevation_z + r.ceiling_height + 0.15):
            continue
        if contains(outline(r), x, y):
            cand = (abs(z - r.elevation_z), r)
            if best is None or cand[0] < best[0]:
                best = cand
    return best[1] if best else None


def _in_elevator_shaft(spec: WorldSpec, x: float, y: float) -> str | None:
    for elev in getattr(spec.structure, "elevators", ()):
        (ex0, ey0), (ex1, ey1) = elev.shaft_bounds_xy
        if ex0 - 0.1 <= x <= ex1 + 0.1 and ey0 - 0.1 <= y <= ey1 + 0.1:
            return elev.elevator_id
    return None


def _validate_posture_at_point(
    spec: WorldSpec,
    room: RoomSpec,
    x: float,
    y: float,
    fz: float,
    objects: list[ObjectGroundTruth],
    posture: str,
    *,
    expect_void: bool,
) -> tuple[bool, str, float, list[str]]:
    """Strictly verify body footprint containment, solid floor support (no cutouts), and posture-radius clearance."""
    prof = POSTURE_PROFILES[posture]
    rad = float(prof["radius_m"])
    body_h = float(prof["height_m"])
    req_hr = max(float(prof["min_headroom_m"]), body_h)
    poly = outline(room)

    if not footprint_inside_polygon(poly, x, y, rad * 2.0, rad * 2.0, 0.0, wall_margin_m=0.02):
        return False, "blocked", 0.0, [f"room_boundary:{room.room_id}"]

    if point_in_floor_cutout(spec, room, x, y, margin_m=rad):
        return False, "blocked", 0.0, [f"floor_cutout:{room.room_id}"]

    # Add small geometric safety margin so no point on the posture cylinder grazes a slanted OBB
    tier, hits, hr = classify_point_3d(
        x,
        y,
        fz,
        objects,
        radius_m=rad + 0.01,
        low_crawl_min_m=min(0.45, body_h),
    )
    if expect_void:
        ok = tier == "low_clearance" and hr >= req_hr
    else:
        ok = tier == "clear" and hr >= req_hr
    return ok, tier, hr, hits


def evaluate_continuous_l2_actors(
    l3_spec: WorldSpec,
    l3_manifest: WorldManifest,
    l2_actor_snapshots: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate how real L2 occupants fared at their exact `t`-second 3D coordinates inside L3."""
    results: list[dict[str, Any]] = []
    for a in l2_actor_snapshots:
        x, y, z = [float(v) for v in a["xyz"]]
        elev_id = _in_elevator_shaft(l3_spec, x, y)
        rm = _find_room(l3_spec, x, y, z)
        room_floor_z = float(rm.elevation_z) if rm is not None else z
        in_stair = rm is not None and rm.room_type == "stairwell"
        if elev_id is not None:
            transit_zone = "elevator_shaft"
        elif in_stair and abs(z - room_floor_z) > 0.15:
            transit_zone = "stairwell_flight"
        elif in_stair:
            transit_zone = "stairwell_landing"
        else:
            transit_zone = "floor"

        # Evaluate clearance at the occupant's true 3D elevation (never overwrite Z with floor elevation)
        eval_z = z
        over_floor_hole = (
            transit_zone == "floor"
            and rm is not None
            and point_in_floor_cutout(l3_spec, rm, x, y, margin_m=0.0)
        )
        if over_floor_hole:
            tier, hits, headroom = "blocked", [f"floor_cutout:{rm.room_id}"], 0.0
            status = "over_floor_breach_needs_rescue"
            posture = "supine_sheltered"
        else:
            tier, hits, headroom = classify_point_3d(x, y, eval_z, l3_manifest.objects, radius_m=0.26)
            if tier == "clear":
                status = "clear_mobile"
                posture = "standing"
            elif tier == "low_clearance" and headroom >= 0.45:
                status = "sheltered_low_void"
                posture = "crouching" if headroom >= 1.05 else "supine_sheltered"
            elif tier in ("step_over", "pushable_block"):
                status = "impeded_nearby_debris"
                posture = "standing"
            else:
                status = "obstructed_needs_rescue"
                posture = "supine_sheltered"

        support_z = z if transit_zone in ("elevator_shaft", "stairwell_flight") else room_floor_z
        results.append(
            {
                "occupant_id": a["actor_id"],
                "role": a.get("role", "staff"),
                "source": "continuous_from_L2",
                "l2_activity": a.get("activity", "unknown"),
                "room_id": rm.room_id if rm else ("elevator:" + elev_id if elev_id else "unknown"),
                "floor_index": rm.floor_index if rm else 0,
                "xyz": [round(x, 4), round(y, 4), round(z, 4)],
                "support_z": round(support_z, 4),
                "projected_floor_xyz": [round(x, 4), round(y, 4), round(room_floor_z, 4)],
                "transit_zone": transit_zone,
                "yaw_rad": round(float(a.get("yaw_rad", 0.0)), 4),
                "posture": posture,
                "l3_clearance_tier": tier,
                "free_headroom_m": headroom,
                "nearby_obstructions": hits,
                "status": status,
            }
        )
    return results


def generate_frozen_l4_variants(
    l3_spec: WorldSpec,
    l3_manifest: WorldManifest,
    *,
    num_variants: int = 3,
    survivors_per_variant: int = 5,
    base_seed: int = 7400,
    prefer_void_pockets: bool = True,
) -> list[dict[str, Any]]:
    """Sample `num_variants` independent survivor configurations on frozen L3 geometry.

    Every sampled survivor is strictly validated against room polygons, solid floor support
    (excluding all floor cutouts / breach holes with full posture-radius margin), inter-person
    spacing, and OBB-aware 3D headroom using their exact assigned posture radius.
    """
    eligible_rooms = [
        r for r in l3_spec.structure.rooms if r.room_type not in ("stairwell",)
    ]
    rooms_by_id = {r.room_id: r for r in eligible_rooms}
    geo_stage = l3_manifest.geometry_stage or infer_geometry_stage(l3_spec, l3_manifest.objects)

    # Pre-scan candidate points across all floors (strictly skipping floor cutouts & wall-clipping spots)
    open_candidates: list[dict[str, Any]] = []
    void_candidates: list[dict[str, Any]] = []
    step = 0.50
    min_posture_r = min(p["radius_m"] for p in POSTURE_PROFILES.values())

    for rm in eligible_rooms:
        poly = outline(rm)
        (x0, y0), (x1, y1) = rm.bounds_xy
        fz = float(rm.elevation_z)
        x = x0 + 0.45
        while x <= x1 - 0.45:
            y = y0 + 0.45
            while y <= y1 - 0.45:
                if contains(poly, x, y) and not point_in_floor_cutout(l3_spec, rm, x, y, margin_m=min_posture_r):
                    tier, hits, headroom = classify_point_3d(x, y, fz, l3_manifest.objects, radius_m=0.30)
                    if tier == "clear":
                        open_candidates.append(
                            {
                                "room_id": rm.room_id,
                                "floor_index": rm.floor_index,
                                "xyz": [round(x, 3), round(y, 3), round(fz, 4)],
                                "tier": tier,
                                "headroom_m": headroom,
                                "nearby": hits,
                            }
                        )
                    elif tier == "low_clearance" and headroom >= 0.46:
                        void_candidates.append(
                            {
                                "room_id": rm.room_id,
                                "floor_index": rm.floor_index,
                                "xyz": [round(x, 3), round(y, 3), round(fz, 4)],
                                "tier": tier,
                                "headroom_m": headroom,
                                "nearby": hits,
                            }
                        )
                y += step
            x += step

    variants: list[dict[str, Any]] = []
    roles = ("patient", "nurse", "doctor", "visitor", "orderly")

    for v_idx in range(num_variants):
        vid = f"L4_variant_{v_idx + 1:02d}"
        rng = entity_rng(base_seed, "l4_variant", f"{l3_spec.meta.world_id}:{vid}")
        chosen: list[dict[str, Any]] = []

        def _far_enough(xyz: list[float], min_sep: float = 1.10) -> bool:
            for prev in chosen:
                if abs(prev["xyz"][2] - xyz[2]) > 1.2:
                    continue
                if math.hypot(prev["xyz"][0] - xyz[0], prev["xyz"][1] - xyz[1]) < min_sep:
                    return False
            return True

        # Place up to 2 survivors inside verified low-clearance void pockets (re-checked at exact posture radius)
        v_pool = list(void_candidates)
        rng.shuffle(v_pool)
        if prefer_void_pockets:
            for cand in v_pool:
                if len(chosen) >= min(2, survivors_per_variant):
                    break
                if not _far_enough(cand["xyz"]):
                    continue
                rm = rooms_by_id[cand["room_id"]]
                cx, cy, cz = cand["xyz"]
                hr_init = cand["headroom_m"]
                posture = "crouching" if hr_init >= 1.05 else "supine_sheltered"
                ok, tier_v, hr_v, _ = _validate_posture_at_point(
                    l3_spec, rm, cx, cy, cz, l3_manifest.objects, posture, expect_void=True
                )
                if not ok:
                    continue
                chosen.append(
                    {
                        "occupant_id": f"{vid}_surv_{len(chosen):02d}",
                        "role": roles[len(chosen) % len(roles)],
                        "source": "frozen_variant_L4",
                        "room_id": cand["room_id"],
                        "floor_index": cand["floor_index"],
                        "xyz": cand["xyz"],
                        "yaw_rad": round(rng.uniform(-math.pi, math.pi), 4),
                        "posture": posture,
                        "posture_radius_m": POSTURE_PROFILES[posture]["radius_m"],
                        "required_headroom_m": POSTURE_PROFILES[posture]["min_headroom_m"],
                        "free_headroom_m": hr_v,
                        "l3_clearance_tier": tier_v,
                        "in_void_pocket": True,
                        "clearance_verified": True,
                    }
                )

        # Fill remaining survivors across open/sheltered multi-floor spots (strictly validated at exact posture radius)
        o_pool = list(open_candidates)
        rng.shuffle(o_pool)
        for cand in o_pool:
            if len(chosen) >= survivors_per_variant:
                break
            if not _far_enough(cand["xyz"]):
                continue
            rm = rooms_by_id[cand["room_id"]]
            cx, cy, cz = cand["xyz"]
            preferred = rng.choice(["standing", "crouching", "seated"])
            # Try preferred posture first, then fall back to narrower postures if geometry is tight
            tried_order = [preferred] + [p for p in ("crouching", "standing") if p != preferred]
            placed_posture = None
            tier_v, hr_v = "blocked", 0.0
            for cand_posture in tried_order:
                ok, tier_v, hr_v, _ = _validate_posture_at_point(
                    l3_spec, rm, cx, cy, cz, l3_manifest.objects, cand_posture, expect_void=False
                )
                if ok:
                    placed_posture = cand_posture
                    break
            if placed_posture is None:
                continue
            chosen.append(
                {
                    "occupant_id": f"{vid}_surv_{len(chosen):02d}",
                    "role": roles[len(chosen) % len(roles)],
                    "source": "frozen_variant_L4",
                    "room_id": cand["room_id"],
                    "floor_index": cand["floor_index"],
                    "xyz": cand["xyz"],
                    "yaw_rad": round(rng.uniform(-math.pi, math.pi), 4),
                    "posture": placed_posture,
                    "posture_radius_m": POSTURE_PROFILES[placed_posture]["radius_m"],
                    "required_headroom_m": POSTURE_PROFILES[placed_posture]["min_headroom_m"],
                    "free_headroom_m": hr_v,
                    "l3_clearance_tier": tier_v,
                    "in_void_pocket": False,
                    "clearance_verified": True,
                }
            )

        variants.append(
            {
                "variant_id": vid,
                "parent_L3_world_id": l3_spec.meta.world_id,
                "geometry_stage": geo_stage,
                "source": "frozen_variant_L4",
                "seed": base_seed + v_idx,
                "target_survivor_count": survivors_per_variant,
                "survivor_count": len(chosen),
                "all_clearances_verified": (
                    len(chosen) == survivors_per_variant
                    and all(s["clearance_verified"] for s in chosen)
                ),
                "void_pocket_survivors": sum(1 for s in chosen if s["in_void_pocket"]),
                "floors_covered": sorted({s["floor_index"] for s in chosen}),
                "survivors": chosen,
            }
        )

    return variants
