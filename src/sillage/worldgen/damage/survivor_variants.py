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

from sillage.specs.manifest import ObjectGroundTruth, WorldManifest
from sillage.specs.structure import contains
from sillage.specs.world_spec import RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.navigation.traversability3d import classify_point_3d
from sillage.worldgen.rng import entity_rng


POSTURE_PROFILES: dict[str, dict[str, float]] = {
    "standing": {"radius_m": 0.28, "height_m": 1.72, "min_headroom_m": 1.72},
    "crouching": {"radius_m": 0.30, "height_m": 1.10, "min_headroom_m": 1.05},
    "seated": {"radius_m": 0.34, "height_m": 0.95, "min_headroom_m": 0.90},
    "supine_sheltered": {"radius_m": 0.38, "height_m": 0.45, "min_headroom_m": 0.46},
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


def evaluate_continuous_l2_actors(
    l3_spec: WorldSpec,
    l3_manifest: WorldManifest,
    l2_actor_snapshots: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate how real L2 occupants fared at their exact `t`-second coordinates inside L3."""
    results: list[dict[str, Any]] = []
    for a in l2_actor_snapshots:
        x, y, z = [float(v) for v in a["xyz"]]
        rm = _find_room(l3_spec, x, y, z)
        fz = rm.elevation_z if rm is not None else z
        tier, hits, headroom = classify_point_3d(x, y, fz, l3_manifest.objects, radius_m=0.26)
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
        results.append(
            {
                "occupant_id": a["actor_id"],
                "role": a.get("role", "staff"),
                "source": "continuous_from_L2",
                "l2_activity": a.get("activity", "unknown"),
                "room_id": rm.room_id if rm else "unknown",
                "floor_index": rm.floor_index if rm else 0,
                "xyz": [round(x, 4), round(y, 4), round(fz, 4)],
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

    Every sampled survivor is strictly validated against room polygons, inter-person spacing,
    and OBB-aware 3D headroom matching their assigned posture (`standing` / `crouching` / `supine_sheltered`).
    """
    eligible_rooms = [
        r for r in l3_spec.structure.rooms if r.room_type not in ("stairwell",)
    ]
    # Pre-scan valid candidate points across all floors (categorized by open vs low-clearance void pockets)
    open_candidates: list[dict[str, Any]] = []
    void_candidates: list[dict[str, Any]] = []
    step = 0.50
    for rm in eligible_rooms:
        poly = outline(rm)
        (x0, y0), (x1, y1) = rm.bounds_xy
        fz = float(rm.elevation_z)
        x = x0 + 0.45
        while x <= x1 - 0.45:
            y = y0 + 0.45
            while y <= y1 - 0.45:
                if contains(poly, x, y):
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

        # Place up to 2 survivors inside verified low-clearance void pockets (if available)
        v_pool = list(void_candidates)
        rng.shuffle(v_pool)
        if prefer_void_pockets:
            for cand in v_pool:
                if len(chosen) >= min(2, survivors_per_variant):
                    break
                if not _far_enough(cand["xyz"]):
                    continue
                hr = cand["headroom_m"]
                posture = "crouching" if hr >= 1.05 else "supine_sheltered"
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
                        "required_headroom_m": POSTURE_PROFILES[posture]["min_headroom_m"],
                        "free_headroom_m": hr,
                        "l3_clearance_tier": cand["tier"],
                        "in_void_pocket": True,
                        "clearance_verified": hr >= POSTURE_PROFILES[posture]["min_headroom_m"],
                    }
                )

        # Fill remaining survivors across open/sheltered multi-floor spots
        o_pool = list(open_candidates)
        rng.shuffle(o_pool)
        for cand in o_pool:
            if len(chosen) >= survivors_per_variant:
                break
            if not _far_enough(cand["xyz"]):
                continue
            posture = rng.choice(["standing", "crouching", "seated"])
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
                    "required_headroom_m": POSTURE_PROFILES[posture]["min_headroom_m"],
                    "free_headroom_m": cand["headroom_m"],
                    "l3_clearance_tier": cand["tier"],
                    "in_void_pocket": False,
                    "clearance_verified": cand["headroom_m"] >= POSTURE_PROFILES[posture]["min_headroom_m"],
                }
            )

        variants.append(
            {
                "variant_id": vid,
                "parent_L3_world_id": l3_spec.meta.world_id,
                "source": "frozen_variant_L4",
                "seed": base_seed + v_idx,
                "survivor_count": len(chosen),
                "all_clearances_verified": all(s["clearance_verified"] for s in chosen),
                "void_pocket_survivors": sum(1 for s in chosen if s["in_void_pocket"]),
                "floors_covered": sorted({s["floor_index"] for s in chosen}),
                "survivors": chosen,
            }
        )

    return variants
