"""Pure-Python offline world & before/after causal diff query API (no Isaac Sim / pxr required)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sillage.specs.manifest import ObjectGroundTruth, WorldManifest
from sillage.specs.structure import contains
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.navigation.traversability3d import (
    analyze_multifloor_connectivity,
    build_floor_traversability_grid,
    classify_point_3d,
    measure_void_pockets,
    point_in_floor_cutout,
    query_path_3d,
)


def _aabb_center(o: ObjectGroundTruth) -> tuple[float, float, float]:
    return (
        0.5 * (o.aabb_min[0] + o.aabb_max[0]),
        0.5 * (o.aabb_min[1] + o.aabb_max[1]),
        0.5 * (o.aabb_min[2] + o.aabb_max[2]),
    )


def _is_buried(obj: ObjectGroundTruth, others: list[ObjectGroundTruth]) -> list[str]:
    """Detect larger debris/fallen objects resting directly above `obj`."""
    cx, cy, _ = _aabb_center(obj)
    top_z = obj.aabb_max[2]
    covering = []
    for o in others:
        if o.object_id == obj.object_id or o.attributes.get("visual_only"):
            continue
        if o.category in ("ceiling_tile", "slab_debris", "rubble", "brick_fragment", "bookshelf", "shelf", "panel"):
            if (
                o.aabb_min[0] <= cx <= o.aabb_max[0]
                and o.aabb_min[1] <= cy <= o.aabb_max[1]
                and o.aabb_max[2] > top_z + 0.04
                and o.aabb_min[2] <= top_z + 0.35
            ):
                covering.append(o.object_id)
    return covering


class OfflineWorldQuery:
    """Query compiled worlds offline using only `source_spec.yaml` + `world_manifest.json`."""

    def __init__(self, world_dir: str | Path) -> None:
        self.world_dir = Path(world_dir)
        spec_path = self.world_dir / "source_spec.yaml"
        if not spec_path.exists():
            spec_path = self.world_dir / "world_spec.yaml"
        self.spec = WorldSpec.from_yaml(spec_path)
        self.manifest = WorldManifest.load(self.world_dir / "world_manifest.json")
        self.objects_by_id = {o.object_id: o for o in self.manifest.objects}
        self.rooms_by_id = {r.room_id: r for r in self.spec.structure.rooms}
        causal_path = self.world_dir / "causal_damage_manifest.json"
        self.causal_manifest = (
            json.loads(causal_path.read_text(encoding="utf-8")) if causal_path.exists() else None
        )
        self._floor_grids: dict[tuple[int, float, float, int], dict[str, Any]] = {}
        self._state_version: int = 0

    def invalidate_cache(self) -> None:
        self._state_version += 1
        self._floor_grids.clear()

    def room_at(self, x: float, y: float, z: float = 0.0) -> str | None:
        best = None
        for r in self.spec.structure.rooms:
            if not (r.elevation_z - 0.15 <= z <= r.elevation_z + r.ceiling_height + 0.15):
                continue
            if contains(outline(r), float(x), float(y)):
                cand = (abs(z - r.elevation_z), r.room_id)
                if best is None or cand < best:
                    best = cand
        return best[1] if best else None

    def floor_grid_3d(
        self,
        floor_index: int = 0,
        resolution_m: float = 0.20,
        *,
        radius_m: float = 0.22,
    ) -> dict[str, Any]:
        key = (int(floor_index), round(float(resolution_m), 6), round(float(radius_m), 6), self._state_version)
        if key not in self._floor_grids:
            self._floor_grids[key] = build_floor_traversability_grid(
                self.spec,
                self.manifest,
                floor_index=floor_index,
                resolution_m=resolution_m,
                radius_m=radius_m,
            )
        return self._floor_grids[key]

    def clearance_at(
        self,
        x: float,
        y: float,
        floor_index: int = 0,
        *,
        radius_m: float = 0.22,
    ) -> dict[str, Any]:
        fl_rooms = [r for r in self.spec.structure.rooms if r.floor_index == floor_index]
        if not fl_rooms:
            raise ValueError(f"Unknown floor_index={floor_index}")
        fz = fl_rooms[0].elevation_z
        rm = next((r for r in fl_rooms if contains(outline(r), float(x), float(y))), None)
        if rm is None:
            return {
                "xyz": [x, y, fz],
                "room_id": None,
                "supported": False,
                "tier": "blocked",
                "free_headroom_m": 0.0,
                "overlapping_objects": ["outside_rooms"],
            }
        if point_in_floor_cutout(self.spec, rm, float(x), float(y), margin_m=0.0):
            return {
                "xyz": [x, y, fz],
                "room_id": rm.room_id,
                "supported": False,
                "tier": "blocked",
                "free_headroom_m": 0.0,
                "overlapping_objects": [f"floor_cutout:{rm.room_id}"],
            }
        ceil_max = max(r.elevation_z + r.ceiling_height for r in fl_rooms)
        fl_objs = [
            o for o in self.manifest.objects if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_max
        ]
        tier, hits, headroom = classify_point_3d(x, y, fz, fl_objs, radius_m=radius_m)
        return {
            "xyz": [x, y, fz],
            "room_id": rm.room_id,
            "supported": True,
            "tier": tier,
            "free_headroom_m": headroom,
            "overlapping_objects": hits,
        }

    def path_3d(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        *,
        floor_index: int = 0,
        resolution_m: float = 0.20,
    ) -> dict[str, Any]:
        grid = self.floor_grid_3d(floor_index=floor_index, resolution_m=resolution_m)
        return query_path_3d(
            self.spec,
            self.manifest,
            start_xy,
            goal_xy,
            floor_index=floor_index,
            resolution_m=resolution_m,
            grid=grid,
        )

    def void_pockets(self, floor_index: int = 0, resolution_m: float = 0.20) -> dict[str, Any]:
        return measure_void_pockets(
            self.spec, self.manifest, floor_index=floor_index, resolution_m=resolution_m
        )

    def summary_3d(self) -> dict[str, Any]:
        floors = {}
        for fl in sorted({r.floor_index for r in self.spec.structure.rooms}):
            g = self.floor_grid_3d(floor_index=fl)
            floors[f"floor_{fl}"] = {
                "floor_z": g["floor_z"],
                "tier_counts": g["tier_counts"],
                "by_room": g["by_room"],
            }
        return {
            "world_id": self.spec.meta.world_id,
            "num_floors": self.spec.meta.num_floors,
            "total_objects": len(self.manifest.objects),
            "floors": floors,
            "multifloor_connectivity": analyze_multifloor_connectivity(
                self.spec, self.manifest, resolution_m=0.25
            ),
        }


def diff_worlds(
    intact_dir: str | Path,
    damaged_dir: str | Path,
    *,
    resolution_m: float = 0.20,
) -> dict[str, Any]:
    """Compare an intact mother world against a derived post-disaster world offline."""
    q_before = OfflineWorldQuery(intact_dir)
    q_after = OfflineWorldQuery(damaged_dir)
    return diff_loaded_worlds(q_before, q_after, resolution_m=resolution_m)


def diff_loaded_worlds(
    q_before: OfflineWorldQuery,
    q_after: OfflineWorldQuery,
    *,
    resolution_m: float = 0.20,
) -> dict[str, Any]:
    """Core before/after world diff operating on two OfflineWorldQuery instances."""
    before_objs = q_before.objects_by_id
    after_objs = q_after.objects_by_id
    causal_by_id = {}
    if q_after.causal_manifest:
        for row in q_after.causal_manifest.get("objects", []):
            causal_by_id[row["prop_id"]] = row

    object_changes: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}

    for oid, b_obj in before_objs.items():
        if oid not in after_objs:
            status = "removed"
            status_counts[status] = status_counts.get(status, 0) + 1
            object_changes.append(
                {"object_id": oid, "room_id": b_obj.room_id, "category": b_obj.category, "status": status}
            )
            continue
        a_obj = after_objs[oid]
        bc = _aabb_center(b_obj)
        ac = _aabb_center(a_obj)
        disp = round(math.dist(bc, ac), 4)
        c_row = causal_by_id.get(oid, {})
        tilt = float(c_row.get("tilt_deg", a_obj.attributes.get("baked_tilt_deg", 0.0)))
        support_before = b_obj.attributes.get("supported_by")
        support_after = a_obj.attributes.get("supported_by")
        support_broken = bool(support_before and not support_after)
        covering = _is_buried(a_obj, q_after.manifest.objects) if (disp > 0.02 or support_broken) else []

        if covering:
            status = "buried"
        elif c_row.get("status"):
            status = c_row["status"]
        elif tilt >= 35.0:
            status = "toppled"
        elif support_broken and disp > 0.05:
            status = "scattered_from_support"
        elif disp > 0.04:
            status = "shifted"
        else:
            status = "intact"

        status_counts[status] = status_counts.get(status, 0) + 1
        if status != "intact" or support_broken:
            object_changes.append(
                {
                    "object_id": oid,
                    "room_id_before": b_obj.room_id,
                    "room_id_after": q_after.room_at(*ac) or a_obj.room_id,
                    "category": a_obj.category,
                    "status": status,
                    "before_center_xyz": [round(v, 4) for v in bc],
                    "after_center_xyz": [round(v, 4) for v in ac],
                    "displacement_m": disp,
                    "tilt_deg": round(tilt, 2),
                    "support_broken": support_broken,
                    "former_supported_by": support_before,
                    "covered_by": covering,
                    "provenance": a_obj.attributes.get("provenance") or c_row.get("provenance"),
                }
            )

    # Newly spawned objects: distinguish L2 daily-life items, disaster debris, metastable drops, and generic spawns
    _DEBRIS_CATEGORIES = frozenset({"slab_debris", "brick_fragment", "rubble", "ceiling_tile", "glass_shard"})
    after_tags = set(q_after.spec.meta.tags)
    is_l2_stage = (
        any(t.startswith("l2_from:") for t in after_tags)
        and "causal_disaster_m5" not in after_tags
        and q_after.causal_manifest is None
    )
    for oid, a_obj in after_objs.items():
        if oid in before_objs:
            continue
        c_row = causal_by_id.get(oid, {})
        prov = a_obj.attributes.get("provenance") or c_row.get("provenance")
        if c_row.get("status"):
            status = str(c_row["status"])
        elif a_obj.attributes.get("secondary_drop"):
            status = "metastable_drop"
        elif a_obj.attributes.get("l2_placed_by") or a_obj.attributes.get("l2_tag"):
            status = "spawned_daily_item"
        elif is_l2_stage:
            if (isinstance(prov, dict) and prov.get("event_id")) or a_obj.category in _DEBRIS_CATEGORIES:
                status = "spawned_debris"
            else:
                status = "spawned_object"
        else:
            status = "spawned_debris"
        status_counts[status] = status_counts.get(status, 0) + 1
        ac = _aabb_center(a_obj)
        object_changes.append(
            {
                "object_id": oid,
                "room_id_after": q_after.room_at(*ac) or a_obj.room_id,
                "category": a_obj.category,
                "status": status,
                "after_center_xyz": [round(v, 4) for v in ac],
                "provenance": prov,
            }
        )

    # 3D Traversability delta per floor & room
    traversability_delta: dict[str, Any] = {}
    all_floors = sorted(
        {r.floor_index for r in q_before.spec.structure.rooms}
        & {r.floor_index for r in q_after.spec.structure.rooms}
    )
    for fl in all_floors:
        gb = q_before.floor_grid_3d(floor_index=fl, resolution_m=resolution_m)
        ga = q_after.floor_grid_3d(floor_index=fl, resolution_m=resolution_m)
        traversability_delta[f"floor_{fl}"] = {
            "before_tiers": gb["tier_counts"],
            "after_tiers": ga["tier_counts"],
            "delta_clear_cells": ga["tier_counts"]["clear"] - gb["tier_counts"]["clear"],
            "new_step_over_cells": ga["tier_counts"]["step_over"] - gb["tier_counts"]["step_over"],
            "new_low_clearance_cells": ga["tier_counts"]["low_clearance"] - gb["tier_counts"]["low_clearance"],
            "new_pushable_block_cells": ga["tier_counts"]["pushable_block"] - gb["tier_counts"]["pushable_block"],
            "new_blocked_cells": ga["tier_counts"]["blocked"] - gb["tier_counts"]["blocked"],
        }

    conn_before = analyze_multifloor_connectivity(
        q_before.spec, q_before.manifest, resolution_m=resolution_m
    )
    conn_after = analyze_multifloor_connectivity(
        q_after.spec, q_after.manifest, resolution_m=resolution_m
    )
    cross_floor_falls = [
        o
        for o in (q_after.causal_manifest or {}).get("objects", [])
        if o.get("in_bounds", True)
        and o.get("resting_floor") is not None
        and o.get("origin_floor") is not None
        and int(o["resting_floor"]) < int(o["origin_floor"])
    ]
    escaped_oob = [
        o
        for o in (q_after.causal_manifest or {}).get("objects", [])
        if not o.get("in_bounds", True)
    ]

    return {
        "intact_world_id": q_before.spec.meta.world_id,
        "damaged_world_id": q_after.spec.meta.world_id,
        "status_counts": status_counts,
        "changed_object_count": len(object_changes),
        "cross_floor_falls_count": len(cross_floor_falls),
        "cross_floor_falls": cross_floor_falls,
        "escaped_out_of_bounds_count": len(escaped_oob),
        "multifloor_connectivity_before": conn_before,
        "multifloor_connectivity_after": conn_after,
        "structural_changes": (q_after.causal_manifest or {}).get("structural_changes", []),
        "secondary_hazards": (q_after.causal_manifest or {}).get("secondary_hazards", []),
        "traversability_3d_delta": traversability_delta,
        "objects": object_changes,
    }


def diff_lifecycle(
    l1_dir: str | Path,
    l2_dir: str | Path,
    l3_dir: str | Path,
    *,
    resolution_m: float = 0.20,
) -> dict[str, Any]:
    """Dual-stage causal lifecycle diff: tracks every object across L1 (intact) -> L2 (live run) -> L3 (post-disaster)."""
    q1 = OfflineWorldQuery(l1_dir)
    q2 = OfflineWorldQuery(l2_dir)
    q3 = OfflineWorldQuery(l3_dir)

    d12 = diff_loaded_worlds(q1, q2, resolution_m=resolution_m)
    d23 = diff_loaded_worlds(q2, q3, resolution_m=resolution_m)

    d12_by_id = {o["object_id"]: o for o in d12["objects"]}
    d23_by_id = {o["object_id"]: o for o in d23["objects"]}
    all_ids = sorted(set(d12_by_id) | set(d23_by_id))

    lifecycle_objects: list[dict[str, Any]] = []
    daily_then_damaged = 0
    for oid in all_ids:
        c12 = d12_by_id.get(oid)
        c23 = d23_by_id.get(oid)
        if c12 and c23:
            daily_then_damaged += 1
        lifecycle_objects.append(
            {
                "object_id": oid,
                "changed_in_L1_to_L2": c12 is not None,
                "changed_in_L2_to_L3": c23 is not None,
                "L1_to_L2": c12,
                "L2_to_L3": c23,
            }
        )

    voids_by_floor = {
        f"floor_{fl}": q3.void_pockets(floor_index=fl, resolution_m=resolution_m)
        for fl in sorted({r.floor_index for r in q3.spec.structure.rooms})
    }

    return {
        "L1_world_id": q1.spec.meta.world_id,
        "L2_world_id": q2.spec.meta.world_id,
        "L3_world_id": q3.spec.meta.world_id,
        "L1_to_L2_changed_count": d12["changed_object_count"],
        "L2_to_L3_changed_count": d23["changed_object_count"],
        "daily_then_damaged_count": daily_then_damaged,
        "cross_floor_falls_count": d23["cross_floor_falls_count"],
        "multifloor_connectivity_L2": d23["multifloor_connectivity_before"],
        "multifloor_connectivity_L3": d23["multifloor_connectivity_after"],
        "void_pockets_L3": voids_by_floor,
        "L1_to_L2_summary": d12["status_counts"],
        "L2_to_L3_summary": d23["status_counts"],
        "objects": lifecycle_objects,
    }
