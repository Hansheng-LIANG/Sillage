"""3D multi-tier traversability analysis (clear / low_clearance / step_over / pushable_block / blocked).

Works purely offline from `WorldSpec` + `WorldManifest` AABBs (zero USD/Isaac
Sim dependency) so multi-floor and post-disaster clearance queries run anywhere.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

from sillage.specs.manifest import ObjectGroundTruth, WorldManifest
from sillage.specs.structure import contains
from sillage.specs.world_spec import RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline

TIERS = ("clear", "step_over", "low_clearance", "pushable_block", "blocked")
TIER_COST = {
    "clear": 1.0,
    "step_over": 2.5,
    "low_clearance": 4.0,
    "pushable_block": 8.0,
    "blocked": float("inf"),
}


def _room_at_floor(rooms: list[RoomSpec], x: float, y: float, floor_index: int) -> RoomSpec | None:
    for r in rooms:
        if r.floor_index != floor_index:
            continue
        if contains(outline(r), x, y):
            return r
    return None


def _obb_vertical_occupancy_slices(
    x: float,
    y: float,
    floor_z: float,
    standing_height_m: float,
    radius_m: float,
    obj: ObjectGroundTruth,
) -> tuple[bool, float, float] | None:
    """For rotated/tilted bodies with `baked_matrix` + `size_xyz`, test exact OBB vertical slices.

    Returns `(hits_any, lowest_hit_z, highest_hit_z)` or `None` if object has no OBB transform.
    This reveals true crawlable voids underneath slanted slabs that coarse AABBs falsely block.
    """
    bmat = obj.attributes.get("baked_matrix")
    sz = obj.attributes.get("size_xyz")
    if not bmat or not sz or len(bmat) != 16 or len(sz) != 3:
        return None
    # Row-vector Gf.Matrix4d convention: p_world = p_local @ R + T
    # Row 0,1,2 are transformed local X,Y,Z basis vectors; Row 3 is translation T
    r0 = (float(bmat[0]), float(bmat[1]), float(bmat[2]))
    r1 = (float(bmat[4]), float(bmat[5]), float(bmat[6]))
    r2 = (float(bmat[8]), float(bmat[9]), float(bmat[10]))
    tx, ty, tz = float(bmat[12]), float(bmat[13]), float(bmat[14])

    # Only use OBB path when the body is meaningfully tilted (otherwise AABB is exact & faster)
    if abs(r2[2]) > 0.985:
        return None

    hx = float(sz[0]) * 0.5 + radius_m * 0.65
    hy = float(sz[1]) * 0.5 + radius_m * 0.65
    hz = float(sz[2]) * 0.5 + 0.02

    # Compute local center offset: procedural boxes are centered at local origin; USD refs may be bottom-centered
    is_proc = bool(obj.attributes.get("procedural"))
    local_z_mid = 0.0 if is_proc else float(sz[2]) * 0.5

    # Inverse orthogonal basis dot products (normalize rows in case of scale)
    n0 = max(math.sqrt(r0[0] ** 2 + r0[1] ** 2 + r0[2] ** 2), 1e-6)
    n1 = max(math.sqrt(r1[0] ** 2 + r1[1] ** 2 + r1[2] ** 2), 1e-6)
    n2 = max(math.sqrt(r2[0] ** 2 + r2[1] ** 2 + r2[2] ** 2), 1e-6)

    low_z: float | None = None
    high_z: float | None = None
    step_z = 0.06
    z = floor_z + 0.04
    z_end = floor_z + standing_height_m
    while z <= z_end + 1e-6:
        dx, dy, dz = x - tx, y - ty, z - tz
        lx = (dx * r0[0] + dy * r0[1] + dz * r0[2]) / (n0 * n0)
        ly = (dx * r1[0] + dy * r1[1] + dz * r1[2]) / (n1 * n1)
        lz = (dx * r2[0] + dy * r2[1] + dz * r2[2]) / (n2 * n2) - local_z_mid
        if abs(lx) <= hx and abs(ly) <= hy and abs(lz) <= hz:
            if low_z is None:
                low_z = z
            high_z = z
        z += step_z

    if low_z is None or high_z is None:
        return (False, z_end, floor_z)
    return (True, low_z, high_z)


def classify_point_3d(
    x: float,
    y: float,
    floor_z: float,
    objects: list[ObjectGroundTruth],
    *,
    radius_m: float = 0.22,
    standing_height_m: float = 1.75,
    low_crawl_min_m: float = 0.45,
    step_over_max_m: float = 0.22,
    pushable_mass_max_kg: float = 18.0,
    use_obb_slices: bool = True,
) -> tuple[str, list[str], float]:
    """Classify 3D traversability at `(x, y, floor_z)`.

    Uses OBB vertical-slice intersection for tilted bodies (e.g. slanted slabs) when
    `use_obb_slices=True` so crawlable under-slab void pockets are measured accurately.
    Returns `(tier, overlapping_object_ids, free_headroom_m)`.
    """
    hits: list[tuple[ObjectGroundTruth, float, float]] = []
    for o in objects:
        if o.attributes.get("visual_only") or o.category in ("rug", "sign", "poster", "curtain"):
            continue
        if o.aabb_max[2] <= floor_z + 0.02 or o.aabb_min[2] >= floor_z + standing_height_m:
            continue
        if (
            o.aabb_min[0] - radius_m <= x <= o.aabb_max[0] + radius_m
            and o.aabb_min[1] - radius_m <= y <= o.aabb_max[1] + radius_m
        ):
            if use_obb_slices:
                obb = _obb_vertical_occupancy_slices(x, y, floor_z, standing_height_m, radius_m, o)
                if obb is not None:
                    hit_any, lo_z, hi_z = obb
                    if not hit_any:
                        continue
                    hits.append((o, lo_z, hi_z))
                    continue
            hits.append((o, o.aabb_min[2], o.aabb_max[2]))

    if not hits:
        return "clear", [], standing_height_m

    hit_ids = [o.object_id for o, _, _ in hits]

    # Separate floor-level blockers vs purely overhead obstructions (bridges / slanted slabs / hanging ducts)
    floor_blockers = [(o, lo, hi) for o, lo, hi in hits if lo < floor_z + low_crawl_min_m]
    overhead_only = [(o, lo, hi) for o, lo, hi in hits if lo >= floor_z + low_crawl_min_m]

    if not floor_blockers and overhead_only:
        min_ceil = min(lo - floor_z for _, lo, _ in overhead_only)
        return "low_clearance", hit_ids, round(min_ceil, 3)

    # Check if ALL floor blockers are low enough to step over (<= 22 cm)
    max_floor_h = max(hi - floor_z for _, _, hi in floor_blockers)
    headroom_above_floor = (
        min(lo - floor_z for _, lo, _ in overhead_only) if overhead_only else standing_height_m
    )
    if max_floor_h <= step_over_max_m and (headroom_above_floor - max_floor_h) >= low_crawl_min_m:
        return "step_over", hit_ids, round(headroom_above_floor - max_floor_h, 3)

    # Check if ALL blockers are lightweight dynamic_pushable objects that can be pushed aside
    all_pushable = all(
        o.physics_mode == "dynamic_pushable"
        and float(o.attributes.get("mass_kg", 6.0)) <= pushable_mass_max_kg
        for o, _, _ in hits
    )
    if all_pushable:
        return "pushable_block", hit_ids, round(max(0.0, headroom_above_floor - max_floor_h), 3)

    return "blocked", hit_ids, 0.0


def measure_void_pockets(
    spec: WorldSpec,
    manifest: WorldManifest,
    *,
    floor_index: int = 0,
    resolution_m: float = 0.20,
    radius_m: float = 0.22,
) -> dict[str, Any]:
    """Compare OBB-slice vs naive-AABB traversability to quantify real crawlable under-slab void pockets."""
    fl_rooms = [r for r in spec.structure.rooms if r.floor_index == floor_index]
    if not fl_rooms:
        return {"floor_index": floor_index, "void_cells": 0, "recovered_from_aabb_blocked": 0, "pockets": []}
    fz = fl_rooms[0].elevation_z
    ceil_max = max(r.elevation_z + r.ceiling_height for r in fl_rooms)
    fl_objs = [o for o in manifest.objects if o.aabb_max[2] > fz - 0.1 and o.aabb_min[2] < ceil_max + 0.5]

    void_cells: list[tuple[float, float, float, str]] = []
    recovered = 0
    for rm in fl_rooms:
        poly = outline(rm)
        (x0, y0), (x1, y1) = rm.bounds_xy
        x = x0 + resolution_m * 0.5
        while x < x1:
            y = y0 + resolution_m * 0.5
            while y < y1:
                if contains(poly, x, y):
                    tier_obb, _, hr_obb = classify_point_3d(x, y, fz, fl_objs, radius_m=radius_m, use_obb_slices=True)
                    tier_aabb, _, _ = classify_point_3d(x, y, fz, fl_objs, radius_m=radius_m, use_obb_slices=False)
                    if tier_obb == "low_clearance":
                        void_cells.append((round(x, 3), round(y, 3), hr_obb, rm.room_id))
                        if tier_aabb == "blocked":
                            recovered += 1
                    elif tier_obb == "clear" and tier_aabb == "blocked":
                        recovered += 1
                y += resolution_m
            x += resolution_m

    if not void_cells:
        return {
            "floor_index": floor_index,
            "void_cells": 0,
            "recovered_from_aabb_blocked": recovered,
            "max_headroom_m": 0.0,
            "min_headroom_m": 0.0,
            "estimated_entry_width_m": 0.0,
            "by_room": {},
        }

    by_room: dict[str, int] = {}
    xs = [c[0] for c in void_cells]
    ys = [c[1] for c in void_cells]
    hrs = [c[2] for c in void_cells]
    for _, _, _, rid in void_cells:
        by_room[rid] = by_room.get(rid, 0) + 1
    entry_w = round(min(max(xs) - min(xs) + resolution_m, max(ys) - min(ys) + resolution_m), 3)
    return {
        "floor_index": floor_index,
        "void_cells": len(void_cells),
        "recovered_from_aabb_blocked": recovered,
        "max_headroom_m": round(max(hrs), 3),
        "min_headroom_m": round(min(hrs), 3),
        "estimated_entry_width_m": entry_w,
        "by_room": by_room,
    }


def build_floor_traversability_grid(
    spec: WorldSpec,
    manifest: WorldManifest,
    *,
    floor_index: int = 0,
    resolution_m: float = 0.20,
    radius_m: float = 0.22,
) -> dict[str, Any]:
    """Compute a 5-tier 3D traversability grid over all rooms on `floor_index`."""
    fl_rooms = [r for r in spec.structure.rooms if r.floor_index == floor_index]
    if not fl_rooms:
        raise ValueError(f"No rooms on floor_index={floor_index}")
    floor_z = fl_rooms[0].elevation_z
    min_x = min(r.bounds_xy[0][0] for r in fl_rooms)
    min_y = min(r.bounds_xy[0][1] for r in fl_rooms)
    max_x = max(r.bounds_xy[1][0] for r in fl_rooms)
    max_y = max(r.bounds_xy[1][1] for r in fl_rooms)

    nx = max(1, int(math.ceil((max_x - min_x) / resolution_m)))
    ny = max(1, int(math.ceil((max_y - min_y) / resolution_m)))

    # Filter objects near this floor's elevation
    ceil_max = max(r.elevation_z + r.ceiling_height for r in fl_rooms)
    fl_objs = [
        o for o in manifest.objects if o.aabb_max[2] > floor_z + 0.02 and o.aabb_min[2] < ceil_max
    ]
    # Include wall/doorway openings on this floor so rooms don't leak across walls
    openings = [
        op
        for op in spec.structure.openings
        if "exterior" not in op.connects
        and any(r.room_id in op.connects for r in fl_rooms)
    ]

    tier_counts = {t: 0 for t in TIERS}
    by_room: dict[str, dict[str, int]] = {r.room_id: {t: 0 for t in TIERS} for r in fl_rooms}
    cells: list[list[str | None]] = [[None] * nx for _ in range(ny)]
    cell_rooms: list[list[str | None]] = [[None] * nx for _ in range(ny)]
    cell_blockers: dict[tuple[int, int], list[str]] = {}

    for iy in range(ny):
        wy = min_y + (iy + 0.5) * resolution_m
        for ix in range(nx):
            wx = min_x + (ix + 0.5) * resolution_m
            rm = _room_at_floor(fl_rooms, wx, wy, floor_index)
            if rm is None:
                continue
            # Floor cutouts (atrium voids & cross-floor breach holes) are non-traversable hazards
            in_floor_hole = False
            for fc in rm.attributes.get("floor_cutouts", []):
                b = fc["bounds_xy"] if isinstance(fc, dict) else fc
                if b[0][0] <= wx <= b[1][0] and b[0][1] <= wy <= b[1][1]:
                    in_floor_hole = True
                    break
            if not in_floor_hole and rm.attributes.get("damage", {}).get("floor_hole"):
                b = rm.attributes["damage"]["floor_hole"]
                if b[0][0] <= wx <= b[1][0] and b[0][1] <= wy <= b[1][1]:
                    in_floor_hole = True
            if in_floor_hole:
                tier, hits = "blocked", [f"floor_cutout:{rm.room_id}"]
            else:
                tier, hits, _ = classify_point_3d(wx, wy, floor_z, fl_objs, radius_m=radius_m)
            cells[iy][ix] = tier
            cell_rooms[iy][ix] = rm.room_id
            tier_counts[tier] += 1
            by_room[rm.room_id][tier] += 1
            if hits:
                cell_blockers[(ix, iy)] = hits

    return {
        "floor_index": floor_index,
        "floor_z": floor_z,
        "resolution_m": resolution_m,
        "origin_xy": [min_x, min_y],
        "shape_yx": [ny, nx],
        "tier_counts": tier_counts,
        "by_room": by_room,
        "cells": cells,
        "cell_rooms": cell_rooms,
        "cell_blockers": cell_blockers,
        "openings": openings,
        "rooms_by_id": {r.room_id: r for r in fl_rooms},
    }


def _can_cross_rooms(
    r_a: str, r_b: str, wx: float, wy: float, openings: list[Any], rooms_by_id: dict[str, RoomSpec]
) -> bool:
    if r_a == r_b:
        return True
    # Allow crossing through authored openings OR causal wall breaches!
    for op in openings:
        if {r_a, r_b} == set(op.connects):
            if math.hypot(wx - op.center_xy[0], wy - op.center_xy[1]) <= op.width_m * 0.65:
                return True
    for rid in (r_a, r_b):
        rm = rooms_by_id.get(rid)
        if rm is None:
            continue
        dmg = rm.attributes.get("damage", {})
        gaps = list(dmg.get("wall_gaps", []))
        if dmg.get("wall_gap"):
            gaps.append(dmg["wall_gap"])
        for g in gaps:
            wk, wf, ga, gb, gz0, gz1 = g
            if gz0 - rm.elevation_z <= 0.45 and gz1 - rm.elevation_z >= 1.1:
                if wk == 0 and abs(wy - wf) < 0.35 and ga <= wx <= gb:
                    return True
                if wk == 1 and abs(wx - wf) < 0.35 and ga <= wy <= gb:
                    return True
    return False


def query_path_3d(
    spec: WorldSpec,
    manifest: WorldManifest,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    floor_index: int = 0,
    resolution_m: float = 0.20,
    grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run multi-tier Dijkstra from `start_xy` to `goal_xy` and report required traversability tier."""
    g = grid or build_floor_traversability_grid(
        spec, manifest, floor_index=floor_index, resolution_m=resolution_m
    )
    ox, oy = g["origin_xy"]
    res = g["resolution_m"]
    ny, nx = g["shape_yx"]
    cells = g["cells"]
    crooms = g["cell_rooms"]
    blockers = g["cell_blockers"]

    def _to_idx(pt: tuple[float, float]) -> tuple[int, int]:
        ix = max(0, min(nx - 1, int((pt[0] - ox) / res)))
        iy = max(0, min(ny - 1, int((pt[1] - oy) / res)))
        return (ix, iy)

    def _run_dijkstra(allowed: set[str]) -> tuple[bool, float, list[tuple[int, int]]]:
        s = _to_idx(start_xy)
        t = _to_idx(goal_xy)
        if cells[s[1]][s[0]] not in allowed or cells[t[1]][t[0]] not in allowed:
            return False, float("inf"), []
        pq: list[tuple[float, int, int]] = [(0.0, s[0], s[1])]
        dist = {s: 0.0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        while pq:
            d, x, y = heapq.heappop(pq)
            if d > dist.get((x, y), float("inf")):
                continue
            if (x, y) == t:
                path = []
                cur = t
                while cur in parent:
                    path.append(cur)
                    cur = parent[cur]
                path.append(s)
                return True, d * res, list(reversed(path))
            ra = crooms[y][x]
            for dx, dy, step_mult in (
                (1, 0, 1.0),
                (-1, 0, 1.0),
                (0, 1, 1.0),
                (0, -1, 1.0),
                (1, 1, 1.414),
                (1, -1, 1.414),
                (-1, 1, 1.414),
                (-1, -1, 1.414),
            ):
                nx_, ny_ = x + dx, y + dy
                if not (0 <= nx_ < nx and 0 <= ny_ < ny):
                    continue
                tier = cells[ny_][nx_]
                if tier not in allowed:
                    continue
                rb = crooms[ny_][nx_]
                if ra != rb:
                    mx = ox + (0.5 * (x + nx_) + 0.5) * res
                    my = oy + (0.5 * (y + ny_) + 0.5) * res
                    if not _can_cross_rooms(ra, rb, mx, my, g["openings"], g["rooms_by_id"]):
                        continue
                nd = d + step_mult * TIER_COST[tier]
                if nd < dist.get((nx_, ny_), float("inf")):
                    dist[(nx_, ny_)] = nd
                    parent[(nx_, ny_)] = (x, y)
                    heapq.heappush(pq, (nd, nx_, ny_))
        return False, float("inf"), []

    ok_clear, len_clear, path_clear = _run_dijkstra({"clear"})
    ok_step, len_step, path_step = _run_dijkstra({"clear", "step_over"})
    ok_crawl, len_crawl, path_crawl = _run_dijkstra({"clear", "step_over", "low_clearance"})
    ok_push, len_push, path_push = _run_dijkstra(
        {"clear", "step_over", "low_clearance", "pushable_block"}
    )

    if ok_clear:
        req_tier, chosen_path, cost = "clear", path_clear, len_clear
    elif ok_step:
        req_tier, chosen_path, cost = "step_over", path_step, len_step
    elif ok_crawl:
        req_tier, chosen_path, cost = "low_clearance", path_crawl, len_crawl
    elif ok_push:
        req_tier, chosen_path, cost = "pushable_block", path_push, len_push
    else:
        req_tier, chosen_path, cost = "blocked", [], float("inf")

    encountered_objs: list[str] = []
    seen_objs: set[str] = set()
    for cell in chosen_path:
        for oid in blockers.get(cell, []):
            if oid not in seen_objs:
                seen_objs.add(oid)
                encountered_objs.append(oid)

    return {
        "floor_index": floor_index,
        "start_xy": list(start_xy),
        "goal_xy": list(goal_xy),
        "reachable_clear_only": ok_clear,
        "reachable_with_step_over": ok_step,
        "reachable_with_low_clearance": ok_crawl,
        "reachable_with_push_clear": ok_push,
        "min_required_tier": req_tier,
        "weighted_cost_m": None if math.isinf(cost) else round(cost, 3),
        "path_waypoints": len(chosen_path),
        "encountered_obstacles": encountered_objs,
        "tier_counts": g["tier_counts"],
    }


def analyze_multifloor_connectivity(
    spec: WorldSpec,
    manifest: WorldManifest,
    *,
    resolution_m: float = 0.25,
) -> dict[str, Any]:
    """Audit cross-floor reachability across all staircases and elevators using 3D tier grids."""
    from collections import deque

    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    floors = sorted({r.floor_index for r in spec.structure.rooms})
    grids = {
        fl: build_floor_traversability_grid(spec, manifest, floor_index=fl, resolution_m=resolution_m)
        for fl in floors
    }

    def _zone_blocked(fl: int, cx: float, cy: float, half_w: float = 0.55) -> bool:
        g = grids[fl]
        ox, oy = g["origin_xy"]
        res = g["resolution_m"]
        ny, nx = g["shape_yx"]
        cells = g["cells"]
        total = 0
        passable = 0
        for dy_i in range(-3, 4):
            for dx_i in range(-3, 4):
                wx = cx + dx_i * res
                wy = cy + dy_i * res
                if abs(wx - cx) > half_w or abs(wy - cy) > half_w:
                    continue
                ix = int((wx - ox) / res)
                iy = int((wy - oy) / res)
                if 0 <= ix < nx and 0 <= iy < ny and cells[iy][ix] is not None:
                    total += 1
                    if cells[iy][ix] in ("clear", "step_over", "low_clearance"):
                        passable += 1
        return total > 0 and (passable / total) < 0.35

    working_stairs: list[str] = []
    blocked_stairs: list[str] = []
    working_elevators: list[str] = []
    faulted_elevators: list[str] = []
    floor_adj: dict[int, set[int]] = {fl: set() for fl in floors}

    for tr in spec.structure.elevation_transitions:
        rf = rooms_by_id.get(tr.from_room)
        rt = rooms_by_id.get(tr.to_room)
        if rf is None or rt is None:
            continue
        (sx0, sy0), (sx1, _) = rf.bounds_xy
        entry_x, entry_y = 0.5 * (sx0 + sx1), sy0 + 0.85
        if _zone_blocked(rf.floor_index, entry_x, entry_y, half_w=0.65):
            blocked_stairs.append(tr.transition_id)
        else:
            working_stairs.append(tr.transition_id)
            floor_adj[rf.floor_index].add(rt.floor_index)
            floor_adj[rt.floor_index].add(rf.floor_index)

    for ev in getattr(spec.structure, "elevators", ()):
        if ev.fault_mode != "normal":
            faulted_elevators.append(f"{ev.elevator_id}:{ev.fault_mode}")
            continue
        working_elevators.append(ev.elevator_id)
        fls = [f for f in ev.floor_indices if f in floor_adj]
        for i in range(len(fls)):
            for j in range(i + 1, len(fls)):
                floor_adj[fls[i]].add(fls[j])
                floor_adj[fls[j]].add(fls[i])

    reachable = []
    if floors:
        q = deque([floors[0]])
        seen = {floors[0]}
        while q:
            cur = q.popleft()
            reachable.append(cur)
            for nb in sorted(floor_adj[cur]):
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)

    if len(reachable) == len(floors):
        status = (
            "full"
            if (not blocked_stairs and not faulted_elevators)
            else "degraded_rerouted"
        )
    else:
        status = "isolated_upper_floors"

    return {
        "floors": floors,
        "floors_reachable_from_f0": sorted(reachable),
        "all_floors_reachable": len(reachable) == len(floors),
        "connectivity_status": status,
        "working_stairs": working_stairs,
        "blocked_stairs": blocked_stairs,
        "working_elevators": working_elevators,
        "faulted_elevators": faulted_elevators,
    }
