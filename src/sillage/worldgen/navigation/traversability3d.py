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


def room_floor_cutouts(
    spec: WorldSpec,
    room: RoomSpec,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Collect all floor cutouts (atria, breach holes, stairwells) belonging to `room`."""
    cutouts: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def _add(raw: Any) -> None:
        if raw is None:
            return
        b = raw["bounds_xy"] if isinstance(raw, dict) else raw
        cutouts.append(((float(b[0][0]), float(b[0][1])), (float(b[1][0]), float(b[1][1]))))

    for fc in room.attributes.get("floor_cutouts", []):
        _add(fc)
    if room.attributes.get("floor_cutout_xy") is not None:
        _add(room.attributes["floor_cutout_xy"])
    if room.attributes.get("damage", {}).get("floor_hole") is not None:
        _add(room.attributes["damage"]["floor_hole"])
    for tr in spec.structure.elevation_transitions:
        if tr.to_room == room.room_id and tr.floor_cutout_xy is not None:
            _add(tr.floor_cutout_xy)
    return cutouts


def point_in_floor_cutout(
    spec: WorldSpec,
    room: RoomSpec,
    x: float,
    y: float,
    *,
    margin_m: float = 0.0,
) -> bool:
    """Return True if `(x, y)` (expanded by `margin_m`) intersects any floor opening in `room`."""
    for (x0, y0), (x1, y1) in room_floor_cutouts(spec, room):
        if x0 - margin_m <= x <= x1 + margin_m and y0 - margin_m <= y <= y1 + margin_m:
            return True
    return False


def _room_at_floor(rooms: list[RoomSpec], x: float, y: float, floor_index: int) -> RoomSpec | None:
    for r in rooms:
        if r.floor_index != floor_index:
            continue
        if contains(outline(r), x, y):
            return r
    return None


_OBB_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _extract_obb_corners(
    obj: ObjectGroundTruth,
) -> tuple[list[tuple[float, float, float]], float, float] | None:
    """Return 8 world-space corners and `(z_min, z_max)` for an OBB object, or None if unavailable."""
    bmat = obj.attributes.get("baked_matrix") or obj.attributes.get("compiled_matrix")
    if not bmat or len(bmat) != 16:
        return None
    r0 = (float(bmat[0]), float(bmat[1]), float(bmat[2]))
    r1 = (float(bmat[4]), float(bmat[5]), float(bmat[6]))
    r2 = (float(bmat[8]), float(bmat[9]), float(bmat[10]))
    tx, ty, tz = float(bmat[12]), float(bmat[13]), float(bmat[14])

    # Only skip OBB path for truly axis-aligned identity-rotation boxes (never downgrade gently sloped beams, P04!)
    if (
        abs(r2[2]) > 1.0 - 1e-7
        and abs(r0[1]) < 1e-5
        and abs(r0[2]) < 1e-5
        and abs(r1[0]) < 1e-5
        and abs(r1[2]) < 1e-5
    ):
        return None

    lb = obj.attributes.get("local_bounds")
    if lb and len(lb) == 2 and len(lb[0]) == 3 and len(lb[1]) == 3:
        lo_x, lo_y, lo_z = float(lb[0][0]), float(lb[0][1]), float(lb[0][2])
        hi_x, hi_y, hi_z = float(lb[1][0]), float(lb[1][1]), float(lb[1][2])
    else:
        sz = obj.attributes.get("size_xyz")
        if not sz or len(sz) != 3:
            return None
        hx, hy, hz = float(sz[0]) * 0.5, float(sz[1]) * 0.5, float(sz[2]) * 0.5
        lo_x, hi_x = -hx, hx
        lo_y, hi_y = -hy, hy
        if bool(obj.attributes.get("procedural")):
            lo_z, hi_z = -hz, hz
        else:
            lo_z, hi_z = 0.0, float(sz[2])

    corners: list[tuple[float, float, float]] = []
    zmin = float("inf")
    zmax = float("-inf")
    for lx in (lo_x, hi_x):
        for ly in (lo_y, hi_y):
            for lz in (lo_z, hi_z):
                wx = lx * r0[0] + ly * r1[0] + lz * r2[0] + tx
                wy = lx * r0[1] + ly * r1[1] + lz * r2[1] + ty
                wz = lx * r0[2] + ly * r1[2] + lz * r2[2] + tz
                corners.append((wx, wy, wz))
                if wz < zmin:
                    zmin = wz
                if wz > zmax:
                    zmax = wz
    return corners, zmin, zmax


def _obb_slice_polygon_xy(
    corners: list[tuple[float, float, float]], z: float
) -> list[tuple[float, float]]:
    """Exact 2D convex polygon formed by slicing the OBB with horizontal plane `Z = z`."""
    pts: list[tuple[float, float]] = []
    eps = 1e-9
    for i, j in _OBB_EDGES:
        x0, y0, z0 = corners[i]
        x1, y1, z1 = corners[j]
        dz0 = z0 - z
        dz1 = z1 - z
        if abs(dz0) <= eps and abs(dz1) <= eps:
            pts.append((x0, y0))
            pts.append((x1, y1))
        elif abs(dz0) <= eps:
            pts.append((x0, y0))
        elif abs(dz1) <= eps:
            pts.append((x1, y1))
        elif (dz0 < 0.0 < dz1) or (dz1 < 0.0 < dz0):
            t = (z - z0) / (z1 - z0)
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    if not pts:
        return []
    # Deduplicate near-coincident vertices
    uniq: list[tuple[float, float]] = []
    for px, py in pts:
        if all(abs(px - ux) > 1e-7 or abs(py - uy) > 1e-7 for ux, uy in uniq):
            uniq.append((px, py))
    if len(uniq) <= 2:
        return uniq
    cx = sum(p[0] for p in uniq) / len(uniq)
    cy = sum(p[1] for p in uniq) / len(uniq)
    uniq.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return uniq


def _point_to_segment_dist_sq(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-18:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    qx, qy = ax + t * vx, ay + t * vy
    return (px - qx) ** 2 + (py - qy) ** 2


def _point_to_convex_polygon_dist_xy(
    px: float, py: float, poly: list[tuple[float, float]]
) -> float:
    """Exact Euclidean distance from `(px, py)` to a CCW convex 2D polygon (0.0 if inside)."""
    n = len(poly)
    if n == 0:
        return float("inf")
    if n == 1:
        return math.hypot(px - poly[0][0], py - poly[0][1])
    if n == 2:
        return math.sqrt(_point_to_segment_dist_sq(px, py, poly[0][0], poly[0][1], poly[1][0], poly[1][1]))
    inside = True
    min_d2 = float("inf")
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        if cross < -1e-9:
            inside = False
        d2 = _point_to_segment_dist_sq(px, py, ax, ay, bx, by)
        if d2 < min_d2:
            min_d2 = d2
    return 0.0 if inside else math.sqrt(min_d2)


def _obb_vertical_occupancy_slices(
    x: float,
    y: float,
    floor_z: float,
    standing_height_m: float,
    radius_m: float,
    obj: ObjectGroundTruth,
) -> tuple[bool, float, float] | None:
    """Exact continuous intersection between vertical cylinder `(x, y, radius_m, [floor_z, floor_z+H])` and OBB.

    Because the 2D XY distance `f(z) = dist_xy((x, y), OBB ∩ {Z=z})` is a convex function of `z`
    over `[z_a, z_b]`, golden-section minimization finds the exact closest approach without grid
    aliasing, and two binary searches locate the exact `[lowest_hit_z, highest_hit_z]` to < 0.5 mm.
    """
    extracted = _extract_obb_corners(obj)
    if extracted is None:
        return None
    corners, obb_zmin, obb_zmax = extracted

    z_a = max(floor_z + 0.005, obb_zmin)
    z_b = min(floor_z + standing_height_m, obb_zmax)
    if z_a > z_b + 1e-9:
        return (False, floor_z + standing_height_m, floor_z)

    def _dist_at(zv: float) -> float:
        poly = _obb_slice_polygon_xy(corners, zv)
        return _point_to_convex_polygon_dist_xy(x, y, poly)

    # Golden-section search on convex f(z) over [z_a, z_b]
    phi = 0.6180339887498949
    lo, hi = z_a, z_b
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _dist_at(c)
    fd = _dist_at(d)
    for _ in range(22):
        if hi - lo < 1e-4:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _dist_at(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _dist_at(d)

    # Also check endpoints (handles flat/degenerate Z slices cleanly)
    fa = _dist_at(z_a)
    fb = _dist_at(z_b)
    z_star = 0.5 * (lo + hi)
    f_star = _dist_at(z_star)
    if fa < f_star:
        z_star, f_star = z_a, fa
    if fb < f_star:
        z_star, f_star = z_b, fb

    eff_r = float(radius_m) + 1e-4
    if f_star > eff_r:
        return (False, floor_z + standing_height_m, floor_z)

    # Binary search for exact lowest_hit_z in [z_a, z_star]
    if fa <= eff_r:
        low_z = z_a
    else:
        bl, bh = z_a, z_star
        for _ in range(16):
            bm = 0.5 * (bl + bh)
            if _dist_at(bm) <= eff_r:
                bh = bm
            else:
                bl = bm
        low_z = bh

    # Binary search for exact highest_hit_z in [z_star, z_b]
    if fb <= eff_r:
        high_z = z_b
    else:
        bl, bh = z_star, z_b
        for _ in range(16):
            bm = 0.5 * (bl + bh)
            if _dist_at(bm) <= eff_r:
                bl = bm
            else:
                bh = bm
        high_z = bl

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
            # Exact circular footprint test for vertical cylinders (P06)
            if o.attributes.get("shape") == "cylinder":
                cyl_cx = 0.5 * (o.aabb_min[0] + o.aabb_max[0])
                cyl_cy = 0.5 * (o.aabb_min[1] + o.aabb_max[1])
                sz_c = o.attributes.get("size_xyz")
                if sz_c and len(sz_c) >= 2:
                    cyl_r = 0.25 * (float(sz_c[0]) + float(sz_c[1]))
                else:
                    cyl_r = 0.25 * ((o.aabb_max[0] - o.aabb_min[0]) + (o.aabb_max[1] - o.aabb_min[1]))
                if math.hypot(x - cyl_cx, y - cyl_cy) > cyl_r + radius_m + 1e-5:
                    continue
                hits.append((o, o.aabb_min[2], o.aabb_max[2]))
                continue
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
                if contains(poly, x, y) and not point_in_floor_cutout(spec, rm, x, y, margin_m=radius_m):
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

    # Precompute torso-height solid wall rectangles on this floor (deducting doors, windows & passable breaches)
    # so grid cells inside wall thickness + robot_radius cannot squeeze around thin panels through solid walls (N07).
    from sillage.worldgen.compiler.geometry import WALL_THICKNESS, oriented_wall_segments

    all_rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    half_wt = WALL_THICKNESS * 0.5
    torso_walls: list[tuple[float, float, float, float, float, float, float, float, float, float]] = []
    for rid_w, p0_w, p1_w, wyaw_w, za_w, zb_w in oriented_wall_segments(spec.structure):
        rm_w = all_rooms_by_id.get(rid_w)
        if rm_w is not None and rm_w.floor_index != floor_index:
            continue
        if not (float(za_w) < floor_z + 1.45 and float(zb_w) > floor_z + 0.45):
            continue
        slen_w = math.hypot(p1_w[0] - p0_w[0], p1_w[1] - p0_w[1])
        if slen_w < 1e-6:
            continue
        mx_w, my_w = 0.5 * (p0_w[0] + p1_w[0]), 0.5 * (p0_w[1] + p1_w[1])
        ct_w, st_w = math.cos(wyaw_w), math.sin(wyaw_w)
        hx_w = slen_w * 0.5
        ex_w = abs(ct_w) * hx_w + abs(st_w) * half_wt
        ey_w = abs(st_w) * hx_w + abs(ct_w) * half_wt
        torso_walls.append((mx_w, my_w, ct_w, st_w, hx_w, half_wt, mx_w - ex_w, my_w - ey_w, mx_w + ex_w, my_w + ey_w))

    def _hits_torso_wall(px_q: float, py_q: float, r_q: float) -> bool:
        r_lim = max(0.0, float(r_q) - 1e-4)
        r_lim2 = r_lim * r_lim
        for mx_w, my_w, ct_w, st_w, hx_w, hy_w, wx0, wy0, wx1, wy1 in torso_walls:
            if px_q < wx0 - r_lim or px_q > wx1 + r_lim or py_q < wy0 - r_lim or py_q > wy1 + r_lim:
                continue
            dx_w, dy_w = px_q - mx_w, py_q - my_w
            u_w = dx_w * ct_w + dy_w * st_w
            v_w = -dx_w * st_w + dy_w * ct_w
            du_w = max(0.0, abs(u_w) - hx_w)
            dv_w = max(0.0, abs(v_w) - hy_w)
            if du_w * du_w + dv_w * dv_w < r_lim2:
                return True
        return False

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
            # Floor cutouts (atrium voids, stairwells & cross-floor breach holes) are non-traversable hazards
            if point_in_floor_cutout(spec, rm, wx, wy, margin_m=0.0):
                tier, hits = "blocked", [f"floor_cutout:{rm.room_id}"]
            elif _hits_torso_wall(wx, wy, radius_m):
                tier, hits = "blocked", [f"solid_wall:{rm.room_id}"]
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
        "torso_walls": torso_walls,
        "fl_objs": fl_objs,
    }


def _seg_line_crossing_s(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    d_line: float,
) -> float | None:
    """Return tangent coordinate `s` where segment `(ax,ay)->(bx,by)` crosses line `nx*x + ny*y = d_line`."""
    da = nx * ax + ny * ay - d_line
    db = nx * bx + ny * by - d_line
    denom = db - da
    if abs(denom) < 1e-9:
        if abs(da) <= 0.12:
            return 0.5 * (tx * (ax + bx) + ty * (ay + by))
        return None
    t = -da / denom
    if -0.15 <= t <= 1.15:
        ix = ax + t * (bx - ax)
        iy = ay + t * (by - ay)
        return tx * ix + ty * iy
    return None


def _can_cross_rooms(
    r_a: str,
    r_b: str,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    openings: list[Any],
    rooms_by_id: dict[str, RoomSpec],
    *,
    robot_radius_m: float = 0.22,
    allow_push_doors: bool = True,
) -> bool:
    if r_a == r_b:
        return True
    from sillage.worldgen.compiler.geometry import effective_door_angle_deg, opening_wall_yaw

    # 1. Authored openings: check clear door width >= 2*robot_radius, door push policy & exact wall crossing (N02)
    min_pass_w = 2.0 * float(robot_radius_m)
    for op in openings:
        if {r_a, r_b} != set(op.connects):
            continue
        if float(op.width_m) < min_pass_w - 1e-4:
            continue
        ang = abs(effective_door_angle_deg(op))
        if op.door_mode == "closed_pushable" and ang < 20.0 and not allow_push_doors:
            continue
        if op.door_mode == "ajar" and ang < 20.0:
            continue
        rm_ref = rooms_by_id.get(r_a) or rooms_by_id.get(r_b)
        wyaw = opening_wall_yaw(rm_ref, op.center_xy) if rm_ref is not None else 0.0
        tx, ty = math.cos(wyaw), math.sin(wyaw)
        nx, ny = -ty, tx
        ox_c, oy_c = float(op.center_xy[0]), float(op.center_xy[1])
        d_line = nx * ox_c + ny * oy_c
        s_cross = _seg_line_crossing_s(ax, ay, bx, by, tx, ty, nx, ny, d_line)
        if s_cross is not None:
            s_op = tx * ox_c + ty * oy_c
            clear_half = max(0.02, float(op.width_m) * 0.5 - float(robot_radius_m) + 0.04)
            if abs(s_cross - s_op) <= clear_half:
                return True

    # 2. Causal wall breaches: check breach clear width >= 2*robot_radius, height & exact crossing
    for rid in (r_a, r_b):
        rm = rooms_by_id.get(rid)
        if rm is None:
            continue
        dmg = rm.attributes.get("damage", {})
        gaps = list(dmg.get("wall_gaps", []))
        if dmg.get("wall_gap"):
            gaps.append(dmg["wall_gap"])
        for g in gaps:
            if isinstance(g, dict):
                gp0 = g.get("p0")
                gp1 = g.get("p1")
                if not (gp0 and gp1):
                    continue
                gz0, gz1 = float(g.get("z0", 0.0)), float(g.get("z1", 0.0))
                if gz0 - rm.elevation_z <= 0.45 and gz1 - rm.elevation_z >= 1.1:
                    gx0, gy0 = float(gp0[0]), float(gp0[1])
                    gx1, gy1 = float(gp1[0]), float(gp1[1])
                    glen = math.hypot(gx1 - gx0, gy1 - gy0)
                    if glen >= min_pass_w - 1e-4:
                        tx, ty = (gx1 - gx0) / glen, (gy1 - gy0) / glen
                        nx, ny = -ty, tx
                        d_line = nx * gx0 + ny * gy0
                        s_cross = _seg_line_crossing_s(ax, ay, bx, by, tx, ty, nx, ny, d_line)
                        if s_cross is not None:
                            s0 = tx * gx0 + ty * gy0
                            s1 = tx * gx1 + ty * gy1
                            lo_s, hi_s = min(s0, s1), max(s0, s1)
                            pad_r = max(0.0, float(robot_radius_m) - 0.04)
                            if lo_s + pad_r <= s_cross <= hi_s - pad_r:
                                return True
            elif len(g) == 6:
                wk, wf, ga, gb, gz0, gz1 = g
                glen = abs(float(gb) - float(ga))
                if glen >= min_pass_w - 1e-4 and gz0 - rm.elevation_z <= 0.45 and gz1 - rm.elevation_z >= 1.1:
                    tx, ty = (1.0, 0.0) if wk == 0 else (0.0, 1.0)
                    nx, ny = -ty, tx
                    d_line = ny * float(wf) if wk == 0 else nx * float(wf)
                    s_cross = _seg_line_crossing_s(ax, ay, bx, by, tx, ty, nx, ny, d_line)
                    if s_cross is not None:
                        lo_s, hi_s = min(float(ga), float(gb)), max(float(ga), float(gb))
                        pad_r = max(0.0, float(robot_radius_m) - 0.04)
                        if lo_s + pad_r <= s_cross <= hi_s - pad_r:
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
    robot_radius_m: float = 0.22,
    allow_push_doors: bool = True,
    grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run multi-tier Dijkstra from `start_xy` to `goal_xy` and report required traversability tier."""
    g = grid or build_floor_traversability_grid(
        spec, manifest, floor_index=floor_index, resolution_m=resolution_m, radius_m=robot_radius_m
    )
    ox, oy = g["origin_xy"]
    res = g["resolution_m"]
    ny, nx = g["shape_yx"]
    cells = g["cells"]
    crooms = g["cell_rooms"]
    blockers = g["cell_blockers"]
    rooms_by_id = g["rooms_by_id"]

    # Validate continuous endpoints strictly: room membership, cutout margin & solid wall clearance (N02!)
    from sillage.specs.structure import (
        edges as _poly_edges,
        point_to_segment_distance as _pt_seg_dist,
    )
    from sillage.worldgen.compiler.geometry import WALL_THICKNESS, effective_door_angle_deg, opening_wall_yaw

    wall_req_clear = WALL_THICKNESS * 0.5 + float(robot_radius_m) - 1e-4

    def _in_passable_aperture_on_wall(rm: RoomSpec, px: float, py: float) -> bool:
        min_w = max(0.35, 2.0 * float(robot_radius_m))
        for op in spec.structure.openings:
            if rm.room_id not in op.connects or "exterior" in op.connects:
                continue
            if float(op.width_m) < min_w - 1e-4:
                continue
            ang = abs(effective_door_angle_deg(op))
            if op.door_mode == "closed_pushable" and ang < 20.0 and not allow_push_doors:
                continue
            if op.door_mode == "ajar" and ang < 20.0:
                continue
            wyaw = opening_wall_yaw(rm, op.center_xy)
            tx, ty = math.cos(wyaw), math.sin(wyaw)
            nx_w, ny_w = -ty, tx
            ox_c, oy_c = float(op.center_xy[0]), float(op.center_xy[1])
            perp = abs((px - ox_c) * nx_w + (py - oy_c) * ny_w)
            along = abs((px - ox_c) * tx + (py - oy_c) * ty)
            if perp <= wall_req_clear + 0.08 and along <= max(0.02, float(op.width_m) * 0.5 - float(robot_radius_m) + 0.04):
                return True
        # Check wall_gaps on ALL rooms sharing this floor so both sides of a shared breach are symmetric (N02!)
        for cand_rm in rooms_by_id.values():
            dmg = cand_rm.attributes.get("damage", {}) or {}
            gaps = list(dmg.get("wall_gaps", []) or [])
            if dmg.get("wall_gap"):
                gaps.append(dmg["wall_gap"])
            for g_item in gaps:
                if isinstance(g_item, dict) and g_item.get("p0") and g_item.get("p1"):
                    gz0, gz1 = float(g_item.get("z0", 0.0)), float(g_item.get("z1", 0.0))
                    if gz0 - cand_rm.elevation_z > 0.45 or gz1 - cand_rm.elevation_z < 1.1:
                        continue
                    gx0, gy0 = float(g_item["p0"][0]), float(g_item["p0"][1])
                    gx1, gy1 = float(g_item["p1"][0]), float(g_item["p1"][1])
                    glen = math.hypot(gx1 - gx0, gy1 - gy0)
                    if glen < min_w - 1e-4:
                        continue
                    tx, ty = (gx1 - gx0) / glen, (gy1 - gy0) / glen
                    nx_w, ny_w = -ty, tx
                    perp = abs((px - gx0) * nx_w + (py - gy0) * ny_w)
                    along = (px - gx0) * tx + (py - gy0) * ty
                    pad_r = max(0.0, float(robot_radius_m) - 0.04)
                    if perp <= wall_req_clear + 0.08 and pad_r <= along <= glen - pad_r:
                        return True
                elif isinstance(g_item, (list, tuple)) and len(g_item) == 6:
                    wk, wf, ga, gb, gz0, gz1 = g_item
                    glen = abs(float(gb) - float(ga))
                    if glen < min_w - 1e-4 or float(gz0) - cand_rm.elevation_z > 0.45 or float(gz1) - cand_rm.elevation_z < 1.1:
                        continue
                    lo_g, hi_g = min(float(ga), float(gb)), max(float(ga), float(gb))
                    perp = abs(py - float(wf)) if wk == 0 else abs(px - float(wf))
                    along = px if wk == 0 else py
                    pad_r = max(0.0, float(robot_radius_m) - 0.04)
                    if perp <= wall_req_clear + 0.08 and lo_g + pad_r <= along <= hi_g - pad_r:
                        return True
        return False

    torso_walls = g.get("torso_walls", [])
    fl_objs = g.get("fl_objs", [])
    floor_z = float(g["floor_z"])

    def _pt_hits_wall(px_q: float, py_q: float) -> bool:
        r_lim = max(0.0, float(robot_radius_m) - 1e-4)
        r_lim2 = r_lim * r_lim
        for mx_w, my_w, ct_w, st_w, hx_w, hy_w, wx0, wy0, wx1, wy1 in torso_walls:
            if px_q < wx0 - r_lim or px_q > wx1 + r_lim or py_q < wy0 - r_lim or py_q > wy1 + r_lim:
                continue
            dx_w, dy_w = px_q - mx_w, py_q - my_w
            u_w = dx_w * ct_w + dy_w * st_w
            v_w = -dx_w * st_w + dy_w * ct_w
            du_w = max(0.0, abs(u_w) - hx_w)
            dv_w = max(0.0, abs(v_w) - hy_w)
            if du_w * du_w + dv_w * dv_w < r_lim2:
                return True
        return False

    def _resolve_endpoint(pt: tuple[float, float]) -> tuple[str, tuple[int, int]] | None:
        px, py = float(pt[0]), float(pt[1])
        if not (ox <= px < ox + nx * res and oy <= py < oy + ny * res):
            return None
        owner_rm: RoomSpec | None = None
        for rm in rooms_by_id.values():
            rm_poly = outline(rm)
            if contains(rm_poly, px, py) and not point_in_floor_cutout(spec, rm, px, py, margin_m=float(robot_radius_m)):
                owner_rm = rm
                break
        if owner_rm is None:
            return None
        rm_poly = outline(owner_rm)
        for ea, eb in _poly_edges(rm_poly):
            if _pt_seg_dist(px, py, ea, eb) < wall_req_clear:
                if not _in_passable_aperture_on_wall(owner_rm, px, py):
                    return None
        if _pt_hits_wall(px, py):
            return None
        ix0 = max(0, min(nx - 1, int((px - ox) / res)))
        iy0 = max(0, min(ny - 1, int((py - oy) / res)))
        if crooms[iy0][ix0] == owner_rm.room_id and cells[iy0][ix0] != "blocked":
            return owner_rm.room_id, (ix0, iy0)
        # Check if the continuous endpoint itself is unobstructed before snapping to nearest clear in-room cell
        cont_tier, _, _ = classify_point_3d(px, py, floor_z, fl_objs, radius_m=robot_radius_m)
        if crooms[iy0][ix0] == owner_rm.room_id and cont_tier == "blocked":
            return owner_rm.room_id, (ix0, iy0)
        # Never map an endpoint across a solid wall into another room! Pick nearest valid in-room cell instead (N02).
        best_clear: tuple[int, int] | None = None
        best_clear_d2 = float("inf")
        best_any: tuple[int, int] | None = None
        best_any_d2 = float("inf")
        for dy_s in range(-2, 3):
            for dx_s in range(-2, 3):
                jx, jy = ix0 + dx_s, iy0 + dy_s
                if not (0 <= jx < nx and 0 <= jy < ny):
                    continue
                if crooms[jy][jx] != owner_rm.room_id:
                    continue
                cx_j = ox + (jx + 0.5) * res
                cy_j = oy + (jy + 0.5) * res
                if not contains(rm_poly, 0.5 * (px + cx_j), 0.5 * (py + cy_j)):
                    continue
                d2 = (cx_j - px) ** 2 + (cy_j - py) ** 2
                if d2 < best_any_d2:
                    best_any_d2 = d2
                    best_any = (jx, jy)
                if cells[jy][jx] != "blocked" and d2 < best_clear_d2:
                    best_clear_d2 = d2
                    best_clear = (jx, jy)
        chosen = best_clear if (cont_tier != "blocked" and best_clear is not None) else best_any
        if chosen is None:
            return None
        return owner_rm.room_id, chosen

    ep_start = _resolve_endpoint(start_xy)
    ep_goal = _resolve_endpoint(goal_xy)
    if ep_start is None or ep_goal is None:
        return {
            "floor_index": floor_index,
            "start_xy": [round(float(start_xy[0]), 3), round(float(start_xy[1]), 3)],
            "goal_xy": [round(float(goal_xy[0]), 3), round(float(goal_xy[1]), 3)],
            "reachable": False,
            "min_required_tier": "blocked",
            "path_length_m": None,
            "weighted_cost_m": None,
            "path_waypoints": 0,
            "encountered_obstacles": [],
            "tier_counts": dict(g["tier_counts"]),
            "reason": "endpoint_outside_floor_or_wall_blocked",
        }

    s_idx = ep_start[1]
    t_idx = ep_goal[1]

    def _run_dijkstra(allowed: set[str]) -> tuple[bool, float, list[tuple[int, int]]]:
        s = s_idx
        t = t_idx
        if cells[s[1]][s[0]] not in allowed or cells[t[1]][t[0]] not in allowed:
            return False, float("inf"), []
        can_push_door = allow_push_doors and ("pushable_block" in allowed)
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
            ax = ox + (x + 0.5) * res
            ay = oy + (y + 0.5) * res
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
                bx = ox + (nx_ + 0.5) * res
                by = oy + (ny_ + 0.5) * res
                if ra != rb:
                    if not _can_cross_rooms(
                        ra,
                        rb,
                        ax,
                        ay,
                        bx,
                        by,
                        g["openings"],
                        rooms_by_id,
                        robot_radius_m=robot_radius_m,
                        allow_push_doors=can_push_door,
                    ):
                        continue
                # Continuous edge anti-tunneling check against thin static panels and solid wall jambs (N07)
                step_len = step_mult * res
                if step_len > max(0.16, robot_radius_m * 0.8):
                    n_sub = max(1, int(math.ceil(step_len / max(0.16, robot_radius_m * 0.85))) - 1)
                    seg_x0 = min(ax, bx) - robot_radius_m - 0.05
                    seg_x1 = max(ax, bx) + robot_radius_m + 0.05
                    seg_y0 = min(ay, by) - robot_radius_m - 0.05
                    seg_y1 = max(ay, by) + robot_radius_m + 0.05
                    near_objs = [
                        o
                        for o in fl_objs
                        if o.aabb_max[0] >= seg_x0
                        and o.aabb_min[0] <= seg_x1
                        and o.aabb_max[1] >= seg_y0
                        and o.aabb_min[1] <= seg_y1
                    ]
                    edge_blocked = False
                    for k_sub in range(1, n_sub + 1):
                        frac_s = k_sub / float(n_sub + 1)
                        mx_s = ax + (bx - ax) * frac_s
                        my_s = ay + (by - ay) * frac_s
                        if _pt_hits_wall(mx_s, my_s):
                            edge_blocked = True
                            break
                        if near_objs:
                            sub_tier, _, _ = classify_point_3d(mx_s, my_s, floor_z, near_objs, radius_m=robot_radius_m)
                            if sub_tier not in allowed:
                                edge_blocked = True
                                break
                    if edge_blocked:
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

    geom_length_m: float | None = None
    if chosen_path:
        geom_length_m = 0.0
        for idx in range(len(chosen_path) - 1):
            x0, y0 = chosen_path[idx]
            x1, y1 = chosen_path[idx + 1]
            geom_length_m += math.hypot(x1 - x0, y1 - y0) * res
        geom_length_m = round(geom_length_m, 3)

    encountered_objs: list[str] = []
    seen_objs: set[str] = set()
    for cell in chosen_path:
        for oid in blockers.get(cell, []):
            if oid not in seen_objs:
                seen_objs.add(oid)
                encountered_objs.append(oid)

    # When completely blocked, also record blockers at start/goal cells for diagnostics
    if req_tier == "blocked":
        for endpoint in (s_idx, t_idx):
            for oid in blockers.get(endpoint, []):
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
        "path_length_m": geom_length_m,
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

    def _stair_approach_points(rm: RoomSpec, tr_xy: tuple[float, float]) -> list[tuple[float, float]]:
        """Return solid landing & corridor approach points serving stairwell room `rm` (outside shaft cutout)."""
        pts: list[tuple[float, float]] = []
        # 1. Corridor opening serving this stairwell room -> probe corridor side just outside doorway
        for op in spec.structure.openings:
            if rm.room_id not in op.connects:
                continue
            other_id = next((c for c in op.connects if c != rm.room_id and c in rooms_by_id), None)
            if other_id is None:
                continue
            other_rm = rooms_by_id[other_id]
            ox_op, oy_op = float(op.center_xy[0]), float(op.center_xy[1])
            (rx0, ry0), (rx1, ry1) = other_rm.bounds_xy
            ocx, ocy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
            vx, vy = ocx - ox_op, ocy - oy_op
            d = max(math.hypot(vx, vy), 1e-6)
            # Step 0.45 m into corridor/adjacent room so we verify approach is unblocked
            pts.append((ox_op + (vx / d) * 0.45, oy_op + (vy / d) * 0.45))
            # Also check doorway threshold itself
            pts.append((ox_op, oy_op))
        # 2. If stairwell has a solid apron strip between room edge and cutout, add its center
        (sx0, sy0), (sx1, sy1) = rm.bounds_xy
        cutouts = room_floor_cutouts(spec, rm)
        if not cutouts:
            pts.append((float(tr_xy[0]), float(tr_xy[1])))
        else:
            cx0, cy0 = cutouts[0][0]
            if cy0 - sy0 >= 0.15:
                pts.append((float(tr_xy[0]), 0.5 * (sy0 + cy0)))
        return pts or [(0.5 * (sx0 + sx1), sy0 + 0.15)]

    def _stair_end_blocked(rm: RoomSpec, tr_xy: tuple[float, float]) -> bool:
        """Check whether either the corridor approach or the stairwell landing/step zone is obstructed by obstacles."""
        fl = rm.floor_index
        fz = float(rm.elevation_z)
        ceil_z = fz + float(rm.ceiling_height)
        fl_objs = [
            o for o in manifest.objects if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_z
        ]
        # 1. Check stair step mouth AND stairwell entry landing against physical obstacles
        #    (ignores expected shaft cutout on upper floors while reliably catching rubble piled inside stair_f0/f1)
        (sx0, sy0), (sx1, sy1) = rm.bounds_xy
        scx = 0.5 * (sx0 + sx1)
        landing_probes: list[tuple[float, float]] = [
            (float(tr_xy[0]), float(tr_xy[1])),
            (scx, min(sy1 - 0.15, sy0 + 0.45)),
        ]
        for px, py in landing_probes:
            step_tier, _, _ = classify_point_3d(px, py, fz, fl_objs, radius_m=0.22)
            if step_tier == "blocked":
                return True
        if not room_floor_cutouts(spec, rm):
            if _zone_blocked(fl, scx, min(sy1 - 0.15, sy0 + 0.55), half_w=0.45):
                return True
        # 2. Check corridor approach outside the stairwell doorway using the floor traversability grid
        approach_pts = _stair_approach_points(rm, tr_xy)
        corridor_probes = [
            (px, py)
            for (px, py) in approach_pts
            if not point_in_floor_cutout(spec, rm, px, py, margin_m=0.05)
        ]
        if not corridor_probes:
            return False
        # Stair is reachable if at least one valid corridor/landing approach point is unblocked
        return all(_zone_blocked(fl, px, py, half_w=0.40) for px, py in corridor_probes)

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
        if _stair_end_blocked(rf, tr.start_xy) or _stair_end_blocked(rt, tr.end_xy):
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


def compute_safe_spawns_for_room(
    spec: WorldSpec,
    room: RoomSpec,
    floor_objs: list[ObjectGroundTruth] | None = None,
    *,
    clearance_radius_m: float = 0.24,
    max_spawns: int = 3,
) -> list[tuple[float, float, float]]:
    """Find floor-supported, cutout-free, furniture-free interior spawn coordinates `(x, y, z)` for `room`.

    Excludes:
      - Outside of `outline(room)` (concave / L-shaped notches);
      - All incoming/explicit floor cutouts (`room_floor_cutouts(spec, room)`);
      - Outgoing stair footprints (`tr.from_room == room.room_id`);
      - Compiled room props/obstacles via `classify_point_3d`.
    Returns `[]` when no physically supported clear point exists in `room`.
    """
    from sillage.specs.structure import rectangles

    poly = outline(room)
    cutouts = list(room_floor_cutouts(spec, room))
    # Also exclude outgoing stair flight footprints so ground-floor stairwells spawn on the flat landing, not under steps
    for tr in spec.structure.elevation_transitions:
        if tr.from_room == room.room_id:
            if tr.floor_cutout_xy is not None:
                (cx0, cy0), (cx1, cy1) = tr.floor_cutout_xy
                cutouts.append(((float(cx0), float(cy0)), (float(cx1), float(cy1))))
            else:
                pad = float(tr.width_m) * 0.5 + 0.15
                sx0 = min(float(tr.start_xy[0]), float(tr.end_xy[0])) - pad
                sx1 = max(float(tr.start_xy[0]), float(tr.end_xy[0])) + pad
                sy0 = min(float(tr.start_xy[1]), float(tr.end_xy[1])) - pad
                sy1 = max(float(tr.start_xy[1]), float(tr.end_xy[1])) + pad
                cutouts.append(((sx0, sy0), (sx1, sy1)))

    def _in_any_excluded(px: float, py: float, margin: float) -> bool:
        for (ax0, ay0), (ax1, ay1) in cutouts:
            if (ax0 - margin) <= px <= (ax1 + margin) and (ay0 - margin) <= py <= (ay1 + margin):
                return True
        return False

    # Decompose room polygon minus cutouts/stairs into supported floor rectangles
    xs = sorted(
        {round(float(px), 4) for px, _ in poly}
        | {round(v, 4) for (x0, _), (x1, _) in cutouts for v in (x0, x1)}
    )
    ys = sorted(
        {round(float(py), 4) for _, py in poly}
        | {round(v, 4) for (_, y0), (_, y1) in cutouts for v in (y0, y1)}
    )
    supported_rects: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for j in range(len(ys) - 1):
        ya, yb = ys[j], ys[j + 1]
        if yb - ya < 0.32:
            continue
        ym = 0.5 * (ya + yb)
        run_s: float | None = None
        run_e: float | None = None
        for i in range(len(xs) - 1):
            xa, xb = xs[i], xs[i + 1]
            if xb - xa < 1e-4:
                continue
            xm = 0.5 * (xa + xb)
            if contains(poly, xm, ym) and not _in_any_excluded(xm, ym, 0.0):
                if run_s is None:
                    run_s = xa
                run_e = xb
            else:
                if run_s is not None and run_e is not None and (run_e - run_s) >= 0.32:
                    supported_rects.append(((run_s, ya), (run_e, yb)))
                run_s = run_e = None
        if run_s is not None and run_e is not None and (run_e - run_s) >= 0.32:
            supported_rects.append(((run_s, ya), (run_e, yb)))

    from sillage.specs.structure import (
        edges as _poly_edges,
        is_axis_aligned,
        point_min_distance_to_boundary,
        polygon_safe_interior_point,
        rect_to_polygon,
    )
    from sillage.worldgen.compiler.geometry import WALL_THICKNESS

    rm_edges = _poly_edges(poly)
    cut_polys = [rect_to_polygon(c) for c in room_floor_cutouts(spec, room)]
    req_wall_margin = float(clearance_radius_m) + WALL_THICKNESS * 0.5

    if not supported_rects:
        if is_axis_aligned(poly):
            supported_rects = [
                rc
                for rc in rectangles(poly)
                if (rc[1][0] - rc[0][0]) >= 0.30
                and (rc[1][1] - rc[0][1]) >= 0.30
                and not _in_any_excluded(0.5 * (rc[0][0] + rc[1][0]), 0.5 * (rc[0][1] + rc[1][1]), 0.05)
            ]
        else:
            (bx0, by0), (bx1, by1) = room.bounds_xy
            supported_rects = [((bx0, by0), (bx1, by1))]

    supported_rects.sort(key=lambda rc: (rc[1][0] - rc[0][0]) * (rc[1][1] - rc[0][1]), reverse=True)
    candidates: list[tuple[float, float]] = []

    # Always seed with exact deepest interior point respecting cutouts and wall thickness (N03)
    deep_pt = polygon_safe_interior_point(poly, holes=cut_polys, min_margin=req_wall_margin)
    if deep_pt is not None and not _in_any_excluded(deep_pt[0], deep_pt[1], clearance_radius_m):
        candidates.append((float(deep_pt[0]), float(deep_pt[1])))

    for (rx0, ry0), (rx1, ry1) in supported_rects:
        cx_r, cy_r = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        if (
            contains(poly, cx_r, cy_r)
            and point_min_distance_to_boundary(cx_r, cy_r, rm_edges) >= req_wall_margin - 1e-4
            and not _in_any_excluded(cx_r, cy_r, clearance_radius_m)
        ):
            candidates.append((cx_r, cy_r))
        pad_x = min(req_wall_margin, 0.35 * (rx1 - rx0))
        pad_y = min(req_wall_margin, 0.35 * (ry1 - ry0))
        step = 0.36
        gx = rx0 + pad_x
        while gx <= rx1 - pad_x + 1e-6:
            gy = ry0 + pad_y
            while gy <= ry1 - pad_y + 1e-6:
                if (
                    contains(poly, gx, gy)
                    and point_min_distance_to_boundary(gx, gy, rm_edges) >= req_wall_margin - 1e-4
                    and not _in_any_excluded(gx, gy, clearance_radius_m)
                ):
                    candidates.append((gx, gy))
                gy += step
            gx += step

    if not candidates:
        return []

    fz = float(room.elevation_z)
    ceil_z = fz + float(room.ceiling_height)
    objs = [
        o for o in (floor_objs or [])
        if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_z
    ]

    # Never silently shrink wall/cutout margin below requested `clearance_radius_m` (N03)!
    for allowed_tiers in (("clear",), ("clear", "step_over", "low_clearance")):
        chosen: list[tuple[float, float, float]] = []
        for cx, cy in candidates:
            if point_in_floor_cutout(spec, room, cx, cy, margin_m=clearance_radius_m):
                continue
            if point_min_distance_to_boundary(cx, cy, rm_edges) < req_wall_margin - 1e-4:
                continue
            if objs:
                tier, _, hr = classify_point_3d(cx, cy, fz, objs, radius_m=clearance_radius_m)
                if tier not in allowed_tiers or hr < 0.55:
                    continue
            if all(math.hypot(cx - px, cy - py) >= 0.55 for px, py, _ in chosen):
                chosen.append((round(cx, 3), round(cy, 3), round(fz, 3)))
                if len(chosen) >= max_spawns:
                    return chosen
        if chosen:
            return chosen
    return []
