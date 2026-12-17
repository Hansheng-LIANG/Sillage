"""2D polygonal floor plans (rectilinear and arbitrary oblique simple polygons). All distances are metres."""

from __future__ import annotations

import math
from typing import Sequence

from pydantic import BaseModel, Field

Point = tuple[float, float]


class FloorSpec(BaseModel):
    floor_id: str
    elevation_z: float
    height: float = Field(gt=0)


class RegionSpec(BaseModel):
    region_id: str
    bounds_xy: tuple[Point, Point]
    floor_index: int = 0
    z_range: tuple[float, float]


class AnchorSpec(BaseModel):
    anchor_id: str
    room_id: str
    xyz: tuple[float, float, float]
    yaw: float = 0


def edges(poly: Sequence[Point]) -> list[tuple[Point, Point]]:
    pts = list(poly)
    return list(zip(pts, pts[1:] + pts[:1]))


def is_axis_aligned(poly: Sequence[Point], tol: float = 1e-6) -> bool:
    """Return True iff every polygon edge is horizontal or vertical within `tol`."""
    pts = list(poly)
    if len(pts) < 3:
        return True
    return all(
        abs(a[0] - b[0]) <= tol or abs(a[1] - b[1]) <= tol for a, b in edges(pts)
    )


def polygon_signed_area(poly: Sequence[Point]) -> float:
    """Signed 2D Shoelace area (> 0 for CCW, < 0 for CW)."""
    pts = list(poly)
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += float(x0) * float(y1) - float(x1) * float(y0)
    return 0.5 * acc


def polygon_area(poly: Sequence[Point]) -> float:
    """Unsigned 2D area of a simple polygon."""
    return abs(polygon_signed_area(poly))


def ensure_ccw(poly: Sequence[Point]) -> list[Point]:
    """Return vertices ordered counter-clockwise."""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if polygon_signed_area(pts) < 0.0:
        pts.reverse()
    return pts


def contains(poly: Sequence[Point], x: float, y: float) -> bool:
    """Standard ray-casting point-in-polygon test supporting arbitrary oblique edges."""
    inside = False
    fx, fy = float(x), float(y)
    for (ax, ay), (bx, by) in edges(poly):
        if (ay > fy) != (by > fy):
            x_int = ax + (fy - ay) * (bx - ax) / (by - ay)
            if x_int > fx:
                inside = not inside
    return inside


def _cross2d(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _point_on_segment(p: Point, a: Point, b: Point, eps: float = 1e-9) -> bool:
    if abs(_cross2d(a, b, p)) > eps * max(1.0, math.hypot(b[0] - a[0], b[1] - a[1])):
        return False
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def _segments_intersect(a: Point, b: Point, c: Point, d: Point, eps: float = 1e-9) -> bool:
    """Return True if closed segments `ab` and `cd` intersect or touch."""
    if (
        max(a[0], b[0]) < min(c[0], d[0]) - eps
        or max(c[0], d[0]) < min(a[0], b[0]) - eps
        or max(a[1], b[1]) < min(c[1], d[1]) - eps
        or max(c[1], d[1]) < min(a[1], b[1]) - eps
    ):
        return False
    o1 = _cross2d(a, b, c)
    o2 = _cross2d(a, b, d)
    o3 = _cross2d(c, d, a)
    o4 = _cross2d(c, d, b)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    return (
        _point_on_segment(c, a, b, eps)
        or _point_on_segment(d, a, b, eps)
        or _point_on_segment(a, c, d, eps)
        or _point_on_segment(b, c, d, eps)
    )


def _segments_properly_cross(a: Point, b: Point, c: Point, d: Point, eps: float = 1e-7) -> bool:
    """Return True iff open segments `ab` and `cd` strictly cross in their interiors."""
    o1 = _cross2d(a, b, c)
    o2 = _cross2d(a, b, d)
    o3 = _cross2d(c, d, a)
    o4 = _cross2d(c, d, b)
    return ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    )


def _point_in_triangle_inclusive(p: Point, a: Point, b: Point, c: Point, eps: float = 1e-9) -> bool:
    """Return True if `p` lies inside or on the boundary of CCW triangle `(a, b, c)`."""
    return (
        _cross2d(a, b, p) >= -eps
        and _cross2d(b, c, p) >= -eps
        and _cross2d(c, a, p) >= -eps
    )


def _bridge_hole_into_outer(outer: list[Point], hole_cw: list[Point]) -> list[Point]:
    """Merge a strictly interior CW hole into a CCW outer ring via Eberly's visibility bridge."""
    if len(hole_cw) < 3:
        return outer
    # Pick rightmost (max x, tie-break max y) vertex M of hole
    m_idx = max(range(len(hole_cw)), key=lambda i: (hole_cw[i][0], hole_cw[i][1]))
    mx, my = hole_cw[m_idx]

    n_out = len(outer)
    best_x = float("inf")
    hit_edge_idx = -1
    hit_exact_vertex = -1
    for i in range(n_out):
        a = outer[i]
        b = outer[(i + 1) % n_out]
        # Consider edges crossing horizontal ray y = my to the right of mx
        if abs(a[1] - my) <= 1e-9 and a[0] >= mx - 1e-9:
            if a[0] < best_x:
                best_x = a[0]
                hit_exact_vertex = i
                hit_edge_idx = i
        if (a[1] > my) != (b[1] > my):
            x_int = a[0] + (my - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x_int >= mx - 1e-9 and x_int < best_x - 1e-9:
                best_x = x_int
                hit_exact_vertex = -1
                hit_edge_idx = i

    if hit_edge_idx < 0:
        # Fallback: connect to closest outer vertex
        vis_idx = min(range(n_out), key=lambda i: math.hypot(outer[i][0] - mx, outer[i][1] - my))
    elif hit_exact_vertex >= 0:
        vis_idx = hit_exact_vertex
    else:
        a = outer[hit_edge_idx]
        b = outer[(hit_edge_idx + 1) % n_out]
        p_idx = hit_edge_idx if a[0] >= b[0] else (hit_edge_idx + 1) % n_out
        p = outer[p_idx]
        inter: Point = (best_x, my)
        # Ensure triangle (M, I, P) is oriented CCW for containment testing
        tri = ((mx, my), inter, p) if _cross2d((mx, my), inter, p) >= 0 else ((mx, my), p, inter)
        best_reflex = -1
        best_ang = float("inf")
        best_dist = float("inf")
        for i in range(n_out):
            if i == p_idx:
                continue
            prev_v = outer[(i - 1) % n_out]
            curr_v = outer[i]
            next_v = outer[(i + 1) % n_out]
            # Reflex vertex of CCW polygon has negative turn
            if _cross2d(prev_v, curr_v, next_v) < -1e-9:
                if _point_in_triangle_inclusive(curr_v, tri[0], tri[1], tri[2], eps=1e-9):
                    dx = curr_v[0] - mx
                    dy = curr_v[1] - my
                    ang = abs(math.atan2(dy, max(1e-12, dx)))
                    dist = math.hypot(dx, dy)
                    if ang < best_ang - 1e-9 or (abs(ang - best_ang) <= 1e-9 and dist < best_dist):
                        best_ang = ang
                        best_dist = dist
                        best_reflex = i
        vis_idx = best_reflex if best_reflex >= 0 else p_idx

    # Splice hole into outer ring using zero-width two-way bridge
    hole_rot = hole_cw[m_idx:] + hole_cw[:m_idx]
    return outer[: vis_idx + 1] + hole_rot + [hole_rot[0], outer[vis_idx]] + outer[vis_idx + 1 :]


def triangulate_polygon(
    poly: Sequence[Point],
    holes: Sequence[Sequence[Point]] | None = None,
) -> tuple[list[Point], list[tuple[int, int, int]]]:
    """Triangulate an arbitrary simple 2D polygon (convex or concave) with optional interior holes.

    Returns `(vertices_xy, triangles)` where each triangle `(i, j, k)` is oriented CCW.
    """
    ring_pts = ensure_ccw(poly)
    if len(ring_pts) < 3:
        return ring_pts, []

    if holes:
        valid_holes: list[list[Point]] = []
        for h in holes:
            hp = [(float(p[0]), float(p[1])) for p in h]
            if len(hp) < 3 or polygon_area(hp) < 1e-6:
                continue
            # Only bridge holes strictly inside the outer polygon
            if all(contains(ring_pts, hx, hy) for hx, hy in hp):
                if polygon_signed_area(hp) > 0.0:
                    hp.reverse()  # holes must be CW
                valid_holes.append(hp)
        # Sort holes right-to-left by max X so bridges never cross unprocessed holes
        valid_holes.sort(key=lambda hp: max(p[0] for p in hp), reverse=True)
        for hp in valid_holes:
            ring_pts = _bridge_hole_into_outer(ring_pts, hp)

    verts = list(ring_pts)
    active = list(range(len(verts)))
    tris: list[tuple[int, int, int]] = []

    def _same_pt(i: int, j: int) -> bool:
        return abs(verts[i][0] - verts[j][0]) <= 1e-9 and abs(verts[i][1] - verts[j][1]) <= 1e-9

    guard = len(active) * len(active) + 16
    while len(active) > 3 and guard > 0:
        guard -= 1
        # Prune consecutive duplicate or zero-area hairpin vertices created by bridges
        pruned = False
        m = len(active)
        for idx in range(m):
            i_prev = active[(idx - 1) % m]
            i_curr = active[idx]
            i_next = active[(idx + 1) % m]
            if _same_pt(i_curr, i_next) or _same_pt(i_prev, i_next):
                active.pop(idx)
                pruned = True
                break
        if pruned:
            continue

        ear_found = False
        m = len(active)
        for eps_cross in (1e-10, 0.0):
            for idx in range(m):
                i_prev = active[(idx - 1) % m]
                i_curr = active[idx]
                i_next = active[(idx + 1) % m]
                a, b, c = verts[i_prev], verts[i_curr], verts[i_next]
                if _cross2d(a, b, c) <= eps_cross:
                    continue
                blocked = False
                for other_idx in active:
                    if other_idx in (i_prev, i_curr, i_next):
                        continue
                    if _same_pt(other_idx, i_prev) or _same_pt(other_idx, i_curr) or _same_pt(other_idx, i_next):
                        continue
                    if _point_in_triangle_inclusive(verts[other_idx], a, b, c, eps=1e-9):
                        blocked = True
                        break
                if not blocked:
                    if abs(_cross2d(a, b, c)) > 1e-10:
                        tris.append((i_prev, i_curr, i_next))
                    active.pop(idx)
                    ear_found = True
                    break
            if ear_found:
                break

        if not ear_found:
            # Remove a collinear vertex if present; otherwise break safely
            removed_col = False
            for idx in range(len(active)):
                i_prev = active[(idx - 1) % len(active)]
                i_curr = active[idx]
                i_next = active[(idx + 1) % len(active)]
                if abs(_cross2d(verts[i_prev], verts[i_curr], verts[i_next])) <= 1e-8:
                    active.pop(idx)
                    removed_col = True
                    break
            if not removed_col:
                break

    if len(active) == 3:
        i0, i1, i2 = active
        if _cross2d(verts[i0], verts[i1], verts[i2]) > 1e-10:
            tris.append((i0, i1, i2))
        elif _cross2d(verts[i0], verts[i2], verts[i1]) > 1e-10:
            tris.append((i0, i2, i1))
    return verts, tris


def polygon_interior_point(poly: Sequence[Point]) -> Point:
    """Return a point guaranteed to lie strictly inside simple 2D polygon `poly`."""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    n = len(pts)
    if n < 3:
        return pts[0] if pts else (0.0, 0.0)
    signed2 = 0.0
    cx = cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        signed2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(signed2) > 1e-10:
        cand = (cx / (3.0 * signed2), cy / (3.0 * signed2))
        if contains(pts, cand[0], cand[1]):
            return cand
    verts, tris = triangulate_polygon(pts)
    if tris:
        best_tri = max(
            tris,
            key=lambda t: abs(_cross2d(verts[t[0]], verts[t[1]], verts[t[2]])),
        )
        a, b, c = verts[best_tri[0]], verts[best_tri[1]], verts[best_tri[2]]
        return ((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


def rectangles(poly: Sequence[Point]):
    """Partition a simple orthogonal polygon into non-overlapping rectangular cells."""
    xs, ys = [sorted(set(v)) for v in zip(*poly)]
    for a, b in zip(xs, xs[1:]):
        for c, d in zip(ys, ys[1:]):
            if contains(poly, (a + b) / 2, (c + d) / 2):
                yield ((a, c), (b, d))


def rect_polygon_overlap_area(
    rect_xy: tuple[Point, Point],
    poly: Sequence[Point],
) -> float:
    """Exact 2D intersection area between an axis-aligned rectangle and any simple polygon."""
    (qx0, qy0), (qx1, qy1) = rect_xy
    if qx1 <= qx0 or qy1 <= qy0:
        return 0.0
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if len(pts) < 3:
        return 0.0
    if is_axis_aligned(pts):
        total = 0.0
        for (rx0, ry0), (rx1, ry1) in rectangles(pts):
            ox = max(0.0, min(qx1, rx1) - max(qx0, rx0))
            oy = max(0.0, min(qy1, ry1) - max(qy0, ry0))
            total += ox * oy
        return total

    # Sutherland-Hodgman clip of arbitrary simple polygon against the 4 half-planes of rect_xy
    def _clip_edge(ring: list[Point], inside_fn, intersect_fn) -> list[Point]:
        if not ring:
            return []
        out: list[Point] = []
        prev = ring[-1]
        prev_in = inside_fn(prev)
        for curr in ring:
            curr_in = inside_fn(curr)
            if curr_in:
                if not prev_in:
                    out.append(intersect_fn(prev, curr))
                out.append(curr)
            elif prev_in:
                out.append(intersect_fn(prev, curr))
            prev, prev_in = curr, curr_in
        return out

    clipped = ensure_ccw(pts)
    clipped = _clip_edge(
        clipped,
        lambda p: p[0] >= qx0,
        lambda a, b: (qx0, a[1] + (qx0 - a[0]) * (b[1] - a[1]) / (b[0] - a[0])),
    )
    clipped = _clip_edge(
        clipped,
        lambda p: p[0] <= qx1,
        lambda a, b: (qx1, a[1] + (qx1 - a[0]) * (b[1] - a[1]) / (b[0] - a[0])),
    )
    clipped = _clip_edge(
        clipped,
        lambda p: p[1] >= qy0,
        lambda a, b: (a[0] + (qy0 - a[1]) * (b[0] - a[0]) / (b[1] - a[1]), qy0),
    )
    clipped = _clip_edge(
        clipped,
        lambda p: p[1] <= qy1,
        lambda a, b: (a[0] + (qy1 - a[1]) * (b[0] - a[0]) / (b[1] - a[1]), qy1),
    )
    return polygon_area(clipped) if len(clipped) >= 3 else 0.0


def polygons_overlap(poly_a: Sequence[Point], poly_b: Sequence[Point], eps: float = 1e-5) -> bool:
    """Return True iff two simple 2D polygons have overlapping interior area (> tolerance)."""
    pa = [(float(p[0]), float(p[1])) for p in poly_a]
    pb = [(float(p[0]), float(p[1])) for p in poly_b]
    if len(pa) < 3 or len(pb) < 3:
        return False
    ax0, ax1 = min(p[0] for p in pa), max(p[0] for p in pa)
    ay0, ay1 = min(p[1] for p in pa), max(p[1] for p in pa)
    bx0, bx1 = min(p[0] for p in pb), max(p[0] for p in pb)
    by0, by1 = min(p[1] for p in pb), max(p[1] for p in pb)
    if min(ax1, bx1) - max(ax0, bx0) <= eps or min(ay1, by1) - max(ay0, by0) <= eps:
        return False

    if is_axis_aligned(pa) and is_axis_aligned(pb):
        rects_b = list(rectangles(pb))
        for (x, y), (u, v) in rectangles(pa):
            for (a, b), (c, d) in rects_b:
                if min(c, u) - max(x, a) > eps and min(d, v) - max(y, b) > eps:
                    return True
        return False

    ea = edges(pa)
    eb = edges(pb)
    for a0, a1 in ea:
        for b0, b1 in eb:
            if _segments_properly_cross(a0, a1, b0, b1, eps=eps):
                return True

    def _has_interior_point_inside(src: list[Point], dst: list[Point], dst_edges: list[tuple[Point, Point]]) -> bool:
        verts, tris = triangulate_polygon(src)
        for i0, i1, i2 in tris:
            a, b, c = verts[i0], verts[i1], verts[i2]
            cx = (a[0] + b[0] + c[0]) / 3.0
            cy = (a[1] + b[1] + c[1]) / 3.0
            if contains(dst, cx, cy):
                # Exclude numerical boundary noise
                on_bdy = any(_point_on_segment((cx, cy), d0, d1, eps=eps) for d0, d1 in dst_edges)
                if not on_bdy:
                    return True
        return False

    return _has_interior_point_inside(pa, pb, eb) or _has_interior_point_inside(pb, pa, ea)


def check_polygon(poly: Sequence[Point]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Validate any simple non-self-intersecting 2D polygon (rectilinear or oblique)."""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if len(pts) < 3 or len(set(pts)) != len(pts):
        raise ValueError("Expected >=3 distinct vertices, omit repeated closing vertex")
    lines = edges(pts)
    n = len(lines)
    for i, (a, b) in enumerate(lines):
        seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg_len <= 1e-7:
            raise ValueError("Degenerate zero-length polygon edge")
        # Check adjacent edge for 180-degree collinear fold-back
        prev_a, _ = lines[(i - 1) % n]
        ux, uy = a[0] - prev_a[0], a[1] - prev_a[1]
        vx, vy = b[0] - a[0], b[1] - a[1]
        if abs(ux * vy - uy * vx) <= 1e-8 * max(1.0, math.hypot(ux, uy) * seg_len) and (ux * vx + uy * vy) < 0.0:
            raise ValueError("Self-intersecting polygon")
        for j, (c, d) in enumerate(lines[:i]):
            if j == i - 1 or (j == 0 and i == n - 1):
                continue
            if _segments_intersect(a, b, c, d, eps=1e-7):
                raise ValueError("Self-intersecting polygon")
    if polygon_area(pts) <= 1e-6:
        raise ValueError("Degenerate zero-area polygon")
    return tuple((min(v), max(v)) for v in zip(*pts))


def _room_poly(room) -> list[Point]:
    if room.polygon:
        return [(float(p[0]), float(p[1])) for p in room.polygon]
    (x, y), (u, v) = room.bounds_xy
    return [(float(x), float(y)), (float(u), float(y)), (float(u), float(v)), (float(x), float(v))]


def validate_layout(st):
    """Require a common wall over the whole aperture, not merely two known IDs."""
    by_id = {r.room_id: r for r in st.rooms}
    floor_polys: dict[int, list[tuple[str, list[Point]]]] = {}
    for r in st.rooms:
        if st.floors and not 0 <= r.floor_index < len(st.floors):
            raise ValueError(f"Invalid floor {r.room_id}")
        poly = _room_poly(r)
        for other_id, other_poly in floor_polys.get(r.floor_index, ()):
            if polygons_overlap(poly, other_poly, eps=1e-5):
                raise ValueError(f"Overlapping rooms {other_id} and {r.room_id}")
        floor_polys.setdefault(r.floor_index, []).append((r.room_id, poly))

    for anchor in st.anchors:
        room = by_id.get(anchor.room_id)
        if not room:
            raise ValueError(anchor.room_id)
        px, py, pz = anchor.xyz
        if (
            not contains(_room_poly(room), px, py)
            or not room.elevation_z <= pz <= room.elevation_z + room.ceiling_height
        ):
            raise ValueError(f"Anchor outside room: {anchor.anchor_id}")

    for region in st.regions:
        (x, y), (u, v) = region.bounds_xy
        if min(u - x, v - y, region.z_range[1] - region.z_range[0]) <= 0:
            raise ValueError(region.region_id)

    for op in st.openings:
        levels = set()
        ox, oy = float(op.center_xy[0]), float(op.center_xy[1])
        for key in op.connects:
            if key == "exterior":
                continue
            r = by_id[key]
            levels.add((r.floor_index, r.elevation_z))
            fitted = False
            for a, b in edges(_room_poly(r)):
                dx, dy = b[0] - a[0], b[1] - a[1]
                seg_len = math.hypot(dx, dy)
                if seg_len < 1e-6:
                    continue
                tx, ty = dx / seg_len, dy / seg_len
                perp = abs((ox - a[0]) * (-ty) + (oy - a[1]) * tx)
                proj = (ox - a[0]) * tx + (oy - a[1]) * ty
                if (
                    perp < 1e-3
                    and op.width_m / 2.0 - 1e-3 <= proj <= seg_len - op.width_m / 2.0 + 1e-3
                ):
                    fitted = True
                    break
            if not fitted:
                raise ValueError(f"{op.opening_id} does not fit wall of {key}")
        if len(levels) > 1:
            raise ValueError(f"Use a transition for {op.opening_id}")

    for t in st.elevation_transitions:
        if t.stair_shape != "straight" and (
            not t.floor_cutout_xy or t.num_steps < 2 or t.kind != "stairs"
        ):
            raise ValueError(f"{t.transition_id} needs a floor cutout and two flights")
        dz = by_id[t.to_room].elevation_z - by_id[t.from_room].elevation_z
        if dz <= 0 or (t.kind == "stairs" and dz / t.num_steps > 0.25 + 1e-6):
            raise ValueError(f"Check riser height for {t.transition_id}")

    for ev in getattr(st, "elevators", ()):
        (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
        if ex1 - ex0 < 1.2 or ey1 - ey0 < 1.2:
            raise ValueError(f"Elevator shaft too small: {ev.elevator_id}")
        if len(ev.floor_indices) < 2:
            raise ValueError(f"Elevator {ev.elevator_id} must serve >=2 floors")
        for fl, rid in ev.room_ids_by_floor.items():
            if rid not in by_id:
                raise ValueError(f"Elevator {ev.elevator_id} references unknown room {rid}")
            if by_id[rid].floor_index != int(fl):
                raise ValueError(f"Elevator {ev.elevator_id} room {rid} floor mismatch")

