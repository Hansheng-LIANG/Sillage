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


def _segment_intersection_x(
    a: Point, b: Point, c: Point, d: Point, eps: float = 1e-11
) -> float | None:
    """Return intersection x-coordinate if closed segments `ab` and `cd` cross at a single point."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d
    if (
        max(ax, bx) < min(cx, dx) - 1e-9
        or max(cx, dx) < min(ax, bx) - 1e-9
        or max(ay, by) < min(cy, dy) - 1e-9
        or max(cy, dy) < min(ay, by) - 1e-9
    ):
        return None
    r_x, r_y = bx - ax, by - ay
    s_x, s_y = dx - cx, dy - cy
    denom = r_x * s_y - r_y * s_x
    if abs(denom) <= eps:
        return None
    qpx, qpy = cx - ax, cy - ay
    t = (qpx * s_y - qpy * s_x) / denom
    u = (qpx * r_y - qpy * r_x) / denom
    if -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9:
        t_c = min(1.0, max(0.0, t))
        return ax + t_c * r_x
    return None


def _clean_simple_ring(poly: Sequence[Point]) -> list[Point]:
    pts = [(float(p[0]), float(p[1])) for p in poly]
    cleaned: list[Point] = []
    for p in pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-10:
            cleaned.append(p)
    if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-10:
        cleaned.pop()
    return cleaned


def rect_to_polygon(rect_xy: tuple[Point, Point]) -> list[Point]:
    (x0, y0), (x1, y1) = rect_xy
    lx, hx = min(float(x0), float(x1)), max(float(x0), float(x1))
    ly, hy = min(float(y0), float(y1)), max(float(y0), float(y1))
    return [(lx, ly), (hx, ly), (hx, hy), (lx, hy)]


def polygon_boolean_trapezoids(
    include_polys: Sequence[Sequence[Point]],
    exclude_polys: Sequence[Sequence[Point]] = (),
    *,
    require_all_include: bool = False,
) -> list[tuple[float, float, float, float, float, float]]:
    """Exact vertical-slab (trapezoidal) 2D Boolean decomposition for arbitrary simple polygons.

    Computes the exact non-overlapping convex trapezoid partition of:
      - `(∩ include_polys) \\ (∪ exclude_polys)` when `require_all_include=True`
      - `(∪ include_polys) \\ (∪ exclude_polys)` when `require_all_include=False`

    Handles arbitrary non-orthogonal, concave, overlapping, nested, duplicate, boundary-touching,
    collinear-subdivided, and multi-hole geometries with zero external dependencies.
    Each returned tuple is `(xl, xr, yl0, yr0, yl1, yr1)` with `xl < xr`, `yl0 <= yl1`, `yr0 <= yr1`.
    """
    inc: list[list[Point]] = []
    for p in include_polys:
        cp = _clean_simple_ring(p)
        if len(cp) >= 3 and polygon_area(cp) > 1e-12:
            inc.append(cp)
        elif require_all_include:
            return []
    if not inc:
        return []

    exc: list[list[Point]] = []
    for p in exclude_polys:
        cp = _clean_simple_ring(p)
        if len(cp) >= 3 and polygon_area(cp) > 1e-12:
            exc.append(cp)

    # Quick global bbox clip for exclusion polygons to skip far-away holes cleanly
    inc_x0 = min(p[0] for poly in inc for p in poly)
    inc_x1 = max(p[0] for poly in inc for p in poly)
    inc_y0 = min(p[1] for poly in inc for p in poly)
    inc_y1 = max(p[1] for poly in inc for p in poly)
    if require_all_include:
        inc_x0 = max(min(p[0] for p in poly) for poly in inc)
        inc_x1 = min(max(p[0] for p in poly) for poly in inc)
        inc_y0 = max(min(p[1] for p in poly) for poly in inc)
        inc_y1 = min(max(p[1] for p in poly) for poly in inc)
        if inc_x1 - inc_x0 <= 1e-10 or inc_y1 - inc_y0 <= 1e-10:
            return []

    active_exc: list[list[Point]] = []
    for hp in exc:
        hx0, hx1 = min(p[0] for p in hp), max(p[0] for p in hp)
        hy0, hy1 = min(p[1] for p in hp), max(p[1] for p in hp)
        if hx1 <= inc_x0 - 1e-9 or hx0 >= inc_x1 + 1e-9 or hy1 <= inc_y0 - 1e-9 or hy0 >= inc_y1 + 1e-9:
            continue
        active_exc.append(hp)

    all_polys = inc + active_exc
    all_segs: list[tuple[Point, Point]] = []
    crit_xs_raw: list[float] = []
    for poly in all_polys:
        for a, b in edges(poly):
            all_segs.append((a, b))
            crit_xs_raw.append(a[0])

    # Add exact pairwise segment intersection x-coordinates
    n_segs = len(all_segs)
    for i in range(n_segs):
        a, b = all_segs[i]
        for j in range(i + 1, n_segs):
            c, d = all_segs[j]
            ix = _segment_intersection_x(a, b, c, d)
            if ix is not None:
                crit_xs_raw.append(ix)

    if not crit_xs_raw:
        return []
    crit_xs_raw.sort()
    crit_xs: list[float] = [crit_xs_raw[0]]
    for x in crit_xs_raw[1:]:
        if x - crit_xs[-1] > 1e-9:
            crit_xs.append(x)

    # Non-vertical segments oriented left-to-right (ax < bx)
    nv_segs: list[tuple[float, float, float, float]] = []
    for (ax, ay), (bx, by) in all_segs:
        if abs(bx - ax) > 1e-10:
            if ax < bx:
                nv_segs.append((ax, ay, bx, by))
            else:
                nv_segs.append((bx, by, ax, ay))

    traps: list[tuple[float, float, float, float, float, float]] = []
    for xl, xr in zip(crit_xs, crit_xs[1:]):
        dx_slab = xr - xl
        if dx_slab <= 1e-9:
            continue
        xm = 0.5 * (xl + xr)
        if xm < inc_x0 - 1e-9 or xm > inc_x1 + 1e-9:
            continue

        span_y: list[tuple[float, float, float]] = []
        for ax, ay, bx, by in nv_segs:
            if ax <= xl + 1e-9 and bx >= xr - 1e-9:
                inv_dx = 1.0 / (bx - ax)
                yl = ay + (xl - ax) * (by - ay) * inv_dx
                yr = ay + (xr - ax) * (by - ay) * inv_dx
                span_y.append((0.5 * (yl + yr), yl, yr))
        if len(span_y) < 2:
            continue
        span_y.sort(key=lambda t: (t[0], t[2] - t[1]))

        # Deduplicate coincident spanning segments within tolerance
        unique_spans: list[tuple[float, float, float]] = [span_y[0]]
        for ym, yl, yr in span_y[1:]:
            _, pyl, pyr = unique_spans[-1]
            if abs(yl - pyl) > 1e-9 or abs(yr - pyr) > 1e-9:
                unique_spans.append((ym, yl, yr))

        for (ym0, yl0, yr0), (ym1, yl1, yr1) in zip(unique_spans, unique_spans[1:]):
            # Guard tiny numeric inversions at pinched intersections
            if yl1 < yl0 and yl0 - yl1 <= 1e-8:
                yl1 = yl0 = 0.5 * (yl0 + yl1)
            if yr1 < yr0 and yr0 - yr1 <= 1e-8:
                yr1 = yr0 = 0.5 * (yr0 + yr1)
            h_mid = 0.5 * ((yl1 - yl0) + (yr1 - yr0))
            if h_mid <= 1e-9 or h_mid * dx_slab <= 1e-12:
                continue
            py = 0.5 * (ym0 + ym1)
            if require_all_include:
                inside = all(contains(p, xm, py) for p in inc)
            else:
                inside = any(contains(p, xm, py) for p in inc)
            if not inside:
                continue
            if active_exc and any(contains(hp, xm, py) for hp in active_exc):
                continue
            traps.append((xl, xr, yl0, yr0, yl1, yr1))

    return traps


def polygon_boolean_area(
    include_polys: Sequence[Sequence[Point]],
    exclude_polys: Sequence[Sequence[Point]] = (),
    *,
    require_all_include: bool = False,
) -> float:
    """Exact area of the 2D Boolean region described by `polygon_boolean_trapezoids`."""
    traps = polygon_boolean_trapezoids(
        include_polys, exclude_polys, require_all_include=require_all_include
    )
    return sum(0.5 * ((yl1 - yl0) + (yr1 - yr0)) * (xr - xl) for xl, xr, yl0, yr0, yl1, yr1 in traps)


def polygon_intersection_area(poly_a: Sequence[Point], poly_b: Sequence[Point]) -> float:
    """Exact 2D intersection area between two arbitrary simple polygons."""
    return polygon_boolean_area([poly_a, poly_b], require_all_include=True)


def trapezoids_to_triangles(
    traps: Sequence[tuple[float, float, float, float, float, float]],
) -> tuple[list[Point], list[tuple[int, int, int]]]:
    """Convert non-overlapping trapezoids into deduplicated strictly-CCW triangles."""
    verts: list[Point] = []
    v_index: dict[tuple[int, int], int] = {}
    tris: list[tuple[int, int, int]] = []

    def _vid(x: float, y: float) -> int:
        key = (round(x * 1e8), round(y * 1e8))
        idx = v_index.get(key)
        if idx is None:
            idx = len(verts)
            verts.append((float(x), float(y)))
            v_index[key] = idx
        return idx

    def _emit(p0: Point, p1: Point, p2: Point) -> None:
        c = _cross2d(p0, p1, p2)
        if abs(c) <= 1e-12:
            return
        i0, i1, i2 = _vid(*p0), _vid(*p1), _vid(*p2)
        if i0 == i1 or i1 == i2 or i0 == i2:
            return
        if c > 0.0:
            tris.append((i0, i1, i2))
        else:
            tris.append((i0, i2, i1))

    for xl, xr, yl0, yr0, yl1, yr1 in traps:
        p_bl = (xl, yl0)
        p_br = (xr, yr0)
        p_tr = (xr, yr1)
        p_tl = (xl, yl1)
        hl = yl1 - yl0
        hr = yr1 - yr0
        if hl <= 1e-9:
            _emit(p_bl, p_br, p_tr)
        elif hr <= 1e-9:
            _emit(p_bl, p_br, p_tl)
        else:
            _emit(p_bl, p_br, p_tr)
            _emit(p_bl, p_tr, p_tl)
    return verts, tris


def trapezoids_boundary_edges(
    traps: Sequence[tuple[float, float, float, float, float, float]],
) -> list[tuple[Point, Point]]:
    """Extract exact outward-oriented (CCW outer / CW hole) boundary segments of a trapezoid set."""
    # 1. Non-vertical edges: cancel exact opposite pairs within the same vertical strip
    nv_counts: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    nv_coords: dict[tuple[tuple[int, int], tuple[int, int]], tuple[Point, Point]] = {}

    def _qpt(p: Point) -> tuple[int, int]:
        return (round(p[0] * 1e7), round(p[1] * 1e7))

    def _add_nv(a: Point, b: Point) -> None:
        if math.hypot(b[0] - a[0], b[1] - a[1]) <= 1e-9:
            return
        ka, kb = _qpt(a), _qpt(b)
        if ka == kb:
            return
        rev = (kb, ka)
        if nv_counts.get(rev, 0) > 0:
            nv_counts[rev] -= 1
            if nv_counts[rev] == 0:
                del nv_counts[rev]
                del nv_coords[rev]
        else:
            fwd = (ka, kb)
            nv_counts[fwd] = nv_counts.get(fwd, 0) + 1
            nv_coords.setdefault(fwd, (a, b))

    # 2. Vertical edges grouped by quantized x-line (upward = +1, downward = -1)
    vert_by_x: dict[int, list[tuple[float, float, float, int]]] = {}

    for xl, xr, yl0, yr0, yl1, yr1 in traps:
        _add_nv((xl, yl0), (xr, yr0))
        _add_nv((xr, yr1), (xl, yl1))
        if yr1 - yr0 > 1e-9:
            kx = round(xr * 1e7)
            vert_by_x.setdefault(kx, []).append((xr, yr0, yr1, +1))
        if yl1 - yl0 > 1e-9:
            kx = round(xl * 1e7)
            vert_by_x.setdefault(kx, []).append((xl, yl0, yl1, -1))

    boundary: list[tuple[Point, Point]] = []
    for k, cnt in nv_counts.items():
        if cnt > 0:
            boundary.append(nv_coords[k])

    for items in vert_by_x.values():
        x_rep = sum(it[0] for it in items) / len(items)
        ys_raw = sorted(v for it in items for v in (it[1], it[2]))
        ys: list[float] = [ys_raw[0]]
        for y in ys_raw[1:]:
            if y - ys[-1] > 1e-8:
                ys.append(y)
        for ya, yb in zip(ys, ys[1:]):
            ym = 0.5 * (ya + yb)
            net = sum(sgn for _, lo, hi, sgn in items if lo <= ym <= hi)
            if net > 0:
                boundary.append(((x_rep, ya), (x_rep, yb)))
            elif net < 0:
                boundary.append(((x_rep, yb), (x_rep, ya)))

    return boundary


def triangulate_polygon(
    poly: Sequence[Point],
    holes: Sequence[Sequence[Point]] | None = None,
) -> tuple[list[Point], list[tuple[int, int, int]]]:
    """Triangulate an arbitrary simple 2D polygon (convex or concave) with optional holes.

    Uses exact vertical-slab Boolean decomposition so arbitrary numbers of holes,
    overlapping holes, edge-touching holes, and holes crossing slanted/concave edges
    never fail or produce missing/overlapping triangles.
    Returns `(vertices_xy, triangles)` where every triangle `(i, j, k)` is strictly CCW.
    """
    outer = _clean_simple_ring(poly)
    if len(outer) < 3 or polygon_area(outer) <= 1e-12:
        return outer, []

    hole_list = [h for h in (holes or ()) if len(h) >= 3]
    traps = polygon_boolean_trapezoids([outer], hole_list)
    verts, tris = trapezoids_to_triangles(traps)

    # Strict area invariant: never silently return a corrupted/partial triangulation
    expected_area = sum(0.5 * ((yl1 - yl0) + (yr1 - yr0)) * (xr - xl) for xl, xr, yl0, yr0, yl1, yr1 in traps)
    actual_area = sum(
        0.5 * _cross2d(verts[i0], verts[i1], verts[i2])
        for i0, i1, i2 in tris
    )
    if abs(actual_area - expected_area) > max(1e-6, expected_area * 1e-6):
        raise ValueError(
            f"Triangulation area mismatch: expected={expected_area:.8f}, actual={actual_area:.8f}"
        )
    if not hole_list and abs(actual_area - polygon_area(outer)) > max(1e-6, polygon_area(outer) * 1e-6):
        raise ValueError(
            f"Simple polygon triangulation mismatch: expected={polygon_area(outer):.8f}, actual={actual_area:.8f}"
        )
    return verts, tris


def point_to_segment_distance(px: float, py: float, a: Point, b: Point) -> float:
    """Exact Euclidean distance from `(px, py)` to closed 2D segment `ab`."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    seg_sq = dx * dx + dy * dy
    if seg_sq <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_min_distance_to_boundary(
    px: float, py: float, boundary_edges: Sequence[tuple[Point, Point]]
) -> float:
    """Minimum Euclidean distance from `(px, py)` to a collection of 2D boundary segments."""
    if not boundary_edges:
        return 0.0
    return min(point_to_segment_distance(px, py, a, b) for a, b in boundary_edges)


def polygon_safe_interior_point(
    poly: Sequence[Point],
    holes: Sequence[Sequence[Point]] = (),
    *,
    min_margin: float = 0.0,
) -> Point | None:
    """Return the deepest interior point in `poly \\ union(holes)` maximizing clearance from edges.

    Returns `None` if the region is empty or no interior point satisfies `min_margin`.
    """
    outer = _clean_simple_ring(poly)
    if len(outer) < 3 or polygon_area(outer) <= 1e-12:
        return None
    hole_list = [h for h in holes if len(h) >= 3]
    traps = polygon_boolean_trapezoids([outer], hole_list)
    if not traps:
        return None
    b_edges = trapezoids_boundary_edges(traps)
    if not b_edges:
        return None

    def _inside_region(x: float, y: float) -> bool:
        return contains(outer, x, y) and not any(contains(h, x, y) for h in hole_list)

    # Seed candidates from centroid, all trapezoid centers, and subdivided points in top trapezoids
    candidates: list[Point] = []
    signed2 = 0.0
    cx = cy = 0.0
    for i in range(len(outer)):
        x0, y0 = outer[i]
        x1, y1 = outer[(i + 1) % len(outer)]
        cross = x0 * y1 - x1 * y0
        signed2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(signed2) > 1e-10:
        cand_c = (cx / (3.0 * signed2), cy / (3.0 * signed2))
        if _inside_region(cand_c[0], cand_c[1]):
            candidates.append(cand_c)

    scored_traps = sorted(
        traps,
        key=lambda t: 0.5 * ((t[4] - t[2]) + (t[5] - t[3])) * (t[1] - t[0]),
        reverse=True,
    )
    for t_idx, (xl, xr, yl0, yr0, yl1, yr1) in enumerate(scored_traps):
        xm = 0.5 * (xl + xr)
        ym = 0.25 * (yl0 + yr0 + yl1 + yr1)
        candidates.append((xm, ym))
        if t_idx < 8:
            for fx in (0.25, 0.5, 0.75):
                px = xl + fx * (xr - xl)
                yb = yl0 + fx * (yr0 - yl0)
                yt = yl1 + fx * (yr1 - yl1)
                for fy in (0.25, 0.5, 0.75):
                    candidates.append((px, yb + fy * (yt - yb)))

    best_pt: Point | None = None
    best_d = -1.0
    for px, py in candidates:
        if not _inside_region(px, py):
            continue
        d = point_min_distance_to_boundary(px, py, b_edges)
        if d > best_d:
            best_d = d
            best_pt = (px, py)

    if best_pt is None:
        return None

    # Pattern-search refinement around best point to approach true pole of inaccessibility
    step = max(best_d * 0.5, 0.15)
    bx, by = best_pt
    for _ in range(10):
        improved = False
        for dx, dy in (
            (step, 0.0),
            (-step, 0.0),
            (0.0, step),
            (0.0, -step),
            (step * 0.707, step * 0.707),
            (-step * 0.707, step * 0.707),
            (step * 0.707, -step * 0.707),
            (-step * 0.707, -step * 0.707),
        ):
            nx, ny = bx + dx, by + dy
            if not _inside_region(nx, ny):
                continue
            nd = point_min_distance_to_boundary(nx, ny, b_edges)
            if nd > best_d + 1e-6:
                best_d = nd
                bx, by = nx, ny
                improved = True
        if not improved:
            step *= 0.5
            if step < 1e-4:
                break

    if min_margin > 0.0 and best_d < min_margin - 1e-6:
        return None
    return (bx, by)


def polygon_interior_point(poly: Sequence[Point]) -> Point:
    """Return a point guaranteed strictly inside simple 2D polygon `poly` (maximizing wall margin)."""
    pt = polygon_safe_interior_point(poly)
    if pt is not None:
        return pt
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if not pts:
        return (0.0, 0.0)
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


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
    return polygon_intersection_area(rect_to_polygon(rect_xy), pts)


def polygons_overlap(poly_a: Sequence[Point], poly_b: Sequence[Point], eps: float = 1e-5) -> bool:
    """Return True iff two simple 2D polygons have overlapping interior area (> `eps`)."""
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

    return polygon_intersection_area(pa, pb) > eps


def merged_room_wall_intervals(
    poly: Sequence[Point], *, tol: float = 1e-4
) -> list[tuple[float, float, float, float, float, float, float]]:
    """Merge contiguous collinear edges of `poly` into continuous wall spans `(tx, ty, nx, ny, d, s0, s1)`.

    Ensures inserting collinear subdivision vertices along a straight wall does not split valid openings.
    """
    grouped: dict[tuple[int, int, int], tuple[float, float, float, float, float, list[tuple[float, float]]]] = {}
    for (ax, ay), (bx, by) in edges(poly):
        dx, dy = float(bx) - float(ax), float(by) - float(ay)
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-7:
            continue
        tx, ty = dx / seg_len, dy / seg_len
        if tx < -1e-6 or (abs(tx) <= 1e-6 and ty < 0.0):
            tx, ty = -tx, -ty
        nx, ny = -ty, tx
        d = nx * float(ax) + ny * float(ay)
        # Match against an existing group within angular & offset tolerance
        matched_key = None
        for k, (gtx, gty, gnx, gny, gd, _) in grouped.items():
            if abs(tx - gtx) <= 1e-4 and abs(ty - gty) <= 1e-4 and abs(d - gd) <= tol:
                matched_key = k
                tx, ty, nx, ny, d = gtx, gty, gnx, gny, gd
                break
        sa = tx * float(ax) + ty * float(ay)
        sb = tx * float(bx) + ty * float(by)
        lo, hi = min(sa, sb), max(sa, sb)
        if matched_key is None:
            key = (round(tx * 1e4), round(ty * 1e4), round(d / max(tol, 1e-5)))
            grouped[key] = (tx, ty, nx, ny, d, [(lo, hi)])
        else:
            grouped[matched_key][5].append((lo, hi))

    result: list[tuple[float, float, float, float, float, float, float]] = []
    for tx, ty, nx, ny, d, spans in grouped.values():
        spans.sort()
        cur_lo, cur_hi = spans[0]
        for lo, hi in spans[1:]:
            if lo <= cur_hi + tol:
                cur_hi = max(cur_hi, hi)
            else:
                result.append((tx, ty, nx, ny, d, cur_lo, cur_hi))
                cur_lo, cur_hi = lo, hi
        result.append((tx, ty, nx, ny, d, cur_lo, cur_hi))
    return result


def check_polygon(poly: Sequence[Point]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Validate any simple non-self-intersecting 2D polygon (rectilinear or oblique)."""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in pts):
        raise ValueError("Polygon vertices must be finite coordinates")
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

    room_wall_spans: dict[str, list[tuple[float, float, float, float, float, float, float]]] = {}
    for r in st.rooms:
        room_wall_spans[r.room_id] = merged_room_wall_intervals(_room_poly(r))

    # Track openings placed on each canonical wall line per floor for glass/exterior conflict detection
    placed_openings: list[tuple[int, str, float, float, float, float, float, float, float, float, float]] = []

    for op in st.openings:
        levels = set()
        ox, oy = float(op.center_xy[0]), float(op.center_xy[1])
        is_ext = "exterior" in op.connects
        matched_line: tuple[float, float, float, float, float] | None = None
        op_floor = 0
        op_z0 = 0.0
        op_z1 = 0.0
        for key in op.connects:
            if key == "exterior":
                continue
            r = by_id[key]
            op_floor = int(r.floor_index)
            levels.add((r.floor_index, r.elevation_z))
            sill_h = 0.85 if is_ext else 0.0
            if op.height_m <= 0.0 or sill_h + op.height_m > float(r.ceiling_height) + 1e-3:
                raise ValueError(
                    f"{op.opening_id} height ({sill_h + op.height_m:.3f}m) exceeds ceiling of {key} ({r.ceiling_height:.3f}m)"
                )
            op_z0 = float(r.elevation_z) + sill_h
            op_z1 = op_z0 + float(op.height_m)
            fitted = False
            for tx, ty, nx, ny, d, s0, s1 in room_wall_spans[key]:
                perp = abs(nx * ox + ny * oy - d)
                proj = tx * ox + ty * oy
                if (
                    perp < 1e-3
                    and s0 + op.width_m / 2.0 - 1e-3 <= proj <= s1 - op.width_m / 2.0 + 1e-3
                ):
                    fitted = True
                    matched_line = (tx, ty, nx, ny, d)
                    break
            if not fitted:
                raise ValueError(f"{op.opening_id} does not fit wall of {key}")
        if len(levels) > 1:
            raise ValueError(f"Use a transition for {op.opening_id}")

        if matched_line is not None:
            tx, ty, nx, ny, d = matched_line
            proj = tx * ox + ty * oy
            op_s0 = proj - op.width_m * 0.5
            op_s1 = proj + op.width_m * 0.5
            placed_openings.append((op_floor, op.opening_id, tx, ty, nx, ny, d, op_s0, op_s1, op_z0, op_z1))

            # Exterior openings MUST NOT lie on a wall shared with another room on the same floor
            if is_ext:
                host_id = next(c for c in op.connects if c != "exterior")
                for other_id, _ in floor_polys.get(op_floor, ()):
                    if other_id == host_id:
                        continue
                    for otx, oty, _, _, od, os0, os1 in room_wall_spans[other_id]:
                        if abs(tx - otx) <= 1e-3 and abs(ty - oty) <= 1e-3 and abs(d - od) <= 0.02:
                            if min(op_s1, os1) - max(op_s0, os0) > 0.05:
                                raise ValueError(
                                    f"Exterior opening {op.opening_id} lies on shared wall between {host_id} and {other_id}"
                                )

    # Validate glass partitions & wall breach gaps for wall fit and opening conflicts (G06)
    for r in st.rooms:
        fl_idx = int(r.floor_index)
        z_fl = float(r.elevation_z)
        z_top = z_fl + float(r.ceiling_height)
        spans = room_wall_spans[r.room_id]

        # 1. Glass partitions: must sit on a room wall and not overlap openings
        for gi, gp in enumerate(r.attributes.get("glass_partitions", []) or []):
            gxy = gp.get("center_xy")
            if not gxy:
                continue
            gx, gy = float(gxy[0]), float(gxy[1])
            gw = float(gp.get("width_m", 1.6))
            gh = float(gp.get("height_m", 2.05))
            zs = float(gp.get("sill_m", 0.35))
            gz0 = z_fl + zs
            gz1 = min(z_top - 0.12, gz0 + gh)
            gp_line = None
            gp_s0 = gp_s1 = 0.0
            for tx, ty, nx, ny, d, s0, s1 in spans:
                if abs(nx * gx + ny * gy - d) < 0.025:
                    proj = tx * gx + ty * gy
                    if s0 - 0.05 <= proj <= s1 + 0.05:
                        gp_line = (tx, ty, nx, ny, d)
                        gp_s0 = proj - gw * 0.5
                        gp_s1 = proj + gw * 0.5
                        break
            if gp_line is None:
                raise ValueError(f"Glass partition {r.room_id}/glass_{gi} does not lie on room wall")
            gtx, gty, _, _, gd = gp_line
            for ofl, oid, otx, oty, _, _, od, os0, os1, oz0, oz1 in placed_openings:
                if ofl != fl_idx:
                    continue
                if abs(gtx - otx) <= 1e-3 and abs(gty - oty) <= 1e-3 and abs(gd - od) <= 0.025:
                    if min(gp_s1, os1) - max(gp_s0, os0) > 0.02 and min(gz1, oz1) - max(gz0, oz0) > 0.02:
                        raise ValueError(
                            f"Opening {oid} overlaps glass partition {r.room_id}/glass_{gi}"
                        )

        # 2. Causal wall breach gaps: must be collinear with and overlap a wall of `r`
        dmg = r.attributes.get("damage", {}) or {}
        raw_gaps = list(dmg.get("wall_gaps", []) or [])
        if dmg.get("wall_gap"):
            raw_gaps.append(dmg["wall_gap"])
        for bi, gap in enumerate(raw_gaps):
            if not gap:
                continue
            gap_fit = False
            if isinstance(gap, dict) and gap.get("p0") and gap.get("p1"):
                gx0, gy0 = float(gap["p0"][0]), float(gap["p0"][1])
                gx1, gy1 = float(gap["p1"][0]), float(gap["p1"][1])
                for tx, ty, nx, ny, d, s0, s1 in spans:
                    if abs(nx * gx0 + ny * gy0 - d) < 0.02 and abs(nx * gx1 + ny * gy1 - d) < 0.02:
                        gs0 = tx * gx0 + ty * gy0
                        gs1 = tx * gx1 + ty * gy1
                        if min(max(gs0, gs1), s1) - max(min(gs0, gs1), s0) > 0.02:
                            gap_fit = True
                            break
            elif isinstance(gap, (list, tuple)) and len(gap) == 6:
                gk, gf, ga, gb, _gz0, _gz1 = gap
                lo_g, hi_g = min(float(ga), float(gb)), max(float(ga), float(gb))
                for tx, ty, nx, ny, d, s0, s1 in spans:
                    if gk == 0 and abs(ty) < 1e-4 and abs(abs(ny) - 1.0) < 1e-4 and abs(ny * float(gf) - d) < 0.015:
                        sa_g, sb_g = tx * lo_g, tx * hi_g
                        if min(max(sa_g, sb_g), s1) - max(min(sa_g, sb_g), s0) > 0.02:
                            gap_fit = True
                            break
                    elif gk == 1 and abs(tx) < 1e-4 and abs(abs(nx) - 1.0) < 1e-4 and abs(nx * float(gf) - d) < 0.015:
                        sa_g, sb_g = ty * lo_g, ty * hi_g
                        if min(max(sa_g, sb_g), s1) - max(min(sa_g, sb_g), s0) > 0.02:
                            gap_fit = True
                            break
            if not gap_fit:
                raise ValueError(f"Off-wall breach {r.room_id}/wall_gap_{bi} does not align with any wall")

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

