"""Pure-Python 2D polygon placement, door-sweep clearance, and exterior-wall normal utilities."""

from __future__ import annotations

import math
from typing import Sequence

from sillage.specs.structure import contains, edges
from sillage.specs.world_spec import OpeningSpec, RoomSpec
from sillage.worldgen.compiler.geometry import outline


Point2D = tuple[float, float]


def _dist_point_to_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def rect_corners_world(
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    yaw_rad: float = 0.0,
) -> list[Point2D]:
    """Return the 4 world-space XY corners of an oriented rectangle centered at `(cx, cy)`."""
    hx, hy = sx * 0.5, sy * 0.5
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return [
        (cx + c * dx - s * dy, cy + s * dx + c * dy)
        for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
    ]


def footprint_inside_polygon(
    poly: Sequence[Point2D],
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    yaw_rad: float = 0.0,
    wall_margin_m: float = 0.04,
) -> bool:
    """Verify that the oriented footprint (center, 4 corners, 4 edge midpoints) lies cleanly inside `poly`."""
    pts = list(poly)
    if len(pts) < 3:
        return False
    corners = rect_corners_world(cx, cy, sx, sy, yaw_rad)
    sample_pts: list[Point2D] = [(cx, cy), *corners]
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        sample_pts.append(((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5))

    segs = list(edges(pts))
    for px, py in sample_pts:
        if not contains(pts, px, py):
            return False
        if wall_margin_m > 0.0:
            for (ax, ay), (bx, by) in segs:
                if _dist_point_to_segment(px, py, ax, ay, bx, by) < wall_margin_m - 1e-6:
                    return False
    return True


def door_sweep_clearance_ok(
    openings: Sequence[OpeningSpec],
    room_id: str,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    yaw_rad: float = 0.0,
    extra_margin_m: float = 0.08,
) -> bool:
    """Return False if the footprint intrudes into any hinged/interior door sweep zone for `room_id`."""
    corners = rect_corners_world(cx, cy, sx, sy, yaw_rad)
    sample_pts: list[Point2D] = [(cx, cy), *corners]
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        sample_pts.append(((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5))

    for op in openings:
        if room_id not in op.connects or "exterior" in op.connects:
            continue
        ox, oy = op.center_xy
        # Hinged leaf swings with radius ~ door width from hinge; keep a conservative circular keepout
        sweep_r = (op.width_m * 0.85 if op.door_mode != "none" else op.width_m * 0.55) + extra_margin_m
        for px, py in sample_pts:
            if math.hypot(px - ox, py - oy) < sweep_r:
                return False
    return True


def polygon_area_and_centroid(poly: Sequence[Point2D]) -> tuple[float, Point2D]:
    """Return `(abs_area, (cx, cy))` for a simple 2D polygon."""
    pts = list(poly)
    n = len(pts)
    if n < 3:
        return 0.0, (0.0, 0.0)
    signed2 = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        signed2 += cross
        cx_acc += (x0 + x1) * cross
        cy_acc += (y0 + y1) * cross
    if abs(signed2) < 1e-10:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return 0.0, (sum(xs) / n, sum(ys) / n)
    area = abs(signed2) * 0.5
    return area, (cx_acc / (3.0 * signed2), cy_acc / (3.0 * signed2))


def exterior_wall_outward_normal(
    room: RoomSpec,
    point_xy: Point2D,
    *,
    tol_m: float = 0.06,
) -> tuple[float, float] | None:
    """Compute the true outward unit normal `(nx, ny)` of the polygon edge containing `point_xy`.

    Works accurately for both rectangular and concave/L-shaped polygon rooms.
    """
    poly = outline(room)
    px, py = point_xy
    best_seg = None
    best_dist = tol_m
    for (ax, ay), (bx, by) in edges(poly):
        d = _dist_point_to_segment(px, py, ax, ay, bx, by)
        if d <= best_dist:
            best_dist = d
            best_seg = ((ax, ay), (bx, by))
    if best_seg is None:
        return None
    (ax, ay), (bx, by) = best_seg
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    # Two candidate unit normals
    n1 = (dy / length, -dx / length)
    n2 = (-dy / length, dx / length)
    mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
    eps = 0.05
    in1 = contains(poly, mx + n1[0] * eps, my + n1[1] * eps)
    in2 = contains(poly, mx + n2[0] * eps, my + n2[1] * eps)
    if in1 and not in2:
        return (round(n2[0], 6), round(n2[1], 6))
    if in2 and not in1:
        return (round(n1[0], 6), round(n1[1], 6))
    # Fallback using polygon centroid
    _, (cx, cy) = polygon_area_and_centroid(poly)
    vx, vy = mx - cx, my - cy
    chosen = n1 if (n1[0] * vx + n1[1] * vy) >= (n2[0] * vx + n2[1] * vy) else n2
    return (round(chosen[0], 6), round(chosen[1], 6))


def normal_to_cardinal(nx: float, ny: float) -> str:
    """Convert an outward normal vector to closest cardinal side ('N'|'S'|'E'|'W')."""
    if abs(nx) >= abs(ny):
        return "E" if nx >= 0.0 else "W"
    return "N" if ny >= 0.0 else "S"


def normal_to_sun_azimuth_deg(nx: float, ny: float) -> float:
    """Return sun azimuth (deg) shining inward through a window with outward normal `(nx, ny)`.

    Matches `LightingDisturbanceController` where light travels FROM `azimuth` toward `azimuth + pi`.
    """
    return round(math.degrees(math.atan2(ny, nx)), 2)
