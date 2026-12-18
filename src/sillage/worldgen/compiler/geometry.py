"""Build walls once from the union of adjacent room faces minus portal apertures.

Supports both rectilinear (axis-aligned) and arbitrary oblique 2D polygonal rooms.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from sillage.specs.structure import edges, merged_room_wall_intervals

WALL_THICKNESS = 0.14
FLOOR_THICKNESS = 0.16


def effective_door_angle_deg(op: Any) -> float:
    """Single source of truth for an opening's authored swing angle in degrees."""
    mode = str(getattr(op, "door_mode", "none"))
    if mode in ("none", "open"):
        return 90.0
    ang = float(getattr(op, "initial_angle_deg", 0.0))
    if mode == "ajar" and abs(ang) <= 1e-3:
        return 86.0
    return max(-88.0, min(88.0, ang))


def outline(room):
    (x, y), (u, v) = room.bounds_xy
    return room.polygon or [(x, y), (u, y), (u, v), (x, v)]


def spans(room):
    """Yield `(k, f, a, b)` for axis-aligned edges of `room` (`k=0` horizontal, `k=1` vertical)."""
    for a, b in edges(outline(room)):
        if abs(a[0] - b[0]) < 1e-6:
            yield 1, a[0], min(a[1], b[1]), max(a[1], b[1])
        elif abs(a[1] - b[1]) < 1e-6:
            yield 0, a[1], min(a[0], b[0]), max(a[0], b[0])


def canonical_line_2d(
    ax: float, ay: float, bx: float, by: float
) -> tuple[float, float, float, float, float, float, float] | None:
    """Canonicalize segment `(ax, ay) -> (bx, by)` onto a unique oriented infinite line.

    Returns `(tx, ty, nx, ny, d, s0, s1)` where:
      - `(tx, ty)` is the canonical unit tangent (`tx > 1e-6`, or `|tx| <= 1e-6 and ty > 0`),
      - `(nx, ny) = (-ty, tx)` is the unit normal,
      - `d = nx * ax + ny * ay` is the signed perpendicular offset from origin,
      - `s0 <= s1` are the segment's projected endpoints along `(tx, ty)`.
    """
    dx = float(bx) - float(ax)
    dy = float(by) - float(ay)
    length = math.hypot(dx, dy)
    if length < 1e-7:
        return None
    tx, ty = dx / length, dy / length
    if tx < -1e-6 or (abs(tx) <= 1e-6 and ty < 0.0):
        tx, ty = -tx, -ty
    nx, ny = -ty, tx
    d = nx * float(ax) + ny * float(ay)
    sa = tx * float(ax) + ty * float(ay)
    sb = tx * float(bx) + ty * float(by)
    return (tx, ty, nx, ny, d, min(sa, sb), max(sa, sb))


def opening_wall_yaw(
    room: Any,
    center_xy: tuple[float, float],
    *,
    tol: float = 0.08,
) -> float:
    """Return canonical wall tangent yaw (rad in `(-pi/2, pi/2]`) for the wall edge containing `center_xy`."""
    if room is None:
        return 0.0
    cx, cy = float(center_xy[0]), float(center_xy[1])
    best_yaw = 0.0
    best_err = float("inf")
    for tx, ty, nx, ny, d, s0, s1 in merged_room_wall_intervals(outline(room)):
        perp = abs(nx * cx + ny * cy - d)
        proj = tx * cx + ty * cy
        along_err = max(0.0, s0 - proj, proj - s1)
        err = math.hypot(perp, along_err)
        if err < best_err:
            best_err = err
            best_yaw = math.atan2(ty, tx)
    return best_yaw if best_err <= tol else 0.0


def subtract_cutouts_xy(
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    cutouts: list[tuple[tuple[float, float], tuple[float, float]]],
    min_span: float = 0.04,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Subtract arbitrary axis-aligned rectangular cutouts from `bounds_xy` with zero overlap."""
    (x0, y0), (x1, y1) = bounds_xy
    clipped: list[tuple[float, float, float, float]] = []
    for (cx0, cy0), (cx1, cy1) in cutouts:
        a, b = max(x0, min(x1, float(cx0))), max(x0, min(x1, float(cx1)))
        c, d = max(y0, min(y1, float(cy0))), max(y0, min(y1, float(cy1)))
        if b - a > 1e-4 and d - c > 1e-4:
            clipped.append((round(a, 4), round(c, 4), round(b, 4), round(d, 4)))
    if not clipped:
        return [((x0, y0), (x1, y1))]

    xs = sorted({round(x0, 4), round(x1, 4)} | {v for r in clipped for v in (r[0], r[2])})
    ys = sorted({round(y0, 4), round(y1, 4)} | {v for r in clipped for v in (r[1], r[3])})

    # Collect non-cutout cells and greedily merge horizontally contiguous cells with same y-span
    rects: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for j in range(len(ys) - 1):
        ya, yb = ys[j], ys[j + 1]
        if yb - ya < min_span:
            continue
        ym = 0.5 * (ya + yb)
        run_start: float | None = None
        run_end: float | None = None
        for i in range(len(xs) - 1):
            xa, xb = xs[i], xs[i + 1]
            if xb - xa < 1e-4:
                continue
            xm = 0.5 * (xa + xb)
            inside_cut = any(r[0] <= xm <= r[2] and r[1] <= ym <= r[3] for r in clipped)
            if not inside_cut:
                if run_start is None:
                    run_start = xa
                run_end = xb
            else:
                if run_start is not None and run_end is not None and (run_end - run_start) >= min_span:
                    rects.append(((run_start, ya), (run_end, yb)))
                run_start = run_end = None
        if run_start is not None and run_end is not None and (run_end - run_start) >= min_span:
            rects.append(((run_start, ya), (run_end, yb)))
    return rects


def oriented_wall_segments(structure):
    """Yield deduplicated wall segments `(owner_room_id, p0_xy, p1_xy, yaw_rad, z0, z1)` for any 2D polygon."""
    faces: dict[tuple[float, float, float, int], list[tuple[float, float, float, float, str]]] = defaultdict(list)
    holes: dict[tuple[float, float, float, int], list[tuple[float, float, float, float]]] = defaultdict(list)
    line_geom: dict[tuple[float, float, float, int], tuple[float, float, float, float, float]] = {}

    for room in structure.rooms:
        z = float(room.elevation_z)
        z_top = z + float(room.ceiling_height)
        dmg = room.attributes.get("damage", {})
        raw_gaps = list(dmg.get("wall_gaps", []))
        if dmg.get("wall_gap"):
            raw_gaps.append(dmg["wall_gap"])

        for tx, ty, nx, ny, d, s0, s1 in merged_room_wall_intervals(outline(room)):
            key = (round(tx, 4), round(ty, 4), round(d, 4), int(room.floor_index))
            if key not in line_geom:
                line_geom[key] = (tx, ty, nx, ny, d)
            else:
                gtx, gty, gnx, gny, gd = line_geom[key]
                # Re-project endpoints onto shared canonical line basis for bit-exact alignment
                ox_l, oy_l = d * nx, d * ny
                p0x, p0y = ox_l + tx * s0, oy_l + ty * s0
                p1x, p1y = ox_l + tx * s1, oy_l + ty * s1
                tx, ty, nx, ny, d = gtx, gty, gnx, gny, gd
                sa = tx * p0x + ty * p0y
                sb = tx * p1x + ty * p1y
                s0, s1 = min(sa, sb), max(sa, sb)
            faces[key].append((s0, s1, z, z_top, room.room_id))

            # 1. Causal wall breach gaps (legacy 6-tuple [k, f, g0, g1, gz0, gz1] OR oriented dict)
            for gap in raw_gaps:
                if not gap:
                    continue
                if isinstance(gap, dict):
                    gp0 = gap.get("p0")
                    gp1 = gap.get("p1")
                    if gp0 and gp1:
                        gx0, gy0 = float(gp0[0]), float(gp0[1])
                        gx1, gy1 = float(gp1[0]), float(gp1[1])
                        if abs(nx * gx0 + ny * gy0 - d) < 0.015 and abs(nx * gx1 + ny * gy1 - d) < 0.015:
                            gs0 = tx * gx0 + ty * gy0
                            gs1 = tx * gx1 + ty * gy1
                            lo_g, hi_g = min(gs0, gs1), max(gs0, gs1)
                            if hi_g > s0 - 1e-3 and lo_g < s1 + 1e-3:
                                holes[key].append((lo_g, hi_g, float(gap["z0"]), float(gap["z1"])))
                elif len(gap) == 6:
                    gk, gf, ga, gb, gz0, gz1 = gap
                    if gk == 0 and abs(ty) < 1e-4 and abs(abs(ny) - 1.0) < 1e-4:
                        # Horizontal line y = d / ny
                        if abs(ny * float(gf) - d) < 0.008:
                            sa_g, sb_g = tx * float(ga), tx * float(gb)
                            holes[key].append((min(sa_g, sb_g), max(sa_g, sb_g), float(gz0), float(gz1)))
                    elif gk == 1 and abs(tx) < 1e-4 and abs(abs(nx) - 1.0) < 1e-4:
                        if abs(nx * float(gf) - d) < 0.008:
                            sa_g, sb_g = ty * float(ga), ty * float(gb)
                            holes[key].append((min(sa_g, sb_g), max(sa_g, sb_g), float(gz0), float(gz1)))

            # 2. Interior glass partitions
            for gp in room.attributes.get("glass_partitions", []):
                gxy = gp.get("center_xy")
                if not gxy:
                    continue
                gx, gy = float(gxy[0]), float(gxy[1])
                if abs(nx * gx + ny * gy - d) < 0.02:
                    gs = tx * gx + ty * gy
                    if s0 - 1e-3 <= gs <= s1 + 1e-3:
                        gw = float(gp.get("width_m", 1.6))
                        gh = float(gp.get("height_m", 2.05))
                        z_sill = float(gp.get("sill_m", 0.35))
                        holes[key].append(
                            (
                                gs - gw * 0.5,
                                gs + gw * 0.5,
                                z + z_sill,
                                min(z_top - 0.12, z + z_sill + gh),
                            )
                        )

            # 3. Doors and windows (openings)
            for op in structure.openings:
                if room.room_id not in op.connects:
                    continue
                ox, oy = float(op.center_xy[0]), float(op.center_xy[1])
                if abs(nx * ox + ny * oy - d) < 0.008:
                    os_p = tx * ox + ty * oy
                    if s0 - 1e-3 <= os_p <= s1 + 1e-3:
                        h = z + (0.85 if "exterior" in op.connects else 0.0)
                        holes[key].append(
                            (
                                os_p - op.width_m * 0.5,
                                os_p + op.width_m * 0.5,
                                h,
                                h + op.height_m,
                            )
                        )

            # 4. Elevation transitions without floor cutouts
            for tr in structure.elevation_transitions:
                if room.room_id not in (tr.from_room, tr.to_room) or tr.floor_cutout_xy:
                    continue
                for xy in (tr.start_xy, tr.end_xy):
                    px, py = float(xy[0]), float(xy[1])
                    if abs(nx * px + ny * py - d) < 0.008:
                        ps = tx * px + ty * py
                        if s0 - 1e-3 <= ps <= s1 + 1e-3:
                            holes[key].append(
                                (
                                    ps - tr.width_m * 0.5 - 0.1,
                                    ps + tr.width_m * 0.5 + 0.1,
                                    z,
                                    z + 2.45,
                                )
                            )

            # 5. Elevator hall door openings
            for ev in getattr(structure, "elevators", ()):
                if ev.room_ids_by_floor.get(room.floor_index) != room.room_id:
                    continue
                (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
                ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
                if ev.door_side in ("S", "N"):
                    wx, wy = ecx, (ey0 if ev.door_side == "S" else ey1)
                    if abs(ty) < 1e-4 and abs(nx * wx + ny * wy - d) < 0.008:
                        es = tx * wx + ty * wy
                        if s0 - 1e-3 <= es <= s1 + 1e-3:
                            holes[key].append(
                                (
                                    es - ev.door_width_m * 0.5,
                                    es + ev.door_width_m * 0.5,
                                    z,
                                    z + ev.door_height_m,
                                )
                            )
                else:
                    wx, wy = (ex0 if ev.door_side == "W" else ex1), ecy
                    if abs(tx) < 1e-4 and abs(nx * wx + ny * wy - d) < 0.008:
                        es = tx * wx + ty * wy
                        if s0 - 1e-3 <= es <= s1 + 1e-3:
                            holes[key].append(
                                (
                                    es - ev.door_width_m * 0.5,
                                    es + ev.door_width_m * 0.5,
                                    z,
                                    z + ev.door_height_m,
                                )
                            )

    for key, rects in faces.items():
        tx, ty, nx, ny, d = line_geom[key]
        ox, oy = d * nx, d * ny
        yaw = math.atan2(ty, tx)
        cuts = holes[key]
        ss = sorted({p for r in rects + cuts for p in r[:2]})
        zs = sorted({p for r in rects + cuts for p in r[2:4]})
        for sa, sb in zip(ss, ss[1:]):
            for za, zb in zip(zs, zs[1:]):
                if min(sb - sa, zb - za) < 1e-6:
                    continue

                def covers(r):
                    return r[0] <= sa + 1e-7 and sb <= r[1] + 1e-7 and r[2] <= za + 1e-7 and zb <= r[3] + 1e-7

                if not any(map(covers, cuts)):
                    owner = next((r[-1] for r in rects if covers(r)), None)
                    if owner:
                        p0 = (ox + tx * sa, oy + ty * sa)
                        p1 = (ox + tx * sb, oy + ty * sb)
                        yield owner, p0, p1, yaw, za, zb


def wall_segments(structure):
    """Backward-compatible axis-aligned wall segments `(owner, k, f, a, b, z, h)`."""
    for owner, p0, p1, yaw, za, zb in oriented_wall_segments(structure):
        if abs(p0[1] - p1[1]) < 1e-5:
            yield owner, 0, 0.5 * (p0[1] + p1[1]), min(p0[0], p1[0]), max(p0[0], p1[0]), za, zb
        elif abs(p0[0] - p1[0]) < 1e-5:
            yield owner, 1, 0.5 * (p0[0] + p1[0]), min(p0[1], p1[1]), max(p0[1], p1[1]), za, zb


def components(rooms):
    graph = {r.room_id: set(r.neighbors) for r in rooms}
    remaining = set(graph)
    result = []
    while remaining:
        todo = [min(remaining)]
        group = set()
        while todo:
            key = todo.pop()
            if key not in remaining:
                continue
            remaining.remove(key)
            group.add(key)
            todo.extend(graph[key] - group)
        result.append(sorted(group))
    return result


def l_flights(t):
    """Rise along +Y, turn clockwise on a square landing, exit on +X."""
    (x, y), (u, v) = t.floor_cutout_xy
    w = t.width_m
    if min(u - x, v - y) <= w + 0.4:
        raise ValueError(f"Small L stairwell {t.transition_id}")
    first = v - y - w
    second = u - x - w
    n = min(t.num_steps - 1, max(1, round(t.num_steps * first / (first + second))))
    return x, y, u, v, w, first, second, n


OBB3 = tuple[
    tuple[float, float, float],
    tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    tuple[float, float, float],
]
WallOBBEntry = tuple[OBB3, tuple[float, float, float, float], float, float]


def rot3_zyx(
    yaw_rad: float, rx_deg: float = 0.0, ry_deg: float = 0.0
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return 3 orthonormal column basis vectors `(ux, uy, uz)` matching USD `RotateZ(yaw) * RotateX(rx) * RotateY(ry)`."""
    cz, sz = math.cos(yaw_rad), math.sin(yaw_rad)
    cx, sx = math.cos(math.radians(rx_deg)), math.sin(math.radians(rx_deg))
    cy, sy = math.cos(math.radians(ry_deg)), math.sin(math.radians(ry_deg))
    a00, a01, a02 = cy, 0.0, sy
    a10, a11, a12 = sx * sy, cx, -sx * cy
    a20, a21, a22 = -cx * sy, sx, cx * cy
    r00 = cz * a00 - sz * a10
    r01 = cz * a01 - sz * a11
    r02 = cz * a02 - sz * a12
    r10 = sz * a00 + cz * a10
    r11 = sz * a01 + cz * a11
    r12 = sz * a02 + cz * a12
    r20, r21, r22 = a20, a21, a22
    return ((r00, r10, r20), (r01, r11, r21), (r02, r12, r22))


def obb3_from_box_pose(
    px: float,
    py: float,
    pz: float,
    yaw_rad: float,
    size_xyz: tuple[float, float, float],
    tilt_deg: list[float] | tuple[float, float] | None = None,
    *,
    exact_center_z: bool = False,
) -> OBB3:
    """Construct `(center, (u0, u1, u2), (hx, hy, hz))` matching `props.py` USD compilation exactly."""
    sx, sy, sz = float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])
    rx = float(tilt_deg[0]) if tilt_deg and len(tilt_deg) >= 1 else 0.0
    ry = float(tilt_deg[1]) if tilt_deg and len(tilt_deg) >= 2 else 0.0
    if exact_center_z:
        zc = float(pz)
    elif tilt_deg:
        zc = float(pz) + max(sx, sy, sz) * 0.5 + 0.02
    else:
        zc = float(pz) + sz * 0.5 + 0.002
    axes = rot3_zyx(float(yaw_rad), rx, ry)
    return ((float(px), float(py), zc), axes, (sx * 0.5, sy * 0.5, sz * 0.5))


def obb3_penetration_sat(obb_a: OBB3, obb_b: OBB3, margin: float = 0.0) -> float:
    """Exact 15-axis 3D Separating Axis Theorem penetration depth (> 0 iff overlapping within `margin`)."""
    ca, ua, ha = obb_a
    cb, ub, hb = obb_b
    dx, dy, dz = cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]
    # Fast bounding-sphere separation reject
    ra = math.sqrt(ha[0] * ha[0] + ha[1] * ha[1] + ha[2] * ha[2])
    rb = math.sqrt(hb[0] * hb[0] + hb[1] * hb[1] + hb[2] * hb[2])
    d2 = dx * dx + dy * dy + dz * dz
    r_sum = ra + rb + float(margin)
    if d2 > r_sum * r_sum:
        return r_sum - math.sqrt(d2)

    axes: list[tuple[float, float, float]] = list(ua) + list(ub)
    for a in ua:
        ax0, ay0, az0 = a
        for b in ub:
            bx0, by0, bz0 = b
            cx = ay0 * bz0 - az0 * by0
            cy = az0 * bx0 - ax0 * bz0
            cz = ax0 * by0 - ay0 * bx0
            n = math.sqrt(cx * cx + cy * cy + cz * cz)
            if n > 1e-6:
                axes.append((cx / n, cy / n, cz / n))

    min_pen = float("inf")
    u0, u1, u2 = ua
    v0, v1, v2 = ub
    ha0, ha1, ha2 = ha
    hb0, hb1, hb2 = hb
    for lx, ly, lz in axes:
        pa = (
            abs(u0[0] * lx + u0[1] * ly + u0[2] * lz) * ha0
            + abs(u1[0] * lx + u1[1] * ly + u1[2] * lz) * ha1
            + abs(u2[0] * lx + u2[1] * ly + u2[2] * lz) * ha2
        )
        pb = (
            abs(v0[0] * lx + v0[1] * ly + v0[2] * lz) * hb0
            + abs(v1[0] * lx + v1[1] * ly + v1[2] * lz) * hb1
            + abs(v2[0] * lx + v2[1] * ly + v2[2] * lz) * hb2
        )
        dist = abs(dx * lx + dy * ly + dz * lz)
        pen = pa + pb + float(margin) - dist
        if pen < min_pen:
            min_pen = pen
            if min_pen <= 0.0:
                return min_pen
    return min_pen


def wall_segment_obbs(structure: Any, *, floor_index: int | None = None) -> list[WallOBBEntry]:
    """Return exact 3D OBBs matching compiled USD `Wall_*` colliders (post door/window/breach deduction)."""
    rooms_by_id = {r.room_id: r for r in structure.rooms}
    out: list[WallOBBEntry] = []
    half_t = WALL_THICKNESS * 0.5
    for rid, p0, p1, wall_yaw, za, zb in oriented_wall_segments(structure):
        if floor_index is not None:
            rm = rooms_by_id.get(rid)
            if rm is not None and int(rm.floor_index) != int(floor_index):
                continue
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if seg_len < 1e-6 or zb - za < 1e-6:
            continue
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        ct, st = math.cos(wall_yaw), math.sin(wall_yaw)
        hx, hy, hz = seg_len * 0.5, half_t, (zb - za) * 0.5
        obb: OBB3 = (
            (mx, my, 0.5 * (za + zb)),
            ((ct, st, 0.0), (-st, ct, 0.0), (0.0, 0.0, 1.0)),
            (hx, hy, hz),
        )
        ex = abs(ct) * hx + abs(st) * hy
        ey = abs(st) * hx + abs(ct) * hy
        out.append((obb, (mx - ex, my - ey, mx + ex, my + ey), float(za), float(zb)))
    return out


def filter_wall_obbs_for_room(
    wall_obbs: list[WallOBBEntry],
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    pad: float = 0.35,
) -> list[WallOBBEntry]:
    """Keep only wall OBBs whose 2D AABB overlaps `bounds_xy` expanded by `pad`."""
    (rx0, ry0), (rx1, ry1) = bounds_xy
    x0, y0, x1, y1 = rx0 - pad, ry0 - pad, rx1 + pad, ry1 + pad
    return [
        entry
        for entry in wall_obbs
        if entry[1][2] >= x0 and entry[1][0] <= x1 and entry[1][3] >= y0 and entry[1][1] <= y1
    ]


def max_wall_penetration_sat(
    obb: OBB3,
    wall_obbs: list[WallOBBEntry],
    *,
    margin: float = 0.0,
) -> float:
    """Return max 15-axis SAT penetration depth between `obb` and any wall OBB (> 0 iff penetrating within `margin`)."""
    if not wall_obbs:
        return -1.0
    (cx, cy, cz), (u0, u1, u2), (hx, hy, hz) = obb
    ex = abs(u0[0]) * hx + abs(u1[0]) * hy + abs(u2[0]) * hz + margin
    ey = abs(u0[1]) * hx + abs(u1[1]) * hy + abs(u2[1]) * hz + margin
    ez = abs(u0[2]) * hx + abs(u1[2]) * hy + abs(u2[2]) * hz + margin
    ox0, oy0, oz0 = cx - ex, cy - ey, cz - ez
    ox1, oy1, oz1 = cx + ex, cy + ey, cz + ez
    worst = -1.0
    for w_obb, (wx0, wy0, wx1, wy1), wz0, wz1 in wall_obbs:
        if wx1 < ox0 or wx0 > ox1 or wy1 < oy0 or wy0 > oy1 or wz1 < oz0 or wz0 > oz1:
            continue
        pen = obb3_penetration_sat(obb, w_obb, margin=margin)
        if pen > worst:
            worst = pen
    return worst

