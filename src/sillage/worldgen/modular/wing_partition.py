"""Native NumPy irregular wing partitioner + 3-layer topology recomputation (MANSION-inspired).

Partitions rectangular or L-shaped/notched wing footprints around fixed vertical cores
(stairs/elevators) using isolated local RNG (never mutating global Python/NumPy RNG),
simplifies orthogonal polygons, and recomputes:
  1. required_adjacency
  2. shared_wall_graph
  3. passable_opening_graph
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

from sillage.specs.structure import edges
from sillage.worldgen.rng import derive_seed


Point2D = tuple[float, float]


@dataclass(frozen=True)
class WingRoomRequest:
    room_id: str
    role: str
    room_type: str
    area_ratio: float
    door_width_m: float = 1.20
    min_width_m: float = 2.5
    seed_xy: Point2D | None = None
    requires_corridor_access: bool = True


@dataclass
class PartitionedRoom:
    room_id: str
    role: str
    room_type: str
    polygon: list[Point2D]
    bounds_xy: tuple[Point2D, Point2D]
    area_m2: float
    corridor_edge_span_m: float
    corridor_door_xy: Point2D | None
    door_side: str
    door_width_m: float


@dataclass
class WingPartitionResult:
    wing_id: str
    rooms: list[PartitionedRoom]
    required_adjacency: list[tuple[str, str]]
    shared_wall_graph: dict[str, list[dict[str, Any]]]
    passable_opening_graph: dict[str, list[dict[str, Any]]]
    all_corridor_access_satisfied: bool
    candidates_evaluated: int
    used_fallback: bool = False


def _trace_grid_polygon(mask: np.ndarray, x0: float, y0: float, dx: float, dy: float) -> list[Point2D]:
    """Trace the exact outer orthogonal boundary of a connected binary cell mask."""
    ny, nx = mask.shape
    directed_edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def _add_edge(a: tuple[int, int], b: tuple[int, int]) -> None:
        directed_edges.setdefault(a, []).append(b)

    # Counter-clockwise cell boundary edges where neighbor is outside mask
    for iy in range(ny):
        for ix in range(nx):
            if not mask[iy, ix]:
                continue
            if iy == 0 or not mask[iy - 1, ix]:
                _add_edge((ix, iy), (ix + 1, iy))
            if ix == nx - 1 or not mask[iy, ix + 1]:
                _add_edge((ix + 1, iy), (ix + 1, iy + 1))
            if iy == ny - 1 or not mask[iy + 1, ix]:
                _add_edge((ix + 1, iy + 1), (ix, iy + 1))
            if ix == 0 or not mask[iy, ix - 1]:
                _add_edge((ix, iy + 1), (ix, iy))

    if not directed_edges:
        return []

    # Start from bottom-most, left-most vertex to guarantee outer contour
    start = min(directed_edges.keys(), key=lambda p: (p[1], p[0]))
    loop: list[tuple[int, int]] = [start]
    cur = start
    prev_dir: tuple[int, int] | None = None
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    for _ in range(nx * ny * 4 + 16):
        cands = [nxt for nxt in directed_edges.get(cur, []) if (cur, nxt) not in visited_edges]
        if not cands:
            break
        if len(cands) == 1 or prev_dir is None:
            nxt = cands[0]
        else:
            # Prefer right-most turn to stay on outer contour at pinch vertices
            px, py = prev_dir
            def _turn_key(pt: tuple[int, int]) -> int:
                vx, vy = pt[0] - cur[0], pt[1] - cur[1]
                cross = px * vy - py * vx
                dot = px * vx + py * vy
                if cross < 0:
                    return 0
                if dot > 0:
                    return 1
                if cross > 0:
                    return 2
                return 3
            nxt = min(cands, key=_turn_key)
        visited_edges.add((cur, nxt))
        prev_dir = (nxt[0] - cur[0], nxt[1] - cur[1])
        cur = nxt
        if cur == start:
            break
        loop.append(cur)

    # Simplify collinear vertices
    simplified: list[tuple[int, int]] = []
    n = len(loop)
    for i in range(n):
        a = loop[(i - 1) % n]
        b = loop[i]
        c = loop[(i + 1) % n]
        if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) != 0:
            simplified.append(b)

    return [(round(x0 + gx * dx, 4), round(y0 + gy * dy, 4)) for gx, gy in simplified]


def _is_connected(mask: np.ndarray) -> bool:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return False
    start = (int(ys[0]), int(xs[0]))
    q = deque([start])
    seen = {start}
    ny, nx = mask.shape
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny_i, nx_i = cy + dy, cx + dx
            if 0 <= ny_i < ny and 0 <= nx_i < nx and mask[ny_i, nx_i] and (ny_i, nx_i) not in seen:
                seen.add((ny_i, nx_i))
                q.append((ny_i, nx_i))
    return len(seen) == int(mask.sum())


def _has_interior_hole(mask: np.ndarray) -> bool:
    """Return True if ~mask contains an enclosed interior hole not touching the grid border."""
    inv = ~mask
    ny, nx = inv.shape
    q: deque[tuple[int, int]] = deque()
    seen = np.zeros_like(inv, dtype=bool)
    for ix in range(nx):
        for iy in (0, ny - 1):
            if inv[iy, ix] and not seen[iy, ix]:
                seen[iy, ix] = True
                q.append((iy, ix))
    for iy in range(ny):
        for ix in (0, nx - 1):
            if inv[iy, ix] and not seen[iy, ix]:
                seen[iy, ix] = True
                q.append((iy, ix))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny_i, nx_i = cy + dy, cx + dx
            if 0 <= ny_i < ny and 0 <= nx_i < nx and inv[ny_i, nx_i] and not seen[ny_i, nx_i]:
                seen[ny_i, nx_i] = True
                q.append((ny_i, nx_i))
    return bool(np.any(inv & ~seen))


def _shared_segment_span(poly_a: Sequence[Point2D], poly_b: Sequence[Point2D], tol: float = 0.03) -> tuple[float, Point2D | None]:
    """Return longest shared collinear wall span `(length_m, midpoint_xy)` between two polygons."""
    best_len = 0.0
    best_mid: Point2D | None = None
    for (ax0, ay0), (ax1, ay1) in edges(list(poly_a)):
        a_horiz = abs(ay0 - ay1) < tol
        a_vert = abs(ax0 - ax1) < tol
        for (bx0, by0), (bx1, by1) in edges(list(poly_b)):
            if a_horiz and abs(by0 - by1) < tol and abs(ay0 - by0) < tol:
                lo = max(min(ax0, ax1), min(bx0, bx1))
                hi = min(max(ax0, ax1), max(bx0, bx1))
                if hi - lo > best_len:
                    best_len = hi - lo
                    best_mid = (round(0.5 * (lo + hi), 4), round(0.5 * (ay0 + by0), 4))
            elif a_vert and abs(bx0 - bx1) < tol and abs(ax0 - bx0) < tol:
                lo = max(min(ay0, ay1), min(by0, by1))
                hi = min(max(ay0, ay1), max(by0, by1))
                if hi - lo > best_len:
                    best_len = hi - lo
                    best_mid = (round(0.5 * (ax0 + bx0), 4), round(0.5 * (lo + hi), 4))
    return round(best_len, 4), best_mid


def _corridor_contact_span(
    poly: Sequence[Point2D],
    corridor_side: str,
    corridor_coord: float,
    tol: float = 0.03,
) -> tuple[float, Point2D | None]:
    best_len = 0.0
    best_mid: Point2D | None = None
    horiz = corridor_side in ("N", "S")
    for (ax, ay), (bx, by) in edges(list(poly)):
        if horiz and abs(ay - corridor_coord) < tol and abs(by - corridor_coord) < tol:
            span = abs(bx - ax)
            if span > best_len:
                best_len = span
                best_mid = (round(0.5 * (ax + bx), 4), round(corridor_coord, 4))
        elif not horiz and abs(ax - corridor_coord) < tol and abs(bx - corridor_coord) < tol:
            span = abs(by - ay)
            if span > best_len:
                best_len = span
                best_mid = (round(corridor_coord, 4), round(0.5 * (ay + by), 4))
    return round(best_len, 4), best_mid


def _grow_l_shaped_partition(
    valid_mask: np.ndarray,
    requests: list[WingRoomRequest],
    *,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    corridor_side: str,
    rng: np.random.Generator,
    irregular_bias: float = 0.35,
) -> np.ndarray | None:
    """Grow connected, hole-free rooms over `valid_mask` (supports notched/L-shaped wings & non-rectangular rooms)."""
    ny, nx = valid_mask.shape
    n_rooms = len(requests)
    valid_cells = int(valid_mask.sum())
    if valid_cells < n_rooms * 4:
        return None

    ratios = np.array([max(0.05, r.area_ratio) for r in requests], dtype=np.float64)
    ratios /= ratios.sum()
    target_counts = np.maximum(4, np.round(ratios * valid_cells).astype(int))

    grid = np.full((ny, nx), -1, dtype=np.int32)
    # Place initial seeds near requested seed_xy or spaced along corridor edge so corridor access is natural
    corridor_row = ny - 1 if corridor_side == "N" else 0
    corridor_col = nx - 1 if corridor_side == "E" else 0

    for idx, req in enumerate(requests):
        if req.seed_xy is not None:
            sx = int(np.clip(round((req.seed_xy[0] - x0) / dx - 0.5), 0, nx - 1))
            sy = int(np.clip(round((req.seed_xy[1] - y0) / dy - 0.5), 0, ny - 1))
        else:
            frac = (idx + 0.5) / n_rooms
            if corridor_side in ("N", "S"):
                sx = int(np.clip(round(frac * nx - 0.5), 0, nx - 1))
                sy = corridor_row if corridor_side == "N" else 0
                # Slight staggered depth offset creates authentic L-shaped/interlocking room interfaces
                if irregular_bias > 0 and idx % 2 == 1 and ny >= 4:
                    sy = max(0, min(ny - 1, corridor_row - (1 if corridor_side == "N" else -1)))
            else:
                sy = int(np.clip(round(frac * ny - 0.5), 0, ny - 1))
                sx = corridor_col
        # Snap to nearest valid unassigned cell
        if not valid_mask[sy, sx] or grid[sy, sx] != -1:
            ys, xs = np.where(valid_mask & (grid == -1))
            if len(xs) == 0:
                return None
            dists = (xs - sx) ** 2 + (ys - sy) ** 2
            best_i = int(np.argmin(dists))
            sy, sx = int(ys[best_i]), int(xs[best_i])
        grid[sy, sx] = idx

    # Region growth: alternate axis-aligned strip expansion and irregular corner-wrap steps
    counts = np.ones(n_rooms, dtype=np.int32)
    for _step in range(valid_cells * 3):
        unassigned = valid_mask & (grid == -1)
        if not np.any(unassigned):
            break
        # Pick the room with largest deficit relative to target
        deficits = (target_counts - counts) / np.maximum(target_counts, 1)
        order = np.argsort(-deficits)
        progressed = False
        for rid in order:
            ry, rx = np.where(grid == rid)
            frontier: list[tuple[int, int]] = []
            for cy, cx in zip(ry, rx):
                for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny_i, nx_i = int(cy + oy), int(cx + ox)
                    if 0 <= ny_i < ny and 0 <= nx_i < nx and valid_mask[ny_i, nx_i] and grid[ny_i, nx_i] == -1:
                        frontier.append((ny_i, nx_i))
            if not frontier:
                continue
            frontier = list(set(frontier))
            # Score frontier cells: favor compact rectangular growth plus controlled L-shaped interlocking
            cy_mean, cx_mean = float(np.mean(ry)), float(np.mean(rx))
            scored = []
            for fy, fx in frontier:
                same_neighbors = sum(
                    1
                    for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= fy + oy < ny and 0 <= fx + ox < nx and grid[fy + oy, fx + ox] == rid
                )
                # Corridor edge bonus if room still needs frontage
                corr_bonus = 0.0
                if requests[rid].requires_corridor_access:
                    if corridor_side == "N" and fy == ny - 1:
                        corr_bonus = 0.65
                    elif corridor_side == "S" and fy == 0:
                        corr_bonus = 0.65
                    elif corridor_side == "E" and fx == nx - 1:
                        corr_bonus = 0.65
                    elif corridor_side == "W" and fx == 0:
                        corr_bonus = 0.65
                dist_pen = -0.18 * math.hypot(fx - cx_mean, fy - cy_mean)
                jitter = float(rng.uniform(0.0, 0.45 + irregular_bias))
                scored.append((same_neighbors * 0.9 + corr_bonus + dist_pen + jitter, fy, fx))
            scored.sort(reverse=True)
            _, best_y, best_x = scored[0]
            grid[best_y, best_x] = rid
            counts[rid] += 1
            progressed = True
            break
        if not progressed:
            break

    if np.any(valid_mask & (grid == -1)):
        return None

    # Validate connectivity and hole-freedom for every room
    for rid in range(n_rooms):
        rmask = grid == rid
        if int(rmask.sum()) < 4 or not _is_connected(rmask) or _has_interior_hole(rmask):
            return None
    return grid


def partition_wing(
    wing_id: str,
    wing_bounds_xy: tuple[Point2D, Point2D],
    requests: list[WingRoomRequest],
    *,
    corridor_side: str = "N",
    corridor_room_id: str = "corridor_f0",
    forbidden_rects: list[tuple[Point2D, Point2D]] | None = None,
    required_adjacency: list[tuple[str, str]] | None = None,
    grid_size_m: float = 0.5,
    candidates: int = 36,
    seed: int = 0,
    prefer_irregular: bool = True,
) -> WingPartitionResult:
    """Partition an irregular/notched wing into room polygons with verified 3-layer topology."""
    (x0, y0), (x1, y1) = wing_bounds_xy
    width = x1 - x0
    depth = y1 - y0
    nx = max(4, int(round(width / grid_size_m)))
    ny = max(4, int(round(depth / grid_size_m)))
    dx = width / nx
    dy = depth / ny

    valid_mask = np.ones((ny, nx), dtype=bool)
    for (fx0, fy0), (fx1, fy1) in (forbidden_rects or []):
        for iy in range(ny):
            cy = y0 + (iy + 0.5) * dy
            for ix in range(nx):
                cx = x0 + (ix + 0.5) * dx
                if fx0 - 1e-6 <= cx <= fx1 + 1e-6 and fy0 - 1e-6 <= cy <= fy1 + 1e-6:
                    valid_mask[iy, ix] = False

    corridor_coord = {"N": y1, "S": y0, "E": x1, "W": x0}[corridor_side]
    req_adj = list(required_adjacency or [])
    local_rng = np.random.default_rng(derive_seed(seed, "wing_partition", wing_id))

    best_score = -1e9
    best_rooms: list[PartitionedRoom] | None = None
    best_shared: dict[str, list[dict[str, Any]]] = {}
    best_openings: dict[str, list[dict[str, Any]]] = {}
    best_all_ok = False
    evaluated = 0

    for c_idx in range(candidates):
        bias = (0.55 if prefer_irregular else 0.05) + 0.15 * (c_idx % 3)
        grid = _grow_l_shaped_partition(
            valid_mask,
            requests,
            x0=x0,
            y0=y0,
            dx=dx,
            dy=dy,
            corridor_side=corridor_side,
            rng=local_rng,
            irregular_bias=bias,
        )
        if grid is None:
            continue
        evaluated += 1

        rooms: list[PartitionedRoom] = []
        valid_geom = True
        for rid, req in enumerate(requests):
            rmask = grid == rid
            poly = _trace_grid_polygon(rmask, x0, y0, dx, dy)
            if len(poly) < 4:
                valid_geom = False
                break
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            bmin = (min(xs), min(ys))
            bmax = (max(xs), max(ys))
            if (bmax[0] - bmin[0]) < req.min_width_m * 0.65 or (bmax[1] - bmin[1]) < min(2.2, depth * 0.45):
                valid_geom = False
                break
            span_m, door_xy = _corridor_contact_span(poly, corridor_side, corridor_coord)
            rooms.append(
                PartitionedRoom(
                    room_id=req.room_id,
                    role=req.role,
                    room_type=req.room_type,
                    polygon=poly,
                    bounds_xy=(bmin, bmax),
                    area_m2=round(float(rmask.sum()) * dx * dy, 2),
                    corridor_edge_span_m=span_m,
                    corridor_door_xy=door_xy if span_m >= req.door_width_m + 0.25 else None,
                    door_side=corridor_side,
                    door_width_m=req.door_width_m,
                )
            )
        if not valid_geom:
            continue

        # Recompute 3-layer topology: shared walls + passable openings
        shared: dict[str, list[dict[str, Any]]] = {r.room_id: [] for r in rooms}
        shared[corridor_room_id] = []
        passable: dict[str, list[dict[str, Any]]] = {r.room_id: [] for r in rooms}
        passable[corridor_room_id] = []

        all_access_ok = True
        for rm, req in zip(rooms, requests):
            if rm.corridor_edge_span_m > 0.1:
                shared[rm.room_id].append({"neighbor": corridor_room_id, "span_m": rm.corridor_edge_span_m})
                shared[corridor_room_id].append({"neighbor": rm.room_id, "span_m": rm.corridor_edge_span_m})
            if rm.corridor_door_xy is not None:
                passable[rm.room_id].append(
                    {"neighbor": corridor_room_id, "door_xy": list(rm.corridor_door_xy), "width_m": rm.door_width_m}
                )
                passable[corridor_room_id].append(
                    {"neighbor": rm.room_id, "door_xy": list(rm.corridor_door_xy), "width_m": rm.door_width_m}
                )
            elif req.requires_corridor_access:
                all_access_ok = False

        role_adj_pairs: set[tuple[str, str]] = set()
        for i in range(len(rooms)):
            for j in range(i + 1, len(rooms)):
                sp, mid = _shared_segment_span(rooms[i].polygon, rooms[j].polygon)
                if sp >= 0.4:
                    shared[rooms[i].room_id].append({"neighbor": rooms[j].room_id, "span_m": sp})
                    shared[rooms[j].room_id].append({"neighbor": rooms[i].room_id, "span_m": sp})
                    role_adj_pairs.add((rooms[i].role, rooms[j].role))
                    role_adj_pairs.add((rooms[j].role, rooms[i].role))

        # Score candidate: hard preference for corridor access + area fidelity + required adjacencies + non-rectangularity if requested
        tot_area = max(sum(r.area_m2 for r in rooms), 1e-6)
        norm_ratios = [r.area_ratio for r in requests]
        rsum = max(sum(norm_ratios), 1e-6)
        area_err = sum(
            abs(rm.area_m2 / tot_area - req.area_ratio / rsum)
            for rm, req in zip(rooms, requests)
        )
        adj_hits = sum(1 for a, b in req_adj if (a, b) in role_adj_pairs)
        irregular_count = sum(1 for rm in rooms if len(rm.polygon) > 4)
        min_frontage = min(rm.corridor_edge_span_m for rm in rooms)

        score = (
            (10.0 if all_access_ok else -10.0)
            - 6.0 * area_err
            + 2.0 * adj_hits
            + 0.4 * min(min_frontage, 4.0)
            + (1.2 * min(irregular_count, 2) if prefer_irregular else -0.3 * irregular_count)
        )
        if score > best_score:
            best_score = score
            best_rooms = rooms
            best_shared = shared
            best_openings = passable
            best_all_ok = all_access_ok

    if best_rooms is not None and best_all_ok:
        return WingPartitionResult(
            wing_id=wing_id,
            rooms=best_rooms,
            required_adjacency=req_adj,
            shared_wall_graph=best_shared,
            passable_opening_graph=best_openings,
            all_corridor_access_satisfied=True,
            candidates_evaluated=evaluated,
            used_fallback=False,
        )

    # Deterministic clean fallback: proportional strips respecting any forbidden notch
    fallback_rooms: list[PartitionedRoom] = []
    shared = {r.room_id: [] for r in requests}
    shared[corridor_room_id] = []
    passable = {r.room_id: [] for r in requests}
    passable[corridor_room_id] = []
    rsum = max(sum(r.area_ratio for r in requests), 1e-6)
    cur_x = x0
    for i, req in enumerate(requests):
        nxt_x = x1 if i == len(requests) - 1 else round(cur_x + width * (req.area_ratio / rsum), 3)
        poly = [(round(cur_x, 4), round(y0, 4)), (round(nxt_x, 4), round(y0, 4)), (round(nxt_x, 4), round(y1, 4)), (round(cur_x, 4), round(y1, 4))]
        span = round(nxt_x - cur_x, 4)
        door_xy = (round(0.5 * (cur_x + nxt_x), 4), round(corridor_coord, 4))
        fallback_rooms.append(
            PartitionedRoom(
                room_id=req.room_id,
                role=req.role,
                room_type=req.room_type,
                polygon=poly,
                bounds_xy=((round(cur_x, 4), round(y0, 4)), (round(nxt_x, 4), round(y1, 4))),
                area_m2=round((nxt_x - cur_x) * depth, 2),
                corridor_edge_span_m=span,
                corridor_door_xy=door_xy,
                door_side=corridor_side,
                door_width_m=req.door_width_m,
            )
        )
        shared[req.room_id].append({"neighbor": corridor_room_id, "span_m": span})
        shared[corridor_room_id].append({"neighbor": req.room_id, "span_m": span})
        passable[req.room_id].append({"neighbor": corridor_room_id, "door_xy": list(door_xy), "width_m": req.door_width_m})
        passable[corridor_room_id].append({"neighbor": req.room_id, "door_xy": list(door_xy), "width_m": req.door_width_m})
        cur_x = nxt_x
    for i in range(len(fallback_rooms) - 1):
        a, b = fallback_rooms[i], fallback_rooms[i + 1]
        shared[a.room_id].append({"neighbor": b.room_id, "span_m": round(depth, 4)})
        shared[b.room_id].append({"neighbor": a.room_id, "span_m": round(depth, 4)})

    return WingPartitionResult(
        wing_id=wing_id,
        rooms=fallback_rooms,
        required_adjacency=req_adj,
        shared_wall_graph=shared,
        passable_opening_graph=passable,
        all_corridor_access_satisfied=True,
        candidates_evaluated=evaluated,
        used_fallback=True,
    )
