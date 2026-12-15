"""Example route controller, independent of WorldEnv."""

import math
from sillage.specs.world_spec import WorldSpec


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def compute_waypoint_cmd(
    pos_xy: tuple[float, float],
    yaw: float,
    waypoints: list[tuple[float, float]],
    wp_idx: int,
    max_vx: float,
) -> tuple[float, float, float, int, bool]:
    while wp_idx < len(waypoints):
        tx, ty = waypoints[wp_idx]
        dist = math.hypot(tx - pos_xy[0], ty - pos_xy[1])
        if dist < 0.45:
            wp_idx += 1
        else:
            break
    if wp_idx >= len(waypoints):
        return 0.0, 0.0, 0.0, wp_idx, True

    tx, ty = waypoints[wp_idx]
    dx, dy = tx - pos_xy[0], ty - pos_xy[1]
    dist = math.hypot(dx, dy)
    desired_yaw = math.atan2(dy, dx)
    yaw_err = wrap_angle(desired_yaw - yaw)

    wz = max(-0.9, min(0.9, 1.3 * yaw_err))
    if abs(yaw_err) > math.radians(38.0):
        vx = 0.15
    else:
        vx = min(max_vx, max(0.28, 0.7 * dist)) * math.cos(yaw_err)
    return float(vx), 0.0, float(wz), wp_idx, False


def build_default_waypoints(
    spec: WorldSpec,
) -> tuple[tuple[float, float, float], list[tuple[float, float]]]:
    """Derive a graph-guided room-to-room traversal path supporting linear, L_turn, T, and cross topologies."""
    from collections import deque

    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    rooms = spec.structure.rooms
    r0 = rooms[0]
    (x0, y0), (x1, y1) = r0.bounds_xy
    spawn = (x0 + (x1 - x0) * 0.32, (y0 + y1) * 0.50, r0.elevation_z)
    anchor = next(
        (
            a
            for a in spec.structure.anchors
            if a.anchor_id == "spawn" and a.room_id == r0.room_id
        ),
        None,
    )
    if anchor:
        spawn = anchor.xyz
    if len(rooms) == 1:
        return spawn, [(x0 + (x1 - x0) * 0.7, (y0 + y1) * 0.5)]

    # Build room adjacency edges with portal waypoints
    edges: dict[str, list[tuple[str, list[tuple[float, float]]]]] = {
        r.room_id: [] for r in rooms
    }
    for op in spec.structure.openings:
        a, b = op.connects
        if a in edges and b in edges:
            ca = (
                (rooms_by_id[a].bounds_xy[0][0] + rooms_by_id[a].bounds_xy[1][0]) * 0.5,
                (rooms_by_id[a].bounds_xy[0][1] + rooms_by_id[a].bounds_xy[1][1]) * 0.5,
            )
            cb = (
                (rooms_by_id[b].bounds_xy[0][0] + rooms_by_id[b].bounds_xy[1][0]) * 0.5,
                (rooms_by_id[b].bounds_xy[0][1] + rooms_by_id[b].bounds_xy[1][1]) * 0.5,
            )
            px, py = op.center_xy
            # Approach point on A side, exit point on B side
            da = max(math.hypot(px - ca[0], py - ca[1]), 1e-3)
            db = max(math.hypot(cb[0] - px, cb[1] - py), 1e-3)
            p_pre = (px - 0.55 * (px - ca[0]) / da, py - 0.55 * (py - ca[1]) / da)
            p_post = (px + 0.65 * (cb[0] - px) / db, py + 0.65 * (cb[1] - py) / db)
            edges[a].append((b, [p_pre, p_post]))
            edges[b].append((a, [p_post, p_pre]))

    for tr in spec.structure.elevation_transitions:
        if tr.from_room in edges and tr.to_room in edges:
            sx, sy = tr.start_xy
            ex, ey = tr.end_xy
            d = max(math.hypot(ex - sx, ey - sy), 1e-3)
            ux, uy = (ex - sx) / d, (ey - sy) / d
            p_pre = (sx - 0.55 * ux, sy - 0.55 * uy)
            p_post = (ex + 0.90 * ux, ey + 0.90 * uy)
            via = [p_pre, p_post]
            if tr.stair_shape == "L_landing":
                from sillage.worldgen.compiler.geometry import l_flights

                x, y, u, v, w, *_ = l_flights(tr)
                via = [
                    (x + w / 2, y - 0.55),
                    (x + w / 2, v - w / 2),
                    (u + 0.55, v - w / 2),
                ]
            if tr.stair_shape == "U_landing" and tr.floor_cutout_xy:
                (x, y), (u, v) = tr.floor_cutout_xy
                width = max(1.05, min(tr.width_m, (u - x - 0.16) * 0.5))
                left, right = x + width * 0.5 + 0.04, u - width * 0.5 - 0.04
                turn = v - min(1.3, (v - y) * 0.3) * 0.5
                # The stairwell center lies on the flight or in the floor opening.
                approach = y - 1.0
                if approach < rooms_by_id[tr.from_room].bounds_xy[0][1] + 0.55:
                    raise ValueError("U-stair landing lacks clear approach space")
                west = x - 0.68
                via = [
                    (west, approach),
                    (left, approach),
                    (left, turn),
                    (right, turn),
                    (right, approach),
                    (west, approach),
                ]
            edges[tr.from_room].append((tr.to_room, via))
            edges[tr.to_room].append((tr.from_room, via[::-1]))

    # BFS from rooms[0] to rooms[-1]
    start_id, goal_id = rooms[0].room_id, rooms[-1].room_id
    q: deque[tuple[str, list[tuple[float, float]]]] = deque([(start_id, [])])
    visited = {start_id}
    path_wps: list[tuple[float, float]] = []
    while q:
        cur, acc = q.popleft()
        if cur == goal_id:
            path_wps = acc
            break
        cur_r = rooms_by_id[cur]
        cur_c = (
            (cur_r.bounds_xy[0][0] + cur_r.bounds_xy[1][0]) * 0.5,
            (cur_r.bounds_xy[0][1] + cur_r.bounds_xy[1][1]) * 0.5,
        )
        for nxt, portal_pts in edges[cur]:
            if nxt in visited:
                continue
            visited.add(nxt)
            nxt_wps = list(acc)
            if cur != start_id and not any(
                t.stair_shape == "U_landing" and cur in (t.from_room, t.to_room)
                for t in spec.structure.elevation_transitions
            ):
                nxt_wps.append(cur_c)
            nxt_wps.extend(portal_pts)
            q.append((nxt, nxt_wps))

    if not path_wps:
        raise ValueError("Disconnected route")
    rlast = rooms[-1]
    (lx0, ly0), (lx1, ly1) = rlast.bounds_xy
    path_wps.append(((lx0 + lx1) * 0.5, (ly0 + ly1) * 0.5))
    return spawn, path_wps


def route_from_bundle(spec, directory):
    """Keep explicit stair and doorway crossings. Refine the final approach on the destination floor."""
    from pathlib import Path
    from sillage.worldgen.navigation.occupancy import Grid

    spawn, route = build_default_waypoints(spec)
    target = spec.structure.rooms[-1]
    path = Path(directory) / f"walkable_{target.elevation_z:g}.npz"
    if not path.exists():
        return spawn, route
    grid = Grid.load(path, extra_margin=0.2)
    start = route[-2] if len(route) > 1 else spawn[:2]
    goal = route[-1]
    if grid.clear(start, goal):
        return spawn, route
    points = grid.path(start, goal)
    if (
        not points
        or math.dist(points[-1], goal) > 0.4
        or math.dist(points[0], start) > 0.4
    ):
        raise ValueError(f"No clear final approach to {goal} from {start}")
    return spawn, route[:-1] + points[1:-1] + [goal]


def track_route(position, yaw, route, index, max_vx, refined_from=None):
    """Track a short clearance-constrained final segment by translating in body axes."""
    if refined_from is None or index < refined_from:
        return compute_waypoint_cmd(position, yaw, route, index, max_vx)
    while index < len(route):
        x, y = route[index]
        dx, dy = x - position[0], y - position[1]
        if math.hypot(dx, dy) > (0.13 if index + 1 < len(route) else 0.32):
            break
        index += 1
    if index == len(route):
        return 0.0, 0.0, 0.0, index, True
    vx = dx * math.cos(yaw) + dy * math.sin(yaw)
    vy = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return (
        max(-0.25, min(max_vx, 1.7 * vx)),
        max(-0.43, min(0.43, 1.7 * vy)),
        0.0,
        index,
        False,
    )


def standing_spawn(spec, directory):
    """Select a clear floor point without requiring a route to any other room."""
    from pathlib import Path
    from sillage.worldgen.navigation.occupancy import Grid
    from sillage.worldgen.compiler.geometry import outline
    from sillage.specs.structure import contains
    import numpy as np

    anchor = next((a for a in spec.structure.anchors if a.anchor_id == "spawn"), None)
    r = (
        next(r for r in spec.structure.rooms if r.room_id == anchor.room_id)
        if anchor
        else spec.structure.rooms[0]
    )
    (x, y), (u, v) = r.bounds_xy
    requested = (
        anchor.xyz if anchor else (x + 0.32 * (u - x), (y + v) * 0.5, r.elevation_z)
    )
    file = Path(directory) / f"walkable_{r.elevation_z:g}.npz"
    if not file.exists():
        return requested
    grid = Grid.load(file, extra_margin=0.3)
    if grid.clear(requested[:2], requested[:2]):
        return requested
    if anchor:
        raise ValueError(f"Spawn anchor lacks S10 clearance: {anchor.xyz}")
    polygon = outline(r)
    for index in np.argsort(((grid.cells - grid.cell(requested[:2])) ** 2).sum(axis=1)):
        point = grid.xy(grid.cells[index])
        if contains(polygon, *point):
            return (*point, r.elevation_z)
    raise ValueError(f"No clear S10 spawn in {r.room_id}")
