"""Conservative planar clearance from composed collision geometry at a given elevation."""

import heapq
import math
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from sillage.verification.audit import colliders


def _convex_hull_2d(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's monotone chain 2D convex hull (CCW)."""
    uniq = sorted({(round(p[0], 6), round(p[1], 6)) for p in pts})
    if len(uniq) <= 2:
        return uniq

    def _cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-10:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-10:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _obb_z_band_hull_xy(
    lmin: tuple[float, float, float],
    lmax: tuple[float, float, float],
    xf: Gf.Matrix4d,
    z_lo: float,
    z_hi: float,
) -> list[tuple[float, float]]:
    """Return 2D XY convex hull of the intersection of a transformed local OBB with `z in [z_lo, z_hi]`."""
    corners = [
        xf.Transform(Gf.Vec3d(lx, ly, lz))
        for lx in (lmin[0], lmax[0])
        for ly in (lmin[1], lmax[1])
        for lz in (lmin[2], lmax[2])
    ]
    pts_xy: list[tuple[float, float]] = []
    for c in corners:
        if z_lo <= c[2] <= z_hi:
            pts_xy.append((float(c[0]), float(c[1])))
    edges_idx = (
        (0, 1), (1, 3), (3, 2), (2, 0),
        (4, 5), (5, 7), (7, 6), (6, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    for i, j in edges_idx:
        a, b = corners[i], corners[j]
        dz = b[2] - a[2]
        if abs(dz) < 1e-9:
            continue
        for z_plane in (z_lo, z_hi):
            t = (z_plane - a[2]) / dz
            if 0.0 <= t <= 1.0:
                pts_xy.append((float(a[0] + t * (b[0] - a[0])), float(a[1] + t * (b[1] - a[1]))))
    return _convex_hull_2d(pts_xy)


def _rasterize_triangle_mask(
    free: np.ndarray,
    origin: np.ndarray,
    res: float,
    v0: tuple[float, float],
    v1: tuple[float, float],
    v2: tuple[float, float],
    eps: float = 1e-5,
) -> None:
    """Set `free[i, j] = True` for grid cell centers inside 2D triangle `(v0, v1, v2)`."""
    nx, ny = free.shape
    min_x = min(v0[0], v1[0], v2[0]) - eps
    max_x = max(v0[0], v1[0], v2[0]) + eps
    min_y = min(v0[1], v1[1], v2[1]) - eps
    max_y = max(v0[1], v1[1], v2[1]) + eps
    ix0 = max(0, int(math.floor((min_x - origin[0]) / res)))
    ix1 = min(nx, int(math.ceil((max_x - origin[0]) / res)) + 1)
    iy0 = max(0, int(math.floor((min_y - origin[1]) / res)))
    iy1 = min(ny, int(math.ceil((max_y - origin[1]) / res)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    gx = (np.arange(ix0, ix1, dtype=np.float64) * res + origin[0])[:, None]
    gy = (np.arange(iy0, iy1, dtype=np.float64) * res + origin[1])[None, :]
    area2 = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])
    if abs(area2) < 1e-10:
        return
    sgn = 1.0 if area2 > 0.0 else -1.0
    tol = eps * max(1.0, abs(area2))
    e0 = ((gx - v0[0]) * (v1[1] - v0[1]) - (gy - v0[1]) * (v1[0] - v0[0])) * (-sgn) >= -tol
    e1 = ((gx - v1[0]) * (v2[1] - v1[1]) - (gy - v1[1]) * (v2[0] - v1[0])) * (-sgn) >= -tol
    e2 = ((gx - v2[0]) * (v0[1] - v2[1]) - (gy - v2[1]) * (v0[0] - v2[0])) * (-sgn) >= -tol
    free[ix0:ix1, iy0:iy1] |= e0 & e1 & e2


def _rasterize_hull_obstacle(
    free: np.ndarray,
    origin: np.ndarray,
    res: float,
    hull: list[tuple[float, float]],
    radius: float,
) -> None:
    """Clear `free[i, j] = False` wherever grid cell distance to CCW convex polygon `hull` <= `radius`."""
    if not hull:
        return
    nx, ny = free.shape
    min_x = min(p[0] for p in hull) - radius
    max_x = max(p[0] for p in hull) + radius
    min_y = min(p[1] for p in hull) - radius
    max_y = max(p[1] for p in hull) + radius
    ix0 = max(0, int(math.floor((min_x - origin[0]) / res)))
    ix1 = min(nx, int(math.ceil((max_x - origin[0]) / res)) + 1)
    iy0 = max(0, int(math.floor((min_y - origin[1]) / res)))
    iy1 = min(ny, int(math.ceil((max_y - origin[1]) / res)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    gx = (np.arange(ix0, ix1, dtype=np.float64) * res + origin[0])[:, None]
    gy = (np.arange(iy0, iy1, dtype=np.float64) * res + origin[1])[None, :]

    n = len(hull)
    if n == 1:
        px, py = hull[0]
        hit = (gx - px) ** 2 + (gy - py) ** 2 <= radius * radius
        free[ix0:ix1, iy0:iy1] &= ~hit
        return

    inside = np.ones((ix1 - ix0, iy1 - iy0), dtype=bool) if n >= 3 else np.zeros((ix1 - ix0, iy1 - iy0), dtype=bool)
    min_d2 = np.full((ix1 - ix0, iy1 - iy0), np.inf, dtype=np.float64)
    for i in range(n):
        ax, ay = hull[i]
        bx, by = hull[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        seg_sq = dx * dx + dy * dy
        if n >= 3:
            # CCW polygon: interior lies to the left of edge a->b ((b-a) x (p-a) >= 0)
            inside &= (dx * (gy - ay) - dy * (gx - ax)) >= -1e-9
        if seg_sq <= 1e-14:
            d2 = (gx - ax) ** 2 + (gy - ay) ** 2
        else:
            t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / seg_sq, 0.0, 1.0)
            px = ax + t * dx
            py = ay + t * dy
            d2 = (gx - px) ** 2 + (gy - py) ** 2
        min_d2 = np.minimum(min_d2, d2)

    hit = inside | (min_d2 <= radius * radius)
    free[ix0:ix1, iy0:iy1] &= ~hit


class Grid:
    def __init__(
        self,
        stage,
        z,
        radius=0.26,
        height=1.72,
        resolution=0.1,
        ignore_doors=(),
        transform=None,
        step_height_m=0.015,
    ):
        self.res = resolution
        self.z = z
        self.radius = radius
        self.height = height
        self.step_height_m = step_height_m
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), ["default", "proxy", "guide", "render"]
        )
        floors: list[tuple[tuple[float, float, float, float], list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] | None]] = []
        obstacles: list[tuple[tuple[float, float, float, float], list[tuple[float, float]] | None]] = []
        root = (
            "/World/CompiledWorld"
            if stage.GetPrimAtPath("/World/CompiledWorld")
            else "/World"
        )
        for group in ("Architecture", "Props", "PhysicsOverrides", "Disturbances", "Floors"):
            p = stage.GetPrimAtPath(root + "/" + group)
            if not p:
                continue
            for child in colliders(p):
                if child.GetName() in ignore_doors:
                    continue
                bound = cache.ComputeWorldBound(child)
                xf_world = UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                if transform:
                    owner = child
                    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                        owner = owner.GetParent()
                    if owner:
                        authored = UsdGeom.Xformable(
                            owner
                        ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        delta_xf = authored.GetInverse() * transform(str(owner.GetPath()))
                        bound.Transform(delta_xf)
                        xf_world = xf_world * delta_xf
                b = bound.ComputeAlignedRange()
                if b.IsEmpty():
                    continue
                lo, hi = b.GetMin(), b.GetMax()
                box = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
                pstr = str(child.GetPath())
                if (
                    "/Architecture/" in pstr
                    and "/Floor" in pstr
                    and abs(hi[2] - z) < 0.015
                ):
                    # Extract exact top-face triangles for non-rectangular/cutout floor slabs (N01)
                    tris_xy = None
                    if child.IsA(UsdGeom.Mesh):
                        mesh = UsdGeom.Mesh(child)
                        pts = mesh.GetPointsAttr().Get()
                        fvc = mesh.GetFaceVertexCountsAttr().Get()
                        fvi = mesh.GetFaceVertexIndicesAttr().Get()
                        if pts and fvc and fvi:
                            wpts = [xf_world.Transform(Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2]))) for pt in pts]
                            top_tris: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
                            top_area = 0.0
                            off = 0
                            for cnt in fvc:
                                idxs = fvi[off : off + cnt]
                                off += cnt
                                if cnt < 3:
                                    continue
                                if all(abs(wpts[i][2] - z) <= 0.025 for i in idxs):
                                    p0 = wpts[idxs[0]]
                                    for k in range(1, cnt - 1):
                                        p1, p2 = wpts[idxs[k]], wpts[idxs[k + 1]]
                                        a2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
                                        if a2 > 1e-9:
                                            top_area += 0.5 * a2
                                            top_tris.append(((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))))
                            box_area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
                            if top_tris and abs(top_area - box_area) > 1e-3:
                                tris_xy = top_tris
                    floors.append((box, tris_xy))
                elif lo[2] < z + height and hi[2] > z + step_height_m:
                    # Skip small loose floor debris (<12cm) under PhysicsOverrides so corridors aren't sealed
                    if "/PhysicsOverrides/" in pstr and hi[2] <= z + 0.12:
                        continue
                    # For oriented/oblique obstacles (diagonal walls, tilted beams, rotated boxes), use exact 2D Z-band hull (N01)
                    hull_xy = None
                    # Check whether local-to-world rotation is non-axis-aligned
                    rot_non_aa = False
                    for r_i in range(3):
                        row_abs = sorted(abs(float(xf_world[r_i][c_i])) for c_i in range(3))
                        if row_abs[1] > 1e-3:
                            rot_non_aa = True
                            break
                    if rot_non_aa:
                        lbox = cache.ComputeUntransformedBound(child).ComputeAlignedRange()
                        if not lbox.IsEmpty():
                            lmn, lmx = lbox.GetMin(), lbox.GetMax()
                            hull = _obb_z_band_hull_xy(
                                (float(lmn[0]), float(lmn[1]), float(lmn[2])),
                                (float(lmx[0]), float(lmx[1]), float(lmx[2])),
                                xf_world,
                                z + step_height_m,
                                z + height,
                            )
                            if hull:
                                hull_xy = hull
                    obstacles.append((box, hull_xy))
        if not floors:
            raise ValueError(f"No floor surface at z={z}")
        self.origin = np.array([min(f[0][k] for f in floors) for k in (0, 1)]) - resolution
        shape = [
            math.ceil((max(f[0][k + 2] for f in floors) - self.origin[k]) / resolution) + 2
            for k in (0, 1)
        ]
        self.free = np.zeros(shape, dtype=bool)
        x, y = np.ogrid[: shape[0], : shape[1]]
        x = x * resolution + self.origin[0]
        y = y * resolution + self.origin[1]
        # Adjacent USD float32 slabs can straddle an exact grid line by
        # fractions of a micron. Only snap floor coverage, never obstacles.
        eps = 1e-6
        for (a, b, c, d), tris_xy in floors:
            if tris_xy is None:
                self.free |= (
                    (x >= a - eps) & (x <= c + eps) & (y >= b - eps) & (y <= d + eps)
                )
            else:
                for v0, v1, v2 in tris_xy:
                    _rasterize_triangle_mask(self.free, self.origin, resolution, v0, v1, v2, eps=1e-5)
        floor = self.free.copy()
        # Include half-cell diagonal so swept segments cannot cut a blocked corner.
        r = radius + resolution * 0.71
        for (a, b, c, d), hull_xy in obstacles:
            if hull_xy is None:
                self.free &= ~((x >= a - r) & (x <= c + r) & (y >= b - r) & (y <= d + r))
            else:
                _rasterize_hull_obstacle(self.free, self.origin, resolution, hull_xy, r)
        # Erode open floor edges (including uncovered stairwells & oblique cutouts).
        for i in range(math.ceil(r / resolution)):
            floor &= (
                np.roll(floor, 1, 0)
                & np.roll(floor, -1, 0)
                & np.roll(floor, 1, 1)
                & np.roll(floor, -1, 1)
            )
        self.free &= floor
        self.cells = np.argwhere(self.free)

    @classmethod
    def load(cls, path, extra_margin=0.0):
        grid = cls.__new__(cls)
        with np.load(path) as data:
            grid.res = float(data["resolution"])
            grid.free = data["free"]
            grid.origin = data["origin"]
            grid.z = float(data["elevation"])
            grid.radius = float(data["radius"])
            grid.height = float(data["height"])
        for _ in range(math.ceil(extra_margin / grid.res)):
            free = grid.free
            grid.free = (
                free
                & np.roll(free, 1, 0)
                & np.roll(free, -1, 0)
                & np.roll(free, 1, 1)
                & np.roll(free, -1, 1)
            )
            grid.radius += grid.res
        grid.cells = np.argwhere(grid.free)
        return grid

    def xy(self, cell):
        return tuple(
            round(float(v), 5) for v in self.origin + self.res * np.array(cell)
        )

    def cell(self, xy):
        return tuple(np.rint((np.asarray(xy) - self.origin) / self.res).astype(int))

    def safe(self, cell):
        i, j = cell
        return (
            0 <= i < self.free.shape[0]
            and 0 <= j < self.free.shape[1]
            and bool(self.free[i, j])
        )

    def clear(self, a, b):
        steps = max(1, math.ceil(math.dist(a, b) * 3 / self.res))
        return all(
            self.safe(
                self.cell(
                    (a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps)
                )
            )
            for i in range(steps + 1)
        )

    def nearest(self, xy):
        if not len(self.cells):
            raise ValueError("No free space")
        return tuple(
            self.cells[np.argmin(((self.cells - self.cell(xy)) ** 2).sum(axis=1))]
        )

    def path(self, a, b):
        start, goal = self.nearest(a), self.nearest(b)
        q = [(0, start)]
        prev = {start: None}
        cost = {start: 0}
        while q:
            _, u = heapq.heappop(q)
            if u == goal:
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = (u[0] + dx, u[1] + dy)
                if not self.safe(v) or cost.get(v, math.inf) <= cost[u] + 1:
                    continue
                cost[v] = cost[u] + 1
                prev[v] = u
                heapq.heappush(q, (cost[v] + math.dist(v, goal), v))
        if goal not in prev:
            return []
        seq = []
        while goal is not None:
            seq.append(self.xy(goal))
            goal = prev[goal]
        seq.reverse()
        out = [seq[0]]
        i = 0
        while i < len(seq) - 1:
            j = i + 1
            while j + 1 < len(seq) and self.clear(seq[i], seq[j + 1]):
                j += 1
            out.append(seq[j])
            i = j
        return out


def resolve_paths(stage, spec, rooms, directory):
    from ..compiler.geometry import outline
    from sillage.specs.structure import contains

    grids = {}
    by_id = {r.room_id: r for r in spec.structure.rooms}
    for room in rooms:
        r = by_id[room.room_id]
        z = r.elevation_z
        if z not in grids:
            grid = grids[z] = Grid(stage, z)
            np.savez_compressed(
                directory / f"walkable_{z:g}.npz",
                free=grid.free,
                origin=grid.origin,
                resolution=grid.res,
                radius=grid.radius,
                height=grid.height,
                elevation=z,
            )
        grid = grids[z]
        center = (
            room.safe_spawn_xyz[0][:2]
            if room.safe_spawn_xyz
            else np.mean(outline(r), axis=0)
        )
        candidates = grid.cells[
            np.argsort(((grid.cells - grid.cell(center)) ** 2).sum(axis=1))
        ]
        room.safe_spawn_xyz = []
        for c in candidates:
            pos = grid.xy(c)
            if contains(outline(r), *pos):
                room.safe_spawn_xyz = [(*pos, z)]
                break
    automatic = {"Door_" + o.opening_id for o in spec.structure.openings if o.automatic}
    has_routines = any(bool(a.routine) for a in spec.actors)
    routine_ignore = (
        {"Door_" + o.opening_id for o in spec.structure.openings if o.door_mode != "none"}
        if has_routines
        else set()
    )
    if automatic:
        grids = {z: Grid(stage, z, ignore_doors=automatic) for z in grids}
    routine_grids = (
        {z: Grid(stage, z, ignore_doors=routine_ignore) for z in grids}
        if has_routines
        else grids
    )

    def _snap_free(grid, pt, max_dist=0.95):
        c = grid.cell(pt)
        if (
            0 <= c[0] < grid.free.shape[0]
            and 0 <= c[1] < grid.free.shape[1]
            and bool(grid.free[c[0], c[1]])
        ):
            return pt
        if not len(grid.cells):
            return pt
        d2 = ((grid.cells - c) ** 2).sum(axis=1)
        idx = int(np.argmin(d2))
        cand = grid.xy(grid.cells[idx])
        if math.dist(pt, cand) <= max_dist:
            return cand
        return pt

    elev_shafts = [ev.shaft_bounds_xy for ev in getattr(spec.structure, "elevators", ())]

    def _in_elev(pt2):
        return any(
            x0 - 0.1 <= pt2[0] <= x1 + 0.1 and y0 - 0.1 <= pt2[1] <= y1 + 0.1
            for (x0, y0), (x1, y1) in elev_shafts
        )

    for actor in spec.actors:
        if actor.waypoints_xyz and len(actor.waypoints_xyz) >= 2:
            route_3d: list[tuple[float, float, float]] = []
            new_dwell: dict[int, float] = {}
            new_act: dict[int, str] = {}
            pts3 = actor.waypoints_xyz
            if 0 in actor.dwell_by_wp:
                new_dwell[0] = actor.dwell_by_wp[0]
            if 0 in actor.activity_by_wp:
                new_act[0] = actor.activity_by_wp[0]
            for idx, (a, b) in enumerate(zip(pts3, pts3[1:])):
                if abs(a[2] - b[2]) > 0.05 or _in_elev(a) or _in_elev(b):
                    # Multi-floor stair/elevator ride or elevator boarding/exit: preserve 3D centerline directly
                    if not route_3d:
                        route_3d.append(tuple(a))
                    route_3d.append(tuple(b))
                else:
                    fz = min(routine_grids, key=lambda k: abs(k - a[2]))
                    rgrid = routine_grids[fz]
                    sa = _snap_free(rgrid, (a[0], a[1]))
                    sb = _snap_free(rgrid, (b[0], b[1]))
                    seg = rgrid.path(sa, sb)
                    if seg:
                        seg3 = [(p[0], p[1], fz) for p in seg]
                        route_3d.extend(seg3[1:] if route_3d else seg3)
                    else:
                        if not route_3d:
                            route_3d.append((sa[0], sa[1], fz))
                        route_3d.append((sb[0], sb[1], fz))
                next_i = idx + 1
                end_wp = len(route_3d) - 1
                if next_i in actor.dwell_by_wp:
                    new_dwell[end_wp] = actor.dwell_by_wp[next_i]
                if next_i in actor.activity_by_wp:
                    new_act[end_wp] = actor.activity_by_wp[next_i]
            actor.waypoints_xyz = route_3d
            actor.waypoints_xy = [(p[0], p[1]) for p in route_3d]
            actor.dwell_by_wp = new_dwell
            actor.activity_by_wp = new_act
            actor.elevation_z = route_3d[0][2]
            prim = stage.GetPrimAtPath("/World/Actors/" + actor.actor_id)
            if prim:
                with Usd.EditContext(
                    stage,
                    next(
                        layer
                        for layer in stage.GetLayerStack()
                        if layer.identifier.endswith("03_dynamic_actors.usd")
                    ),
                ):
                    from sillage.runtime.people_anim import character_yaw

                    prim.GetAttribute("xformOp:translate").Set(route_3d[0])
                    yaw = math.atan2(
                        route_3d[1][1] - route_3d[0][1], route_3d[1][0] - route_3d[0][0]
                    )
                    rot_attr = prim.GetAttribute("xformOp:rotateZ")
                    if rot_attr:
                        rot_attr.Set(float(math.degrees(character_yaw(yaw))))
                    import json

                    prim.SetCustomDataByKey(
                        "waypoints_xy_json", json.dumps(actor.waypoints_xy)
                    )
            continue

        if len(actor.waypoints_xy) < 2:
            continue
        z_key = (
            actor.elevation_z
            if actor.elevation_z in grids
            else min(grids, key=lambda k: abs(k - actor.elevation_z))
        )
        grid = grids[z_key]
        points = actor.waypoints_xy
        route = []
        for a, b in zip(points, points[1:]):
            segment = grid.path(a, b)
            if not segment:
                raise ValueError(f"No walkable route: {actor.actor_id} at {a} -> {b}")
            route.extend(segment[1:] if route else segment)
        if len(route) < 2:
            raise ValueError(f"Degenerate route: {actor.actor_id}")
        actor.waypoints_xy = route
        prim = stage.GetPrimAtPath("/World/Actors/" + actor.actor_id)
        with Usd.EditContext(
            stage,
            next(
                layer
                for layer in stage.GetLayerStack()
                if layer.identifier.endswith("03_dynamic_actors.usd")
            ),
        ):
            from sillage.runtime.people_anim import character_yaw

            prim.GetAttribute("xformOp:translate").Set((*route[0], actor.elevation_z))
            yaw = math.atan2(route[1][1] - route[0][1], route[1][0] - route[0][0])
            rot_attr = prim.GetAttribute("xformOp:rotateZ")
            if rot_attr:
                rot_attr.Set(float(math.degrees(character_yaw(yaw))))
            import json

            prim.SetCustomDataByKey("waypoints_xy_json", json.dumps(route))
