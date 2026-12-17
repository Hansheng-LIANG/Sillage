"""Conservative planar clearance from composed collision geometry at a given elevation."""

import heapq
import math
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from sillage.verification.audit import colliders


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
        floors = []
        obstacles = []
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
                if transform:
                    owner = child
                    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                        owner = owner.GetParent()
                    if owner:
                        authored = UsdGeom.Xformable(
                            owner
                        ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        bound.Transform(
                            authored.GetInverse() * transform(str(owner.GetPath()))
                        )
                b = bound.ComputeAlignedRange()
                if b.IsEmpty():
                    continue
                lo, hi = b.GetMin(), b.GetMax()
                box = (lo[0], lo[1], hi[0], hi[1])
                pstr = str(child.GetPath())
                if (
                    "/Architecture/" in pstr
                    and "/Floor" in pstr
                    and abs(hi[2] - z) < 0.015
                ):
                    floors.append(box)
                elif lo[2] < z + height and hi[2] > z + step_height_m:
                    # Skip small loose floor debris (<12cm) under PhysicsOverrides so corridors aren't sealed
                    if "/PhysicsOverrides/" in pstr and hi[2] <= z + 0.12:
                        continue
                    obstacles.append(box)
        if not floors:
            raise ValueError(f"No floor surface at z={z}")
        self.origin = np.array([min(f[k] for f in floors) for k in (0, 1)]) - resolution
        shape = [
            math.ceil((max(f[k + 2] for f in floors) - self.origin[k]) / resolution) + 2
            for k in (0, 1)
        ]
        self.free = np.zeros(shape, dtype=bool)
        x, y = np.ogrid[: shape[0], : shape[1]]
        x = x * resolution + self.origin[0]
        y = y * resolution + self.origin[1]
        # Adjacent USD float32 slabs can straddle an exact grid line by
        # fractions of a micron. Only snap floor coverage, never obstacles.
        eps = 1e-6
        for a, b, c, d in floors:
            self.free |= (
                (x >= a - eps) & (x <= c + eps) & (y >= b - eps) & (y <= d + eps)
            )
        floor = self.free.copy()
        # Include half-cell diagonal so swept segments cannot cut a blocked corner.
        r = radius + resolution * 0.71
        for a, b, c, d in obstacles:
            self.free &= ~((x >= a - r) & (x <= c + r) & (y >= b - r) & (y <= d + r))
        # Erode open floor edges (including uncovered stairwells).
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
