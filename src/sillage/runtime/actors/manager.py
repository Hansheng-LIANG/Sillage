from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from sillage.worldgen.navigation.occupancy import Grid

from sillage.runtime.people_anim import PeopleAnimationManager, character_yaw
from sillage.specs.world_spec import ActorSpec, WorldSpec


@dataclass
class _ActorState:
    x: float
    y: float
    z: float
    yaw_rad: float
    wp_idx: int = 1
    direction: int = 1
    pause_until_s: float = 0.0
    last_t: float = 0.0
    speed_mps: float = 0.0
    refuge: tuple | None = None
    rejoin: tuple | None = None
    rejoin_deadline_s: float = 0.0
    base_yaw_rad: float | None = None
    motion_yaw_rad: float | None = None
    activity: str = "walk"
    stops_completed: int = 0
    elevator_rides: int = 0


class ActorManager:
    """Drives social interactive pedestrians along A* polylines and multi-floor daily routines."""

    def __init__(self, spec: WorldSpec) -> None:
        self.actors: list[ActorSpec] = list(spec.actors)
        self.grids = {}
        self._stage: Any = None
        self.telemetry = {}
        room_zs = sorted({float(r.elevation_z) for r in spec.structure.rooms})
        self._floor_zs = room_zs or sorted({float(a.elevation_z) for a in self.actors})
        self._stair_boxes = [
            r.bounds_xy for r in spec.structure.rooms if r.room_type == "stairwell"
        ]
        self._elevators = list(getattr(spec.structure, "elevators", ()))
        self._floor_z_to_idx = {
            float(r.elevation_z): int(r.floor_index) for r in spec.structure.rooms
        }
        from .portals import PortalQueue

        self.portals = PortalQueue(spec)
        self.openings = spec.structure.openings
        self.automatic = {"Door_" + o.opening_id for o in self.openings if o.automatic}
        has_routines = any(bool(a.routine) for a in self.actors)
        self._grid_ignore_doors = (
            {"Door_" + o.opening_id for o in self.openings if o.door_mode != "none"}
            if has_routines
            else self.automatic
        )
        self.live_obstacles = list(self.automatic) + [
            "Props/" + p.prop_id for p in spec.props if p.attributes.get("kinematic")
        ]
        self._states: dict[str, _ActorState] = {}
        self.anim_manager = PeopleAnimationManager()

        for actor in self.actors:
            pts_3d = actor.waypoints_xyz or [
                (p[0], p[1], actor.elevation_z) for p in actor.waypoints_xy
            ]
            if not pts_3d:
                continue
            x0, y0, z0 = pts_3d[0]
            yaw = 0.0
            if len(pts_3d) >= 2:
                yaw = math.atan2(pts_3d[1][1] - y0, pts_3d[1][0] - x0)
            self._states[actor.actor_id] = _ActorState(
                x=float(x0),
                y=float(y0),
                z=float(z0),
                yaw_rad=yaw,
                wp_idx=1 if len(pts_3d) > 1 else 0,
                base_yaw_rad=yaw,
                activity=actor.activity_by_wp.get(0, "walk"),
            )

    def _grid_for(self, z: float):
        if z in self.grids:
            return self.grids[z]
        if self._stage is not None:
            from sillage.runtime.stage_paths import is_floor_loaded, normalize_world_root

            target_z = min(self._floor_zs, key=lambda fz: abs(fz - z)) if self._floor_zs else z
            fl = self._floor_for_z(target_z)
            root = normalize_world_root(self._stage)
            if is_floor_loaded(self._stage, fl, root):
                self.grids[target_z] = Grid(self._stage, target_z, ignore_doors=self._grid_ignore_doors)
                return self.grids[target_z]
        nearest = min(self.grids.keys(), key=lambda fz: abs(fz - z))
        return self.grids[nearest]

    def _in_stairwell(self, x: float, y: float) -> bool:
        return any(
            x0 - 0.1 <= x <= x1 + 0.1 and y0 - 0.1 <= y <= y1 + 0.1
            for (x0, y0), (x1, y1) in self._stair_boxes
        )

    def _elevator_at(self, x: float, y: float):
        for ev in self._elevators:
            (x0, y0), (x1, y1) = ev.shaft_bounds_xy
            if x0 - 0.05 <= x <= x1 + 0.05 and y0 - 0.05 <= y <= y1 + 0.05:
                return ev
        return None

    def _floor_for_z(self, z: float) -> int:
        if not self._floor_z_to_idx:
            return 0
        nearest = min(self._floor_z_to_idx.keys(), key=lambda fz: abs(fz - z))
        return self._floor_z_to_idx[nearest]

    def attach_stage(self, stage: Any) -> int:
        """Bind omni.anim.people Biped_Setup AnimationGraph to all pedestrians on stage."""
        self._stage = stage
        if stage is None or not self.actors:
            self.grids = {}
            return 0
        from sillage.runtime.stage_paths import is_floor_loaded, normalize_world_root

        root = normalize_world_root(stage)
        self.grids = {}
        for z in self._floor_zs:
            fl = self._floor_for_z(z)
            if is_floor_loaded(stage, fl, root):
                self.grids[z] = Grid(stage, z, ignore_doors=self._grid_ignore_doors)
        return self.anim_manager.attach_to_stage(stage)

    def step_actors(
        self,
        stage: Any,
        sim_time_s: float,
        robot_xyz: tuple[float, float, float] | None = None,
        robot_vel_xy: tuple[float, float] | None = None,
        elevators: Any = None,
    ) -> list[str]:
        if stage is None or not self.actors:
            return []
        from pxr import Gf, UsdGeom

        from sillage.runtime.stage_paths import (
            find_door_prims,
            find_prop_prim,
            has_streaming_floors,
            normalize_world_root,
        )

        events: list[str] = []
        obstacles = []
        root = normalize_world_root(stage)
        is_streaming = has_streaming_floors(stage, root)
        if self.live_obstacles:
            from pxr import Usd

            cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), ["default", "proxy", "render"]
            )
            for name in self.live_obstacles:
                if name in self.automatic:
                    oid = name[len("Door_") :] if name.startswith("Door_") else name
                    prim, _ = find_door_prims(stage, oid, root)
                elif name.startswith("Props/"):
                    prim = find_prop_prim(stage, name[len("Props/") :], root)
                else:
                    prim = stage.GetPrimAtPath(f"{root}/{name}")
                if not prim or not prim.IsValid():
                    if is_streaming:
                        continue
                    path = root + ("/Architecture/" if name in self.automatic else "/") + name
                    raise KeyError(path)
                obstacles.append(cache.ComputeWorldBound(prim).ComputeAlignedRange())
        goals = self.portals.goals(self.actors, self._states, self.grids, sim_time_s)
        for idx, actor in enumerate(self.actors):
            st = self._states.get(actor.actor_id)
            if st is None:
                continue

            dt = max(0.0, min(0.10, sim_time_s - st.last_t))
            st.last_t = sim_time_s

            prim = stage.GetPrimAtPath(f"{root}/Actors/{actor.actor_id}")
            if (not prim or not prim.IsValid()) and is_streaming:
                fl_act = self._floor_for_z(st.z)
                prim = stage.GetPrimAtPath(f"{root}/Floors/Floor_{fl_act:02d}/Actors/{actor.actor_id}")
            if not prim or not prim.IsValid():
                continue

            if dt <= 1e-6:
                anim_driven = self.anim_manager.drive_character(
                    actor_id=actor.actor_id,
                    x=st.x,
                    y=st.y,
                    z=st.z,
                    yaw_rad=st.yaw_rad,
                    speed_mps=0.0,
                    max_speed_mps=actor.speed_mps,
                    lookahead_xy=(
                        st.x + math.cos(st.yaw_rad) * 1.8,
                        st.y + math.sin(st.yaw_rad) * 1.8,
                    ),
                )
                neighbors0 = [
                    p
                    for p in self._states.values()
                    if p is not st and abs(p.z - st.z) < 1.5
                ]
                self.telemetry[actor.actor_id] = {
                    "xyz": [st.x, st.y, st.z],
                    "yaw": st.yaw_rad,
                    "waypoint": st.wp_idx,
                    "mode": actor.animation
                    if actor.animation in ("idle", "look_around")
                    else "wait",
                    "animation_driven": anim_driven,
                    "nearest_person_m": min(
                        (math.hypot(st.x - p.x, st.y - p.y) for p in neighbors0),
                        default=None,
                    ),
                }
                continue

            # 1. Preferred velocity along multi-waypoint polyline (2D or 3D multi-floor routine)
            pts_3d = actor.waypoints_xyz or [
                (p[0], p[1], actor.elevation_z) for p in actor.waypoints_xy
            ]
            tx, ty, tz = pts_3d[st.wp_idx]
            ev_cur = self._elevator_at(st.x, st.y)
            ev_tgt = self._elevator_at(tx, ty)
            ev_hold = False
            in_elev_zone = (ev_cur is not None) or (ev_tgt is not None)

            if elevators is not None and in_elev_zone:
                ev_obj = ev_cur or ev_tgt
                cur_fl = self._floor_for_z(st.z)
                tgt_fl = self._floor_for_z(tz)
                if ev_cur is None and ev_tgt is not None:
                    # Waiting outside shaft to board elevator
                    elevators.request_floor(ev_obj.elevator_id, cur_fl)
                    if not elevators.is_boarding_ready(ev_obj.elevator_id, cur_fl):
                        ev_hold = True
                        st.activity = "wait_elevator"
                elif ev_cur is not None and ev_tgt is not None and (
                    abs(tz - st.z) > 0.15
                    or not elevators.is_boarding_ready(ev_obj.elevator_id, tgt_fl)
                ):
                    # Riding vertically inside elevator cabin synced to live cabin floor Z
                    elevators.request_floor(ev_obj.elevator_id, tgt_fl)
                    car_xyz = elevators.car_center_xyz(ev_obj.elevator_id)
                    if car_xyz is not None:
                        st.z = car_xyz[2]
                    if abs(st.z - tz) < 0.08 and elevators.is_boarding_ready(ev_obj.elevator_id, tgt_fl):
                        st.z = tz
                        st.elevator_rides += 1
                        st.wp_idx = (st.wp_idx + 1) % len(pts_3d)
                        tx, ty, tz = pts_3d[st.wp_idx]
                        st.activity = "exit_elevator"
                    else:
                        ev_hold = True
                        st.activity = "ride_elevator"
                elif ev_cur is not None and ev_tgt is not None and abs(tz - st.z) <= 0.15 and elevators.is_boarding_ready(ev_obj.elevator_id, tgt_fl):
                    # Cabin arrived and doors just opened while actor was already at target Z
                    if st.activity == "ride_elevator":
                        st.elevator_rides += 1
                    st.z = tz
                    st.wp_idx = (st.wp_idx + 1) % len(pts_3d)
                    tx, ty, tz = pts_3d[st.wp_idx]
                    st.activity = "exit_elevator"
                elif ev_cur is not None and ev_tgt is None:
                    # Exiting cabin onto destination floor
                    elevators.request_floor(ev_obj.elevator_id, cur_fl)
                    if not elevators.is_boarding_ready(ev_obj.elevator_id, cur_fl):
                        ev_hold = True
                        st.activity = "wait_elevator_exit"

            on_stair = (bool(actor.waypoints_xyz) and (
                abs(tz - st.z) > 0.05 or self._in_stairwell(st.x, st.y)
            )) or in_elev_zone
            grid = self._grid_for(st.z)
            gate = None if on_stair else goals.get(actor.actor_id)
            owner = False
            if gate:
                (tx, ty), owner = gate
            elif not on_stair and not actor.routine:
                while 0 < st.wp_idx < len(pts_3d) - 1:
                    nxt = pts_3d[st.wp_idx + st.direction]
                    if abs(nxt[2] - tz) > 0.05:
                        break
                    if (st.x - tx) * (nxt[0] - tx) + (st.y - ty) * (nxt[1] - ty) < 0:
                        break
                    if not grid.clear((st.x, st.y), (nxt[0], nxt[1])):
                        break
                    st.wp_idx += st.direction
                    tx, ty, tz = nxt
            # Advance routine waypoints even while crossing a doorway as portal owner so
            # the synthetic portal exit point never overshoots a doorway waypoint.
            if actor.routine and gate and owner and not ev_hold and len(pts_3d) > 1:
                awx, awy, awz = pts_3d[st.wp_idx]
                if (
                    math.hypot(awx - st.x, awy - st.y) < max(0.32, actor.speed_mps * dt * 1.5)
                    and abs(awz - st.z) <= 0.15
                ):
                    st.z = awz
                    dwell = float(actor.dwell_by_wp.get(st.wp_idx, 0.0))
                    if dwell > 0.0:
                        st.pause_until_s = sim_time_s + dwell
                        st.activity = actor.activity_by_wp.get(st.wp_idx, "dwell")
                        st.stops_completed += 1
                    st.wp_idx = (st.wp_idx + 1) % len(pts_3d)
            dx, dy = tx - st.x, ty - st.y
            dist_wp = math.hypot(dx, dy)
            if (
                not gate
                and not ev_hold
                and len(pts_3d) > 1
                and dist_wp < max(0.22 if actor.routine else 0.025, actor.speed_mps * dt * 1.5)
                and (ev_cur is None or abs(tz - st.z) <= 0.15)
            ):
                st.z = tz
                if actor.routine:
                    dwell = float(actor.dwell_by_wp.get(st.wp_idx, 0.0))
                    if dwell > 0.0:
                        st.pause_until_s = sim_time_s + dwell
                        st.activity = actor.activity_by_wp.get(st.wp_idx, "dwell")
                        st.stops_completed += 1
                    else:
                        st.activity = "climb_stairs" if on_stair else "walk"
                    st.wp_idx = (st.wp_idx + 1) % len(pts_3d)
                else:
                    if st.wp_idx == len(pts_3d) - 1:
                        st.direction = -1
                        st.pause_until_s = sim_time_s + 0.6
                    elif st.wp_idx == 0:
                        st.direction = 1
                        st.pause_until_s = sim_time_s + 0.6
                    st.wp_idx = max(
                        0, min(len(pts_3d) - 1, st.wp_idx + st.direction)
                    )
                tx, ty, tz = pts_3d[st.wp_idx]
                dx, dy = tx - st.x, ty - st.y
                dist_wp = max(math.hypot(dx, dy), 1e-4)

            if (
                ev_hold
                or sim_time_s < st.pause_until_s
                or dist_wp < (0.035 if gate else 1e-6)
                or actor.animation in ("idle", "look_around")
            ):
                vx, vy = 0.0, 0.0
            else:
                vx = (dx / dist_wp) * actor.speed_mps
                vy = (dy / dist_wp) * actor.speed_mps

            # Reserve a waiting point off the centerline before entering a narrow doorway
            # (enabled for both single- and multi-pedestrian worlds when robot avoidance is active).
            refuge = (
                self.portals.robot_yield(
                    st, (tx, ty), robot_xyz, robot_vel_xy, grid
                )
                if actor.avoid_robot and not on_stair and not (gate and not owner)
                else None
            )
            if st.rejoin and st.rejoin_deadline_s == 0.0:
                st.rejoin_deadline_s = sim_time_s + 6.0
            if st.rejoin and (
                math.dist((st.x, st.y), st.rejoin) < 0.12
                or sim_time_s > st.rejoin_deadline_s
            ):
                st.rejoin = None
                st.rejoin_deadline_s = 0.0
            if st.rejoin:
                vx, vy = st.rejoin[0] - st.x, st.rejoin[1] - st.y
                scale = actor.speed_mps / max(math.hypot(vx, vy), 1e-5)
                vx, vy = vx * scale, vy * scale
            if refuge:
                vx, vy = refuge[0] - st.x, refuge[1] - st.y
                scale = min(1.0 / dt, actor.speed_mps / max(math.hypot(vx, vy), 1e-5))
                vx, vy = vx * scale, vy * scale
                events.append(f"actor:yield:{actor.actor_id}")
            elif actor.avoid_robot and robot_xyz is not None:
                rx, ry, rz = robot_xyz
                if abs(rz - st.z) < 1.5:
                    rel_x = st.x - rx
                    rel_y = st.y - ry
                    d_rob = math.hypot(rel_x, rel_y)

                    if actor.behavior == "stop_in_doorway" and d_rob < 1.85:
                        # Politely halt and face the approaching robot so S10 can pass safely
                        vx, vy = 0.0, 0.0
                        target_yaw = math.atan2(ry - st.y, rx - st.x)
                        st.yaw_rad = _slerp_angle(
                            st.yaw_rad, target_yaw, min(1.0, dt * 6.0)
                        )
                        events.append(f"actor:yield:{actor.actor_id}")
                    elif d_rob < 2.20 and d_rob > 1e-3:
                        ux, uy = rel_x / d_rob, rel_y / d_rob
                        # Repulsive radial push + right-hand social sidestep (ORCA-style)
                        strength = ((2.20 - d_rob) / 2.20) ** 1.5
                        # Right-hand tangent perpendicular to vector from robot
                        tan_x, tan_y = uy, -ux
                        rep_speed = actor.speed_mps * (1.35 * strength)
                        side_speed = actor.speed_mps * (0.90 * strength)
                        # Account for robot velocity closing rate
                        if robot_vel_xy is not None:
                            closing = (robot_vel_xy[0] - vx) * ux + (
                                robot_vel_xy[1] - vy
                            ) * uy
                            if closing > 0.0:
                                rep_speed += min(0.8, closing * 0.55) * strength
                        vx = (
                            vx * (1.0 - 0.65 * strength)
                            + ux * rep_speed
                            + tan_x * side_speed
                        )
                        vy = (
                            vy * (1.0 - 0.65 * strength)
                            + uy * rep_speed
                            + tan_y * side_speed
                        )
                        # Clamp max social sidestep speed
                        spd = math.hypot(vx, vy)
                        max_spd = max(actor.speed_mps * 1.25, 1.35)
                        if spd > max_spd:
                            vx = vx / spd * max_spd
                            vy = vy / spd * max_spd
                        events.append(f"actor:avoid:{actor.actor_id}")

            # Finish crossing if already in a portal.
            if (
                not refuge
                and f"actor:yield:{actor.actor_id}" in events
                and any(
                    math.dist((st.x, st.y), op.center_xy) < 0.65 for op in self.openings
                )
            ):
                vx, vy = (
                    dx / max(dist_wp, 0.01) * actor.speed_mps,
                    dy / max(dist_wp, 0.01) * actor.speed_mps,
                )
            neighbors = [
                p
                for p in self._states.values()
                if p is not st and abs(p.z - st.z) < 1.5
            ]
            for other in neighbors:
                u, v = st.x - other.x, st.y - other.y
                distance = max(math.hypot(u, v), 0.001)
                if distance < 1.15 and not (gate and owner):
                    push = (1.15 - distance) / distance
                    vx += (u + 0.8 * v) * push
                    vy += (v - 0.8 * u) * push
            if actor.animation in ("idle", "look_around") or actor.speed_mps == 0:
                vx = vy = 0.0
                if actor.animation == "look_around":
                    base_yaw = st.yaw_rad if st.base_yaw_rad is None else st.base_yaw_rad
                    st.yaw_rad = base_yaw + 0.8 * math.sin(1.4 * sim_time_s)
            from .avoidance import steer

            if not gate and not refuge and not on_stair:
                correction = steer(
                    grid,
                    st,
                    (tx, ty),
                    obstacles[len(self.automatic) :],
                    math.hypot(vx, vy),
                )
                if correction is not None:
                    vx, vy = correction
                    events.append(
                        f"actor:{'detour' if vx or vy else 'blocked'}:{actor.actor_id}"
                    )
            speed = math.hypot(vx, vy)

            def legal(vx, vy):
                if on_stair:
                    return True
                x, y = st.x + vx * dt, st.y + vy * dt
                for bounds in obstacles:
                    a, b = bounds.GetMin(), bounds.GetMax()
                    if (
                        b[2] > st.z
                        and a[2] < st.z + 1.7
                        and a[0] - 0.28 < x < b[0] + 0.28
                        and a[1] - 0.28 < y < b[1] + 0.28
                    ):
                        return False
                if actor.routine:
                    # Pre-validated A* routine polylines already clear walls & furniture; enforce person separation only
                    return all(
                        math.hypot(x - p.x, y - p.y)
                        >= min(0.45, math.hypot(st.x - p.x, st.y - p.y))
                        for p in neighbors
                    )
                return grid.clear((st.x, st.y), (x, y)) and all(
                    math.hypot(x - p.x, y - p.y)
                    >= min(0.5, math.hypot(st.x - p.x, st.y - p.y))
                    for p in neighbors
                )

            if speed:
                scale = min(1, 1.25 * actor.speed_mps / speed)
                vx, vy = vx * scale, vy * scale
                if not legal(vx, vy):
                    choices = [(vx, 0.0), (0.0, vy), (vy, -vx), (-vy, vx)]
                    vx, vy = next(
                        ((a, b) for a, b in choices if (a or b) and legal(a, b)),
                        (0.0, 0.0),
                    )
            # 3. Integrate position & smooth yaw heading (including 3D stair elevation)
            prev_dist = max(math.hypot(tx - st.x, ty - st.y), 1e-4)
            st.x += vx * dt
            st.y += vy * dt
            speed_now = math.hypot(vx, vy)
            if abs(tz - st.z) > 1e-4 and speed_now > 1e-4:
                step_frac = min(1.0, (speed_now * dt) / prev_dist)
                st.z += (tz - st.z) * step_frac
            elif not on_stair:
                st.z = tz
            st.speed_mps = speed_now
            desired_yaw = st.yaw_rad
            if speed_now > 0.08:
                desired_yaw = math.atan2(vy, vx)
                st.yaw_rad = _slerp_angle(st.yaw_rad, desired_yaw, min(1.0, dt * 8.5))

            # 4. Drive omni.anim.people AnimationGraph (real walking legs + arm swing + idle)
            # Align PathPoints along actual motion vector when moving to reduce lateral foot sliding.
            dir_yaw = desired_yaw if speed_now > 0.08 else st.yaw_rad
            st.motion_yaw_rad = dir_yaw
            lookahead = (
                st.x + math.cos(dir_yaw) * 1.8,
                st.y + math.sin(dir_yaw) * 1.8,
            )

            def drive():
                return self.anim_manager.drive_character(
                    actor_id=actor.actor_id,
                    x=st.x,
                    y=st.y,
                    z=st.z,
                    yaw_rad=st.yaw_rad,
                    speed_mps=speed_now,
                    max_speed_mps=actor.speed_mps,
                    lookahead_xy=lookahead,
                )

            xf = UsdGeom.Xformable(prim)
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(Gf.Vec3d(st.x, st.y, st.z))
                elif op.GetOpType() == UsdGeom.XformOp.TypeRotateZ:
                    # Keep parent yaw aligned (if AnimationGraph drives SkelRoot in world space, it overrides cleanly)
                    op.Set(float(math.degrees(character_yaw(st.yaw_rad))))

            anim_driven = drive()
            yaw_diff = abs(((desired_yaw - st.yaw_rad + math.pi) % (2.0 * math.pi)) - math.pi)
            mode = "walk" if speed_now > 0.08 else "wait"
            if actor.animation in ("idle", "look_around"):
                mode = actor.animation
            elif gate and not owner:
                mode = "yield"
            elif f"actor:yield:{actor.actor_id}" in events and speed_now < 0.08:
                mode = "yield"
            elif speed_now > 0.08 and yaw_diff > math.radians(30.0):
                mode = "turn"
            self.telemetry[actor.actor_id] = {
                "xyz": [st.x, st.y, st.z],
                "yaw": st.yaw_rad,
                "waypoint": st.wp_idx,
                "mode": mode,
                "activity": st.activity if sim_time_s < st.pause_until_s else ("climb_stairs" if on_stair else mode),
                "stops_completed": st.stops_completed,
                "elevator_rides": st.elevator_rides,
                "animation_driven": anim_driven,
                "nearest_person_m": min(
                    (math.hypot(st.x - p.x, st.y - p.y) for p in neighbors),
                    default=None,
                ),
            }
        return events


def _slerp_angle(cur: float, target: float, alpha: float) -> float:
    diff = (target - cur + math.pi) % (2.0 * math.pi) - math.pi
    return cur + diff * alpha
