"""Single-file passage for narrow doors (orthogonal or oblique), with waiting points off the walking line."""

import math
from sillage.worldgen.compiler.geometry import opening_wall_yaw


def _proj_local(pt, center, tvec, nvec):
    dx = float(pt[0]) - float(center[0])
    dy = float(pt[1]) - float(center[1])
    return dx * tvec[0] + dy * tvec[1], dx * nvec[0] + dy * nvec[1]


class PortalQueue:
    def __init__(self, spec):
        rooms = {r.room_id: r for r in spec.structure.rooms}
        self.gates = {}
        self.waiting = {}
        self.cooldown: dict[str, float] = {}
        for op in spec.structure.openings:
            if "exterior" in op.connects or op.width_m >= 2.0:
                continue
            room = rooms.get(op.connects[0]) or next((rooms[c] for c in op.connects if c in rooms), None)
            if room is None:
                continue
            yaw = opening_wall_yaw(room, op.center_xy)
            tvec = (math.cos(yaw), math.sin(yaw))
            nvec = (-tvec[1], tvec[0])
            self.gates[op.opening_id] = (op.center_xy, (tvec, nvec), room.elevation_z)
            self.waiting[op.opening_id] = []

    def goals(self, actors, states, grids, now):
        goals = {}
        if len(states) < 2:
            return goals
        for key, (center, (tvec, nvec), z) in self.gates.items():
            queue = self.waiting[key]
            if z not in grids:
                continue
            grid = grids[z]
            # Prune entries whose actor changed floors, timed out, crossed through, or left the portal vicinity
            kept = []
            for entry in queue:
                q_name, q_side, q_t0 = entry
                q_st = states.get(q_name)
                if q_st is None or abs(q_st.z - z) > 0.15 or (now - q_t0) > 8.0:
                    self.cooldown[f"{key}:{q_name}"] = now + 4.0
                    continue
                q_here = (q_st.x, q_st.y)
                _, q_dist = _proj_local(q_here, center, tvec, nvec)
                if q_dist * q_side < -1.15 or math.dist(q_here, center) > 3.5:
                    self.cooldown[f"{key}:{q_name}"] = now + 3.5
                    continue
                kept.append(entry)
            queue[:] = kept

            for actor in actors:
                name = actor.actor_id
                state = states.get(name)
                if (
                    not state
                    or abs(state.z - z) > 0.05
                    or len(actor.waypoints_xy) < 2
                    or not actor.speed_mps
                    or actor.animation != "walk"
                ):
                    continue
                here = state.x, state.y
                _, dist = _proj_local(here, center, tvec, nvec)
                if any(entry[0] == name for entry in queue):
                    continue
                if now < self.cooldown.get(f"{key}:{name}", 0.0):
                    continue
                if name in goals or math.dist(here, center) > 2.45:
                    continue
                side = 1 if dist >= 0 else -1
                if actor.waypoints_xyz and actor.routine:
                    # Inspect only the current-floor leg up to the next dwell stop or floor transition
                    rem = []
                    n_wps = len(actor.waypoints_xyz)
                    idx_w = state.wp_idx
                    steps_checked = 0
                    while 0 <= idx_w < n_wps and steps_checked < n_wps:
                        wp = actor.waypoints_xyz[idx_w]
                        if abs(wp[2] - z) > 0.15:
                            break
                        rem.append((wp[0], wp[1]))
                        if actor.dwell_by_wp.get(idx_w, 0.0) > 0.0:
                            break
                        idx_w = (idx_w + 1) % n_wps
                        steps_checked += 1
                    if not rem:
                        continue
                    line = [here] + rem
                else:
                    end = actor.waypoints_xy[-1 if state.direction > 0 else 0]
                    _, end_n = _proj_local(end, center, tvec, nvec)
                    if end_n * side >= 0:
                        continue
                    line = [here] + actor.waypoints_xy[state.wp_idx :: state.direction]

                def crosses(a, b):
                    at, an = _proj_local(a, center, tvec, nvec)
                    bt, bn = _proj_local(b, center, tvec, nvec)
                    delta = bn - an
                    if abs(delta) < 1e-6:
                        return False
                    t = -an / delta
                    return 0.0 <= t <= 1.0 and abs(at + t * (bt - at)) < 0.8

                if not any(crosses(a, b) for a, b in zip(line, line[1:])):
                    continue
                if not grid.clear(here, center):
                    continue
                queue.append((name, side, now))
            if len(queue) < 2:
                continue
            sides = {-1: 0, 1: 0}
            for i, (name, side, _) in enumerate(queue):
                here = states[name].x, states[name].y
                _, hn = _proj_local(here, center, tvec, nvec)
                if i == 0:
                    off_n = side * (0.38 if hn * side > 0.53 else -1.38)
                    off_t = 0.0
                else:
                    off_n = side * (1.25 + 0.85 * sides[side])
                    off_t = side * 1.18
                    sides[side] += 1
                p = [
                    float(center[0]) + off_n * nvec[0] + off_t * tvec[0],
                    float(center[1]) + off_n * nvec[1] + off_t * tvec[1],
                ]
                p = grid.xy(grid.nearest(p))
                if not grid.clear(here, p):
                    steps = grid.path(here, p)
                    p = steps[1] if len(steps) > 1 else here
                goals[name] = (p, i == 0)
        return goals

    def robot_yield(self, state, target, robot, velocity, grid):
        """Wait to the side of a narrow doorway while an oncoming robot passes."""
        if robot is None or abs(robot[2] - state.z) > 1.5:
            state.refuge = None
            return None
        here = (state.x, state.y)
        if state.refuge:
            point, center, nvec, side = state.refuge
            progress = ((robot[0] - center[0]) * nvec[0] + (robot[1] - center[1]) * nvec[1]) * side
            if progress < 2.35 and math.dist(robot[:2], center) < 3.2:
                return point
            state.rejoin = center
            state.refuge = None
            return None
        if velocity is None:
            return None
        for center, (tvec, nvec), z in self.gates.values():
            if z != state.z:
                continue
            _, along = _proj_local(here, center, tvec, nvec)
            side = 1 if along > 0 else -1
            rt, rn = _proj_local(robot, center, tvec, nvec)
            arrival = -rn * side
            if not (0.65 < abs(along) < 2.3 and 0.35 < arrival < 2.9):
                continue
            vel_n = velocity[0] * nvec[0] + velocity[1] * nvec[1]
            if abs(rt) > 0.65 or vel_n * side < 0.15:
                continue
            _, tgt_n = _proj_local(target, center, tvec, nvec)
            if tgt_n * side > abs(along) - 0.1:
                continue
            for sign in (side, -side):
                point = [
                    float(center[0]) + side * 1.65 * nvec[0] + sign * 1.05 * tvec[0],
                    float(center[1]) + side * 1.65 * nvec[1] + sign * 1.05 * tvec[1],
                ]
                if grid.clear(here, point) and grid.clear(point, center):
                    state.refuge = (point, center, nvec, side)
                    return point
        return None
