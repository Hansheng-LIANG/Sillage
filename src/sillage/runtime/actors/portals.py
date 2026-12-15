"""Single-file passage for narrow doors, with waiting points off the walking line."""

import math
from sillage.worldgen.compiler.geometry import spans


class PortalQueue:
    def __init__(self, spec):
        rooms = {r.room_id: r for r in spec.structure.rooms}
        self.gates = {}
        self.waiting = {}
        for op in spec.structure.openings:
            if "exterior" in op.connects or op.width_m >= 2.0:
                continue
            room = rooms[op.connects[0]]
            for k, f, a, b in spans(room):
                if abs(f - op.center_xy[1 - k]) < 0.01 and a <= op.center_xy[k] <= b:
                    self.gates[op.opening_id] = (op.center_xy, k, room.elevation_z)
                    self.waiting[op.opening_id] = []
                    break

    def goals(self, actors, states, grids, now):
        goals = {}
        if len(states) < 2:
            return goals
        for key, (center, tangent, z) in self.gates.items():
            normal = 1 - tangent
            queue = self.waiting[key]
            if z not in grids:
                continue
            grid = grids[z]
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
                dist = here[normal] - center[normal]
                record = next((entry for entry in queue if entry[0] == name), None)
                if record:
                    if dist * record[1] < -1.15 or now - record[2] > 14:
                        queue.remove(record)
                    continue
                if name in goals or math.dist(here, center) > 2.45:
                    continue
                side = 1 if dist >= 0 else -1
                end = actor.waypoints_xy[-1 if state.direction > 0 else 0]
                if (end[normal] - center[normal]) * side >= 0:
                    continue
                # Reserve only doors actually crossed by the remaining route.
                line = [here] + actor.waypoints_xy[state.wp_idx :: state.direction]

                def crosses(a, b):
                    delta = b[normal] - a[normal]
                    if abs(delta) < 1e-6:
                        return False
                    t = (center[normal] - a[normal]) / delta
                    return (
                        0 <= t <= 1
                        and abs(
                            a[tangent] + t * (b[tangent] - a[tangent]) - center[tangent]
                        )
                        < 0.8
                    )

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
                p = list(center)
                if i == 0:
                    p[normal] += side * (
                        0.38 if (here[normal] - center[normal]) * side > 0.53 else -1.38
                    )
                else:
                    p[normal] += side * (1.25 + 0.85 * sides[side])
                    p[tangent] += side * 1.18
                    sides[side] += 1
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
            point, center, normal, side = state.refuge
            progress = (robot[normal] - center[normal]) * side
            if progress < 2.35 and math.dist(robot[:2], center) < 3.2:
                return point
            state.rejoin = center
            state.refuge = None
            return None
        if velocity is None:
            return None
        for center, tangent, z in self.gates.values():
            if z != state.z:
                continue
            normal = 1 - tangent
            along = here[normal] - center[normal]
            side = 1 if along > 0 else -1
            arrival = (center[normal] - robot[normal]) * side
            if not (0.65 < abs(along) < 2.3 and 0.35 < arrival < 2.9):
                continue
            if (
                abs(robot[tangent] - center[tangent]) > 0.65
                or velocity[normal] * side < 0.15
            ):
                continue
            if (target[normal] - center[normal]) * side > abs(along) - 0.1:
                continue
            for sign in (side, -side):
                point = list(center)
                point[normal] += side * 1.65
                point[tangent] += sign * 1.05
                if grid.clear(here, point) and grid.clear(point, center):
                    state.refuge = (point, center, normal, side)
                    return point
        return None
