"""Diagnostics shared by standalone pedestrians and the robot-facing run."""

import math
from collections import defaultdict


class MotionMetrics:
    def __init__(self, manager):
        self.manager = manager
        self.joint_map = {}
        self.count = 0
        self.actors = [a.actor_id for a in manager.actors]
        self.ends = {
            a.actor_id: a.waypoints_xy[-1] for a in manager.actors if a.waypoints_xy
        }
        self.missing = {k: 0 for k in self.actors}
        self.span = defaultdict(list)
        self.offset = defaultdict(list)
        self.targets = defaultdict(set)
        self.trajectories = defaultdict(list)
        self.robot_gap = math.inf
        self.minimum = math.inf
        self.blocked = 0

    def sample(self, joints, robot=None):
        self.count += 1
        manager = self.manager
        for name in self.actors:
            row = manager.telemetry.get(name)
            if not row or not row["animation_driven"]:
                self.missing[name] += 1
                continue
            xyz = row["xyz"]
            grid = manager.grids.get(xyz[2])
            if grid is None and manager.grids:
                z_key = min(manager.grids, key=lambda k: abs(k - xyz[2]))
                grid = manager.grids[z_key]
            if grid is not None and not grid.safe(grid.cell(xyz[:2])):
                self.blocked += 1
            if row["nearest_person_m"] is not None:
                self.minimum = min(self.minimum, row["nearest_person_m"])
            if robot is not None and abs(xyz[2] - robot[2]) < 1.5:
                self.robot_gap = min(self.robot_gap, math.dist(xyz[:2], robot[:2]))
            self.targets[name].add(row["waypoint"])
            if not joints:
                continue
            self.trajectories[name].append(xyz[:2])
            import carb

            anim = manager.anim_manager
            char = anim._ag_module.get_character(anim._skelroot_by_actor[name])
            if name not in self.joint_map:
                from pxr import Usd, UsdSkel

                prim = anim.stage.GetPrimAtPath(anim._skelroot_by_actor[name])
                skeleton = next(
                    UsdSkel.Skeleton(p)
                    for p in Usd.PrimRange(prim)
                    if p.IsA(UsdSkel.Skeleton)
                )
                names = {j.split("/")[-1] for j in skeleton.GetJointsAttr().Get()}
                self.joint_map[name] = {
                    key: next(k for k in options if k in names)
                    for key, options in {
                        "R_Ankle": ["R_Ankle", "R_Foot"],
                        "L_Ankle": ["L_Ankle", "L_Foot"],
                        "Pelvis": ["Pelvis", "Hip"],
                    }.items()
                }
            for joint, source in self.joint_map[name].items():
                pos = carb.Float3(0.0, 0.0, 0.0)
                rot = carb.Float4(0.0, 0.0, 0.0, 0.0)
                char.get_joint_transform(source, pos, rot)
                row[joint] = [pos.x, pos.y, pos.z]
            self.span[name].append(math.dist(row["R_Ankle"], row["L_Ankle"]))
            self.offset[name].append(math.dist(row["Pelvis"][:2], xyz[:2]))

    def results(self):
        swing = {k: max(v) - min(v) for k, v in self.span.items() if v}
        offset = {k: max(v) for k, v in self.offset.items() if v}

        def finite(x):
            return x if math.isfinite(x) else None

        reached = {
            n: any(math.dist(pos, end) < 0.25 for pos in self.trajectories[n])
            for n, end in self.ends.items()
        }
        return dict(
            reached_endpoint=reached,
            joint_map=self.joint_map,
            samples=self.count,
            missing_animation_ticks=self.missing,
            ankle_span_variation=swing,
            peak_pelvis_xy_m=offset,
            min_robot_distance=finite(self.robot_gap),
            min_person_distance=finite(self.minimum),
            blocked_ticks=self.blocked,
            visited_targets={n: sorted(self.targets[n]) for n in self.actors},
            animation_ok=bool(self.actors)
            and all(reached.values())
            and not any(self.missing.values())
            and not self.blocked
            and self.minimum >= 0.48
            and (not math.isfinite(self.robot_gap) or self.robot_gap >= 0.45)
            and all(
                swing.get(n, 0) > 0.03
                and offset.get(n, math.inf) <= 0.05
                and len(self.targets[n]) > 1
                for n in self.actors
            ),
        )
