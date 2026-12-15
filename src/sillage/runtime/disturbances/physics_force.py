"""Apply link- or world-frame wrenches and explicitly clear expired commands."""

import math


class PhysicsForceController:
    def __init__(self, spec):
        self.events = [
            e
            for e in spec.disturbances.physics_forces
            if e.kind in ("base_impulse", "sustained_wind")
        ]
        self.previous = set()
        self.writes = []

    def clear_all(self, robot, device, body_ids=None):
        import torch

        targets = sorted(self.previous if body_ids is None else set(body_ids))
        if not targets or robot is None:
            self.previous.clear()
            return
        zero = torch.zeros((1, 1, 3), dtype=torch.float32, device=device)
        for i in targets:
            ids = torch.tensor([i], device=device, dtype=torch.int32)
            if hasattr(robot, "permanent_wrench_composer"):
                robot.permanent_wrench_composer.set_forces_and_torques(
                    zero, zero, body_ids=ids, is_global=False
                )
            else:
                robot.set_external_force_and_torque(
                    zero, zero, body_ids=ids, is_global=False
                )
        if body_ids is None:
            self.previous.clear()
        else:
            self.previous.difference_update(targets)

    def step_wrench(self, robot, sim_time_s, device, *, robot_xyz=None):
        import torch

        groups = {}
        for e in self.events:
            if e.trigger_time_s is None:
                continue
            dt = sim_time_s - e.trigger_time_s
            if not 0 <= dt < e.duration_s - 1e-9:
                continue
            if robot_xyz is not None and e.bounds_xy is not None:
                rx, ry, rz = robot_xyz
                (x0, y0), (x1, y1) = e.bounds_xy
                if not (x0 <= rx <= x1 and y0 <= ry <= y1):
                    continue
                if e.bounds_z is not None and not (e.bounds_z[0] <= rz <= e.bounds_z[1]):
                    continue
            i = robot.body_names.index(e.body) if e.body else 0
            groups.setdefault(i, []).append(e)
        active = []
        self.writes = []
        for i in sorted(self.previous | set(groups)):
            events = groups.get(i, [])
            frames = {(e.frame, e.point) for e in events}
            if len(frames) > 1:
                raise ValueError(
                    "Simultaneous wrenches on one link must use the same frame and application point"
                )
            frame, point = next(iter(frames), ("body", None))
            f = [0.0, 0.0, 0.0]
            torque = [0.0, 0.0, 0.0]
            for e in events:
                scale = (
                    math.sin(math.pi * (sim_time_s - e.trigger_time_s) / e.duration_s)
                    if e.profile == "sine"
                    else 1.0
                )
                for k in range(3):
                    f[k] += scale * e.force_n[k]
                    torque[k] += scale * e.torque_nm[k]

            def tensor(v):
                return torch.tensor([[v]], dtype=torch.float32, device=device)

            args = dict(
                body_ids=torch.tensor([i], device=device, dtype=torch.int32),
                is_global=frame == "world",
            )
            if point is not None:
                args["positions"] = tensor(point)
            if hasattr(robot, "permanent_wrench_composer"):
                robot.permanent_wrench_composer.set_forces_and_torques(
                    tensor(f), tensor(torque), **args
                )
            else:
                robot.set_external_force_and_torque(tensor(f), tensor(torque), **args)
            self.writes.append(
                dict(
                    t=sim_time_s,
                    body=i,
                    frame=frame,
                    point=point,
                    force=f,
                    torque=torque,
                )
            )
            active.extend("force:" + e.event_id for e in events)
        self.previous = set(groups)
        return active
