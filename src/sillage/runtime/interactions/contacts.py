"""S10 contact patches against world rigid bodies and static architecture/prop colliders."""

import json


def _has_enabled_rigid_ancestor(prim):
    from pxr import UsdPhysics

    cur = prim.GetParent()
    while cur and cur.GetPath() != "/":
        if (
            cur.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdPhysics.RigidBodyAPI(cur).GetRigidBodyEnabledAttr().Get()
            is not False
        ):
            return True
        cur = cur.GetParent()
    return False


class PairLog:
    def __init__(self, path, robot):
        from pxr import UsdPhysics

        self.env = robot.env
        self.filters = []
        for p in self.env.sim.stage.Traverse():
            if not p.IsActive():
                continue
            name = str(p.GetPath())
            if not name.startswith("/World/CompiledWorld/"):
                continue
            is_rigid = (
                p.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
                is not False
            )
            is_static_collider = (
                not is_rigid
                and p.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                is not False
                and not _has_enabled_rigid_ancestor(p)
            )
            if is_rigid or is_static_collider:
                self.filters.append(name)
        self.names = robot.contacts.body_names
        pattern = "/World/envs/env_0/Robot/(" + "|".join(self.names) + ")"
        self.view = (
            robot.contacts._physics_sim_view.create_rigid_contact_view(
                pattern, filter_patterns=self.filters, max_contact_data_count=4096
            )
            if self.filters
            else None
        )
        print(
            "Contact view",
            len(self.filters),
            self.view.sensor_count if self.view else 0,
            self.view.filter_count if self.view else 0,
            flush=True,
        )
        if self.view is not None:
            assert self.view.sensor_count == len(
                self.names
            ) and self.view.filter_count == len(self.filters)
        self.file = path.open("x")
        self.count = self.tick = 0
        self.touched = set()
        self._pending = []
        self._pending_touched = set()
        self.error = None
        self.env.m3_pairs = self

    def record(self):
        if self.view is None or self.tick <= 0:
            return
        import torch

        dt = self.env.physics_dt
        force, point, normal, _, counts, starts = self.view.get_contact_data(dt)
        ij = torch.nonzero(counts)
        if not len(ij):
            return
        i, j = ij.T
        spans = torch.stack((i, j, counts[i, j], starts[i, j]), 1).tolist()
        ids = [k for _, _, n, s in spans for k in range(s, s + n)]
        patches = iter(
            torch.cat(
                (point[ids], normal[ids], force[ids].reshape(-1, 1) * dt), 1
            ).tolist()
        )
        for a, b, n, _ in spans:
            for _ in range(n):
                data = next(patches)
                if data[6] <= 0:
                    continue
                self._pending.append(
                    json.dumps(
                        dict(
                            policy_tick=self.tick,
                            physics_tick=(self.tick - 1) * self.env.cfg.decimation
                            + len(self.env.m3_substeps),
                            actors=[self.names[a], self.filters[b]],
                            point_m=data[:3],
                            normal=data[3:6],
                            normal_impulse_ns=data[6],
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                self._pending_touched.add(self.filters[b])

    def commit(self):
        if self._pending:
            self.file.writelines(self._pending)
            self.count += len(self._pending)
            self.touched.update(self._pending_touched)
            self._pending.clear()
            self._pending_touched.clear()

    def discard(self):
        self._pending.clear()
        self._pending_touched.clear()

    def close(self):
        self.commit()
        self.env.m3_pairs = None
        self.file.close()
