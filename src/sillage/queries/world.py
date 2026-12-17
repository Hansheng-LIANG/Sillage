"""Queries use the composed world and current state; segmentation uses renderer instance IDs."""

from sillage.specs.manifest import WorldManifest
from pxr import Usd, UsdGeom
import numpy as np


class WorldQueries:
    def __init__(self, env):
        self.env = env
        self.manifest = WorldManifest.load(env.directory / "world_manifest.json")
        self.index = {o.object_id: o for o in self.manifest.objects}

    def rooms(self):
        return self.env.spec.structure.rooms

    def room_at(self, x, y, z):
        """Return the room_id containing world point (x, y, z), checking both elevation and polygon."""
        from sillage.worldgen.compiler.geometry import outline
        from sillage.specs.structure import contains

        matches = []
        for r in self.env.spec.structure.rooms:
            if not (r.elevation_z - 0.15 <= z <= r.elevation_z + r.ceiling_height + 0.15):
                continue
            if contains(outline(r), float(x), float(y)):
                matches.append((abs(z - r.elevation_z), r.room_id))
        if matches:
            matches.sort()
            return matches[0][1]
        return None

    def graph(self):
        return {r.room_id: r.neighbors for r in self.manifest.rooms}

    def objects(self, room=None, category=None):
        return [
            o
            for o in self.index.values()
            if (room is None or room == o.room_id)
            and (category is None or category == o.category)
        ]

    def _world_root(self):
        from sillage.runtime.world_state import world_root_path

        return world_root_path(self.env)

    def _has_gpu_backend(self):
        from sillage.runtime.world_state import has_gpu_tensor_backend

        return has_gpu_tensor_backend(self.env)

    def agent_pose(self, agent_id=None):
        agents = getattr(self.env, "agents", {})
        agent = agents[agent_id] if agent_id is not None else self.env.adapter
        if agent is None:
            raise KeyError("No agent mounted")
        tel = agent.telemetry()
        return {"xyz": list(tel.root_pos_w), "quat_wxyz": list(tel.root_quat_wxyz)}

    def agent_room(self, agent_id=None):
        xyz = self.agent_pose(agent_id)["xyz"]
        return self.room_at(*xyz)

    def pose(self, key):
        path = self.index[key].prim_path
        if self._world_root() == "/World/CompiledWorld":
            path = path.replace("/World/", "/World/CompiledWorld/", 1)
        return self.transform(path)

    def transform(self, path):
        from pxr import Gf, UsdPhysics

        prim = self.env.stage.GetPrimAtPath(path)
        if not prim:
            raise KeyError(path)
        authored = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        if not self._has_gpu_backend():
            return authored
        owner = prim
        while owner and owner.GetPath() != "/":
            if (
                owner.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(owner).GetRigidBodyEnabledAttr().Get()
                is not False
            ):
                break
            owner = owner.GetParent()
        else:
            owner = None
        if owner is None or not str(owner.GetPath()).startswith(
            "/World/CompiledWorld/"
        ):
            return authored
        from sillage.runtime.world_state import tensor_view

        values = (
            tensor_view(self.env, str(owner.GetPath()))
            .get_transforms()[0]
            .cpu()
            .tolist()
        )
        rotation = Gf.Quatd(values[6], Gf.Vec3d(*values[3:6])).GetNormalized()
        owner_authored = UsdGeom.Xformable(owner).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        sx = owner_authored.GetRow3(0).GetLength()
        sy = owner_authored.GetRow3(1).GetLength()
        sz = owner_authored.GetRow3(2).GetLength()
        live_owner = (
            Gf.Matrix4d().SetScale(Gf.Vec3d(sx, sy, sz))
            * Gf.Matrix4d(1.0).SetRotate(rotation).SetTranslateOnly(Gf.Vec3d(*values[:3]))
        )
        if owner == prim:
            return live_owner
        return authored * owner_authored.GetInverse() * live_owner

    def authored_supports(self):
        return {
            o.object_id: o.attributes["supported_by"]
            for o in self.objects()
            if o.attributes.get("supported_by")
        }

    def floor_height(self, x, y, below=float("inf")):
        """Highest architectural support under a world point, including cutouts and ramps."""
        from sillage.runtime.stage_paths import (
            iter_loaded_arch_roots,
            loaded_floor_signature,
        )
        from sillage.verification.audit import colliders

        root = self._world_root()
        cur_sig = loaded_floor_signature(self.env.stage, root)
        if not hasattr(self, "_surfaces") or getattr(self, "_surfaces_sig", None) != cur_sig:
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            self._surfaces = []
            self._surfaces_sig = cur_sig
            for arch_root in iter_loaded_arch_roots(self.env.stage, root):
                for prim in colliders(arch_root):
                    name = prim.GetName()
                    pstr = str(prim.GetPath())
                    if "/Architecture/" not in pstr:
                        continue
                    if not (
                        "/Floor" in pstr
                        or "Step_" in name
                        or name in ("MidLanding", "Landing", "Ramp")
                    ):
                        continue
                    if not prim.IsA(UsdGeom.Mesh):
                        continue
                    vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
                    world = np.array(cache.GetLocalToWorldTransform(prim))
                    self._surfaces.append((lo, hi, np.linalg.inv(world)))
        hits = []
        for lo, hi, inv in self._surfaces:
            if abs(inv[2, 2]) < 1e-8:
                continue
            p = np.array([x, y, 0, 1]) @ inv
            z = (hi[2] - p[2]) / inv[2, 2]
            if z > below + 1e-6:
                continue
            local = p[:2] + z * inv[2, :2]
            if (lo[:2] - 1e-6 <= local).all() and (local <= hi[:2] + 1e-6).all():
                hits.append(float(z))
        return max(hits, default=None)

    def visible(self, instance_image, id_to_prim):
        out = {}
        for value, count in zip(*np.unique(instance_image, return_counts=True)):
            path = id_to_prim.get(int(value), "").replace(
                "/World/CompiledWorld/", "/World/"
            )
            for o in self.objects():
                if path == o.prim_path or path.startswith(o.prim_path + "/"):
                    out[o.object_id] = out.get(o.object_id, 0) + int(count)
        return out

    @staticmethod
    def occlusion(visible_pixels, isolated_pixels):
        if isolated_pixels <= 0:
            return None
        return 1 - min(1, visible_pixels / isolated_pixels)

    def door_angle(self, opening_id):
        import math

        from sillage.runtime.stage_paths import find_door_prims

        root = self._world_root()
        leaf, hinge = find_door_prims(self.env.stage, opening_id, root)
        if not leaf or not leaf.IsValid():
            raise KeyError(opening_id)
        mat = self.transform(str(leaf.GetPath()))
        yaw_deg = math.degrees(math.atan2(mat[0][1], mat[0][0]))
        closed_deg = float(leaf.GetCustomDataByKey("closed_yaw_deg") or 0.0)
        ang = ((yaw_deg - closed_deg + 180.0) % 360.0) - 180.0
        if getattr(self.env, "_stage_only", False) and abs(ang) < 1e-3 and hinge is not None and hinge.IsValid():
            from pxr import UsdPhysics

            drive = UsdPhysics.DriveAPI.Get(hinge, "angular")
            if drive and drive.GetTargetPositionAttr().HasAuthoredValue():
                ang = float(drive.GetTargetPositionAttr().Get())
        return ang

    def event_log(self, key=None):
        return [
            dict(row)
            for row in self.env.scheduler.log
            if key is None or key == row["id"]
        ]

    def contacts(self, peak=False):
        sensor = getattr(self.env.adapter, "contacts", None)
        if sensor is None:
            raise RuntimeError("This run has no contact sensor")
        if peak and getattr(sensor.data, "net_forces_w_history", None) is not None:
            hist = sensor.data.net_forces_w_history[0].detach().cpu().numpy()
            norms = np.linalg.norm(hist, axis=-1)
            idx = np.argmax(norms, axis=0)
            return {
                name: hist[idx[i], i].tolist()
                for i, name in enumerate(sensor.body_names)
            }
        return dict(
            zip(sensor.body_names, sensor.data.net_forces_w[0].detach().cpu().tolist())
        )

    def clearance(self, x, y, z, *, live=False, radius=0.26, height=1.72):
        from sillage.runtime.stage_paths import has_streaming_floors
        from sillage.worldgen.navigation.occupancy import Grid

        if not hasattr(self, "grids"):
            self.grids = {}
        elevations = sorted({r.elevation_z for r in self.env.spec.structure.rooms})
        z_snap = min(elevations, key=lambda e: abs(e - z)) if elevations else z
        if abs(z_snap - z) <= 0.15:
            z = z_snap

        def _offline_unloaded_clearance() -> dict:
            from sillage.specs.structure import contains
            from sillage.worldgen.compiler.geometry import outline
            from sillage.worldgen.navigation.traversability3d import (
                classify_point_3d,
                point_in_floor_cutout,
            )

            fx, fy, fz = float(x), float(y), float(z)
            cand_rooms = [
                r
                for r in self.env.spec.structure.rooms
                if abs(float(r.elevation_z) - fz) <= 0.25 and contains(outline(r), fx, fy)
            ]
            if not cand_rooms:
                return dict(free=False, radius=radius, height=height, resolution=0.05)
            rm = cand_rooms[0]
            if point_in_floor_cutout(self.env.spec, rm, fx, fy, margin_m=min(float(radius), 0.12)):
                return dict(free=False, radius=radius, height=height, resolution=0.05)
            fl_objs = [
                o
                for o in self.env._get_offline_query().manifest.objects
                if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < fz + float(rm.ceiling_height)
            ]
            tier, _, hr = classify_point_3d(
                fx,
                fy,
                fz,
                fl_objs,
                standing_height_m=float(height),
                radius_m=float(radius),
            )
            return dict(
                free=(tier == "clear" and hr >= float(height) - 1e-3),
                radius=radius,
                height=height,
                resolution=0.05,
            )

        if live:
            try:
                grid = Grid(
                    self.env.stage,
                    z,
                    radius=radius,
                    height=height,
                    transform=self.transform if self._has_gpu_backend() else None,
                )
            except ValueError:
                if has_streaming_floors(self.env.stage, self._world_root()):
                    return _offline_unloaded_clearance()
                raise
        else:
            if z not in self.grids:
                npz_path = self.env.directory / f"walkable_{z:g}.npz"
                if npz_path.is_file():
                    self.grids[z] = Grid.load(npz_path)
                else:
                    try:
                        self.grids[z] = Grid(self.env.stage, z)
                    except ValueError:
                        if has_streaming_floors(self.env.stage, self._world_root()):
                            if (radius, height) != (0.26, 1.72):
                                raise ValueError("Non-default footprint requires live=True") from None
                            return _offline_unloaded_clearance()
                        raise
            grid = self.grids[z]
            if (radius, height) != (grid.radius, grid.height):
                raise ValueError("Non-default footprint requires live=True")
        cell = grid.cell((x, y))
        return dict(
            free=grid.safe(cell),
            radius=grid.radius,
            height=grid.height,
            resolution=grid.res,
        )
