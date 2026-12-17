"""SimLife-inspired autonomous behavior engine with spatial handoff and persistent side effects (M9).

Modularized into:
  - `resources.py`: `HumanProfile`, `ActivitySpec`, `EvolutionRule`, `ResourceSlot`, `ResourceLedger`
  - `snapshot_export.py`: physics-grounded `export_snapshot_as_world_spec`
  - `offline_sim.py`: `OfflineActorState`, `run_offline_simlife`
  - `behavior_system.py`: `BehaviorEngine`, `attach_simlife_behaviors`, and compatibility re-exports.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math
from typing import Any, Sequence

from sillage.runtime.actors.offline_sim import OfflineActorState, run_offline_simlife
from sillage.runtime.actors.resources import (
    ActivitySpec,
    EvolutionRule,
    HumanProfile,
    ResourceLedger,
    ResourceSlot,
)
from sillage.runtime.actors.snapshot_export import export_snapshot_as_world_spec
from sillage.specs.structure import contains
from sillage.specs.world_spec import PropSpec, RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.modular.geometry_utils import (
    door_sweep_clearance_ok,
    footprint_inside_polygon,
)

__all__ = [
    "ActivitySpec",
    "BehaviorEngine",
    "EvolutionRule",
    "HumanProfile",
    "OfflineActorState",
    "ResourceLedger",
    "ResourceSlot",
    "attach_hospital_simlife_behaviors",
    "attach_simlife_behaviors",
    "export_snapshot_as_world_spec",
    "run_offline_simlife",
]


def _prop_origin_z_offset(prop: PropSpec | None, prim: Any = None) -> float:
    """Return local origin Z offset above floor bottom Z (matches `compiler/props.py`)."""
    if prim is not None and prim.IsValid():
        val = prim.GetCustomDataByKey("origin_z_offset")
        if val is not None:
            return float(val)
        # Detect legacy procedural Mesh boxes whose local vertices are centered at Z=0
        try:
            from pxr import UsdGeom

            if prim.IsA(UsdGeom.Mesh) and not prim.GetChild("Normalize"):
                pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if pts:
                    z_min = min(float(p[2]) for p in pts)
                    if z_min < -0.01:
                        return -z_min + 0.002
        except Exception:
            pass
    if prop is not None:
        is_proc = bool(prop.attributes.get("procedural")) or (
            prop.asset_id is None and prop.attributes.get("size_xyz") is not None
        )
        if is_proc and not prop.attributes.get("component_furniture"):
            sz = prop.attributes.get("size_xyz", [0.5, 0.5, 0.8])
            return float(sz[2]) * 0.5 + 0.002
    return 0.0


class BehaviorEngine:
    """Executes SimLife activities, spatial resource handoffs, and snapshot-reversible side effects."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.rooms_by_id: dict[str, RoomSpec] = {r.room_id: r for r in spec.structure.rooms}

        # ONLY actuable hinged doors (`door_mode == "closed_pushable"`) may be driven or logged
        self.actuable_door_ids: set[str] = {
            op.opening_id
            for op in spec.structure.openings
            if op.door_mode == "closed_pushable" and "exterior" not in op.connects
        }
        self.openings_by_room: dict[str, list[str]] = {}
        for op in spec.structure.openings:
            if op.opening_id not in self.actuable_door_ids:
                continue
            for rid in op.connects:
                self.openings_by_room.setdefault(rid, []).append(op.opening_id)

        self.ledger = ResourceLedger(spec)
        self.profiles: dict[str, HumanProfile] = {}
        self.activity_queues: dict[str, list[dict[str, Any]]] = {}
        self.activity_index: dict[str, int] = {}
        self.active_holds: dict[str, str] = {}
        self.last_stop_counts: dict[str, int] = {}
        self.actor_last_room: dict[str, str | None] = {}

        # Persistent environmental state deltas (L1 -> L2)
        self._initial_door_angles_deg: dict[str, float] = {
            op.opening_id: float(op.initial_angle_deg)
            for op in spec.structure.openings
            if op.opening_id in self.actuable_door_ids
        }
        self.door_angles_deg: dict[str, float] = dict(self._initial_door_angles_deg)
        self._initial_light_factors: dict[str, float] = {
            r.room_id: float(r.attributes["l2_light_factor"])
            for r in spec.structure.rooms
            if "l2_light_factor" in r.attributes
        }
        self._initial_prop_poses: dict[str, dict[str, Any]] = {}
        self._props_by_id: dict[str, PropSpec] = {}
        for p in spec.props:
            self._props_by_id[p.prop_id] = p
            if p.pose_xyz_yaw is not None:
                rm_p = self.rooms_by_id.get(p.room_id)
                self._initial_prop_poses[p.prop_id] = {
                    "xyz": [float(p.pose_xyz_yaw[0]), float(p.pose_xyz_yaw[1]), float(p.pose_xyz_yaw[2])],
                    "yaw_rad": float(p.pose_xyz_yaw[3]),
                    "room_id": p.room_id,
                    "floor_index": rm_p.floor_index if rm_p is not None else 0,
                }

        # Precompute parent-local offsets for supported children so moving a cart moves its cargo
        self._child_local_offsets: dict[str, list[dict[str, Any]]] = {}
        for c in spec.props:
            parent_id = c.parent_prop_id or c.attributes.get("supported_by")
            if not parent_id or c.pose_xyz_yaw is None:
                continue
            parent_p = self._props_by_id.get(str(parent_id))
            if parent_p is None or parent_p.pose_xyz_yaw is None:
                continue
            px0, py0, pz0, pyaw0 = [float(v) for v in parent_p.pose_xyz_yaw]
            cx0, cy0, cz0, cyaw0 = [float(v) for v in c.pose_xyz_yaw]
            dx, dy, dz = cx0 - px0, cy0 - py0, cz0 - pz0
            c0, s0 = math.cos(-pyaw0), math.sin(-pyaw0)
            lx = dx * c0 - dy * s0
            ly = dx * s0 + dy * c0
            self._child_local_offsets.setdefault(str(parent_id), []).append(
                {
                    "prop_id": c.prop_id,
                    "local_xyz": [round(lx, 5), round(ly, 5), round(dz, 5)],
                    "local_yaw": round(cyaw0 - pyaw0, 5),
                }
            )

        self.moved_props: dict[str, dict[str, Any]] = {}
        self.moved_child_props: dict[str, dict[str, Any]] = {}
        self.spawned_surface_items: dict[str, dict[str, Any]] = {}
        self.removed_surface_items: list[dict[str, Any]] = []
        self.light_overrides: dict[str, float] = dict(self._initial_light_factors)
        self.dynamic_spills: dict[str, dict[str, Any]] = {}
        self.activity_log: list[dict[str, Any]] = []
        self.evolution_rules: list[EvolutionRule] = []
        self.enabled: bool = False
        self._item_seq: int = 0
        self._spill_seq: int = 0
        self._door_floor_by_id: dict[str, int] = {}
        for op in spec.structure.openings:
            for cid in op.connects:
                if cid in self.rooms_by_id:
                    self._door_floor_by_id[op.opening_id] = self.rooms_by_id[cid].floor_index
                    break
        self._prop_floor_by_id: dict[str, int] = {
            p.prop_id: self.rooms_by_id[p.room_id].floor_index
            for p in spec.props
            if p.room_id in self.rooms_by_id
        }
        self._pending_floor_door_sync: set[str] = set()
        self._load_embedded_config(spec)

    def _load_embedded_config(self, spec: WorldSpec) -> None:
        cfg = None
        for r in spec.structure.rooms:
            if "m7_behavior_config" in r.attributes:
                cfg = r.attributes["m7_behavior_config"]
                break
        if not cfg:
            return
        self.enabled = True
        for pid, raw_p in cfg.get("profiles", {}).items():
            self.profiles[pid] = HumanProfile(**raw_p)
        for aid, q in cfg.get("activity_queues", {}).items():
            self.activity_queues[aid] = deepcopy(q)
            self.activity_index[aid] = 0
        for raw_r in cfg.get("evolution_rules", []):
            self.evolution_rules.append(EvolutionRule(**raw_r))

    def _prop_footprint_xy(self, prop_id: str) -> tuple[float, float]:
        p = self._props_by_id.get(prop_id)
        if p is not None and p.attributes.get("size_xyz"):
            sz = p.attributes["size_xyz"]
            return (max(0.42, float(sz[0]) + 0.08), max(0.42, float(sz[1]) + 0.08))
        return (0.76, 0.60)

    def _is_valid_cart_pose(
        self,
        rm: RoomSpec,
        px: float,
        py: float,
        yaw_rad: float,
        prop_id: str,
    ) -> bool:
        """Verify a movable prop's footprint clears room walls, door sweeps, and other props in `rm`."""
        fx, fy = self._prop_footprint_xy(prop_id)
        if not footprint_inside_polygon(outline(rm), px, py, fx, fy, yaw_rad, wall_margin_m=0.18):
            return False
        if not door_sweep_clearance_ok(
            self.spec.structure.openings, rm.room_id, px, py, fx, fy, yaw_rad, extra_margin_m=0.22
        ):
            return False
        my_rad = 0.5 * max(fx, fy)
        for p in self.spec.props:
            if p.prop_id == prop_id or p.parent_prop_id or p.attributes.get("supported_by"):
                continue
            p_room = self.moved_props[p.prop_id]["room_id"] if p.prop_id in self.moved_props else p.room_id
            p_rm_obj = self.rooms_by_id.get(p_room)
            if p_rm_obj is not None and p_rm_obj.floor_index != rm.floor_index:
                continue
            p_xyz = (
                self.moved_props[p.prop_id]["xyz"]
                if p.prop_id in self.moved_props
                else (list(p.pose_xyz_yaw[:3]) if p.pose_xyz_yaw else None)
            )
            if not p_xyz:
                continue
            sz = p.attributes.get("size_xyz", [0.8, 0.8, 0.8])
            min_sep = 0.5 * math.hypot(float(sz[0]), float(sz[1])) + my_rad + 0.18
            if math.hypot(px - float(p_xyz[0]), py - float(p_xyz[1])) < min_sep:
                return False
        return True

    def _find_clean_park_xyz(
        self,
        rm: RoomSpec,
        base_x: float,
        base_y: float,
        yaw_rad: float,
        prop_id: str,
    ) -> list[float] | None:
        fz = round(float(rm.elevation_z) + 0.002, 4)
        offsets = [
            (0.0, 0.0), (0.65, 0.0), (-0.65, 0.0), (0.0, 0.65), (0.0, -0.65),
            (0.9, 0.5), (-0.9, 0.5), (0.9, -0.5), (-0.9, -0.5),
            (1.3, 0.0), (-1.3, 0.0), (0.0, 1.2), (0.0, -1.2),
        ]
        for dx, dy in offsets:
            cx, cy = round(base_x + dx, 4), round(base_y + dy, 4)
            if self._is_valid_cart_pose(rm, cx, cy, yaw_rad, prop_id):
                return [cx, cy, fz]
        return None

    def _room_at(self, x: float, y: float, z: float) -> RoomSpec | None:
        best = None
        for r in self.spec.structure.rooms:
            if not (r.elevation_z - 0.3 <= z <= r.elevation_z + r.ceiling_height + 0.15):
                continue
            if contains(outline(r), x, y):
                cand = (abs(z - r.elevation_z), r)
                if best is None or cand[0] < best[0]:
                    best = cand
        return best[1] if best else None

    def measure_door_states_usd(
        self, stage: Any, world_root: str = "/World"
    ) -> dict[str, dict[str, Any]]:
        """Return separate true geometric leaf angle (`measured_deg`), drive target (`target_deg`), and source (V02)."""
        states: dict[str, dict[str, Any]] = {}
        if stage is None:
            for oid, ang in self.door_angles_deg.items():
                states[oid] = {"measured_deg": round(float(ang), 2), "target_deg": round(float(ang), 2), "source": "software_state"}
            return states
        try:
            from pxr import Usd, UsdGeom, UsdPhysics

            from sillage.runtime.stage_paths import find_door_prims

            for oid in sorted(self.actuable_door_ids):
                leaf, hinge = find_door_prims(
                    stage,
                    oid,
                    world_root,
                    floor_index=self._door_floor_by_id.get(oid),
                )
                if not (leaf and leaf.IsValid() and hinge and hinge.IsValid() and hinge.IsA(UsdPhysics.RevoluteJoint)):
                    continue
                mat = UsdGeom.Xformable(leaf).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                yaw_deg = math.degrees(math.atan2(float(mat[0][1]), float(mat[0][0])))
                closed_deg = float(leaf.GetCustomDataByKey("closed_yaw_deg") or 0.0)
                geom_ang = round(((yaw_deg - closed_deg + 180.0) % 360.0) - 180.0, 2)
                drive = UsdPhysics.DriveAPI.Get(hinge, "angular")
                target_deg: float | None = None
                if drive and drive.GetTargetPositionAttr().HasAuthoredValue():
                    target_deg = round(float(drive.GetTargetPositionAttr().Get()), 2)
                locked = False
                if leaf.HasAPI(UsdPhysics.RigidBodyAPI):
                    rb = UsdPhysics.RigidBodyAPI(leaf)
                    if rb.GetKinematicEnabledAttr().Get() or rb.GetRigidBodyEnabledAttr().Get() is False:
                        locked = True
                states[oid] = {
                    "measured_deg": geom_ang,
                    "target_deg": target_deg,
                    "locked": locked,
                    "source": "geometry",
                }
        except Exception:
            for oid, ang in self.door_angles_deg.items():
                states[oid] = {"measured_deg": round(float(ang), 2), "target_deg": round(float(ang), 2), "source": "software_state"}
        return states

    def measure_door_angles_usd(
        self,
        stage: Any,
        world_root: str = "/World",
        *,
        allow_drive_target_fallback: bool = True,
    ) -> dict[str, float]:
        """Measure opening angles (deg) of hinged doors from USD.

        When `allow_drive_target_fallback=False`, returns strictly the geometric leaf angle (never drive target, V02).
        Locked/kinematic leaves never fall back to drive target.
        """
        if stage is None:
            return dict(self.door_angles_deg)
        states = self.measure_door_states_usd(stage, world_root=world_root)
        measured: dict[str, float] = {}
        for oid, st in states.items():
            ang = float(st["measured_deg"])
            if (
                allow_drive_target_fallback
                and not st.get("locked")
                and abs(ang) < 1e-3
                and st.get("target_deg") is not None
                and oid in self.door_angles_deg
            ):
                ang = float(st["target_deg"])
            measured[oid] = round(ang, 2)
        return measured

    def set_door_angle_usd(
        self,
        stage: Any,
        opening_id: str,
        angle_deg: float,
        *,
        world_root: str = "/World",
    ) -> bool:
        """Public API to actuate a hinged door across monolithic and streaming per-floor USD stages."""
        return self._apply_door_usd(stage, world_root, opening_id, angle_deg)

    def _apply_door_usd(self, stage: Any, world_root: str, opening_id: str, angle_deg: float) -> bool:
        """Drive an actuable hinged door across monolithic and streaming per-floor payloads."""
        if opening_id not in self.actuable_door_ids:
            return False
        clamped = round(max(-105.0, min(105.0, float(angle_deg))), 2)
        if stage is None:
            self.door_angles_deg[opening_id] = clamped
            return True
        try:
            from pxr import UsdPhysics

            from sillage.runtime.stage_paths import (
                find_door_prims,
                has_streaming_floors,
                is_floor_loaded,
            )

            fl_idx = self._door_floor_by_id.get(opening_id)
            leaf, joint = find_door_prims(stage, opening_id, world_root, floor_index=fl_idx)
            if not (leaf and leaf.IsValid() and joint and joint.IsValid() and joint.IsA(UsdPhysics.RevoluteJoint)):
                if fl_idx is not None and has_streaming_floors(stage, world_root) and not is_floor_loaded(stage, fl_idx, world_root):
                    self.door_angles_deg[opening_id] = clamped
                    self._pending_floor_door_sync.add(opening_id)
                    return True
                return False
            drive = UsdPhysics.DriveAPI.Get(joint, "angular")
            if not drive:
                return False
            if not drive.GetTargetPositionAttr().HasAuthoredValue():
                drive.CreateTargetPositionAttr(clamped)
            drive.GetStiffnessAttr().Set(80.0)
            drive.GetTargetPositionAttr().Set(clamped)
            self.door_angles_deg[opening_id] = clamped
            self._pending_floor_door_sync.discard(opening_id)
            return True
        except Exception:
            return False

    def sync_loaded_floors_usd(self, stage: Any, world_root: str = "/World") -> None:
        """Re-apply any deferred door angles onto newly loaded streaming floor payloads."""
        if stage is None or not self._pending_floor_door_sync:
            return
        for oid in list(self._pending_floor_door_sync):
            if oid in self.door_angles_deg:
                self._apply_door_usd(stage, world_root, oid, self.door_angles_deg[oid])

    def _apply_prop_pose_usd(
        self,
        stage: Any,
        world_root: str,
        prop_id: str,
        xyz: list[float],
        yaw_rad: float,
    ) -> None:
        """Move prop prim in USD, keeping dynamic rigid bodies upright with zeroed velocities."""
        if stage is None:
            return
        try:
            from pxr import Gf, UsdGeom, UsdPhysics

            from sillage.runtime.stage_paths import find_prop_prim

            prim = find_prop_prim(
                stage,
                prop_id,
                world_root,
                floor_index=self._prop_floor_by_id.get(prop_id),
            )
            if not prim or not prim.IsValid():
                return
            z_off = _prop_origin_z_offset(self._props_by_id.get(prop_id), prim)
            tx, ty, tz = float(xyz[0]), float(xyz[1]), float(xyz[2]) + z_off
            xf = UsdGeom.Xformable(prim)
            ops = xf.GetOrderedXformOps()
            wrote_t = False
            wrote_r = False
            half = 0.5 * float(yaw_rad)
            qw, qz = math.cos(half), math.sin(half)
            for op in ops:
                ot = op.GetOpType()
                if ot == UsdGeom.XformOp.TypeTranslate:
                    op.Set(Gf.Vec3d(tx, ty, tz))
                    wrote_t = True
                elif ot == UsdGeom.XformOp.TypeOrient:
                    tname = str(op.GetAttr().GetTypeName())
                    if "quatd" in tname:
                        op.Set(Gf.Quatd(qw, 0.0, 0.0, qz))
                    else:
                        op.Set(Gf.Quatf(qw, 0.0, 0.0, qz))
                    wrote_r = True
                elif ot == UsdGeom.XformOp.TypeRotateZ:
                    op.Set(float(math.degrees(yaw_rad)))
                    wrote_r = True
            if not wrote_t:
                xf.MakeMatrixXform().Set(
                    Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw_rad)))
                    * Gf.Matrix4d().SetTranslate(Gf.Vec3d(tx, ty, tz))
                )
            elif not wrote_r and abs(yaw_rad) > 1e-5:
                xf.AddRotateZOp().Set(float(math.degrees(yaw_rad)))
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rb = UsdPhysics.RigidBodyAPI(prim)
                vel_attr = rb.GetVelocityAttr()
                if vel_attr:
                    vel_attr.Set(Gf.Vec3f(0.0, 0.0, 0.0))
                ang_attr = rb.GetAngularVelocityAttr()
                if ang_attr:
                    ang_attr.Set(Gf.Vec3f(0.0, 0.0, 0.0))
        except Exception:
            pass

    def _apply_surface_item_usd(self, stage: Any, world_root: str, item: dict[str, Any], visible: bool, *, remove: bool = False) -> None:
        if stage is None:
            return
        try:
            from pxr import Gf, UsdGeom

            from sillage.runtime.stage_paths import (
                find_prop_prim,
                floor_stage_prefix,
                has_streaming_floors,
                is_floor_loaded,
            )

            rm = self.rooms_by_id.get(str(item.get("room_id") or ""))
            fl_idx = rm.floor_index if rm is not None else None
            if fl_idx is not None and has_streaming_floors(stage, world_root) and not is_floor_loaded(stage, fl_idx, world_root):
                return
            pref = floor_stage_prefix(stage, fl_idx, world_root)
            path = f"{pref}/Props/{item['prop_id']}"
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                prim = find_prop_prim(stage, str(item["prop_id"]), world_root, floor_index=fl_idx)
            if visible:
                props_container = f"{pref}/Props"
                if not stage.GetPrimAtPath(props_container):
                    UsdGeom.Xform.Define(stage, props_container)
                sz = item["size_xyz"]
                px, py, pz = item["pose_xyz"]
                yaw_deg = math.degrees(float(item.get("yaw_rad", 0.0)))
                target_t = Gf.Vec3d(float(px), float(py), float(pz) + float(sz[2]) * 0.5)
                if not prim or not prim.IsValid():
                    cube = UsdGeom.Cube.Define(stage, path)
                    cube.CreateSizeAttr(1.0)
                    xf = UsdGeom.Xformable(cube.GetPrim())
                    xf.AddTranslateOp().Set(target_t)
                    xf.AddRotateZOp().Set(yaw_deg)
                    xf.AddScaleOp().Set(Gf.Vec3f(float(sz[0]), float(sz[1]), float(sz[2])))
                else:
                    UsdGeom.Imageable(prim).MakeVisible()
                    xf = UsdGeom.Xformable(prim)
                    for op in xf.GetOrderedXformOps():
                        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                            op.Set(target_t)
                        elif op.GetOpType() == UsdGeom.XformOp.TypeRotateZ:
                            op.Set(yaw_deg)
            elif prim and prim.IsValid():
                if remove and prim.GetName().startswith("live_item_"):
                    if not stage.RemovePrim(prim.GetPath()):
                        UsdGeom.Imageable(prim).MakeInvisible()
                else:
                    UsdGeom.Imageable(prim).MakeInvisible()
        except Exception:
            pass

    def _sync_children_of_parent(
        self,
        stage: Any,
        world_root: str,
        parent_id: str,
        parent_xyz: list[float],
        parent_yaw_rad: float,
        parent_room_id: str,
        parent_floor_index: int,
        moved_by: str,
        sim_time_s: float,
    ) -> None:
        queue: list[tuple[str, list[float], float]] = [(parent_id, list(parent_xyz), float(parent_yaw_rad))]
        visited: set[str] = {parent_id}
        while queue:
            cur_pid, cur_xyz, cur_yaw = queue.pop(0)
            c_y, s_y = math.cos(cur_yaw), math.sin(cur_yaw)

            for child in self._child_local_offsets.get(cur_pid, ()):
                cid = child["prop_id"]
                if cid in visited:
                    continue
                visited.add(cid)
                lx, ly, lz = child["local_xyz"]
                wx = round(cur_xyz[0] + lx * c_y - ly * s_y, 4)
                wy = round(cur_xyz[1] + lx * s_y + ly * c_y, 4)
                wz = round(cur_xyz[2] + lz, 4)
                wyaw = round(cur_yaw + float(child["local_yaw"]), 4)
                self.moved_child_props[cid] = {
                    "xyz": [wx, wy, wz],
                    "yaw_rad": wyaw,
                    "room_id": parent_room_id,
                    "floor_index": parent_floor_index,
                    "parent_prop_id": cur_pid,
                    "moved_by": moved_by,
                    "t": round(sim_time_s, 3),
                }
                self._apply_prop_pose_usd(stage, world_root, cid, [wx, wy, wz], wyaw)
                queue.append((cid, [wx, wy, wz], wyaw))

            for irec in self.spawned_surface_items.values():
                if irec.get("parent_prop_id") != cur_pid:
                    continue
                loc_xyz = irec.get("parent_local_xyz")
                if not loc_xyz or len(loc_xyz) != 3:
                    continue
                lx, ly, lz = float(loc_xyz[0]), float(loc_xyz[1]), float(loc_xyz[2])
                wx = round(cur_xyz[0] + lx * c_y - ly * s_y, 4)
                wy = round(cur_xyz[1] + lx * s_y + ly * c_y, 4)
                wz = round(cur_xyz[2] + lz, 4)
                wyaw = round(cur_yaw + float(irec.get("parent_local_yaw", 0.0)), 4)
                irec["pose_xyz"] = [wx, wy, wz]
                irec["yaw_rad"] = wyaw
                irec["room_id"] = parent_room_id
                self._apply_surface_item_usd(stage, world_root, irec, visible=True)

    def _apply_light(self, stage: Any, lighting_ctrl: Any, room_id: str, factor: float) -> None:
        self.light_overrides[room_id] = round(float(factor), 3)
        if lighting_ctrl is not None:
            lighting_ctrl.overrides[room_id] = float(factor)
            if stage is not None:
                try:
                    lighting_ctrl.set_room(stage, room_id, float(factor))
                except KeyError:
                    pass

    def _find_free_surface_slot(
        self,
        parent: PropSpec,
        item_size_xyz: Sequence[float],
    ) -> tuple[float, float, float] | None:
        px, py, pz = self._parent_current_xyz(parent)
        p_sz = parent.attributes.get("size_xyz", [0.6, 0.5, 0.8])
        pyaw = float(
            self.moved_props[parent.prop_id]["yaw_rad"]
            if parent.prop_id in self.moved_props
            else (parent.pose_xyz_yaw[3] if parent.pose_xyz_yaw else 0.0)
        )
        ca, sa = abs(math.cos(pyaw)), abs(math.sin(pyaw))
        eff_hx = 0.5 * (float(p_sz[0]) * ca + float(p_sz[1]) * sa)
        eff_hy = 0.5 * (float(p_sz[0]) * sa + float(p_sz[1]) * ca)
        p_h = float(p_sz[2])
        if "support_top_z" in parent.attributes and parent.pose_xyz_yaw is not None:
            rel_h = float(parent.attributes["support_top_z"]) - float(parent.pose_xyz_yaw[2])
            if 0.05 <= rel_h <= p_h + 0.5:
                p_h = rel_h
        top_z = pz + p_h

        ihx = float(item_size_xyz[0]) * 0.5
        ihy = float(item_size_xyz[1]) * 0.5
        max_dx = max(0.0, eff_hx - ihx - 0.02)
        max_dy = max(0.0, eff_hy - ihy - 0.02)

        occupied: list[tuple[float, float, float, float]] = []
        for p in self.spec.props:
            if p.parent_prop_id == parent.prop_id or p.attributes.get("supported_by") == parent.prop_id:
                cur_child_xyz = (
                    self.moved_child_props[p.prop_id]["xyz"]
                    if p.prop_id in self.moved_child_props
                    else (list(p.pose_xyz_yaw[:3]) if p.pose_xyz_yaw else None)
                )
                if cur_child_xyz:
                    osz = p.attributes.get("size_xyz", [0.2, 0.2, 0.2])
                    occupied.append((float(cur_child_xyz[0]), float(cur_child_xyz[1]), float(osz[0]) * 0.5, float(osz[1]) * 0.5))
        for irec in self.spawned_surface_items.values():
            if irec.get("parent_prop_id") == parent.prop_id:
                ip = irec["pose_xyz"]
                isz = irec["size_xyz"]
                occupied.append((float(ip[0]), float(ip[1]), float(isz[0]) * 0.5, float(isz[1]) * 0.5))

        dx_vals = [0.0]
        if max_dx >= 0.06:
            dx_vals.extend([-max_dx * 0.75, max_dx * 0.75, -max_dx * 0.4, max_dx * 0.4, -max_dx, max_dx])
        dy_vals = [0.0]
        if max_dy >= 0.06:
            dy_vals.extend([-max_dy * 0.75, max_dy * 0.75, -max_dy * 0.4, max_dy * 0.4])

        pad = 0.03
        for dy in dy_vals:
            for dx in dx_vals:
                cx, cy = round(px + dx, 4), round(py + dy, 4)
                if all(
                    abs(cx - ox) >= (ihx + ohx + pad) or abs(cy - oy) >= (ihy + ohy + pad)
                    for ox, oy, ohx, ohy in occupied
                ):
                    return (cx, cy, round(top_z, 4))
        return None

    def _find_surface_parent(self, room_id: str, preferred_categories: tuple[str, ...]) -> PropSpec | None:
        for pid, mv in self.moved_props.items():
            if mv["room_id"] == room_id:
                p = self._props_by_id.get(pid)
                if p is not None and p.category in preferred_categories:
                    return p
        for p in self.spec.props:
            if p.room_id == room_id and p.category in preferred_categories:
                return p
        return None

    def _parent_current_xyz(self, parent: PropSpec) -> tuple[float, float, float]:
        if parent.prop_id in self.moved_props:
            mv = self.moved_props[parent.prop_id]["xyz"]
            return (float(mv[0]), float(mv[1]), float(mv[2]))
        if parent.pose_xyz_yaw is not None:
            return (float(parent.pose_xyz_yaw[0]), float(parent.pose_xyz_yaw[1]), float(parent.pose_xyz_yaw[2]))
        rm = self.rooms_by_id[parent.room_id]
        (x0, y0), (x1, y1) = rm.bounds_xy
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1), rm.elevation_z)

    def step(
        self,
        stage: Any,
        sim_time_s: float,
        actor_states: dict[str, Any],
        *,
        lighting_ctrl: Any = None,
        spatial_fields: Any = None,
        world_root: str = "/World",
    ) -> list[str]:
        self.sync_loaded_floors_usd(stage, world_root)
        if not self.enabled:
            return []
        events: list[str] = []

        occupied_rooms: set[str] = set()
        for aid, st in actor_states.items():
            rm = self._room_at(st.x, st.y, st.z)
            cur_rid = rm.room_id if rm else None
            if cur_rid:
                occupied_rooms.add(cur_rid)
            prev_rid = self.actor_last_room.get(aid)
            if cur_rid != prev_rid:
                if cur_rid and self.light_overrides.get(cur_rid, 1.0) < 0.9:
                    self._apply_light(stage, lighting_ctrl, cur_rid, 1.0)
                    events.append(f"behavior:light_on:{cur_rid}:{aid}")
                if cur_rid and prev_rid:
                    for op in self.spec.structure.openings:
                        if op.opening_id in self.actuable_door_ids and set(op.connects) == {cur_rid, prev_rid}:
                            prof = self.profiles.get(aid)
                            ang = prof.leaves_door_open_deg if prof else 60.0
                            if self._apply_door_usd(stage, world_root, op.opening_id, ang):
                                events.append(f"behavior:door_state:{op.opening_id}:{ang:.0f}")
                self.actor_last_room[aid] = cur_rid

            # Escort movable prop smoothly while actor holds it
            held_pid = self.active_holds.get(aid)
            if held_pid and held_pid in self.ledger.slots and self.ledger.slots[held_pid].movable_by_actor:
                if rm is not None and rm.room_type != "stairwell":
                    offset = 0.72
                    px = round(st.x - math.cos(st.yaw_rad) * offset, 4)
                    py = round(st.y - math.sin(st.yaw_rad) * offset, 4)
                    pz = round(float(rm.elevation_z) + 0.002, 4)
                    if self._is_valid_cart_pose(rm, px, py, st.yaw_rad, held_pid):
                        slot = self.ledger.slots[held_pid]
                        slot.current_xyz = [px, py, pz]
                        slot.current_room_id = rm.room_id
                        slot.floor_index = rm.floor_index
                        self.moved_props[held_pid] = {
                            "xyz": [px, py, pz],
                            "yaw_rad": round(float(st.yaw_rad), 4),
                            "room_id": rm.room_id,
                            "floor_index": rm.floor_index,
                            "moved_by": aid,
                            "t": round(sim_time_s, 3),
                        }
                        self._apply_prop_pose_usd(stage, world_root, held_pid, [px, py, pz], st.yaw_rad)
                        self._sync_children_of_parent(
                            stage, world_root, held_pid, [px, py, pz],
                            float(st.yaw_rad), rm.room_id, rm.floor_index, aid, sim_time_s,
                        )

            prev_stops = self.last_stop_counts.get(aid, 0)
            cur_stops = int(getattr(st, "stops_completed", 0))
            if cur_stops > prev_stops:
                self.last_stop_counts[aid] = cur_stops
                ev_list = self._on_actor_stop_reached(
                    aid, st, rm, sim_time_s, stage, lighting_ctrl, spatial_fields, world_root
                )
                events.extend(ev_list)

        _DIMMABLE_ROLES = {
            "clinic_exam", "pharmacy_lab",
            "wet_lab", "meeting_room", "exec_office",
            "study_lounge", "washroom",
            "qc_office", "tool_locker",
            "book_showroom", "fashion_boutique",
            "linen_service", "fitness_lounge",
        }
        for aid, prof in self.profiles.items():
            if not prof.turns_off_light_on_exit:
                continue
            prev_r = self.actor_last_room.get(aid)
            for rid, rm in self.rooms_by_id.items():
                if rm.attributes.get("role") in _DIMMABLE_ROLES and rid not in occupied_rooms:
                    if rid != prev_r and rid not in self.light_overrides and sim_time_s >= 15.0:
                        self._apply_light(stage, lighting_ctrl, rid, 0.22)
                        events.append(f"behavior:light_dim:{rid}")
                        break

        return events

    def _on_actor_stop_reached(
        self,
        actor_id: str,
        st: Any,
        rm: RoomSpec | None,
        sim_time_s: float,
        stage: Any,
        lighting_ctrl: Any,
        spatial_fields: Any,
        world_root: str,
    ) -> list[str]:
        events: list[str] = []
        queue = self.activity_queues.get(actor_id)
        if not queue:
            return events
        idx = self.activity_index.get(actor_id, 0) % len(queue)
        act = queue[idx]
        room_id = rm.room_id if rm is not None else "corridor_f0"
        floor_idx = rm.floor_index if rm is not None else 0

        # If this activity expects a specific room for resource pickup and actor is not yet there,
        # advance only if no deferred pickup is pending; always enforce strict spatial handoff!
        status = "completed"
        acquired_pid: str | None = None
        req_rtype = act.get("required_resource_type")
        advance_queue = True
        if req_rtype and actor_id not in self.active_holds:
            pid, contention = self.ledger.try_acquire(
                req_rtype,
                actor_id,
                sim_time_s,
                preferred_floor=act.get("preferred_floor"),
                specific_prop_id=act.get("specific_prop_id"),
                actor_room_id=room_id,
                actor_floor_index=floor_idx,
                actor_xyz=(float(st.x), float(st.y), float(st.z)),
                require_spatial_handoff=True,
            )
            if pid is not None:
                acquired_pid = pid
                self.active_holds[actor_id] = pid
                events.append(f"behavior:acquire:{actor_id}:{pid}")
            elif contention is not None:
                status = "contended_reordered" if act.get("fallback_activity_id") else "contended_waiting"
                events.append(f"behavior:contention:{actor_id}:{contention['prop_id']}:{status}")
            else:
                # Resource is free in another room; keep waiting/deferring until actor visits that room
                status = "deferred_not_in_room"
                if act.get("wait_for_resource_room", False):
                    advance_queue = False

        if advance_queue:
            self.activity_index[actor_id] = (idx + 1) % len(queue)

        if act.get("release_held_resource") and actor_id in self.active_holds:
            held_pid = self.active_holds.pop(actor_id)
            slot = self.ledger.slots.get(held_pid)
            park_xyz = (
                self._find_clean_park_xyz(rm, st.x, st.y, st.yaw_rad, held_pid)
                if rm is not None
                else None
            )
            if park_xyz is None and slot is not None:
                park_xyz = list(slot.current_xyz)
                park_room = slot.current_room_id
                park_floor = slot.floor_index
            else:
                park_xyz = park_xyz or [
                    round(st.x, 4),
                    round(st.y, 4),
                    round((rm.elevation_z if rm else st.z) + 0.002, 4),
                ]
                park_room = room_id
                park_floor = floor_idx
            self.ledger.release(
                held_pid,
                actor_id,
                sim_time_s,
                new_room_id=park_room,
                new_xyz=park_xyz,
                new_floor_index=park_floor,
            )
            self.moved_props[held_pid] = {
                "xyz": park_xyz,
                "yaw_rad": round(float(st.yaw_rad), 4),
                "room_id": park_room,
                "floor_index": park_floor,
                "moved_by": actor_id,
                "t": round(sim_time_s, 3),
            }
            self._apply_prop_pose_usd(stage, world_root, held_pid, park_xyz, st.yaw_rad)
            self._sync_children_of_parent(
                stage, world_root, held_pid, park_xyz,
                float(st.yaw_rad), park_room, park_floor, actor_id, sim_time_s,
            )
            events.append(f"behavior:park:{actor_id}:{held_pid}:{park_room}")

        # Side effect 1: explicit door state override (hinged doors only)
        if act.get("leave_door_angle_deg") is not None:
            for oid in self.openings_by_room.get(room_id, []):
                if self._apply_door_usd(stage, world_root, oid, float(act["leave_door_angle_deg"])):
                    events.append(f"behavior:door_set:{oid}:{act['leave_door_angle_deg']}")

        # Side effect 2: place surface item
        if act.get("place_surface_item") and status in ("completed", "contended_reordered", "deferred_not_in_room"):
            item_cfg = act["place_surface_item"]
            pref_cats = tuple(item_cfg.get("parent_categories", ("crash_cart", "counter", "desk", "cabinet")))
            item_sz = list(item_cfg.get("size_xyz", [0.10, 0.10, 0.18]))
            parent = self._find_surface_parent(room_id, pref_cats)
            if parent is None and acquired_pid:
                parent = self._props_by_id.get(acquired_pid)
            slot_xyz = self._find_free_surface_slot(parent, item_sz) if parent is not None else None
            if parent is not None and slot_xyz is not None:
                self._item_seq += 1
                item_id = f"live_item_{self._item_seq:03d}_{item_cfg['tag']}"
                p_cur_xyz = self._parent_current_xyz(parent)
                p_cur_yaw = float(
                    self.moved_props[parent.prop_id]["yaw_rad"]
                    if parent.prop_id in self.moved_props
                    else (parent.pose_xyz_yaw[3] if parent.pose_xyz_yaw else 0.0)
                )
                dx_i = float(slot_xyz[0]) - p_cur_xyz[0]
                dy_i = float(slot_xyz[1]) - p_cur_xyz[1]
                dz_i = float(slot_xyz[2]) - p_cur_xyz[2]
                c_inv, s_inv = math.cos(-p_cur_yaw), math.sin(-p_cur_yaw)
                loc_x = round(dx_i * c_inv - dy_i * s_inv, 5)
                loc_y = round(dx_i * s_inv + dy_i * c_inv, 5)
                item_rec = {
                    "prop_id": item_id,
                    "category": str(item_cfg["category"]),
                    "room_id": (
                        parent.room_id
                        if parent.prop_id not in self.moved_props
                        else self.moved_props[parent.prop_id]["room_id"]
                    ),
                    "parent_prop_id": parent.prop_id,
                    "pose_xyz": [slot_xyz[0], slot_xyz[1], slot_xyz[2]],
                    "yaw_rad": round(p_cur_yaw, 4),
                    "parent_local_xyz": [loc_x, loc_y, round(dz_i, 5)],
                    "parent_local_yaw": 0.0,
                    "size_xyz": item_sz,
                    "material_hint": str(item_cfg.get("material_hint", "glass")),
                    "tag": str(item_cfg["tag"]),
                    "placed_by": actor_id,
                    "t": round(sim_time_s, 3),
                }
                self.spawned_surface_items[item_id] = item_rec
                self._apply_surface_item_usd(stage, world_root, item_rec, visible=True)
                events.append(f"behavior:place_item:{item_id}:on:{parent.prop_id}")

        # Side effect 3: remove / return surface item by tag
        if act.get("remove_surface_item_tag"):
            rm_tag = str(act["remove_surface_item_tag"])
            for iid, irec in list(self.spawned_surface_items.items()):
                if irec.get("tag") == rm_tag:
                    self._apply_surface_item_usd(stage, world_root, irec, visible=False)
                    self.removed_surface_items.append({**irec, "removed_by": actor_id, "removed_t": round(sim_time_s, 3)})
                    del self.spawned_surface_items[iid]
                    events.append(f"behavior:remove_item:{iid}:{actor_id}")
                    break

        # Side effect 4: lighting circuit switch
        if act.get("light_override_factor") is not None:
            self._apply_light(stage, lighting_ctrl, room_id, float(act["light_override_factor"]))
            events.append(f"behavior:light_set:{room_id}:{act['light_override_factor']}")

        # Side effect 5: dynamic floor-bound wet spill create / clean
        if act.get("create_spill") and status in ("completed", "contended_reordered", "deferred_not_in_room"):
            sp_cfg = act["create_spill"]
            self._spill_seq += 1
            sid = f"live_spill_{self._spill_seq:02d}_{room_id}"
            sx, sy = round(st.x, 3), round(st.y, 3)
            rad = float(sp_cfg.get("half_span_m", 0.65))
            spill_rec = {
                "spill_id": sid,
                "floor_index": floor_idx,
                "room_id": room_id,
                "elevation_z": round(rm.elevation_z if rm else st.z, 4),
                "bounds_xy": [[round(sx - rad, 3), round(sy - rad, 3)], [round(sx + rad, 3), round(sy + rad, 3)]],
                "friction_static": float(sp_cfg.get("friction_static", 0.22)),
                "friction_dynamic": float(sp_cfg.get("friction_dynamic", 0.18)),
                "created_by": actor_id,
                "created_t": round(sim_time_s, 3),
                "active": True,
                "cleaned_by": None,
                "cleaned_t": None,
            }
            self.dynamic_spills[sid] = spill_rec
            if spatial_fields is not None:
                spatial_fields.register_dynamic_friction_patch(spill_rec, stage=stage, world_root=world_root)
            events.append(f"behavior:spill_created:{sid}:f{floor_idx}")

        if act.get("clean_spill"):
            for sid, srec in self.dynamic_spills.items():
                if srec["active"]:
                    srec["active"] = False
                    srec["cleaned_by"] = actor_id
                    srec["cleaned_t"] = round(sim_time_s, 3)
                    if spatial_fields is not None:
                        spatial_fields.clear_dynamic_friction_patch(sid, stage=stage, world_root=world_root)
                    events.append(f"behavior:spill_cleaned:{sid}:{actor_id}")
                    break

        self.activity_log.append(
            {
                "t": round(sim_time_s, 3),
                "actor_id": actor_id,
                "activity_id": act["activity_id"],
                "label": act.get("label", act["activity_id"]),
                "room_id": room_id,
                "floor_index": floor_idx,
                "status": status,
                "acquired_resource": acquired_pid,
                "events": list(events),
            }
        )
        return events

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "activities_logged": len(self.activity_log),
            "contentions": len(self.ledger.contention_log),
            "contention_log": deepcopy(self.ledger.contention_log),
            "moved_props": deepcopy(self.moved_props),
            "moved_child_props": deepcopy(self.moved_child_props),
            "door_angles_deg": deepcopy(self.door_angles_deg),
            "spawned_surface_items": deepcopy(self.spawned_surface_items),
            "removed_surface_items": deepcopy(self.removed_surface_items),
            "light_overrides": deepcopy(self.light_overrides),
            "dynamic_spills": deepcopy(self.dynamic_spills),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "ledger": self.ledger.snapshot(),
            "activity_index": deepcopy(self.activity_index),
            "active_holds": deepcopy(self.active_holds),
            "last_stop_counts": deepcopy(self.last_stop_counts),
            "actor_last_room": deepcopy(self.actor_last_room),
            "door_angles_deg": deepcopy(self.door_angles_deg),
            "moved_props": deepcopy(self.moved_props),
            "moved_child_props": deepcopy(self.moved_child_props),
            "spawned_surface_items": deepcopy(self.spawned_surface_items),
            "removed_surface_items": deepcopy(self.removed_surface_items),
            "light_overrides": deepcopy(self.light_overrides),
            "dynamic_spills": deepcopy(self.dynamic_spills),
            "activity_log": deepcopy(self.activity_log),
            "item_seq": self._item_seq,
            "spill_seq": self._spill_seq,
        }

    def reset_stage(
        self,
        stage: Any = None,
        *,
        lighting_ctrl: Any = None,
        spatial_fields: Any = None,
        world_root: str = "/World",
    ) -> None:
        """Undo every runtime USD mutation (spawned items, spills, moved props, doors, lights)."""
        # Revert all doors to initial angles
        for oid, init_ang in self._initial_door_angles_deg.items():
            self._apply_door_usd(stage, world_root, oid, init_ang)
        # Revert all moved props & children to initial compiled poses
        for pid in set(self.moved_props) | set(self.moved_child_props):
            init_pose = self._initial_prop_poses.get(pid)
            if init_pose is not None:
                self._apply_prop_pose_usd(stage, world_root, pid, init_pose["xyz"], init_pose["yaw_rad"])
        # Remove & clean every runtime-spawned live_item_* prim on stage
        for irec in self.spawned_surface_items.values():
            self._apply_surface_item_usd(stage, world_root, irec, visible=False, remove=True)
        if stage is not None:
            try:
                from pxr import UsdGeom

                from sillage.runtime.stage_paths import (
                    has_streaming_floors,
                    iter_loaded_physics_override_roots,
                    iter_loaded_prop_roots,
                    normalize_world_root,
                )

                for props_root in iter_loaded_prop_roots(stage, world_root):
                    for prim in list(props_root.GetChildren()):
                        if prim.GetName().startswith("live_item_"):
                            if not stage.RemovePrim(prim.GetPath()):
                                UsdGeom.Imageable(prim).MakeInvisible()
                for phys_root in iter_loaded_physics_override_roots(stage, world_root):
                    for prim in list(phys_root.GetChildren()):
                        if prim.GetName().startswith("live_spill_"):
                            if not stage.RemovePrim(prim.GetPath()):
                                UsdGeom.Imageable(prim).MakeInvisible()
                root_n = normalize_world_root(stage, world_root)
                if has_streaming_floors(stage, root_n):
                    for top_c in (f"{root_n}/PhysicsOverrides", f"{root_n}/Props"):
                        c_prim = stage.GetPrimAtPath(top_c)
                        if c_prim and c_prim.IsValid() and not list(c_prim.GetChildren()):
                            stage.RemovePrim(top_c)
            except Exception:
                pass
        # Revert all dynamic spills & friction patches
        if spatial_fields is not None:
            for sid in list(self.dynamic_spills):
                spatial_fields.clear_dynamic_friction_patch(sid, stage=stage, world_root=world_root, remove=True)
        # Revert room light overrides
        if lighting_ctrl is not None and stage is not None:
            for rid in set(self.light_overrides) | set(lighting_ctrl.overrides):
                init_fac = self._initial_light_factors.get(rid, 1.0)
                try:
                    lighting_ctrl.set_room(stage, rid, init_fac)
                except KeyError:
                    pass

    def restore(
        self,
        data: dict[str, Any],
        stage: Any = None,
        *,
        lighting_ctrl: Any = None,
        spatial_fields: Any = None,
        world_root: str = "/World",
    ) -> None:
        if not data:
            return
        prev_spawned = dict(self.spawned_surface_items)
        prev_spills = dict(self.dynamic_spills)
        prev_lights = dict(self.light_overrides)
        prev_doors = dict(self.door_angles_deg)
        prev_moved = dict(self.moved_props)
        prev_moved_children = dict(self.moved_child_props)

        self.enabled = bool(data.get("enabled", self.enabled))
        if "ledger" in data:
            self.ledger.restore(data["ledger"])
        self.activity_index = deepcopy(data.get("activity_index", {}))
        self.active_holds = deepcopy(data.get("active_holds", {}))
        self.last_stop_counts = deepcopy(data.get("last_stop_counts", {}))
        self.actor_last_room = deepcopy(data.get("actor_last_room", {}))
        self.door_angles_deg = deepcopy(data.get("door_angles_deg", {}))
        self.moved_props = deepcopy(data.get("moved_props", {}))
        self.moved_child_props = deepcopy(data.get("moved_child_props", {}))
        self.spawned_surface_items = deepcopy(data.get("spawned_surface_items", {}))
        self.removed_surface_items = deepcopy(data.get("removed_surface_items", []))
        self.light_overrides = deepcopy(data.get("light_overrides", {}))
        self.dynamic_spills = deepcopy(data.get("dynamic_spills", {}))
        self.activity_log = deepcopy(data.get("activity_log", []))
        self._item_seq = int(data.get("item_seq", 0))
        self._spill_seq = int(data.get("spill_seq", 0))

        # 1. Revert doors
        for oid in set(prev_doors) - set(self.door_angles_deg):
            init_ang = self._initial_door_angles_deg.get(oid, 0.0)
            self._apply_door_usd(stage, world_root, oid, init_ang)
            self.door_angles_deg.pop(oid, None)
        for oid, ang in list(self.door_angles_deg.items()):
            self._apply_door_usd(stage, world_root, oid, ang)

        # 2. Revert moved props & children
        reverted_props = (set(prev_moved) | set(prev_moved_children)) - (
            set(self.moved_props) | set(self.moved_child_props)
        )
        for pid in reverted_props:
            init_pose = self._initial_prop_poses.get(pid)
            if init_pose is not None:
                self._apply_prop_pose_usd(stage, world_root, pid, init_pose["xyz"], init_pose["yaw_rad"])
        for pid, mv in self.moved_props.items():
            self._apply_prop_pose_usd(stage, world_root, pid, mv["xyz"], mv["yaw_rad"])
        for cid, mv in self.moved_child_props.items():
            self._apply_prop_pose_usd(stage, world_root, cid, mv["xyz"], mv["yaw_rad"])

        # 3. Hide future-spawned surface items
        for iid, irec in prev_spawned.items():
            if iid not in self.spawned_surface_items:
                self._apply_surface_item_usd(stage, world_root, irec, visible=False)
        if stage is not None:
            try:
                from pxr import UsdGeom

                from sillage.runtime.stage_paths import iter_loaded_prop_roots

                for props_root in iter_loaded_prop_roots(stage, world_root):
                    for prim in list(props_root.GetChildren()):
                        name = prim.GetName()
                        if name.startswith("live_item_") and name not in self.spawned_surface_items:
                            UsdGeom.Imageable(prim).MakeInvisible()
            except Exception:
                pass
        for irec in self.spawned_surface_items.values():
            self._apply_surface_item_usd(stage, world_root, irec, visible=True)

        # 4. Revert future room light overrides
        for rid in set(prev_lights) - set(self.light_overrides):
            init_fac = self._initial_light_factors.get(rid, 1.0)
            if lighting_ctrl is not None:
                if rid in self._initial_light_factors:
                    lighting_ctrl.overrides[rid] = init_fac
                else:
                    lighting_ctrl.overrides.pop(rid, None)
                if stage is not None:
                    try:
                        lighting_ctrl.set_room(stage, rid, init_fac)
                    except KeyError:
                        pass
        for rid, fac in self.light_overrides.items():
            self._apply_light(stage, lighting_ctrl, rid, fac)

        # 5. Hide & drop future dynamic spills (removed completely from stage on reset_stage)
        if spatial_fields is not None:
            for sid in set(prev_spills) - set(self.dynamic_spills):
                spatial_fields.clear_dynamic_friction_patch(sid, stage=stage, world_root=world_root, remove=False)
                spatial_fields.friction_patches.pop(sid, None)
            for sid, srec in self.dynamic_spills.items():
                if srec.get("active"):
                    spatial_fields.register_dynamic_friction_patch(srec, stage=stage, world_root=world_root)
                else:
                    spatial_fields.clear_dynamic_friction_patch(sid, stage=stage, world_root=world_root)


_THEME_SIMLIFE_PROFILES: dict[str, dict[str, Any]] = {
    "hospital_clinic": {
        "primary_resource": "crash_cart",
        "secondary_resource": "wheelchair",
        "roles": ("nurse_lead", "nurse_shift", "pharmacist", "doctor", "orderly", "cleaner"),
        "rooms": ("nurse_station", "inpatient_ward", "pharmacy_lab", "clinic_exam", "triage_lobby", "emergency_bay"),
        "items": (
            ("bottle", "saline_drip", [0.08, 0.08, 0.18], "glass", ["crash_cart", "counter"]),
            ("book", "ward_chart", [0.24, 0.30, 0.03], "linen", ["crash_cart", "cabinet", "desk"]),
            ("tray", "med_tray", [0.28, 0.20, 0.04], "steel", ["crash_cart", "counter", "desk"]),
            ("bottle", "dispensed_vial", [0.08, 0.08, 0.18], "glass", ["counter", "desk", "crash_cart"]),
            ("book", "rx_folder", [0.24, 0.30, 0.03], "linen", ["desk", "counter"]),
        ),
    },
    "office_lab": {
        "primary_resource": "reagent_cart",
        "secondary_resource": "office_chair",
        "roles": ("lab_lead", "researcher", "lab_tech", "engineer", "ops_coord", "janitor"),
        "rooms": ("wet_lab", "open_office", "meeting_room", "exec_office", "lobby", "break_lounge"),
        "items": (
            ("bottle", "reagent_vial", [0.08, 0.08, 0.20], "glass", ["crash_cart", "counter", "desk"]),
            ("book", "lab_notebook", [0.24, 0.30, 0.03], "linen", ["desk", "table", "counter"]),
            ("tray", "sample_tray", [0.30, 0.22, 0.04], "steel", ["crash_cart", "counter", "table"]),
            ("cup", "break_coffee", [0.09, 0.09, 0.11], "frost", ["table", "counter", "desk"]),
            ("book", "design_brief", [0.24, 0.30, 0.03], "linen", ["desk", "table"]),
        ),
    },
    "dorm_apartment": {
        "primary_resource": "luggage_case",
        "secondary_resource": "study_chair",
        "roles": ("resident_a", "resident_b", "student_c", "tutor", "ra_warden", "custodian"),
        "rooms": ("dorm_quad", "study_lounge", "washroom", "dorm_double", "dorm_lobby", "apt_living"),
        "items": (
            ("book", "course_text", [0.24, 0.30, 0.04], "linen", ["desk", "table", "counter"]),
            ("cup", "dorm_mug", [0.09, 0.09, 0.11], "frost", ["desk", "table", "counter"]),
            ("bottle", "water_flask", [0.08, 0.08, 0.20], "glass", ["table", "desk", "counter"]),
            ("box", "laundry_pack", [0.26, 0.18, 0.14], "linen", ["counter", "table", "desk"]),
            ("book", "study_binder", [0.24, 0.30, 0.03], "linen", ["table", "desk"]),
        ),
    },
    "warehouse_factory": {
        "primary_resource": "pallet_jack",
        "secondary_resource": "safety_cone",
        "roles": ("forklift_op", "packer_lead", "technician", "qc_inspector", "dispatcher", "maintenance"),
        "rooms": ("loading_bay", "high_rack_storage", "packing_floor", "assembly_line", "qc_office", "tool_locker"),
        "items": (
            ("box", "freight_parcel", [0.28, 0.22, 0.16], "oak", ["counter", "table", "desk"]),
            ("book", "bill_of_lading", [0.24, 0.30, 0.03], "linen", ["table", "desk", "counter"]),
            ("tray", "fastener_tray", [0.30, 0.22, 0.04], "steel", ["counter", "table", "cabinet"]),
            ("bottle", "coolant_bottle", [0.08, 0.08, 0.20], "steel", ["counter", "cabinet", "table"]),
            ("book", "qc_report", [0.24, 0.30, 0.03], "linen", ["desk", "table", "counter"]),
        ),
    },
    "retail_mall": {
        "primary_resource": "restock_cart",
        "secondary_resource": "mall_chair",
        "roles": ("stocker_lead", "store_clerk", "barista", "shopper_a", "mall_guide", "housekeeper"),
        "rooms": ("convenience_mart", "food_court", "cafe_bistro", "fashion_boutique", "atrium_plaza", "book_showroom"),
        "items": (
            ("box", "restock_box", [0.26, 0.20, 0.14], "oak", ["crash_cart", "counter", "table"]),
            ("cup", "latte_cup", [0.09, 0.09, 0.11], "frost", ["table", "counter"]),
            ("tray", "food_tray", [0.32, 0.22, 0.04], "frost", ["table", "counter", "crash_cart"]),
            ("bottle", "drink_bottle", [0.08, 0.08, 0.20], "glass", ["counter", "table", "crash_cart"]),
            ("book", "catalog_copy", [0.24, 0.30, 0.03], "linen", ["table", "counter"]),
        ),
    },
    "hotel_residence": {
        "primary_resource": "luggage_cart",
        "secondary_resource": "luggage_rack",
        "roles": ("bellhop_lead", "housekeeper_a", "concierge", "guest_a", "attendant", "cleaner"),
        "rooms": ("hotel_lobby", "guest_king", "linen_service", "all_day_dining", "exec_suite", "fitness_lounge"),
        "items": (
            ("box", "amenity_box", [0.26, 0.18, 0.12], "linen", ["counter", "cabinet", "table"]),
            ("cup", "welcome_tea", [0.09, 0.09, 0.11], "frost", ["table", "cabinet", "counter"]),
            ("tray", "room_service_tray", [0.32, 0.24, 0.04], "steel", ["table", "counter", "cabinet"]),
            ("bottle", "mineral_water", [0.08, 0.08, 0.20], "glass", ["cabinet", "table", "counter"]),
            ("book", "guest_folio", [0.24, 0.30, 0.03], "walnut", ["counter", "table"]),
        ),
    },
}


def attach_simlife_behaviors(
    spec: WorldSpec,
    *,
    theme: str | None = None,
    num_actors: int = 6,
    seed: int = 8001,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Attach 6 theme-aligned SimLife profiles with physically colocated resource handoff routes."""
    from sillage.runtime.actors.routines import populate_routine_actors

    eff_theme = theme or spec.meta.theme or "hospital_clinic"
    cfg = _THEME_SIMLIFE_PROFILES.get(eff_theme, _THEME_SIMLIFE_PROFILES["hospital_clinic"])

    roles = cfg["roles"]
    r0, r1, r2, r3, r4, r5 = cfg["rooms"]
    it0, it1, it2, it3, it4 = cfg["items"]

    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    primary_rtype = cfg["primary_resource"]
    secondary_rtype = cfg["secondary_resource"]
    prim_props = [p for p in spec.props if p.attributes.get("resource_type") == primary_rtype]
    sec_props = [p for p in spec.props if p.attributes.get("resource_type") == secondary_rtype]

    # Prefer the F0 primary resource actually situated in the primary home room role `r0` (e.g., nurse_station)
    f0_prim_prop = next(
        (
            p
            for p in prim_props
            if p.room_id.startswith("f0_")
            and rooms_by_id.get(p.room_id) is not None
            and rooms_by_id[p.room_id].attributes.get("role") == r0
        ),
        next((p for p in prim_props if p.room_id.startswith("f0_")), prim_props[0] if prim_props else None),
    )
    f1_prim_prop = next((p for p in prim_props if not p.room_id.startswith("f0_")), f0_prim_prop)
    _f0_p_room = f0_prim_prop.room_id if f0_prim_prop is not None else None
    sec_prop = next(
        (p for p in sec_props if p.room_id != _f0_p_room and p.room_id.startswith("f0_")),
        next((p for p in sec_props if p.room_id != _f0_p_room), sec_props[0] if sec_props else None),
    )

    f0_prim_id = f0_prim_prop.prop_id if f0_prim_prop else None
    f1_prim_id = f1_prim_prop.prop_id if f1_prim_prop else None

    non_core_rooms = [r for r in spec.structure.rooms if r.room_type not in ("corridor", "stairwell")]
    f0_rooms = [r.room_id for r in non_core_rooms if r.floor_index == 0]
    f1_rooms = [r.room_id for r in non_core_rooms if r.floor_index == 1]
    f2_rooms = [r.room_id for r in non_core_rooms if r.floor_index == 2]
    f1_breach_room = next((r.room_id for r in non_core_rooms if r.floor_index == 1 and r.room_id.startswith("f1_s")), f1_rooms[0] if f1_rooms else (f0_rooms[0] if f0_rooms else None))

    def _pick_room(role_name: str, preferred_list: list[str], exclude: set[str] | None = None) -> str | None:
        excl = exclude or set()
        pref_set = set(preferred_list)
        # 1. Prefer room matching `role_name` inside `preferred_list` (same floor)
        for r in non_core_rooms:
            if r.room_id in pref_set and r.attributes.get("role") == role_name and r.room_id not in excl:
                return r.room_id
        # 2. Otherwise any room in `preferred_list` (same floor)
        for rid in preferred_list:
            if rid not in excl:
                return rid
        # 3. Fallback across all floors
        for r in non_core_rooms:
            if r.attributes.get("role") == role_name and r.room_id not in excl:
                return r.room_id
        return preferred_list[0] if preferred_list else None

    def _nearest_room(ref_room_id: str, candidates: list[str], exclude: set[str] | None = None) -> str | None:
        excl = exclude or set()
        ref_rm = rooms_by_id.get(ref_room_id)
        pool = [rid for rid in candidates if rid not in excl and rid in rooms_by_id]
        if not pool:
            return None
        if ref_rm is None:
            return pool[0]
        (rx0, ry0), (rx1, ry1) = ref_rm.bounds_xy
        rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        return min(
            pool,
            key=lambda rid: math.hypot(
                0.5 * (rooms_by_id[rid].bounds_xy[0][0] + rooms_by_id[rid].bounds_xy[1][0]) - rcx,
                0.5 * (rooms_by_id[rid].bounds_xy[0][1] + rooms_by_id[rid].bounds_xy[1][1]) - rcy,
            ),
        )

    def _farthest_room(ref_room_id: str, candidates: list[str], exclude: set[str] | None = None) -> str | None:
        excl = exclude or set()
        ref_rm = rooms_by_id.get(ref_room_id)
        pool = [rid for rid in candidates if rid not in excl and rid in rooms_by_id]
        if not pool:
            return None
        if ref_rm is None:
            return pool[-1]
        (rx0, ry0), (rx1, ry1) = ref_rm.bounds_xy
        rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        return max(
            pool,
            key=lambda rid: math.hypot(
                0.5 * (rooms_by_id[rid].bounds_xy[0][0] + rooms_by_id[rid].bounds_xy[1][0]) - rcx,
                0.5 * (rooms_by_id[rid].bounds_xy[0][1] + rooms_by_id[rid].bounds_xy[1][1]) - rcy,
            ),
        )

    # Build spatially grounded stop lists with pairwise-distinct start rooms so no two actors
    # ever spawn on top of each other or deadlock at a shared starting doorway!
    forced_stops: dict[int, list[str]] = {}
    if f0_prim_prop is not None and f1_breach_room is not None:
        r_p0 = f0_prim_prop.room_id
        r_p1 = f1_prim_prop.room_id if f1_prim_prop is not None else f1_breach_room
        all_non_core_ids = [r.room_id for r in non_core_rooms]
        used_starts: set[str] = set()

        def _claim_start(cand: str | None, fallback_pool: list[str], avoid: set[str] | None = None) -> str:
            av = (avoid or set()) | used_starts
            if cand and cand not in av:
                used_starts.add(cand)
                return cand
            for rid in fallback_pool:
                if rid not in av:
                    used_starts.add(rid)
                    return rid
            for rid in all_non_core_ids:
                if rid not in av:
                    used_starts.add(rid)
                    return rid
            pick = cand or (fallback_pool[0] if fallback_pool else all_non_core_ids[0])
            used_starts.add(pick)
            return pick

        r_f0_near = _claim_start(_nearest_room(r_p0, f0_rooms, exclude={r_p0}), f0_rooms, avoid={r_p0})
        r_f0_alt2 = _claim_start(
            _farthest_room(r_p0, f0_rooms, exclude={r_p0, r_f0_near}),
            f0_rooms,
            avoid={r_p0},
        )
        r_f1_alt = _pick_room(r1, f1_rooms or f0_rooms, exclude={f1_breach_room}) or f1_breach_room
        r_top = f2_rooms[0] if f2_rooms else r_f1_alt

        # Actor 0: start in nearest F0 room to r_p0 -> enter r_p0 (in-room handoff of f0_prim!) -> wheel to f1_breach_room (park!) -> visit upper room
        forced_stops[0] = [r_f0_near, r_p0, f1_breach_room, r_top]
        # Actor 1: start in distinct F0 room -> arrive at r_p0 cleanly while Actor 0 holds f0_prim (guaranteed contention!) -> enter r_p1 -> park in r_f1_alt
        forced_stops[1] = [r_f0_alt2, r_p0, r_p1, r_f1_alt]
        # Actor 3: F1 floor-local shuttle — enters r_p1, acquires f1_prim_prop in-room, parks in f1_breach_room before t=60s!
        r_p1_room = rooms_by_id.get(r_p1)
        if f1_prim_prop is not None and r_p1_room is not None and r_p1_room.floor_index == 1 and r_p1 != f1_breach_room:
            r_p1_start = _claim_start(
                _nearest_room(r_p1, f1_rooms, exclude={r_p1, f1_breach_room}),
                f1_rooms + f2_rooms,
                avoid={r_p1, f1_breach_room},
            )
            forced_stops[3] = [r_p1_start, r_p1, f1_breach_room, r_top]
        else:
            r_w3 = _claim_start(_pick_room(r3, f1_rooms or f0_rooms, exclude={r_p0}), f1_rooms + f0_rooms, avoid={r_p0})
            forced_stops[3] = [r_w3, r_p0, f1_breach_room, r_top]
        # Actor 2: distinct F1/F2 start room -> staggered arrival at r_p0 on stop 2
        r2_start = _claim_start(r_f1_alt, f1_rooms + f2_rooms + f0_rooms, avoid={r_p0})
        forced_stops[2] = [r2_start, r_f0_alt2, r_p0, f1_breach_room]
        # Actor 4: physically enters sec_prop's room from a distinct start room
        if sec_prop is not None:
            r_s = sec_prop.room_id
            r_s_dst = _pick_room(r5, f1_rooms or f0_rooms, exclude={r_s}) or f1_breach_room
            r_s_start = _claim_start(_nearest_room(r_s, f0_rooms + f1_rooms, exclude={r_s}), f0_rooms + f1_rooms + f2_rooms, avoid={r_s})
            forced_stops[4] = [r_s_start, r_s, r_s_dst, r_top]
        # Actor 5: cleaner starting in a distinct F2/F1 room -> patrols spill zones across floors (never shares Actor 1's start!)
        r5_start = _claim_start(
            (f2_rooms[-1] if f2_rooms else (f1_rooms[-1] if f1_rooms else r_f0_alt2)),
            f2_rooms + f1_rooms + f0_rooms,
            avoid={r_p0, f1_breach_room},
        )
        forced_stops[5] = [r5_start, f1_breach_room, r_f0_near, r_p0]

    out, routine_report = populate_routine_actors(
        spec,
        count=num_actors,
        seed=seed,
        allow_multifloor=(spec.meta.num_floors >= 2),
        forced_stops_by_idx=forced_stops,
    )

    def _item_dict(it: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "category": it[0],
            "tag": it[1],
            "size_xyz": list(it[2]),
            "material_hint": it[3],
            "parent_categories": list(it[4]),
        }

    # Activity index 0 runs on first reached stop (stop[1]), index 1 on stop[2], etc.
    role_templates = [
        (
            roles[0],
            68.0,
            [
                {
                    "activity_id": f"{roles[0]}_grab_primary",
                    "label": f"acquire_{primary_rtype}",
                    "target_room_role": r0,
                    "required_resource_type": primary_rtype,
                    "specific_prop_id": f0_prim_id,
                    "leave_door_angle_deg": 72.0,
                    "place_surface_item": _item_dict(it0),
                },
                {
                    "activity_id": f"{roles[0]}_park_primary",
                    "label": f"park_{primary_rtype}",
                    "target_room_role": r1,
                    "release_held_resource": True,
                    "leave_door_angle_deg": 65.0,
                    "create_spill": {"half_span_m": 0.65, "friction_static": 0.22, "friction_dynamic": 0.18},
                    "place_surface_item": _item_dict(it1),
                },
                {
                    "activity_id": f"{roles[0]}_return_item",
                    "label": "return_chart",
                    "target_room_role": r1,
                    "remove_surface_item_tag": it0[1],
                },
            ],
        ),
        (
            roles[1],
            55.0,
            [
                {
                    "activity_id": f"{roles[1]}_contend_primary",
                    "label": f"contend_for_{primary_rtype}",
                    "target_room_role": r0,
                    "required_resource_type": primary_rtype,
                    "specific_prop_id": f0_prim_id,
                    "fallback_activity_id": f"{roles[1]}_fallback_log",
                    "leave_door_angle_deg": 45.0,
                    "create_spill": {"half_span_m": 0.65, "friction_static": 0.22, "friction_dynamic": 0.18},
                },
                {
                    "activity_id": f"{roles[1]}_grab_upper",
                    "label": f"move_upper_{primary_rtype}",
                    "target_room_role": r1,
                    "required_resource_type": primary_rtype,
                    "specific_prop_id": f1_prim_id,
                    "place_surface_item": _item_dict(it2),
                },
                {
                    "activity_id": f"{roles[1]}_park_upper",
                    "label": f"park_upper_{primary_rtype}",
                    "target_room_role": r1,
                    "release_held_resource": True,
                    "remove_surface_item_tag": it2[1],
                    "clean_spill": True,
                },
            ],
        ),
        (
            roles[2],
            40.0,
            [
                {
                    "activity_id": f"{roles[2]}_prep_spill",
                    "label": "prep_and_spill",
                    "target_room_role": r2,
                    "light_override_factor": 1.0,
                    "required_resource_type": primary_rtype,
                    "specific_prop_id": f0_prim_id,
                    "fallback_activity_id": f"{roles[2]}_bench_prep",
                    "create_spill": {"half_span_m": 0.70, "friction_static": 0.22, "friction_dynamic": 0.18},
                    "place_surface_item": _item_dict(it3),
                },
                {
                    "activity_id": f"{roles[2]}_deliver",
                    "label": "deliver_item",
                    "target_room_role": r0,
                    "required_resource_type": primary_rtype,
                    "specific_prop_id": f0_prim_id,
                    "fallback_activity_id": f"{roles[2]}_manual_carry",
                    "remove_surface_item_tag": it3[1],
                    "clean_spill": True,
                },
            ],
        ),
        (
            roles[3],
            35.0,
            [
                {
                    "activity_id": f"{roles[3]}_station_work",
                    "label": "station_task",
                    "target_room_role": r3,
                    "light_override_factor": 1.0,
                    "leave_door_angle_deg": 35.0,
                    "required_resource_type": primary_rtype,
                    "specific_prop_id": f1_prim_id or f0_prim_id,
                    "fallback_activity_id": f"{roles[3]}_desk_notes",
                    "place_surface_item": _item_dict(it4),
                },
                {
                    "activity_id": f"{roles[3]}_followup",
                    "label": "followup_check",
                    "target_room_role": r1,
                    "release_held_resource": True,
                    "leave_door_angle_deg": 75.0,
                    "place_surface_item": _item_dict(it2),
                },
            ],
        ),
        (
            roles[4],
            70.0,
            [
                {
                    "activity_id": f"{roles[4]}_move_secondary",
                    "label": f"fetch_{secondary_rtype}",
                    "target_room_role": r4,
                    "required_resource_type": secondary_rtype,
                    "leave_door_angle_deg": 75.0,
                },
                {
                    "activity_id": f"{roles[4]}_park_secondary",
                    "label": f"park_{secondary_rtype}",
                    "target_room_role": r5,
                    "release_held_resource": True,
                    "clean_spill": True,
                },
            ],
        ),
        (
            roles[5],
            50.0,
            [
                {
                    "activity_id": f"{roles[5]}_patrol_clean",
                    "label": "clean_wet_spill",
                    "target_room_role": r2,
                    "clean_spill": True,
                    "light_override_factor": 0.25,
                },
                {
                    "activity_id": f"{roles[5]}_corridor_check",
                    "label": "corridor_hygiene",
                    "target_room_role": r4,
                    "clean_spill": True,
                },
            ],
        ),
    ]

    profiles: dict[str, dict[str, Any]] = {}
    activity_queues: dict[str, list[dict[str, Any]]] = {}
    for idx, actor in enumerate(out.actors):
        role_name, door_ang, q = role_templates[idx % len(role_templates)]
        actor.role = role_name
        profiles[actor.actor_id] = asdict(
            HumanProfile(
                actor_id=actor.actor_id,
                role=role_name,
                home_room_id=actor.home_room_id or "corridor_f0",
                preferred_speed_mps=actor.speed_mps,
                leaves_door_open_deg=door_ang,
                turns_off_light_on_exit=True,
            )
        )
        activity_queues[actor.actor_id] = deepcopy(q)

    cleaner_id = out.actors[-1].actor_id if out.actors else "actor_05"
    evolution_rules = [
        asdict(
            EvolutionRule(
                rule_id="rule_spill_dispatch_cleaner",
                trigger_kind="spill_active",
                actor_id=cleaner_id,
                inject_activity_id=f"{roles[5]}_patrol_clean",
            )
        )
    ]

    out.structure.rooms[0].attributes["m7_behavior_config"] = {
        "theme": eff_theme,
        "profiles": profiles,
        "activity_queues": activity_queues,
        "evolution_rules": evolution_rules,
    }
    if "m7_simlife_behaviors" not in out.meta.tags:
        out.meta.tags.append("m7_simlife_behaviors")

    return out, {
        "theme": eff_theme,
        "routine_report": routine_report,
        "profiles_attached": len(profiles),
        "primary_resource_type": primary_rtype,
        "secondary_resource_type": secondary_rtype,
        "contended_cart_id": f0_prim_id,
        "secondary_cart_id": f1_prim_id,
        "f1_breach_target_room": f1_breach_room,
    }


def attach_hospital_simlife_behaviors(
    spec: WorldSpec,
    *,
    num_actors: int = 6,
    seed: int = 7001,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Backwards-compatible wrapper attaching SimLife behaviors for `hospital_clinic`."""
    return attach_simlife_behaviors(spec, theme="hospital_clinic", num_actors=num_actors, seed=seed)
