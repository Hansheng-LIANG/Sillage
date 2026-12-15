"""SimLife-inspired autonomous behavior engine with resource contention and persistent environment side effects.

Runs completely task- and robot-agnostically inside `WorldEnv` / `DisturbanceEngine`:
- Decouples `HumanProfile`, `ActivitySpec`, and `EvolutionRule` from hardcoded room IDs.
- Enforces shared resource contention (`ResourceLedger`: wait or reorder when a crash cart / wheelchair is busy).
- Produces 5 real, persistent, snapshot-recoverable environmental side effects:
  1. Door opening angles retained on hinged doors (feeding P3 door-gated smoke diffusion).
  2. Movable prop relocation (crash carts / wheelchairs moved & parked across rooms/corridors).
  3. Surface small-object placement & return (charts / medicine bottles / trays with explicit `parent_prop_id`).
  4. Room lighting circuit switches (auto-on on occupancy, dim/off when vacated).
  5. Dynamic floor-bound wet-spill creation and cleaner dispatch/removal.
- Exports any runtime snapshot at time `t` as a self-contained L2 `WorldSpec` + `L1 -> L2` change ledger.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Sequence

from sillage.specs.structure import contains
from sillage.specs.world_spec import (
    ActorSpec,
    PhysicsForceSpec,
    PropSpec,
    RoomSpec,
    WorldSpec,
)
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.modular.geometry_utils import (
    door_sweep_clearance_ok,
    footprint_inside_polygon,
)
from sillage.worldgen.rng import entity_rng


@dataclass
class HumanProfile:
    actor_id: str
    role: str
    home_room_id: str
    shift_start_s: float = 0.0
    shift_end_s: float = 3600.0
    preferred_speed_mps: float = 1.04
    leaves_door_open_deg: float = 68.0
    turns_off_light_on_exit: bool = True


@dataclass
class ActivitySpec:
    activity_id: str
    label: str
    target_room_role: str
    duration_s: float = 4.0
    required_resource_type: str | None = None
    fallback_activity_id: str | None = None
    park_resource_at_target: bool = False
    leave_door_angle_deg: float | None = None
    place_surface_item: dict[str, Any] | None = None
    remove_surface_item_tag: str | None = None
    create_spill: dict[str, Any] | None = None
    clean_spill: bool = False
    light_override_factor: float | None = None


@dataclass
class EvolutionRule:
    rule_id: str
    trigger_kind: str  # "spill_active" | "after_activity" | "resource_busy"
    actor_id: str
    inject_activity_id: str
    condition_key: str = ""
    triggered_count: int = 0
    max_triggers: int = 3


@dataclass
class ResourceSlot:
    prop_id: str
    resource_type: str
    home_room_id: str
    current_room_id: str
    current_xyz: list[float]
    movable_by_actor: bool = False
    holder_actor_id: str | None = None
    floor_index: int = 0


class ResourceLedger:
    """Tracks shared hospital/building resources, occupancy locks, and contention resolution."""

    def __init__(self, spec: WorldSpec) -> None:
        rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
        self.slots: dict[str, ResourceSlot] = {}
        self.contention_log: list[dict[str, Any]] = []
        self.transfer_log: list[dict[str, Any]] = []
        for p in spec.props:
            rtype = p.attributes.get("resource_type")
            if not rtype:
                continue
            rm = rooms_by_id.get(p.room_id)
            xyz = list(p.pose_xyz_yaw[:3]) if p.pose_xyz_yaw else [0.0, 0.0, rm.elevation_z if rm else 0.0]
            self.slots[p.prop_id] = ResourceSlot(
                prop_id=p.prop_id,
                resource_type=str(rtype),
                home_room_id=str(p.attributes.get("home_room_id") or p.room_id),
                current_room_id=p.room_id,
                current_xyz=[round(float(v), 4) for v in xyz],
                movable_by_actor=bool(p.attributes.get("movable_by_actor", False)),
                holder_actor_id=None,
                floor_index=rm.floor_index if rm else 0,
            )

    def try_acquire(
        self,
        resource_type: str,
        actor_id: str,
        sim_time_s: float,
        *,
        preferred_floor: int | None = None,
        specific_prop_id: str | None = None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        """Attempt to acquire an idle resource of `resource_type`.

        Returns `(prop_id, None)` on success, or `(None, contention_record)` when busy.
        """
        cands = [
            s for s in self.slots.values()
            if s.resource_type == resource_type
            and (specific_prop_id is None or s.prop_id == specific_prop_id)
        ]
        if preferred_floor is not None:
            same_fl = [s for s in cands if s.floor_index == preferred_floor]
            if same_fl:
                cands = same_fl
        if not cands:
            return None, None
        # Already held by this actor?
        for s in cands:
            if s.holder_actor_id == actor_id:
                return s.prop_id, None
        # Free slot?
        for s in cands:
            if s.holder_actor_id is None:
                s.holder_actor_id = actor_id
                self.transfer_log.append(
                    {
                        "t": round(sim_time_s, 3),
                        "event": "acquire",
                        "prop_id": s.prop_id,
                        "resource_type": resource_type,
                        "actor_id": actor_id,
                        "room_id": s.current_room_id,
                    }
                )
                return s.prop_id, None
        # All matching slots occupied -> log genuine contention!
        busy = cands[0]
        rec = {
            "t": round(sim_time_s, 3),
            "resource_type": resource_type,
            "prop_id": busy.prop_id,
            "requested_by": actor_id,
            "held_by": busy.holder_actor_id,
            "room_id": busy.current_room_id,
        }
        self.contention_log.append(rec)
        return None, rec

    def release(
        self,
        prop_id: str,
        actor_id: str,
        sim_time_s: float,
        *,
        new_room_id: str | None = None,
        new_xyz: list[float] | None = None,
        new_floor_index: int | None = None,
    ) -> None:
        slot = self.slots.get(prop_id)
        if slot is None or slot.holder_actor_id != actor_id:
            return
        slot.holder_actor_id = None
        if new_room_id is not None:
            slot.current_room_id = new_room_id
        if new_xyz is not None:
            slot.current_xyz = [round(float(v), 4) for v in new_xyz]
        if new_floor_index is not None:
            slot.floor_index = int(new_floor_index)
        self.transfer_log.append(
            {
                "t": round(sim_time_s, 3),
                "event": "release",
                "prop_id": prop_id,
                "resource_type": slot.resource_type,
                "actor_id": actor_id,
                "room_id": slot.current_room_id,
                "xyz": list(slot.current_xyz),
            }
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "slots": {k: asdict(v) for k, v in self.slots.items()},
            "contention_log": deepcopy(self.contention_log),
            "transfer_log": deepcopy(self.transfer_log),
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.slots = {k: ResourceSlot(**v) for k, v in data.get("slots", {}).items()}
        self.contention_log = deepcopy(data.get("contention_log", []))
        self.transfer_log = deepcopy(data.get("transfer_log", []))


class BehaviorEngine:
    """Executes SimLife-style activities, resource contention, and persistent environment side effects."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.rooms_by_id: dict[str, RoomSpec] = {r.room_id: r for r in spec.structure.rooms}
        self.openings_by_room: dict[str, list[str]] = {}
        for op in spec.structure.openings:
            if "exterior" in op.connects or op.door_mode == "none":
                continue
            for rid in op.connects:
                self.openings_by_room.setdefault(rid, []).append(op.opening_id)

        self.ledger = ResourceLedger(spec)
        self.profiles: dict[str, HumanProfile] = {}
        self.activity_queues: dict[str, list[dict[str, Any]]] = {}
        self.activity_index: dict[str, int] = {}
        self.active_holds: dict[str, str] = {}  # actor_id -> prop_id currently held
        self.last_stop_counts: dict[str, int] = {}
        self.actor_last_room: dict[str, str | None] = {}

        # Persistent environmental state deltas (L1 -> L2)
        self.door_angles_deg: dict[str, float] = {
            op.opening_id: float(op.initial_angle_deg)
            for op in spec.structure.openings
            if op.door_mode != "none" and "exterior" not in op.connects
        }
        self.moved_props: dict[str, dict[str, Any]] = {}  # prop_id -> {xyz, yaw, room_id, moved_by, t}
        self.spawned_surface_items: dict[str, dict[str, Any]] = {}  # item_id -> spec dict
        self.removed_surface_items: list[dict[str, Any]] = []
        self.light_overrides: dict[str, float] = {}  # room_id -> intensity factor
        self.dynamic_spills: dict[str, dict[str, Any]] = {}  # spill_id -> {floor_index, room_id, bounds_xy, active, ...}
        self.activity_log: list[dict[str, Any]] = []
        self.evolution_rules: list[EvolutionRule] = []
        self.enabled: bool = False
        self._item_seq: int = 0
        self._spill_seq: int = 0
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
        p = next((pr for pr in self.spec.props if pr.prop_id == prop_id), None)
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
        """Verify a movable prop's true footprint clears room walls, door sweeps, and all other props in `rm`."""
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
            p_xyz = self.moved_props[p.prop_id]["xyz"] if p.prop_id in self.moved_props else (list(p.pose_xyz_yaw[:3]) if p.pose_xyz_yaw else None)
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

    def _apply_door_usd(self, stage: Any, world_root: str, opening_id: str, angle_deg: float) -> None:
        self.door_angles_deg[opening_id] = round(float(angle_deg), 2)
        if stage is None:
            return
        try:
            from pxr import UsdPhysics

            joint = stage.GetPrimAtPath(f"{world_root}/Architecture/Door_{opening_id}_hinge")
            if joint and joint.IsValid():
                drive = UsdPhysics.DriveAPI.Get(joint, "angular")
                if drive:
                    if not drive.GetTargetPositionAttr().HasAuthoredValue():
                        drive.CreateTargetPositionAttr(float(angle_deg))
                    drive.GetStiffnessAttr().Set(80.0)
                    drive.GetTargetPositionAttr().Set(float(angle_deg))
        except Exception:
            pass

    def _apply_prop_pose_usd(
        self,
        stage: Any,
        world_root: str,
        prop_id: str,
        xyz: list[float],
        yaw_rad: float,
    ) -> None:
        if stage is None:
            return
        try:
            from pxr import Gf, UsdGeom

            prim = stage.GetPrimAtPath(f"{world_root}/Props/{prop_id}")
            if not prim or not prim.IsValid():
                return
            xf = UsdGeom.Xformable(prim)
            ops = xf.GetOrderedXformOps()
            wrote_t = False
            for op in ops:
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
                    wrote_t = True
                elif op.GetOpType() == UsdGeom.XformOp.TypeRotateZ:
                    op.Set(float(math.degrees(yaw_rad)))
            if not wrote_t:
                xf.MakeMatrixXform().Set(
                    Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw_rad)))
                    * Gf.Matrix4d().SetTranslate(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
                )
        except Exception:
            pass

    def _apply_surface_item_usd(self, stage: Any, world_root: str, item: dict[str, Any], visible: bool) -> None:
        if stage is None:
            return
        try:
            from pxr import Gf, UsdGeom

            path = f"{world_root}/Props/{item['prop_id']}"
            prim = stage.GetPrimAtPath(path)
            if visible:
                if not prim or not prim.IsValid():
                    cube = UsdGeom.Cube.Define(stage, path)
                    cube.CreateSizeAttr(1.0)
                    xf = UsdGeom.Xformable(cube.GetPrim())
                    sz = item["size_xyz"]
                    px, py, pz = item["pose_xyz"]
                    xf.AddTranslateOp().Set(Gf.Vec3d(px, py, pz + sz[2] * 0.5))
                    xf.AddScaleOp().Set(Gf.Vec3f(sz[0], sz[1], sz[2]))
                else:
                    UsdGeom.Imageable(prim).MakeVisible()
            elif prim and prim.IsValid():
                UsdGeom.Imageable(prim).MakeInvisible()
        except Exception:
            pass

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
        """Find a collision-free (x, y, z) slot on top of `parent` clearing all existing tabletop props."""
        px, py, pz = self._parent_current_xyz(parent)
        p_sz = parent.attributes.get("size_xyz", [0.6, 0.5, 0.8])
        # Compute axis-aligned half-extents of parent top surface accounting for parent yaw
        pyaw = float(
            self.moved_props[parent.prop_id]["yaw_rad"]
            if parent.prop_id in self.moved_props
            else (parent.pose_xyz_yaw[3] if parent.pose_xyz_yaw else 0.0)
        )
        ca, sa = abs(math.cos(pyaw)), abs(math.sin(pyaw))
        eff_hx = 0.5 * (float(p_sz[0]) * ca + float(p_sz[1]) * sa)
        eff_hy = 0.5 * (float(p_sz[0]) * sa + float(p_sz[1]) * ca)
        top_z = float(parent.attributes.get("support_top_z", pz + float(p_sz[2])))

        ihx = float(item_size_xyz[0]) * 0.5
        ihy = float(item_size_xyz[1]) * 0.5
        max_dx = max(0.0, eff_hx - ihx - 0.02)
        max_dy = max(0.0, eff_hy - ihy - 0.02)

        # Gather all existing items currently resting on this parent
        occupied: list[tuple[float, float, float, float]] = []
        for p in self.spec.props:
            if p.parent_prop_id == parent.prop_id or p.attributes.get("supported_by") == parent.prop_id:
                if p.pose_xyz_yaw:
                    osz = p.attributes.get("size_xyz", [0.2, 0.2, 0.2])
                    occupied.append((float(p.pose_xyz_yaw[0]), float(p.pose_xyz_yaw[1]), float(osz[0]) * 0.5, float(osz[1]) * 0.5))
        for irec in self.spawned_surface_items.values():
            if irec.get("parent_prop_id") == parent.prop_id:
                ip = irec["pose_xyz"]
                isz = irec["size_xyz"]
                occupied.append((float(ip[0]), float(ip[1]), float(isz[0]) * 0.5, float(isz[1]) * 0.5))

        # Candidate offsets across the top surface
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
        # Check moved movable receptacles in this room first (e.g. crash cart parked in corridor/ward)
        for pid, mv in self.moved_props.items():
            if mv["room_id"] == room_id:
                p = next((pr for pr in self.spec.props if pr.prop_id == pid), None)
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
        if not self.enabled:
            return []
        events: list[str] = []

        # 1. Track room occupancy for automatic lighting circuits & movable prop escorting
        occupied_rooms: set[str] = set()
        for aid, st in actor_states.items():
            rm = self._room_at(st.x, st.y, st.z)
            cur_rid = rm.room_id if rm else None
            if cur_rid:
                occupied_rooms.add(cur_rid)
            prev_rid = self.actor_last_room.get(aid)
            if cur_rid != prev_rid:
                # Entered a new room: switch room light ON if previously dimmed
                if cur_rid and self.light_overrides.get(cur_rid, 1.0) < 0.9:
                    self._apply_light(stage, lighting_ctrl, cur_rid, 1.0)
                    events.append(f"behavior:light_on:{cur_rid}:{aid}")
                # Open connecting hinged door slightly on transit if closed
                if cur_rid and prev_rid:
                    for op in self.spec.structure.openings:
                        if set(op.connects) == {cur_rid, prev_rid} and op.door_mode != "none":
                            prof = self.profiles.get(aid)
                            ang = prof.leaves_door_open_deg if prof else 60.0
                            self._apply_door_usd(stage, world_root, op.opening_id, ang)
                            events.append(f"behavior:door_state:{op.opening_id}:{ang:.0f}")
                self.actor_last_room[aid] = cur_rid

            # If this actor is holding a movable resource (e.g. crash cart / wheelchair), escort it smoothly!
            held_pid = self.active_holds.get(aid)
            if held_pid and held_pid in self.ledger.slots and self.ledger.slots[held_pid].movable_by_actor:
                # Only update XY smoothly when on same floor level (not mid-stair) and pose is collision-free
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

            # 2. Check activity stop completion transitions
            prev_stops = self.last_stop_counts.get(aid, 0)
            cur_stops = int(getattr(st, "stops_completed", 0))
            if cur_stops > prev_stops:
                self.last_stop_counts[aid] = cur_stops
                ev_list = self._on_actor_stop_reached(
                    aid, st, rm, sim_time_s, stage, lighting_ctrl, spatial_fields, world_root
                )
                events.extend(ev_list)

        # 3. Auto-dim vacated service/work rooms across all 6 themes when empty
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
        self.activity_index[actor_id] = (idx + 1) % len(queue)
        room_id = rm.room_id if rm is not None else "corridor_f0"
        floor_idx = rm.floor_index if rm is not None else 0

        status = "completed"
        acquired_pid: str | None = None
        req_rtype = act.get("required_resource_type")
        if req_rtype and actor_id not in self.active_holds:
            pid, contention = self.ledger.try_acquire(
                req_rtype,
                actor_id,
                sim_time_s,
                preferred_floor=act.get("preferred_floor"),
                specific_prop_id=act.get("specific_prop_id"),
            )
            if pid is not None:
                acquired_pid = pid
                self.active_holds[actor_id] = pid
                events.append(f"behavior:acquire:{actor_id}:{pid}")
            elif contention is not None:
                status = "contended_reordered" if act.get("fallback_activity_id") else "contended_waiting"
                events.append(f"behavior:contention:{actor_id}:{contention['prop_id']}:{status}")

        # Release & park resource if requested by this activity step (only at a collision-free spot!)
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
                park_xyz = park_xyz or [round(st.x, 4), round(st.y, 4), round((rm.elevation_z if rm else st.z) + 0.002, 4)]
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
            events.append(f"behavior:park:{actor_id}:{held_pid}:{park_room}")

        # Side effect 1: explicit door state override
        if act.get("leave_door_angle_deg") is not None:
            for oid in self.openings_by_room.get(room_id, []):
                self._apply_door_usd(stage, world_root, oid, float(act["leave_door_angle_deg"]))
                events.append(f"behavior:door_set:{oid}:{act['leave_door_angle_deg']}")

        # Side effect 2: place surface item on counter / desk / crash_cart (with tabletop overlap check)
        if act.get("place_surface_item") and status in ("completed", "contended_reordered"):
            item_cfg = act["place_surface_item"]
            pref_cats = tuple(item_cfg.get("parent_categories", ("crash_cart", "counter", "desk", "cabinet")))
            item_sz = list(item_cfg.get("size_xyz", [0.10, 0.10, 0.18]))
            parent = self._find_surface_parent(room_id, pref_cats)
            if parent is None and acquired_pid:
                parent = next((p for p in self.spec.props if p.prop_id == acquired_pid), None)
            slot_xyz = self._find_free_surface_slot(parent, item_sz) if parent is not None else None
            if parent is not None and slot_xyz is not None:
                self._item_seq += 1
                item_id = f"live_item_{self._item_seq:03d}_{item_cfg['tag']}"
                item_rec = {
                    "prop_id": item_id,
                    "category": str(item_cfg["category"]),
                    "room_id": parent.room_id if parent.prop_id not in self.moved_props else self.moved_props[parent.prop_id]["room_id"],
                    "parent_prop_id": parent.prop_id,
                    "pose_xyz": [slot_xyz[0], slot_xyz[1], slot_xyz[2]],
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
        if act.get("create_spill") and status in ("completed", "contended_reordered"):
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
            "spawned_surface_items": deepcopy(self.spawned_surface_items),
            "removed_surface_items": deepcopy(self.removed_surface_items),
            "light_overrides": deepcopy(self.light_overrides),
            "dynamic_spills": deepcopy(self.dynamic_spills),
            "activity_log": deepcopy(self.activity_log),
            "item_seq": self._item_seq,
            "spill_seq": self._spill_seq,
        }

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
        self.enabled = bool(data.get("enabled", self.enabled))
        if "ledger" in data:
            self.ledger.restore(data["ledger"])
        self.activity_index = deepcopy(data.get("activity_index", {}))
        self.active_holds = deepcopy(data.get("active_holds", {}))
        self.last_stop_counts = deepcopy(data.get("last_stop_counts", {}))
        self.actor_last_room = deepcopy(data.get("actor_last_room", {}))
        self.door_angles_deg = deepcopy(data.get("door_angles_deg", {}))
        self.moved_props = deepcopy(data.get("moved_props", {}))
        self.spawned_surface_items = deepcopy(data.get("spawned_surface_items", {}))
        self.removed_surface_items = deepcopy(data.get("removed_surface_items", []))
        self.light_overrides = deepcopy(data.get("light_overrides", {}))
        self.dynamic_spills = deepcopy(data.get("dynamic_spills", {}))
        self.activity_log = deepcopy(data.get("activity_log", []))
        self._item_seq = int(data.get("item_seq", 0))
        self._spill_seq = int(data.get("spill_seq", 0))

        # Re-apply persistent stage states deterministically
        for oid, ang in self.door_angles_deg.items():
            self._apply_door_usd(stage, world_root, oid, ang)
        for pid, mv in self.moved_props.items():
            self._apply_prop_pose_usd(stage, world_root, pid, mv["xyz"], mv["yaw_rad"])
        for irec in self.spawned_surface_items.values():
            self._apply_surface_item_usd(stage, world_root, irec, visible=True)
        for rid, fac in self.light_overrides.items():
            self._apply_light(stage, lighting_ctrl, rid, fac)
        if spatial_fields is not None:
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
    """Attach 6 theme-aligned SimLife profiles, routines, contention chains, and 5 side-effect types."""
    from sillage.runtime.actors.routines import populate_routine_actors

    eff_theme = theme or spec.meta.theme or "hospital_clinic"
    cfg = _THEME_SIMLIFE_PROFILES.get(eff_theme, _THEME_SIMLIFE_PROFILES["hospital_clinic"])

    out, routine_report = populate_routine_actors(
        spec,
        count=num_actors,
        seed=seed,
        allow_multifloor=(spec.meta.num_floors >= 2),
    )

    primary_rtype = cfg["primary_resource"]
    secondary_rtype = cfg["secondary_resource"]
    prim_props = [p for p in out.props if p.attributes.get("resource_type") == primary_rtype]
    f0_prim_id = next((p.prop_id for p in prim_props if p.room_id.startswith("f0_")), prim_props[0].prop_id if prim_props else None)
    f1_prim_id = next((p.prop_id for p in prim_props if not p.room_id.startswith("f0_")), f0_prim_id)

    roles = cfg["roles"]
    r0, r1, r2, r3, r4, r5 = cfg["rooms"]
    it0, it1, it2, it3, it4 = cfg["items"]

    def _item_dict(it: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "category": it[0],
            "tag": it[1],
            "size_xyz": list(it[2]),
            "material_hint": it[3],
            "parent_categories": list(it[4]),
        }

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
                    "activity_id": f"{roles[0]}_round_hold",
                    "label": f"round_hold_{primary_rtype}",
                    "target_room_role": r1,
                    "leave_door_angle_deg": 65.0,
                    "create_spill": {"half_span_m": 0.65, "friction_static": 0.22, "friction_dynamic": 0.18},
                    "place_surface_item": _item_dict(it1),
                },
                {
                    "activity_id": f"{roles[0]}_park_primary",
                    "label": f"park_{primary_rtype}",
                    "target_room_role": r1,
                    "release_held_resource": True,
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
                    "specific_prop_id": f0_prim_id,
                    "fallback_activity_id": f"{roles[3]}_desk_notes",
                    "place_surface_item": _item_dict(it4),
                },
                {
                    "activity_id": f"{roles[3]}_followup",
                    "label": "followup_check",
                    "target_room_role": r1,
                    "required_resource_type": primary_rtype,
                    "specific_prop_id": f0_prim_id,
                    "fallback_activity_id": f"{roles[3]}_followup_notes",
                    "leave_door_angle_deg": 75.0,
                    "remove_surface_item_tag": it4[1],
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
    }


def attach_hospital_simlife_behaviors(
    spec: WorldSpec,
    *,
    num_actors: int = 6,
    seed: int = 7001,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Backwards-compatible wrapper attaching SimLife behaviors for `hospital_clinic`."""
    return attach_simlife_behaviors(spec, theme="hospital_clinic", num_actors=num_actors, seed=seed)


def export_snapshot_as_world_spec(
    base_spec: WorldSpec,
    behavior_summary: dict[str, Any],
    *,
    actor_states: dict[str, Any] | None = None,
    sim_time_s: float = 90.0,
    branch_suffix: str = "L2_snapshot",
) -> tuple[WorldSpec, dict[str, Any]]:
    """Extract a self-contained L2 initial-state `WorldSpec` and `L1 -> L2` change ledger from a live snapshot.

    The returned L2 spec can be compiled directly, continued as an intact world, or fed
    straight into `plan_causal_disaster()` so disaster evolution inherits the exact
    live state at time `t` (moved carts, open doors, spawned tabletop items, active spills, actor poses).
    """
    out = base_spec.model_copy(deep=True)
    out.meta.world_id = f"{base_spec.meta.world_id}_{branch_suffix}"
    out.meta.tags = [t for t in out.meta.tags if not t.startswith("l2_from:")] + [
        f"l2_from:{base_spec.meta.world_id}",
        f"snapshot_t_s:{round(sim_time_s, 2)}",
    ]

    # 1. Bake retained door opening angles
    door_deltas: list[dict[str, Any]] = []
    door_angles = behavior_summary.get("door_angles_deg", {})
    for op in out.structure.openings:
        if op.opening_id in door_angles:
            new_ang = float(door_angles[op.opening_id])
            old_ang = float(op.initial_angle_deg)
            if abs(new_ang - old_ang) > 0.5:
                op.initial_angle_deg = max(-105.0, min(105.0, new_ang))
                if abs(new_ang) >= 20.0 and op.door_mode == "closed_pushable":
                    op.door_mode = "ajar"
                door_deltas.append(
                    {"opening_id": op.opening_id, "before_deg": old_ang, "after_deg": op.initial_angle_deg}
                )

    # 2. Bake moved movable props (crash carts, wheelchairs, dynamic chairs)
    moved_deltas: list[dict[str, Any]] = []
    moved_props = behavior_summary.get("moved_props", {})
    for prop in out.props:
        if prop.prop_id in moved_props:
            mv = moved_props[prop.prop_id]
            old_pose = list(prop.pose_xyz_yaw) if prop.pose_xyz_yaw else None
            old_room = prop.room_id
            xyz = mv["xyz"]
            yaw = float(mv.get("yaw_rad", prop.pose_xyz_yaw[3] if prop.pose_xyz_yaw else 0.0))
            prop.pose_xyz_yaw = (float(xyz[0]), float(xyz[1]), float(xyz[2]), yaw)
            prop.room_id = str(mv["room_id"])
            prop.attributes["l2_moved_by"] = mv.get("moved_by")
            prop.attributes["l2_moved_from_room"] = old_room
            prop.attributes["l2_origin_pose_xyz_yaw"] = old_pose
            moved_deltas.append(
                {
                    "prop_id": prop.prop_id,
                    "category": prop.category,
                    "from_room": old_room,
                    "to_room": prop.room_id,
                    "from_pose": old_pose,
                    "to_pose": list(prop.pose_xyz_yaw),
                    "moved_by": mv.get("moved_by"),
                }
            )

    # 3. Materialize spawned surface small objects as real PropSpecs with `parent_prop_id`
    spawned_deltas: list[dict[str, Any]] = []
    existing_ids = {p.prop_id for p in out.props}
    for iid, irec in behavior_summary.get("spawned_surface_items", {}).items():
        if iid in existing_ids:
            continue
        px, py, pz = irec["pose_xyz"]
        out.props.append(
            PropSpec(
                prop_id=iid,
                category=str(irec["category"]),
                room_id=str(irec["room_id"]),
                placement="explicit",
                parent_prop_id=str(irec["parent_prop_id"]),
                pose_xyz_yaw=(float(px), float(py), float(pz), 0.0),
                physics_mode="static",
                attributes={
                    "size_xyz": list(irec["size_xyz"]),
                    "material_hint": str(irec.get("material_hint", "glass")),
                    "procedural": True,
                    "supported_by": str(irec["parent_prop_id"]),
                    "snap_to_support": True,
                    "l2_placed_by": irec.get("placed_by"),
                    "l2_tag": irec.get("tag"),
                },
            )
        )
        spawned_deltas.append(dict(irec))

    # 4. Bake active dynamic wet spills as floor-bound friction patches
    active_spills: list[dict[str, Any]] = []
    for sid, srec in behavior_summary.get("dynamic_spills", {}).items():
        if not srec.get("active"):
            continue
        (x0, y0), (x1, y1) = srec["bounds_xy"]
        out.disturbances.physics_forces.append(
            PhysicsForceSpec(
                event_id=sid,
                kind="friction_patch",
                bounds_xy=((float(x0), float(y0)), (float(x1), float(y1))),
                floor_index=int(srec.get("floor_index", 0)),
                room_id=str(srec.get("room_id", "")),
                friction_static=float(srec["friction_static"]),
                friction_dynamic=float(srec["friction_dynamic"]),
            )
        )
        active_spills.append(dict(srec))

    # 5. Record lighting overrides & freeze actor poses at snapshot time t
    light_overrides = dict(behavior_summary.get("light_overrides", {}))
    for r in out.structure.rooms:
        if r.room_id in light_overrides:
            r.attributes["l2_light_factor"] = light_overrides[r.room_id]

    actor_snapshots: list[dict[str, Any]] = []
    if actor_states:
        for actor in out.actors:
            st = actor_states.get(actor.actor_id)
            if st is None:
                continue
            x = float(st["x"] if isinstance(st, dict) else st.x)
            y = float(st["y"] if isinstance(st, dict) else st.y)
            z = float(st["z"] if isinstance(st, dict) else st.z)
            yaw = float(st["yaw_rad"] if isinstance(st, dict) else st.yaw_rad)
            act_lbl = str(st["activity"] if isinstance(st, dict) else st.activity)
            actor.elevation_z = z
            actor.waypoints_xyz = [(round(x, 4), round(y, 4), round(z, 4))]
            actor.waypoints_xy = [(round(x, 4), round(y, 4))]
            actor_snapshots.append(
                {
                    "actor_id": actor.actor_id,
                    "role": actor.role,
                    "xyz": [round(x, 4), round(y, 4), round(z, 4)],
                    "yaw_rad": round(yaw, 4),
                    "activity": act_lbl,
                    "source": "continuous_from_L2",
                }
            )

    ledger = {
        "source_L1_world_id": base_spec.meta.world_id,
        "L2_world_id": out.meta.world_id,
        "snapshot_time_s": round(sim_time_s, 3),
        "door_deltas": door_deltas,
        "moved_props": moved_deltas,
        "spawned_surface_items": spawned_deltas,
        "removed_surface_items": list(behavior_summary.get("removed_surface_items", [])),
        "light_overrides": light_overrides,
        "active_spills": active_spills,
        "all_spills": list(behavior_summary.get("dynamic_spills", {}).values()),
        "contention_log": list(behavior_summary.get("contention_log", [])),
        "actor_snapshots": actor_snapshots,
    }
    return out, ledger


@dataclass
class OfflineActorState:
    """Lightweight pure-Python actor kinematic state for Tier 0 (no-pxr) SimLife rollouts."""

    x: float
    y: float
    z: float
    yaw_rad: float = 0.0
    activity: str = "walk"
    stops_completed: int = 0
    wp_idx: int = 1
    pause_until_s: float = 0.0


def run_offline_simlife(
    spec: WorldSpec,
    *,
    duration_s: float = 180.0,
    dt: float = 0.5,
    snapshot_at_s: float | None = None,
) -> dict[str, Any]:
    """Run a pure-Python Tier 0 SimLife rollout (actors + BehaviorEngine + SpatialFieldEngine).

    Requires zero OpenUSD (`pxr`) and zero GPU. Returns the final `BehaviorEngine` summary,
    exported L2 `WorldSpec`, `L1 -> L2` change ledger, actor states, and optional midpoint
    snapshot dictionary for determinism verification.
    """
    from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine

    beh = BehaviorEngine(spec)
    sf = SpatialFieldEngine(spec)
    states: dict[str, OfflineActorState] = {}
    polylines: dict[str, list[tuple[float, float, float]]] = {}
    speeds: dict[str, float] = {}

    for actor in spec.actors:
        pts = list(actor.waypoints_xyz) if actor.waypoints_xyz else [
            (p[0], p[1], float(actor.elevation_z)) for p in actor.waypoints_xy
        ]
        if not pts:
            pts = [(2.0, 6.0, float(actor.elevation_z))]
        polylines[actor.actor_id] = pts
        speeds[actor.actor_id] = max(0.5, float(actor.speed_mps or 1.05))
        x0, y0, z0 = pts[0]
        states[actor.actor_id] = OfflineActorState(
            x=float(x0),
            y=float(y0),
            z=float(z0),
            yaw_rad=0.0,
            wp_idx=1 if len(pts) > 1 else 0,
        )

    n_steps = max(1, int(round(duration_s / dt)))
    mid_snap: dict[str, Any] | None = None
    all_events: list[str] = []

    for step_idx in range(1, n_steps + 1):
        t = round(step_idx * dt, 4)
        for aid, st in states.items():
            pts = polylines[aid]
            if len(pts) <= 1:
                continue
            if t < st.pause_until_s:
                st.activity = "pause"
                continue
            tx, ty, tz = pts[st.wp_idx]
            dx, dy, dz = tx - st.x, ty - st.y, tz - st.z
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            step_dist = speeds[aid] * dt
            if dist <= step_dist + 1e-4:
                st.x, st.y, st.z = float(tx), float(ty), float(tz)
                st.stops_completed += 1
                st.wp_idx = (st.wp_idx + 1) % len(pts)
                st.pause_until_s = t + 1.5
                st.activity = "stop"
            else:
                inv = step_dist / dist
                st.x += dx * inv
                st.y += dy * inv
                st.z += dz * inv
                if math.hypot(dx, dy) > 1e-4:
                    st.yaw_rad = math.atan2(dy, dx)
                st.activity = "walk"

        evs = beh.step(None, t, states, spatial_fields=sf)
        if evs:
            all_events.extend(evs)
        sf.step_smoke_diffusion(t, door_angles_deg=beh.door_angles_deg)

        if snapshot_at_s is not None and mid_snap is None and t >= snapshot_at_s:
            mid_snap = {
                "sim_time_s": t,
                "behavior": beh.snapshot(),
                "spatial_fields": sf.snapshot(),
                "actors": {aid: asdict(st) for aid, st in states.items()},
            }

    summary = beh.summary()
    l2_spec, ledger = export_snapshot_as_world_spec(
        spec, summary, actor_states=states, sim_time_s=duration_s
    )
    return {
        "summary": summary,
        "l2_spec": l2_spec,
        "ledger": ledger,
        "actor_states": {aid: asdict(st) for aid, st in states.items()},
        "spatial_fields": sf.snapshot(),
        "events_count": len(all_events),
        "midpoint_snapshot": mid_snap,
    }
