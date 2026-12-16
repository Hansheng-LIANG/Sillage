"""SimLife profiles, activities, evolution rules, and spatial-handoff resource ledger (M9)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from typing import Any

from sillage.specs.world_spec import WorldSpec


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
    reserved_by_actor_id: str | None = None
    floor_index: int = 0


class ResourceLedger:
    """Tracks shared building resources with strict spatial handoff (reserve -> arrive -> handoff -> release)."""

    def __init__(self, spec: WorldSpec) -> None:
        rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
        self.slots: dict[str, ResourceSlot] = {}
        self.contention_log: list[dict[str, Any]] = []
        self.transfer_log: list[dict[str, Any]] = []
        self.reservation_log: list[dict[str, Any]] = []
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
                reserved_by_actor_id=None,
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
        actor_room_id: str | None = None,
        actor_floor_index: int | None = None,
        actor_xyz: tuple[float, float, float] | list[float] | None = None,
        require_spatial_handoff: bool = True,
        max_reach_m: float = 8.0,
    ) -> tuple[str | None, dict[str, Any] | None]:
        """Attempt physical handoff of an idle resource of `resource_type`.

        Enforces spatial legality when `require_spatial_handoff=True`:
          - Never transfers a prop across floors or from a different room.
          - If all matching slots are held by another actor, records genuine contention.
          - If an idle slot exists only in another room/floor, logs a reservation without teleporting it.
        """
        cands = [
            s
            for s in self.slots.values()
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

        def _spatially_reachable(slot: ResourceSlot) -> tuple[bool, float | None]:
            dist_m: float | None = None
            if actor_xyz is not None and len(slot.current_xyz) >= 3:
                dist_m = math.dist(
                    (float(actor_xyz[0]), float(actor_xyz[1]), float(actor_xyz[2])),
                    (float(slot.current_xyz[0]), float(slot.current_xyz[1]), float(slot.current_xyz[2])),
                )
            if not require_spatial_handoff:
                return True, dist_m
            if actor_floor_index is not None and int(actor_floor_index) != int(slot.floor_index):
                return False, dist_m
            if actor_room_id is not None and actor_room_id != slot.current_room_id:
                return False, dist_m
            if dist_m is not None and dist_m > max_reach_m:
                return False, dist_m
            return True, dist_m

        # 1. Try free slot that is physically colocated with actor
        remote_free: ResourceSlot | None = None
        busy_slots: list[ResourceSlot] = []
        for s in cands:
            if s.holder_actor_id is not None:
                busy_slots.append(s)
                continue
            ok_reach, dist_m = _spatially_reachable(s)
            if ok_reach:
                s.holder_actor_id = actor_id
                s.reserved_by_actor_id = None
                self.transfer_log.append(
                    {
                        "t": round(sim_time_s, 3),
                        "event": "acquire",
                        "prop_id": s.prop_id,
                        "resource_type": resource_type,
                        "actor_id": actor_id,
                        "room_id": s.current_room_id,
                        "actor_room_id": actor_room_id if actor_room_id is not None else s.current_room_id,
                        "prop_floor_index": int(s.floor_index),
                        "actor_floor_index": int(actor_floor_index) if actor_floor_index is not None else int(s.floor_index),
                        "handoff_distance_m": round(dist_m, 4) if dist_m is not None else None,
                    }
                )
                return s.prop_id, None
            if remote_free is None:
                remote_free = s

        # 2. If all matching slots are occupied by someone else -> log genuine contention!
        if busy_slots and remote_free is None:
            busy = busy_slots[0]
            rec = {
                "t": round(sim_time_s, 3),
                "resource_type": resource_type,
                "prop_id": busy.prop_id,
                "requested_by": actor_id,
                "held_by": busy.holder_actor_id,
                "room_id": busy.current_room_id,
                "actor_room_id": actor_room_id,
                "actor_floor_index": actor_floor_index,
                "prop_floor_index": int(busy.floor_index),
            }
            self.contention_log.append(rec)
            return None, rec

        # 3. Free slot exists only in another room/floor -> reserve without teleporting!
        if remote_free is not None:
            if remote_free.reserved_by_actor_id is None:
                remote_free.reserved_by_actor_id = actor_id
            self.reservation_log.append(
                {
                    "t": round(sim_time_s, 3),
                    "event": "reserve_deferred_not_colocated",
                    "prop_id": remote_free.prop_id,
                    "resource_type": resource_type,
                    "actor_id": actor_id,
                    "prop_room_id": remote_free.current_room_id,
                    "prop_floor_index": int(remote_free.floor_index),
                    "actor_room_id": actor_room_id,
                    "actor_floor_index": actor_floor_index,
                }
            )
            return None, None

        return None, None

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
        slot.reserved_by_actor_id = None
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
                "prop_floor_index": int(slot.floor_index),
                "xyz": list(slot.current_xyz),
            }
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "slots": {k: asdict(v) for k, v in self.slots.items()},
            "contention_log": deepcopy(self.contention_log),
            "transfer_log": deepcopy(self.transfer_log),
            "reservation_log": deepcopy(self.reservation_log),
        }

    def restore(self, data: dict[str, Any]) -> None:
        slots_out: dict[str, ResourceSlot] = {}
        for k, v in data.get("slots", {}).items():
            row = dict(v)
            row.setdefault("reserved_by_actor_id", None)
            slots_out[k] = ResourceSlot(**row)
        self.slots = slots_out
        self.contention_log = deepcopy(data.get("contention_log", []))
        self.transfer_log = deepcopy(data.get("transfer_log", []))
        self.reservation_log = deepcopy(data.get("reservation_log", []))
