"""Kinematic multi-floor elevator state machine synced to OpenUSD stage prims."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from sillage.specs.world_spec import ElevatorCoreSpec, WorldSpec


@dataclass
class ElevatorState:
    elevator_id: str
    current_floor: int
    target_floor: int
    current_z: float
    phase: str = "idle"  # idle | door_opening | door_open | door_closing | moving
    door_open_frac: float = 0.0
    phase_timer_s: float = 0.0
    call_queue: list[int] = field(default_factory=list)
    trips_completed: int = 0
    door_cycles: int = 0
    last_time_s: float | None = None
    patrol_dir: int = 1


class ElevatorController:
    """Drives all ElevatorCoreSpec shafts in a WorldSpec with exact snapshot/restore."""

    DOOR_TRANSITION_S: float = 1.2
    DOOR_DWELL_S: float = 3.0
    IDLE_PATROL_S: float = 4.0

    def __init__(self, spec: WorldSpec, *, auto_patrol: bool = True) -> None:
        self.spec = spec
        self.auto_patrol = auto_patrol
        self._elevators: dict[str, ElevatorCoreSpec] = {
            ev.elevator_id: ev for ev in getattr(spec.structure, "elevators", ())
        }
        self._floor_z: dict[int, float] = {}
        for r in spec.structure.rooms:
            self._floor_z.setdefault(r.floor_index, float(r.elevation_z))
        self._states: dict[str, ElevatorState] = {}
        self.telemetry: dict[str, dict[str, Any]] = {}
        for ev in self._elevators.values():
            z0 = self._floor_z.get(ev.initial_floor, 0.0)
            if ev.fault_mode == "stalled_between_floors" and len(ev.floor_indices) >= 2:
                fs = sorted(ev.floor_indices)
                z0 = 0.5 * (self._floor_z.get(fs[0], 0.0) + self._floor_z.get(fs[1], 3.2))
            self._states[ev.elevator_id] = ElevatorState(
                elevator_id=ev.elevator_id,
                current_floor=ev.initial_floor,
                target_floor=ev.initial_floor,
                current_z=z0,
                phase="fault" if ev.fault_mode != "normal" else "door_open",
                door_open_frac=0.42 if ev.fault_mode == "jammed_half_open" else (1.0 if ev.fault_mode == "normal" else 0.0),
            )
            self._record_telemetry(ev, self._states[ev.elevator_id])

    @property
    def elevator_ids(self) -> list[str]:
        return list(self._elevators.keys())

    def request_floor(self, elevator_id: str, floor_index: int) -> bool:
        ev = self._elevators.get(elevator_id)
        st = self._states.get(elevator_id)
        if ev is None or st is None or ev.fault_mode != "normal":
            return False
        if floor_index not in ev.floor_indices:
            return False
        if floor_index not in st.call_queue and not (
            st.target_floor == floor_index and st.phase in ("moving", "door_opening", "door_open")
        ):
            st.call_queue.append(int(floor_index))
        return True

    def is_boarding_ready(self, elevator_id: str, floor_index: int) -> bool:
        ev = self._elevators.get(elevator_id)
        st = self._states.get(elevator_id)
        if ev is None or st is None or ev.fault_mode != "normal":
            return False
        return st.current_floor == floor_index and st.phase == "door_open" and st.door_open_frac >= 0.85

    def car_center_xyz(self, elevator_id: str) -> tuple[float, float, float] | None:
        ev = self._elevators.get(elevator_id)
        st = self._states.get(elevator_id)
        if ev is None or st is None:
            return None
        (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
        return (0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1), float(st.current_z))

    def _record_telemetry(self, ev: ElevatorCoreSpec, st: ElevatorState) -> None:
        self.telemetry[ev.elevator_id] = {
            "floor": st.current_floor,
            "target_floor": st.target_floor,
            "z": round(st.current_z, 4),
            "phase": st.phase,
            "door_open_frac": round(st.door_open_frac, 3),
            "trips_completed": st.trips_completed,
            "door_cycles": st.door_cycles,
            "fault_mode": ev.fault_mode,
        }

    def _sync_usd(self, stage: Any, ev: ElevatorCoreSpec, st: ElevatorState, world_root: str = "/World") -> None:
        if stage is None:
            return
        from pxr import Gf

        root = world_root.rstrip("/")
        ev_root = f"{root}/Architecture/Elevator_{ev.elevator_id}"
        (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
        ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)

        car_prim = stage.GetPrimAtPath(f"{ev_root}/Car")
        if car_prim.IsValid():
            attr = car_prim.GetAttribute("xformOp:translate")
            if attr.IsValid():
                attr.Set(Gf.Vec3d(ecx, ecy, float(st.current_z)))

        if ev.fault_mode != "normal":
            return

        is_horiz = ev.door_side in ("S", "N")
        wt = 0.14
        fx_wall, fy_wall, f_span = (
            (ecx, ey0 + wt * 0.5, ex1 - ex0)
            if ev.door_side == "S"
            else (ecx, ey1 - wt * 0.5, ex1 - ex0)
            if ev.door_side == "N"
            else (ex0 + wt * 0.5, ecy, ey1 - ey0)
            if ev.door_side == "W"
            else (ex1 - wt * 0.5, ecy, ey1 - ey0)
        )
        dw = min(ev.door_width_m, f_span - 0.24)
        leaf_w = dw * 0.495
        dh = ev.door_height_m

        for fl in ev.floor_indices:
            open_f = st.door_open_frac if fl == st.current_floor else 0.0
            fz = self._floor_z.get(fl, fl * 3.2)
            for sgn, dtag in ((-1.0, "Left"), (1.0, "Right")):
                dp = stage.GetPrimAtPath(f"{ev_root}/HallDoor_F{fl}_{dtag}")
                if not dp.IsValid():
                    continue
                t_attr = dp.GetAttribute("xformOp:translate")
                if not t_attr.IsValid():
                    continue
                base_off = sgn * (leaf_w * 0.5 + open_f * leaf_w * 0.92)
                dc = (
                    (fx_wall + base_off, fy_wall, fz + dh * 0.5)
                    if is_horiz
                    else (fx_wall, fy_wall + base_off, fz + dh * 0.5)
                )
                t_attr.Set(Gf.Vec3d(*dc))

    def step(self, stage: Any, sim_time_s: float, world_root: str = "/World") -> list[str]:
        events: list[str] = []
        for eid, ev in self._elevators.items():
            st = self._states[eid]
            if ev.fault_mode != "normal":
                self._record_telemetry(ev, st)
                continue
            dt = 0.0 if st.last_time_s is None else max(0.0, sim_time_s - st.last_time_s)
            st.last_time_s = sim_time_s
            floors = sorted(ev.floor_indices)

            if st.phase == "door_opening":
                st.door_open_frac = min(1.0, st.door_open_frac + dt / self.DOOR_TRANSITION_S)
                if st.door_open_frac >= 1.0 - 1e-6:
                    st.door_open_frac = 1.0
                    st.phase = "door_open"
                    st.phase_timer_s = 0.0
                    st.door_cycles += 1
                    events.append(f"elevator:{eid}:door_open_f{st.current_floor}")
            elif st.phase == "door_open":
                st.phase_timer_s += dt
                if st.phase_timer_s >= self.DOOR_DWELL_S:
                    if st.call_queue:
                        nxt = st.call_queue.pop(0)
                        if nxt != st.current_floor:
                            st.target_floor = nxt
                            st.phase = "door_closing"
                            st.phase_timer_s = 0.0
                    elif self.auto_patrol and len(floors) >= 2:
                        idx = floors.index(st.current_floor) if st.current_floor in floors else 0
                        if idx + st.patrol_dir >= len(floors) or idx + st.patrol_dir < 0:
                            st.patrol_dir *= -1
                        st.target_floor = floors[idx + st.patrol_dir]
                        st.phase = "door_closing"
                        st.phase_timer_s = 0.0
                    else:
                        st.phase = "idle"
                        st.phase_timer_s = 0.0
            elif st.phase == "idle":
                st.phase_timer_s += dt
                if st.call_queue:
                    nxt = st.call_queue.pop(0)
                    if nxt != st.current_floor:
                        st.target_floor = nxt
                        st.phase = "door_closing" if st.door_open_frac > 0.01 else "moving"
                        st.phase_timer_s = 0.0
                    else:
                        st.phase = "door_opening"
                elif self.auto_patrol and st.phase_timer_s >= self.IDLE_PATROL_S and len(floors) >= 2:
                    idx = floors.index(st.current_floor) if st.current_floor in floors else 0
                    if idx + st.patrol_dir >= len(floors) or idx + st.patrol_dir < 0:
                        st.patrol_dir *= -1
                    st.target_floor = floors[idx + st.patrol_dir]
                    st.phase = "door_closing" if st.door_open_frac > 0.01 else "moving"
                    st.phase_timer_s = 0.0
            elif st.phase == "door_closing":
                st.door_open_frac = max(0.0, st.door_open_frac - dt / self.DOOR_TRANSITION_S)
                if st.door_open_frac <= 1e-6:
                    st.door_open_frac = 0.0
                    st.phase = "moving"
                    st.phase_timer_s = 0.0
                    events.append(f"elevator:{eid}:depart_f{st.current_floor}_to_f{st.target_floor}")
            elif st.phase == "moving":
                target_z = self._floor_z.get(st.target_floor, st.target_floor * 3.2)
                dz = target_z - st.current_z
                step_z = ev.speed_mps * dt
                if abs(dz) <= step_z + 1e-5:
                    st.current_z = target_z
                    st.current_floor = st.target_floor
                    st.trips_completed += 1
                    st.phase = "door_opening"
                    st.phase_timer_s = 0.0
                    events.append(f"elevator:{eid}:arrived_f{st.current_floor}")
                else:
                    st.current_z += step_z if dz > 0 else -step_z

            self._sync_usd(stage, ev, st, world_root=world_root)
            self._record_telemetry(ev, st)
        return events

    def snapshot(self) -> dict[str, Any]:
        return {eid: asdict(st) for eid, st in self._states.items()}

    def restore(self, data: dict[str, Any], stage: Any = None, world_root: str = "/World") -> None:
        if not data:
            return
        for eid, row in data.items():
            if eid in self._elevators:
                st = ElevatorState(**row)
                self._states[eid] = st
                self._sync_usd(stage, self._elevators[eid], st, world_root=world_root)
                self._record_telemetry(self._elevators[eid], st)
