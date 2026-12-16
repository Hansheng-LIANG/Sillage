"""Pure-Python Tier 0 SimLife rollout sharing dwell/stop trigger semantics with runtime `ActorManager` (M9)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from typing import Any

from sillage.runtime.actors.snapshot_export import export_snapshot_as_world_spec
from sillage.specs.world_spec import WorldSpec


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

    Shares the exact positive-dwell stop completion rule with `ActorManager` so transit corners
    never spuriously fire work activities.
    """
    from sillage.runtime.actors.behavior_system import BehaviorEngine
    from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine

    beh = BehaviorEngine(spec)
    sf = SpatialFieldEngine(spec)
    states: dict[str, OfflineActorState] = {}
    polylines: dict[str, list[tuple[float, float, float]]] = {}
    speeds: dict[str, float] = {}
    actors_by_id = {a.actor_id: a for a in spec.actors}

    for actor in spec.actors:
        pts = (
            list(actor.waypoints_xyz)
            if actor.waypoints_xyz
            else [(p[0], p[1], float(actor.elevation_z)) for p in actor.waypoints_xy]
        )
        if not pts:
            pts = [(2.0, 6.0, float(actor.elevation_z))]
        polylines[actor.actor_id] = pts
        speeds[actor.actor_id] = max(0.5, float(actor.speed_mps or 1.05))
        x0, y0, z0 = pts[0]
        init_yaw = (
            float(actor.initial_yaw_rad)
            if actor.initial_yaw_rad is not None
            else (
                math.atan2(pts[1][1] - y0, pts[1][0] - x0)
                if len(pts) >= 2 and math.hypot(pts[1][0] - x0, pts[1][1] - y0) > 1e-4
                else 0.0
            )
        )
        states[actor.actor_id] = OfflineActorState(
            x=float(x0),
            y=float(y0),
            z=float(z0),
            yaw_rad=init_yaw,
            wp_idx=1 if len(pts) > 1 else 0,
        )

    n_steps = max(1, int(round(duration_s / dt)))
    mid_snap: dict[str, Any] | None = None
    snap_beh_summary: dict[str, Any] | None = None
    snap_actor_states: dict[str, OfflineActorState] | None = None
    snap_time_s: float | None = None
    all_events: list[str] = []

    for step_idx in range(1, n_steps + 1):
        t = round(step_idx * dt, 4)
        for aid, st in states.items():
            pts = polylines[aid]
            if len(pts) <= 1:
                continue
            if t < st.pause_until_s:
                continue
            actor = actors_by_id[aid]
            tx, ty, tz = pts[st.wp_idx]
            dx, dy, dz = tx - st.x, ty - st.y, tz - st.z
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            step_dist = speeds[aid] * dt
            if dist <= step_dist + 1e-4:
                st.x, st.y, st.z = float(tx), float(ty), float(tz)
                if math.hypot(dx, dy) > 1e-4:
                    st.yaw_rad = math.atan2(dy, dx)
                if actor.routine:
                    dwell = float(actor.dwell_by_wp.get(st.wp_idx, 0.0))
                    if dwell > 0.0:
                        st.pause_until_s = t + dwell
                        st.activity = actor.activity_by_wp.get(st.wp_idx, "dwell")
                        st.stops_completed += 1
                    else:
                        st.activity = "walk"
                else:
                    if st.wp_idx in (0, len(pts) - 1):
                        st.pause_until_s = t + 0.6
                        st.stops_completed += 1
                        st.activity = "stop"
                    else:
                        st.activity = "walk"
                st.wp_idx = (st.wp_idx + 1) % len(pts)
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
            snap_time_s = t
            snap_beh_summary = beh.summary()
            snap_actor_states = deepcopy(states)
            mid_snap = {
                "sim_time_s": t,
                "behavior": beh.snapshot(),
                "spatial_fields": sf.snapshot(),
                "actors": {aid: asdict(st) for aid, st in states.items()},
            }

    full_summary = beh.summary()
    export_summary = snap_beh_summary if snap_beh_summary is not None else full_summary
    export_actors = snap_actor_states if snap_actor_states is not None else states
    export_time_s = snap_time_s if snap_time_s is not None else duration_s
    l2_spec, ledger = export_snapshot_as_world_spec(
        spec, export_summary, actor_states=export_actors, sim_time_s=export_time_s
    )
    return {
        "summary": full_summary,
        "snapshot_summary": export_summary,
        "snapshot_time_s": export_time_s,
        "l2_spec": l2_spec,
        "ledger": ledger,
        "actor_states": {aid: asdict(st) for aid, st in states.items()},
        "snapshot_actor_states": {aid: asdict(st) for aid, st in export_actors.items()},
        "spatial_fields": sf.snapshot(),
        "events_count": len(all_events),
        "midpoint_snapshot": mid_snap,
    }
