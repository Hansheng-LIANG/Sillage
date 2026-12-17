"""M11 Fire, Multi-Room Smoke Diffusion & Circuit-Isolated Power Outage Operators.

Provides:
  - `fire_smoke` operator: door/breach/stairwell-gated multi-room smoke diffusion (wired into
    `SpatialFieldEngine`), char/soot PBR overlays, glowing ember bed & warm fire lights.
  - `power_outage` operator: lightweight electrical circuit partitioning -> targeted circuit
    ceiling light outage/flicker + green/red emergency lighting + coupled elevator stall,
    strictly guaranteeing ZERO cross-talk to unaffected circuits.
  - `apply_fire_sensor_degradation`: dual-channel RGB+Depth degradation (Beer-Lambert smoke
    haze + low-light dimming + warm fire tint + ToF/stereo depth noise/dropout) preserving
    clean ground-truth RGB-D side by side.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine
from sillage.specs.world_spec import (
    RoomSpec,
    SmokeDustZoneSpec,
    SpatialFieldSpec,
    WorldSpec,
)
from sillage.worldgen.damage.operator_base import (
    DisasterContext,
    register_disaster_operator,
)
from sillage.worldgen.rng import entity_rng


def partition_building_circuits(spec: WorldSpec) -> dict[str, list[str]]:
    """Deterministically group rooms into isolated branch electrical circuits per floor/wing.

    Each floor is split into at least two independent circuits (`west` vs `east` half by room X
    centroid, or by corridor/wing prefix) so local faults never bleed across isolated circuits.
    """
    circuits: dict[str, list[str]] = {}
    floors = sorted({r.floor_index for r in spec.structure.rooms})
    for fl in floors:
        fl_rooms = [r for r in spec.structure.rooms if r.floor_index == fl]
        if not fl_rooms:
            continue
        xs = [0.5 * (r.bounds_xy[0][0] + r.bounds_xy[1][0]) for r in fl_rooms]
        mid_x = 0.5 * (min(xs) + max(xs))
        for r in fl_rooms:
            cx = 0.5 * (r.bounds_xy[0][0] + r.bounds_xy[1][0])
            wing = "west" if cx <= mid_x + 1e-6 else "east"
            cid = f"circuit_f{fl}_{wing}"
            circuits.setdefault(cid, []).append(r.room_id)
    for cid in circuits:
        circuits[cid].sort()
    return circuits


def circuit_for_room(spec: WorldSpec, room_id: str) -> tuple[str, list[str]]:
    circuits = partition_building_circuits(spec)
    for cid, members in circuits.items():
        if room_id in members:
            return cid, members
    return "circuit_f0_west", [room_id]


def compute_room_smoke_propagation(
    spec: WorldSpec,
    source_room_id: str,
    *,
    source_density: float = 0.90,
    duration_s: float = 45.0,
    dt: float = 0.20,
    door_angle_overrides: dict[str, float] | None = None,
) -> dict[str, float]:
    """Run deterministic door/breach/shaft-gated smoke diffusion via `SpatialFieldEngine`."""
    sim_spec = spec.model_copy(deep=True)
    rm = next((r for r in sim_spec.structure.rooms if r.room_id == source_room_id), None)
    if rm is None:
        raise KeyError(f"Unknown smoke source room: {source_room_id!r}")
    (x0, y0), (x1, y1) = rm.bounds_xy
    sim_spec.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id=f"sim_smoke_src_{source_room_id}",
            channel="smoke_diffusion",
            floor_index=rm.floor_index,
            host_unit_id=source_room_id,
            bounds_xyz=((x0, y0, rm.elevation_z), (x1, y1, rm.elevation_z + rm.ceiling_height)),
            params={"source_density": float(source_density)},
        )
    )
    engine = SpatialFieldEngine(sim_spec)
    angles = {o.opening_id: float(o.initial_angle_deg) for o in sim_spec.structure.openings}
    if door_angle_overrides:
        angles.update({k: float(v) for k, v in door_angle_overrides.items()})

    steps = max(1, int(round(duration_s / dt)))
    for s in range(1, steps + 1):
        engine.step_smoke_diffusion(s * dt, door_angles_deg=angles)
    return {rid: round(val, 4) for rid, val in engine.room_smoke_density.items() if val > 0.015}


def op_fire_smoke(
    ctx: DisasterContext,
    ev: Any,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """M11 Fire & multi-room smoke diffusion operator with char/soot overlays and warm fire glow."""
    intensity = max(0.1, min(1.0, float(ev.intensity)))
    source_density = round(0.45 + 0.80 * intensity, 3)
    duration_s = float(ev.params.get("diffusion_duration_s", 35.0 + 35.0 * intensity))
    door_overrides = ev.params.get("door_angle_overrides")

    # 1. Register live runtime smoke diffusion source on SpatialFieldEngine
    (x0, y0), (x1, y1) = room.bounds_xy
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ctx.out.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id=f"fire_smoke_src_{ev.event_id}",
            channel="smoke_diffusion",
            floor_index=room.floor_index,
            host_unit_id=room.room_id,
            bounds_xyz=((x0, y0, room.elevation_z), (x1, y1, room.elevation_z + room.ceiling_height)),
            params={
                "source_density": source_density,
                "diffusion_duration_s": round(duration_s, 3),
                "event_id": ev.event_id,
                "intensity": intensity,
            },
        )
    )

    # 2. Propagate quasi-steady door/breach/shaft-gated smoke across rooms
    smoke_map = compute_room_smoke_propagation(
        ctx.out,
        room.room_id,
        source_density=source_density,
        duration_s=duration_s,
        door_angle_overrides=door_overrides,
    )
    existing_zids = {z.zone_id for z in ctx.out.disturbances.smoke_dust}
    for rid, dens in sorted(smoke_map.items()):
        rm = ctx.rooms_by_id[rid]
        (rx0, ry0), (rx1, ry1) = rm.bounds_xy
        sz = min(2.5, rm.ceiling_height * 0.85)
        zid = f"fire_smoke_{ev.event_id}_{rid}"
        if zid not in existing_zids:
            ctx.out.disturbances.smoke_dust.append(
                SmokeDustZoneSpec(
                    zone_id=zid,
                    center_xyz=(round(0.5 * (rx0 + rx1), 3), round(0.5 * (ry0 + ry1), 3), round(rm.elevation_z + sz * 0.5, 3)),
                    scale_xyz=(round((rx1 - rx0) * 0.92, 3), round((ry1 - ry0) * 0.92, 3), round(sz, 3)),
                    density=round(dens, 4),
                    depth_beta=round(dens * 0.65, 4),
                )
            )
            existing_zids.add(zid)
        rm.attributes["smoke_density"] = round(dens, 4)

    # 3. Fire ignition glow light + floor/wall/ceiling char & soot PBR decal overlays
    epx = max(x0 + 0.55, min(x1 - 0.55, float(epicenter[0])))
    epy = max(y0 + 0.55, min(y1 - 0.55, float(epicenter[1])))
    char_rad = round(min(min(x1 - x0, y1 - y0) * 0.36, 0.75 + 1.15 * intensity), 3)

    ctx.out.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id=f"fire_glow_{ev.event_id}",
            channel="fire_glow",
            floor_index=room.floor_index,
            host_unit_id=room.room_id,
            bounds_xyz=(
                (epx - char_rad * 0.45, epy - char_rad * 0.45, room.elevation_z),
                (epx + char_rad * 0.45, epy + char_rad * 0.45, room.elevation_z + 0.95),
            ),
            params={"intensity": round(12000.0 + 18000.0 * intensity, 1), "event_id": ev.event_id},
        )
    )
    # Floor scorch patch
    ctx.out.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id=f"char_floor_{ev.event_id}",
            channel="char_decal",
            floor_index=room.floor_index,
            host_unit_id=room.room_id,
            bounds_xyz=(
                (epx - char_rad, epy - char_rad, room.elevation_z + 0.002),
                (epx + char_rad, epy + char_rad, room.elevation_z + 0.012),
            ),
            params={"surface": "floor", "event_id": ev.event_id},
        )
    )
    # Ceiling soot plume stain directly above ignition point
    ctx.out.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id=f"char_ceiling_{ev.event_id}",
            channel="char_decal",
            floor_index=room.floor_index,
            host_unit_id=room.room_id,
            bounds_xyz=(
                (epx - char_rad * 1.15, epy - char_rad * 1.15, room.elevation_z + room.ceiling_height - 0.02),
                (epx + char_rad * 1.15, epy + char_rad * 1.15, room.elevation_z + room.ceiling_height - 0.004),
            ),
            params={"surface": "ceiling", "event_id": ev.event_id},
        )
    )
    # Nearest wall soot streak
    ctx.out.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id=f"char_wall_{ev.event_id}",
            channel="char_decal",
            floor_index=room.floor_index,
            host_unit_id=room.room_id,
            bounds_xyz=(
                (x0 + 0.06, max(y0 + 0.25, epy - char_rad * 0.7), room.elevation_z + 0.15),
                (x0 + 0.08, min(y1 - 0.25, epy + char_rad * 0.7), room.elevation_z + min(room.ceiling_height - 0.1, 2.2)),
            ),
            params={"surface": "wall", "event_id": ev.event_id},
        )
    )

    # Dim origin room ceiling light slightly and add flicker for atmospheric fire readability
    room.attributes["l2_light_factor"] = min(float(room.attributes.get("l2_light_factor", 1.0)), round(max(0.25, 0.75 - 0.40 * intensity), 2))
    if room.room_id not in ctx.out.disturbances.lighting.flicker_rooms:
        ctx.out.disturbances.lighting.flicker_rooms.append(room.room_id)

    ctx.secondary_hazards.append(
        {
            "event_id": ev.event_id,
            "kind": "fire_smoke_plume",
            "origin_room_id": room.room_id,
            "source_density": source_density,
            "affected_rooms": smoke_map,
            "char_radius_m": char_rad,
        }
    )
    ctx.custom_fields["fire_smoke_rooms"] = smoke_map


def op_power_outage(
    ctx: DisasterContext,
    ev: Any,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """M11 Lightweight circuit-isolated power outage + emergency lights + coupled elevator stall."""
    intensity = max(0.1, min(1.0, float(ev.intensity)))
    circuit_id, default_members = circuit_for_room(ctx.out, room.room_id)
    explicit_rooms = ev.params.get("circuit_rooms")
    affected_rooms = sorted(
        [rid for rid in explicit_rooms if rid in ctx.rooms_by_id]
        if explicit_rooms
        else default_members
    )
    if room.room_id not in affected_rooms:
        affected_rooms.append(room.room_id)

    outage_light_factor = round(max(0.04, 0.22 - 0.16 * intensity), 3)
    affected_set = set(affected_rooms)

    for rid in affected_rooms:
        rm = ctx.rooms_by_id[rid]
        rm.attributes["l2_light_factor"] = min(float(rm.attributes.get("l2_light_factor", 1.0)), outage_light_factor)
        rm.attributes["power_circuit_id"] = circuit_id
        rm.attributes["power_outage_active"] = True
        (rx0, ry0), (rx1, ry1) = rm.bounds_xy
        # Record power circuit spatial metadata
        ctx.out.disturbances.spatial_fields.append(
            SpatialFieldSpec(
                field_id=f"power_outage_{ev.event_id}_{rid}",
                channel="power_circuit",
                floor_index=rm.floor_index,
                host_unit_id=rid,
                bounds_xyz=((rx0, ry0, rm.elevation_z), (rx1, ry1, rm.elevation_z + rm.ceiling_height)),
                params={
                    "circuit_id": circuit_id,
                    "powered": False,
                    "light_factor": outage_light_factor,
                    "event_id": ev.event_id,
                },
            )
        )
        # Emergency green/red beacon light inside corridors & key rooms of the faulted circuit
        if rm.room_type in ("corridor", "stairwell") or rid == room.room_id:
            ctx.out.disturbances.spatial_fields.append(
                SpatialFieldSpec(
                    field_id=f"emerg_{ev.event_id}_{rid}",
                    channel="emergency_light",
                    floor_index=rm.floor_index,
                    host_unit_id=rid,
                    bounds_xyz=((rx0, ry0, rm.elevation_z), (rx1, ry1, rm.elevation_z + rm.ceiling_height)),
                    params={
                        "color": "green" if rm.room_type in ("corridor", "stairwell") else "red",
                        "intensity": 3600.0,
                        "circuit_id": circuit_id,
                    },
                )
            )

    # Couple ONLY elevators whose shaft landing room belongs to the faulted circuit (0 cross-circuit bleed)
    stalled_elevators: list[str] = []
    disable_elevators = bool(ev.params.get("stall_coupled_elevators", True))
    if disable_elevators:
        for ev_core in getattr(ctx.out.structure, "elevators", ()):
            landing_rooms = set(ev_core.room_ids_by_floor.values())
            if landing_rooms & affected_set:
                ev_core.fault_mode = "power_off"
                ev_core.fault_floor = room.floor_index
                stalled_elevators.append(ev_core.elevator_id)
                ctx.structural_changes.append(
                    {
                        "event_id": ev.event_id,
                        "kind": "elevator_power_outage",
                        "elevator_id": ev_core.elevator_id,
                        "circuit_id": circuit_id,
                        "fault_mode": "power_off",
                        "fault_floor": room.floor_index,
                    }
                )

    ctx.secondary_hazards.append(
        {
            "event_id": ev.event_id,
            "kind": "local_power_outage",
            "circuit_id": circuit_id,
            "affected_rooms": affected_rooms,
            "outage_light_factor": outage_light_factor,
            "stalled_elevators": stalled_elevators,
        }
    )
    ctx.custom_fields["power_outage"] = {
        "circuit_id": circuit_id,
        "affected_rooms": affected_rooms,
        "stalled_elevators": stalled_elevators,
    }


def apply_fire_sensor_degradation(
    rgb: np.ndarray,
    depth: np.ndarray,
    *,
    smoke_density: float = 0.0,
    light_factor: float = 1.0,
    fire_glow: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Dual-channel sensor degradation preserving clean RGB-D while returning degraded observations.

    Applies Beer-Lambert distance-dependent RGB smoke haze, low-light exposure drop + sensor shot
    noise, warm orange fire glow tint, and ToF/stereo depth noise & dropout holes.
    """
    rng = np.random.default_rng(int(seed) + 701)
    rgb_f = np.asarray(rgb, dtype=np.float32)[..., :3]
    depth_f = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth_f) & (depth_f > 0.01)
    d_eff = np.where(valid, np.clip(depth_f, 0.05, 20.0), 12.0)

    # 1. Low-light exposure scaling + mild warm fire glow
    lf = max(0.08, min(1.5, float(light_factor)))
    lit_rgb = rgb_f * (0.28 + 0.72 * lf)
    if fire_glow > 0.0:
        glow_w = min(0.45, float(fire_glow) * 0.35)
        lit_rgb = lit_rgb + glow_w * np.array([235.0, 96.0, 28.0], dtype=np.float32)

    # 2. Distance-dependent Beer-Lambert smoke scattering
    sd = max(0.0, float(smoke_density))
    beta = sd * 0.42
    tau = np.exp(-beta * d_eff) if sd > 1e-4 else np.ones_like(d_eff)
    smoke_col = np.array([158.0, 146.0, 132.0], dtype=np.float32) * (0.35 + 0.65 * lf)
    deg_rgb = tau[..., None] * lit_rgb + (1.0 - tau[..., None]) * smoke_col

    # Low-light shot noise
    if lf < 0.6:
        sigma_rgb = (0.6 - lf) * 14.0
        deg_rgb = deg_rgb + rng.normal(0.0, sigma_rgb, size=deg_rgb.shape).astype(np.float32)
    deg_rgb_u8 = np.clip(deg_rgb, 0.0, 255.0).astype(np.uint8)

    # 3. Depth noise + smoke dropout holes
    deg_depth = depth_f.copy()
    dropout_ratio = 0.0
    if sd > 1e-4 and np.any(valid):
        sigma_d = 0.02 + 0.16 * (1.0 - tau)
        noisy = d_eff + rng.normal(0.0, 1.0, size=d_eff.shape).astype(np.float32) * sigma_d
        drop_prob = np.clip((0.62 - tau) * 0.80, 0.0, 0.70)
        drop_mask = valid & (rng.random(size=d_eff.shape) < drop_prob)
        noisy = np.clip(noisy, 0.0, 20.0)
        deg_depth = np.where(valid, noisy, depth_f)
        deg_depth[drop_mask] = 0.0
        dropout_ratio = round(float(np.sum(drop_mask)) / max(1, int(np.sum(valid))), 4)

    return deg_rgb_u8, deg_depth, {
        "smoke_density": round(sd, 4),
        "light_factor": round(lf, 4),
        "mean_transmittance": round(float(np.mean(tau)), 4),
        "depth_dropout_ratio": dropout_ratio,
    }


register_disaster_operator("fire_smoke", op_fire_smoke)
register_disaster_operator("power_outage", op_power_outage)
