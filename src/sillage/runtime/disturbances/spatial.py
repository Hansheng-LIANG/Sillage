"""Spatial-unit anchored disturbance rules decoupled from hardcoded world coordinates.

Bind lighting glare, smoke/dust zones, flickering/blackout rooms, slippery
corridor patches, and doorway drafts to architectural units (`room_role`,
`room_id`, `window_facing`, `floor_index`) so one disturbance recipe transfers
cleanly across any modular building topology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sillage.specs.world_spec import (
    PhysicsForceSpec,
    RoomSpec,
    SmokeDustZoneSpec,
    SpatialFieldSpec,
    WorldSpec,
)
import math
from sillage.worldgen.modular.geometry_utils import (
    exterior_wall_outward_normal,
    normal_to_cardinal,
    normal_to_sun_azimuth_deg,
)


@dataclass
class SpatialDisturbanceRule:
    """One position-anchored disturbance specification resolved against WorldSpec topology."""

    rule_id: str
    kind: str  # window_backlight | room_smoke | room_flicker | corridor_slippery | opening_draft
    floor_index: int | None = None
    room_id: str | None = None
    room_role: str | None = None
    window_facing: str | None = None  # "N" | "S" | "E" | "W"
    params: dict[str, Any] = field(default_factory=dict)


def _match_rooms(spec: WorldSpec, rule: SpatialDisturbanceRule) -> list[RoomSpec]:
    matched = []
    for rm in spec.structure.rooms:
        if rule.floor_index is not None and rm.floor_index != rule.floor_index:
            continue
        if rule.room_id is not None and rm.room_id != rule.room_id:
            continue
        if rule.room_role is not None:
            role = str(rm.attributes.get("role") or rm.room_type)
            if role != rule.room_role and rm.room_type != rule.room_role:
                continue
        matched.append(rm)
    return matched


def _window_facing_side(room: RoomSpec, xy: tuple[float, float]) -> str | None:
    """Determine true exterior wall facing using the polygon edge outward normal (supports concave rooms)."""
    normal = exterior_wall_outward_normal(room, xy)
    if normal is not None:
        return normal_to_cardinal(*normal)
    (x0, y0), (x1, y1) = room.bounds_xy
    wx, wy = xy
    if abs(wy - y0) < 0.03:
        return "S"
    if abs(wy - y1) < 0.03:
        return "N"
    if abs(wx - x0) < 0.03:
        return "W"
    if abs(wx - x1) < 0.03:
        return "E"
    return None


def _azimuth_into_window(side: str, room: RoomSpec | None = None, xy: tuple[float, float] | None = None) -> float:
    """Return sun azimuth (deg) shining inward through an exterior window."""
    if room is not None and xy is not None:
        normal = exterior_wall_outward_normal(room, xy)
        if normal is not None:
            return normal_to_sun_azimuth_deg(*normal)
    return {"S": -90.0, "N": 90.0, "E": 0.0, "W": 180.0}[side]


def apply_spatial_disturbances(
    spec: WorldSpec,
    rules: list[SpatialDisturbanceRule | dict[str, Any]],
) -> tuple[WorldSpec, dict[str, Any]]:
    """Resolve spatial disturbance rules against `spec`'s real geometry and return `(new_spec, report)`."""
    out = spec.model_copy(deep=True)
    rooms_by_id = {r.room_id: r for r in out.structure.rooms}
    resolved: list[dict[str, Any]] = []

    for raw in rules:
        rule = raw if isinstance(raw, SpatialDisturbanceRule) else SpatialDisturbanceRule(**raw)
        p = rule.params

        if rule.kind == "window_backlight":
            # Find matching exterior window on target floor/room/facing
            chosen_win = None
            chosen_side = None
            for op in out.structure.openings:
                if "exterior" not in op.connects:
                    continue
                rid = op.connects[0] if op.connects[1] == "exterior" else op.connects[1]
                rm = rooms_by_id.get(rid)
                if rm is None:
                    continue
                if rule.floor_index is not None and rm.floor_index != rule.floor_index:
                    continue
                if rule.room_id is not None and rm.room_id != rule.room_id:
                    continue
                side = _window_facing_side(rm, op.center_xy)
                if rule.window_facing and side != rule.window_facing:
                    continue
                chosen_win = (op, rm)
                chosen_side = side or "S"
                break
            if chosen_win is None:
                # Fallback to any exterior window
                for op in out.structure.openings:
                    if "exterior" in op.connects:
                        rid = op.connects[0] if op.connects[1] == "exterior" else op.connects[1]
                        rm = rooms_by_id[rid]
                        chosen_win = (op, rm)
                        chosen_side = _window_facing_side(rm, op.center_xy) or "S"
                        break
            if chosen_win is not None:
                op, rm = chosen_win
                az = _azimuth_into_window(chosen_side, rm, op.center_xy)
                el = float(p.get("sun_elevation_deg", 14.0))
                intensity = float(p.get("sun_intensity", 6200.0))
                out.disturbances.lighting.sun_azimuth_deg = az
                out.disturbances.lighting.sun_elevation_deg = el
                out.disturbances.lighting.sun_intensity = intensity
                out.disturbances.lighting.exposure_ev = float(p.get("exposure_ev", 0.35))
                resolved.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": rule.kind,
                        "bound_opening_id": op.opening_id,
                        "bound_room_id": rm.room_id,
                        "window_facing": chosen_side,
                        "sun_azimuth_deg": az,
                        "sun_elevation_deg": el,
                        "sun_intensity": intensity,
                    }
                )

        elif rule.kind == "room_smoke":
            targets = _match_rooms(out, rule)[: int(p.get("max_rooms", 1))]
            for rm in targets:
                (x0, y0), (x1, y1) = rm.bounds_xy
                cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                sx = min(float(p.get("max_span_m", 4.5)), (x1 - x0) * 0.78)
                sy = min(float(p.get("max_span_m", 4.5)), (y1 - y0) * 0.78)
                sz = min(2.2, rm.ceiling_height * 0.75)
                zone = SmokeDustZoneSpec(
                    zone_id=f"{rule.rule_id}_{rm.room_id}",
                    center_xyz=(round(cx, 3), round(cy, 3), round(rm.elevation_z + sz * 0.5, 3)),
                    scale_xyz=(round(sx, 3), round(sy, 3), round(sz, 3)),
                    density=float(p.get("density", 0.55)),
                    depth_beta=float(p.get("depth_beta", 0.35)),
                )
                out.disturbances.smoke_dust.append(zone)
                resolved.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": rule.kind,
                        "bound_room_id": rm.room_id,
                        "zone_id": zone.zone_id,
                        "center_xyz": list(zone.center_xyz),
                        "scale_xyz": list(zone.scale_xyz),
                    }
                )

        elif rule.kind == "room_flicker":
            targets = _match_rooms(out, rule)
            bound_ids = []
            for rm in targets:
                if rm.room_id not in out.disturbances.lighting.flicker_rooms:
                    out.disturbances.lighting.flicker_rooms.append(rm.room_id)
                bound_ids.append(rm.room_id)
            resolved.append(
                {
                    "rule_id": rule.rule_id,
                    "kind": rule.kind,
                    "bound_rooms": bound_ids,
                }
            )

        elif rule.kind == "corridor_slippery":
            rule_corr = SpatialDisturbanceRule(
                rule_id=rule.rule_id,
                kind=rule.kind,
                floor_index=rule.floor_index if rule.floor_index is not None else 0,
                room_role="corridor",
            )
            targets = _match_rooms(out, rule_corr)
            frac0, frac1 = p.get("span_fraction", (0.32, 0.62))
            for rm in targets:
                (x0, y0), (x1, y1) = rm.bounds_xy
                void = rm.attributes.get("atrium_void_xy")
                if void:
                    py0, py1 = y0, float(void[0][1])
                elif rm.polygon:
                    ys = sorted({pt[1] for pt in rm.polygon})
                    py0, py1 = ys[0], ys[1]
                else:
                    py0, py1 = y0, y1
                px0 = round(x0 + (x1 - x0) * frac0, 3)
                px1 = round(x0 + (x1 - x0) * frac1, 3)
                ev = PhysicsForceSpec(
                    event_id=f"{rule.rule_id}_{rm.room_id}",
                    kind="friction_patch",
                    bounds_xy=((px0, round(py0 + 0.12, 3)), (px1, round(py1 - 0.12, 3))),
                    bounds_z=(round(rm.elevation_z - 0.08, 3), round(rm.elevation_z + 0.15, 3)),
                    floor_index=rm.floor_index,
                    room_id=rm.room_id,
                    friction_static=float(p.get("friction_static", 0.25)),
                    friction_dynamic=float(p.get("friction_dynamic", 0.20)),
                )
                out.disturbances.physics_forces.append(ev)
                out.disturbances.spatial_fields.append(
                    SpatialFieldSpec(
                        field_id=ev.event_id,
                        channel="surface_friction",
                        floor_index=rm.floor_index,
                        host_unit_id=rm.room_id,
                        bounds_xyz=(
                            (px0, round(py0 + 0.12, 3), round(rm.elevation_z - 0.08, 3)),
                            (px1, round(py1 - 0.12, 3), round(rm.elevation_z + 0.15, 3)),
                        ),
                        params={
                            "friction_static": ev.friction_static,
                            "friction_dynamic": ev.friction_dynamic,
                        },
                    )
                )
                resolved.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": rule.kind,
                        "bound_room_id": rm.room_id,
                        "bounds_xy": [list(ev.bounds_xy[0]), list(ev.bounds_xy[1])],
                        "friction_static": ev.friction_static,
                    }
                )

        elif rule.kind == "opening_draft":
            targets = _match_rooms(out, rule)
            target_ids = {r.room_id for r in targets}
            for op in out.structure.openings:
                if "exterior" in op.connects:
                    continue
                hit = next((rid for rid in op.connects if rid in target_ids), None)
                if hit is None:
                    continue
                from sillage.specs.structure import contains as _poly_contains
                from sillage.worldgen.compiler.geometry import opening_wall_yaw, outline as _rm_outline

                rm = rooms_by_id[hit]
                ox, oy = float(op.center_xy[0]), float(op.center_xy[1])
                wyaw = opening_wall_yaw(rm, (ox, oy))
                nx_w, ny_w = -math.sin(wyaw), math.cos(wyaw)
                # Orient wind normal cleanly into target room `rm` (N04)
                rm_poly = _rm_outline(rm)
                if not _poly_contains(rm_poly, ox + 0.18 * nx_w, oy + 0.18 * ny_w):
                    if _poly_contains(rm_poly, ox - 0.18 * nx_w, oy - 0.18 * ny_w):
                        nx_w, ny_w = -nx_w, -ny_w
                mag = float(p.get("force_mag_n", 18.0))
                force = (round(nx_w * mag, 4), round(ny_w * mag, 4), 0.0)
                t0 = float(p.get("trigger_time_s", 4.0))
                dur = float(p.get("duration_s", 3.0))
                ev = PhysicsForceSpec(
                    event_id=f"{rule.rule_id}_{op.opening_id}",
                    kind="sustained_wind",
                    trigger_time_s=t0,
                    force_n=force,
                    duration_s=dur,
                    frame="world",
                    bounds_xy=((round(ox - 1.0, 3), round(oy - 1.0, 3)), (round(ox + 1.0, 3), round(oy + 1.0, 3))),
                    bounds_z=(round(rm.elevation_z, 3), round(rm.elevation_z + op.height_m, 3)),
                    floor_index=rm.floor_index,
                    room_id=rm.room_id,
                )
                out.disturbances.physics_forces.append(ev)
                out.disturbances.spatial_fields.append(
                    SpatialFieldSpec(
                        field_id=ev.event_id,
                        channel="wind_force",
                        floor_index=rm.floor_index,
                        host_unit_id=op.opening_id,
                        bounds_xyz=(
                            (round(ox - 1.0, 3), round(oy - 1.0, 3), round(rm.elevation_z, 3)),
                            (round(ox + 1.0, 3), round(oy + 1.0, 3), round(rm.elevation_z + op.height_m, 3)),
                        ),
                        gate_opening_ids=[op.opening_id],
                        active_window_s=(t0, t0 + dur),
                        params={"force_n": list(force), "room_id": rm.room_id},
                    )
                )
                resolved.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": rule.kind,
                        "bound_opening_id": op.opening_id,
                        "bound_room_id": rm.room_id,
                        "force_n": list(force),
                    }
                )
                break

        elif rule.kind == "atrium_skylight_glare":
            atrium_rooms = [r for r in out.structure.rooms if r.attributes.get("has_atrium")]
            if atrium_rooms:
                rm = atrium_rooms[0]
                el = float(p.get("sun_elevation_deg", 56.0))
                intensity = float(p.get("sun_intensity", 7200.0))
                out.disturbances.lighting.sun_elevation_deg = el
                out.disturbances.lighting.sun_intensity = intensity
                out.disturbances.lighting.exposure_ev = float(p.get("exposure_ev", 0.45))
                resolved.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": rule.kind,
                        "bound_room_id": rm.room_id,
                        "sun_elevation_deg": el,
                        "sun_intensity": intensity,
                    }
                )

        elif rule.kind == "shaft_chimney_smoke":
            # Vertical smoke rising along elevator shaft or stairwell core across floors
            base_density = float(p.get("density", 0.58))
            decay = float(p.get("floor_decay", 0.78))
            bound_zones = []
            elevs = list(getattr(out.structure, "elevators", ()))
            if elevs:
                ev = elevs[0]
                (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
                ecx = 0.5 * (ex0 + ex1)
                for idx_f, fl in enumerate(sorted(ev.floor_indices)):
                    rid = ev.room_ids_by_floor.get(fl)
                    rm = rooms_by_id.get(rid) if rid else None
                    fz = rm.elevation_z if rm else fl * 3.2
                    dens = round(base_density * (decay**idx_f), 3)
                    zone = SmokeDustZoneSpec(
                        zone_id=f"{rule.rule_id}_elev_f{fl}",
                        center_xyz=(round(ecx, 3), round(ey0 - 0.65, 3), round(fz + 1.35, 3)),
                        scale_xyz=(round(max(2.6, ex1 - ex0 + 0.8), 3), 2.4, 2.3),
                        density=dens,
                        depth_beta=round(dens * 0.65, 3),
                    )
                    out.disturbances.smoke_dust.append(zone)
                    bound_zones.append({"floor": fl, "zone_id": zone.zone_id, "density": dens})
            else:
                stairs = sorted(
                    [r for r in out.structure.rooms if r.room_type == "stairwell"],
                    key=lambda r: r.floor_index,
                )
                for idx_f, rm in enumerate(stairs):
                    (sx0, sy0), (sx1, sy1) = rm.bounds_xy
                    dens = round(base_density * (decay**idx_f), 3)
                    zone = SmokeDustZoneSpec(
                        zone_id=f"{rule.rule_id}_stair_f{rm.floor_index}",
                        center_xyz=(round(0.5 * (sx0 + sx1), 3), round(0.5 * (sy0 + sy1), 3), round(rm.elevation_z + 1.4, 3)),
                        scale_xyz=(round(sx1 - sx0, 3), round(sy1 - sy0, 3), 2.4),
                        density=dens,
                        depth_beta=round(dens * 0.65, 3),
                    )
                    out.disturbances.smoke_dust.append(zone)
                    bound_zones.append({"floor": rm.floor_index, "zone_id": zone.zone_id, "density": dens})
            if bound_zones:
                resolved.append(
                    {
                        "rule_id": rule.rule_id,
                        "kind": rule.kind,
                        "zones": bound_zones,
                    }
                )

    return out, {
        "world_id": out.meta.world_id,
        "rules_requested": len(rules),
        "rules_resolved": len(resolved),
        "bindings": resolved,
    }


DEFAULT_SPATIAL_DISTURBANCE_RECIPE: list[dict[str, Any]] = [
    {
        "rule_id": "west_or_south_glare",
        "kind": "window_backlight",
        "floor_index": 0,
        "params": {"sun_elevation_deg": 14.0, "sun_intensity": 6500.0, "exposure_ev": 0.35},
    },
    {
        "rule_id": "corridor_haze",
        "kind": "room_smoke",
        "floor_index": 0,
        "room_role": "corridor",
        "params": {"density": 0.50, "depth_beta": 0.35, "max_span_m": 4.2},
    },
    {
        "rule_id": "corridor_flicker",
        "kind": "room_flicker",
        "floor_index": 0,
        "room_role": "corridor",
    },
    {
        "rule_id": "wet_corridor_patch",
        "kind": "corridor_slippery",
        "floor_index": 0,
        "params": {"friction_static": 0.25, "friction_dynamic": 0.20, "span_fraction": [0.30, 0.62]},
    },
    {
        "rule_id": "doorway_draft",
        "kind": "opening_draft",
        "floor_index": 0,
        "params": {"force_mag_n": 18.0, "trigger_time_s": 2.0, "duration_s": 4.0},
    },
]
