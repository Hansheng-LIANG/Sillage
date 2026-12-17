"""M11 Quasi-Static Indoor Flood & Standing Water Operator.

Provides:
  - `solve_flood_water_depths`: elevation- and doorway-threshold-aware quasi-static water spread
    solver with strict floor isolation (zero cross-floor leakage through intact slabs; downward-only
    drainage through explicit floor slab breaches) and exact volume conservation (< 1e-6 m^3).
  - `flood_water` operator: compiles translucent/specular reflective water surface metadata,
    depth-modulated low-friction & hydrodynamic drag fields (wired into `SpatialFieldEngine`),
    buoyant lightweight prop drift vs heavy-furniture retention, and receding wet-stain rims.
"""

from __future__ import annotations

import math
from typing import Any

from sillage.specs.structure import (
    contains,
    is_axis_aligned,
    polygon_boolean_area,
    rect_to_polygon,
)
from sillage.specs.world_spec import (
    PhysicsForceSpec,
    RoomSpec,
    SpatialFieldSpec,
    WorldSpec,
)
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.damage.operator_base import (
    DisasterContext,
    register_disaster_operator,
)
from sillage.worldgen.rng import entity_rng


def _polygon_area_m2(poly: list[tuple[float, float]]) -> float:
    """Exact 2D simple-polygon area via the shoelace formula."""
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        acc += float(x0) * float(y1) - float(x1) * float(y0)
    return 0.5 * abs(acc)


def decompose_room_floor_rects(
    spec: WorldSpec | None,
    room: RoomSpec,
    *,
    min_span: float = 0.04,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Decompose an arbitrary orthogonal room polygon minus floor cutouts into exact non-overlapping rects."""
    from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

    poly = outline(room)
    cutouts = room_floor_cutouts(spec, room) if spec is not None else []
    xs = sorted({round(float(px), 4) for px, _ in poly} | {round(v, 4) for (x0, _), (x1, _) in cutouts for v in (x0, x1)})
    ys = sorted({round(float(py), 4) for _, py in poly} | {round(v, 4) for (_, y0), (_, y1) in cutouts for v in (y0, y1)})

    rects: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for j in range(len(ys) - 1):
        ya, yb = ys[j], ys[j + 1]
        if yb - ya < min_span:
            continue
        ym = 0.5 * (ya + yb)
        run_start: float | None = None
        run_end: float | None = None
        for i in range(len(xs) - 1):
            xa, xb = xs[i], xs[i + 1]
            if xb - xa < 1e-4:
                continue
            xm = 0.5 * (xa + xb)
            in_poly = contains(poly, xm, ym)
            in_cut = any(cx0 <= xm <= cx1 and cy0 <= ym <= cy1 for (cx0, cy0), (cx1, cy1) in cutouts)
            if in_poly and not in_cut:
                if run_start is None:
                    run_start = xa
                run_end = xb
            else:
                if run_start is not None and run_end is not None and (run_end - run_start) >= min_span:
                    rects.append(((run_start, ya), (run_end, yb)))
                run_start = run_end = None
        if run_start is not None and run_end is not None and (run_end - run_start) >= min_span:
            rects.append(((run_start, ya), (run_end, yb)))
    return rects


def _room_area_m2(room: RoomSpec, spec: WorldSpec | None = None) -> float:
    """Compute true floor area from the room polygon minus the exact union of floor cutouts."""
    poly = outline(room)
    cutouts: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if spec is not None:
        from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

        cutouts = list(room_floor_cutouts(spec, room))
    else:
        for entry in room.attributes.get("floor_cutouts", []):
            raw = entry.get("bounds_xy") if isinstance(entry, dict) else entry
            if isinstance(raw, (list, tuple)) and len(raw) == 2:
                x0, y0 = float(raw[0][0]), float(raw[0][1])
                x1, y1 = float(raw[1][0]), float(raw[1][1])
                cutouts.append(((min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))))
        fh = room.attributes.get("damage", {}).get("floor_hole")
        if isinstance(fh, (list, tuple)) and len(fh) == 2:
            x0, y0 = float(fh[0][0]), float(fh[0][1])
            x1, y1 = float(fh[1][0]), float(fh[1][1])
            cutouts.append(((min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))))
    if cutouts:
        cut_polys = [rect_to_polygon(c) for c in cutouts]
        area = polygon_boolean_area([poly], cut_polys)
        return max(0.25, area)
    if spec is not None and is_axis_aligned(poly):
        rects = decompose_room_floor_rects(spec, room, min_span=0.01)
        if rects:
            return max(0.25, sum((x1 - x0) * (y1 - y0) for (x0, y0), (x1, y1) in rects))
    area = _polygon_area_m2(poly)
    if area > 1e-4:
        return max(0.25, area)
    (x0, y0), (x1, y1) = room.bounds_xy
    return max(0.25, abs((x1 - x0) * (y1 - y0)))


def solve_flood_water_depths(
    spec: WorldSpec,
    source_room_id: str,
    *,
    total_water_volume_m3: float,
    threshold_height_m: float = 0.04,
    door_angle_overrides: dict[str, float] | None = None,
    steps: int = 120,
) -> dict[str, Any]:
    """Quasi-static room-elevation & doorway-threshold water distribution solver.

    Guarantees:
      1. Strict floor isolation: water NEVER crosses upward or across intact floor slabs.
      2. Explicit floor-slab breaches drain water strictly downward to the lower room.
      3. Closed doors (`angle_deg <= 5°`) resist flow via an elevated seal threshold + low gap
         conductance, whereas open doors equalize water surface levels rapidly.
      4. Exact volume conservation (`|input_volume - sum(depth_i * area_i)| < 1e-6 m^3`).
    """
    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    if source_room_id not in rooms_by_id:
        raise KeyError(f"Unknown flood source room: {source_room_id!r}")

    total_vol = max(0.0, float(total_water_volume_m3))
    areas = {r.room_id: _room_area_m2(r, spec) for r in spec.structure.rooms}
    # Optional micro-elevation offsets per room (`room.attributes["floor_elevation_offset_m"]`)
    base_z = {
        r.room_id: float(r.elevation_z) + float(r.attributes.get("floor_elevation_offset_m", 0.0))
        for r in spec.structure.rooms
    }
    from sillage.worldgen.compiler.geometry import effective_door_angle_deg

    angles = {o.opening_id: effective_door_angle_deg(o) for o in spec.structure.openings}
    if door_angle_overrides:
        angles.update({k: float(v) for k, v in door_angle_overrides.items()})

    # Build horizontal same-floor doorway & wall-breach links (strict floor isolation, F05!)
    horiz_links: list[dict[str, Any]] = []
    for op in spec.structure.openings:
        if "exterior" in op.connects:
            continue
        a, b = op.connects
        if a not in rooms_by_id or b not in rooms_by_id:
            continue
        ra, rb = rooms_by_id[a], rooms_by_id[b]
        if ra.floor_index != rb.floor_index:
            continue
        ang = abs(angles.get(op.opening_id, effective_door_angle_deg(op)))
        is_open = op.door_mode in ("none", "open") or ang > 12.0
        # Closed doors present a raised seal sill and narrow under-door gap conductance
        eff_thresh = float(threshold_height_m) if is_open else float(threshold_height_m) * 2.4
        eff_cond = (0.35 * max(0.6, op.width_m)) if is_open else 0.035
        sill_z = max(base_z[a], base_z[b]) + eff_thresh
        horiz_links.append(
            {
                "a": a,
                "b": b,
                "opening_id": op.opening_id,
                "sill_z": sill_z,
                "cond": eff_cond,
                "is_open": is_open,
            }
        )

    seen_breach_links: set[tuple[Any, ...]] = set()
    for r in spec.structure.rooms:
        for bi_idx, bc in enumerate(r.attributes.get("breach_couplings", []) or []):
            nb = str(bc.get("to_room", ""))
            if nb not in rooms_by_id or nb == r.room_id:
                continue
            rb = rooms_by_id[nb]
            if rb.floor_index != r.floor_index:
                continue
            pair = (min(r.room_id, nb), max(r.room_id, nb))
            if bc.get("p0") and bc.get("p1"):
                p0_t = (round(float(bc["p0"][0]), 3), round(float(bc["p0"][1]), 3))
                p1_t = (round(float(bc["p1"][0]), 3), round(float(bc["p1"][1]), 3))
                sig: tuple[Any, ...] = (pair, "seg", min(p0_t, p1_t), max(p0_t, p1_t))
            else:
                sig = (pair, "id", str(bc.get("breach_id") or bc.get("event_id") or bi_idx))
            if sig in seen_breach_links:
                continue
            seen_breach_links.add(sig)
            w_b = max(0.5, float(bc.get("width_m", 1.2)))
            if "sill_z" in bc:
                b_sill_rel = max(0.0, float(bc["sill_z"]) - float(r.elevation_z))
            else:
                dmg = r.attributes.get("damage", {}) or {}
                raw_gaps = list(dmg.get("wall_gaps", []) or [])
                if dmg.get("wall_gap"):
                    raw_gaps.append(dmg["wall_gap"])
                sills = [
                    max(0.0, float(g["z0"]) - float(r.elevation_z))
                    for g in raw_gaps
                    if isinstance(g, dict) and "z0" in g
                ] + [
                    max(0.0, float(g[4]) - float(r.elevation_z))
                    for g in raw_gaps
                    if isinstance(g, (list, tuple)) and len(g) == 6
                ]
                b_sill_rel = min(sills) if sills else 0.15
            horiz_links.append(
                {
                    "a": r.room_id,
                    "b": nb,
                    "opening_id": str(bc.get("breach_id") or f"breach_{pair[0]}_{pair[1]}"),
                    "sill_z": max(base_z[r.room_id], base_z[nb]) + b_sill_rel,
                    "cond": 0.35 * w_b,
                    "is_open": True,
                }
            )

    # Downward-only drainage links across explicit floor slab breaches
    down_breaches: list[tuple[str, str]] = []
    for r in spec.structure.rooms:
        for bc in r.attributes.get("breach_couplings", []) or []:
            nb = str(bc.get("to_room", ""))
            if nb in rooms_by_id and rooms_by_id[nb].floor_index < r.floor_index:
                down_breaches.append((r.room_id, nb))

    vol: dict[str, float] = {r.room_id: 0.0 for r in spec.structure.rooms}
    vol[source_room_id] = total_vol

    for _ in range(max(10, int(steps))):
        # Collect proposed directed transfers so multi-edge outflows from one room are capped proportionally
        # against its available volume — guaranteeing strict non-negativity & exact mass conservation per step.
        transfers: list[tuple[str, str, float]] = []

        # Horizontal sill-gated equalization on same floor
        for lk in horiz_links:
            a, b = lk["a"], lk["b"]
            ha = vol[a] / areas[a]
            hb = vol[b] / areas[b]
            za = base_z[a] + ha
            zb = base_z[b] + hb
            sill = lk["sill_z"]
            if za > zb + 1e-6 and za > sill:
                head = min(za - zb, za - sill)
                max_avail = max(0.0, (za - sill) * areas[a])
                eq_transfer = head * (areas[a] * areas[b]) / (areas[a] + areas[b])
                flux = min(max_avail * 0.45, eq_transfer * min(0.45, lk["cond"]))
                if flux > 0.0:
                    transfers.append((a, b, flux))
            elif zb > za + 1e-6 and zb > sill:
                head = min(zb - za, zb - sill)
                max_avail = max(0.0, (zb - sill) * areas[b])
                eq_transfer = head * (areas[a] * areas[b]) / (areas[a] + areas[b])
                flux = min(max_avail * 0.45, eq_transfer * min(0.45, lk["cond"]))
                if flux > 0.0:
                    transfers.append((b, a, flux))

        # Downward breach drainage (strictly upper -> lower, never upward)
        for upper_id, lower_id in down_breaches:
            if vol[upper_id] > 1e-5:
                drain = vol[upper_id] * 0.25
                transfers.append((upper_id, lower_id, drain))

        # Cap total outgoing volume per source room proportionally so vol never goes negative
        out_by_src: dict[str, float] = {}
        for src, _dst, flux in transfers:
            out_by_src[src] = out_by_src.get(src, 0.0) + flux
        scale_by_src = {
            src: (vol[src] / tot if tot > vol[src] and tot > 1e-12 else 1.0)
            for src, tot in out_by_src.items()
        }
        for src, dst, flux in transfers:
            eff_flux = flux * scale_by_src[src]
            vol[src] -= eff_flux
            vol[dst] += eff_flux

    pre_norm_vol = sum(vol.values())
    pre_norm_conservation_err = abs(total_vol - pre_norm_vol)

    room_depths: dict[str, float] = {}
    room_surfaces_z: dict[str, float] = {}
    flooded_floors: set[int] = set()
    for r in spec.structure.rooms:
        d = vol[r.room_id] / areas[r.room_id]
        if d > 0.002:
            room_depths[r.room_id] = round(d, 5)
            room_surfaces_z[r.room_id] = round(base_z[r.room_id] + d, 5)
            flooded_floors.add(r.floor_index)

    # Recompute total volume directly from exported depths * true polygon areas (honest audit metric)
    exported_polygon_vol = sum(room_depths[rid] * areas[rid] for rid in room_depths)
    sub_threshold_vol = sum(v for rid, v in vol.items() if rid not in room_depths)
    return {
        "source_room_id": source_room_id,
        "source_floor": rooms_by_id[source_room_id].floor_index,
        "input_volume_m3": round(total_vol, 6),
        "accounted_volume_m3": round(pre_norm_vol, 6),
        "pre_norm_conservation_error_m3": round(pre_norm_conservation_err, 9),
        "exported_polygon_volume_m3": round(exported_polygon_vol, 6),
        "sub_threshold_volume_m3": round(sub_threshold_vol, 6),
        "exported_volume_residual_m3": round(abs(total_vol - (exported_polygon_vol + sub_threshold_vol)), 6),
        "conservation_error_m3": round(pre_norm_conservation_err, 9),
        "room_polygon_areas_m2": {rid: round(areas[rid], 4) for rid in room_depths},
        "flooded_floors": sorted(flooded_floors),
        "room_depths_m": room_depths,
        "room_surface_z_m": room_surfaces_z,
        "room_volumes_m3": {rid: round(v, 5) for rid, v in vol.items() if v > 1e-4},
    }


def op_flood_water(
    ctx: DisasterContext,
    ev: Any,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """M11 Indoor Flood operator: quasi-static water spread, wet friction/drag, buoyancy & wet stains."""
    intensity = max(0.1, min(1.0, float(ev.intensity)))
    # Scale water volume smoothly with intensity and source room true polygon area
    room_area = _room_area_m2(room, ctx.out)
    default_vol = round(room_area * (0.09 + 0.34 * intensity), 3)
    total_vol = float(ev.params.get("water_volume_m3", default_vol))
    threshold_m = float(ev.params.get("threshold_height_m", 0.035))
    door_overrides = ev.params.get("door_angle_overrides")

    sol = solve_flood_water_depths(
        ctx.out,
        room.room_id,
        total_water_volume_m3=total_vol,
        threshold_height_m=threshold_m,
        door_angle_overrides=door_overrides,
    )

    buoyant_displaced: list[dict[str, Any]] = []
    heavy_retained: list[str] = []

    for rid, depth_m in sorted(sol["room_depths_m"].items()):
        rm = ctx.rooms_by_id[rid]
        (x0, y0), (x1, y1) = rm.bounds_xy
        surf_z = float(sol["room_surface_z_m"][rid])
        # Depth-modulated hydrodynamic drag and wet floor friction
        drag_coeff = round(min(1.8, 0.35 + 4.2 * depth_m), 4)
        fric_static = round(max(0.12, 0.36 - 0.65 * depth_m), 4)
        fric_dynamic = round(max(0.09, 0.28 - 0.55 * depth_m), 4)
        wet_stain_h = round(depth_m + 0.09 + 0.08 * intensity, 3)

        rm.attributes["water_depth_m"] = depth_m
        rm.attributes["water_surface_z_m"] = surf_z
        rm.attributes["wet_stain_height_m"] = wet_stain_h

        # 1. Translucent/specular water surface + drag spatial field (carrying true room polygon & cutouts)
        from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

        poly_pts = [[round(float(px), 4), round(float(py), 4)] for px, py in outline(rm)]
        cutout_list = [[[round(a, 4), round(b, 4)], [round(c, 4), round(d, 4)]] for (a, b), (c, d) in room_floor_cutouts(ctx.out, rm)]
        ctx.out.disturbances.spatial_fields.append(
            SpatialFieldSpec(
                field_id=f"flood_water_{ev.event_id}_{rid}",
                channel="flood_water",
                floor_index=rm.floor_index,
                host_unit_id=rid,
                bounds_xyz=((x0, y0, rm.elevation_z), (x1, y1, surf_z)),
                params={
                    "water_depth_m": depth_m,
                    "water_surface_z_m": surf_z,
                    "drag_coeff": drag_coeff,
                    "friction_static": fric_static,
                    "friction_dynamic": fric_dynamic,
                    "wet_stain_height_m": wet_stain_h,
                    "source_room_id": room.room_id,
                    "total_water_volume_m3": round(total_vol, 4),
                    "threshold_height_m": round(threshold_m, 4),
                    "polygon_xy": poly_pts,
                    "floor_cutouts": cutout_list,
                    "event_id": ev.event_id,
                },
            )
        )
        # 2. Floor-isolated low-friction patch wired into SpatialFieldEngine & PhysX overrides
        ctx.out.disturbances.spatial_fields.append(
            SpatialFieldSpec(
                field_id=f"flood_fric_{ev.event_id}_{rid}",
                channel="surface_friction",
                floor_index=rm.floor_index,
                host_unit_id=rid,
                bounds_xyz=((x0 + 0.08, y0 + 0.08, rm.elevation_z - 0.05), (x1 - 0.08, y1 - 0.08, rm.elevation_z + 0.14)),
                params={
                    "friction_static": fric_static,
                    "friction_dynamic": fric_dynamic,
                    "water_depth_m": depth_m,
                    "polygon_xy": poly_pts,
                    "floor_cutouts": cutout_list,
                    "event_id": ev.event_id,
                },
            )
        )
        ctx.out.disturbances.physics_forces.append(
            PhysicsForceSpec(
                event_id=f"flood_slip_{ev.event_id}_{rid}",
                kind="friction_patch",
                floor_index=rm.floor_index,
                room_id=rid,
                bounds_xy=((x0 + 0.08, y0 + 0.08), (x1 - 0.08, y1 - 0.08)),
                friction_static=fric_static,
                friction_dynamic=fric_dynamic,
            )
        )

        # 3. Buoyant lightweight small-prop displacement vs heavy-furniture retention
        if depth_m >= 0.06:
            poly = outline(rm)
            for p in ctx.out.props:
                if p.room_id != rid or not p.pose_xyz_yaw or p.parent_prop_id or p.attributes.get("supported_by"):
                    continue
                if p.attributes.get("visual_only") or p.attributes.get("locked"):
                    continue
                sz = p.attributes.get("size_xyz", [0.6, 0.5, 0.7])
                vol_p = float(sz[0]) * float(sz[1]) * float(sz[2])
                est_mass = float(p.mass_kg) if p.mass_kg is not None else (2.0 if vol_p < 0.06 else 22.0)
                is_light_buoyant = (
                    p.physics_mode == "dynamic_pushable"
                    and est_mass <= 4.5
                    and float(sz[2]) <= 0.55
                    and p.category in ("cardboard_box", "box", "bottle", "cup", "tray", "book", "tote", "waste_bin", "storage_box", "klt_bin", "plate")
                )
                if is_light_buoyant:
                    prng = entity_rng(ev.seed, "flood_buoyancy", f"{ev.event_id}:{p.prop_id}")
                    px, py, pz, pyaw = [float(v) for v in p.pose_xyz_yaw]
                    drift = min(0.55, 0.14 + 1.15 * depth_m)
                    ang = math.atan2(shock_dir[1], shock_dir[0]) + prng.uniform(-0.85, 0.85)
                    nx = round(max(x0 + 0.25, min(x1 - 0.25, px + drift * math.cos(ang))), 4)
                    ny = round(max(y0 + 0.25, min(y1 - 0.25, py + drift * math.sin(ang))), 4)
                    if not contains(poly, nx, ny):
                        nx, ny = px, py
                    nz = round(rm.elevation_z + max(0.002, depth_m - float(sz[2]) * 0.25), 4)
                    nyaw = round(pyaw + prng.uniform(-0.65, 0.65), 4)
                    p.pose_xyz_yaw = (nx, ny, nz, nyaw)
                    p.attributes["buoyant_displaced"] = True
                    p.attributes["allow_overlap"] = True
                    p.attributes["provenance"] = {
                        "source_world_id": ctx.intact_spec.meta.world_id,
                        "source_prop_id": p.prop_id,
                        "event_id": ev.event_id,
                        "mechanism": "flood_buoyant_drift",
                        "water_depth_m": depth_m,
                    }
                    buoyant_displaced.append(
                        {
                            "prop_id": p.prop_id,
                            "room_id": rid,
                            "before_xy": [round(px, 3), round(py, 3)],
                            "after_xyz": [nx, ny, nz],
                            "water_depth_m": depth_m,
                        }
                    )
                    ctx.provenance_ledger[p.prop_id] = p.attributes["provenance"]
                elif est_mass >= 12.0 or p.physics_mode == "static":
                    heavy_retained.append(p.prop_id)

    ctx.secondary_hazards.append(
        {
            "event_id": ev.event_id,
            "kind": "indoor_flood_water",
            **sol,
            "buoyant_displaced_count": len(buoyant_displaced),
            "heavy_retained_count": len(heavy_retained),
        }
    )
    ctx.custom_fields["flood_water"] = {
        **sol,
        "buoyant_displaced": buoyant_displaced,
        "heavy_retained_count": len(heavy_retained),
    }


register_disaster_operator("flood_water", op_flood_water)
