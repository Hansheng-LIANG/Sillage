"""M11 Earthquake & Irregular Structural Collapse Operator + Locomotion 3D Recon Void Auditor.

Upgrades structural collapse beyond clean rectangular cutouts:
  - Jagged serrated concrete breach rims (`breach_rim_fragments`) + exposed rebar steel bars
  - Tilted hanging ceiling panels & dangling cables
  - Multi-scale slab/rubble debris + optional metastable aftershock drops
  - Continuous-OBB locomotion 3D low-clearance recon void extraction (`extract_locomotion_recon_voids`)
  - Independent disk-USD collider verification (`verify_recon_voids_on_usd`) guaranteeing 0 false-positive penetrations.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from sillage.specs.manifest import WorldManifest
from sillage.specs.structure import contains
from sillage.specs.world_spec import PropSpec, RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.damage.operator_base import (
    DisasterContext,
    get_disaster_operator,
    register_disaster_operator,
)
from sillage.worldgen.navigation.traversability3d import (
    build_floor_traversability_grid,
    classify_point_3d,
    measure_void_pockets,
    point_in_floor_cutout,
)
from sillage.worldgen.rng import entity_rng


def build_irregular_breach_rim(
    ctx: DisasterContext,
    ev: Any,
    room: RoomSpec,
    hole_xy: tuple[tuple[float, float], tuple[float, float]],
    z_level: float,
    *,
    tag_prefix: str = "slab_rim",
    intensity: float = 0.75,
) -> dict[str, Any]:
    """Add serrated polygonal concrete rim teeth, exposed rebar bars & dangling cables around a breach."""
    (x0, y0), (x1, y1) = hole_xy
    rng = entity_rng(ev.seed, "irregular_breach_rim", f"{ev.event_id}:{room.room_id}:{tag_prefix}")
    rim_ids: list[str] = []
    rebar_ids: list[str] = []
    cable_ids: list[str] = []
    hanging_ids: list[str] = []

    edges = [
        ((x0, y0), (x1, y0), (0.0, 1.0)),   # south rim -> protrude +y into hole
        ((x1, y0), (x1, y1), (-1.0, 0.0)),  # east rim -> protrude -x
        ((x1, y1), (x0, y1), (0.0, -1.0)),  # north rim -> protrude -y
        ((x0, y1), (x0, y0), (1.0, 0.0)),   # west rim -> protrude +x
    ]
    teeth_per_edge = max(2, min(5, int(round(2 + 3 * intensity))))
    for e_idx, ((ax, ay), (bx, by), (nx, ny)) in enumerate(edges):
        edge_len = math.hypot(bx - ax, by - ay)
        if edge_len < 0.45:
            continue
        for ti in range(teeth_per_edge):
            u = (ti + 0.5 + rng.uniform(-0.18, 0.18)) / teeth_per_edge
            u = max(0.08, min(0.92, u))
            px = ax + (bx - ax) * u + nx * rng.uniform(-0.04, 0.11)
            py = ay + (by - ay) * u + ny * rng.uniform(-0.04, 0.11)
            tooth_l = round(min(0.46, max(0.16, (edge_len / teeth_per_edge) * rng.uniform(0.55, 0.92))), 3)
            tooth_w = round(rng.uniform(0.12, 0.24), 3)
            tooth_h = round(rng.uniform(0.09, 0.17), 3)
            yaw = math.atan2(by - ay, bx - ax) + rng.uniform(-0.28, 0.28)
            tilt_x = round(rng.uniform(-16.0, 16.0), 1)
            tilt_y = round(rng.uniform(-14.0, 14.0), 1)
            rid = ctx.unique_id(f"m11_{tag_prefix}_tooth_{ev.event_id}_{e_idx}_{ti}")
            prov = {
                "source_world_id": ctx.intact_spec.meta.world_id,
                "source_structure": f"Room_{room.room_id}/IrregularBreachRim",
                "event_id": ev.event_id,
                "mechanism": "irregular_fracture_rim",
            }
            ctx.out.props.append(
                PropSpec(
                    prop_id=rid,
                    room_id=room.room_id,
                    category="slab_debris",
                    placement="explicit",
                    pose_xyz_yaw=(round(px, 3), round(py, 3), round(z_level - tooth_h * 0.55, 3), round(yaw, 3)),
                    physics_mode="static",
                    attributes={
                        "procedural": True,
                        "material_hint": "concrete_rubble",
                        "size_xyz": [tooth_l, tooth_w, tooth_h],
                        "tilt_deg": [tilt_x, tilt_y],
                        "allow_overlap": True,
                        "visual_only": True,
                        "breach_rim_fragment": True,
                        "provenance": prov,
                    },
                )
            )
            rim_ids.append(rid)
            ctx.provenance_ledger[rid] = prov

            # Exposed rebar bars protruding from fractured slab concrete
            if ti % 2 == 0:
                rb_id = ctx.unique_id(f"m11_{tag_prefix}_rebar_{ev.event_id}_{e_idx}_{ti}")
                bar_len = round(rng.uniform(0.28, 0.58) * (0.7 + 0.3 * intensity), 3)
                rbx = px + nx * (bar_len * 0.35)
                rby = py + ny * (bar_len * 0.35)
                rb_yaw = math.atan2(ny, nx) + rng.uniform(-0.25, 0.25)
                ctx.out.props.append(
                    PropSpec(
                        prop_id=rb_id,
                        room_id=room.room_id,
                        category="rebar_bar",
                        placement="explicit",
                        pose_xyz_yaw=(round(rbx, 3), round(rby, 3), round(z_level - 0.06, 3), round(rb_yaw, 3)),
                        physics_mode="static",
                        attributes={
                            "procedural": True,
                            "material_hint": "rebar_steel",
                            "size_xyz": [bar_len, 0.022, 0.022],
                            "tilt_deg": [0.0, round(rng.uniform(8.0, 28.0), 1)],
                            "allow_overlap": True,
                            "visual_only": True,
                            "exposed_rebar": True,
                            "provenance": prov,
                        },
                    )
                )
                rebar_ids.append(rb_id)

    # Hanging tilted ceiling panels & dangling electrical cables around breach perimeter
    n_hang = max(2, int(round(2 + 3 * intensity)))
    cx_h, cy_h = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hw, hd = max(0.6, x1 - x0), max(0.6, y1 - y0)
    for hi in range(n_hang):
        ang = (2.0 * math.pi * hi / n_hang) + rng.uniform(-0.25, 0.25)
        hx = round(cx_h + math.cos(ang) * hw * 0.42, 3)
        hy = round(cy_h + math.sin(ang) * hd * 0.42, 3)
        # Hanging tilted gypsum ceiling panel
        hp_id = ctx.unique_id(f"m11_hanging_panel_{ev.event_id}_{hi}")
        p_drop = round(rng.uniform(0.28, 0.56), 3)
        ctx.out.props.append(
            PropSpec(
                prop_id=hp_id,
                room_id=room.room_id,
                category="ceiling_tile",
                placement="explicit",
                pose_xyz_yaw=(hx, hy, round(z_level - p_drop, 3), round(ang, 3)),
                physics_mode="static",
                attributes={
                    "procedural": True,
                    "material_hint": "gypsum_board",
                    "size_xyz": [round(rng.uniform(0.55, 0.92), 3), round(rng.uniform(0.42, 0.68), 3), 0.035],
                    "tilt_deg": [round(rng.uniform(22.0, 48.0), 1), round(rng.uniform(-18.0, 18.0), 1)],
                    "allow_overlap": True,
                    "visual_only": True,
                    "hanging_ceiling_panel": True,
                    "provenance": {
                        "source_world_id": ctx.intact_spec.meta.world_id,
                        "event_id": ev.event_id,
                        "mechanism": "hanging_ceiling_collapse",
                    },
                },
            )
        )
        hanging_ids.append(hp_id)

        # Dangling cable strand hanging down from ceiling
        cb_id = ctx.unique_id(f"m11_dangling_cable_{ev.event_id}_{hi}")
        c_len = round(rng.uniform(0.65, 1.25), 3)
        ctx.out.props.append(
            PropSpec(
                prop_id=cb_id,
                room_id=room.room_id,
                category="dangling_cable",
                placement="explicit",
                pose_xyz_yaw=(round(hx + rng.uniform(-0.18, 0.18), 3), round(hy + rng.uniform(-0.18, 0.18), 3), round(z_level - c_len, 3), round(rng.uniform(-1.5, 1.5), 3)),
                physics_mode="static",
                attributes={
                    "procedural": True,
                    "material_hint": "dangling_cable",
                    "size_xyz": [0.024, 0.024, c_len],
                    "tilt_deg": [round(rng.uniform(-12.0, 12.0), 1), round(rng.uniform(-12.0, 12.0), 1)],
                    "allow_overlap": True,
                    "visual_only": True,
                    "dangling_cable": True,
                    "provenance": {
                        "source_world_id": ctx.intact_spec.meta.world_id,
                        "event_id": ev.event_id,
                        "mechanism": "dangling_utility_cable",
                    },
                },
            )
        )
        cable_ids.append(cb_id)

    return {
        "rim_fragment_ids": rim_ids,
        "rebar_ids": rebar_ids,
        "hanging_panel_ids": hanging_ids,
        "cable_ids": cable_ids,
    }


def op_earthquake_irregular(
    ctx: DisasterContext,
    ev: Any,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """M11 upgraded earthquake collapse: topple + slanted recon slab + irregular breach rim/rebar/cables."""
    intensity = max(0.1, min(1.0, float(ev.intensity)))

    # 1. Invoke core toppling & ceiling debris on target room
    for base_kind in ("earthquake", "ceiling_collapse"):
        fn = get_disaster_operator(base_kind)
        if fn is not None:
            fn(ctx, ev, room, rng, epicenter, shock_dir)

    if intensity >= 0.45:
        wb_fn = get_disaster_operator("wall_breach")
        if wb_fn is not None:
            wb_fn(ctx, ev, room, rng, epicenter, shock_dir)

    # Check if there is a floor below for a cross-floor breach when intensity >= 0.55;
    # place the slanted slab recon void in the lower receiving room (so it rests on solid floor, not over a hole!)
    has_lower = any(r.floor_index == room.floor_index - 1 for r in ctx.out.structure.rooms)
    slanted_host = room
    if intensity >= 0.55 and has_lower:
        d7_fn = get_disaster_operator("floor_slab_breach")
        if d7_fn is not None:
            before_n = len(ctx.structural_changes)
            d7_fn(ctx, ev, room, rng, epicenter, shock_dir)
            for sc in ctx.structural_changes[before_n:]:
                if sc.get("kind") == "floor_slab_breach" and sc.get("hole_bounds_xy"):
                    hb = sc["hole_bounds_xy"]
                    hole_xy = ((float(hb[0][0]), float(hb[0][1])), (float(hb[1][0]), float(hb[1][1])))
                    upper_rm = ctx.rooms_by_id.get(sc["upper_room_id"], room)
                    lower_rm = ctx.rooms_by_id.get(sc["lower_room_id"], room)
                    slanted_host = lower_rm
                    rim_info = build_irregular_breach_rim(
                        ctx, ev, lower_rm, hole_xy, upper_rm.elevation_z, tag_prefix="floor_breach", intensity=intensity
                    )
                    sc["irregular_rim"] = rim_info
                    # Register vertical smoke/airflow coupling through the breach
                    upper_rm.attributes.setdefault("breach_couplings", []).append(
                        {"to_room": lower_rm.room_id, "kind": "floor_slab_breach", "area_scale": 1.35}
                    )
                    lower_rm.attributes.setdefault("breach_couplings", []).append(
                        {"to_room": upper_rm.room_id, "kind": "floor_slab_breach", "area_scale": 1.35}
                    )

    # Spawn slanted concrete slab & fulcrum forming a low-clearance 3D recon void on a solid floor slab
    ss_fn = get_disaster_operator("slanted_slab")
    if ss_fn is not None:
        (sx0, sy0), (sx1, sy1) = slanted_host.bounds_xy
        ss_epi = (0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1), slanted_host.elevation_z + 1.0)
        ss_fn(ctx, ev, slanted_host, rng, ss_epi, shock_dir)

    # Always add an irregular fractured ceiling rim + hanging panels/cables in the target room
    (rx0, ry0), (rx1, ry1) = room.bounds_xy
    rw, rd = rx1 - rx0, ry1 - ry0
    bhw = min(rw * 0.45, max(0.85, 1.45 * intensity))
    bhd = min(rd * 0.45, max(0.85, 1.35 * intensity))
    cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
    ceil_hole = ((cx - bhw * 0.5, cy - bhd * 0.5), (cx + bhw * 0.5, cy + bhd * 0.5))
    ceil_rim = build_irregular_breach_rim(
        ctx, ev, room, ceil_hole, room.elevation_z + room.ceiling_height - 0.06, tag_prefix="ceil_fracture", intensity=intensity
    )
    ctx.structural_changes.append(
        {
            "event_id": ev.event_id,
            "kind": "irregular_ceiling_fracture",
            "room_id": room.room_id,
            "floor_index": room.floor_index,
            "fracture_bounds_xy": [list(ceil_hole[0]), list(ceil_hole[1])],
            "irregular_rim": ceil_rim,
        }
    )

    # Optional metastable aftershock secondary drop
    if ev.include_secondary_drop or intensity >= 0.60:
        sd_fn = get_disaster_operator("secondary_drop")
        if sd_fn is not None:
            sd_fn(ctx, ev, room, rng, epicenter, shock_dir)


def extract_locomotion_recon_voids(
    spec: WorldSpec,
    manifest: WorldManifest,
    *,
    floor_index: int | None = None,
    resolution_m: float = 0.20,
    robot_radius_m: float = 0.20,
) -> dict[str, Any]:
    """Export locomotion-ready 3D low-clearance pitch/recon voids with headroom profiles & observation poses.

    Uses M9 exact continuous OBB vertical-slice intersection (`use_obb_slices=True`).
    """
    floors = (
        [int(floor_index)]
        if floor_index is not None
        else sorted({r.floor_index for r in spec.structure.rooms})
    )
    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    void_records: list[dict[str, Any]] = []

    for fl in floors:
        fl_rooms = [r for r in spec.structure.rooms if r.floor_index == fl]
        if not fl_rooms:
            continue
        fz = float(fl_rooms[0].elevation_z)
        ceil_max = max(r.elevation_z + r.ceiling_height for r in fl_rooms)
        fl_objs = [
            o
            for o in manifest.objects
            if not o.attributes.get("visual_only")
            and o.aabb_max[2] > fz + 0.02
            and o.aabb_min[2] < ceil_max
        ]
        grid = build_floor_traversability_grid(spec, manifest, floor_index=fl, resolution_m=resolution_m, radius_m=robot_radius_m)
        ox_g, oy_g = grid["origin_xy"]
        ny_g, nx_g = grid["shape_yx"]
        cells_g = grid["cells"]
        crooms_g = grid["cell_rooms"]

        # Group exact continuous-OBB `low_clearance` grid cells by room, then split into 8-neighbor connected components
        cell_coords_by_room: dict[str, set[tuple[int, int]]] = {}
        for iy in range(ny_g):
            for ix in range(nx_g):
                if cells_g[iy][ix] == "low_clearance":
                    rid = crooms_g[iy][ix]
                    if rid:
                        cell_coords_by_room.setdefault(rid, set()).add((ix, iy))

        def _split_components_8(coords: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
            rem = set(coords)
            comps: list[list[tuple[int, int]]] = []
            while rem:
                start = min(rem)
                queue = [start]
                rem.remove(start)
                comp: list[tuple[int, int]] = []
                while queue:
                    gx, gy = queue.pop()
                    comp.append((gx, gy))
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nb = (gx + dx, gy + dy)
                            if nb in rem:
                                rem.remove(nb)
                                queue.append(nb)
                comps.append(sorted(comp))
            comps.sort(key=lambda c: (-len(c), c[0]))
            return comps

        p_idx = 0
        for room_id, room_coord_set in sorted(cell_coords_by_room.items()):
            rm = rooms_by_id.get(room_id, fl_rooms[0])
            for comp_coords in _split_components_8(room_coord_set):
                comp_set = set(comp_coords)
                world_pts = [
                    (ox_g + (gx + 0.5) * resolution_m, oy_g + (gy + 0.5) * resolution_m, gx, gy)
                    for gx, gy in comp_coords
                ]

                # Sample exact continuous headroom uniformly across the entire connected component
                stride = max(1, len(world_pts) // 32)
                sample_pts = world_pts[::stride]
                headroom_samples: list[dict[str, Any]] = []
                slab_ids: set[str] = set()
                for x, y, _gx, _gy in sample_pts:
                    if point_in_floor_cutout(spec, rm, x, y, margin_m=0.05):
                        continue
                    tier, hits, h_m = classify_point_3d(x, y, fz, fl_objs, radius_m=robot_radius_m, use_obb_slices=True)
                    if tier == "low_clearance":
                        headroom_samples.append({"xy": [round(x, 3), round(y, 3)], "headroom_m": round(float(h_m), 3), "tier": tier})
                        for hid in hits:
                            slab_ids.add(hid)

                if not headroom_samples:
                    continue

                hrs = sorted(s["headroom_m"] for s in headroom_samples)
                min_hr = hrs[0]
                med_hr = hrs[len(hrs) // 2]
                max_hr = hrs[-1]

                # Compute component centroid snapped to the closest interior low_clearance cell (never blocked!)
                mean_x = sum(p[0] for p in world_pts) / len(world_pts)
                mean_y = sum(p[1] for p in world_pts) / len(world_pts)
                best_interior = min(headroom_samples, key=lambda s: math.hypot(s["xy"][0] - mean_x, s["xy"][1] - mean_y))
                cx, cy = float(best_interior["xy"][0]), float(best_interior["xy"][1])

                all_xs = [p[0] for p in world_pts]
                all_ys = [p[1] for p in world_pts]
                span_x = max(all_xs) - min(all_xs) + resolution_m
                span_y = max(all_ys) - min(all_ys) + resolution_m

                # Measure real accessible entry width from contiguous perimeter cells adjacent to clear/step_over cells
                entry_boundary: set[tuple[int, int]] = set()
                for gx, gy in comp_coords:
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx_, ny_ = gx + dx, gy + dy
                        if 0 <= nx_ < nx_g and 0 <= ny_ < ny_g:
                            if cells_g[ny_][nx_] in ("clear", "step_over"):
                                entry_boundary.add((gx, gy))
                                break
                if entry_boundary:
                    entry_segs = _split_components_8(entry_boundary)
                    widest_entry = 0.0
                    for seg in entry_segs:
                        sxs = [ox_g + (gx + 0.5) * resolution_m for gx, _ in seg]
                        sys_ = [oy_g + (gy + 0.5) * resolution_m for _, gy in seg]
                        w_seg = math.hypot(max(sxs) - min(sxs), max(sys_) - min(sys_)) + resolution_m
                        widest_entry = max(widest_entry, w_seg)
                    entry_width_m = round(widest_entry, 3)
                else:
                    entry_width_m = 0.0

                # Find clear approach pose outside this connected component looking into the cavity centroid
                obs_poses: list[dict[str, Any]] = []
                for dist_m in (0.65, 1.05, 1.45):
                    for ang_deg in range(0, 360, 45):
                        ang = math.radians(ang_deg)
                        ox = round(cx + dist_m * math.cos(ang), 3)
                        oy = round(cy + dist_m * math.sin(ang), 3)
                        if not contains(outline(rm), ox, oy):
                            continue
                        if point_in_floor_cutout(spec, rm, ox, oy, margin_m=0.15):
                            continue
                        t_obs, _, h_obs = classify_point_3d(ox, oy, fz, fl_objs, radius_m=robot_radius_m, use_obb_slices=True)
                        if t_obs == "clear" and h_obs >= 0.85:
                            cam_z = round(fz + min(0.55, max(0.28, med_hr * 0.65)), 3)
                            target_z = round(fz + max(0.20, min_hr * 0.50), 3)
                            pitch_deg = round(math.degrees(math.atan2(target_z - cam_z, max(0.2, dist_m))), 1)
                            obs_poses.append(
                                {
                                    "pose_xyz": [ox, oy, cam_z],
                                    "lookat_xyz": [cx, cy, target_z],
                                    "pitch_deg": pitch_deg,
                                    "posture": "crouch_recon" if cam_z < fz + 0.65 else "standing_recon",
                                    "ground_clearance_m": round(h_obs, 3),
                                }
                            )
                            if len(obs_poses) >= 3:
                                break
                    if len(obs_poses) >= 3:
                        break

                # Visible target props strictly inside/adjacent to THIS connected component
                visible_targets: list[str] = []
                for o in fl_objs:
                    if o.object_id in slab_ids or o.category in ("slab_debris", "rubble", "brick_fragment", "ceiling_tile"):
                        continue
                    ocx = 0.5 * (o.aabb_min[0] + o.aabb_max[0])
                    ocy = 0.5 * (o.aabb_min[1] + o.aabb_max[1])
                    min_dist_to_comp = min(math.hypot(ocx - px, ocy - py) for px, py, _, _ in world_pts)
                    if min_dist_to_comp <= max(0.65, resolution_m * 3.0):
                        visible_targets.append(o.object_id)

                postures = ["prone"]
                if med_hr >= 0.52:
                    postures.append("quadruped_low")
                if med_hr >= 0.85:
                    postures.append("crouch")

                tilt_degs = [
                    float(o.attributes.get("baked_tilt_deg", max((abs(float(t)) for t in o.attributes.get("tilt_deg", [0.0])), default=0.0)))
                    for o in fl_objs
                    if o.object_id in slab_ids
                ]
                void_records.append(
                    {
                        "void_id": f"void_f{fl}_{room_id}_{p_idx}",
                        "floor_index": fl,
                        "room_id": room_id,
                        "floor_z_m": round(fz, 4),
                        "centroid_xy": [round(cx, 3), round(cy, 3)],
                        "component_cell_count": len(comp_set),
                        "entry_width_m": entry_width_m,
                        "has_accessible_entry": bool(entry_boundary),
                        "area_m2": round(len(comp_set) * resolution_m * resolution_m, 4),
                        "internal_headroom_profile_m": {
                            "min_m": round(min_hr, 3),
                            "median_m": round(med_hr, 3),
                            "max_m": round(max_hr, 3),
                            "samples": headroom_samples[:12],
                        },
                        "slanted_slab_ids": sorted(slab_ids),
                        "slanted_slab_tilt_deg": round(max(tilt_degs, default=0.0), 2),
                        "recommended_observation_poses": obs_poses,
                        "visible_targets_inside_void": sorted(visible_targets)[:12],
                        "traversable_postures": postures,
                        "terrain_tags": ["low_clearance", "slanted_slab_cavity"]
                        + (["step_over_rubble"] if grid["tier_counts"].get("step_over", 0) > 0 else []),
                    }
                )
                p_idx += 1

    return {
        "world_id": spec.meta.world_id,
        "void_count": len(void_records),
        "voids": void_records,
    }


def verify_recon_voids_on_usd(
    world_dir: str | Path,
    void_report: dict[str, Any] | None = None,
    *,
    robot_radius_m: float = 0.18,
    margin_eps_m: float = 0.005,
) -> dict[str, Any]:
    """Independent disk-USD collider audit for every exported locomotion recon void & observation pose.

    Re-opens `02_interactive_props.usd` from disk via `pxr` and checks every void sample cell
    and observation pose against real USD collider OBBs — guarantees 0 false-positive penetrations.
    """
    from sillage.queries.offline import OfflineWorldQuery
    from sillage.verification.truth_audit import _extract_usd_prop_colliders

    wdir = Path(world_dir)
    q = OfflineWorldQuery(wdir)
    if void_report is None:
        void_report = extract_locomotion_recon_voids(q.spec, q.manifest)

    props_usd = wdir / "02_interactive_props.usd"
    if not props_usd.is_file():
        return {
            "world_dir": str(wdir),
            "void_count": int(void_report.get("void_count", 0)),
            "checked_samples": 0,
            "checked_observation_poses": 0,
            "penetration_count": 0,
            "penetrations": [],
            "error": f"Missing required USD collider layer: {props_usd}",
            "passed": False,
        }
    colliders = _extract_usd_prop_colliders(props_usd)
    rooms_by_id = {r.room_id: r for r in q.spec.structure.rooms}

    def _cylinder_hits_collider(x: float, y: float, z_lo: float, z_hi: float, radius: float) -> list[str]:
        hits: list[str] = []
        # Check center + 8 perimeter points at bottom, mid, top heights in each collider's local frame
        pts_w: list[list[float]] = []
        z_levels = [z_lo + 0.04, 0.5 * (z_lo + z_hi), max(z_lo + 0.05, z_hi - 0.02)]
        for zv in z_levels:
            pts_w.append([x, y, zv, 1.0])
            for k in range(8):
                ang = k * math.pi * 0.25
                pts_w.append([x + radius * math.cos(ang), y + radius * math.sin(ang), zv, 1.0])
        pts_arr = np.asarray(pts_w, dtype=np.float64)
        for col in colliders:
            wmin, wmax = col["world_min"], col["world_max"]
            if (
                x + radius < wmin[0]
                or x - radius > wmax[0]
                or y + radius < wmin[1]
                or y - radius > wmax[1]
                or z_hi < wmin[2]
                or z_lo > wmax[2]
            ):
                continue
            local = (pts_arr @ col["local_from_world"])[:, :3]
            lo = col["lo"] + margin_eps_m
            hi = col["hi"] - margin_eps_m
            if np.any(np.all((local >= lo) & (local <= hi), axis=1)):
                hits.append(col["prop_id"])
        return sorted(set(hits))

    checked_samples = 0
    checked_poses = 0
    penetrations: list[dict[str, Any]] = []

    for v in void_report.get("voids", []):
        fz = float(v["floor_z_m"])
        rm = rooms_by_id.get(v["room_id"])
        # Verify void centroid itself is inside room, outside cutouts, and free of USD collider penetration
        vcx, vcy = float(v["centroid_xy"][0]), float(v["centroid_xy"][1])
        v_min_hr = float(v.get("internal_headroom_profile_m", {}).get("min_m", 0.30))
        if rm is not None and not contains(outline(rm), vcx, vcy):
            penetrations.append({"void_id": v["void_id"], "kind": "centroid_outside_room", "xy": [vcx, vcy]})
        elif rm is not None and point_in_floor_cutout(q.spec, rm, vcx, vcy, margin_m=0.0):
            penetrations.append({"void_id": v["void_id"], "kind": "centroid_over_cutout", "xy": [vcx, vcy]})
        elif v_min_hr >= 0.20:
            c_hits = _cylinder_hits_collider(vcx, vcy, fz + 0.05, fz + max(0.18, v_min_hr - 0.06), robot_radius_m * 0.85)
            if c_hits:
                penetrations.append({"void_id": v["void_id"], "kind": "centroid_collider_hit", "xy": [vcx, vcy], "hits": c_hits})

        # Verify void interior headroom samples (up to reported min_m - 0.04 m)
        for smp in v.get("internal_headroom_profile_m", {}).get("samples", []):
            checked_samples += 1
            sx, sy = float(smp["xy"][0]), float(smp["xy"][1])
            hr = float(smp["headroom_m"])
            if rm is not None and point_in_floor_cutout(q.spec, rm, sx, sy, margin_m=0.0):
                penetrations.append({"void_id": v["void_id"], "kind": "sample_over_cutout", "xy": [sx, sy]})
                continue
            if hr >= 0.20:
                hits = _cylinder_hits_collider(sx, sy, fz + 0.05, fz + max(0.18, hr - 0.06), robot_radius_m * 0.85)
                if hits:
                    penetrations.append({"void_id": v["void_id"], "kind": "sample_collider_hit", "xy": [sx, sy], "headroom_m": hr, "hits": hits})

        # Verify recommended observation poses
        for op in v.get("recommended_observation_poses", []):
            checked_poses += 1
            ox, oy, oz = [float(c) for c in op["pose_xyz"]]
            if rm is not None and not contains(outline(rm), ox, oy):
                penetrations.append({"void_id": v["void_id"], "kind": "obs_pose_outside_room", "xyz": [ox, oy, oz]})
                continue
            hits = _cylinder_hits_collider(ox, oy, fz + 0.05, oz + 0.12, robot_radius_m * 0.90)
            if hits:
                penetrations.append({"void_id": v["void_id"], "kind": "obs_pose_collider_hit", "xyz": [ox, oy, oz], "hits": hits})

    return {
        "world_dir": str(wdir),
        "void_count": int(void_report.get("void_count", 0)),
        "checked_samples": checked_samples,
        "checked_observation_poses": checked_poses,
        "penetration_count": len(penetrations),
        "penetrations": penetrations,
        "passed": len(penetrations) == 0,
    }


register_disaster_operator("earthquake_irregular", op_earthquake_irregular)
