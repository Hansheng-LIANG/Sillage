"""Inspect authored physics and composed visual bounds without launching Kit."""

import math
from pathlib import Path
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from sillage.specs.manifest import WorldManifest


def colliders(prim):
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if (
            child.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get()
            is not False
        ):
            yield child


def audit(directory):
    directory = Path(directory)
    manifest = WorldManifest.load(directory / "world_manifest.json")
    stage = Usd.Stage.Open(str(directory / manifest.usd_root))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    missing, errors, absent = [], {}, []
    mismatched = []
    for obj in manifest.objects:
        prim = stage.GetPrimAtPath(obj.prim_path)
        if not prim:
            absent.append(obj.object_id)
            continue
        rigid = [
            str(p.GetPath())
            for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
        ]
        if (obj.physics_mode == "static" and rigid) or (
            obj.physics_mode == "dynamic_pushable" and rigid != [obj.prim_path]
        ):
            mismatched.append(obj.object_id)
        if not any(colliders(prim)) and not obj.attributes.get("visual_only"):
            missing.append(obj.object_id)
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            absent.append(obj.object_id)
            continue
        err = max(
            abs(p[i] - q[i])
            for p, q in [(box.GetMin(), obj.aabb_min), (box.GetMax(), obj.aabb_max)]
            for i in range(3)
        )
        if err > 0.05:
            errors[obj.object_id] = round(err, 5)
    from sillage.specs.world_spec import WorldSpec

    issues = architecture(stage, WorldSpec.from_yaml(directory / "world_spec.yaml"))
    return dict(
        body_mismatches=mismatched,
        structure_errors=issues,
        world_id=manifest.world_id,
        objects=len(manifest.objects),
        missing_colliders=missing,
        bounds_errors=errors,
        missing_visuals=absent,
        passed=not (missing or errors or absent or issues or mismatched),
    )


def architecture(stage, spec):
    from sillage.worldgen.compiler.geometry import outline

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

    def box(p):
        return cache.ComputeWorldBound(p).ComputeAlignedRange()

    from sillage.runtime.stage_paths import (
        find_door_prims,
        floor_stage_prefix,
        has_streaming_floors,
        is_floor_loaded,
    )

    failures = []
    is_streaming = has_streaming_floors(stage)
    if is_streaming:
        if len(stage.GetRootLayer().subLayerPaths) < 2:
            failures.append("layer stack")
    elif len(stage.GetRootLayer().subLayerPaths) != 5:
        failures.append("layer stack")
    walls = []
    wall_prims = []
    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    for room in spec.structure.rooms:
        if is_streaming and not is_floor_loaded(stage, room.floor_index):
            continue
        pref = floor_stage_prefix(stage, room.floor_index) if is_streaming else "/World"
        prim = stage.GetPrimAtPath(f"{pref}/Architecture/Room_{room.room_id}")
        if not prim:
            failures.append(room.room_id)
            continue
        for p in prim.GetChildren():
            if p.GetName().startswith("Wall_"):
                walls.append(box(p))
                wall_prims.append(p)
        floor_prims = [
            p
            for p in colliders(prim)
            if f"/Room_{room.room_id}/Floor" in str(p.GetPath())
        ]
        floors = [box(p) for p in floor_prims]
        from sillage.specs.structure import (
            is_axis_aligned,
            polygon_area,
            polygon_boolean_area,
            rect_to_polygon,
        )
        from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

        poly_rm = outline(room)
        cut_rects = list(room_floor_cutouts(spec, room))
        if cut_rects:
            area = polygon_boolean_area([poly_rm], [rect_to_polygon(c) for c in cut_rects])
        else:
            area = polygon_area(poly_rm)

        def _mesh_top_area(mp) -> float:
            mesh = UsdGeom.Mesh(mp)
            pts = mesh.GetPointsAttr().Get()
            fvc = mesh.GetFaceVertexCountsAttr().Get()
            fvi = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts or not fvc or not fvi:
                b = box(mp)
                return float(b.GetSize()[0] * b.GetSize()[1])
            xf = UsdGeom.Xformable(mp).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            wpts = [xf.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2]))) for p in pts]
            z_top = max(p[2] for p in wpts)
            total_a = 0.0
            off = 0
            for cnt in fvc:
                idxs = fvi[off : off + cnt]
                off += cnt
                if cnt < 3:
                    continue
                if all(abs(wpts[i][2] - z_top) < 1e-3 for i in idxs):
                    p0 = wpts[idxs[0]]
                    for k in range(1, cnt - 1):
                        p1, p2 = wpts[idxs[k]], wpts[idxs[k + 1]]
                        cross_z = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
                        total_a += 0.5 * abs(cross_z)
            return total_a

        if is_axis_aligned(poly_rm):
            actual = sum(b.GetSize()[0] * b.GetSize()[1] for b in floors)
        else:
            actual = sum(_mesh_top_area(mp) for mp in floor_prims)
        if (
            (area > 0.02 and not floors)
            or abs(area - actual) > 0.02
            or any(abs(b.GetMax()[2] - room.elevation_z) > 0.01 for b in floors)
        ):
            failures.append(room.room_id + "/floor")

        # Audit ceiling slab cutouts as well (G03/V01): claimed ceiling_cutouts & damage.ceiling_hole must be removed in USD
        raw_c_cuts = list(room.attributes.get("ceiling_cutouts", []) or [])
        dmg_c = room.attributes.get("damage", {}) or {}
        if dmg_c.get("ceiling_hole"):
            raw_c_cuts.append({"bounds_xy": dmg_c["ceiling_hole"]})
        if raw_c_cuts:
            c_cut_polys = []
            for c in raw_c_cuts:
                raw_c = c.get("bounds_xy") if isinstance(c, dict) else c
                if isinstance(raw_c, (list, tuple)) and len(raw_c) == 2:
                    c_cut_polys.append(
                        rect_to_polygon(((float(raw_c[0][0]), float(raw_c[0][1])), (float(raw_c[1][0]), float(raw_c[1][1]))))
                    )
            if c_cut_polys:
                exp_ceil_area = polygon_boolean_area([poly_rm], c_cut_polys)
                ceil_prims = [
                    p
                    for p in Usd.PrimRange(prim)
                    if p.IsA(UsdGeom.Mesh)
                    and f"/Room_{room.room_id}/Ceiling" in str(p.GetPath())
                    and not p.GetName().startswith("CeilingFixture")
                    and not p.GetName().startswith("CeilingRib")
                ]
                act_ceil_area = sum(_mesh_top_area(mp) for mp in ceil_prims)
                if abs(exp_ceil_area - act_ceil_area) > 0.02:
                    failures.append(room.room_id + "/ceiling")

    # Collect glass partition panes across loaded rooms to catch glass sealing doors/openings (V01)
    glass_pane_prims = [
        p
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Gprim)
        and p.GetName() == "Pane"
        and "/GlassPartition_" in str(p.GetPath())
    ]

    # Precompute world AABB + inverse transform + local OBB bounds ONCE per wall/glass prim (1000x faster on towers!)
    def _build_obb_cache(prims):
        entries = []
        for mp in prims:
            wb = box(mp)
            if wb.IsEmpty():
                continue
            pts = UsdGeom.Mesh(mp).GetPointsAttr().Get() if mp.IsA(UsdGeom.Mesh) else None
            if pts:
                xf = UsdGeom.Xformable(mp).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                inv_xf = xf.GetInverse()
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                zs = [float(p[2]) for p in pts]
                entries.append((wb, inv_xf, (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))))
            else:
                entries.append((wb, None, None, None))
        return entries

    wall_obbs = _build_obb_cache(wall_prims)
    glass_obbs = _build_obb_cache(glass_pane_prims)

    def _point_in_cached_obb(entry, pt: tuple[float, float, float], pad: float = 1e-4) -> bool:
        wb, inv_xf, lmin, lmax = entry
        pvec = Gf.Vec3d(pt[0], pt[1], pt[2])
        if not wb.Contains(pvec):
            return False
        if inv_xf is None or lmin is None or lmax is None:
            return True
        lp = inv_xf.Transform(pvec)
        return (
            lmin[0] - pad <= lp[0] <= lmax[0] + pad
            and lmin[1] - pad <= lp[1] <= lmax[1] + pad
            and lmin[2] - pad <= lp[2] <= lmax[2] + pad
        )

    from sillage.specs.structure import merged_room_wall_intervals
    from sillage.worldgen.compiler.geometry import opening_wall_yaw

    for op in spec.structure.openings:
        op_rooms = [rooms_by_id[c] for c in op.connects if c in rooms_by_id]
        if not op_rooms:
            continue
        if is_streaming and not any(is_floor_loaded(stage, r.floor_index) for r in op_rooms):
            continue
        z = float(op_rooms[0].elevation_z)
        sill = 0.85 if "exterior" in op.connects else 0.0
        wyaw = opening_wall_yaw(op_rooms[0], op.center_xy)
        tx, ty = math.cos(wyaw), math.sin(wyaw)
        ox, oy = float(op.center_xy[0]), float(op.center_xy[1])
        half_w = max(0.05, float(op.width_m) * 0.5)
        h_op = max(0.3, float(op.height_m))
        # Probe pass-through cross-section across width and height against both Wall_* and GlassPartition panes (V01)
        probes = [
            (ox + frac * half_w * tx, oy + frac * half_w * ty, z + sill + zf * h_op)
            for frac in (-0.72, -0.36, 0.0, 0.36, 0.72)
            for zf in (0.25, 0.55, 0.85)
        ]
        blocked_wall = any(
            _point_in_cached_obb(wo, pt)
            for pt in probes
            for wo in wall_obbs
        )
        blocked_glass = any(
            _point_in_cached_obb(go, pt)
            for pt in probes
            for go in glass_obbs
        )
        if blocked_wall or blocked_glass:
            failures.append(op.opening_id + "/blocked")
        if op.door_mode == "closed_pushable":
            _, hinge = find_door_prims(stage, op.opening_id, "/World", floor_index=op_rooms[0].floor_index)
            if not hinge:
                failures.append(op.opening_id + "/hinge")

    # Audit causal wall breaches: must align with a room wall AND be clear of solid Wall_* colliders in USD (V01)
    for room in spec.structure.rooms:
        if is_streaming and not is_floor_loaded(stage, room.floor_index):
            continue
        dmg = room.attributes.get("damage", {}) or {}
        raw_gaps = list(dmg.get("wall_gaps", []) or [])
        if dmg.get("wall_gap"):
            raw_gaps.append(dmg["wall_gap"])
        if not raw_gaps:
            continue
        spans = merged_room_wall_intervals(outline(room))
        for bi, gap in enumerate(raw_gaps):
            if not gap:
                continue
            probe_pts: list[tuple[float, float, float]] = []
            aligned = False
            if isinstance(gap, dict) and gap.get("p0") and gap.get("p1"):
                gx0, gy0 = float(gap["p0"][0]), float(gap["p0"][1])
                gx1, gy1 = float(gap["p1"][0]), float(gap["p1"][1])
                gz0, gz1 = float(gap["z0"]), float(gap["z1"])
                for tx, ty, nx, ny, d, s0, s1 in spans:
                    if abs(nx * gx0 + ny * gy0 - d) < 0.02 and abs(nx * gx1 + ny * gy1 - d) < 0.02:
                        gs0, gs1 = tx * gx0 + ty * gy0, tx * gx1 + ty * gy1
                        if min(max(gs0, gs1), s1) - max(min(gs0, gs1), s0) > 0.02:
                            aligned = True
                            break
                zm = 0.5 * (gz0 + gz1)
                for fr in (0.25, 0.5, 0.75):
                    probe_pts.append((gx0 + fr * (gx1 - gx0), gy0 + fr * (gy1 - gy0), zm))
            elif isinstance(gap, (list, tuple)) and len(gap) == 6:
                gk, gf, ga, gb, gz0, gz1 = gap
                lo_g, hi_g = min(float(ga), float(gb)), max(float(ga), float(gb))
                for tx, ty, nx, ny, d, s0, s1 in spans:
                    if gk == 0 and abs(ty) < 1e-4 and abs(abs(ny) - 1.0) < 1e-4 and abs(ny * float(gf) - d) < 0.015:
                        sa_g, sb_g = tx * lo_g, tx * hi_g
                        if min(max(sa_g, sb_g), s1) - max(min(sa_g, sb_g), s0) > 0.02:
                            aligned = True
                            break
                    elif gk == 1 and abs(tx) < 1e-4 and abs(abs(nx) - 1.0) < 1e-4 and abs(nx * float(gf) - d) < 0.015:
                        sa_g, sb_g = ty * lo_g, ty * hi_g
                        if min(max(sa_g, sb_g), s1) - max(min(sa_g, sb_g), s0) > 0.02:
                            aligned = True
                            break
                zm = 0.5 * (float(gz0) + float(gz1))
                for fr in (0.25, 0.5, 0.75):
                    v = lo_g + fr * (hi_g - lo_g)
                    probe_pts.append((v, float(gf), zm) if gk == 0 else (float(gf), v, zm))
            if not aligned or any(_point_in_cached_obb(wo, pt) for pt in probe_pts for wo in wall_obbs):
                failures.append(f"{room.room_id}/wall_breach_{bi}")
    for tr in spec.structure.elevation_transitions:
        from_rm = rooms_by_id.get(tr.from_room)
        if is_streaming and from_rm is not None and not is_floor_loaded(stage, from_rm.floor_index):
            continue
        pref = floor_stage_prefix(stage, from_rm.floor_index) if (is_streaming and from_rm is not None) else "/World"
        p = stage.GetPrimAtPath(f"{pref}/Architecture/Transition_{tr.transition_id}")
        if not p or len(list(colliders(p))) < (
            1 if tr.kind == "ramp" else tr.num_steps
        ):
            failures.append(tr.transition_id)
    return failures


# Minimum furniture for the seven supplied prototypes. Arbitrary user layouts
# can use these diagnostics without making them compilation constraints.
REQUIRED_GROUPS = {
    "bedroom": {"bed": 1, "cabinet": 1},
    "study": {"desk": 1, "office_chair": 1},
    "living_room": {"sofa": 1, "coffee_table": 1, "tv": 1},
    "kitchen": {"refrigerator": 1, "cabinet": 1},
    "dining_room": {"dining_table": 1, "chair": 2},
    "office": {"desk": 1, "office_chair": 1},
    "lounge": {"sofa": 1, "coffee_table": 1},
    "lobby": {"desk": 1, "sofa": 1},
    "meeting_room": {"conference_table": 1, "office_chair": 2},
    "packing_room": {"packing_table": 1, "pallet": 1},
    "storage_bay": {"industrial_rack": 1, "pallet": 1},
    "loading_zone": {"pallet": 1},
    "classroom": {"desk": 2, "chair": 2},
    "ward": {"bed": 1, "nightstand": 1},
    "clinic_room": {"desk": 1, "office_chair": 1},
    "retail_hall": {"shelf": 1},
    "showroom": {"shelf": 1},
    "cafe_area": {"dining_table": 1, "chair": 2},
}


def group_deficits(kind, counts):
    return {
        key: n - counts.get(key, 0)
        for key, n in REQUIRED_GROUPS.get(kind, {}).items()
        if counts.get(key, 0) < n
    }


def furnishing(directory):
    from collections import Counter

    manifest = WorldManifest.load(directory / "world_manifest.json")
    groups = {}
    missing = []
    shortages = {}
    warnings = []
    for room in manifest.rooms:
        objs = [o for o in manifest.objects if o.room_id == room.room_id]
        counts = Counter(o.category for o in objs)
        groups[room.room_id] = dict(counts)
        for o in objs:
            if not o.attributes.get("asset_selection", {}).get("within_range", True):
                warnings.append(o.object_id)
        deficit = group_deficits(room.room_type, counts)
        if deficit:
            shortages[room.room_id] = deficit
            missing.append(room.room_id)
        elif room.room_type == "meeting_room":
            if (
                counts["conference_table"] != 1
                or counts["office_chair"] < 2
                or any(
                    o.category == "conference_table" and o.object_id in warnings
                    for o in objs
                )
            ):
                missing.append(room.room_id)
    return dict(
        groups=groups,
        missing_groups=missing,
        group_deficits=shortages,
        dimension_warnings=warnings,
    )
