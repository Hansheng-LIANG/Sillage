"""Inspect authored physics and composed visual bounds without launching Kit."""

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
        from sillage.specs.structure import is_axis_aligned, polygon_area, rectangles
        from sillage.worldgen.compiler.geometry import subtract_cutouts_xy
        from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

        poly_rm = outline(room)
        area = polygon_area(poly_rm)
        cut_rects = list(room_floor_cutouts(spec, room))
        if cut_rects:
            if is_axis_aligned(poly_rm):
                parts = list(rectangles(room.polygon)) if room.polygon else [room.bounds_xy]
                area = sum(
                    (sx1 - sx0) * (sy1 - sy0)
                    for part in parts
                    for (sx0, sy0), (sx1, sy1) in subtract_cutouts_xy(part, cut_rects)
                )
            else:
                # Subtract interior cutout areas cleanly for oblique rooms
                cut_area = sum(
                    max(0.0, c[1][0] - c[0][0]) * max(0.0, c[1][1] - c[0][1])
                    for c in cut_rects
                )
                area = max(0.0, area - cut_area)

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
            not floors
            or abs(area - actual) > 0.02
            or any(abs(b.GetMax()[2] - room.elevation_z) > 0.01 for b in floors)
        ):
            failures.append(room.room_id + "/floor")

    def _point_in_wall_obb(wp, pt: tuple[float, float, float]) -> bool:
        mesh = UsdGeom.Mesh(wp)
        pts = mesh.GetPointsAttr().Get()
        if not pts:
            return bool(box(wp).Contains(Gf.Vec3d(*pt)))
        xf = UsdGeom.Xformable(wp).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        lp = xf.GetInverse().Transform(Gf.Vec3d(*pt))
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        zs = [float(p[2]) for p in pts]
        return (
            min(xs) - 1e-4 <= lp[0] <= max(xs) + 1e-4
            and min(ys) - 1e-4 <= lp[1] <= max(ys) + 1e-4
            and min(zs) - 1e-4 <= lp[2] <= max(zs) + 1e-4
        )

    for op in spec.structure.openings:
        op_rooms = [rooms_by_id[c] for c in op.connects if c in rooms_by_id]
        if not op_rooms:
            continue
        if is_streaming and not any(is_floor_loaded(stage, r.floor_index) for r in op_rooms):
            continue
        z = op_rooms[0].elevation_z
        if any(_point_in_wall_obb(wp, (*op.center_xy, z + 1.1)) for wp in wall_prims):
            failures.append(op.opening_id + "/blocked")
        if op.door_mode == "closed_pushable":
            _, hinge = find_door_prims(stage, op.opening_id, "/World", floor_index=op_rooms[0].floor_index)
            if not hinge:
                failures.append(op.opening_id + "/hinge")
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
