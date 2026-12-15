"""Reconcile generated furniture with resolved (not nominal) dimensions."""

import math

from pxr import Gf, Usd, UsdGeom

from sillage.specs.structure import contains

from .geometry import outline


def check_explicit_overlaps(objects, spec, tolerance_m=0.02):
    """Fail fast when two authored/explicit non-parent-child props interpenetrate in 3D."""
    by_id = {p.prop_id: p for p in spec.props}
    checked = [
        o
        for o in objects
        if not o.attributes.get("visual_only")
        and by_id.get(o.object_id) is not None
        and by_id[o.object_id].placement == "explicit"
        and not by_id[o.object_id].attributes.get("generated")
        and not by_id[o.object_id].attributes.get("allow_overlap")
    ]
    for i, a in enumerate(checked):
        pa = by_id[a.object_id]
        for b in checked[i + 1 :]:
            pb = by_id[b.object_id]
            if pa.parent_prop_id == b.object_id or pb.parent_prop_id == a.object_id:
                continue
            ov = [
                min(a.aabb_max[k], b.aabb_max[k]) - max(a.aabb_min[k], b.aabb_min[k])
                for k in range(3)
            ]
            if all(d > tolerance_m for d in ov):
                raise ValueError(
                    f"Explicit prop overlap between {a.object_id} and {b.object_id}: "
                    f"overlap_xyz=({ov[0]:.3f}, {ov[1]:.3f}, {ov[2]:.3f}) m"
                )


def separate(stage, objects, spec):
    room_by_id = {r.room_id: r for r in spec.structure.rooms}
    spec_by_id = {p.prop_id: p for p in spec.props}
    grouped = {o.object_id: [] for o in objects}
    for o in objects:
        key = o.attributes.get("supported_by")
        if key and key in grouped:
            grouped[key].append(o)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    fixed = []
    for p in stage.GetPrimAtPath("/World/Architecture").GetChildren():
        if p.GetName().startswith(
            ("Door_", "Transition_")
        ) and not p.GetName().endswith("_hinge"):
            box = cache.ComputeWorldBound(p).ComputeAlignedRange()
            if not box.IsEmpty():
                fixed.append((list(box.GetMin()), list(box.GetMax())))
    for tr in spec.structure.elevation_transitions:
        if tr.floor_cutout_xy is not None:
            (cx0, cy0), (cx1, cy1) = tr.floor_cutout_xy
            z_to = room_by_id[tr.to_room].elevation_z
            fixed.append(([cx0 - 0.15, cy0 - 0.15, z_to], [cx1 + 0.15, cy1 + 0.15, z_to + 2.5]))
    for anchor in spec.structure.anchors:
        if anchor.anchor_id == "spawn":
            x, y, z = anchor.xyz
            fixed.append(([x - 0.62, y - 0.62, z], [x + 0.62, y + 0.62, z + 1.0]))
    for op in spec.structure.openings:
        if "exterior" in op.connects:
            continue
        r0 = next((room_by_id[k] for k in op.connects if k in room_by_id), None)
        if r0 is None:
            continue
        x, y = op.center_xy
        z = r0.elevation_z
        r = op.width_m / 2
        fixed.append(([x - r, y - r, z], [x + r, y + r, z + op.height_m]))
    # Keep larger immovable objects first. Generated props may move; authored positions never do.
    movable = [o for o in objects if not o.attributes.get("supported_by")]
    partial = any(p.attributes.get("generated") for p in spec.props)
    pinned = {
        p.prop_id for p in spec.props if partial and not p.attributes.get("generated")
    }
    movable.sort(
        key=lambda o: (
            o.object_id not in pinned,
            o.physics_mode != "static",
            -(o.aabb_max[0] - o.aabb_min[0]) * (o.aabb_max[1] - o.aabb_min[1]),
        )
    )
    offsets = sorted(
        [(i * 0.1, j * 0.1) for i in range(-20, 21) for j in range(-20, 21)],
        key=lambda t: math.hypot(*t),
    )
    props = next(
        layer
        for layer in stage.GetLayerStack()
        if layer.identifier.endswith("02_interactive_props.usd")
    )
    with Usd.EditContext(stage, props):
        for obj in movable:
            room = room_by_id[obj.room_id]
            polygon = outline(room)
            a, b = obj.aabb_min, obj.aabb_max
            if obj.object_id in pinned:
                fixed.append((a, b))
                continue
            relevant = [(u, v) for u, v in fixed if a[2] < v[2] and b[2] > u[2]]
            for dx, dy in offsets:
                x, y, u, v = a[0] + dx, a[1] + dy, b[0] + dx, b[1] + dy
                mx_pt, my_pt = (x + u) * 0.5, (y + v) * 0.5
                sample_pts = (
                    (x - 0.09, y - 0.09),
                    (x - 0.09, v + 0.09),
                    (u + 0.09, y - 0.09),
                    (u + 0.09, v + 0.09),
                    (mx_pt, y - 0.09),
                    (mx_pt, v + 0.09),
                    (x - 0.09, my_pt),
                    (u + 0.09, my_pt),
                )
                if any(not contains(polygon, i, j) for i, j in sample_pts):
                    continue
                if any(
                    x < mx[0] + 0.04
                    and u > mn[0] - 0.04
                    and y < mx[1] + 0.04
                    and v > mn[1] - 0.04
                    for mn, mx in relevant
                ):
                    continue
                if dx or dy:
                    for member in [obj, *grouped[obj.object_id]]:
                        attr = stage.GetPrimAtPath(member.prim_path).GetAttribute(
                            "xformOp:translate"
                        )
                        attr.Set(attr.Get() + Gf.Vec3d(dx, dy, 0))
                        member.attributes["placement_adjustment_xy"] = [dx, dy]
                        sp = spec_by_id.get(member.object_id)
                        if sp is not None and sp.pose_xyz_yaw is not None:
                            px, py, pz, pyaw = sp.pose_xyz_yaw
                            sp.pose_xyz_yaw = (px + dx, py + dy, pz, pyaw)
                fixed.append(([x, y, a[2]], [u, v, b[2]]))
                break
            else:
                raise ValueError(f"Unplaceable {obj.object_id}, size {a}..{b}")
    props.Save()
