"""Reconcile generated furniture with resolved (not nominal) dimensions."""

import math

from pxr import Gf, Usd, UsdGeom

from sillage.specs.structure import contains

from .geometry import outline


def _obb_2d_info(obj) -> tuple[float, float, float, float, float, float, float, float] | None:
    """Return `(cx, cy, ux, uy, vx, vy, hx, hy)` in world XY from compiled/baked matrix + local_bounds."""
    mat = obj.attributes.get("baked_matrix") or obj.attributes.get("compiled_matrix")
    lb = obj.attributes.get("local_bounds")
    if not mat or len(mat) != 16 or not lb or len(lb) != 2:
        return None
    r0x, r0y = float(mat[0]), float(mat[1])
    r1x, r1y = float(mat[4]), float(mat[5])
    n0 = math.hypot(r0x, r0y)
    n1 = math.hypot(r1x, r1y)
    if n0 < 1e-6 or n1 < 1e-6:
        return None
    ux, uy = r0x / n0, r0y / n0
    vx, vy = r1x / n1, r1y / n1
    # Only use 2D OBB fast path when box is approximately upright (no large pitch/roll)
    if abs(float(mat[10])) < 0.98:
        return None
    lmn, lmx = lb[0], lb[1]
    lcx = 0.5 * (float(lmn[0]) + float(lmx[0]))
    lcy = 0.5 * (float(lmn[1]) + float(lmx[1]))
    hx = 0.5 * abs(float(lmx[0]) - float(lmn[0])) * n0
    hy = 0.5 * abs(float(lmx[1]) - float(lmn[1])) * n1
    tx, ty = float(mat[12]), float(mat[13])
    cx = tx + lcx * r0x + lcy * r1x
    cy = ty + lcx * r0y + lcy * r1y
    return (cx, cy, ux, uy, vx, vy, hx, hy)


def _obb_2d_overlap_depth(a_info, b_info) -> float:
    """Return minimum 2D SAT penetration depth (> 0 if overlapping, <= 0 if separated)."""
    acx, acy, aux, auy, avx, avy, ahx, ahy = a_info
    bcx, bcy, bux, buy, bvx, bvy, bhx, bhy = b_info
    dx, dy = bcx - acx, bcy - acy
    min_pen = float("inf")
    for ax, ay in ((aux, auy), (avx, avy), (bux, buy), (bvx, bvy)):
        dist = abs(dx * ax + dy * ay)
        ra = ahx * abs(aux * ax + auy * ay) + ahy * abs(avx * ax + avy * ay)
        rb = bhx * abs(bux * ax + buy * ay) + bhy * abs(bvx * ax + bvy * ay)
        pen = (ra + rb) - dist
        if pen < min_pen:
            min_pen = pen
        if min_pen <= 0.0:
            return min_pen
    return min_pen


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
        oa = _obb_2d_info(a)
        for b in checked[i + 1 :]:
            pb = by_id[b.object_id]
            if pa.parent_prop_id == b.object_id or pb.parent_prop_id == a.object_id:
                continue
            ov = [
                min(a.aabb_max[k], b.aabb_max[k]) - max(a.aabb_min[k], b.aabb_min[k])
                for k in range(3)
            ]
            if all(d > tolerance_m for d in ov):
                # Narrow-phase 2D SAT for rotated boxes & cylinder circular footprint (P06)
                ob = _obb_2d_info(b)
                if oa is not None and ob is not None:
                    pen_2d = _obb_2d_overlap_depth(oa, ob)
                    if pen_2d <= tolerance_m:
                        continue
                elif a.attributes.get("shape") == "cylinder" and b.attributes.get("shape") == "cylinder":
                    ra_c = 0.5 * max(a.aabb_max[0] - a.aabb_min[0], a.aabb_max[1] - a.aabb_min[1])
                    rb_c = 0.5 * max(b.aabb_max[0] - b.aabb_min[0], b.aabb_max[1] - b.aabb_min[1])
                    dc = math.hypot(
                        0.5 * (a.aabb_min[0] + a.aabb_max[0]) - 0.5 * (b.aabb_min[0] + b.aabb_max[0]),
                        0.5 * (a.aabb_min[1] + a.aabb_max[1]) - 0.5 * (b.aabb_min[1] + b.aabb_max[1]),
                    )
                    if (ra_c + rb_c) - dc <= tolerance_m:
                        continue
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
        p.prop_id
        for p in spec.props
        if (partial and not p.attributes.get("generated"))
        or (
            p.placement == "explicit"
            and (
                p.attributes.get("exact_center_z")
                or p.category == "structural_beam"
                or p.attributes.get("allow_overlap")
            )
        )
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
                        m_prim = stage.GetPrimAtPath(member.prim_path)
                        attr = m_prim.GetAttribute("xformOp:translate")
                        attr.Set(attr.Get() + Gf.Vec3d(dx, dy, 0))
                        member.attributes["placement_adjustment_xy"] = [dx, dy]
                        # Keep manifest pose, AABB, and compiled_matrix synchronized with final USD transform (P03)
                        m_mat = UsdGeom.Xformable(m_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        m_tr = m_mat.ExtractTranslation()
                        member.pose_xyz = (float(m_tr[0]), float(m_tr[1]), float(m_tr[2]))
                        member.aabb_min = (
                            float(member.aabb_min[0]) + dx,
                            float(member.aabb_min[1]) + dy,
                            float(member.aabb_min[2]),
                        )
                        member.aabb_max = (
                            float(member.aabb_max[0]) + dx,
                            float(member.aabb_max[1]) + dy,
                            float(member.aabb_max[2]),
                        )
                        if not member.attributes.get("baked_matrix"):
                            member.attributes["compiled_matrix"] = [
                                float(m_mat[r][c]) for r in range(4) for c in range(4)
                            ]
                        sp = spec_by_id.get(member.object_id)
                        if sp is not None and sp.pose_xyz_yaw is not None:
                            px, py, pz, pyaw = sp.pose_xyz_yaw
                            sp.pose_xyz_yaw = (px + dx, py + dy, pz, pyaw)
                fixed.append(([x, y, a[2]], [u, v, b[2]]))
                break
            else:
                raise ValueError(f"Unplaceable {obj.object_id}, size {a}..{b}")
    props.Save()
