"""Prefer an asset's existing colliders. Generate compound guides for open furniture."""

from pxr import UsdGeom, UsdPhysics, UsdShade, Gf, Usd
from sillage.verification.audit import colliders


def parts(category, size):
    x, y, z = size
    if category == "sofa":
        yield (0, 0, 0.27 * z), (x, y, 0.54 * z)
        yield (0, 0.41 * y, 0.77 * z), (x, 0.18 * y, 0.46 * z)
        for side in (-1, 1):
            yield (side * 0.45 * x, -0.09 * y, 0.66 * z), (0.1 * x, 0.82 * y, 0.24 * z)
    elif category in {
        "desk",
        "lab_bench",
        "packing_table",
        "table",
        "coffee_table",
        "dining_table",
        "conference_table",
        "chair",
        "office_chair",
        "armchair",
        "shelf",
        "bookshelf",
        "rack",
        "storage_rack",
        "industrial_rack",
    }:
        chair = "chair" in category
        shelf = category in {
            "shelf",
            "bookshelf",
            "rack",
            "storage_rack",
            "industrial_rack",
        }
        height = z * 0.48 if chair else z
        thickness = min(0.06, height * 0.15)
        count = max(2, round(z / 0.42)) if shelf else 1
        for i in range(count):
            yield (0, 0, height * (i + 1) / count - thickness / 2), (x, y, thickness)
        if chair:
            yield (0, y * 0.46, (height + z) * 0.5), (x, 0.08 * y, z - height)
        leg = min(0.07, 0.15 * x, 0.15 * y)
        for a in (-1, 1):
            for b in (-1, 1):
                yield (
                    (a * x * 0.4, b * y * 0.4, (height - thickness) / 2),
                    (leg, leg, height - thickness),
                )
    else:
        yield (0, 0, z / 2), (x, y, z)


def ensure_collision(stage, prim, prop, size, material):
    # A fixed prop may reference a source asset with its own dynamic actor.
    # Disable inherited bodies before proxy generation; dynamic props use one owner.
    if prop.physics_mode != "articulated":
        source_joints = []
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if child.HasAPI(UsdPhysics.ArticulationRootAPI):
                if child.IsInstanceProxy():
                    raise ValueError(f"Instanced articulation {child.GetPath()}")
                child.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if child != prim and child.IsA(UsdPhysics.Joint):
                if child.IsInstanceProxy():
                    raise ValueError(f"Instanced joint {child.GetPath()}")
                source_joints.append(child)
                prim.SetCustomDataByKey("source_joint_disabled", True)
            if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI):
                if child.IsInstanceProxy():
                    raise ValueError(f"Instanced body {child.GetPath()}")
                child.RemoveAPI(UsdPhysics.RigidBodyAPI)
                if child.HasAPI(UsdPhysics.MassAPI):
                    child.RemoveAPI(UsdPhysics.MassAPI)
                prim.SetCustomDataByKey("source_body_removed", True)
        # PhysicsUSD resolves joint targets even when jointEnabled is false.
        # Deactivate only in the generated layer, after traversal has finished.
        for joint in reversed(source_joints):
            joint.SetActive(False)
    if prop.attributes.get("visual_only"):
        if prop.physics_mode != "static":
            raise ValueError("Dynamic visual-only asset")
        return
    inherited = list(colliders(prim))
    if inherited:
        visual = (
            UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            .ComputeWorldBound(prim)
            .ComputeAlignedRange()
        )
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), ["default", "proxy", "guide", "render"]
        )

        def contained(p):
            b = cache.ComputeWorldBound(p).ComputeAlignedRange()
            return not b.IsEmpty() and all(
                b.GetMin()[i] >= visual.GetMin()[i] - 0.05
                and b.GetMax()[i] <= visual.GetMax()[i] + 0.05
                for i in range(3)
            )

        def dynamic_safe(p):
            if prop.physics_mode != "dynamic_pushable":
                return True
            if not p.IsA(UsdGeom.Mesh):
                return True
            if not p.HasAPI(UsdPhysics.MeshCollisionAPI):
                return False
            approx = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
            return approx not in (None, "", "none")

        if all(contained(p) and dynamic_safe(p) for p in inherited):
            return
        # Reject the compound as a whole if any source shape is mis-scaled or static-only trimesh on dynamic body.
        reason = (
            "dynamic_triangle_mesh"
            if prop.physics_mode == "dynamic_pushable"
            and not all(dynamic_safe(p) for p in inherited)
            else "outside_visual_bounds"
        )
        for p in inherited:
            if p.IsInstanceProxy():
                raise ValueError(f"Invalid instanced collider {p.GetPath()}")
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
        prim.SetCustomDataByKey("replaced_collision", reason)
    for i, (center, scale) in enumerate(parts(prop.category, size)):
        shape = UsdGeom.Cube.Define(stage, prim.GetPath().AppendChild(f"Collision_{i}"))
        shape.CreateSizeAttr(1.0)
        shape.CreatePurposeAttr("guide")
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*scale))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(
            material, materialPurpose="physics"
        )


def inspect_objects(stage, objects, spec):
    from sillage.specs.manifest import rotation_from_row_matrix4d

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    physical = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), ["default", "render", "guide", "proxy"]
    )
    by_id = {p.prop_id: p for p in spec.props}
    for obj in objects:
        prim = stage.GetPrimAtPath(obj.prim_path)
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            raise ValueError(f"Empty visual bounds: {obj.object_id}")
        obj.aabb_min = tuple(box.GetMin())
        obj.aabb_max = tuple(box.GetMax())
        world_mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        obj.pose_xyz = tuple(world_mat.ExtractTranslation())
        flat16 = [float(world_mat[r][c]) for r in range(4) for c in range(4)]
        quat, front = rotation_from_row_matrix4d(flat16)
        obj.quat_wxyz = quat
        obj.canonical_front_w = front
        prop = by_id[obj.object_id]
        collision = []
        for child in colliders(prim):
            b = physical.ComputeWorldBound(child).ComputeAlignedRange()
            if not b.IsEmpty():
                collision.append(
                    dict(
                        path=str(child.GetPath()),
                        minimum=list(b.GetMin()),
                        maximum=list(b.GetMax()),
                    )
                )
        local_box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if not obj.attributes.get("baked_matrix"):
            obj.attributes["compiled_matrix"] = flat16
            if not local_box.IsEmpty():
                lmn, lmx = local_box.GetMin(), local_box.GetMax()
                obj.attributes["local_bounds"] = [
                    [float(lmn[0]), float(lmn[1]), float(lmn[2])],
                    [float(lmx[0]), float(lmx[1]), float(lmx[2])],
                ]
        obj.attributes.update(
            collision_replacement=prim.GetCustomDataByKey("replaced_collision"),
            collision_bounds=collision,
            supported_by=prop.parent_prop_id,
            support_gap_m=None,
            requested_asset=prop.asset_id,
            procedural=obj.asset_id.startswith("procedural/"),
            mass_source="configured"
            if prop.mass_kg is not None
            else "category_default"
            if prop.physics_mode == "dynamic_pushable"
            else None,
            local_bounds=[list(local_box.GetMin()), list(local_box.GetMax())],
        )
    index = {o.object_id: o for o in objects}
    for obj in objects:
        parent = index.get(obj.attributes["supported_by"])
        if parent:
            surface = parent.aabb_max[2]
            if "support_height_m" in obj.attributes:
                surface = parent.aabb_min[2] + obj.attributes["support_height_m"]
                if not parent.aabb_min[2] <= surface <= parent.aabb_max[2]:
                    raise ValueError(f"Invalid support height for {obj.object_id}")
            obj.attributes["support_gap_m"] = obj.aabb_min[2] - surface
            ov_x = min(obj.aabb_max[0], parent.aabb_max[0]) - max(obj.aabb_min[0], parent.aabb_min[0])
            ov_y = min(obj.aabb_max[1], parent.aabb_max[1]) - max(obj.aabb_min[1], parent.aabb_min[1])
            obj.attributes["support_xy_overlap_m"] = [round(float(ov_x), 4), round(float(ov_y), 4)]
            obj.attributes["support_xy_valid"] = bool(ov_x >= -0.02 and ov_y >= -0.02)
