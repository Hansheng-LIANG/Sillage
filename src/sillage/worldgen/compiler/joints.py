import math
from pxr import Gf, Usd, UsdGeom, UsdPhysics


def _first_static_collider(prim):
    if not prim or not prim.IsValid():
        return None
    for p in Usd.PrimRange(prim):
        if (
            p.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
            and not p.HasAPI(UsdPhysics.RigidBodyAPI)
        ):
            return p
    return None


def hinge(stage, body, opening, horizontal_or_yaw, anchor_prim=None):
    """Attach a PhysX RevoluteJoint hinge along a horizontal, vertical, or arbitrary oblique wall.

    `horizontal_or_yaw`:
      - `float` (radians): canonical wall tangent angle; `body` is modeled in canonical local frame
        (door width along local +X, thickness along local Y) with `closed_yaw_deg = degrees(wall_yaw)`.
      - `bool` (legacy): `True` for horizontal box `(w, t, h)`, `False` for vertical box `(t, w, h)`.
    """
    sign = 1 if opening.hinge_side == "left" else -1
    half = 0.425 * opening.width_m * sign
    local = UsdGeom.Xformable(body)
    center = local.GetLocalTransformation().ExtractTranslation()

    if isinstance(horizontal_or_yaw, bool):
        anchor = Gf.Vec3f(-half, 0.0, 0.0) if horizontal_or_yaw else Gf.Vec3f(0.0, -half, 0.0)
        closed_deg = 0.0
    else:
        anchor = Gf.Vec3f(-half, 0.0, 0.0)
        closed_deg = math.degrees(float(horizontal_or_yaw))

    rot_closed = Gf.Rotation(Gf.Vec3d(0, 0, 1), closed_deg)
    total_deg = closed_deg + float(opening.initial_angle_deg)
    rot_total = Gf.Rotation(Gf.Vec3d(0, 0, 1), total_deg)

    world_pos0 = Gf.Vec3d(center) + rot_closed.TransformDir(Gf.Vec3d(anchor))
    new_center = world_pos0 - rot_total.TransformDir(Gf.Vec3d(anchor))
    local.GetOrderedXformOps()[0].Set(new_center)
    local.AddRotateZOp().Set(total_deg)

    joint = UsdPhysics.RevoluteJoint.Define(stage, str(body.GetPath()) + "_hinge")
    joint.CreateAxisAttr("Z")
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    static_anchor = _first_static_collider(anchor_prim)
    closed_mat = Gf.Matrix4d().SetRotate(rot_closed)
    if static_anchor is not None:
        joint.CreateBody0Rel().SetTargets([static_anchor.GetPath()])
        m0 = UsdGeom.Xformable(static_anchor).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        m0_inv = m0.GetInverse()
        joint.CreateLocalPos0Attr(Gf.Vec3f(m0_inv.Transform(world_pos0)))
        rel_rot = (closed_mat * m0_inv).ExtractRotationQuat()
        joint.CreateLocalRot0Attr(Gf.Quatf(rel_rot))
    else:
        joint.CreateLocalPos0Attr(Gf.Vec3f(world_pos0))
        if abs(closed_deg) > 1e-6:
            joint.CreateLocalRot0Attr(Gf.Quatf(rot_closed.GetQuat()))
    joint.CreateLocalPos1Attr(anchor)
    joint.CreateLowerLimitAttr(-105)
    joint.CreateUpperLimitAttr(105)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateDampingAttr(opening.damping)
    drive.CreateStiffnessAttr(0.0)
    drive.CreateTargetPositionAttr(float(opening.initial_angle_deg))


def drawer(stage, path, distance=0.35, anchor_prim=None):
    """A sliding tray, with travel along the tray's local +X."""
    body = stage.GetPrimAtPath(path)
    frame = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    joint = UsdPhysics.PrismaticJoint.Define(stage, path + "_slide")
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    joint.CreateAxisAttr("X")
    static_anchor = _first_static_collider(anchor_prim)
    if static_anchor is not None:
        joint.CreateBody0Rel().SetTargets([static_anchor.GetPath()])
        m0_inv = (
            UsdGeom.Xformable(static_anchor)
            .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            .GetInverse()
        )
        rel = frame * m0_inv
        joint.CreateLocalPos0Attr(Gf.Vec3f(rel.ExtractTranslation()))
        joint.CreateLocalRot0Attr(Gf.Quatf(rel.ExtractRotationQuat()))
    else:
        joint.CreateLocalPos0Attr(Gf.Vec3f(frame.ExtractTranslation()))
        joint.CreateLocalRot0Attr(Gf.Quatf(frame.ExtractRotationQuat()))
    joint.CreateLowerLimitAttr(0)
    joint.CreateUpperLimitAttr(float(distance))
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateDampingAttr(8.0)
    drive.CreateStiffnessAttr(0.0)
    drive.CreateTargetPositionAttr(0.0)
