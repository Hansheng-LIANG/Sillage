"""Known-mass push, stability, support, and joint limit checks for Isaac Sim."""

import math
from sillage.authoring.world_builder import WorldBuilder


def fixture():
    b = WorldBuilder("physics_lab")
    f = b.add_floor("main")
    f.add_room("a", bounds_xy=((0, 0), (7, 7)))
    f.add_room("b", bounds_xy=((7, 0), (12, 7)))
    f.connect("a", "b", (7, 3.5), door_mode="closed_pushable", opening_id="lab_door")
    for i, m in enumerate((1.0, 4.0)):
        b.add_object(
            f"box_{i}",
            "a",
            "cardboard_box",
            placement="explicit",
            pose_xyz_yaw=(2.0, 1.0 + 2 * i, 0, 0),
            physics_mode="dynamic_pushable",
            mass_kg=m,
        )
    for i in range(3):
        b.add_object(
            f"stack_{i}",
            "a",
            "cardboard_box",
            placement="explicit",
            pose_xyz_yaw=(4.0, 5.0, 0.363 * i, 0),
            physics_mode="dynamic_pushable",
            mass_kg=1.0,
        )
    b.add_object(
        "drawer",
        "b",
        "drawer",
        placement="explicit",
        pose_xyz_yaw=(9.0, 2.0, 0.8, 0.0),
        physics_mode="dynamic_pushable",
        mass_kg=2.0,
        attributes=dict(procedural=True, size_xyz=(0.5, 0.45, 0.18), slide_m=0.35),
    )
    for category, pos, size in [
        ("table", (9.0, 4.0, 0.0, 0.0), (1.8, 1.0, 0.8)),
        ("rack", (9.0, 6.0, 0.0, 0.0), (1.6, 0.6, 1.8)),
    ]:
        b.add_object(
            category,
            "b",
            category,
            placement="explicit",
            pose_xyz_yaw=pos,
            attributes=dict(procedural=True, component_furniture=True, size_xyz=size),
        )
    b.add_object(
        "slider",
        "b",
        "cardboard_box",
        placement="explicit",
        pose_xyz_yaw=(9.5, 4.25, 0.8, 0.0),
        physics_mode="dynamic_pushable",
        mass_kg=1.0,
        attributes=dict(procedural=True, size_xyz=(0.16, 0.16, 0.16)),
    )
    return b.build()


def exercise(path):
    from sillage.runtime.world_env import WorldEnv
    from pxr import UsdGeom, Usd, Gf, UsdPhysics
    import omni.physx

    env = WorldEnv(path)
    try:
        env.load()
        env.reset()
        for i in range(60):
            env.step(render=i % 4 == 0)
        from pxr import UsdUtils, PhysicsSchemaTools, Sdf

        interface = omni.physx.get_physx_simulation_interface()
        sid = UsdUtils.StageCache.Get().GetId(env.stage).ToLongInt()

        def impulse(path, value, where):
            interface.apply_force_at_pos(
                sid,
                PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path)),
                Gf.Vec3f(*value),
                Gf.Vec3f(*where),
                "Impulse",
            )

        def mat(path):
            return UsdGeom.Xformable(
                env.stage.GetPrimAtPath(path)
            ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        paths = ["/World/Props/box_0", "/World/Props/box_1"]
        door = "/World/Architecture/Door_lab_door"
        stack = "/World/Props/stack_2"
        start = mat(stack).ExtractTranslation()
        query = omni.physx.get_physx_scene_query_interface()

        def probe(xyz, direction, distance):
            hit = query.raycast_closest(xyz, direction, distance)
            return hit.get("collision", "") if hit["hit"] else ""

        probes = dict(
            tabletop=probe((9.0, 4.0, 1.2), (0.0, 0.0, -1.0), 0.6),
            leg=probe((8.28, 3.0, 0.3), (0.0, 1.0, 0.0), 2.0),
            underneath=probe((9.0, 3.0, 0.3), (0.0, 1.0, 0.0), 2.0),
            shelf=probe((9.0, 6.0, 1.25), (0.0, 0.0, -1.0), 0.41),
            bay=probe((9.0, 5.5, 1.22), (0.0, 1.0, 0.0), 1.0),
        )
        probes_ok = (
            all(probes[k] for k in ("tabletop", "leg", "shelf"))
            and not probes["underneath"]
            and not probes["bay"]
        )
        slider = "/World/Props/slider"
        impulse(slider, (2.8, 0.0, 0.0), tuple(mat(slider).ExtractTranslation()))
        for p in paths:
            impulse(p, (0.0, 0.0, 4.0), tuple(mat(p).ExtractTranslation()))
        tray = "/World/Props/drawer"
        tray_origin = mat(tray).ExtractTranslation()
        impulse(tray, (5.0, 0.0, 0.0), tuple(tray_origin))
        impulse(door, (3.0, 0.0, 0.0), (7.0, 4.0, 1.0))
        env.step(render=True)
        speeds = [
            float(
                UsdPhysics.RigidBodyAPI(env.stage.GetPrimAtPath(p))
                .GetVelocityAttr()
                .Get()[2]
            )
            for p in paths
        ]
        angles = []
        for i in range(120):
            env.step(render=i % 4 == 0)
            angles.append(mat(door).ExtractRotation().GetAngle())
        travel = mat(tray).ExtractTranslation()[0] - tray_origin[0]
        gap = math.dist(start, mat(stack).ExtractTranslation())
        height = mat(slider).ExtractTranslation()[2]
        return dict(
            probes=probes,
            slider_z_m=height,
            slide_m=travel,
            speeds=speeds,
            peak_angle=max(angles),
            stack_drift=gap,
            physics_ok=probes_ok
            and 0.05 < height < 0.15
            and 0.10 < travel < 0.37
            and speeds[0] > speeds[1] > 0
            and 1 < max(angles) < 107
            and gap < 0.02,
        )
    finally:
        env.close()
