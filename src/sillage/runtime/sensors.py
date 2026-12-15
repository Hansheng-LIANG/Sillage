import numpy as np


def world_rays(shape, intrinsics, quat_ros):
    """Convert ROS optical (+Z forward, +Y down) image rays into world space."""
    h, w = shape
    y, x = np.indices((h, w), dtype=np.float32)
    k = np.asarray(intrinsics)
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid focal length")
    q, i, j, r = quat_ros
    rotation = np.array(
        [
            [1 - 2 * (j * j + r * r), 2 * (i * j - q * r), 2 * (i * r + q * j)],
            [2 * (i * j + q * r), 1 - 2 * (i * i + r * r), 2 * (j * r - q * i)],
            [2 * (i * r - q * j), 2 * (j * r + q * i), 1 - 2 * (i * i + j * j)],
        ],
        dtype=np.float32,
    )
    return (
        np.stack(
            [(x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1], np.ones_like(x)], axis=-1
        )
        @ rotation.T
    )


def scan_horizontal(position, quat_wxyz, count=360, distance=20.0):
    """Horizontal PhysX rays at the front lidar origin of the team's S10 URDF."""
    import omni.physx
    from pxr import Gf

    scene = omni.physx.get_physx_scene_query_interface()
    rotation = Gf.Rotation(Gf.Quatd(float(quat_wxyz[0]), Gf.Vec3d(*quat_wxyz[1:])))
    origin = Gf.Vec3d(*position) + rotation.TransformDir(
        Gf.Vec3d(0.22341, 0.0, -0.0001)
    )
    ranges = np.full(count, np.inf, np.float32)
    for i, t in enumerate(np.linspace(-np.pi, np.pi, count, endpoint=False)):
        direction = rotation.TransformDir(
            Gf.Vec3d(float(np.cos(t)), float(np.sin(t)), 0)
        )

        def hit(row):
            if "/Robot/" not in row.rigid_body:
                ranges[i] = min(ranges[i], row.distance)
            return True

        scene.raycast_all(tuple(origin), tuple(direction), distance, hit)
    return ranges
