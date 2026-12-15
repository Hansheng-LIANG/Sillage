"""Render a fixed, collision-checked camera walk in each furnished M3.3 world."""

import json
import numpy as np
from sillage.worldgen.navigation.occupancy import Grid
from sillage.runtime.world_env import WorldEnv


def route(env):
    grid = Grid(env.stage, 0)
    rooms = {r.room_id: r for r in env.spec.structure.rooms}
    for door in env.spec.structure.openings:
        if not set(door.connects) <= rooms.keys():
            continue
        centers = [np.mean(rooms[k].bounds_xy, axis=0) for k in door.connects]
        path = grid.path(*centers)
        if len(path) < 2:
            continue
        if not all(
            np.all(p > np.array(rooms[k].bounds_xy[0]))
            and np.all(p < np.array(rooms[k].bounds_xy[1]))
            for k, p in zip(door.connects, [np.array(path[0]), np.array(path[-1])])
        ):
            continue
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]

        def at(t):
            return np.array([np.interp(t, distance, c) for c in zip(*path)])

        poses = []
        for t in np.linspace(0, distance[-1], 120):
            xy = at(t)
            d = at(t + 1.0) - at(t - 0.45)
            d /= np.linalg.norm(d)
            poses.append([*xy, *d])
        return door.connects, path, poses
    raise RuntimeError(f"No walk between room centers in {env.directory}")


def render(directory, out):
    from isaacsim.sensors.camera import Camera
    from pxr import UsdGeom, Gf
    import imageio.v2 as imageio

    env = WorldEnv(directory)
    try:
        env.load()
        env.reset()
        rooms, waypoints, poses = route(env)
        camera = Camera(prim_path="/World/Tour", resolution=(640, 360))
        camera.initialize()
        prim = env.stage.GetPrimAtPath("/World/Tour")
        UsdGeom.Camera(prim).CreateFocalLengthAttr(9.5)
        transform = UsdGeom.Xformable(prim).MakeMatrixXform()
        name = env.spec.meta.world_id
        with imageio.get_writer(
            str(out / (name + ".mp4")), fps=15, codec="libx264", macro_block_size=None
        ) as writer:
            for i, (x, y, u, v) in enumerate(poses):
                mat = Gf.Matrix4d().SetLookAt(
                    Gf.Vec3d(x, y, 1.48),
                    Gf.Vec3d(x + u, y + v, 1.30),
                    Gf.Vec3d(0, 0, 1),
                )
                transform.Set(mat.GetInverse())
                if i == 0:
                    for _ in range(35):
                        env.step(render=True)
                for _ in range(3):
                    env.step(render=False)
                env.step(render=True)
                frame = camera.get_rgba()[..., :3].copy()
                if frame.shape != (360, 640, 3) or frame.std() < 1:
                    raise RuntimeError(f"Empty tour frame {name} {i}")
                writer.append_data(frame)
                if i in (0, 60, 119):
                    imageio.imwrite(out / f"{name}_{i}.jpg", frame)
        (out / (name + ".json")).write_text(
            json.dumps(dict(rooms=rooms, waypoints=waypoints, xy_direction=poses))
        )
        print("Tour", name, rooms, len(poses), flush=True)
        return dict(
            world_id=name,
            directory=str(directory),
            rooms=rooms,
            frames=len(poses),
            passed=True,
        )
    finally:
        env.close()


def tours(root, out):
    import os

    build = os.environ["M3_INDOOR_BUILD"]
    report = root / "reports/m3/m33" / build
    rows = json.loads((report / "summary.json").read_text())
    if (
        not (report / "completed").exists()
        or len(rows) != 14
        or not all(r["passed"] for r in rows)
    ):
        raise ValueError("Expected a complete M3.3 fourteen-world build")
    return [render(root / "worlds/m3" / row["world_id"] / build, out) for row in rows]
