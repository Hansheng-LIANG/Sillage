"""Interactive checks run in the real Isaac session. No pre-rendered input."""

import json
from .motion import MotionMetrics
import numpy as np


def walking(env, directory, seconds=60):
    from isaacsim.sensors.camera import Camera
    from pxr import UsdGeom, Gf
    import imageio.v2 as imageio
    from contextlib import ExitStack

    metrics = MotionMetrics(env.engine.actors)
    cameras = []
    # Single-room and multi-room scenes share the same west wing.
    for name, eye, target in [
        ("side", (3, 0.3, 1.45), (3, 3, 1)),
        ("front", (0.35, 3, 1.55), (5, 3, 1)),
        ("overhead", (3, 3, 3.03), (3.001, 3, 0)),
    ]:
        cam = Camera(prim_path="/World/Camera_" + name, resolution=(480, 270))
        cam.initialize()
        p = env.stage.GetPrimAtPath("/World/Camera_" + name)
        UsdGeom.Camera(p).CreateFocalLengthAttr(7.0)
        matrix = (
            Gf.Matrix4d()
            .SetLookAt(
                Gf.Vec3d(*eye),
                Gf.Vec3d(*target),
                Gf.Vec3d(0, 1, 0) if name == "overhead" else Gf.Vec3d(0, 0, 1),
            )
            .GetInverse()
        )
        UsdGeom.Xformable(p).MakeMatrixXform().Set(matrix)
        cameras.append(cam)
    for _ in range(30):
        env.step(render=True)
    with ExitStack() as stack:
        trace = stack.enter_context((directory / "people.jsonl").open("x"))
        video = stack.enter_context(
            imageio.get_writer(
                str(directory / "people.mp4"),
                fps=10,
                codec="libx264",
                macro_block_size=None,
            )
        )
        for tick in range(seconds * 60):
            env.step(render=True)
            metrics.sample(tick % 6 == 0)
            manager = env.engine.actors
            trace.write(
                json.dumps(dict(t=env.clock.seconds, actors=manager.telemetry)) + "\n"
            )
            if tick % 6 == 0:
                frames = [
                    np.asarray(cam.get_rgba(), dtype=np.uint8)[..., :3]
                    for cam in cameras
                ]
                video.append_data(np.concatenate(frames, axis=1))
    return metrics.results()


def validate_interactions(directory):
    from sillage.runtime.world_env import WorldEnv

    env = WorldEnv(directory)
    try:
        env.load()
        env.reset()
        return walking(env, directory)
    finally:
        env.close()
