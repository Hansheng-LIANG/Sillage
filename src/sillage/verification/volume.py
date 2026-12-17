"""Independent RTX volume test. No image-space smoke controller in this path."""

import os
import time
from pathlib import Path
import numpy as np


def attach_volume(stage, source):
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "omni.volume", True
    )
    import omni.volume

    volume_api = omni.volume.acquire_volume_interface()
    data = volume_api.create_from_file(str(source))
    names = [
        volume_api.get_short_grid_name(data, i)
        for i in range(volume_api.get_num_grids(data))
    ]
    if not names:
        raise ValueError("VDB has no readable grid")
    i = names.index("density") if "density" in names else 0
    low, high = np.array(volume_api.get_world_bounding_box(data, i), dtype=float)
    return compose_flow(stage, source, names, i, low, high)


def compose_flow(stage, source, names, i, low, high):
    from pxr import Gf, Usd, Sdf

    factor = 2.5 / max(high - low)
    # Instantiate only the Flow graph from the installed Kit VDB example.
    # Author a single static density input before composing the graph into the live stage.
    source_graph = next(
        Path(os.environ["ISAAC_SIM_PATH"]).glob(
            "extscache/omni.vdb_timesample_editor-*/data/animation.usda"
        )
    )
    layer = Sdf.Layer.CreateAnonymous("static_density.usda")
    Sdf.CreatePrimInLayer(layer, "/World").specifier = Sdf.SpecifierDef
    graph = Sdf.Layer.FindOrOpen(str(source_graph))
    Sdf.CopySpec(graph, "/World/Fire", layer, "/World/Cloud")
    flow = Usd.Stage.Open(layer)
    root = "/World/Cloud/"

    def attr(name, key):
        prop = flow.GetPrimAtPath(root + name).GetAttribute(key)
        if not prop:
            raise KeyError((name, key))
        return prop

    for p in flow.Traverse():
        for a in p.GetAttributes():
            if a.GetName().endswith(":assetPath"):
                a.Clear()
                if a.GetName() == "nanoVdbSmokes:assetPath":
                    a.Set(Sdf.AssetPath(str(source)))
                else:
                    a.Set(Sdf.AssetPath())
    emitter = next(
        p for p in flow.Traverse() if p.HasAttribute("nanoVdbSmokes:assetPath")
    )
    emitter.GetAttribute("nanoVdbSmokes:gridName").Set(names[i])
    emitter.GetAttribute("temperature").Set(0.0)
    emitter.GetAttribute("smokeScale").Set(8.0)
    center = (low + high) * 0.5
    shift = np.array([3.0, 3.0, 1.55]) - factor * np.array(
        [center[0], -center[2], center[1]]
    )
    attr("Xform", "xformOp:translate").Set(Gf.Vec3d(*map(float, shift)))
    attr("Xform", "xformOp:scale").Set(Gf.Vec3d(float(factor)))
    attr("Xform", "xformOp:rotateXYZ").Set(Gf.Vec3d(90.0, 0.0, 0.0))
    attr("flowSimulate", "densityCellSize").Set(0.025)
    attr("flowRender/rayMarch", "attenuation").Set(4.0)
    attr("flowRender/rayMarch", "colorScale").Set(1.0)
    attr("flowRender/rayMarch/cloud", "enableCloudMode").Set(True)
    attr("flowRender/rayMarch/cloud", "densityMultiplier").Set(8.0)
    # The sample graph uses blue outdoor sky light. Use neutral indoor smoke.
    ambient = (0.19, 0.19, 0.19)
    attr("flowRender/rayMarch/cloud", "ambientColor").Set(Gf.Vec3f(*ambient))
    attr("flowRender/rayMarch/cloud", "volumeBaseColor").Set(Gf.Vec3f(0.70))
    session = stage.GetSessionLayer()
    Sdf.CreatePrimInLayer(session, "/World")
    Sdf.CopySpec(layer, "/World/Cloud", session, "/World/Cloud")
    return stage.GetPrimAtPath(root + "flowSimulate"), dict(
        names=names,
        low=low.tolist(),
        high=high.tolist(),
        source=str(source),
        backend="Flow",
        ambient=ambient,
        base_color=(0.70,) * 3,
        cell_m=0.025,
        scale=float(factor),
    )


def render_pair(directory):
    from sillage.runtime.world_env import WorldEnv
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom
    import imageio.v2 as imageio
    import carb

    settings = carb.settings.get_settings()
    flag = "/rtx/flow/enabled"
    old = settings.get(flag)
    env = WorldEnv(directory)
    try:
        env.load()
        env.reset()
        settings.set_bool(flag, True)
        from sillage.config import default_assets_dir

        source = default_assets_dir() / "assets/openvdb/smoke2.vdb"
        vol, meta = attach_volume(env.stage, source)
        cameras = []
        for index, eye in enumerate([(3, 0.5, 1.4), (0.5, 3, 1.4)]):
            path = f"/World/vdbCam{index}"
            camera = Camera(prim_path=path, resolution=(640, 360))
            camera.initialize()
            p = env.stage.GetPrimAtPath(path)
            mat = (
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(3, 3, 1.55), Gf.Vec3d(0, 0, 1))
                .GetInverse()
            )
            UsdGeom.Xformable(p).MakeMatrixXform().Set(mat)
            UsdGeom.Camera(p).CreateFocalLengthAttr(14.0)
            cameras.append(camera)
        samples = []
        single_frames = []
        window = 16
        times = []
        for label, visible in [("off", False), ("on", True), ("restored", False)]:
            vol.GetAttribute("forceDisableEmitters").Set(not visible)
            vol.GetAttribute("forceClear").Set(True)
            env.step(render=True)
            vol.GetAttribute("forceClear").Set(False)
            print("Flow", label, env.sim.current_time, flush=True)
            for _ in range(90):
                env.step(render=True)
            t = time.monotonic()
            for _ in range(30):
                env.step(render=True)
            times.append((time.monotonic() - t) / 30)
            # Compare stationary density over a fixed time window to reduce Monte Carlo noise.
            frames = []
            for _ in range(window):
                env.step(render=True)
                frames.append(np.stack([c.get_rgba()[..., :3].copy() for c in cameras]))
            single_frames.append(frames[-1].astype(np.float32))
            mean = np.mean(frames, axis=0, dtype=np.float32)
            for j, view in enumerate(mean):
                frame = view.round().astype(np.uint8)
                imageio.imwrite(directory / f"volume_{j}_{label}.png", frame)
            samples.append(mean)
        a, b, c = single_frames
        off, on, back = samples
        delta = np.abs(on - off).mean(axis=(1, 2, 3))
        noise = np.abs(back - off).mean(axis=(1, 2, 3))
        red = ((on[..., 0] > on[..., 1] + 45) & (on[..., 0] > on[..., 2] + 45)).mean(
            axis=(1, 2)
        )
        return dict(
            window=window,
            single_volume_mae=np.abs(b - a).mean(axis=(1, 2, 3)).tolist(),
            single_noise_mae=np.abs(c - a).mean(axis=(1, 2, 3)).tolist(),
            renderer=settings.get("/rtx/rendermode"),
            red_fraction=red.tolist(),
            vdb=meta,
            frame_seconds=times,
            volume_mae=delta.tolist(),
            noise_mae=noise.tolist(),
            rendered=bool((delta > 3 * noise + 1).all() and (red < 0.001).all()),
        )
    finally:
        if old is not None:
            settings.set(flag, old)
        env.close()
