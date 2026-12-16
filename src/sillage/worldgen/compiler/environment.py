from __future__ import annotations

import random
from pathlib import Path

from pxr import Gf, Sdf, UsdGeom, UsdLux

from sillage.assets.registry import AssetRegistry
from sillage.specs.world_spec import (
    WorldSpec,
)

from .primitives import (
    _create_box_mesh,
    _define_pbr_material,
    _new_stage,
)


def _build_disturbance_env_layer(
    spec: WorldSpec,
    registry: AssetRegistry,
    out_path: Path,
    rng: random.Random,
) -> None:
    stage = _new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/World/Disturbances")
    UsdGeom.Xform.Define(stage, "/World/Disturbances/Lights")
    UsdGeom.Xform.Define(stage, "/World/Disturbances/Occlusions")
    UsdGeom.Xform.Define(stage, "/World/Disturbances/SmokeZones")

    # 1. HDRI DomeLight
    lit = spec.disturbances.lighting
    dome = UsdLux.DomeLight.Define(stage, "/World/Disturbances/Lights/EnvDome")
    dome.CreateIntensityAttr(450.0)
    hdri = registry.find_hdri(lit.hdri_asset, rng=rng)
    if hdri is not None:
        dome.CreateTextureFileAttr(Sdf.AssetPath(hdri.usd_path))
        dome.CreateTextureFormatAttr("latlong")

    # 2. Directional sun / window backlight DistantLight
    sun = UsdLux.DistantLight.Define(stage, "/World/Disturbances/Lights/BacklightSun")
    sun.CreateIntensityAttr(float(lit.sun_intensity))
    sun.CreateAngleAttr(1.2)
    sun_xf = UsdGeom.Xformable(sun)
    # Aim directional ray downward by elevation and around Z by azimuth
    sun_xf.AddRotateZOp().Set(float(lit.sun_azimuth_deg))
    sun_xf.AddRotateYOp().Set(float(90.0 - lit.sun_elevation_deg))

    # 3. Indoor ceiling area lights per room (polygon-safe placement inside largest cell)
    from sillage.specs.structure import contains, rectangles
    from .geometry import outline, spans

    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    for room in spec.structure.rooms:
        (x0, y0), (x1, y1) = room.bounds_xy
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        lw, lh = min(2.6, (x1 - x0) * 0.55), min(2.0, (y1 - y0) * 0.55)
        poly = outline(room)
        if room.polygon is not None and not contains(poly, cx, cy):
            parts = rectangles(room.polygon)
            if parts:
                best = max(
                    parts, key=lambda r: (r[1][0] - r[0][0]) * (r[1][1] - r[0][1])
                )
                (bx0, by0), (bx1, by1) = best
                cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                lw = min(2.6, (bx1 - bx0) * 0.55)
                lh = min(2.0, (by1 - by0) * 0.55)
        rl = UsdLux.RectLight.Define(
            stage, f"/World/Disturbances/Lights/RoomLight_{room.room_id}"
        )
        rl.CreateWidthAttr(lw)
        rl.CreateHeightAttr(lh)
        style = room.attributes.get("lighting", {})
        light_factor = max(0.0, float(room.attributes.get("l2_light_factor", 1.0)))
        base_ceil = float(style.get("ceiling", 12000.0))
        rl.CreateIntensityAttr(base_ceil * light_factor)
        rl.GetPrim().SetCustomDataByKey("base_intensity", base_ceil)
        rl.GetPrim().SetCustomDataByKey("initial_light_factor", light_factor)
        if style:
            rl.CreateEnableColorTemperatureAttr(True)
            rl.CreateColorTemperatureAttr(float(style["kelvin"]))
        rl.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
        UsdGeom.Xformable(rl).AddTranslateOp().Set(
            Gf.Vec3d(cx, cy, room.elevation_z + room.ceiling_height - 0.12)
        )

        if "auto_resolve" in spec.meta.tags or max(x1 - x0, y1 - y0) > 5.8:
            import math

            nx, ny = max(1, math.ceil((x1 - x0) / 5.5)), max(1, math.ceil((y1 - y0) / 5.5))
            if nx * ny > 1:
                placed_panels = 0
                panel_base = max(9500.0, float(style.get("ceiling", 10500.0)) * 1.25) if style else 11500.0
                for i in range(nx):
                    for j in range(ny):
                        px = x0 + (i + 0.5) * (x1 - x0) / nx
                        py = y0 + (j + 0.5) * (y1 - y0) / ny
                        if room.polygon is not None and not contains(poly, px, py):
                            continue
                        panel = UsdLux.RectLight.Define(
                            stage, str(rl.GetPath()) + f"_panel_{i}_{j}"
                        )
                        panel.CreateWidthAttr(1.55)
                        panel.CreateHeightAttr(0.8)
                        panel.CreateIntensityAttr(panel_base * light_factor)
                        panel.GetPrim().SetCustomDataByKey("base_intensity", panel_base)
                        panel.GetPrim().SetCustomDataByKey("initial_light_factor", light_factor)
                        if style and "kelvin" in style:
                            panel.CreateEnableColorTemperatureAttr(True)
                            panel.CreateColorTemperatureAttr(float(style["kelvin"]))
                        panel.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
                        UsdGeom.Xformable(panel).AddTranslateOp().Set(
                            Gf.Vec3d(
                                px,
                                py,
                                room.elevation_z + room.ceiling_height - 0.12,
                            )
                        )
                        placed_panels += 1
                if placed_panels:
                    rl.CreateIntensityAttr(0.0)
                    rl.GetPrim().SetCustomDataByKey("base_intensity", 0.0)
    for prop in spec.props:
        if prop.category != "task_light" or not prop.pose_xyz_yaw:
            continue
        x, y, z, yaw = prop.pose_xyz_yaw
        light = UsdLux.RectLight.Define(
            stage, "/World/Disturbances/Lights/Local_" + prop.prop_id
        )
        light.CreateIntensityAttr(
            float(rooms_by_id[prop.room_id].attributes["lighting"]["task"])
        )
        light.CreateWidthAttr(0.78)
        light.CreateHeightAttr(0.055)
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(4050.0)
        xform = UsdGeom.Xformable(light)
        xform.AddTranslateOp().Set(Gf.Vec3d(x, y, z - 0.01))
        xform.AddRotateZOp().Set(yaw * 57.295779513)
    # 4. Geometric occlusions (e.g., hanging doorway curtains aligned to nearest opening wall)
    curtain_mat = _define_pbr_material(
        stage,
        "/World/Disturbances/Occlusions/CurtainMat",
        color_rgb=(0.76, 0.72, 0.65),
        roughness=0.92,
        opacity=1.0,
    )
    for occ in spec.disturbances.occlusions:
        if occ.kind == "hanging_curtain":
            import math

            ax, ay, az = occ.anchor_xyz
            drop_h = max(0.35, min(1.5, 2.0 * occ.coverage_ratio))
            curtain_w = 1.05
            is_horiz_wall = False
            if spec.structure.openings:
                nearest_op = min(
                    spec.structure.openings,
                    key=lambda o: math.hypot(o.center_xy[0] - ax, o.center_xy[1] - ay),
                )
                if (
                    math.hypot(
                        nearest_op.center_xy[0] - ax, nearest_op.center_xy[1] - ay
                    )
                    < 1.2
                ):
                    curtain_w = max(0.75, min(1.6, nearest_op.width_m * 0.92))
                    r0 = next(
                        (
                            rooms_by_id[k]
                            for k in nearest_op.connects
                            if k in rooms_by_id
                        ),
                        None,
                    )
                    if r0 is not None:
                        is_horiz_wall = any(
                            k == 0
                            and abs(nearest_op.center_xy[1] - f) < 0.01
                            and a <= nearest_op.center_xy[0] <= b
                            for k, f, a, b in spans(r0)
                        )
            size_xyz = (
                (curtain_w, 0.03, drop_h)
                if is_horiz_wall
                else (0.03, curtain_w, drop_h)
            )
            _create_box_mesh(
                stage,
                f"/World/Disturbances/Occlusions/{occ.occlusion_id}",
                center=(ax, ay, az - drop_h / 2.0),
                size=size_xyz,
                visual_mat=curtain_mat,
                collider=False,  # Soft hanging strip: visual occlusion without hard wall block
            )

    # 5. Smoke / dust zone spatial metadata (guide-only so RTX Real-Time does not render a glass cube;
    # runtime Beer-Lambert RGB + depth haze is applied by SmokeDustDisturbance).
    for szone in spec.disturbances.smoke_dust:
        prim_path = f"/World/Disturbances/SmokeZones/{szone.zone_id}"
        mesh = _create_box_mesh(
            stage,
            prim_path,
            center=szone.center_xyz,
            size=szone.scale_xyz,
            visual_mat=None,
            collider=False,
        )
        mesh.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
        p = mesh.GetPrim()
        p.SetCustomDataByKey("vdb_asset", szone.vdb_asset)
        p.SetCustomDataByKey("density", float(szone.density))
        p.SetCustomDataByKey("depth_beta", float(szone.depth_beta))

    stage.GetRootLayer().Save()
