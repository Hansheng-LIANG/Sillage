from __future__ import annotations

import math
import random
from pathlib import Path

from pxr import Gf, Sdf, UsdGeom, UsdLux

from sillage.assets.registry import AssetRegistry
from sillage.specs.world_spec import (
    WorldSpec,
)

from .primitives import (
    _create_box_mesh,
    _create_extruded_polygon_mesh,
    _define_emissive_material,
    _define_pbr_material,
    _new_stage,
)


def _build_disturbance_env_layer(
    spec: WorldSpec,
    registry: AssetRegistry,
    out_path: Path,
    rng: random.Random,
    *,
    emit_sky_lights: bool = True,
) -> None:
    stage = _new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/World/Disturbances")
    UsdGeom.Xform.Define(stage, "/World/Disturbances/Lights")
    UsdGeom.Xform.Define(stage, "/World/Disturbances/Occlusions")
    UsdGeom.Xform.Define(stage, "/World/Disturbances/SmokeZones")

    if emit_sky_lights:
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

    # 3. Indoor ceiling area lights per room (polygon-safe placement inside largest cell or interior point)
    from sillage.specs.structure import (
        contains,
        is_axis_aligned,
        polygon_interior_point,
        rectangles,
    )
    from .geometry import opening_wall_yaw, outline

    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    for room in spec.structure.rooms:
        (x0, y0), (x1, y1) = room.bounds_xy
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        lw, lh = min(2.6, (x1 - x0) * 0.55), min(2.0, (y1 - y0) * 0.55)
        poly = outline(room)
        if room.polygon is not None and not contains(poly, cx, cy):
            if is_axis_aligned(poly):
                parts = list(rectangles(room.polygon))
                if parts:
                    best = max(
                        parts, key=lambda r: (r[1][0] - r[0][0]) * (r[1][1] - r[0][1])
                    )
                    (bx0, by0), (bx1, by1) = best
                    cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                    lw = min(2.6, (bx1 - bx0) * 0.55)
                    lh = min(2.0, (by1 - by0) * 0.55)
            else:
                cx, cy = polygon_interior_point(poly)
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
            float(rooms_by_id[prop.room_id].attributes.get("lighting", {}).get("task", 2400.0))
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
            ax, ay, az = occ.anchor_xyz
            drop_h = max(0.35, min(1.5, 2.0 * occ.coverage_ratio))
            curtain_w = 1.05
            curtain_yaw = 0.0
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
                        curtain_yaw = opening_wall_yaw(r0, nearest_op.center_xy)
            _create_box_mesh(
                stage,
                f"/World/Disturbances/Occlusions/{occ.occlusion_id}",
                center=(ax, ay, az - drop_h / 2.0),
                size=(curtain_w, 0.03, drop_h),
                yaw_rad=curtain_yaw,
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

    # 6. M11 Multi-disaster visual layers: translucent/specular flood water surfaces,
    #    receding wet-stain decals, fire char/soot decals, fire glow lights & emergency exit lights.
    flood_fields = [f for f in spec.disturbances.spatial_fields if f.channel == "flood_water"]
    if flood_fields:
        UsdGeom.Xform.Define(stage, "/World/Disturbances/WaterSurfaces")
        water_mat = _define_pbr_material(
            stage,
            "/World/Disturbances/WaterSurfaces/FloodWaterMat",
            color_rgb=(0.14, 0.25, 0.30),
            roughness=0.04,
            metallic=0.12,
            opacity=0.62,
        )
        wet_mat = _define_pbr_material(
            stage,
            "/World/Disturbances/WaterSurfaces/WetStainMat",
            color_rgb=(0.16, 0.18, 0.20),
            roughness=0.16,
            metallic=0.04,
            opacity=0.72,
        )
        from sillage.worldgen.compiler.geometry import outline as _room_outline
        from sillage.worldgen.damage.operators.flood_water import decompose_room_floor_rects
        from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

        rooms_by_id_env = {r.room_id: r for r in spec.structure.rooms}
        for wf in flood_fields:
            depth_m = float(wf.params.get("water_depth_m", 0.0))
            if depth_m <= 0.004:
                continue
            (x0, y0, z0), (x1, y1, _z1) = wf.bounds_xyz
            rm_env = rooms_by_id_env.get(str(wf.host_unit_id))
            base_elev = float(rm_env.elevation_z) if rm_env is not None else float(z0)
            raw_surf = wf.params.get("water_surface_z_m")
            surf_z = float(raw_surf) if raw_surf is not None else (base_elev + depth_m)
            custom_poly = getattr(wf, "polygon_xy", None) or (
                wf.params.get("polygon_xy") if (wf.params.get("freeform_puddle") or rm_env is None) else None
            )
            if custom_poly and len(custom_poly) >= 3:
                from sillage.specs.structure import polygons_overlap, rect_to_polygon

                poly_pts_f = [(float(p[0]), float(p[1])) for p in custom_poly]
                # Subtract union of explicit cutouts AND all overlapping room cutouts on this floor (F04)
                puddle_holes: list[list[tuple[float, float]]] = []
                for c_raw in wf.params.get("floor_cutouts") or ():
                    puddle_holes.append(
                        rect_to_polygon(((float(c_raw[0][0]), float(c_raw[0][1])), (float(c_raw[1][0]), float(c_raw[1][1]))))
                    )
                for r_fl in spec.structure.rooms:
                    if r_fl.floor_index != wf.floor_index:
                        continue
                    if polygons_overlap(poly_pts_f, _room_outline(r_fl), eps=1e-4):
                        for c_r in room_floor_cutouts(spec, r_fl):
                            puddle_holes.append(rect_to_polygon(c_r))
                sheet = _create_extruded_polygon_mesh(
                    stage,
                    f"/World/Disturbances/WaterSurfaces/{wf.field_id}",
                    poly_xy=poly_pts_f,
                    holes_xy=puddle_holes or None,
                    z_bottom=surf_z - 0.008,
                    z_top=surf_z,
                    visual_mat=water_mat,
                    collider=False,
                )
                sp = sheet.GetPrim()
                sp.SetCustomDataByKey("water_depth_m", round(depth_m, 4))
                sp.SetCustomDataByKey("water_surface_z_m", round(surf_z, 4))
                sp.SetCustomDataByKey("floor_index", int(wf.floor_index))
                sp.SetCustomDataByKey("room_id", str(wf.host_unit_id))
                sp.SetCustomDataByKey("freeform_puddle", True)
                continue

            rm_poly_env = _room_outline(rm_env) if rm_env is not None else [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            if rm_env is not None and not is_axis_aligned(rm_poly_env):
                cuts_env = [
                    [(c[0][0], c[0][1]), (c[1][0], c[0][1]), (c[1][0], c[1][1]), (c[0][0], c[1][1])]
                    for c in room_floor_cutouts(spec, rm_env)
                ]
                sheet = _create_extruded_polygon_mesh(
                    stage,
                    f"/World/Disturbances/WaterSurfaces/{wf.field_id}",
                    poly_xy=rm_poly_env,
                    holes_xy=cuts_env or None,
                    z_bottom=surf_z - 0.008,
                    z_top=surf_z,
                    visual_mat=water_mat,
                    collider=False,
                )
                sp = sheet.GetPrim()
                sp.SetCustomDataByKey("water_depth_m", round(depth_m, 4))
                sp.SetCustomDataByKey("water_surface_z_m", round(surf_z, 4))
                sp.SetCustomDataByKey("floor_index", int(wf.floor_index))
                sp.SetCustomDataByKey("room_id", str(wf.host_unit_id))
            else:
                sub_rects = decompose_room_floor_rects(spec, rm_env) if rm_env is not None else [((x0, y0), (x1, y1))]
                if not sub_rects:
                    sub_rects = [((x0, y0), (x1, y1))]
                for r_idx, ((rx0, ry0), (rx1, ry1)) in enumerate(sub_rects):
                    rsx = max(0.06, (rx1 - rx0) - 0.04)
                    rsy = max(0.06, (ry1 - ry0) - 0.04)
                    rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
                    prim_name = wf.field_id if len(sub_rects) == 1 else f"{wf.field_id}_part_{r_idx}"
                    sheet = _create_box_mesh(
                        stage,
                        f"/World/Disturbances/WaterSurfaces/{prim_name}",
                        center=(rcx, rcy, surf_z - 0.004),
                        size=(rsx, rsy, 0.008),
                        visual_mat=water_mat,
                        collider=False,
                    )
                    sp = sheet.GetPrim()
                    sp.SetCustomDataByKey("water_depth_m", round(depth_m, 4))
                    sp.SetCustomDataByKey("water_surface_z_m", round(surf_z, 4))
                    sp.SetCustomDataByKey("floor_index", int(wf.floor_index))
                    sp.SetCustomDataByKey("room_id", str(wf.host_unit_id))
            # Receding wet-stain rim strictly along actual room polygon edges (horizontal, vertical, or oblique)
            stain_h = max(depth_m + 0.08, float(wf.params.get("wet_stain_height_m", depth_m + 0.12)))
            n_pe = len(rm_poly_env)
            for e_idx in range(n_pe):
                ax, ay = rm_poly_env[e_idx]
                bx, by = rm_poly_env[(e_idx + 1) % n_pe]
                elen = math.hypot(bx - ax, by - ay)
                if elen < 0.15:
                    continue
                mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
                edge_yaw = math.atan2(by - ay, bx - ax)
                _create_box_mesh(
                    stage,
                    f"/World/Disturbances/WaterSurfaces/{wf.field_id}_wet_e{e_idx}",
                    center=(mx, my, z0 + stain_h * 0.5),
                    size=(max(0.10, elen - 0.08), 0.014, stain_h),
                    yaw_rad=edge_yaw,
                    visual_mat=wet_mat,
                    collider=False,
                )

    char_fields = [f for f in spec.disturbances.spatial_fields if f.channel == "char_decal"]
    fire_fields = [f for f in spec.disturbances.spatial_fields if f.channel == "fire_glow"]
    emerg_fields = [f for f in spec.disturbances.spatial_fields if f.channel == "emergency_light"]
    if char_fields or fire_fields or emerg_fields:
        UsdGeom.Xform.Define(stage, "/World/Disturbances/FireAndChar")
    if char_fields:
        soot_mat = _define_pbr_material(
            stage,
            "/World/Disturbances/FireAndChar/CharSootMat",
            color_rgb=(0.04, 0.036, 0.032),
            roughness=0.95,
            metallic=0.0,
            opacity=0.88,
        )
        for cf in char_fields:
            (x0, y0, z0), (x1, y1, z1) = cf.bounds_xyz
            _create_box_mesh(
                stage,
                f"/World/Disturbances/FireAndChar/{cf.field_id}",
                center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)),
                size=(max(0.05, x1 - x0), max(0.05, y1 - y0), max(0.008, z1 - z0)),
                visual_mat=soot_mat,
                collider=False,
            )
    if fire_fields:
        ember_mat = _define_emissive_material(
            stage, "/World/Disturbances/FireAndChar/FireEmberMat", (5.5, 1.45, 0.20)
        )
        for ff in fire_fields:
            (x0, y0, z0), (x1, y1, z1) = ff.bounds_xyz
            cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
            sl = UsdLux.SphereLight.Define(stage, f"/World/Disturbances/Lights/FireGlow_{ff.field_id}")
            sl.CreateRadiusAttr(0.32)
            sl.CreateIntensityAttr(float(ff.params.get("intensity", 18000.0)))
            sl.CreateColorAttr(Gf.Vec3f(1.0, 0.34, 0.08))
            UsdGeom.Xformable(sl).AddTranslateOp().Set(Gf.Vec3d(cx, cy, max(z0 + 0.35, cz)))
            _create_box_mesh(
                stage,
                f"/World/Disturbances/FireAndChar/{ff.field_id}_ember",
                center=(cx, cy, z0 + 0.04),
                size=(min(1.1, max(0.35, (x1 - x0) * 0.45)), min(1.1, max(0.35, (y1 - y0) * 0.45)), 0.07),
                visual_mat=ember_mat,
                collider=False,
            )
    if emerg_fields:
        for ef in emerg_fields:
            (x0, y0, z0), (x1, y1, z1) = ef.bounds_xyz
            cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), max(z1 - 0.18, z0 + 2.2)
            color_kind = str(ef.params.get("color", "red"))
            rgb_col = Gf.Vec3f(0.18, 0.95, 0.35) if color_kind == "green" else Gf.Vec3f(1.0, 0.16, 0.12)
            sl = UsdLux.SphereLight.Define(stage, f"/World/Disturbances/Lights/Emergency_{ef.field_id}")
            sl.CreateRadiusAttr(0.14)
            sl.CreateIntensityAttr(float(ef.params.get("intensity", 3800.0)))
            sl.CreateColorAttr(rgb_col)
            UsdGeom.Xformable(sl).AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))

    stage.GetRootLayer().Save()
