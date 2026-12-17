from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pxr import Sdf, UsdGeom, UsdShade

from sillage.assets.registry import AssetRegistry
from sillage.specs.manifest import (
    RoomTopologyNode,
)
from sillage.specs.structure import is_axis_aligned, polygon_interior_point, rectangles
from sillage.specs.world_spec import (
    WorldSpec,
)

from .geometry import opening_wall_yaw, oriented_wall_segments, outline
from .joints import hinge
from .primitives import (
    FLOOR_THICKNESS,
    WALL_THICKNESS,
    _create_box_mesh,
    _create_extruded_polygon_mesh,
    _define_emissive_material,
    _define_pbr_material,
    _define_physics_material,
    _emit_slab_with_cutouts,
    _new_stage,
)


def _build_architecture_layer(
    spec: WorldSpec,
    registry: AssetRegistry,
    out_path: Path,
    *,
    extra_rooms_by_id: dict[str, Any] | None = None,
    extra_transitions: list[Any] | None = None,
    skip_elevators: bool = False,
) -> tuple[
    list[RoomTopologyNode], tuple[float, float, float], tuple[float, float, float]
]:
    stage = _new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/World/Architecture")
    UsdGeom.Xform.Define(stage, "/World/Materials")

    floor_phys_mat = _define_physics_material(
        stage,
        "/World/Materials/FloorHighFrictionPhys",
        static_friction=spec.structure.default_floor_friction_static,
        dynamic_friction=spec.structure.default_floor_friction_dynamic,
        restitution=0.0,
    )
    wall_phys_mat = _define_physics_material(
        stage,
        "/World/Materials/WallPhys",
        static_friction=0.8,
        dynamic_friction=0.7,
        restitution=0.0,
    )
    door_mat = _define_pbr_material(
        stage, "/World/Materials/DoorWood", (0.46, 0.30, 0.18), roughness=0.55
    )
    door_clinical_mat = _define_pbr_material(
        stage, "/World/Materials/DoorClinicalWhite", (0.90, 0.92, 0.94), roughness=0.36
    )
    door_office_frame_mat = _define_pbr_material(
        stage, "/World/Materials/DoorOfficeFrame", (0.18, 0.20, 0.23), roughness=0.30, metallic=0.72
    )
    door_office_glass_mat = _define_pbr_material(
        stage, "/World/Materials/DoorOfficeGlass", (0.76, 0.86, 0.92), roughness=0.08, metallic=0.05, opacity=0.34
    )
    door_oak_mat = _define_pbr_material(
        stage, "/World/Materials/DoorOak", (0.58, 0.41, 0.25), roughness=0.52
    )
    door_industrial_mat = _define_pbr_material(
        stage, "/World/Materials/DoorIndustrialSteel", (0.36, 0.40, 0.44), roughness=0.40, metallic=0.78
    )
    door_walnut_mat = _define_pbr_material(
        stage, "/World/Materials/DoorHotelWalnut", (0.28, 0.17, 0.11), roughness=0.42
    )
    door_mall_glass_mat = _define_pbr_material(
        stage, "/World/Materials/DoorMallGlass", (0.82, 0.91, 0.96), roughness=0.06, metallic=0.08, opacity=0.26
    )
    brass_mat = _define_pbr_material(
        stage, "/World/Materials/BrassAccent", (0.78, 0.62, 0.28), roughness=0.26, metallic=0.88
    )
    hazard_yellow_mat = _define_pbr_material(
        stage, "/World/Materials/HazardYellow", (0.90, 0.72, 0.10), roughness=0.45
    )
    fire_red_mat = _define_pbr_material(
        stage, "/World/Materials/FireCabinetRed", (0.78, 0.12, 0.10), roughness=0.35, metallic=0.25
    )
    elec_panel_mat = _define_pbr_material(
        stage, "/World/Materials/ElecPanelGrey", (0.48, 0.51, 0.54), roughness=0.38, metallic=0.65
    )
    pilaster_mat = _define_pbr_material(
        stage, "/World/Materials/WallPilaster", (0.76, 0.77, 0.78), roughness=0.55
    )
    placard_mat = _define_pbr_material(
        stage, "/World/Materials/RoomPlacard", (0.16, 0.34, 0.48), roughness=0.35, metallic=0.20
    )
    exit_sign_mat = _define_emissive_material(
        stage, "/World/Materials/ExitSignGreen", (0.14, 0.94, 0.36)
    )
    theme_key = str(spec.meta.theme or "").lower()
    if "hospital" in theme_key or "clinic" in theme_key:
        theme_door_style = "hospital"
        active_door_mat = door_clinical_mat
        active_handle_mat = None  # uses handle_mat
    elif "office" in theme_key or "lab" in theme_key:
        theme_door_style = "office"
        active_door_mat = door_office_glass_mat
        active_handle_mat = None
    elif "warehouse" in theme_key or "factory" in theme_key:
        theme_door_style = "industrial"
        active_door_mat = door_industrial_mat
        active_handle_mat = None
    elif "retail" in theme_key or "mall" in theme_key:
        theme_door_style = "mall"
        active_door_mat = door_mall_glass_mat
        active_handle_mat = None
    elif "hotel" in theme_key:
        theme_door_style = "hotel"
        active_door_mat = door_walnut_mat
        active_handle_mat = brass_mat
    elif "dorm" in theme_key or "apt" in theme_key or "residen" in theme_key:
        theme_door_style = "dorm"
        active_door_mat = door_oak_mat
        active_handle_mat = None
    else:
        theme_door_style = "wood"
        active_door_mat = door_mat
        active_handle_mat = None
    trim_mat = _define_pbr_material(
        stage,
        "/World/Materials/WindowTrim",
        (0.20, 0.22, 0.25),
        roughness=0.35,
        metallic=0.6,
    )
    rail_mat = _define_pbr_material(
        stage,
        "/World/Materials/GuardrailMetal",
        (0.52, 0.55, 0.58),
        roughness=0.30,
        metallic=0.8,
    )
    baseboard_mat = _define_pbr_material(
        stage,
        "/World/Materials/BaseboardTrim",
        (0.26, 0.24, 0.22),
        roughness=0.48,
        metallic=0.05,
    )
    handle_mat = _define_pbr_material(
        stage,
        "/World/Materials/DoorHandleMetal",
        (0.75, 0.76, 0.78),
        roughness=0.22,
        metallic=0.92,
    )
    led_mat = _define_emissive_material(
        stage, "/World/Materials/CeilingLED", (1.0, 0.98, 0.93)
    )
    stair_mat = _define_pbr_material(
        stage,
        "/World/Materials/StairConcrete",
        (0.55, 0.56, 0.58),
        roughness=0.75,
        pbr_entry=registry.find_pbr("concrete"),
        uv_scale=(1.0, 1.0),
    )
    glass_rail_mat = _define_pbr_material(
        stage,
        "/World/Materials/AtriumGlass",
        (0.76, 0.86, 0.92),
        roughness=0.08,
        metallic=0.10,
    )
    glass_shader = stage.GetPrimAtPath("/World/Materials/AtriumGlass/PreviewSurface")
    if glass_shader.IsValid():
        glass_shader.CreateAttribute("inputs:opacity", Sdf.ValueTypeNames.Float).Set(0.32)
    window_glass_mat = _define_pbr_material(
        stage,
        "/World/Materials/WindowGlass",
        (0.82, 0.90, 0.96),
        roughness=0.05,
        metallic=0.05,
        opacity=0.16,
    )
    elevator_steel_mat = _define_pbr_material(
        stage,
        "/World/Materials/ElevatorSteel",
        (0.66, 0.68, 0.72),
        roughness=0.26,
        metallic=0.85,
    )
    elevator_cabin_mat = _define_pbr_material(
        stage,
        "/World/Materials/ElevatorCabin",
        (0.82, 0.80, 0.76),
        roughness=0.45,
        metallic=0.15,
    )
    breach_concrete_mat = _define_pbr_material(
        stage,
        "/World/Materials/BreachConcrete",
        (0.42, 0.41, 0.40),
        roughness=0.92,
        pbr_entry=registry.find_pbr("concrete"),
        uv_scale=(1.0, 1.0),
    )
    rebar_mat = _define_pbr_material(
        stage,
        "/World/Materials/ExposedRebar",
        (0.38, 0.21, 0.14),
        roughness=0.72,
        metallic=0.78,
        pbr_entry=registry.find_pbr("polyhaven/rusty_metal_02"),
        uv_scale=(1.0, 1.0),
    )

    def _norm_cutout_entry(entry) -> dict:
        if isinstance(entry, dict):
            b = entry["bounds_xy"]
            return {
                "bounds_xy": ((float(b[0][0]), float(b[0][1])), (float(b[1][0]), float(b[1][1]))),
                "kind": str(entry.get("kind", "generic")),
                "guardrail": bool(entry.get("guardrail", entry.get("kind") == "atrium_void")),
                "fracture_style": entry.get("fracture_style"),
            }
        return {
            "bounds_xy": ((float(entry[0][0]), float(entry[0][1])), (float(entry[1][0]), float(entry[1][1]))),
            "kind": "generic",
            "guardrail": False,
            "fracture_style": None,
        }

    # Pre-index floor/ceiling cutouts by room_id (stairs, atria, cross-floor breaches, elevators)
    ceil_cutouts: dict[str, list[dict]] = {}
    floor_cutouts: dict[str, list[dict]] = {}
    for tr in spec.structure.elevation_transitions:
        if tr.floor_cutout_xy is not None:
            ceil_cutouts.setdefault(tr.from_room, []).append(
                {"bounds_xy": tr.floor_cutout_xy, "kind": "stairwell", "guardrail": False}
            )
            floor_cutouts.setdefault(tr.to_room, []).append(
                {"bounds_xy": tr.floor_cutout_xy, "kind": "stairwell", "guardrail": False}
            )
    for room in spec.structure.rooms:
        for raw_c in room.attributes.get("floor_cutouts", []):
            floor_cutouts.setdefault(room.room_id, []).append(_norm_cutout_entry(raw_c))
        for raw_c in room.attributes.get("ceiling_cutouts", []):
            ceil_cutouts.setdefault(room.room_id, []).append(_norm_cutout_entry(raw_c))
        # Backward compatibility for legacy specs that used singular `floor_cutout_xy` / `ceiling_cutout_xy`
        if room.attributes.get("floor_cutout_xy") and room.room_type != "stairwell":
            legacy_kind = "atrium_void" if room.attributes.get("role") == "atrium_well" else "generic"
            floor_cutouts.setdefault(room.room_id, []).append(
                _norm_cutout_entry(
                    {
                        "bounds_xy": room.attributes["floor_cutout_xy"],
                        "kind": legacy_kind,
                        "guardrail": legacy_kind == "atrium_void",
                    }
                )
            )
        if room.attributes.get("ceiling_cutout_xy") and room.room_type != "stairwell":
            legacy_kind = "atrium_void" if room.attributes.get("role") == "atrium_well" else "generic"
            ceil_cutouts.setdefault(room.room_id, []).append(
                _norm_cutout_entry(
                    {
                        "bounds_xy": room.attributes["ceiling_cutout_xy"],
                        "kind": legacy_kind,
                        "guardrail": False,
                    }
                )
            )
        dmg = room.attributes.get("damage", {})
        if dmg.get("ceiling_hole"):
            ceil_cutouts.setdefault(room.room_id, []).append(
                {"bounds_xy": dmg["ceiling_hole"], "kind": "breach_hole", "guardrail": False}
            )
        if dmg.get("floor_hole"):
            floor_cutouts.setdefault(room.room_id, []).append(
                {"bounds_xy": dmg["floor_hole"], "kind": "breach_hole", "guardrail": False}
            )

    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")

    for r_idx, room in enumerate(spec.structure.rooms):
        (x0, y0), (x1, y1) = room.bounds_xy
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        sx, sy = x1 - x0, y1 - y0
        z_floor = room.elevation_z
        z_ceil = z_floor + room.ceiling_height

        min_x, max_x = min(min_x, x0), max(max_x, x1)
        min_y, max_y = min(min_y, y0), max(max_y, y1)
        min_z, max_z = min(min_z, z_floor - FLOOR_THICKNESS), max(max_z, z_ceil + 0.1)

        room_prim_root = f"/World/Architecture/Room_{room.room_id}"
        UsdGeom.Xform.Define(stage, room_prim_root)
        stage.GetPrimAtPath(room_prim_root).SetCustomDataByKey(
            "floor_index", int(room.floor_index)
        )

        f_mat = _define_pbr_material(
            stage,
            f"/World/Materials/Floor_{room.room_id}",
            color_rgb=(0.62, 0.56, 0.48)
            if "wood" in room.floor_material
            else (0.68, 0.68, 0.67),
            roughness=0.55,
            pbr_entry=registry.find_pbr(room.floor_material),
        )
        _define_pbr_material(
            stage,
            f"/World/Materials/Wall_{room.room_id}",
            color_rgb=(0.86, 0.84, 0.80),
            roughness=0.80,
            pbr_entry=registry.find_pbr(room.wall_material),
        )
        c_mat = _define_pbr_material(
            stage,
            f"/World/Materials/Ceil_{room.room_id}",
            color_rgb=(0.92, 0.92, 0.90),
            roughness=0.88,
        )

        room_f_cuts = floor_cutouts.get(room.room_id, [])
        room_c_cuts = ceil_cutouts.get(room.room_id, [])
        f_cut_rects = [c["bounds_xy"] for c in room_f_cuts]
        c_cut_rects = [c["bounds_xy"] for c in room_c_cuts]

        room_poly_raw = outline(room)
        if room.polygon and not is_axis_aligned(room_poly_raw):
            f_holes = [
                [(c[0][0], c[0][1]), (c[1][0], c[0][1]), (c[1][0], c[1][1]), (c[0][0], c[1][1])]
                for c in f_cut_rects
            ]
            c_holes = [
                [(c[0][0], c[0][1]), (c[1][0], c[0][1]), (c[1][0], c[1][1]), (c[0][0], c[1][1])]
                for c in c_cut_rects
            ]
            _create_extruded_polygon_mesh(
                stage,
                f"{room_prim_root}/Floor",
                poly_xy=room_poly_raw,
                holes_xy=f_holes or None,
                z_bottom=z_floor - FLOOR_THICKNESS,
                z_top=z_floor,
                visual_mat=f_mat,
                phys_mat=floor_phys_mat,
                collider=True,
                uv_tile_m=2.0,
            )
            _create_extruded_polygon_mesh(
                stage,
                f"{room_prim_root}/Ceiling",
                poly_xy=room_poly_raw,
                holes_xy=c_holes or None,
                z_bottom=z_ceil,
                z_top=z_ceil + 0.10,
                visual_mat=c_mat,
                phys_mat=None,
                collider=False,
                uv_tile_m=2.0,
            )
            parts = []
        else:
            parts = list(rectangles(room.polygon)) if room.polygon else [room.bounds_xy]
            if room.polygon:
                for base in ("Floor", "Ceiling"):
                    UsdGeom.Xform.Define(stage, f"{room_prim_root}/{base}")
            for part, bounds in enumerate(parts):
                suffix = f"/Part_{part}" if room.polygon else ""
                # Floor slab (top surface strictly at z_floor; cleanly split around arbitrary cutouts)
                _emit_slab_with_cutouts(
                    stage,
                    f"{room_prim_root}/Floor{suffix}",
                    bounds_xy=bounds,
                    z_center=z_floor - FLOOR_THICKNESS / 2.0,
                    thickness=FLOOR_THICKNESS,
                    cutouts_xy=f_cut_rects,
                    visual_mat=f_mat,
                    phys_mat=floor_phys_mat,
                    collider=True,
                    uv_tile_m=2.0,
                )
                # Ceiling slab (visual only so overhead cameras can optionally hide it cleanly)
                _emit_slab_with_cutouts(
                    stage,
                    f"{room_prim_root}/Ceiling{suffix}",
                    bounds_xy=bounds,
                    z_center=z_ceil + 0.05,
                    thickness=0.10,
                    cutouts_xy=c_cut_rects,
                    visual_mat=c_mat,
                    phys_mat=None,
                    collider=False,
                )

        # Emit atrium guardrails or rough concrete breach rims around room floor cutouts
        for c_idx, c_info in enumerate(room_f_cuts):
            (qx0, qy0), (qx1, qy1) = c_info["bounds_xy"]
            qw, qd = qx1 - qx0, qy1 - qy0
            if qw < 0.25 or qd < 0.25:
                continue
            if c_info.get("guardrail"):
                g_root = f"{room_prim_root}/AtriumGuardrail_{c_idx}"
                UsdGeom.Xform.Define(stage, g_root)
                rh = 1.10
                rt = 0.05
                sides = [
                    ("South", (0.5 * (qx0 + qx1), qy0 - rt * 0.5), (qw + rt * 2, rt), qy0 > y0 + 0.12),
                    ("North", (0.5 * (qx0 + qx1), qy1 + rt * 0.5), (qw + rt * 2, rt), qy1 < y1 - 0.12),
                    ("West", (qx0 - rt * 0.5, 0.5 * (qy0 + qy1)), (rt, qd), qx0 > x0 + 0.12),
                    ("East", (qx1 + rt * 0.5, 0.5 * (qy0 + qy1)), (rt, qd), qx1 < x1 - 0.12),
                ]
                for stag, (gx, gy), (gsx, gsy), emit_side in sides:
                    if not emit_side:
                        continue
                    # Top handrail (solid collider)
                    _create_box_mesh(
                        stage,
                        f"{g_root}/Handrail_{stag}",
                        center=(gx, gy, z_floor + rh - 0.03),
                        size=(gsx, gsy, 0.06),
                        visual_mat=rail_mat,
                        collider=True,
                    )
                    # Bottom curb
                    _create_box_mesh(
                        stage,
                        f"{g_root}/Curb_{stag}",
                        center=(gx, gy, z_floor + 0.05),
                        size=(gsx, gsy, 0.10),
                        visual_mat=rail_mat,
                        collider=True,
                    )
                    # Glass infill panel (visual + collider barrier)
                    _create_box_mesh(
                        stage,
                        f"{g_root}/Glass_{stag}",
                        center=(gx, gy, z_floor + 0.56),
                        size=(max(gsx - 0.02, 0.02), max(gsy - 0.02, 0.02), rh - 0.18),
                        visual_mat=glass_rail_mat,
                        collider=True,
                    )
                for pidx, (px, py) in enumerate(
                    ((qx0, qy0), (qx1, qy0), (qx0, qy1), (qx1, qy1))
                ):
                    _create_box_mesh(
                        stage,
                        f"{g_root}/Post_{pidx}",
                        center=(px, py, z_floor + rh * 0.5),
                        size=(0.07, 0.07, rh),
                        visual_mat=rail_mat,
                        collider=False,
                    )
            elif c_info.get("kind") in ("breach_hole", "voronoi_breach"):
                b_root = f"{room_prim_root}/BreachRim_{c_idx}"
                UsdGeom.Xform.Define(stage, b_root)
                rim_blocks = [
                    ("S", 0.5 * (qx0 + qx1), qy0 - 0.06, qw + 0.12, 0.12),
                    ("N", 0.5 * (qx0 + qx1), qy1 + 0.06, qw + 0.12, 0.12),
                    ("W", qx0 - 0.06, 0.5 * (qy0 + qy1), 0.12, qd),
                    ("E", qx1 + 0.06, 0.5 * (qy0 + qy1), 0.12, qd),
                ]
                for tag, bx, by, bsx, bsy in rim_blocks:
                    _create_box_mesh(
                        stage,
                        f"{b_root}/{tag}",
                        center=(bx, by, z_floor - FLOOR_THICKNESS * 0.45),
                        size=(bsx, bsy, FLOOR_THICKNESS * 1.15),
                        visual_mat=breach_concrete_mat,
                        collider=False,
                    )
                dmg_info = room.attributes.get("damage", {})
                if c_info.get("fracture_style") == "voronoi" or c_info.get("kind") == "voronoi_breach" or dmg_info.get("fracture_style") == "voronoi":
                    n_teeth = max(4, int(round((qw + qd) * 1.8)))
                    for ti in range(n_teeth):
                        frac = (ti + 0.5) / n_teeth
                        side_i = ti % 4
                        if side_i == 0:
                            tx, ty, tw, td = qx0 + qw * frac, qy0 + 0.09, 0.24, 0.18
                            rx, ry, rlen_x, rlen_y = tx, qy0 + 0.22, 0.022, 0.46
                        elif side_i == 1:
                            tx, ty, tw, td = qx0 + qw * frac, qy1 - 0.09, 0.24, 0.18
                            rx, ry, rlen_x, rlen_y = tx, qy1 - 0.22, 0.022, 0.46
                        elif side_i == 2:
                            tx, ty, tw, td = qx0 + 0.09, qy0 + qd * frac, 0.18, 0.24
                            rx, ry, rlen_x, rlen_y = qx0 + 0.22, ty, 0.46, 0.022
                        else:
                            tx, ty, tw, td = qx1 - 0.09, qy0 + qd * frac, 0.18, 0.24
                            rx, ry, rlen_x, rlen_y = qx1 - 0.22, ty, 0.46, 0.022
                        _create_box_mesh(
                            stage,
                            f"{b_root}/JaggedTooth_{ti:02d}",
                            center=(tx, ty, z_floor - FLOOR_THICKNESS * 0.42),
                            size=(tw, td, FLOOR_THICKNESS * 0.92),
                            yaw_rad=0.22 * ((ti % 3) - 1),
                            visual_mat=breach_concrete_mat,
                            collider=False,
                        )
                        if ti % 2 == 0:
                            _create_box_mesh(
                                stage,
                                f"{b_root}/Rebar_{ti:02d}",
                                center=(rx, ry, z_floor - FLOOR_THICKNESS * 0.48),
                                size=(rlen_x, rlen_y, 0.022),
                                yaw_rad=0.14 * ((ti % 5) - 2),
                                visual_mat=rebar_mat,
                                collider=False,
                            )

        # Transparent aluminum-framed interior glass partitions (horizontal, vertical, or oblique walls)
        for gp_idx, gp in enumerate(room.attributes.get("glass_partitions", [])):
            gxy = gp.get("center_xy")
            if not gxy:
                continue
            gx, gy = float(gxy[0]), float(gxy[1])
            gw = float(gp.get("width_m", 1.6))
            z_sill = float(gp.get("sill_m", 0.35))
            gh = min(room.ceiling_height - z_sill - 0.12, float(gp.get("height_m", 2.05)))
            if gh <= 0.4 or gw <= 0.4:
                continue
            if "yaw_rad" in gp and gp["yaw_rad"] is not None:
                gp_yaw = float(gp["yaw_rad"])
            elif "axis" in gp and str(gp["axis"]) in ("x", "y") and is_axis_aligned(room_poly_raw):
                gp_yaw = 0.0 if str(gp["axis"]) == "x" else math.pi * 0.5
            else:
                gp_yaw = opening_wall_yaw(room, (gx, gy), tol=0.12)
            tx_g, ty_g = math.cos(gp_yaw), math.sin(gp_yaw)
            gp_root = f"{room_prim_root}/GlassPartition_{gp_idx}"
            UsdGeom.Xform.Define(stage, gp_root)
            z_mid_g = z_floor + z_sill + gh * 0.5
            _create_box_mesh(
                stage,
                f"{gp_root}/Pane",
                center=(gx, gy, z_mid_g),
                size=(gw - 0.08, 0.025, gh - 0.08),
                yaw_rad=gp_yaw,
                visual_mat=glass_rail_mat,
                phys_mat=wall_phys_mat,
                collider=True,
            )
            ft = 0.055
            fd = WALL_THICKNESS + 0.02
            for ftag, fz in (("Top", z_floor + z_sill + gh - ft * 0.5), ("Bot", z_floor + z_sill + ft * 0.5)):
                _create_box_mesh(
                    stage,
                    f"{gp_root}/{ftag}",
                    center=(gx, gy, fz),
                    size=(gw, fd, ft),
                    yaw_rad=gp_yaw,
                    visual_mat=trim_mat,
                    collider=False,
                )
            for mtag, off in (("PostL", -gw * 0.5 + ft * 0.5), ("PostMid", 0.0), ("PostR", gw * 0.5 - ft * 0.5)):
                mx = gx + off * tx_g
                my = gy + off * ty_g
                _create_box_mesh(
                    stage,
                    f"{gp_root}/{mtag}",
                    center=(mx, my, z_mid_g),
                    size=(ft, fd, gh),
                    yaw_rad=gp_yaw,
                    visual_mat=trim_mat,
                    collider=False,
                )

        if room.polygon:
            if parts:
                (a, b), (u, v) = max(
                    parts, key=lambda r: (r[1][0] - r[0][0]) * (r[1][1] - r[0][1])
                )
                cx, cy = (a + u) / 2, (b + v) / 2
            else:
                cx, cy = polygon_interior_point(room_poly_raw)
        # Multi-bay visible ceiling LED fixtures aligned to 5.5m bay spacing (eliminates dark corridor ceilings)
        from sillage.specs.structure import contains as _poly_contains
        from .geometry import outline as _room_outline

        room_poly = _room_outline(room)
        if max(sx, sy) > 5.8:
            nx = max(1, int(math.ceil(sx / 5.5)))
            ny = max(1, int(math.ceil(sy / 5.5)))
            fx_w = min(1.55, (sx / nx) * 0.44)
            fx_d = min(0.55, (sy / ny) * 0.32)
            placed_fix = 0
            for fi in range(nx):
                for fj in range(ny):
                    px = x0 + (fi + 0.5) * sx / nx
                    py = y0 + (fj + 0.5) * sy / ny
                    if room.polygon is not None and not _poly_contains(room_poly, px, py):
                        continue
                    in_cut = any(
                        (r[0][0] - 0.2 <= px <= r[1][0] + 0.2 and r[0][1] - 0.2 <= py <= r[1][1] + 0.2)
                        for r in c_cut_rects
                    )
                    if in_cut:
                        continue
                    tag = "" if (nx == 1 and ny == 1) else f"_{fi}_{fj}"
                    _create_box_mesh(
                        stage,
                        f"{room_prim_root}/CeilingFixtureBezel{tag}",
                        center=(px, py, z_ceil - 0.015),
                        size=(fx_w + 0.08, fx_d + 0.08, 0.03),
                        visual_mat=trim_mat,
                        collider=False,
                    )
                    _create_box_mesh(
                        stage,
                        f"{room_prim_root}/CeilingFixture{tag}",
                        center=(px, py, z_ceil - 0.032),
                        size=(fx_w, fx_d, 0.025),
                        visual_mat=led_mat,
                        collider=False,
                    )
                    placed_fix += 1
            # Acoustic ceiling grid transverse ribs for corridors (adds architectural scale & depth rhythm)
            if room.room_type == "corridor" and placed_fix >= 2:
                rib_span = sy if sx >= sy else sx
                n_ribs = max(2, int(max(sx, sy) / 2.8))
                for ri in range(1, n_ribs):
                    frac = ri / n_ribs
                    rc = (x0 + frac * sx, cy, z_ceil - 0.014) if sx >= sy else (cx, y0 + frac * sy, z_ceil - 0.014)
                    rsz = (0.04, max(0.4, rib_span - 0.12), 0.028) if sx >= sy else (max(0.4, rib_span - 0.12), 0.04, 0.028)
                    _create_box_mesh(
                        stage,
                        f"{room_prim_root}/CeilingRib_{ri:02d}",
                        center=rc,
                        size=rsz,
                        visual_mat=trim_mat,
                        collider=False,
                    )
        else:
            center_in_ceil_cut = any(
                (r[0][0] - 0.2 <= cx <= r[1][0] + 0.2 and r[0][1] - 0.2 <= cy <= r[1][1] + 0.2)
                for r in c_cut_rects
            )
            if not center_in_ceil_cut:
                fx_w = min(1.5, sx * 0.36)
                fx_d = min(0.55, sy * 0.25)
                _create_box_mesh(
                    stage,
                    f"{room_prim_root}/CeilingFixtureBezel",
                    center=(cx, cy, z_ceil - 0.015),
                    size=(fx_w + 0.08, fx_d + 0.08, 0.03),
                    visual_mat=trim_mat,
                    collider=False,
                )
                _create_box_mesh(
                    stage,
                    f"{room_prim_root}/CeilingFixture",
                    center=(cx, cy, z_ceil - 0.032),
                    size=(fx_w, fx_d, 0.025),
                    visual_mat=led_mat,
                    collider=False,
                )

        # Illuminated green EXIT sign suspended in corridors near stairwell or long-axis ends
        if room.room_type == "corridor" and max(sx, sy) >= 5.0 and room.ceiling_height >= 2.6:
            ex_x = x1 - 0.9 if sx >= sy else cx
            ex_y = cy if sx >= sy else y1 - 0.9
            ex_sz = (0.04, 0.36, 0.16) if sx >= sy else (0.36, 0.04, 0.16)
            ex_face_sz = (0.048, 0.31, 0.11) if sx >= sy else (0.31, 0.048, 0.11)
            _create_box_mesh(
                stage,
                f"{room_prim_root}/ExitSignHousing",
                center=(ex_x, ex_y, z_ceil - 0.18),
                size=ex_sz,
                visual_mat=trim_mat,
                collider=False,
            )
            _create_box_mesh(
                stage,
                f"{room_prim_root}/ExitSignFace",
                center=(ex_x, ex_y, z_ceil - 0.18),
                size=ex_face_sz,
                visual_mat=exit_sign_mat,
                collider=False,
            )

    fire_cabinet_floors: set[int] = set()
    elec_panel_floors: set[int] = set()
    for i, (rid, p0, p1, wall_yaw, z, h) in enumerate(oriented_wall_segments(spec.structure)):
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if seg_len < 1e-6:
            continue
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        center = (mx, my, (z + h) / 2.0)
        size = (seg_len, WALL_THICKNESS, h - z)
        _create_box_mesh(
            stage,
            f"/World/Architecture/Room_{rid}/Wall_{i}",
            center=center,
            size=size,
            yaw_rad=wall_yaw,
            visual_mat=UsdShade.Material.Get(stage, f"/World/Materials/Wall_{rid}"),
            phys_mat=wall_phys_mat,
            collider=True,
            uv_tile_m=2.0,
        )
        # Visual-only architectural baseboard along floor-level wall segments (zero collider impact)
        rm_w = rooms_by_id.get(rid)
        room_z0 = rm_w.elevation_z if rm_w is not None else 0.0
        if abs(z - room_z0) < 0.02 and seg_len >= 0.35 and (h - z) >= 0.5:
            bb_h = 0.09
            bb_t = WALL_THICKNESS + 0.024
            _create_box_mesh(
                stage,
                f"/World/Architecture/Room_{rid}/Baseboard_{i}",
                center=(mx, my, z + bb_h * 0.5),
                size=(seg_len, bb_t, bb_h),
                yaw_rad=wall_yaw,
                visual_mat=baseboard_mat,
                collider=False,
            )
            # Corridor architectural micro-fixtures (pilasters, fire cabinet, electrical panel — collider=False)
            if rm_w is not None and rm_w.room_type == "corridor" and (h - z) >= 2.2:
                if seg_len >= 2.2:
                    n_pil = max(1, int(seg_len // 4.5))
                    for pi in range(1, n_pil + 1):
                        frac_along = pi / (n_pil + 1)
                        px_p = p0[0] + frac_along * (p1[0] - p0[0])
                        py_p = p0[1] + frac_along * (p1[1] - p0[1])
                        _create_box_mesh(
                            stage,
                            f"/World/Architecture/Room_{rid}/Pilaster_{i}_{pi}",
                            center=(px_p, py_p, (z + h) * 0.5),
                            size=(0.16, WALL_THICKNESS + 0.06, h - z),
                            yaw_rad=wall_yaw,
                            visual_mat=pilaster_mat,
                            collider=False,
                        )
                fl_idx = int(rm_w.floor_index)
                if seg_len >= 1.4 and fl_idx not in fire_cabinet_floors:
                    fire_cabinet_floors.add(fl_idx)
                    _create_box_mesh(
                        stage,
                        f"/World/Architecture/Room_{rid}/FireCabinet_{i}",
                        center=(mx, my, z + 1.15),
                        size=(0.36, WALL_THICKNESS + 0.10, 0.58),
                        yaw_rad=wall_yaw,
                        visual_mat=fire_red_mat,
                        collider=False,
                    )
                elif seg_len >= 1.4 and fl_idx not in elec_panel_floors:
                    elec_panel_floors.add(fl_idx)
                    _create_box_mesh(
                        stage,
                        f"/World/Architecture/Room_{rid}/ElecPanel_{i}",
                        center=(mx, my, z + 1.38),
                        size=(0.42, WALL_THICKNESS + 0.08, 0.62),
                        yaw_rad=wall_yaw,
                        visual_mat=elec_panel_mat,
                        collider=False,
                    )

    # Physical ajar / closed-pushable doors inside openings (arbitrary horizontal, vertical, or oblique walls)
    for op in spec.structure.openings:
        if op.door_mode in ("none", "open"):
            continue
        r0 = next((rooms_by_id[k] for k in op.connects if k in rooms_by_id), None)
        z_base = r0.elevation_z if r0 else 0.0
        dx, dy = float(op.center_xy[0]), float(op.center_xy[1])
        wall_yaw = opening_wall_yaw(r0, (dx, dy)) if r0 is not None else 0.0
        tx_o, ty_o = math.cos(wall_yaw), math.sin(wall_yaw)

        door_w = op.width_m * 0.85
        door_h = min(op.height_m - 0.04, 2.12)
        door_t = 0.05
        if op.door_mode == "ajar":
            from .geometry import effective_door_angle_deg

            swing_deg = effective_door_angle_deg(op)
            swing_rad = math.radians(swing_deg)
            hinge_sign = 1.0 if getattr(op, "hinge_side", "left") == "left" else -1.0
            half_span = 0.425 * op.width_m * hinge_sign
            hinge_x = dx - half_span * tx_o
            hinge_y = dy - half_span * ty_o
            total_yaw = wall_yaw + swing_rad
            leaf_cx = hinge_x + half_span * math.cos(total_yaw)
            leaf_cy = hinge_y + half_span * math.sin(total_yaw)
            door_mesh = _create_box_mesh(
                stage,
                f"/World/Architecture/Door_{op.opening_id}",
                center=(leaf_cx, leaf_cy, z_base + door_h / 2.0 + 0.01),
                size=(door_w, door_t, door_h),
                yaw_rad=total_yaw,
                visual_mat=active_door_mat,
                phys_mat=wall_phys_mat,
                collider=True,
            )
            door_mesh.GetPrim().SetCustomDataByKey("door_mode", "ajar")
            door_mesh.GetPrim().SetCustomDataByKey("door_style", theme_door_style)
            door_mesh.GetPrim().SetCustomDataByKey("opening_id", op.opening_id)
            door_mesh.GetPrim().SetCustomDataByKey("hinge_side", str(getattr(op, "hinge_side", "left")))
            door_mesh.GetPrim().SetCustomDataByKey("closed_yaw_deg", round(math.degrees(wall_yaw), 4))
            door_mesh.GetPrim().SetCustomDataByKey("initial_angle_deg", float(swing_deg))
            door_mesh.GetPrim().SetCustomDataByKey("actuable", False)
        elif op.door_mode == "closed_pushable":
            # Canonical local frame (width along local +X); hinge() applies exact wall_yaw + initial_angle_deg
            door_mesh = _create_box_mesh(
                stage,
                f"/World/Architecture/Door_{op.opening_id}",
                center=(dx, dy, z_base + door_h / 2.0 + 0.02),
                size=(door_w, door_t, door_h),
                visual_mat=active_door_mat,
                phys_mat=wall_phys_mat,
                collider=True,
                dynamic_mass_kg=4.5,
            )
            door_prim_path = f"/World/Architecture/Door_{op.opening_id}"
            door_mesh.GetPrim().SetCustomDataByKey("door_mode", "closed_pushable")
            door_mesh.GetPrim().SetCustomDataByKey("door_style", theme_door_style)
            door_mesh.GetPrim().SetCustomDataByKey("opening_id", op.opening_id)
            door_mesh.GetPrim().SetCustomDataByKey("closed_yaw_deg", round(math.degrees(wall_yaw), 4))
            door_mesh.GetPrim().SetCustomDataByKey("initial_angle_deg", float(op.initial_angle_deg))
            door_mesh.GetPrim().SetCustomDataByKey("actuable", True)
            # Visual-only theme-specific door hardware & sub-details (collider=False children swing with leaf)
            h_mat = active_handle_mat or handle_mat
            _create_box_mesh(
                stage,
                f"{door_prim_path}/Handle",
                center=(door_w * 0.38, 0.0, -0.05),
                size=(0.12, door_t + 0.09, 0.03),
                visual_mat=h_mat,
                collider=False,
            )
            if theme_door_style == "hospital":
                _create_box_mesh(stage, f"{door_prim_path}/VisionLite", center=(door_w * 0.14, 0.0, 0.36), size=(0.20, door_t + 0.014, 0.62), visual_mat=window_glass_mat, collider=False)
                _create_box_mesh(stage, f"{door_prim_path}/Kickplate", center=(0.0, 0.0, -door_h * 0.5 + 0.16), size=(door_w * 0.94, door_t + 0.012, 0.28), visual_mat=elevator_steel_mat, collider=False)
            elif theme_door_style in ("office", "mall"):
                st_w = 0.07
                top_sz = (door_w, door_t + 0.014, st_w)
                stile_mat = door_office_frame_mat if theme_door_style == "office" else elevator_steel_mat
                _create_box_mesh(stage, f"{door_prim_path}/TopRail", center=(0.0, 0.0, door_h * 0.5 - st_w * 0.5), size=top_sz, visual_mat=stile_mat, collider=False)
                _create_box_mesh(stage, f"{door_prim_path}/BotRail", center=(0.0, 0.0, -door_h * 0.5 + st_w * 0.7), size=top_sz, visual_mat=stile_mat, collider=False)
                for sgn, nm in ((-1.0, "StileL"), (1.0, "StileR")):
                    _create_box_mesh(stage, f"{door_prim_path}/{nm}", center=(sgn * (door_w * 0.5 - st_w * 0.5), 0.0, 0.0), size=(st_w, door_t + 0.014, door_h), visual_mat=stile_mat, collider=False)
            elif theme_door_style == "industrial":
                _create_box_mesh(stage, f"{door_prim_path}/HazardStripe", center=(0.0, 0.0, -0.45), size=(door_w * 0.96, door_t + 0.012, 0.14), visual_mat=hazard_yellow_mat, collider=False)
            elif theme_door_style in ("hotel", "dorm"):
                pl_mat = brass_mat if theme_door_style == "hotel" else placard_mat
                _create_box_mesh(stage, f"{door_prim_path}/RoomPlaque", center=(0.0, 0.0, 0.48), size=(0.16, door_t + 0.014, 0.09), visual_mat=pl_mat, collider=False)
            anchor_prim = (
                stage.GetPrimAtPath(f"/World/Architecture/Room_{r0.room_id}/Floor")
                if r0 is not None
                else None
            )
            hinge(
                stage,
                stage.GetPrimAtPath(f"/World/Architecture/Door_{op.opening_id}"),
                op,
                float(wall_yaw),
                anchor_prim=anchor_prim,
            )

    # Architectural window frames (sill + header + jambs + central mullion) & interior door jamb trim
    for op in spec.structure.openings:
        r0 = next((rooms_by_id[k] for k in op.connects if k in rooms_by_id), None)
        if r0 is None:
            continue
        dx, dy = float(op.center_xy[0]), float(op.center_xy[1])
        wall_yaw = opening_wall_yaw(r0, (dx, dy))
        tx_o, ty_o = math.cos(wall_yaw), math.sin(wall_yaw)
        is_window = "window" in op.opening_id.lower() or "exterior" in op.connects
        z_bot = r0.elevation_z + (0.85 if is_window else 0.0)
        z_top = z_bot + op.height_m
        f_root = f"/World/Architecture/Room_{r0.room_id}/Frame_{op.opening_id}"
        UsdGeom.Xform.Define(stage, f_root)
        ft = 0.06  # trim thickness
        fd = WALL_THICKNESS + 0.04

        def _trim_bar(
            tag: str, cx: float, cy: float, cz: float, span: float, h: float
        ) -> None:
            _create_box_mesh(
                stage,
                f"{f_root}/{tag}",
                center=(cx, cy, cz),
                size=(span, fd, h),
                yaw_rad=wall_yaw,
                visual_mat=trim_mat,
                collider=False,
            )

        # Header & optional sill + central mullion
        _trim_bar("Header", dx, dy, z_top - ft * 0.5, op.width_m + ft, ft)
        if is_window:
            _trim_bar("Sill", dx, dy, z_bot + ft * 0.5, op.width_m + ft * 1.4, ft * 1.1)
            _trim_bar("MullionV", dx, dy, (z_bot + z_top) * 0.5, ft * 0.65, op.height_m)
            _trim_bar(
                "MullionH", dx, dy, z_bot + op.height_m * 0.55, op.width_m, ft * 0.55
            )
            # Glazed exterior window pane with physics collider seals building envelope against debris escape
            pane_mesh = _create_box_mesh(
                stage,
                f"{f_root}/GlassPane",
                center=(dx, dy, (z_bot + z_top) * 0.5),
                size=(op.width_m, 0.03, op.height_m),
                yaw_rad=wall_yaw,
                visual_mat=window_glass_mat,
                phys_mat=wall_phys_mat,
                collider=True,
            )
            pane_mesh.GetPrim().CreateAttribute(
                "primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool
            ).Set(True)
        # Left & right vertical jambs
        for sign, tag in ((-1.0, "JambA"), (1.0, "JambB")):
            j_off = sign * (op.width_m * 0.5 - ft * 0.4)
            _trim_bar(tag, dx + j_off * tx_o, dy + j_off * ty_o, (z_bot + z_top) * 0.5, ft, op.height_m)

    # Physical stairs & ramps (exact step heights for S10 v8 20cm climbing; supports straight & multi-story U_landing)
    lookup_rooms = {**(extra_rooms_by_id or {}), **rooms_by_id}
    all_transitions = list(extra_transitions) if extra_transitions is not None else list(spec.structure.elevation_transitions)
    for tr in spec.structure.elevation_transitions:
        if tr.from_room not in rooms_by_id:
            continue
        r_from = rooms_by_id[tr.from_room]
        r_to = lookup_rooms.get(tr.to_room)
        if r_to is None:
            continue
        z_low = r_from.elevation_z
        z_high = r_to.elevation_z
        dz = z_high - z_low
        n_steps = max(1, tr.num_steps)
        step_dz = dz / n_steps

        tr_root = f"/World/Architecture/Transition_{tr.transition_id}"
        UsdGeom.Xform.Define(stage, tr_root)

        if tr.stair_shape == "L_landing":
            from .geometry import l_flights

            x, y, u, v, w, a, b, n = l_flights(tr)
            for i in range(n_steps):
                height = (i + 1) * step_dz + FLOOR_THICKNESS
                if i < n:
                    pos = (x + w / 2, y + (i + 0.5) * a / n)
                    size = (w, a / n)
                else:
                    pos = (x + w + (i - n + 0.5) * b / (n_steps - n), v - w / 2)
                    size = (b / (n_steps - n), w)
                _create_box_mesh(
                    stage,
                    f"{tr_root}/Step_{i:02d}",
                    center=(*pos, z_low - FLOOR_THICKNESS + height / 2),
                    size=(*size, height),
                    visual_mat=stair_mat,
                    phys_mat=floor_phys_mat,
                    collider=True,
                )
            _create_box_mesh(
                stage,
                tr_root + "/Landing",
                center=(x + w / 2, v - w / 2, z_low + n * step_dz - 0.08),
                size=(w, w, 0.16),
                visual_mat=stair_mat,
                phys_mat=floor_phys_mat,
                collider=True,
            )
            if tr.include_guardrails:
                next_up = any(
                    other is not tr
                    and other.from_room == tr.to_room
                    and other.stair_shape == tr.stair_shape
                    for other in all_transitions
                )
                for side, pos, size in [
                    ("West", (x - 0.04, (y + v) / 2), (0.06, v - y)),
                    ("North", ((x + u) / 2, v + 0.04), (u - x, 0.06)),
                    *(
                        []
                        if next_up
                        else [("South", ((x + u) / 2, y - 0.04), (u - x, 0.06))]
                    ),
                    ("East", (u + 0.04, (y + v - w) / 2), (0.06, v - y - w)),
                ]:
                    _create_box_mesh(
                        stage,
                        tr_root + "/Rail_" + side,
                        center=(*pos, z_high + 0.51),
                        size=(*size, 1.02),
                        visual_mat=rail_mat,
                        collider=True,
                    )
        elif tr.stair_shape == "U_landing" and tr.floor_cutout_xy is not None:
            # Two-flight U-shaped staircase with mid-landing & upper-floor safety guardrails
            (cx0, cy0), (cx1, cy1) = tr.floor_cutout_xy
            cw_tot = cx1 - cx0
            ch_tot = cy1 - cy0
            flight_w = max(1.05, min(tr.width_m, (cw_tot - 0.16) * 0.5))
            landing_d = min(1.30, ch_tot * 0.30)
            run_len = max(1.40, ch_tot - landing_d)
            n_half = max(1, n_steps // 2)
            n_second = max(1, n_steps - n_half)
            tread1 = run_len / n_half
            tread2 = run_len / n_second
            x_f1 = cx0 + flight_w * 0.5 + 0.04
            x_f2 = cx1 - flight_w * 0.5 - 0.04
            z_mid = z_low + n_half * step_dz

            # Flight 1 (+Y rising from z_low to z_mid); use angled soffit on upper flights so headroom underneath stays clear
            has_lower_flight = tr.from_room in floor_cutouts
            for i in range(n_half):
                step_top = z_low + (i + 1) * step_dz
                step_h = (
                    0.28
                    if has_lower_flight
                    else max(0.08, step_top - (z_low - FLOOR_THICKNESS))
                )
                sy = cy0 + (i + 0.5) * tread1
                _create_box_mesh(
                    stage,
                    f"{tr_root}/Flight1_Step_{i:02d}",
                    center=(x_f1, sy, step_top - step_h * 0.5),
                    size=(flight_w, tread1 + 0.02, step_h),
                    visual_mat=stair_mat,
                    phys_mat=floor_phys_mat,
                    collider=True,
                    uv_tile_m=1.0,
                )
            # Mid-landing platform at north end of stairwell
            _create_box_mesh(
                stage,
                f"{tr_root}/MidLanding",
                center=(
                    (cx0 + cx1) * 0.5,
                    cy1 - landing_d * 0.5,
                    z_mid - FLOOR_THICKNESS * 0.5,
                ),
                size=(cw_tot, landing_d, FLOOR_THICKNESS),
                visual_mat=stair_mat,
                phys_mat=floor_phys_mat,
                collider=True,
                uv_tile_m=1.5,
            )
            # Flight 2 (-Y rising from z_mid to z_high back onto upper floor south edge)
            for j in range(n_second):
                step_top = z_mid + (j + 1) * step_dz
                sy = (cy1 - landing_d) - (j + 0.5) * tread2
                _create_box_mesh(
                    stage,
                    f"{tr_root}/Flight2_Step_{j:02d}",
                    center=(x_f2, sy, step_top - 0.14),
                    size=(flight_w, tread2 + 0.02, 0.28),
                    visual_mat=stair_mat,
                    phys_mat=floor_phys_mat,
                    collider=True,
                    uv_tile_m=1.0,
                )
            # Upper-floor safety guardrails around open stairwell edges (West, North, East; leaving Flight2 exit open)
            if tr.include_guardrails:
                rh = 1.02
                _create_box_mesh(
                    stage,
                    f"{tr_root}/Rail_West",
                    center=(cx0 - 0.04, (cy0 + cy1) * 0.5, z_high + rh * 0.5),
                    size=(0.06, ch_tot, rh),
                    visual_mat=rail_mat,
                    collider=True,
                )
                _create_box_mesh(
                    stage,
                    f"{tr_root}/Rail_East",
                    center=(cx1 + 0.04, (cy0 + cy1) * 0.5, z_high + rh * 0.5),
                    size=(0.06, ch_tot, rh),
                    visual_mat=rail_mat,
                    collider=True,
                )
                _create_box_mesh(
                    stage,
                    f"{tr_root}/Rail_North",
                    center=((cx0 + cx1) * 0.5, cy1 + 0.04, z_high + rh * 0.5),
                    size=(cw_tot, 0.06, rh),
                    visual_mat=rail_mat,
                    collider=True,
                )
                has_next_flight = any(
                    other is not tr
                    and other.from_room == tr.to_room
                    and other.stair_shape == "U_landing"
                    for other in spec.structure.elevation_transitions
                )
                if not has_next_flight:
                    _create_box_mesh(
                        stage,
                        f"{tr_root}/Rail_SouthLeft",
                        center=(x_f1, cy0 - 0.04, z_high + rh * 0.5),
                        size=(flight_w + 0.10, 0.06, rh),
                        visual_mat=rail_mat,
                        collider=True,
                    )
        else:
            sx0, sy0 = tr.start_xy
            sx1, sy1 = tr.end_xy
            vx, vy = sx1 - sx0, sy1 - sy0
            total_len = max(math.hypot(vx, vy), 0.3)
            yaw = math.atan2(vy, vx)
            ux, uy = vx / total_len, vy / total_len
            if tr.kind == "ramp":
                pitch = -math.atan2(dz, total_len)
                ramp = _create_box_mesh(
                    stage,
                    f"{tr_root}/Ramp",
                    center=(
                        (sx0 + sx1) / 2,
                        (sy0 + sy1) / 2,
                        (z_low + z_high) / 2 - 0.05 / math.cos(pitch),
                    ),
                    size=(math.hypot(total_len, dz), tr.width_m, 0.1),
                    yaw_rad=yaw,
                    visual_mat=stair_mat,
                    phys_mat=floor_phys_mat,
                )
                UsdGeom.Xformable(ramp).AddRotateYOp().Set(math.degrees(pitch))
                continue
            tread_len = total_len / n_steps
            for i in range(n_steps):
                step_top = z_low + (i + 1) * step_dz
                step_h = max(0.05, step_top - (z_low - FLOOR_THICKNESS))
                frac_center = (i + 0.5) / n_steps
                cx = sx0 + ux * total_len * frac_center
                cy = sy0 + uy * total_len * frac_center
                _create_box_mesh(
                    stage,
                    f"{tr_root}/Step_{i:02d}",
                    center=(cx, cy, step_top - step_h / 2.0),
                    size=(tread_len + 0.02, tr.width_m, step_h),
                    yaw_rad=yaw,
                    visual_mat=stair_mat,
                    phys_mat=floor_phys_mat,
                    collider=True,
                    uv_tile_m=1.0,
                )

    # Vertical elevator shafts, bi-parting hall doors, and movable cabins
    floor_elev_map: dict[int, tuple[float, float]] = {}
    for r in lookup_rooms.values():
        floor_elev_map.setdefault(r.floor_index, (r.elevation_z, r.ceiling_height))
    if not skip_elevators:
        _emit_elevators_to_stage(
            stage,
            spec,
            floor_elev_map,
            stair_mat=stair_mat,
            elevator_steel_mat=elevator_steel_mat,
            elevator_cabin_mat=elevator_cabin_mat,
            led_mat=led_mat,
            floor_phys_mat=floor_phys_mat,
            wall_phys_mat=wall_phys_mat,
        )

    # Room topology & safe spawn points
    adjacency: dict[str, set[str]] = {r.room_id: set() for r in spec.structure.rooms}
    for op in spec.structure.openings:
        a, b = op.connects
        if a in adjacency and b in adjacency:
            adjacency[a].add(b)
            adjacency[b].add(a)
    for tr in spec.structure.elevation_transitions:
        if tr.from_room in adjacency and tr.to_room in adjacency:
            adjacency[tr.from_room].add(tr.to_room)
            adjacency[tr.to_room].add(tr.from_room)
    for ev in getattr(spec.structure, "elevators", ()):
        if ev.fault_mode == "normal":
            rlist = [rid for rid in ev.room_ids_by_floor.values() if rid in adjacency]
            for i in range(len(rlist)):
                for j in range(i + 1, len(rlist)):
                    adjacency[rlist[i]].add(rlist[j])
                    adjacency[rlist[j]].add(rlist[i])

    topo_nodes: list[RoomTopologyNode] = []
    for room in spec.structure.rooms:
        (x0, y0), (x1, y1) = room.bounds_xy
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        topo_nodes.append(
            RoomTopologyNode(
                room_id=room.room_id,
                room_type=room.room_type,
                neighbors=sorted(adjacency[room.room_id]),
                safe_spawn_xyz=[
                    (round(cx, 3), round(cy, 3), round(room.elevation_z, 3))
                ],
            )
        )

    stage.GetRootLayer().Save()
    return topo_nodes, (min_x, min_y, min_z), (max_x, max_y, max_z)


def _emit_elevators_to_stage(
    stage: Any,
    spec: WorldSpec,
    floor_elev_map: dict[int, tuple[float, float]],
    *,
    stair_mat: Any,
    elevator_steel_mat: Any,
    elevator_cabin_mat: Any,
    led_mat: Any,
    floor_phys_mat: Any,
    wall_phys_mat: Any,
) -> int:
    """Emit all real elevator shafts, bi-parting hall doors, and movable cabins onto `stage`."""
    from pxr import Gf

    count = 0
    for ev in getattr(spec.structure, "elevators", ()):
        count += 1
        (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
        ew, ed = ex1 - ex0, ey1 - ey0
        ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        ev_floors = sorted(ev.floor_indices)
        z_bottom = floor_elev_map.get(ev_floors[0], (0.0, 3.2))[0]
        top_z0, top_h = floor_elev_map.get(ev_floors[-1], (z_bottom, 3.2))
        z_top = top_z0 + top_h + 0.10
        shaft_h = z_top - z_bottom

        ev_root = f"/World/Architecture/Elevator_{ev.elevator_id}"
        UsdGeom.Xform.Define(stage, ev_root)
        wt = WALL_THICKNESS

        side_defs = {
            "S": (ecx, ey0 + wt * 0.5, ew, wt),
            "N": (ecx, ey1 - wt * 0.5, ew, wt),
            "W": (ex0 + wt * 0.5, ecy, wt, ed),
            "E": (ex1 - wt * 0.5, ecy, wt, ed),
        }
        for s_key, (wx, wy, wsx, wsy) in side_defs.items():
            if s_key == ev.door_side:
                continue
            _create_box_mesh(
                stage,
                f"{ev_root}/ShaftWall_{s_key}",
                center=(wx, wy, z_bottom + shaft_h * 0.5),
                size=(wsx, wsy, shaft_h),
                visual_mat=stair_mat,
                phys_mat=wall_phys_mat,
                collider=True,
            )
        _create_box_mesh(
            stage,
            f"{ev_root}/ShaftPit",
            center=(ecx, ecy, z_bottom - FLOOR_THICKNESS * 0.75),
            size=(ew, ed, FLOOR_THICKNESS),
            visual_mat=stair_mat,
            phys_mat=floor_phys_mat,
            collider=True,
        )
        _create_box_mesh(
            stage,
            f"{ev_root}/ShaftRoof",
            center=(ecx, ecy, z_top + 0.06),
            size=(ew, ed, 0.12),
            visual_mat=stair_mat,
            collider=False,
        )

        is_horiz = ev.door_side in ("S", "N")
        fx_wall, fy_wall, f_span = (
            (ecx, ey0 + wt * 0.5, ew)
            if ev.door_side == "S"
            else (ecx, ey1 - wt * 0.5, ew)
            if ev.door_side == "N"
            else (ex0 + wt * 0.5, ecy, ed)
            if ev.door_side == "W"
            else (ex1 - wt * 0.5, ecy, ed)
        )
        dw = min(ev.door_width_m, f_span - 0.24)
        dh = ev.door_height_m
        side_w = max(0.06, (f_span - dw) * 0.5)
        for fl in ev_floors:
            fz, fh = floor_elev_map.get(fl, (fl * 3.2, 3.2))
            hdr_h = max(0.10, fh - dh)
            hdr_sz = (f_span, wt, hdr_h) if is_horiz else (wt, f_span, hdr_h)
            _create_box_mesh(
                stage,
                f"{ev_root}/FrontHeader_F{fl}",
                center=(fx_wall, fy_wall, fz + dh + hdr_h * 0.5),
                size=hdr_sz,
                visual_mat=elevator_steel_mat,
                phys_mat=wall_phys_mat,
                collider=True,
            )
            for sgn, jtag in ((-1.0, "L"), (1.0, "R")):
                off = sgn * (dw * 0.5 + side_w * 0.5)
                jc = (fx_wall + off, fy_wall, fz + dh * 0.5) if is_horiz else (fx_wall, fy_wall + off, fz + dh * 0.5)
                jsz = (side_w, wt, dh) if is_horiz else (wt, side_w, dh)
                _create_box_mesh(
                    stage,
                    f"{ev_root}/FrontJamb_F{fl}_{jtag}",
                    center=jc,
                    size=jsz,
                    visual_mat=elevator_steel_mat,
                    phys_mat=wall_phys_mat,
                    collider=True,
                )
            leaf_w = dw * 0.495
            jammed = ev.fault_mode == "jammed_half_open" and (
                ev.fault_floor is None or ev.fault_floor == fl
            )
            open_frac = 0.42 if jammed else 0.0
            for sgn, dtag in ((-1.0, "Left"), (1.0, "Right")):
                base_off = sgn * (leaf_w * 0.5 + open_frac * leaf_w)
                dc = (
                    (fx_wall + base_off, fy_wall, fz + dh * 0.5)
                    if is_horiz
                    else (fx_wall, fy_wall + base_off, fz + dh * 0.5)
                )
                dsz = (leaf_w, 0.04, dh - 0.02) if is_horiz else (0.04, leaf_w, dh - 0.02)
                _create_box_mesh(
                    stage,
                    f"{ev_root}/HallDoor_F{fl}_{dtag}",
                    center=dc,
                    size=dsz,
                    yaw_rad=(0.06 * sgn if jammed else 0.0),
                    visual_mat=elevator_steel_mat,
                    phys_mat=wall_phys_mat,
                    collider=True,
                )

        car_z = floor_elev_map.get(ev.initial_floor, (z_bottom, 3.2))[0]
        if ev.fault_mode == "stalled_between_floors" and len(ev_floors) >= 2:
            z0 = floor_elev_map.get(ev_floors[0], (0.0, 3.2))[0]
            z1 = floor_elev_map.get(ev_floors[1], (3.2, 3.2))[0]
            car_z = 0.5 * (z0 + z1)
        car_root = f"{ev_root}/Car"
        car_xf = UsdGeom.Xform.Define(stage, car_root)
        car_xf.AddTranslateOp().Set(Gf.Vec3d(ecx, ecy, car_z))
        cw = max(1.0, ew - wt * 2.0 - 0.14)
        cd = max(1.0, ed - wt * 2.0 - 0.14)
        ch = min(2.35, dh + 0.15)
        _create_box_mesh(
            stage,
            f"{car_root}/Floor",
            center=(0.0, 0.0, -0.05),
            size=(cw, cd, 0.10),
            visual_mat=elevator_cabin_mat,
            phys_mat=floor_phys_mat,
            collider=True,
        )
        _create_box_mesh(
            stage,
            f"{car_root}/Ceiling",
            center=(0.0, 0.0, ch + 0.04),
            size=(cw, cd, 0.08),
            visual_mat=elevator_cabin_mat,
            collider=False,
        )
        _create_box_mesh(
            stage,
            f"{car_root}/LED",
            center=(0.0, 0.0, ch - 0.015),
            size=(cw * 0.55, cd * 0.55, 0.02),
            visual_mat=led_mat,
            collider=False,
        )
        car_sides = {
            "S": (0.0, -cd * 0.5, cw, 0.04),
            "N": (0.0, cd * 0.5, cw, 0.04),
            "W": (-cw * 0.5, 0.0, 0.04, cd),
            "E": (cw * 0.5, 0.0, 0.04, cd),
        }
        for s_key, (lx, ly, lsx, lsy) in car_sides.items():
            if s_key == ev.door_side:
                continue
            _create_box_mesh(
                stage,
                f"{car_root}/Wall_{s_key}",
                center=(lx, ly, ch * 0.5),
                size=(lsx, lsy, ch),
                visual_mat=elevator_cabin_mat,
                phys_mat=wall_phys_mat,
                collider=True,
            )
    return count


def _build_vertical_elevators_layer(spec: WorldSpec, out_path: Path) -> int:
    """Compile all building elevator shafts, bi-parting hall doors, and cabins into an always-resident USD layer."""
    stage = _new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/World/Architecture")
    UsdGeom.Xform.Define(stage, "/World/Materials")
    floor_phys_mat = _define_physics_material(
        stage,
        "/World/Materials/ElevFloorPhys",
        static_friction=spec.structure.default_floor_friction_static,
        dynamic_friction=spec.structure.default_floor_friction_dynamic,
        restitution=0.0,
    )
    wall_phys_mat = _define_physics_material(
        stage,
        "/World/Materials/ElevWallPhys",
        static_friction=0.8,
        dynamic_friction=0.7,
        restitution=0.0,
    )
    stair_mat = _define_pbr_material(stage, "/World/Materials/ElevShaftConcrete", (0.58, 0.58, 0.57), roughness=0.75)
    elevator_steel_mat = _define_pbr_material(stage, "/World/Materials/ElevSteel", (0.72, 0.74, 0.77), roughness=0.28, metallic=0.82)
    elevator_cabin_mat = _define_pbr_material(stage, "/World/Materials/ElevCabin", (0.84, 0.82, 0.78), roughness=0.42, metallic=0.18)
    led_mat = _define_emissive_material(stage, "/World/Materials/ElevLED", (0.98, 0.98, 0.95))
    floor_elev_map: dict[int, tuple[float, float]] = {}
    for r in spec.structure.rooms:
        floor_elev_map.setdefault(r.floor_index, (r.elevation_z, r.ceiling_height))
    cnt = _emit_elevators_to_stage(
        stage,
        spec,
        floor_elev_map,
        stair_mat=stair_mat,
        elevator_steel_mat=elevator_steel_mat,
        elevator_cabin_mat=elevator_cabin_mat,
        led_mat=led_mat,
        floor_phys_mat=floor_phys_mat,
        wall_phys_mat=wall_phys_mat,
    )
    stage.GetRootLayer().Save()
    return cnt
