from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from sillage.assets.collision_builder import ensure_collision
from sillage.assets.registry import AssetRegistry
from sillage.specs.manifest import (
    ObjectGroundTruth,
)
from sillage.specs.world_spec import (
    PropSpec,
    RoomSpec,
    WorldSpec,
)

from .primitives import (
    WALL_THICKNESS,
    _create_box_mesh,
    _define_pbr_material,
    _define_physics_material,
    _define_emissive_material,
    _inspect_referenced_usd,
    _new_stage,
)


def _compute_prop_pose(
    prop: PropSpec,
    room: RoomSpec,
    size_xyz: tuple[float, float, float],
    rng: random.Random,
    placed_xy: list[tuple[float, float, float]],
    keepout_xy: list[tuple[float, float, float]],
    room_cutouts: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
    room_wall_obbs: list | None = None,
) -> tuple[float, float, float, float]:
    """Deterministic collision-, doorway- and cutout-aware placement inside arbitrary room polygons."""
    (x0, y0), (x1, y1) = room.bounds_xy
    sx, sy, _ = size_xyz
    rad = max(sx, sy) * 0.5 + 0.14

    if prop.placement == "explicit" and prop.pose_xyz_yaw is not None:
        return prop.pose_xyz_yaw

    z = room.elevation_z

    from sillage.specs.structure import (
        contains as _poly_contains,
        edges as _poly_edges,
        is_axis_aligned as _is_aa,
        merged_room_wall_intervals as _merged_walls,
        point_min_distance_to_boundary as _min_dist_bdy,
        polygon_boolean_area as _poly_bool_area,
        polygon_boolean_trapezoids as _poly_traps,
        polygon_intersection_area as _poly_isect_area,
        polygon_safe_interior_point as _safe_interior,
        rect_to_polygon as _rect_to_poly,
    )
    from .geometry import (
        max_wall_penetration_sat as _max_wall_pen_sat,
        obb3_from_box_pose as _obb3_from_box_pose,
        outline as _room_outline,
    )

    rm_poly = _room_outline(room)
    rm_edges = _poly_edges(rm_poly)
    wall_clear_m = WALL_THICKNESS * 0.5 + 0.04

    cuts_list: list[tuple[tuple[float, float], tuple[float, float]]] = list(room_cutouts or [])
    if not cuts_list:
        for entry in room.attributes.get("floor_cutouts", []) or []:
            raw_c = entry.get("bounds_xy") if isinstance(entry, dict) else entry
            if isinstance(raw_c, (list, tuple)) and len(raw_c) == 2:
                cx0, cy0 = float(raw_c[0][0]), float(raw_c[0][1])
                cx1, cy1 = float(raw_c[1][0]), float(raw_c[1][1])
                cuts_list.append(((min(cx0, cx1), min(cy0, cy1)), (max(cx0, cx1), max(cy0, cy1))))
        fh = (room.attributes.get("damage") or {}).get("floor_hole")
        if isinstance(fh, (list, tuple)) and len(fh) == 2:
            cx0, cy0 = float(fh[0][0]), float(fh[0][1])
            cx1, cy1 = float(fh[1][0]), float(fh[1][1])
            cuts_list.append(((min(cx0, cx1), min(cy0, cy1)), (max(cx0, cx1), max(cy0, cy1))))
    cut_polys = [_rect_to_poly(c) for c in cuts_list]

    def _footprint_fits(px: float, py: float, yaw_r: float) -> bool:
        if not _poly_contains(rm_poly, px, py):
            return False
        cy_r, sy_r = math.cos(yaw_r), math.sin(yaw_r)
        hx_f, hy_f = sx * 0.5, sy * 0.5
        box_corners = [
            (px + lx * cy_r - ly * sy_r, py + lx * sy_r + ly * cy_r)
            for lx, ly in ((-hx_f, -hy_f), (hx_f, -hy_f), (hx_f, hy_f), (-hx_f, hy_f))
        ]
        for wx, wy in box_corners:
            if not _poly_contains(rm_poly, wx, wy):
                return False
            if _min_dist_bdy(wx, wy, rm_edges) < wall_clear_m - 1e-4:
                return False
        # Check midpoints first (O(4*E) fast filter) before exact 2D Boolean containment
        for i_c in range(4):
            a_c, b_c = box_corners[i_c], box_corners[(i_c + 1) % 4]
            mx_c, my_c = 0.5 * (a_c[0] + b_c[0]), 0.5 * (a_c[1] + b_c[1])
            if _min_dist_bdy(mx_c, my_c, rm_edges) < wall_clear_m - 1e-4:
                return False
        # Exact 2D Boolean containment: catches concave notches & edge crossings with zero blind spots (P02)
        if _poly_bool_area([box_corners], [rm_poly]) > 1e-6:
            return False
        for cp in cut_polys:
            if _poly_isect_area(box_corners, cp) > 1e-6:
                return False
        # Exact 15-axis 3D SAT against real compiled wall segments (catches concave corners & wall thickness, P02)
        if room_wall_obbs:
            prop_obb = _obb3_from_box_pose(px, py, z, yaw_r, size_xyz)
            if _max_wall_pen_sat(prop_obb, room_wall_obbs, margin=0.002) > 0.0:
                return False
        return True

    def _is_clear(px: float, py: float, yaw_r: float = 0.0, *, check_footprint: bool = False) -> bool:
        if any(
            math.hypot(px - ox, py - oy) < (rad + orad) for ox, oy, orad in placed_xy
        ):
            return False
        if any(
            math.hypot(px - kx, py - ky) < (rad + krad) for kx, ky, krad in keepout_xy
        ):
            return False
        if check_footprint and not _footprint_fits(px, py, yaw_r):
            return False
        return True

    # Guard ALL oblique rooms, concave/non-rectangular orthogonal polygons (U, L, etc.), AND rooms with cutouts (P02)!
    is_complex_room = bool(room.polygon is not None and (not _is_aa(rm_poly) or len(rm_poly) > 4)) or bool(cut_polys)

    if prop.placement == "blocking_corridor_partial" or room.room_type == "corridor":
        if is_complex_room:
            cands_corr: list[tuple[float, float, float]] = []
            wall_pad = WALL_THICKNESS * 0.5 + 0.12
            for tx, ty, nx, ny, d_line, s0, s1 in _merged_walls(rm_poly):
                elen = s1 - s0
                if elen <= sx + 0.20:
                    continue
                ox_l, oy_l = d_line * nx, d_line * ny
                sm = 0.5 * (s0 + s1)
                mx, my = ox_l + tx * sm, oy_l + ty * sm
                inx, iny = nx, ny
                if not _poly_contains(rm_poly, mx + inx * 0.20, my + iny * 0.20):
                    inx, iny = -inx, -iny
                wall_yaw = math.atan2(ty, tx)
                off_n = sy * 0.5 + wall_pad
                lo_s = s0 + sx * 0.5 + wall_clear_m
                hi_s = s1 - sx * 0.5 - wall_clear_m
                if hi_s < lo_s:
                    continue
                for frac in (0.15, 0.30, 0.42, 0.50, 0.58, 0.70, 0.85):
                    sc = lo_s + (hi_s - lo_s) * frac
                    px_c = ox_l + tx * sc + inx * off_n
                    py_c = oy_l + ty * sc + iny * off_n
                    if _footprint_fits(px_c, py_c, wall_yaw):
                        cands_corr.append((px_c, py_c, wall_yaw))
            rng.shuffle(cands_corr)
            for px_c, py_c, yaw_c in cands_corr:
                if _is_clear(px_c, py_c, yaw_c):
                    return (px_c, py_c, z, yaw_c)
            # Fall through to complex-room interior sampling below if wall-hugging fails
        else:
            dx_span = x1 - x0
            dy_span = y1 - y0
            wall_pad = WALL_THICKNESS + 0.10
            if dx_span >= dy_span:
                px = x0 + dx_span * rng.uniform(0.35, 0.68)
                py = rng.choice([y0 + sy * 0.5 + wall_pad, y1 - sy * 0.5 - wall_pad])
                py = max(y0 + 0.25, min(y1 - 0.25, py))
                yaw = 0.0 if py < (y0 + y1) * 0.5 else math.pi
            else:
                px = rng.choice([x0 + sx * 0.5 + wall_pad, x1 - sx * 0.5 - wall_pad])
                px = max(x0 + 0.25, min(x1 - 0.25, px))
                py = y0 + dy_span * rng.uniform(0.35, 0.68)
                yaw = math.pi / 2.0 if px < (x0 + x1) * 0.5 else -math.pi / 2.0
            if _footprint_fits(px, py, yaw):
                return (px, py, z, yaw)

    if prop.placement == "against_wall":
        wall_pad = WALL_THICKNESS * 0.5 + 0.10
        candidates: list[tuple[float, float, float]] = []
        if is_complex_room:
            for tx, ty, nx, ny, d_line, s0, s1 in _merged_walls(rm_poly):
                elen = s1 - s0
                if elen <= sx + 0.20:
                    continue
                ox_l, oy_l = d_line * nx, d_line * ny
                sm = 0.5 * (s0 + s1)
                mx, my = ox_l + tx * sm, oy_l + ty * sm
                inx, iny = nx, ny
                if not _poly_contains(rm_poly, mx + inx * 0.20, my + iny * 0.20):
                    inx, iny = -inx, -iny
                # Local +X (sx) runs ALONG wall tangent; local +Y (sy) runs perpendicular to wall (P02)!
                wall_yaw = math.atan2(ty, tx)
                off_n = sy * 0.5 + wall_pad
                lo_s = s0 + sx * 0.5 + wall_clear_m
                hi_s = s1 - sx * 0.5 - wall_clear_m
                if hi_s < lo_s:
                    continue
                for frac in (0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90):
                    sc = lo_s + (hi_s - lo_s) * frac
                    px_c = ox_l + tx * sc + inx * off_n
                    py_c = oy_l + ty * sc + iny * off_n
                    if _footprint_fits(px_c, py_c, wall_yaw):
                        candidates.append((px_c, py_c, wall_yaw))
        else:
            for frac in (0.25, 0.50, 0.75):
                if (x1 - x0) > sx + 0.6:
                    candidates.append(
                        (x0 + (x1 - x0) * frac, y1 - sy * 0.5 - (WALL_THICKNESS + 0.12), -math.pi / 2.0)
                    )
                    candidates.append(
                        (x0 + (x1 - x0) * frac, y0 + sy * 0.5 + (WALL_THICKNESS + 0.12), math.pi / 2.0)
                    )
            for frac in (0.25, 0.50, 0.75):
                if (y1 - y0) > sx + 0.6:
                    candidates.append(
                        (x1 - sy * 0.5 - (WALL_THICKNESS + 0.12), y0 + (y1 - y0) * frac, math.pi)
                    )
                    candidates.append(
                        (x0 + sy * 0.5 + (WALL_THICKNESS + 0.12), y0 + (y1 - y0) * frac, 0.0)
                    )
        rng.shuffle(candidates)
        for px, py, yaw in candidates:
            if (
                (x0 + 0.15 <= px <= x1 - 0.15)
                and (y0 + 0.15 <= py <= y1 - 0.15)
                and _is_clear(px, py, yaw, check_footprint=is_complex_room)
            ):
                return (px, py, z, yaw)

    if is_complex_room:
        # Collect wall-aligned + evenly spaced orientations for oblique/concave/cutout rooms
        wall_yaws = list(dict.fromkeys(round(math.atan2(w[1], w[0]), 5) for w in _merged_walls(rm_poly)))
        trial_yaws = wall_yaws + [k * math.pi / 8.0 for k in range(8)]
        # 1. Random rejection sampling strictly verifying exact rotated footprint inside (room \ cutouts)
        for _ in range(160):
            px = rng.uniform(x0 + 0.15, max(x0 + 0.20, x1 - 0.15))
            py = rng.uniform(y0 + 0.15, max(y0 + 0.20, y1 - 0.15))
            yaw = rng.choice(trial_yaws) if rng.random() < 0.75 else rng.uniform(-math.pi, math.pi)
            if _is_clear(px, py, yaw, check_footprint=True):
                return (px, py, z, yaw)
        # 2. Deterministic scan across valid floor trapezoids & wall-parallel corridors (handles narrow U/L/cutouts!)
        traps_ok = _poly_traps([rm_poly], cut_polys)
        det_cands: list[tuple[float, float, float]] = []
        for xl, xr, yl0, yr0, yl1, yr1 in traps_ok:
            for fx in (0.25, 0.50, 0.75):
                gx = xl + (xr - xl) * fx
                yb = yl0 + (yr0 - yl0) * fx
                yt = yl1 + (yr1 - yl1) * fx
                for fy in (0.25, 0.50, 0.75):
                    gy = yb + (yt - yb) * fy
                    for yaw in trial_yaws:
                        if _is_clear(gx, gy, yaw, check_footprint=True):
                            det_cands.append((gx, gy, yaw))
        if det_cands:
            px_d, py_d, yaw_d = rng.choice(det_cands)
            return (px_d, py_d, z, yaw_d)
        # 3. Deterministic wall-parallel interior offsets (catches long props in narrow L/U arms)
        for tx, ty, nx, ny, d_line, s0, s1 in _merged_walls(rm_poly):
            elen = s1 - s0
            if elen <= sx + 0.16:
                continue
            ox_l, oy_l = d_line * nx, d_line * ny
            sm = 0.5 * (s0 + s1)
            mx, my = ox_l + tx * sm, oy_l + ty * sm
            inx, iny = nx, ny
            if not _poly_contains(rm_poly, mx + inx * 0.20, my + iny * 0.20):
                inx, iny = -inx, -iny
            wall_yaw = math.atan2(ty, tx)
            lo_s = s0 + sx * 0.5 + wall_clear_m
            hi_s = s1 - sx * 0.5 - wall_clear_m
            if hi_s < lo_s:
                continue
            for off_extra in (0.04, 0.18, 0.36):
                off_n = sy * 0.5 + wall_clear_m + off_extra
                for frac in (0.15, 0.35, 0.50, 0.65, 0.85):
                    sc = lo_s + (hi_s - lo_s) * frac
                    px_c = ox_l + tx * sc + inx * off_n
                    py_c = oy_l + ty * sc + iny * off_n
                    if _is_clear(px_c, py_c, wall_yaw, check_footprint=True):
                        return (px_c, py_c, z, wall_yaw)
        # 4. Deterministic fallback around deepest interior point testing all wall orientations
        deep_pt = _safe_interior(rm_poly, holes=cut_polys, min_margin=min(sx, sy) * 0.5 + wall_clear_m) or _safe_interior(rm_poly, holes=cut_polys)
        if deep_pt is not None:
            for yaw in trial_yaws:
                if _is_clear(deep_pt[0], deep_pt[1], yaw, check_footprint=True):
                    return (deep_pt[0], deep_pt[1], z, yaw)
            for r_step in (0.25, 0.50, 0.85, 1.25):
                for a_idx in range(12):
                    ang = a_idx * math.pi / 6.0
                    gx = deep_pt[0] + r_step * math.cos(ang)
                    gy = deep_pt[1] + r_step * math.sin(ang)
                    for yaw in trial_yaws:
                        if _is_clear(gx, gy, yaw, check_footprint=True):
                            return (gx, gy, z, yaw)
        raise ValueError(
            f"Unplaceable prop {prop.prop_id} ({sx:.2f}x{sy:.2f}m, mode={prop.placement}) in room {room.room_id}"
        )

    margin_x = min((x1 - x0) * 0.35, sx * 0.5 + 0.40)
    margin_y = min((y1 - y0) * 0.35, sy * 0.5 + 0.40)
    for _ in range(40):
        px = rng.uniform(x0 + margin_x, max(x0 + margin_x + 0.05, x1 - margin_x))
        py = rng.uniform(y0 + margin_y, max(y0 + margin_y + 0.05, y1 - margin_y))
        if _is_clear(px, py):
            return (px, py, z, rng.uniform(-math.pi, math.pi))
    return (x0 + margin_x, y1 - margin_y, z, 0.0)


def _prop_rng(seed: int, prop_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{prop_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _toposort_props(props: list[PropSpec]) -> list[PropSpec]:
    by_id = {p.prop_id: p for p in props}
    visited: set[str] = set()
    active: set[str] = set()
    ordered: list[PropSpec] = []

    def visit(p: PropSpec) -> None:
        if p.prop_id in visited:
            return
        if p.prop_id in active:
            raise ValueError(f"Cyclic on_surface support involving {p.prop_id}")
        active.add(p.prop_id)
        sup_id = p.parent_prop_id or p.attributes.get("supported_by")
        if sup_id and str(sup_id) in by_id:
            visit(by_id[str(sup_id)])
        active.remove(p.prop_id)
        visited.add(p.prop_id)
        ordered.append(p)

    for p in props:
        if p.placement != "on_surface" and not p.attributes.get("supported_by"):
            visit(p)
    for p in props:
        visit(p)
    return ordered


def _read_asset_support_top_z(
    usd_path: str | None,
    fit_scale: float,
    bmin: tuple[float, float, float],
    pz: float,
    default_top_z: float,
) -> float:
    """Read sibling `asset_meta.json` support_surfaces top Z if available (fixes Hunyuan3D counters/tables)."""
    if not usd_path:
        return default_top_z
    meta_path = Path(usd_path).parent / "asset_meta.json"
    if not meta_path.exists():
        return default_top_z
    try:
        import json as _json

        meta = _json.loads(meta_path.read_text(encoding="utf-8"))
        surfaces = meta.get("support_surfaces") or []
        best_z = None
        for surf in surfaces:
            z_val = surf.get("z_m") if isinstance(surf, dict) else None
            if z_val is None and isinstance(surf, dict):
                z_val = surf.get("z")
            if z_val is not None:
                cand = pz + (float(z_val) - bmin[2]) * fit_scale
                if best_z is None or cand > best_z:
                    best_z = cand
        if best_z is not None and best_z > pz + 0.05:
            return round(best_z, 4)
    except Exception:
        return default_top_z
    return default_top_z


def _build_props_layer(
    spec: WorldSpec,
    registry: AssetRegistry,
    out_path: Path,
    rng: random.Random,
) -> list[ObjectGroundTruth]:
    stage = _new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/World/Props")
    UsdGeom.Xform.Define(stage, "/World/Props/Materials")

    prop_phys_mat = _define_physics_material(
        stage,
        "/World/Props/Materials/PropPhys",
        static_friction=0.7,
        dynamic_friction=0.6,
        restitution=0.05,
    )
    box_mat = _define_pbr_material(
        stage,
        "/World/Props/Materials/Cardboard",
        color_rgb=(0.62, 0.47, 0.30),
        roughness=0.85,
    )
    fallback_mat = _define_pbr_material(
        stage,
        "/World/Props/Materials/FallbackGray",
        color_rgb=(0.45, 0.48, 0.52),
        roughness=0.6,
    )
    rubble_mat = _define_pbr_material(
        stage,
        "/World/Props/Materials/ConcreteRubble",
        color_rgb=(0.56, 0.54, 0.50),
        roughness=0.92,
        pbr_entry=registry.find_pbr("concrete"),
        uv_scale=(2.0, 2.0),
    )
    wood_plank_mat = _define_pbr_material(
        stage,
        "/World/Props/Materials/WoodPlank",
        color_rgb=(0.52, 0.39, 0.26),
        roughness=0.82,
        pbr_entry=registry.find_pbr("wood"),
        uv_scale=(1.5, 1.5),
    )
    gypsum_mat = _define_pbr_material(
        stage,
        "/World/Props/Materials/GypsumPanel",
        color_rgb=(0.76, 0.74, 0.70),
        roughness=0.88,
        pbr_entry=registry.find_pbr("plaster"),
        uv_scale=(1.5, 1.5),
    )
    hint_mats = {
        "concrete_rubble": rubble_mat,
        "wood_plank": wood_plank_mat,
        "gypsum_board": gypsum_mat,
        "cardboard": box_mat,
    }

    hints = {p.attributes.get("material_hint") for p in spec.props}
    if "oak" in hints:
        hint_mats["oak"] = _define_pbr_material(
            stage,
            "/World/Props/Materials/Oak",
            (0.6, 0.38, 0.19),
            pbr_entry=registry.find_pbr("polyhaven/oak_veneer_01"),
        )
    if "rusty_rebar" in hints:
        hint_mats["rusty_rebar"] = _define_pbr_material(
            stage,
            "/World/Props/Materials/RustyRebar",
            (0.38, 0.21, 0.14),
            roughness=0.72,
            metallic=0.78,
            pbr_entry=registry.find_pbr("polyhaven/rusty_metal_02"),
        )
    if "brick_rubble" in hints:
        hint_mats["brick_rubble"] = _define_pbr_material(
            stage,
            "/World/Props/Materials/BrickRubble",
            (0.54, 0.26, 0.20),
            roughness=0.90,
            pbr_entry=registry.find_pbr("polyhaven/red_brick"),
        )
    if "flood_water" in hints:
        hint_mats["flood_water"] = _define_pbr_material(
            stage,
            "/World/Props/Materials/FloodWater",
            (0.16, 0.34, 0.38),
            roughness=0.06,
            metallic=0.08,
            opacity=0.52,
        )
    if "led" in hints:
        hint_mats["led"] = _define_emissive_material(
            stage, "/World/Props/Materials/LED", (2, 1.94, 1.78)
        )
    if "fire_ember" in hints:
        hint_mats["fire_ember"] = _define_emissive_material(
            stage, "/World/Props/Materials/FireEmber", (4.5, 1.15, 0.18)
        )
    if "emergency_green" in hints:
        hint_mats["emergency_green"] = _define_emissive_material(
            stage, "/World/Props/Materials/EmergencyGreen", (0.15, 3.2, 0.55)
        )
    if "emergency_red" in hints:
        hint_mats["emergency_red"] = _define_emissive_material(
            stage, "/World/Props/Materials/EmergencyRed", (3.8, 0.22, 0.14)
        )
    for key, color, rough, metal, opacity in [
        ("steel", (0.10, 0.15, 0.18), 0.35, 0.58, 1),
        ("steel_red", (0.62, 0.16, 0.12), 0.45, 0.55, 1),
        ("concrete_pillar", (0.50, 0.56, 0.64), 0.68, 0.05, 1),
        ("rebar_steel", (0.24, 0.17, 0.13), 0.58, 0.72, 1),
        ("dangling_cable", (0.06, 0.06, 0.07), 0.72, 0.12, 1),
        ("charred_soot", (0.04, 0.035, 0.032), 0.96, 0.0, 1),
        ("wet_stain", (0.18, 0.20, 0.22), 0.18, 0.04, 0.85),
        ("denim", (0.13, 0.29, 0.51), 0.91, 0, 1),
        ("sage", (0.31, 0.48, 0.35), 0.91, 0, 1),
        ("cocoa", (0.56, 0.32, 0.25), 0.91, 0, 1),
        ("linen", (0.62, 0.71, 0.82), 0.88, 0, 1),
        ("frost", (0.78, 0.81, 0.79), 0.5, 0, 1),
        ("glass", (0.78, 0.93, 0.98), 0.05, 0.05, 0.18),
        ("mirror", (0.84, 0.89, 0.91), 0.04, 1, 1),
    ]:
        if key in hints:
            hint_mats[key] = _define_pbr_material(
                stage, "/World/Props/Materials/" + key, color, rough, metal, opacity
            )

    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    keepout_by_floor: dict[int, list[tuple[float, float, float]]] = {}
    for op in spec.structure.openings:
        r0 = next((rooms_by_id[k] for k in op.connects if k in rooms_by_id), None)
        fl = r0.floor_index if r0 is not None else 0
        keepout_by_floor.setdefault(fl, []).append(
            (op.center_xy[0], op.center_xy[1], max(1.05, op.width_m * 0.85))
        )
    for tr in spec.structure.elevation_transitions:
        rf = rooms_by_id.get(tr.from_room)
        rt = rooms_by_id.get(tr.to_room)
        fl_from = rf.floor_index if rf is not None else 0
        fl_to = rt.floor_index if rt is not None else fl_from
        keepout_by_floor.setdefault(fl_from, []).append(
            (tr.start_xy[0], tr.start_xy[1], 1.15)
        )
        keepout_by_floor.setdefault(fl_to, []).append(
            (tr.end_xy[0], tr.end_xy[1], 1.15)
        )
        if tr.floor_cutout_xy is not None:
            (cx0, cy0), (cx1, cy1) = tr.floor_cutout_xy
            rad = math.hypot(cx1 - cx0, cy1 - cy0) * 0.5 + 0.35
            keepout_by_floor.setdefault(fl_to, []).append(
                ((cx0 + cx1) * 0.5, (cy0 + cy1) * 0.5, rad)
            )
    if spec.structure.rooms:
        r_first = spec.structure.rooms[0]
        (rx0, ry0), (rx1, ry1) = r_first.bounds_xy
        keepout_by_floor.setdefault(r_first.floor_index, []).append(
            (rx0 + (rx1 - rx0) * 0.32, (ry0 + ry1) * 0.50, 1.10)
        )

    placed_by_floor: dict[int, list[tuple[float, float, float]]] = {}
    gt_objects: list[ObjectGroundTruth] = []
    # Track compiled props so multi-level `on_surface` tabletop items sit cleanly on parent aabb_max[2]
    compiled_parents: dict[
        str,
        tuple[
            float,
            float,
            float,
            float,
            tuple[float, float, float],
            tuple[float, float, float],
        ],
    ] = {}
    compiled_support_z: dict[str, float] = {}

    # Precompute exact compiled wall-segment OBBs per floor once for O(1) concave/oblique wall-collision checks (P02)
    from .geometry import (
        filter_wall_obbs_for_room as _filter_wall_obbs,
        wall_segment_obbs as _wall_segment_obbs,
    )

    walls_by_floor: dict[int, list] = {}
    room_walls_cache: dict[str, list] = {}

    def _walls_for_room(rm_obj: RoomSpec) -> list:
        cached = room_walls_cache.get(rm_obj.room_id)
        if cached is not None:
            return cached
        fl_w = walls_by_floor.get(rm_obj.floor_index)
        if fl_w is None:
            fl_w = _wall_segment_obbs(spec.structure, floor_index=rm_obj.floor_index)
            walls_by_floor[rm_obj.floor_index] = fl_w
        filtered = _filter_wall_obbs(fl_w, rm_obj.bounds_xy, pad=0.35)
        room_walls_cache[rm_obj.room_id] = filtered
        return filtered

    for prop in _toposort_props(spec.props):
        room = rooms_by_id[prop.room_id]
        keepout_xy = keepout_by_floor.setdefault(room.floor_index, [])
        placed_xy = placed_by_floor.setdefault(room.floor_index, [])
        prop_rng = _prop_rng(spec.meta.seed, prop.prop_id)
        prim_path = f"/World/Props/{prop.prop_id}"
        allowed_src = prop.allowed_sources or room.allowed_asset_sources or None
        entry = None
        if prop.attributes.get("generated_usd_path"):
            gen_path = Path(str(prop.attributes["generated_usd_path"]))
            if gen_path.exists():
                from sillage.assets.registry import AssetEntry

                entry = AssetEntry(
                    asset_id=prop.asset_id or f"gen3d_{prop.prop_id}",
                    source="gen3d",
                    category=prop.category,
                    usd_path=str(gen_path.resolve()),
                )
        if entry is None:
            entry = registry.find_prop(
                prop.category,
                asset_id=prop.asset_id,
                rng=prop_rng,
                allowed_sources=allowed_src,
            )

        if "fit_scale" in prop.attributes and (
            not entry or entry.asset_id != prop.asset_id
        ):
            raise ValueError(f"Missing measured asset for {prop.prop_id}")
        if "auto_resolve" in spec.meta.tags:
            from sillage.assets.profiles import select

            entry = select(registry, prop, entry, allowed_src, spec.meta.seed)
        is_surface = (
            prop.placement == "on_surface" and prop.parent_prop_id in compiled_parents
        )
        if prop.placement == "on_surface" and not is_surface:
            raise ValueError(f"Unresolved support for {prop.prop_id}")

        # For dynamic pushable cardboard boxes, prefer a clean crisp physical rigid box so S10 can
        # reliably push/collide with predictable inertia rather than complex multi-part static meshes.
        use_box_primitive = (
            entry is None
            or prop.attributes.get("procedural")
            or (
                prop.category == "cardboard_box"
                and prop.physics_mode == "dynamic_pushable"
            )
        )

        if use_box_primitive:
            default_sizes = {
                "cardboard_box": (0.42, 0.38, 0.36),
                "sofa": (2.0, 0.85, 0.80),
                "office_chair": (0.60, 0.60, 0.95),
            }
            sx, sy, sz = prop.attributes.get(
                "size_xyz", default_sizes.get(prop.category, (0.55, 0.55, 0.55))
            )
            if is_surface:
                p_x, p_y, _, yaw, p_bmin, upper = compiled_parents[prop.parent_prop_id]  # type: ignore[index]
                slot = int(prop.attributes.get("surface_slot", 0))
                slot_offsets = [
                    (0.0, 0.0),
                    (-0.26, 0.06),
                    (0.26, -0.05),
                    (-0.16, -0.12),
                    (0.20, 0.12),
                ]
                ox_rel, oy_rel = slot_offsets[slot % len(slot_offsets)]
                p_span_x = max(0.32, upper[0] - p_bmin[0])
                p_span_y = max(0.32, upper[1] - p_bmin[1])
                ox_local = max(-p_span_x * 0.28, min(p_span_x * 0.28, ox_rel))
                oy_local = max(-p_span_y * 0.24, min(p_span_y * 0.24, oy_rel))
                c_y, s_y = math.cos(yaw), math.sin(yaw)
                px = p_x + ox_local * c_y - oy_local * s_y
                py = p_y + ox_local * s_y + oy_local * c_y
                pz = upper[2]
            else:
                from sillage.worldgen.navigation.traversability3d import room_floor_cutouts as _rm_cuts

                px, py, pz, yaw = _compute_prop_pose(
                    prop,
                    room,
                    (sx, sy, sz),
                    prop_rng,
                    placed_xy,
                    keepout_xy,
                    room_cutouts=_rm_cuts(spec, room),
                    room_wall_obbs=_walls_for_room(room),
                )
                sup_key = prop.parent_prop_id or prop.attributes.get("supported_by")
                if prop.attributes.get("snap_to_support") and sup_key and str(sup_key) in compiled_support_z:
                    par_info = compiled_parents.get(str(sup_key))
                    if par_info is None or (
                        par_info[4][0] - sx * 0.5 - 0.25 <= px <= par_info[5][0] + sx * 0.5 + 0.25
                        and par_info[4][1] - sy * 0.5 - 0.25 <= py <= par_info[5][1] + sy * 0.5 + 0.25
                    ):
                        pz = compiled_support_z[str(sup_key)]
            mass = prop.mass_kg if prop.physics_mode == "dynamic_pushable" else None
            if prop.physics_mode == "dynamic_pushable" and mass is None:
                mass = 3.0
            if prop.attributes.get("component_furniture"):
                from sillage.assets.collision_builder import parts

                if mass is not None:
                    raise ValueError("Component furniture requires a fixed base")
                group = UsdGeom.Xform.Define(stage, prim_path)
                group.AddTranslateOp().Set(Gf.Vec3d(px, py, pz))
                group.AddRotateZOp().Set(math.degrees(yaw))
                group.GetPrim().SetCustomDataByKey("origin_z_offset", 0.0)
                for part, (center, size) in enumerate(
                    parts(prop.category, (sx, sy, sz))
                ):
                    _create_box_mesh(
                        stage,
                        prim_path + f"/part_{part}",
                        center=center,
                        size=size,
                        visual_mat=fallback_mat,
                        phys_mat=prop_phys_mat,
                        collider=True,
                    )
            else:
                mat_hint = prop.attributes.get("material_hint")
                chosen_mat = hint_mats.get(
                    mat_hint,
                    rubble_mat
                    if prop.category == "rubble"
                    else box_mat
                    if prop.category == "cardboard_box"
                    else fallback_mat,
                )
                if "sign" in prop.attributes:
                    from .signage import sign_material

                    chosen_mat = sign_material(
                        stage, out_path.parent, prop, (sx, sy, sz)
                    )
                tilt = prop.attributes.get("tilt_deg")
                if prop.attributes.get("exact_center_z"):
                    z_center = pz
                else:
                    z_center = pz + sz / 2.0 + 0.002
                    if tilt:
                        z_center = pz + max(sx, sy, sz) * 0.5 + 0.02
                voronoi_poly = prop.attributes.get("voronoi_poly_xy")
                if prop.attributes.get("shape") == "cylinder" and not voronoi_poly:
                    r_cyl = 0.5 * min(sx, sy)
                    voronoi_poly = [
                        (r_cyl * math.cos(2.0 * math.pi * k / 16), r_cyl * math.sin(2.0 * math.pi * k / 16))
                        for k in range(16)
                    ]
                if voronoi_poly and len(voronoi_poly) >= 3:
                    from sillage.worldgen.damage.fracture_mesh import create_extruded_polygon_mesh

                    mesh = create_extruded_polygon_mesh(
                        stage,
                        prim_path,
                        poly_xy=voronoi_poly,
                        center=(px, py, z_center),
                        thickness_z=sz,
                        yaw_rad=yaw,
                        visual_mat=chosen_mat,
                        phys_mat=prop_phys_mat,
                        collider=not prop.attributes.get("visual_only", False),
                        dynamic_mass_kg=mass,
                    )
                else:
                    mesh = _create_box_mesh(
                        stage,
                        prim_path,
                        center=(px, py, z_center),
                        size=(sx, sy, sz),
                        yaw_rad=yaw,
                        visual_mat=chosen_mat,
                        uv_tile_m=1.0 if "sign" in prop.attributes else 1.5,
                        phys_mat=prop_phys_mat,
                        collider=not prop.attributes.get("visual_only", False),
                        dynamic_mass_kg=mass,
                    )
                mesh.GetPrim().SetCustomDataByKey(
                    "origin_z_offset",
                    0.0 if prop.attributes.get("exact_center_z") else float(sz / 2.0 + 0.002),
                )
                mesh.GetPrim().SetCustomDataByKey("procedural_box", True)
                if tilt:
                    xf_m = UsdGeom.Xformable(mesh)
                    if abs(float(tilt[0])) > 1e-3:
                        xf_m.AddRotateXOp().Set(float(tilt[0]))
                    if abs(float(tilt[1])) > 1e-3:
                        xf_m.AddRotateYOp().Set(float(tilt[1]))
                if prop.attributes.get("baked_matrix"):
                    UsdGeom.Xformable(mesh).MakeMatrixXform().Set(
                        Gf.Matrix4d(*prop.attributes["baked_matrix"])
                    )
            aabb_min = (px - sx / 2.0, py - sy / 2.0, pz)
            aabb_max = (px + sx / 2.0, py + sy / 2.0, pz + sz)
            if prop.attributes.get("slide_m"):
                from .joints import drawer

                if mass is None:
                    raise ValueError("Slider requires a rigid body")
                anchor_prim = (
                    stage.GetPrimAtPath(f"/World/Props/{prop.parent_prop_id}")
                    if prop.parent_prop_id
                    else None
                )
                drawer(
                    stage,
                    prim_path,
                    prop.attributes["slide_m"],
                    anchor_prim=anchor_prim,
                )
            if prop.attributes.get("suspended"):
                if mass is None:
                    raise ValueError("Release requires a rigid body")
                UsdPhysics.RigidBodyAPI(
                    stage.GetPrimAtPath(prim_path)
                ).CreateKinematicEnabledAttr(True)
            used_asset_id = f"procedural/{prop.category}"
        else:
            assert entry is not None
            # GRScenes assets declare upAxis='Y' in USD metadata but their geometry is natively Z-up (+Z = height).
            convert_y_up = not entry.source.startswith("grscenes")
            mpu, up_axis, bmin, bmax = _inspect_referenced_usd(
                entry.usd_path, convert_y_up_to_z=convert_y_up
            )
            raw_sx = max(0.06, bmax[0] - bmin[0])
            raw_sy = max(0.06, bmax[1] - bmin[1])
            raw_sz = max(0.06, bmax[2] - bmin[2])

            if "fit_scale" in prop.attributes:
                fit_scale = float(prop.attributes["fit_scale"])
                if not 0 < fit_scale < math.inf or prop.placement != "explicit":
                    raise ValueError(prop.prop_id)
                # Use exact measured geometry for books, keyboards and other thin objects.
                raw_sx, raw_sy, raw_sz = [hi - lo for lo, hi in zip(bmin, bmax)]
                sx, sy, sz = [q * fit_scale for q in (raw_sx, raw_sy, raw_sz)]
                px, py, pz, yaw = prop.pose_xyz_yaw
                sup_key = prop.parent_prop_id or prop.attributes.get("supported_by")
                if prop.attributes.get("snap_to_support") and sup_key and str(sup_key) in compiled_support_z:
                    par_info = compiled_parents.get(str(sup_key))
                    if par_info is None or (
                        par_info[4][0] - sx * 0.5 - 0.25 <= px <= par_info[5][0] + sx * 0.5 + 0.25
                        and par_info[4][1] - sy * 0.5 - 0.25 <= py <= par_info[5][1] + sy * 0.5 + 0.25
                    ):
                        pz = compiled_support_z[str(sup_key)]
            elif is_surface:
                p_x, p_y, _, p_yaw, p_bmin, p_bmax = compiled_parents[
                    prop.parent_prop_id
                ]  # type: ignore[index]
                max_tabletop_map = {
                    "tv": 0.88,
                    "monitor": 0.50,
                    "laptop": 0.36,
                    "keyboard": 0.42,
                    "lamp": 0.36,
                    "klt_bin": 0.48,
                    "storage_box": 0.46,
                    "plate": 0.26,
                    "book": 0.26,
                    "cup": 0.14,
                    "bottle": 0.22,
                }
                max_tabletop = max_tabletop_map.get(prop.category, 0.30)
                fit_scale = min(1.0, max_tabletop / max(raw_sx, raw_sy, raw_sz))
                sx, sy, sz = raw_sx * fit_scale, raw_sy * fit_scale, raw_sz * fit_scale
                slot = int(prop.attributes.get("surface_slot", 0))
                slot_offsets = [
                    (0.0, 0.0),
                    (-0.26, 0.06),
                    (0.26, -0.05),
                    (-0.16, -0.12),
                    (0.20, 0.12),
                ]
                ox_rel, oy_rel = slot_offsets[slot % len(slot_offsets)]
                p_span_x = max(0.32, p_bmax[0] - p_bmin[0])
                p_span_y = max(0.32, p_bmax[1] - p_bmin[1])
                ox_local = max(-p_span_x * 0.28, min(p_span_x * 0.28, ox_rel))
                oy_local = max(-p_span_y * 0.24, min(p_span_y * 0.24, oy_rel))
                c_y, s_y = math.cos(p_yaw), math.sin(p_yaw)
                px = p_x + ox_local * c_y - oy_local * s_y
                py = p_y + ox_local * s_y + oy_local * c_y
                pz = p_bmax[2]
                yaw = p_yaw
            else:
                # Keep oversized commercial furniture within reasonable proportion of the target room
                (rx0, ry0), (rx1, ry1) = room.bounds_xy
                room_min_span = min(rx1 - rx0, ry1 - ry0)
                max_footprint = max(raw_sx, raw_sy)
                max_ratio = 0.32 if room.room_type == "corridor" else 0.44
                fit_scale = 1.0
                if max_footprint > room_min_span * max_ratio:
                    fit_scale = max(0.35, (room_min_span * max_ratio) / max_footprint)
                if raw_sz * fit_scale > room.ceiling_height * 0.80:
                    fit_scale = min(fit_scale, (room.ceiling_height * 0.80) / raw_sz)
                target_sz = prop.attributes.get("size_xyz")
                if target_sz and len(target_sz) == 3:
                    tx, ty, tz = [max(0.05, float(v)) for v in target_sz]
                    target_scale = min(tx / raw_sx, ty / raw_sy, tz / raw_sz)
                    if target_scale > 0.0:
                        fit_scale = min(fit_scale, target_scale)

                min_dim = 0.05 if target_sz else 0.15
                sx = max(min_dim, raw_sx * fit_scale)
                sy = max(min_dim, raw_sy * fit_scale)
                sz = max(min_dim, raw_sz * fit_scale)
                from sillage.worldgen.navigation.traversability3d import room_floor_cutouts as _rm_cuts

                px, py, pz, yaw = _compute_prop_pose(
                    prop,
                    room,
                    (sx, sy, sz),
                    prop_rng,
                    placed_xy,
                    keepout_xy,
                    room_cutouts=_rm_cuts(spec, room),
                    room_wall_obbs=_walls_for_room(room),
                )
                sup_key = prop.parent_prop_id or prop.attributes.get("supported_by")
                if sup_key and str(sup_key) in compiled_support_z:
                    par_info = compiled_parents.get(str(sup_key))
                    if par_info is None or (
                        par_info[4][0] - sx * 0.5 - 0.25 <= px <= par_info[5][0] + sx * 0.5 + 0.25
                        and par_info[4][1] - sy * 0.5 - 0.25 <= py <= par_info[5][1] + sy * 0.5 + 0.25
                    ):
                        pz = compiled_support_z[str(sup_key)]

                if (
                    prop.category == "conference_table"
                    and raw_sx > raw_sy
                    and "auto_resolve" in spec.meta.tags
                ):
                    yaw += math.pi / 2
                # Hard stability guard: auto-align elongated wall furniture flush with its nearest wall
                # and strictly clamp world footprint inside the room interior so zero props poke through walls!
                if not sup_key:
                    c_a, s_a = abs(math.cos(yaw)), abs(math.sin(yaw))
                    world_hx = 0.5 * (sx * c_a + sy * s_a)
                    world_hy = 0.5 * (sx * s_a + sy * c_a)
                    if room.room_type != "corridor" and max(sx, sy) > min(sx, sy) * 1.25:
                        near_ew = min(abs(px - rx0), abs(px - rx1)) < 1.15
                        near_ns = min(abs(py - ry0), abs(py - ry1)) < 1.15
                        if near_ew and not near_ns and world_hx > world_hy:
                            yaw += math.pi * 0.5
                            world_hx, world_hy = world_hy, world_hx
                        elif near_ns and not near_ew and world_hy > world_hx:
                            yaw += math.pi * 0.5
                            world_hx, world_hy = world_hy, world_hx

                    wall_clear = WALL_THICKNESS * 0.5 + 0.08
                    min_px = rx0 + world_hx + wall_clear
                    max_px = rx1 - world_hx - wall_clear
                    min_py = ry0 + world_hy + wall_clear
                    max_py = ry1 - world_hy - wall_clear
                    if min_px <= max_px:
                        px = max(min_px, min(max_px, px))
                    else:
                        px = (rx0 + rx1) * 0.5
                    if min_py <= max_py:
                        py = max(min_py, min(max_py, py))
                    else:
                        py = (ry0 + ry1) * 0.5

            # Ground-snap so lowest vertex sits cleanly on room floor or parent surface
            cx_local = ((bmin[0] + bmax[0]) / 2.0) * fit_scale
            cy_local = ((bmin[1] + bmax[1]) / 2.0) * fit_scale
            z_offset = -bmin[2] * fit_scale + 0.004

            tilt = prop.attributes.get("tilt_deg")
            xf = UsdGeom.Xform.Define(stage, prim_path)
            xf.GetPrim().SetCustomDataByKey("origin_z_offset", 0.0)
            xf.GetPrim().SetCustomDataByKey("procedural_box", False)
            if prop.attributes.get("baked_matrix"):
                xf.MakeMatrixXform().Set(Gf.Matrix4d(*prop.attributes["baked_matrix"]))
            else:
                z_spawn = pz + (max(sx, sy, sz) * 0.25 if tilt else 0.0)
                xf.AddTranslateOp().Set(Gf.Vec3d(px, py, z_spawn))
                xf.AddRotateZOp().Set(math.degrees(yaw))
                if tilt:
                    if abs(float(tilt[0])) > 1e-3:
                        xf.AddRotateXOp().Set(float(tilt[0]))
                    if abs(float(tilt[1])) > 1e-3:
                        xf.AddRotateYOp().Set(float(tilt[1]))

            norm_xf = UsdGeom.Xform.Define(stage, f"{prim_path}/Normalize")
            norm_xf.AddTranslateOp().Set(Gf.Vec3d(-cx_local, -cy_local, z_offset))
            needs_y_to_z = convert_y_up and (str(up_axis).upper() == "Y")
            if needs_y_to_z:
                norm_xf.AddRotateXOp().Set(90.0)
            total_scale = mpu * fit_scale
            if abs(total_scale - 1.0) > 1e-4:
                norm_xf.AddScaleOp().Set(
                    Gf.Vec3f(total_scale, total_scale, total_scale)
                )
            ref_prim = stage.DefinePrim(f"{prim_path}/Normalize/Asset")
            ref_prim.GetReferences().AddReference(entry.usd_path)

            # For dynamic external USD assets, attach a clean bounding-box collision proxy
            # so PhysX dynamic rigid bodies never fall through floors (triangle meshes are static-only).
            if prop.physics_mode == "dynamic_pushable":
                UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
                UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(
                    float(prop.mass_kg or 6.0)
                )
            ensure_collision(
                stage,
                xf.GetPrim(),
                prop,
                (raw_sx * fit_scale, raw_sy * fit_scale, raw_sz * fit_scale),
                prop_phys_mat,
            )

            aabb_min = (px - sx / 2.0, py - sy / 2.0, pz)
            aabb_max = (px + sx / 2.0, py + sy / 2.0, pz + sz)
            used_asset_id = entry.asset_id

        if not is_surface:
            placed_xy.append(
                (
                    px,
                    py,
                    max(aabb_max[0] - aabb_min[0], aabb_max[1] - aabb_min[1]) * 0.5,
                )
            )
        compiled_parents[prop.prop_id] = (px, py, pz, yaw, aabb_min, aabb_max)
        if not use_box_primitive and entry is not None:
            compiled_support_z[prop.prop_id] = _read_asset_support_top_z(
                entry.usd_path, fit_scale, bmin, pz, aabb_max[2]
            )
        else:
            cfg_top = prop.attributes.get("support_top_z")
            if cfg_top is not None and (pz - 0.05 <= float(cfg_top) <= aabb_max[2] + 0.15):
                compiled_support_z[prop.prop_id] = float(cfg_top)
            else:
                compiled_support_z[prop.prop_id] = float(aabb_max[2])
        half_yaw = yaw / 2.0
        gt_attrs = dict(prop.attributes)
        needs_obb_meta = bool(
            (gt_attrs.get("tilt_deg") or gt_attrs.get("exact_center_z") or abs(yaw) > 1e-3)
            and not gt_attrs.get("baked_matrix")
        )
        if needs_obb_meta:
            compiled_prim = stage.GetPrimAtPath(prim_path)
            if compiled_prim and compiled_prim.IsValid():
                c_mat = UsdGeom.Xformable(compiled_prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
                flat = [float(c_mat[r][c]) for r in range(4) for c in range(4)]
                gt_attrs["compiled_matrix"] = flat
                if use_box_primitive:
                    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
                    gt_attrs.setdefault("local_bounds", [[-hx, -hy, -hz], [hx, hy, hz]])
                    wc = [
                        c_mat.Transform(Gf.Vec3d(lx, ly, lz))
                        for lx in (-hx, hx)
                        for ly in (-hy, hy)
                        for lz in (-hz, hz)
                    ]
                    aabb_min = (min(p[0] for p in wc), min(p[1] for p in wc), min(p[2] for p in wc))
                    aabb_max = (max(p[0] for p in wc), max(p[1] for p in wc), max(p[2] for p in wc))
        gt_objects.append(
            ObjectGroundTruth(
                object_id=prop.prop_id,
                prim_path=prim_path,
                asset_id=used_asset_id,
                category=prop.category,
                room_id=prop.room_id,
                pose_xyz=(round(px, 4), round(py, 4), round(pz, 4)),
                quat_wxyz=(
                    round(math.cos(half_yaw), 5),
                    0.0,
                    0.0,
                    round(math.sin(half_yaw), 5),
                ),
                canonical_front_w=(
                    round(math.cos(yaw), 5),
                    round(math.sin(yaw), 5),
                    0.0,
                ),
                aabb_min=tuple(round(v, 4) for v in aabb_min),
                aabb_max=tuple(round(v, 4) for v in aabb_max),
                physics_mode=prop.physics_mode,
                attributes=gt_attrs,
            )
        )

    stage.GetRootLayer().Save()
    return gt_objects
