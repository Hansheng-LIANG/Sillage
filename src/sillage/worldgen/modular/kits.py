"""Parametric RoomZoneKit furnishing plugins shared across modular buildings.

Each kit adapts to any placed room's actual `(width, depth)`, door side, and
exterior window sides so furniture never blocks doorways, signs never cross
windows, and both `normal` and `cluttered` states remain physically settled.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable

from sillage.authoring.world_builder import WorldBuilder
from sillage.worldgen.rng import entity_rng
from sillage.worldgen.room_furnisher import furnishing_group

from .geometry_utils import door_sweep_clearance_ok, footprint_inside_polygon
from .styles import BuildingStyleSpec


def _safe_catalog_lookup(choose: Callable | None, category: str, size: tuple[float, float, float]):
    if choose is None:
        return []
    return choose(category, size)


def _kit_placer(
    w: WorldBuilder,
    choose: Callable | None,
    room_id: str,
    prefix: str,
    origin_xyz: tuple[float, float, float],
    yaw_deg: float,
    variant: int,
    *,
    room_polygon: list[tuple[float, float]] | None = None,
    door_openings: list[Any] | None = None,
    group_id: str | None = None,
):
    """Wrap furnishing_group with graceful procedural fallback and optional polygon/door-sweep validation.

    Decouples semantic grouping (`group_id`) from physical support (`supported_by` / `parent_prop_id`).
    """
    ox, oy, oz = origin_xyz
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)

    def _validate_footprint(xyz, size, rotation, support) -> bool:
        if support is not None:
            return True
        if room_polygon is None and not door_openings:
            return True
        u, v, _ = xyz
        wx = ox + c * u - s * v
        wy = oy + s * u + c * v
        wyaw = yaw + math.radians(rotation or 0.0)
        sx, sy = float(size[0]), float(size[1])
        if room_polygon is not None and not footprint_inside_polygon(
            room_polygon, wx, wy, sx, sy, wyaw, wall_margin_m=0.02
        ):
            return False
        if door_openings and not door_sweep_clearance_ok(
            door_openings, room_id, wx, wy, sx, sy, wyaw, extra_margin_m=0.04
        ):
            return False
        return True

    if choose is not None:
        raw_put = furnishing_group(w, choose, room_id, prefix, (ox, oy, yaw_deg), variant)

        def put(name, category, xyz, size, material=None, **kw):
            if not _validate_footprint(xyz, size, kw.get("rotation", 0), kw.get("support")):
                return None
            lx, ly, lz = xyz
            if material is None and not _safe_catalog_lookup(choose, category, tuple(size)):
                material = "frost"
            if kw.get("support"):
                kw.setdefault("snap_to_support", True)
            prop = raw_put(name, category, (lx, ly, oz + lz), size, material=material, **kw)
            if prop is not None and group_id is not None:
                prop.group_id = group_id
            return prop

        return put

    # Offline deterministic procedural fallback (when no external asset catalog is mounted)
    def put_offline(
        name,
        category,
        xyz,
        size,
        material=None,
        rotation=0,
        support=None,
        mass=None,
        selection=None,
        **attrs,
    ):
        if not _validate_footprint(xyz, size, rotation, support):
            return None
        u, v, lz = xyz
        pos = (ox + c * u - s * v, oy + s * u + c * v, oz + lz)
        mat = material or "frost"
        attrs.update(material_hint=mat, procedural=True, size_xyz=list(size))
        if support:
            attrs["supported_by"] = f"{prefix}_{support}"
            attrs.setdefault("snap_to_support", True)
        return w.add_object(
            f"{prefix}_{name}",
            room_id,
            category,
            asset_id=None,
            placement="explicit",
            group_id=group_id or prefix,
            pose_xyz_yaw=(*pos, yaw + math.radians(rotation)),
            physics_mode="dynamic_pushable" if mass else "static",
            mass_kg=mass,
            attributes=attrs,
        )

    return put_offline


def _door_yaw_deg(door_side: str) -> float:
    """Rotate room-local frame so local -Y always faces the room's corridor doorway."""
    return {"S": 0.0, "N": 180.0, "E": 90.0, "W": -90.0}[door_side]


def _local_extents(bounds_xy: tuple[tuple[float, float], tuple[float, float]], door_side: str) -> tuple[float, float]:
    """Return `(span_x, span_y)` in the room-local frame where -Y is the doorway wall."""
    (x0, y0), (x1, y1) = bounds_xy
    wx, wy = x1 - x0, y1 - y0
    return (wx, wy) if door_side in ("S", "N") else (wy, wx)


def _add_semantic_anchor(
    w: WorldBuilder,
    anchor_id: str,
    room_id: str,
    origin_xyz: tuple[float, float, float],
    yaw_deg: float,
    local_xy: tuple[float, float],
    local_yaw_deg: float = 0.0,
) -> None:
    ox, oy, oz = origin_xyz
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    u, v = local_xy
    wx = ox + c * u - s * v
    wy = oy + s * u + c * v
    w.anchor(anchor_id, room_id, (round(wx, 4), round(wy, 4), float(oz)), yaw=rad + math.radians(local_yaw_deg))


def furnish_module(
    w: WorldBuilder,
    choose: Callable | None,
    *,
    room_id: str,
    kit: str,
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    elevation_z: float,
    door_side: str,
    window_sides: set[str],
    style: BuildingStyleSpec,
    state: str,
    seed: int,
    floor_index: int,
    room_label: str,
    room_polygon: list[tuple[float, float]] | None = None,
    door_openings: list[Any] | None = None,
) -> dict[str, list[float]]:
    """Populate one placed room module and return dynamic chair impulse vectors for probing."""
    rng = entity_rng(seed, "furnish_module", f"{room_id}:{kit}")
    cluttered = state == "cluttered"
    (x0, y0), (x1, y1) = bounds_xy
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    origin = (cx, cy, elevation_z)
    yaw_deg = _door_yaw_deg(door_side)
    sx, sy = _local_extents(bounds_xy, door_side)
    hx, hy = sx * 0.5, sy * 0.5
    put = _kit_placer(
        w,
        choose,
        room_id,
        room_id,
        origin,
        yaw_deg,
        variant=rng.randint(0, 7),
        room_polygon=room_polygon,
        door_openings=door_openings,
    )
    impulses: dict[str, list[float]] = {}

    wood = style.furniture_wood
    body = style.furniture_body
    accent = style.accent_material
    textile = style.textile_material
    sign_color = style.sign_primary_hex
    sign_paper = style.sign_paper_hex

    def _world_impulse(local_vec: tuple[float, float, float]) -> list[float]:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        ix, iy, iz = local_vec
        return [round(c * ix - s * iy, 3), round(s * ix + c * iy, 3), round(iz, 3)]

    # Pick a solid side wall (local -X or +X) that does not have an exterior window for wall signage
    side_map = {
        "S": ("W", "E", "N"),
        "N": ("E", "W", "S"),
        "E": ("S", "N", "W"),
        "W": ("N", "S", "E"),
    }[door_side]
    left_world, right_world, back_world = side_map
    sign_x_side = -1.0 if left_world not in window_sides else (1.0 if right_world not in window_sides else None)

    if kit == "office_lobby_kit":
        # Reception counter facing doorway (-Y), waiting sofa on side, building directory sign
        put("counter", "counter", (0.35, 0.72, 0.0), (1.96, 0.64, 0.96), wood)
        put("top", "worktop", (0.35, 0.72, 0.96), (2.02, 0.68, 0.045), body, support="counter")
        put("mon", "monitor", (-0.05, 0.76, 1.005), (0.50, 0.18, 0.42), rotation=0, support="top")
        put("phone", "telephone", (0.72, 0.76, 1.005), (0.22, 0.20, 0.14), support="top")
        put("plant_l", "plant", (-hx + 0.50, hy - 0.52, 0.0), (0.44, 0.44, 1.38))
        put("plant_r", "plant", (hx - 0.50, hy - 0.52, 0.0), (0.44, 0.44, 1.38))
        put("sofa", "couch", (-hx + 0.56, -0.45, 0.0), (0.86, 1.75, 0.86), rotation=0)
        put("ctable", "coffee_table", (-hx + 1.48, -0.45, 0.38), (0.54, 1.02, 0.045), wood)
        put("ctleg1", "leg", (-hx + 1.48, -0.82, 0.0), (0.40, 0.05, 0.38), "steel")
        put("ctleg2", "leg", (-hx + 1.48, -0.08, 0.0), (0.40, 0.05, 0.38), "steel")
        put("bin", "trashcan", (hx - 0.42, -hy + 0.60, 0.0), (0.30, 0.30, 0.50))
        if sign_x_side is not None:
            put(
                "dir_sign",
                "sign",
                (sign_x_side * (hx - 0.09), 0.30, 1.62),
                (0.012, 1.35, 0.72),
                "frost",
                sign={
                    "title": f"{room_label}  ·  楼层导览",
                    "color": sign_color,
                    "paper": sign_paper,
                    "lines": ["1F  门厅接待 · 开放办公 · 实验室", "2F+ 研发工位 · 会议室 · 课题组", "请刷工牌进入办公与实验区"],
                },
            )
        if cluttered:
            put("parcel", "box", (0.95, -0.25, 0.0), (0.40, 0.32, 0.28), rotation=14)
            put("brochure", "book", (-hx + 1.48, -0.35, 0.425), (0.22, 0.29, 0.03), support="ctable", rotation=12)
            put("cup", "cup", (0.42, 0.64, 1.005), (0.10, 0.10, 0.12), support="top")
        _add_semantic_anchor(w, f"poi_{room_id}_desk", room_id, origin, yaw_deg, (0.0, -0.55), 90.0)
        _add_semantic_anchor(w, f"poi_{room_id}_lounge", room_id, origin, yaw_deg, (-hx + 1.45, -1.25), 0.0)

    elif kit == "office_workstations_kit":
        # 2x2 back-to-back workstations with acoustic screen + 4 dynamic chairs + bookshelf
        desk_w = max(2.10, min(2.50, sx - 2.00))
        desk_d = 1.36
        put("top", "desk", (0.0, 0.25, 0.72), (desk_w, desk_d, 0.048), wood)
        put("ped_l", "cabinet", (-desk_w * 0.38, 0.25, 0.0), (0.38, 1.12, 0.72), body)
        put("ped_r", "cabinet", (desk_w * 0.38, 0.25, 0.0), (0.38, 1.12, 0.72), body)
        put("divider", "panel", (0.0, 0.25, 0.768), (desk_w - 0.08, 0.045, 0.42), accent, support="top")
        col_xs = (-desk_w * 0.28, desk_w * 0.28)
        for idx, cx_l in enumerate(col_xs):
            # South side facing +Y
            put(f"mon_s{idx}", "monitor", (cx_l, 0.05, 0.768), (0.46, 0.16, 0.38), rotation=0, support="top")
            put(f"key_s{idx}", "keyboard", (cx_l, -0.22, 0.768), (0.40, 0.15, 0.03), rotation=0, support="top")
            pull_s = -0.15 if (cluttered and idx == 0) else 0.0
            rot_s = 10 if (cluttered and idx == 0) else 0
            put(
                f"seat_s{idx}",
                "chair",
                (cx_l, 0.25 - desk_d * 0.5 - 0.36 + pull_s, 0.002),
                (0.465, 0.464, 0.865),
                mass=5.5,
                rotation=90 + rot_s,
            )
            impulses[f"{room_id}_seat_s{idx}"] = _world_impulse((0.0, -6.0, 0.0))
            # North side facing -Y
            put(f"mon_n{idx}", "monitor", (cx_l, 0.45, 0.768), (0.46, 0.16, 0.38), rotation=180, support="top")
            put(f"key_n{idx}", "keyboard", (cx_l, 0.72, 0.768), (0.40, 0.15, 0.03), rotation=180, support="top")
            pull_n = 0.15 if (cluttered and idx == 1) else 0.0
            rot_n = -12 if (cluttered and idx == 1) else 0
            put(
                f"seat_n{idx}",
                "chair",
                (cx_l, 0.25 + desk_d * 0.5 + 0.36 + pull_n, 0.002),
                (0.465, 0.464, 0.865),
                mass=5.5,
                rotation=-90 + rot_n,
            )
            impulses[f"{room_id}_seat_n{idx}"] = _world_impulse((0.0, 6.0, 0.0))
        # Tall bookshelf against solid side wall (high-COM candidate for P3 disaster!)
        shelf_x = (sign_x_side or 1.0) * (hx - 0.30)
        shelf_rot = 0 if shelf_x > 0 else 180
        put("bookshelf", "bookshelf", (shelf_x, 0.55, 0.0), (0.38, 1.32, 1.88), rotation=shelf_rot)
        put("file_cab", "cabinet", (shelf_x, -0.85, 0.0), (0.44, 1.15, 0.96), wood)
        put("cab_book", "book", (shelf_x, -0.85, 0.96), (0.24, 0.30, 0.04), support="file_cab")
        put("bin", "trashcan", (-shelf_x * 0.88, hy - 0.45, 0.0), (0.30, 0.30, 0.48))
        put("plant", "plant", (-shelf_x * 0.85, -hy + 0.55, 0.0), (0.44, 0.44, 1.32))
        if cluttered:
            put("mug0", "cup", (col_xs[0] - 0.36, -0.22, 0.768), (0.10, 0.10, 0.12), support="top")
            put("notes0", "book", (0.0, 0.74, 0.768), (0.20, 0.26, 0.032), support="top", rotation=0)
            put("bottle0", "bottle", (col_xs[1] + 0.36, -0.22, 0.768), (0.085, 0.085, 0.21), support="top")
            put("bag", "backpack", (col_xs[0] - 0.48, 0.25 - desk_d * 0.5 - 0.38, 0.0), (0.36, 0.28, 0.46), rotation=18)
        _add_semantic_anchor(w, f"poi_{room_id}_ws1", room_id, origin, yaw_deg, (col_xs[0], -hy + 0.95), 90.0)
        _add_semantic_anchor(w, f"poi_{room_id}_ws2", room_id, origin, yaw_deg, (col_xs[1], hy - 0.65), -90.0)

    elif kit == "office_meeting_kit":
        # 2x3 conference table + display whiteboard + 6 dynamic chairs
        tbl_w = max(2.00, min(2.40, sx - 2.00))
        tbl_d = 1.14
        put("top", "table", (0.0, 0.20, 0.704), (tbl_w, tbl_d, 0.056), wood)
        put("leg_l", "pedestal", (-tbl_w * 0.32, 0.20, 0.0), (0.18, 0.48, 0.704), "steel")
        put("leg_r", "pedestal", (tbl_w * 0.32, 0.20, 0.0), (0.18, 0.48, 0.704), "steel")
        cols = (-tbl_w * 0.32, 0.0, tbl_w * 0.32) if tbl_w >= 2.0 else (-tbl_w * 0.26, tbl_w * 0.26)
        for i, cx_l in enumerate(cols):
            pull_s = -0.14 if (cluttered and i == 0) else 0.0
            put(f"seat_s{i}", "chair", (cx_l, 0.20 - tbl_d * 0.5 - 0.35 + pull_s, 0.002), (0.48, 0.48, 0.90), mass=5.5, rotation=90)
            impulses[f"{room_id}_seat_s{i}"] = _world_impulse((0.0, -6.0, 0.0))
            pull_n = 0.14 if (cluttered and i == len(cols) - 1) else 0.0
            put(f"seat_n{i}", "chair", (cx_l, 0.20 + tbl_d * 0.5 + 0.35 + pull_n, 0.002), (0.48, 0.48, 0.90), mass=5.5, rotation=-90)
            impulses[f"{room_id}_seat_n{i}"] = _world_impulse((0.0, 6.0, 0.0))
        if sign_x_side is not None:
            put("screen_frame", "cabinet", (sign_x_side * (hx - 0.06), 0.20, 1.08), (0.04, 1.92, 1.12), "steel")
            put(
                "whiteboard",
                "sign",
                (sign_x_side * (hx - 0.09), 0.20, 1.12),
                (0.01, 1.82, 1.02),
                "frost",
                sign={
                    "title": f"{room_label}  ·  项目评审",
                    "color": sign_color,
                    "paper": sign_paper,
                    "lines": ["01  模块化多层建筑架构", "02  长期日程行人交互", "03  因果灾变物理烘焙"],
                },
            )
        put("side_cab", "cabinet", (-(sign_x_side or 1.0) * (hx - 0.32), 0.20, 0.0), (0.44, 1.25, 0.86), wood)
        put("plant", "plant", (hx - 0.50, -hy + 0.52, 0.0), (0.44, 0.44, 1.35))
        if cluttered:
            put("lap1", "laptop", (cols[0], 0.02, 0.76), (0.36, 0.28, 0.24), support="top", rotation=0)
            put("cup1", "cup", (cols[-1], 0.36, 0.76), (0.10, 0.10, 0.12), support="top")
            put("notes", "book", (0.0, 0.20, 0.76), (0.22, 0.29, 0.032), support="top", rotation=12)
        _add_semantic_anchor(w, f"poi_{room_id}_meet", room_id, origin, yaw_deg, (0.0, -hy + 0.85), 90.0)

    elif kit == "lab_wet_bench_kit":
        # Central lab island bench + fume hood + reagent rack + microscope + dynamic chairs
        b_w = max(2.05, min(2.40, sx - 2.10))
        b_d = 1.30
        put("bench_top", "desk", (0.0, 0.20, 0.80), (b_w, b_d, 0.05), "steel")
        put("bleg_nw", "cabinet", (-b_w * 0.38, 0.20 + b_d * 0.30, 0.0), (0.40, 0.36, 0.80), body)
        put("bleg_sw", "cabinet", (-b_w * 0.38, 0.20 - b_d * 0.30, 0.0), (0.40, 0.36, 0.80), body)
        put("bleg_ne", "cabinet", (b_w * 0.38, 0.20 + b_d * 0.30, 0.0), (0.40, 0.36, 0.80), body)
        put("bleg_se", "cabinet", (b_w * 0.38, 0.20 - b_d * 0.30, 0.0), (0.40, 0.36, 0.80), body)
        put("rack_l", "post", (-b_w * 0.42, 0.20, 0.85), (0.04, 0.04, 0.68), "steel", support="bench_top")
        put("rack_r", "post", (b_w * 0.42, 0.20, 0.85), (0.04, 0.04, 0.68), "steel", support="bench_top")
        put("rshelf", "panel", (0.0, 0.20, 1.22), (b_w * 0.82, 0.26, 0.03), body)
        for bi, bx in enumerate((-0.55, -0.18, 0.22, 0.58)):
            if abs(bx) < b_w * 0.38:
                put(f"rb{bi}", "bottle", (bx, 0.20, 1.25), (0.085, 0.085, 0.21), support="rshelf", selection=bi * 2)
        # Microscope assembly
        put("micro_base", "cabinet", (-0.42, -0.18, 0.85), (0.24, 0.26, 0.05), body, support="bench_top")
        put("micro_arm", "post", (-0.42, -0.10, 0.90), (0.05, 0.05, 0.28), "steel", support="micro_base")
        put("micro_head", "cabinet", (-0.42, -0.12, 1.18), (0.12, 0.14, 0.08), body, support="micro_arm")
        put("lab_lap", "laptop", (0.42, -0.18, 0.85), (0.36, 0.28, 0.24), support="bench_top", rotation=0)
        for i, cx_l in enumerate((-b_w * 0.26, b_w * 0.26)):
            pull = -0.15 if (cluttered and i == 0) else 0.0
            put(f"seat_s{i}", "chair", (cx_l, 0.20 - b_d * 0.5 - 0.35 + pull, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
            impulses[f"{room_id}_seat_s{i}"] = _world_impulse((0.0, -6.0, 0.0))
            put(f"seat_n{i}", "chair", (cx_l, 0.20 + b_d * 0.5 + 0.35, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
            impulses[f"{room_id}_seat_n{i}"] = _world_impulse((0.0, 6.0, 0.0))
        # Fume hood on solid side wall + reagent shelf
        fw_x = (sign_x_side or -1.0) * (hx - 0.44)
        put("fh_base", "cabinet", (fw_x, 0.35, 0.0), (0.76, 1.56, 0.88), body)
        put("fh_deck", "worktop", (fw_x, 0.35, 0.88), (0.74, 1.54, 0.04), "steel", support="fh_base")
        put("fh_hood", "cabinet", (fw_x, 0.35, 2.12), (0.76, 1.56, 0.42), body)
        put("fh_flask", "bottle", (fw_x, 0.35, 0.92), (0.09, 0.09, 0.22), support="fh_deck")
        put("reag_shelf", "shelf", (-fw_x, 0.35, 0.0), (0.48, 1.38, 1.88), rotation=0 if -fw_x > 0 else 180)
        put("bin", "trashcan", (-fw_x, -hy + 0.55, 0.0), (0.32, 0.32, 0.54))
        if cluttered:
            put("beaker", "cup", (0.05, -0.22, 0.85), (0.10, 0.10, 0.13), support="bench_top")
            put("logbook", "book", (0.55, 0.55, 0.85), (0.20, 0.26, 0.03), support="bench_top", rotation=8)
            put("sample_box", "box", (fw_x * 0.8, -1.05, 0.0), (0.38, 0.30, 0.26), rotation=12)
        _add_semantic_anchor(w, f"poi_{room_id}_bench", room_id, origin, yaw_deg, (0.0, -hy + 0.85), 90.0)

    elif kit == "office_exec_kit":
        # Executive desk + chair + tall bookcase + guest armchair
        put("desk", "desk", (0.0, 0.55, 0.72), (1.75, 0.82, 0.048), wood)
        put("ped_l", "cabinet", (-0.65, 0.55, 0.0), (0.42, 0.68, 0.72), body)
        put("ped_r", "cabinet", (0.65, 0.55, 0.0), (0.42, 0.68, 0.72), body)
        put("mon", "monitor", (0.0, 0.42, 0.768), (0.54, 0.18, 0.42), rotation=180, support="desk")
        put("key", "keyboard", (0.0, 0.72, 0.768), (0.44, 0.16, 0.03), rotation=180, support="desk")
        pull = 0.14 if cluttered else 0.0
        put("seat", "chair", (0.0, 1.32 + pull, 0.002), (0.50, 0.50, 0.92), mass=6.0, rotation=-90)
        impulses[f"{room_id}_seat"] = _world_impulse((0.0, 6.0, 0.0))
        put("gseat", "chair", (-0.38, -0.22, 0.002), (0.48, 0.48, 0.88), mass=5.5, rotation=90)
        impulses[f"{room_id}_gseat"] = _world_impulse((0.0, -6.0, 0.0))
        bx = (sign_x_side or 1.0) * (hx - 0.30)
        put("bookshelf", "bookshelf", (bx, 0.35, 0.0), (0.40, 1.35, 1.90), rotation=0 if bx > 0 else 180)
        put("plant", "plant", (-bx * 0.85, hy - 0.52, 0.0), (0.46, 0.46, 1.42))
        put("bin", "trashcan", (-bx * 0.88, -hy + 0.55, 0.0), (0.30, 0.30, 0.48))
        if cluttered:
            put("cup", "cup", (0.48, 0.62, 0.768), (0.10, 0.10, 0.12), support="desk")
            put("folder", "book", (-0.52, 0.60, 0.768), (0.22, 0.29, 0.035), support="desk", rotation=-14)
        _add_semantic_anchor(w, f"poi_{room_id}_exec", room_id, origin, yaw_deg, (0.0, -0.95), 90.0)

    elif kit == "office_break_kit":
        # Pantry counter + clean procedural fridge + water dispenser + lounge table
        px = (sign_x_side or 1.0) * (hx - 0.40)
        put("counter", "counter", (px, -0.15, 0.0), (0.68, 2.05, 0.86), wood)
        put("worktop", "worktop", (px, -0.15, 0.86), (0.70, 2.10, 0.045), body, support="counter")
        put("coffee", "coffeemaker", (px, -0.55, 0.905), (0.32, 0.34, 0.38), support="worktop")
        put("micro", "microwave", (px, 0.28, 0.905), (0.38, 0.52, 0.32), support="worktop", rotation=0 if px > 0 else 180)
        put("fridge", "refrigerator", (px, 1.38, 0.0), (0.68, 0.70, 1.82), body)
        put("disp_body", "cabinet", (px, -1.48, 0.0), (0.38, 0.38, 1.02), body)
        put("disp_jug", "bottle", (px, -1.48, 1.02), (0.26, 0.26, 0.46), "glass", support="disp_body")
        put("lounge_tbl", "table", (-px * 0.55, 0.25, 0.70), (0.84, 1.15, 0.048), wood)
        put("lounge_ped", "pedestal", (-px * 0.55, 0.25, 0.0), (0.30, 0.52, 0.70), "steel")
        put("seat1", "chair", (-px * 0.55, -0.68, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        put("seat2", "chair", (-px * 0.55, 1.18, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
        impulses[f"{room_id}_seat1"] = _world_impulse((0.0, -6.0, 0.0))
        impulses[f"{room_id}_seat2"] = _world_impulse((0.0, 6.0, 0.0))
        put("bin", "trashcan", (-px * 0.85, -hy + 0.52, 0.0), (0.30, 0.30, 0.52))
        if cluttered:
            put("cup1", "cup", (-px * 0.55, 0.05, 0.748), (0.10, 0.10, 0.12), support="lounge_tbl")
            put("plate1", "plate", (-px * 0.55, 0.42, 0.748), (0.22, 0.22, 0.036), support="lounge_tbl")
            put("bottle1", "bottle", (px, -0.10, 0.905), (0.085, 0.085, 0.21), support="worktop")
        _add_semantic_anchor(w, f"poi_{room_id}_water", room_id, origin, yaw_deg, (0.0, -1.15), 0.0)

    elif kit == "dorm_lobby_kit":
        # Duty desk + parcel shelf + notice board + waiting bench
        put("duty_desk", "counter", (-hx + 0.65, 0.35, 0.0), (0.72, 1.85, 0.92), wood)
        put("duty_top", "worktop", (-hx + 0.65, 0.35, 0.92), (0.76, 1.90, 0.045), body, support="duty_desk")
        put("mon", "monitor", (-hx + 0.68, 0.65, 0.965), (0.18, 0.50, 0.40), rotation=0, support="duty_top")
        put("parcel_rack", "shelf", (hx - 0.36, 0.45, 0.0), (0.48, 1.55, 1.82), rotation=0)
        put("plant", "plant", (hx - 0.52, -hy + 0.55, 0.0), (0.45, 0.45, 1.36))
        put("bin", "trashcan", (-hx + 0.55, -hy + 0.55, 0.0), (0.32, 0.32, 0.52))
        if sign_x_side is not None:
            put(
                "notice",
                "sign",
                (sign_x_side * (hx - 0.09), 0.20, 1.62),
                (0.012, 1.32, 0.68),
                "frost",
                sign={
                    "title": f"{room_label}  ·  住宿公约",
                    "color": sign_color,
                    "paper": sign_paper,
                    "lines": ["23:00  熄灯门禁 · 刷卡出入", "严禁使用违规大功率电器", "快递包裹请凭校园卡领取"],
                },
            )
        if cluttered:
            put("pbox1", "box", (hx - 0.95, 0.35, 0.0), (0.40, 0.32, 0.28), rotation=12)
            put("pbox2", "box", (hx - 0.92, 0.85, 0.0), (0.36, 0.30, 0.24), rotation=-15)
            put("log", "book", (-hx + 0.65, 0.0, 0.965), (0.22, 0.28, 0.03), support="duty_top")
        _add_semantic_anchor(w, f"poi_{room_id}_entry", room_id, origin, yaw_deg, (0.0, -0.55), 90.0)

    elif kit == "dorm_quad_kit":
        # 4 loft-bed + desk stations (2 on West wall, 2 on East wall) with clear central aisle
        bed_w = 0.94
        bed_l = min(1.94, (sy - 1.15) * 0.48)
        y_offsets = (-hy + 0.72 + bed_l * 0.5, hy - 0.32 - bed_l * 0.5)
        bed_colors = (textile, accent, "linen", "sage")
        s_idx = 0
        for side_sign in (-1.0, 1.0):
            bx = side_sign * (hx - bed_w * 0.5 - 0.05)
            chair_x = side_sign * (hx - bed_w - 0.44)
            chair_rot = 180 if side_sign < 0 else 0
            for by in y_offsets:
                tag = f"s{s_idx}"
                # Loft bed posts + upper mattress + lower study desk + wardrobe column
                put(f"{tag}_desk", "desk", (bx, by - bed_l * 0.14, 0.72), (0.64, bed_l * 0.64, 0.042), wood)
                put(f"{tag}_wardrobe", "cabinet", (bx, by + bed_l * 0.34, 0.0), (0.62, bed_l * 0.28, 1.56), wood)
                put(f"{tag}_frame", "panel", (bx, by, 1.56), (bed_w, bed_l, 0.06), "steel")
                put(f"{tag}_mat", "mattress", (bx, by, 1.62), (bed_w - 0.06, bed_l - 0.08, 0.12), bed_colors[s_idx % 4], support=f"{tag}_frame")
                put(f"{tag}_pil", "pillow", (bx, by + bed_l * 0.32, 1.74), (0.58, 0.34, 0.14), support=f"{tag}_mat")
                put(f"{tag}_lap", "laptop", (bx, by - bed_l * 0.14, 0.762), (0.26, 0.34, 0.24), support=f"{tag}_desk", rotation=0 if side_sign > 0 else 180)
                pull = -side_sign * 0.14 if (cluttered and s_idx % 2 == 0) else 0.0
                put(
                    f"{tag}_seat",
                    "chair",
                    (chair_x + pull, by - bed_l * 0.14, 0.002),
                    (0.45, 0.45, 0.84),
                    mass=5.0,
                    rotation=chair_rot,
                )
                impulses[f"{room_id}_{tag}_seat"] = _world_impulse((-side_sign * 6.0, 0.0, 0.0))
                if cluttered and s_idx % 2 == 1:
                    put(f"{tag}_cup", "cup", (bx, by - bed_l * 0.39, 0.762), (0.095, 0.095, 0.12), support=f"{tag}_desk")
                    put(f"{tag}_book", "book", (bx, by + bed_l * 0.11, 0.762), (0.18, 0.24, 0.03), support=f"{tag}_desk")
                s_idx += 1
        put("bin", "trashcan", (0.0, hy - 0.36, 0.0), (0.28, 0.28, 0.44))
        if cluttered:
            put("bag", "backpack", (0.22, -hy + 0.95, 0.0), (0.34, 0.26, 0.44), rotation=22)
            put("shoe1", "shoe", (-0.28, -hy + 0.65, 0.0), (0.17, 0.28, 0.13), rotation=15)
        _add_semantic_anchor(w, f"poi_{room_id}_aisle", room_id, origin, yaw_deg, (0.0, 0.10), 90.0)

    elif kit == "dorm_double_kit":
        # 2 single beds + 2 desks + bookshelf (graduate double room)
        for idx, side_sign in enumerate((-1.0, 1.0)):
            bx = side_sign * (hx - 0.62)
            put(f"bed{idx}", "bed", (bx, hy - 1.18, 0.0), (1.06, 2.04, 0.92), rotation=180)
            put(f"desk{idx}", "desk", (bx, -hy + 1.38, 0.72), (0.64, 1.24, 0.045), wood)
            put(f"ped{idx}", "cabinet", (bx, -hy + 1.82, 0.0), (0.56, 0.36, 0.72), body)
            put(f"lap{idx}", "laptop", (bx, -hy + 1.38, 0.765), (0.26, 0.34, 0.24), support=f"desk{idx}", rotation=0 if side_sign > 0 else 180)
            pull = -side_sign * 0.14 if (cluttered and idx == 0) else 0.0
            put(f"seat{idx}", "chair", (side_sign * (hx - 1.32) + pull, -hy + 1.38, 0.002), (0.46, 0.46, 0.86), mass=5.0, rotation=180 if side_sign < 0 else 0)
            impulses[f"{room_id}_seat{idx}"] = _world_impulse((-side_sign * 6.0, 0.0, 0.0))
        put("bookshelf", "bookshelf", (0.0, hy - 0.28, 0.0), (1.10, 0.36, 1.78), rotation=180)
        put("bin", "trashcan", (-hx + 0.45, -hy + 0.45, 0.0), (0.28, 0.28, 0.46))
        if cluttered:
            put("cup0", "cup", (-hx + 0.62, -hy + 1.02, 0.765), (0.10, 0.10, 0.12), support="desk0")
            put("bag0", "backpack", (0.15, 0.15, 0.0), (0.36, 0.28, 0.46), rotation=-16)
        _add_semantic_anchor(w, f"poi_{room_id}_mid", room_id, origin, yaw_deg, (0.0, -0.30), 90.0)

    elif kit == "apt_living_dining_kit":
        # Shared living + dining hall: sofa + coffee table + dining table + 4 dynamic chairs + tall cabinet
        put("sofa", "couch", (-hx + 0.56, 0.35, 0.0), (0.88, 1.90, 0.88), rotation=0)
        put("ctable", "coffee_table", (-hx + 1.54, 0.35, 0.38), (0.54, 1.06, 0.048), wood)
        put("ctleg1", "leg", (-hx + 1.54, -0.02, 0.0), (0.40, 0.05, 0.38), "steel")
        put("ctleg2", "leg", (-hx + 1.54, 0.72, 0.0), (0.40, 0.05, 0.38), "steel")
        put("dtop", "dining_table", (hx - 1.35, 0.35, 0.715), (0.86, 1.42, 0.055), wood)
        put("dbase", "pedestal", (hx - 1.35, 0.35, 0.0), (0.24, 0.68, 0.715), "steel")
        for idx, (dx, dy, rot, imp) in enumerate(
            [
                (-0.74, 0.32, 0, (-5.4, 0.0, 0.0)),
                (-0.74, -0.32, 0, (-5.4, 0.0, 0.0)),
                (0.74, 0.32, 180, (5.4, 0.0, 0.0)),
                (0.74, -0.32, 180, (5.4, 0.0, 0.0)),
            ]
        ):
            extra = -0.12 if (cluttered and idx == 0) else 0.0
            put(f"dseat{idx}", "chair", (hx - 1.35 + dx + extra, 0.35 + dy, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=rot)
            impulses[f"{room_id}_dseat{idx}"] = _world_impulse(imp)
        put("plant", "plant", (-hx + 0.55, hy - 0.52, 0.0), (0.46, 0.46, 1.42))
        put("shelf", "bookshelf", (0.0, hy - 0.30, 0.0), (1.28, 0.38, 1.85), rotation=180)
        if cluttered:
            put("plate1", "plate", (hx - 1.55, 0.65, 0.77), (0.24, 0.24, 0.04), support="dtop")
            put("cup1", "cup", (hx - 1.15, 0.05, 0.77), (0.10, 0.10, 0.12), support="dtop")
            put("tea", "cup", (-hx + 1.56, 0.25, 0.428), (0.10, 0.10, 0.12), support="ctable")
            put("book1", "book", (-hx + 1.56, 0.58, 0.428), (0.22, 0.28, 0.032), support="ctable")
        _add_semantic_anchor(w, f"poi_{room_id}_dining", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "dorm_study_lounge_kit":
        # Shared study table + 4 dynamic chairs + tall bookcase + water dispenser
        put("top", "table", (0.0, 0.20, 0.72), (2.10, 1.10, 0.05), wood)
        put("ped1", "pedestal", (-0.68, 0.20, 0.0), (0.18, 0.46, 0.72), "steel")
        put("ped2", "pedestal", (0.68, 0.20, 0.0), (0.18, 0.46, 0.72), "steel")
        for idx, cx_l in enumerate((-0.55, 0.55)):
            pull = -0.14 if (cluttered and idx == 0) else 0.0
            put(f"seat_s{idx}", "chair", (cx_l, -0.68 + pull, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
            impulses[f"{room_id}_seat_s{idx}"] = _world_impulse((0.0, -6.0, 0.0))
            put(f"seat_n{idx}", "chair", (cx_l, 1.08, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
            impulses[f"{room_id}_seat_n{idx}"] = _world_impulse((0.0, 6.0, 0.0))
        bx = (sign_x_side or 1.0) * (hx - 0.30)
        put("bookshelf", "bookshelf", (bx, 0.20, 0.0), (0.38, 1.40, 1.88), rotation=0 if bx > 0 else 180)
        put("disp_body", "cabinet", (-bx * 0.88, hy - 0.45, 0.0), (0.38, 0.38, 1.02), body)
        put("disp_jug", "bottle", (-bx * 0.88, hy - 0.45, 1.02), (0.26, 0.26, 0.46), "glass", support="disp_body")
        if cluttered:
            put("lap1", "laptop", (-0.55, 0.02, 0.77), (0.35, 0.26, 0.24), support="top")
            put("book1", "book", (0.55, 0.38, 0.77), (0.22, 0.28, 0.032), support="top", rotation=10)
            put("cup1", "cup", (0.12, -0.05, 0.77), (0.10, 0.10, 0.12), support="top")
        _add_semantic_anchor(w, f"poi_{room_id}_study", room_id, origin, yaw_deg, (0.0, -hy + 0.90), 90.0)

    elif kit == "dorm_washroom_kit":
        # Washbasins counter + mirror + washing machines
        wx_l = -hx + 0.42
        put("vanity", "counter", (wx_l, 0.20, 0.0), (0.60, 2.00, 0.80), body)
        put("sink1", "sink", (wx_l, -0.35, 0.80), (0.48, 0.56, 0.16), support="vanity")
        put("sink2", "sink", (wx_l, 0.75, 0.80), (0.48, 0.56, 0.16), support="vanity")
        put("mirror", "mirror", (-hx + 0.06, 0.20, 1.18), (0.025, 1.85, 0.82), "mirror")
        put("washer1", "washingmachine", (hx - 0.46, 0.65, 0.0), (0.66, 0.68, 0.92), rotation=90)
        put("washer2", "washingmachine", (hx - 0.46, -0.25, 0.0), (0.66, 0.68, 0.92), rotation=90)
        put("bin", "trashcan", (hx - 0.42, -hy + 0.52, 0.0), (0.30, 0.30, 0.48))
        if cluttered:
            put("detergent", "bottle", (wx_l, 0.20, 0.80), (0.10, 0.10, 0.24), support="vanity")
            put("basket", "basket", (0.12, 0.35, 0.0), (0.40, 0.36, 0.38))
        _add_semantic_anchor(w, f"poi_{room_id}_wash", room_id, origin, yaw_deg, (0.0, -0.20), 0.0)

    # =========================================================================
    # M6 Theme 3: Hospital / Clinic Kits (6)
    # =========================================================================
    elif kit == "hospital_triage_kit":
        # Triage counter + waiting bench/chairs + wheelchair + vital monitor + call display
        put("triage_desk", "counter", (0.0, hy - 1.05, 0.0), (2.20, 0.68, 0.96), body)
        put("triage_pc", "monitor", (-0.42, hy - 1.05, 0.96), (0.50, 0.18, 0.42), support="triage_desk")
        put("triage_key", "keyboard", (-0.42, hy - 1.24, 0.96), (0.42, 0.14, 0.03), support="triage_desk")
        put("triage_chair", "chair", (0.0, hy - 0.42, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=180)
        impulses[f"{room_id}_triage_chair"] = _world_impulse((0.0, 5.4, 0.0))
        put("wait_sofa", "couch", (-hx + 0.56, -0.15, 0.0), (0.86, 1.95, 0.86), rotation=0)
        put("wheelchair", "wheelchair", (hx - 0.62, -0.25, 0.0), (0.68, 0.92, 0.92), rotation=-90)
        put("plant", "plant", (hx - 0.50, hy - 0.50, 0.0), (0.44, 0.44, 1.38))
        put("bin", "trashcan", (-hx + 0.44, hy - 0.48, 0.0), (0.28, 0.28, 0.46))
        if cluttered:
            put("folder", "book", (0.45, hy - 1.05, 0.96), (0.24, 0.30, 0.035), support="triage_desk", rotation=12)
            put("cup", "cup", (0.82, hy - 1.12, 0.96), (0.10, 0.10, 0.12), support="triage_desk")
            put("bag", "backpack", (-hx + 1.28, -0.55, 0.0), (0.34, 0.26, 0.44), rotation=20)
        _add_semantic_anchor(w, f"poi_{room_id}_triage", room_id, origin, yaw_deg, (0.0, -0.45), 90.0)

    elif kit == "hospital_emergency_kit":
        # Emergency treatment bed + crash cart + vital monitor + IV stand + supply cabinet
        put("er_bed", "hospital_bed", (-0.45, 0.45, 0.0), (1.02, 2.05, 0.92), body)
        put("crash_cart", "crash_cart", (hx - 0.68, 0.72, 0.0), (0.76, 0.56, 1.05), rotation=180)
        put("monitor", "medical_monitor", (0.65, 1.15, 0.0), (0.48, 0.48, 1.42), rotation=180)
        put("iv_pole", "iv_stand", (-1.30, 1.15, 0.0), (0.54, 0.54, 1.85), "steel")
        put("med_cab", "cabinet", (-hx + 0.34, -0.35, 0.0), (0.52, 1.20, 1.72), body)
        put("bin", "trashcan", (hx - 0.45, -hy + 0.55, 0.0), (0.30, 0.30, 0.48))
        if cluttered:
            put("tray", "tray", (hx - 0.68, 0.72, 1.05), (0.32, 0.24, 0.05), support="crash_cart")
            put("gloves_box", "box", (0.45, -0.55, 0.0), (0.34, 0.26, 0.24), rotation=-15)
        _add_semantic_anchor(w, f"poi_{room_id}_er", room_id, origin, yaw_deg, (0.15, -hy + 0.95), 90.0)

    elif kit == "hospital_exam_kit":
        # Doctor consultation desk + 2 dynamic chairs + exam bed + cabinet
        put("doc_desk", "desk", (-hx + 1.05, 0.55, 0.0), (1.42, 0.72, 0.75), wood)
        put("doc_pc", "monitor", (-hx + 1.05, 0.65, 0.75), (0.52, 0.18, 0.42), support="doc_desk")
        put("doc_chair", "chair", (-hx + 1.05, 1.28, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
        impulses[f"{room_id}_doc_chair"] = _world_impulse((0.0, 5.4, 0.0))
        put("pat_chair", "chair", (-hx + 1.05, -0.18, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        impulses[f"{room_id}_pat_chair"] = _world_impulse((0.0, -5.4, 0.0))
        put("exam_bed", "hospital_bed", (hx - 0.78, 0.45, 0.0), (0.88, 1.95, 0.78), body)
        put("med_cab", "cabinet", (0.15, hy - 0.34, 0.0), (1.05, 0.46, 1.75), body, rotation=180)
        if cluttered:
            put("chart", "book", (-hx + 1.38, 0.42, 0.75), (0.22, 0.28, 0.03), support="doc_desk")
            put("cup", "cup", (-hx + 0.58, 0.40, 0.75), (0.10, 0.10, 0.12), support="doc_desk")
        _add_semantic_anchor(w, f"poi_{room_id}_exam", room_id, origin, yaw_deg, (0.0, -hy + 0.90), 90.0)

    elif kit == "hospital_pharmacy_kit":
        # Dispensing counter + tall medicine shelving + medical refrigerator + bench
        put("disp_counter", "counter", (0.0, -0.15, 0.0), (2.20, 0.68, 0.92), body)
        put("rx_shelf1", "bookshelf", (-hx + 0.36, 0.65, 0.0), (0.42, 1.65, 1.92), body)
        put("rx_shelf2", "bookshelf", (hx - 0.36, 0.65, 0.0), (0.42, 1.65, 1.92), body, rotation=180)
        put("med_fridge", "refrigerator", (0.0, hy - 0.46, 0.0), (0.82, 0.72, 1.88), body)
        put("rx_pc", "monitor", (-0.55, -0.15, 0.92), (0.50, 0.18, 0.42), support="disp_counter")
        if cluttered:
            put("med_box1", "box", (0.45, -0.15, 0.92), (0.28, 0.22, 0.18), support="disp_counter")
            put("med_bottle", "bottle", (0.82, -0.15, 0.92), (0.10, 0.10, 0.22), support="disp_counter")
            put("crate", "box", (-0.95, 1.05, 0.0), (0.42, 0.36, 0.32), rotation=8)
        _add_semantic_anchor(w, f"poi_{room_id}_rx", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "hospital_ward_kit":
        # Twin inpatient hospital beds + bedside monitors + IV stand + visitor chair + wardrobe
        put("bed_w", "hospital_bed", (-hx + 0.82, 0.65, 0.0), (0.98, 2.02, 0.90), body)
        put("bed_e", "hospital_bed", (hx - 0.82, 0.65, 0.0), (0.98, 2.02, 0.90), body)
        put("mon_w", "medical_monitor", (-hx + 1.66, 1.32, 0.0), (0.48, 0.48, 1.42), rotation=180)
        put("iv_e", "iv_stand", (hx - 1.70, 1.32, 0.0), (0.54, 0.54, 1.85), "steel")
        put("vchair", "chair", (0.0, -0.15, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        impulses[f"{room_id}_vchair"] = _world_impulse((0.0, -5.4, 0.0))
        put("wardrobe", "wardrobe", (0.0, hy - 0.34, 0.0), (0.95, 0.52, 1.88), wood, rotation=180)
        put("bin", "trashcan", (hx - 0.44, -hy + 0.52, 0.0), (0.28, 0.28, 0.46))
        if cluttered:
            put("bag", "backpack", (-0.65, -0.62, 0.0), (0.34, 0.26, 0.44), rotation=-14)
            put("water", "bottle", (-hx + 1.66, 0.15, 0.0), (0.12, 0.12, 0.26))
        _add_semantic_anchor(w, f"poi_{room_id}_ward", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "hospital_nurse_kit":
        # Open nurse desk + 2 chairs + crash cart + chart cabinet
        put("nurse_desk", "counter", (0.0, 0.45, 0.0), (2.10, 0.68, 0.92), body)
        put("nurse_pc", "monitor", (-0.48, 0.45, 0.92), (0.50, 0.18, 0.42), support="nurse_desk")
        put("nseat0", "chair", (-0.48, 1.16, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
        impulses[f"{room_id}_nseat0"] = _world_impulse((0.0, 5.4, 0.0))
        put("nseat1", "chair", (0.48, 1.16, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
        impulses[f"{room_id}_nseat1"] = _world_impulse((0.0, 5.4, 0.0))
        put("crash_cart", "crash_cart", (hx - 0.62, -0.25, 0.0), (0.76, 0.56, 1.05), rotation=180)
        put("wheelchair", "wheelchair", (-hx + 0.62, -0.25, 0.0), (0.68, 0.92, 0.92), rotation=90)
        if cluttered:
            put("binder", "book", (0.42, 0.45, 0.92), (0.24, 0.30, 0.04), support="nurse_desk")
            put("cup", "cup", (0.80, 0.45, 0.92), (0.10, 0.10, 0.12), support="nurse_desk")
        _add_semantic_anchor(w, f"poi_{room_id}_nurse", room_id, origin, yaw_deg, (0.0, -0.55), 90.0)

    # =========================================================================
    # M6 Theme 4: Warehouse / Light Industrial Kits (6)
    # =========================================================================
    elif kit == "warehouse_loading_kit":
        # Loading bay: pallet stacks + hydraulic pallet jack + safety cones + dispatch desk
        put("pallet_w", "pallet_stack", (-hx + 0.95, 0.72, 0.0), (1.20, 1.00, 1.12))
        put("pallet_e", "pallet_stack", (hx - 0.95, 0.72, 0.0), (1.20, 1.00, 1.12))
        put("pjack", "pallet_jack", (0.0, 0.35, 0.0), (0.68, 1.48, 1.18), rotation=180)
        put("cone_w", "safety_cone", (-hx + 0.55, -0.65, 0.0), (0.36, 0.36, 0.72), mass=2.4)
        put("cone_e", "safety_cone", (hx - 0.55, -0.65, 0.0), (0.36, 0.36, 0.72), mass=2.4)
        put("ctrl_cab", "control_cabinet", (0.0, hy - 0.38, 0.0), (0.85, 0.52, 1.82), rotation=180)
        if cluttered:
            put("loose_box", "box", (-0.88, -0.45, 0.0), (0.48, 0.42, 0.38), mass=4.0, rotation=18)
            put("loose_box2", "box", (0.85, -0.45, 0.0), (0.44, 0.38, 0.36), mass=4.0, rotation=-12)
        _add_semantic_anchor(w, f"poi_{room_id}_loading", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "warehouse_rack_kit":
        # High-bay dual industrial racks + pallet stack + safety cone (wide central forklift aisle)
        put("rack_w1", "rack", (-hx + 0.55, 0.90, 0.0), (0.76, 1.80, 2.25), "steel")
        put("rack_w2", "rack", (-hx + 0.55, -0.95, 0.0), (0.76, 1.45, 2.25), "steel")
        put("rack_e1", "rack", (hx - 0.55, 0.90, 0.0), (0.76, 1.80, 2.25), "steel", rotation=180)
        put("rack_e2", "rack", (hx - 0.55, -0.95, 0.0), (0.76, 1.45, 2.25), "steel", rotation=180)
        put("pallet_mid", "pallet_stack", (0.0, hy - 0.85, 0.0), (1.20, 1.00, 1.12))
        put("cone", "safety_cone", (0.95, -0.10, 0.0), (0.36, 0.36, 0.72), mass=2.4)
        if cluttered:
            put("box_aisle", "box", (-0.58, 0.15, 0.0), (0.50, 0.42, 0.40), mass=4.2, rotation=22)
            put("box_aisle2", "box", (0.52, -1.10, 0.0), (0.44, 0.38, 0.34), mass=3.8, rotation=-16)
        _add_semantic_anchor(w, f"poi_{room_id}_aisle", room_id, origin, yaw_deg, (0.0, -0.35), 90.0)

    elif kit == "warehouse_packing_kit":
        # Dual packing workbenches + boxes + pallet jack + cart
        put("bench1", "worktop", (-0.85, 0.45, 0.0), (1.60, 0.82, 0.86), wood)
        put("bench2", "worktop", (0.95, 0.45, 0.0), (1.50, 0.82, 0.86), wood)
        put("pack_box1", "box", (-1.15, 0.45, 0.86), (0.42, 0.36, 0.30), support="bench1")
        put("pack_box2", "box", (0.75, 0.45, 0.86), (0.40, 0.34, 0.28), support="bench2")
        put("shelf_back", "rack", (0.0, hy - 0.42, 0.0), (2.20, 0.62, 1.95), "steel", rotation=180)
        put("pchair", "chair", (-0.85, -0.36, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        impulses[f"{room_id}_pchair"] = _world_impulse((0.0, -5.4, 0.0))
        if cluttered:
            put("floor_box", "box", (0.95, -0.52, 0.0), (0.48, 0.40, 0.36), mass=4.0, rotation=15)
            put("tape_cup", "cup", (-0.45, 0.45, 0.86), (0.10, 0.10, 0.12), support="bench1")
        _add_semantic_anchor(w, f"poi_{room_id}_pack", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "warehouse_assembly_kit":
        # Assembly bench + PLC control cabinet + test monitor + safety cone + chair
        put("asm_bench", "lab_bench", (0.0, 0.55, 0.0), (2.40, 0.88, 0.86), "steel")
        put("asm_mon", "monitor", (-0.65, 0.65, 0.86), (0.52, 0.18, 0.42), support="asm_bench")
        put("plc", "control_cabinet", (-hx + 0.58, 0.55, 0.0), (0.85, 0.52, 1.82))
        put("rack_parts", "rack", (hx - 0.48, 0.55, 0.0), (0.64, 1.55, 1.95), "steel", rotation=180)
        put("asm_chair", "chair", (0.35, -0.35, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        impulses[f"{room_id}_asm_chair"] = _world_impulse((0.0, -5.4, 0.0))
        put("cone", "safety_cone", (-hx + 0.55, -0.80, 0.0), (0.36, 0.36, 0.72), mass=2.4)
        if cluttered:
            put("parts_box", "box", (0.55, 0.55, 0.86), (0.36, 0.28, 0.22), support="asm_bench")
            put("crate", "box", (0.95, -0.75, 0.0), (0.44, 0.36, 0.34), mass=4.0)
        _add_semantic_anchor(w, f"poi_{room_id}_asm", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "warehouse_qc_kit":
        # Dispatch/QC office: dual monitor desk + dynamic chair + locker + cabinet
        put("qc_desk", "desk", (0.0, 0.65, 0.0), (1.65, 0.78, 0.75), wood)
        put("qc_mon", "monitor", (-0.35, 0.78, 0.75), (0.54, 0.18, 0.44), support="qc_desk")
        put("qc_key", "keyboard", (-0.35, 0.50, 0.75), (0.44, 0.15, 0.03), support="qc_desk")
        put("qc_chair", "chair", (0.0, -0.10, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        impulses[f"{room_id}_qc_chair"] = _world_impulse((0.0, -5.4, 0.0))
        put("qc_cab", "cabinet", (-hx + 0.40, 0.65, 0.0), (0.50, 1.25, 1.80), "steel")
        put("ctrl", "control_cabinet", (hx - 0.54, 0.65, 0.0), (0.85, 0.52, 1.82), rotation=180)
        if cluttered:
            put("logbook", "book", (0.45, 0.58, 0.75), (0.24, 0.30, 0.035), support="qc_desk")
            put("mug", "cup", (0.55, 0.82, 0.75), (0.10, 0.10, 0.12), support="qc_desk")
        _add_semantic_anchor(w, f"poi_{room_id}_qc", room_id, origin, yaw_deg, (0.0, -hy + 0.90), 90.0)

    elif kit == "warehouse_locker_kit":
        # Industrial lockers + tool cabinet + safety cones
        put("locker1", "locker", (-hx + 0.38, 0.55, 0.0), (0.52, 1.50, 1.92), "steel")
        put("locker2", "locker", (hx - 0.38, 0.55, 0.0), (0.52, 1.50, 1.92), "steel", rotation=180)
        put("tool_cab", "cabinet", (0.0, hy - 0.40, 0.0), (1.20, 0.54, 1.05), "steel", rotation=180)
        put("cone", "safety_cone", (0.55, -0.25, 0.0), (0.36, 0.36, 0.72), mass=2.4)
        if cluttered:
            put("toolbox", "box", (0.0, hy - 0.40, 1.05), (0.42, 0.24, 0.22), support="tool_cab")
            put("bag", "backpack", (-0.45, -0.25, 0.0), (0.36, 0.28, 0.44))
        _add_semantic_anchor(w, f"poi_{room_id}_locker", room_id, origin, yaw_deg, (0.0, -0.45), 90.0)

    # =========================================================================
    # M6 Theme 5: Retail Mall Kits (6)
    # =========================================================================
    elif kit == "mall_plaza_kit":
        # Ground concierge / info desk + lounge sofa + vending machine + plants
        put("info_desk", "checkout_counter", (0.0, hy - 1.05, 0.0), (1.65, 0.78, 0.96))
        put("vending", "vending_machine", (hx - 0.62, 0.45, 0.0), (0.96, 0.80, 1.88), "steel", rotation=180)
        put("sofa", "couch", (-hx + 0.60, 0.05, 0.0), (0.88, 1.95, 0.86), rotation=0)
        put("plant1", "plant", (-hx + 0.52, hy - 0.52, 0.0), (0.48, 0.48, 1.55))
        put("plant2", "plant", (hx - 0.52, -hy + 0.58, 0.0), (0.48, 0.48, 1.55))
        if cluttered:
            put("brochure", "book", (0.35, hy - 1.05, 0.96), (0.24, 0.30, 0.03), support="info_desk")
            put("shop_bag", "backpack", (-hx + 1.35, -0.25, 0.0), (0.34, 0.26, 0.42), rotation=15)
        _add_semantic_anchor(w, f"poi_{room_id}_plaza", room_id, origin, yaw_deg, (0.0, -0.35), 90.0)

    elif kit == "mall_boutique_kit":
        # Fashion boutique: display shelves + checkout counter + mannequins + lounge chair
        put("shelf_w", "bookshelf", (-hx + 0.36, 0.45, 0.0), (0.42, 1.80, 1.88), wood)
        put("shelf_e", "bookshelf", (hx - 0.36, 0.45, 0.0), (0.42, 1.80, 1.88), wood, rotation=180)
        put("checkout", "checkout_counter", (0.0, hy - 0.92, 0.0), (1.65, 0.78, 0.96))
        put("mannequin1", "mannequin", (-0.85, -0.25, 0.0), (0.52, 0.44, 1.76), body)
        put("mannequin2", "mannequin", (0.85, -0.25, 0.0), (0.52, 0.44, 1.76), body)
        put("fit_chair", "chair", (0.0, -0.25, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        impulses[f"{room_id}_fit_chair"] = _world_impulse((0.0, -5.4, 0.0))
        if cluttered:
            put("shoe_box", "box", (-0.52, 0.55, 0.0), (0.34, 0.24, 0.16), rotation=18)
            put("bag", "backpack", (0.45, hy - 0.92, 0.96), (0.32, 0.22, 0.40), support="checkout")
        _add_semantic_anchor(w, f"poi_{room_id}_boutique", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "mall_mart_kit":
        # Convenience mart: beverage display fridges + checkout counter + grocery shelving
        put("fridge1", "display_fridge", (-hx + 0.54, 0.95, 0.0), (0.78, 0.72, 1.96))
        put("fridge2", "display_fridge", (-hx + 0.54, -0.05, 0.0), (0.78, 0.72, 1.96))
        put("gondola", "rack", (0.25, 0.45, 0.0), (0.64, 1.80, 1.65), body)
        put("checkout", "checkout_counter", (hx - 0.95, -0.25, 0.0), (1.65, 0.78, 0.96), rotation=90)
        put("shelf_back", "bookshelf", (0.25, hy - 0.34, 0.0), (1.80, 0.42, 1.85), body, rotation=180)
        if cluttered:
            put("basket", "basket", (-0.35, -0.65, 0.0), (0.42, 0.34, 0.30))
            put("drink", "bottle", (hx - 0.95, -0.25, 0.96), (0.10, 0.10, 0.24), support="checkout", snap_to_support=True)
        _add_semantic_anchor(w, f"poi_{room_id}_mart", room_id, origin, yaw_deg, (-0.30, -hy + 0.95), 90.0)

    elif kit == "mall_cafe_kit":
        # Specialty cafe: espresso bar + beverage cooler + 2 cafe tables + 4 dynamic chairs
        put("bar", "counter", (0.0, hy - 0.85, 0.0), (2.20, 0.68, 0.96), wood)
        put("espresso", "coffeemaker", (-0.55, hy - 0.85, 0.96), (0.46, 0.42, 0.46), support="bar")
        put("cooler", "display_fridge", (hx - 0.54, hy - 0.82, 0.0), (0.78, 0.72, 1.96), rotation=180)
        for ti, tx in enumerate((-1.05, 1.05)):
            put(f"ctab{ti}", "table", (tx, -0.15, 0.0), (0.78, 0.78, 0.74), wood)
            put(f"cseat{ti}a", "chair", (tx - 0.68, -0.15, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=0)
            impulses[f"{room_id}_cseat{ti}a"] = _world_impulse((-5.4, 0.0, 0.0))
            put(f"cseat{ti}b", "chair", (tx + 0.68, -0.15, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=180)
            impulses[f"{room_id}_cseat{ti}b"] = _world_impulse((5.4, 0.0, 0.0))
        if cluttered:
            put("cup0", "cup", (-1.05, -0.15, 0.74), (0.10, 0.10, 0.12), support="ctab0")
            put("cup1", "cup", (1.05, -0.05, 0.74), (0.10, 0.10, 0.12), support="ctab1")
            put("plate1", "plate", (0.90, -0.25, 0.74), (0.22, 0.22, 0.03), support="ctab1")
        _add_semantic_anchor(w, f"poi_{room_id}_cafe", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "mall_food_kit":
        # Food court: 2 dining tables + 4 dynamic chairs + vending machine + service counter
        put("srv_counter", "counter", (0.0, hy - 0.62, 0.0), (2.40, 0.68, 0.92), wood)
        put("vending", "vending_machine", (hx - 0.60, 0.35, 0.0), (0.96, 0.80, 1.88), "steel", rotation=180)
        for ti, tx in enumerate((-1.15, 0.65)):
            put(f"ftab{ti}", "dining_table", (tx, -0.10, 0.0), (1.10, 0.82, 0.75), wood)
            put(f"fseat{ti}s", "chair", (tx, -0.82, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
            impulses[f"{room_id}_fseat{ti}s"] = _world_impulse((0.0, -5.4, 0.0))
            put(f"fseat{ti}n", "chair", (tx, 0.62, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
            impulses[f"{room_id}_fseat{ti}n"] = _world_impulse((0.0, 5.4, 0.0))
        put("bin", "trashcan", (-hx + 0.46, hy - 0.52, 0.0), (0.32, 0.32, 0.54))
        if cluttered:
            put("tray0", "tray", (-1.15, -0.10, 0.75), (0.36, 0.26, 0.04), support="ftab0")
            put("cup0", "cup", (0.65, -0.10, 0.75), (0.10, 0.10, 0.12), support="ftab1")
        _add_semantic_anchor(w, f"poi_{room_id}_food", room_id, origin, yaw_deg, (0.0, -hy + 0.90), 90.0)

    elif kit == "mall_book_kit":
        # Bookstore & showroom: 3 tall bookshelves + reading table + 2 chairs + checkout
        put("bk_w", "bookshelf", (-hx + 0.36, 0.55, 0.0), (0.42, 1.85, 1.92), wood)
        put("bk_e", "bookshelf", (hx - 0.36, 0.55, 0.0), (0.42, 1.85, 1.92), wood, rotation=180)
        put("bk_n", "bookshelf", (0.0, hy - 0.36, 0.0), (1.80, 0.42, 1.92), wood, rotation=180)
        put("read_tab", "table", (0.0, 0.05, 0.0), (1.50, 0.86, 0.75), wood)
        put("rseat0", "chair", (-0.42, -0.72, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        impulses[f"{room_id}_rseat0"] = _world_impulse((0.0, -5.4, 0.0))
        put("rseat1", "chair", (0.42, 0.82, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
        impulses[f"{room_id}_rseat1"] = _world_impulse((0.0, 5.4, 0.0))
        if cluttered:
            put("book1", "book", (-0.30, 0.05, 0.75), (0.22, 0.28, 0.035), support="read_tab")
            put("book2", "book", (0.28, 0.15, 0.75), (0.22, 0.28, 0.035), support="read_tab", rotation=18)
        _add_semantic_anchor(w, f"poi_{room_id}_book", room_id, origin, yaw_deg, (0.0, -hy + 0.90), 90.0)

    # =========================================================================
    # M6 Theme 6: Hotel / Residence Kits (6)
    # =========================================================================
    elif kit == "hotel_lobby_kit":
        # Hotel reception counter + brass bellhop luggage cart + lounge sofa + coffee table + plants
        put("reception", "counter", (0.0, hy - 1.00, 0.0), (2.40, 0.76, 1.04), wood)
        put("rec_pc", "monitor", (-0.52, hy - 1.00, 1.04), (0.50, 0.18, 0.42), support="reception")
        put("luggage_cart", "luggage_cart", (hx - 0.68, 0.10, 0.0), (0.68, 1.12, 1.82), rotation=-90)
        put("lobby_sofa", "couch", (-hx + 0.62, -0.05, 0.0), (0.90, 2.00, 0.88), rotation=0)
        put("ctable", "coffee_table", (-hx + 1.58, -0.05, 0.0), (0.58, 1.10, 0.44), wood)
        put("plant", "plant", (hx - 0.52, hy - 0.52, 0.0), (0.48, 0.48, 1.55))
        if cluttered:
            put("suitcase", "luggage", (hx - 1.45, -0.45, 0.0), (0.46, 0.30, 0.68), rotation=12)
            put("mag", "book", (-hx + 1.58, 0.05, 0.44), (0.24, 0.30, 0.03), support="ctable")
        _add_semantic_anchor(w, f"poi_{room_id}_hotel_lobby", room_id, origin, yaw_deg, (0.0, -0.45), 90.0)

    elif kit == "hotel_king_kit":
        # King bed + minibar cabinet + luggage rack + work desk & chair + wardrobe
        put("king_bed", "bed", (-hx + 1.15, 0.65, 0.0), (1.85, 2.05, 0.68), wood)
        put("minibar", "minibar_cabinet", (hx - 0.62, 0.85, 0.0), (1.05, 0.54, 0.86), rotation=90)
        put("lug_rack", "luggage_rack", (hx - 0.58, -0.35, 0.0), (0.68, 0.46, 0.54), rotation=90)
        put("desk_k", "desk", (-0.15, -hy + 1.15, 0.0), (1.20, 0.60, 0.74), wood)
        put("kchair", "chair", (-0.15, -hy + 1.86, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
        impulses[f"{room_id}_kchair"] = _world_impulse((0.0, 5.4, 0.0))
        if cluttered:
            put("suitcase", "luggage", (hx - 0.58, -0.35, 0.54), (0.46, 0.30, 0.62), support="lug_rack")
            put("cup", "cup", (hx - 0.62, 0.85, 0.86), (0.10, 0.10, 0.12), support="minibar")
            put("laptop", "laptop", (-0.15, -hy + 1.15, 0.74), (0.34, 0.24, 0.22), support="desk_k")
        _add_semantic_anchor(w, f"poi_{room_id}_king", room_id, origin, yaw_deg, (0.25, -0.10), 90.0)

    elif kit == "hotel_suite_kit":
        # Executive suite living area: sofa + coffee table + minibar + dining/work table + 2 chairs
        put("suite_sofa", "couch", (-hx + 0.60, 0.55, 0.0), (0.90, 2.05, 0.88), rotation=0)
        put("suite_ctab", "coffee_table", (-hx + 1.62, 0.55, 0.0), (0.60, 1.15, 0.44), wood)
        put("minibar", "minibar_cabinet", (0.15, hy - 0.38, 0.0), (1.05, 0.54, 0.86), rotation=180)
        put("suite_tab", "dining_table", (hx - 1.10, 0.35, 0.0), (1.10, 0.85, 0.75), wood)
        put("sseat0", "chair", (hx - 1.10, -0.40, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
        impulses[f"{room_id}_sseat0"] = _world_impulse((0.0, -5.4, 0.0))
        put("sseat1", "chair", (hx - 1.10, 1.10, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
        impulses[f"{room_id}_sseat1"] = _world_impulse((0.0, 5.4, 0.0))
        put("lug_rack", "luggage_rack", (-hx + 0.62, -0.95, 0.0), (0.68, 0.46, 0.54))
        if cluttered:
            put("suitcase", "luggage", (-hx + 0.62, -0.95, 0.54), (0.46, 0.30, 0.62), support="lug_rack")
            put("cup", "cup", (-hx + 1.62, 0.45, 0.44), (0.10, 0.10, 0.12), support="suite_ctab")
        _add_semantic_anchor(w, f"poi_{room_id}_suite", room_id, origin, yaw_deg, (0.0, -hy + 0.95), 90.0)

    elif kit == "hotel_dining_kit":
        # All-day breakfast buffet counter + 2 dining tables + 4 dynamic chairs + fridge
        put("buffet", "counter", (0.0, hy - 0.65, 0.0), (2.40, 0.70, 0.90), wood)
        put("coffee", "coffeemaker", (-0.65, hy - 0.65, 0.90), (0.44, 0.38, 0.44), support="buffet")
        put("cooler", "display_fridge", (hx - 0.54, hy - 0.65, 0.0), (0.78, 0.72, 1.96), rotation=180)
        for ti, tx in enumerate((-1.05, 0.95)):
            put(f"dtab{ti}", "dining_table", (tx, -0.10, 0.0), (1.10, 0.82, 0.75), wood)
            put(f"dseat{ti}s", "chair", (tx, -0.82, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=90)
            impulses[f"{room_id}_dseat{ti}s"] = _world_impulse((0.0, -5.4, 0.0))
            put(f"dseat{ti}n", "chair", (tx, 0.62, 0.002), (0.465, 0.464, 0.865), mass=5.5, rotation=-90)
            impulses[f"{room_id}_dseat{ti}n"] = _world_impulse((0.0, 5.4, 0.0))
        if cluttered:
            put("plate0", "plate", (-1.05, -0.10, 0.75), (0.24, 0.24, 0.04), support="dtab0")
            put("cup0", "cup", (0.95, -0.10, 0.75), (0.10, 0.10, 0.12), support="dtab1")
        _add_semantic_anchor(w, f"poi_{room_id}_dining", room_id, origin, yaw_deg, (0.0, -hy + 0.90), 90.0)

    elif kit == "hotel_linen_kit":
        # Housekeeping linen room: shelving + luggage/service cart + washers
        put("linen_shelf", "bookshelf", (-hx + 0.38, 0.55, 0.0), (0.44, 1.75, 1.92), body)
        put("washer", "washingmachine", (hx - 0.48, 0.75, 0.0), (0.68, 0.68, 0.92), rotation=90)
        put("bell_cart", "luggage_cart", (0.0, 0.45, 0.0), (0.68, 1.12, 1.82), rotation=180)
        put("bin", "trashcan", (hx - 0.44, -0.45, 0.0), (0.30, 0.30, 0.48))
        if cluttered:
            put("basket", "basket", (-0.45, -0.35, 0.0), (0.42, 0.36, 0.36))
        _add_semantic_anchor(w, f"poi_{room_id}_linen", room_id, origin, yaw_deg, (0.0, -hy + 0.90), 90.0)

    elif kit == "hotel_fitness_kit":
        # Fitness & wellness lounge: lounge sofa + water station + locker + mirror + plant
        put("locker", "locker", (-hx + 0.38, 0.55, 0.0), (0.50, 1.50, 1.90), body)
        put("mirror", "mirror", (0.0, hy - 0.06, 1.15), (2.20, 0.03, 1.50), "mirror")
        put("lounge_sofa", "couch", (hx - 0.60, 0.35, 0.0), (0.88, 1.85, 0.86), rotation=180)
        put("disp_cab", "cabinet", (-hx + 0.50, -0.85, 0.0), (0.44, 0.44, 1.02), body)
        put("disp_jug", "bottle", (-hx + 0.50, -0.85, 1.02), (0.26, 0.26, 0.46), "glass", support="disp_cab")
        put("plant", "plant", (hx - 0.50, hy - 0.52, 0.0), (0.46, 0.46, 1.48))
        if cluttered:
            put("gym_bag", "backpack", (0.15, -0.15, 0.0), (0.38, 0.28, 0.44), rotation=12)
            put("bottle", "bottle", (0.55, 0.25, 0.0), (0.10, 0.10, 0.24))
        _add_semantic_anchor(w, f"poi_{room_id}_fitness", room_id, origin, yaw_deg, (0.0, -hy + 0.90), 90.0)

    return impulses
