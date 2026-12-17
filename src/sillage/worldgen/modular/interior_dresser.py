"""W1 · Four-Tier High-Density Living Interior Dresser for Sillage v0.2.

Elevates rooms from sparse furniture clusters (~7.5 props/room) to lived-in, HM3D-grade
interiors (22-38 props/room) by tapping all 118 categories in the Sillage asset registry
while strictly respecting room polygons, door-sweep arcs, and zero-overlap invariants:

  Tier 1 — Domain Hero Add-ons (conveyors, fume hoods, fridges, microwaves, washers, IV stands)
  Tier 2 — Soft Furnishings (rugs, window curtains, corner plants, pillows, blankets)
  Tier 3 — Wall & Corridor Details (pictures, whiteboards, clocks, mirrors, TVs, signs, fire boxes)
  Tier 4 — Tabletop & Floor Micro-Clutter (keyboards, mice, lamps, pens, books, trashcans, shoes, bags)
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable
from typing import Any

from sillage.specs.structure import contains, edges, rectangles
from sillage.specs.world_spec import OpeningSpec, PropSpec, RoomSpec, WorldSpec
from sillage.worldgen.modular.geometry_utils import exterior_wall_outward_normal


def _box_overlaps(
    box: tuple[float, float, float, float],
    fps: list[tuple[float, float, float, float]],
    pad: float = 0.08,
) -> bool:
    ax0, ay0, ax1, ay1 = box
    for bx0, by0, bx1, by1 in fps:
        if not (ax1 + pad <= bx0 or bx1 + pad <= ax0 or ay1 + pad <= by0 or by1 + pad <= ay0):
            return True
    return False


# Role-specific Tier 1 hero add-on items: (category, size_xyz, placement_kind)
_TIER1_BY_ROLE: dict[str, list[tuple[str, tuple[float, float, float]]]] = {
    "emergency_bay": [("iv_stand", (0.52, 0.52, 1.85)), ("medical_monitor", (0.55, 0.45, 1.35))],
    "inpatient_ward": [("iv_stand", (0.50, 0.50, 1.80)), ("tv", (0.95, 0.14, 0.62))],
    "nurse_station": [("printer", (0.52, 0.45, 0.42)), ("locker", (0.70, 0.48, 1.82))],
    "clinic_exam": [("water_dispenser", (0.38, 0.38, 1.05)), ("cabinet", (0.65, 0.45, 1.25))],
    "pharmacy_lab": [("refrigerator", (0.72, 0.70, 1.75)), ("fume_hood", (1.25, 0.75, 1.95))],
    "triage_lobby": [("water_dispenser", (0.38, 0.38, 1.05)), ("plant", (0.50, 0.50, 1.35))],
    "open_office": [("printer", (0.55, 0.48, 0.90)), ("water_dispenser", (0.38, 0.38, 1.05))],
    "wet_lab": [("fume_hood", (1.30, 0.78, 2.05)), ("refrigerator", (0.72, 0.68, 1.72))],
    "meeting_room": [("water_dispenser", (0.38, 0.38, 1.05)), ("plant", (0.52, 0.52, 1.40))],
    "break_lounge": [("refrigerator", (0.76, 0.72, 1.80)), ("water_dispenser", (0.38, 0.38, 1.05))],
    "exec_office": [("plant", (0.52, 0.52, 1.45)), ("cabinet", (0.90, 0.45, 1.15))],
    "lobby": [("plant", (0.55, 0.55, 1.50)), ("plant", (0.50, 0.50, 1.35))],
    "dorm_quad": [("wardrobe", (0.95, 0.58, 1.95)), ("locker", (0.65, 0.48, 1.75))],
    "dorm_double": [("wardrobe", (0.95, 0.58, 1.95)), ("lamp", (0.36, 0.36, 1.45))],
    "apt_living": [("tv", (1.10, 0.22, 0.72)), ("lamp", (0.38, 0.38, 1.50))],
    "study_lounge": [("water_dispenser", (0.38, 0.38, 1.05)), ("printer", (0.50, 0.45, 0.85))],
    "washroom": [("washingmachine", (0.65, 0.65, 0.88)), ("washingmachine", (0.65, 0.65, 0.88))],
    "dorm_lobby": [("locker", (0.90, 0.48, 1.85)), ("plant", (0.50, 0.50, 1.35))],
    "assembly_line": [("conveyor", (2.20, 0.82, 0.92)), ("locker", (0.75, 0.50, 1.85))],
    "loading_bay": [("cardboard_box", (0.52, 0.44, 0.42)), ("cardboard_box", (0.48, 0.42, 0.38))],
    "high_rack_storage": [("cardboard_box", (0.55, 0.46, 0.44)), ("pallet", (1.20, 1.00, 0.16))],
    "packing_floor": [("cardboard_box", (0.50, 0.44, 0.40)), ("locker", (0.70, 0.48, 1.80))],
    "tool_locker": [("locker", (0.80, 0.50, 1.85)), ("cabinet", (0.85, 0.50, 1.35))],
    "qc_office": [("printer", (0.52, 0.45, 0.88)), ("water_dispenser", (0.38, 0.38, 1.05))],
    "fashion_boutique": [("mirror", (0.68, 0.12, 1.75)), ("plant", (0.50, 0.50, 1.45))],
    "convenience_mart": [("refrigerator", (0.80, 0.70, 1.85)), ("basket", (0.44, 0.36, 0.32))],
    "cafe_bistro": [("refrigerator", (0.72, 0.68, 1.75)), ("plant", (0.48, 0.48, 1.35))],
    "food_court": [("trashcan", (0.42, 0.42, 0.78)), ("plant", (0.50, 0.50, 1.40))],
    "book_showroom": [("lamp", (0.40, 0.40, 1.55)), ("plant", (0.48, 0.48, 1.35))],
    "atrium_plaza": [("plant", (0.58, 0.58, 1.60)), ("plant", (0.55, 0.55, 1.50))],
    "hotel_lobby": [("plant", (0.58, 0.58, 1.65)), ("plant", (0.55, 0.55, 1.55))],
    "guest_king": [("wardrobe", (1.05, 0.58, 1.98)), ("lamp", (0.36, 0.36, 1.45))],
    "exec_suite": [("tv", (1.15, 0.18, 0.70)), ("lamp", (0.38, 0.38, 1.55))],
    "all_day_dining": [("refrigerator", (0.76, 0.70, 1.80)), ("plant", (0.50, 0.50, 1.40))],
    "linen_service": [("washingmachine", (0.68, 0.66, 0.90)), ("basket", (0.52, 0.42, 0.42))],
    "fitness_lounge": [("water_dispenser", (0.40, 0.40, 1.08)), ("mirror", (1.10, 0.08, 1.80))],
}

# Wall-art / architectural wall signs per role
_WALL_ART_BY_ROLE: dict[str, list[tuple[str, str, str]]] = {
    "triage_lobby": [("sign", "TRIAGE & REGISTRATION", "#0f5c7a"), ("clock", "CLINIC CLOCK", "#1e3a5f")],
    "emergency_bay": [("sign", "EMERGENCY CARE BAY", "#b91c1c"), ("whiteboard", "ER STATUS BOARD", "#0f5c7a")],
    "nurse_station": [("whiteboard", "PATIENT ROSTER", "#0f5c7a"), ("clock", "WARD TIME", "#1e293b")],
    "clinic_exam": [("poster", "ANATOMY & CARE CHART", "#0f766e"), ("picture", "CALM LANDSCAPE", "#2563eb")],
    "inpatient_ward": [("picture", "BOTANICAL PRINT", "#2d6a4f"), ("clock", "WARD CLOCK", "#334155")],
    "pharmacy_lab": [("sign", "PHARMACY & DOSING", "#4c1d95"), ("whiteboard", "INVENTORY LOG", "#1e3a8a")],
    "open_office": [("whiteboard", "SPRINT ROADMAP", "#1d4ed8"), ("picture", "CITY ARCHITECTURE", "#334155")],
    "meeting_room": [("whiteboard", "PROJECT REVIEW", "#154864"), ("tv", "PRESENTATION DISPLAY", "#0f172a")],
    "wet_lab": [("sign", "LAB SAFETY · PPE REQUIRED", "#b45309"), ("whiteboard", "EXPERIMENT MATRIX", "#1e3a8a")],
    "break_lounge": [("picture", "CAFE ROAST ART", "#7c2d12"), ("clock", "LOUNGE CLOCK", "#334155")],
    "exec_office": [("picture", "MODERN GALLERY", "#1e293b"), ("picture", "ARCHITECTURAL STUDY", "#475569")],
    "lobby": [("sign", "RESEARCH CENTER LOBBY", "#154864"), ("picture", "CAMPUS AERIAL", "#1e3a5f")],
    "dorm_quad": [("poster", "CAMPUS MAP & SCHEDULE", "#2563eb"), ("picture", "ILLUSTRATION PRINT", "#7c3aed")],
    "dorm_double": [("poster", "SEMESTER CALENDAR", "#0f766e"), ("picture", "ART POSTER", "#be185d")],
    "apt_living": [("picture", "WARM LANDSCAPE", "#92400e"), ("clock", "WALL CLOCK", "#334155")],
    "study_lounge": [("whiteboard", "STUDY GROUP NOTES", "#1e40af"), ("poster", "LIBRARY RULES", "#1f5c6e")],
    "washroom": [("mirror", "VANITY MIRROR", "#475569"), ("sign", "LAUNDRY & UTILITY", "#334155")],
    "dorm_lobby": [("sign", "RESIDENCE HALL NOTICE", "#1f5c6e"), ("clock", "HALL CLOCK", "#334155")],
    "loading_bay": [("sign", "CAUTION · FORKLIFT ZONE", "#d97706"), ("sign", "LOADING DOCK A", "#1e293b")],
    "high_rack_storage": [("sign", "HIGH-RACK ZONE · HARD HAT", "#b45309"), ("sign", "AISLE B INVENTORY", "#2f4858")],
    "assembly_line": [("sign", "SAFETY FIRST · LINE 01", "#b91c1c"), ("whiteboard", "SHIFT OUTPUT BOARD", "#1e293b")],
    "packing_floor": [("sign", "DISPATCH & PACKING", "#0369a1"), ("clock", "SHIFT CLOCK", "#334155")],
    "tool_locker": [("sign", "TOOL CRIB CHECKOUT", "#9a3412"), ("whiteboard", "EQUIPMENT LOG", "#334155")],
    "qc_office": [("whiteboard", "QA INSPECTION KPI", "#1e3a8a"), ("clock", "QC CLOCK", "#334155")],
    "fashion_boutique": [("poster", "AUTUMN COLLECTION", "#9d174d"), ("mirror", "FITTING MIRROR", "#475569")],
    "convenience_mart": [("sign", "FRESH DAILY · AISLE 1", "#15803d"), ("poster", "SEASONAL OFFERS", "#ea580c")],
    "cafe_bistro": [("poster", "ESPRESSO & PASTRY MENU", "#78350f"), ("picture", "COFFEE ORIGINS", "#92400e")],
    "food_court": [("sign", "DINING TERRACE", "#b45309"), ("clock", "MALL CLOCK", "#334155")],
    "book_showroom": [("poster", "NEW RELEASES", "#4338ca"), ("picture", "LITERARY PRINT", "#5b21b6")],
    "atrium_plaza": [("sign", "ATRIUM DIRECTORY", "#1e3a8a"), ("poster", "GALLERY EXHIBITION", "#6d28d9")],
    "hotel_lobby": [("picture", "GRAND LOBBY ARTWORK", "#78350f"), ("sign", "CONCIERGE & CHECK-IN", "#5a3921")],
    "guest_king": [("picture", "SUITE OIL PAINTING", "#78350f"), ("mirror", "DRESSING MIRROR", "#57534e")],
    "exec_suite": [("picture", "BOTANICAL SUITE ART", "#5a3921"), ("picture", "GALLERY DIPTYCH", "#7c2d12")],
    "all_day_dining": [("picture", "CULINARY GALLERY", "#9a3412"), ("clock", "BISTRO CLOCK", "#5a3921")],
    "linen_service": [("sign", "HOUSEKEEPING STATION", "#334155"), ("whiteboard", "ROOM TURNOVER", "#1e3a8a")],
    "fitness_lounge": [("poster", "WELLNESS STUDIO", "#0f766e"), ("clock", "STUDIO CLOCK", "#1e293b")],
}

_RUG_PALETTE_BY_ROLE: dict[str, str] = {
    "triage_lobby": "linen",
    "inpatient_ward": "sage",
    "lobby": "denim",
    "meeting_room": "denim",
    "exec_office": "cocoa",
    "break_lounge": "sage",
    "dorm_quad": "sage",
    "dorm_double": "denim",
    "apt_living": "cocoa",
    "study_lounge": "linen",
    "fashion_boutique": "linen",
    "book_showroom": "cocoa",
    "cafe_bistro": "cocoa",
    "hotel_lobby": "cocoa",
    "guest_king": "linen",
    "exec_suite": "cocoa",
    "fitness_lounge": "denim",
}


def _rng_for(seed: int, key: str) -> random.Random:
    h = hashlib.sha256(f"dresser_v02:{seed}:{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _resolve_asset(
    choose: Callable | None,
    category: str,
    target_size: tuple[float, float, float],
    rng: random.Random,
) -> tuple[str | None, float, float]:
    """Query measured asset catalog if available; returns (asset_id, extra_yaw_rad, fit_scale)."""
    if choose is None:
        return None, 0.0, 1.0
    try:
        opts = choose(category, target_size)
        if not opts:
            return None, 0.0, 1.0
        pick = opts[rng.randrange(min(6, len(opts)))]
        _score, aid, turn, scale = pick
        return str(aid), (math.pi / 2.0 if turn else 0.0), float(scale)
    except Exception:
        return None, 0.0, 1.0


def _door_keepouts(room: RoomSpec, openings: list[OpeningSpec]) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for op in openings:
        if room.room_id in op.connects:
            rad = max(1.05, op.width_m * 0.92) if "exterior" not in op.connects else max(0.55, op.width_m * 0.55)
            out.append((float(op.center_xy[0]), float(op.center_xy[1]), rad))
    return out


def _prop_footprints(props: list[PropSpec], room_id: str) -> list[tuple[float, float, float, float]]:
    fps: list[tuple[float, float, float, float]] = []
    for p in props:
        if p.room_id != room_id or p.parent_prop_id is not None:
            continue
        if p.attributes.get("visual_only"):
            continue
        if p.pose_xyz_yaw is None:
            continue
        sz = p.attributes.get("size_xyz", (0.55, 0.55, 0.55))
        px, py, _, yaw = [float(v) for v in p.pose_xyz_yaw]
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        hx = 0.5 * (float(sz[0]) * c + float(sz[1]) * s)
        hy = 0.5 * (float(sz[0]) * s + float(sz[1]) * c)
        fps.append((px - hx, py - hy, px + hx, py + hy))
    return fps


def _point_inside_room_with_margin(
    poly: list[tuple[float, float]],
    cx: float,
    cy: float,
    hx: float,
    hy: float,
) -> bool:
    for dx in (-hx, 0.0, hx):
        for dy in (-hy, 0.0, hy):
            if not contains(poly, cx + dx, cy + dy):
                return False
    return True


def _rotated_box_inside_room(
    poly: list[tuple[float, float]],
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    yaw: float,
    wall_margin: float = 0.08,
) -> bool:
    """Verify center, all 4 rotated corners, and edge clearance stay strictly inside `poly`."""
    from sillage.specs.structure import point_min_distance_to_boundary

    if not contains(poly, cx, cy):
        return False
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    hx = sx * 0.5 + wall_margin
    hy = sy * 0.5 + wall_margin
    b_edges = edges(poly)
    for lx in (-hx, 0.0, hx):
        for ly in (-hy, 0.0, hy):
            wx = cx + lx * cos_y - ly * sin_y
            wy = cy + lx * sin_y + ly * cos_y
            if not contains(poly, wx, wy):
                return False
    # Check inner footprint corners also keep at least `wall_margin` from every edge
    for lx in (-sx * 0.5, sx * 0.5):
        for ly in (-sy * 0.5, sy * 0.5):
            wx = cx + lx * cos_y - ly * sin_y
            wy = cy + lx * sin_y + ly * cos_y
            if point_min_distance_to_boundary(wx, wy, b_edges) < wall_margin - 1e-4:
                return False
    return True


def _room_poly(room: RoomSpec) -> list[tuple[float, float]]:
    if room.polygon and len(room.polygon) >= 3:
        return [(float(x), float(y)) for x, y in room.polygon]
    (x0, y0), (x1, y1) = room.bounds_xy
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _try_place_floor_item(
    spec: WorldSpec,
    room: RoomSpec,
    poly: list[tuple[float, float]],
    keepouts: list[tuple[float, float, float]],
    fps: list[tuple[float, float, float, float]],
    *,
    prop_id: str,
    category: str,
    size_xyz: tuple[float, float, float],
    candidates: list[tuple[float, float, float]],
    choose: Callable | None,
    rng: random.Random,
    physics_mode: str = "static",
    mass_kg: float | None = None,
    visual_only: bool = False,
    material_hint: str | None = None,
    tier: int = 1,
) -> PropSpec | None:
    sx, sy, sz = size_xyz
    for px, py, yaw in candidates:
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        hx = 0.5 * (sx * c + sy * s) + 0.05
        hy = 0.5 * (sx * s + sy * c) + 0.05
        if not _rotated_box_inside_room(poly, px, py, sx, sy, yaw, wall_margin=0.08):
            continue
        if any(math.hypot(px - kx, py - ky) < (max(hx, hy) + krad * 0.72) for kx, ky, krad in keepouts):
            continue
        box = (px - hx, py - hy, px + hx, py + hy)
        if not visual_only and _box_overlaps(box, fps, pad=0.14):
            continue
        aid, extra_yaw, fit_scale = _resolve_asset(choose, category, size_xyz, rng)
        attrs: dict[str, Any] = {
            "size_xyz": [round(sx, 3), round(sy, 3), round(sz, 3)],
            "dressing_tier": tier,
            "visual_only": visual_only,
        }
        if aid is not None:
            attrs["fit_scale"] = fit_scale
        else:
            attrs["procedural"] = True
            if material_hint:
                attrs["material_hint"] = material_hint
        prop = PropSpec(
            prop_id=prop_id,
            category=category,
            room_id=room.room_id,
            asset_id=aid,
            placement="explicit",
            pose_xyz_yaw=(round(px, 4), round(py, 4), round(room.elevation_z, 4), round(yaw + extra_yaw, 4)),
            physics_mode=physics_mode,  # type: ignore[arg-type]
            mass_kg=mass_kg,
            attributes=attrs,
        )
        spec.props.append(prop)
        if not visual_only:
            fps.append(box)
        return prop
    return None


def dress_room_4tier(
    spec: WorldSpec,
    room: RoomSpec,
    *,
    choose: Callable | None = None,
    seed: int = 42,
    dressing_level: str = "rich",
    glass_partition_roles: tuple[str, ...] = (),
) -> dict[str, int]:
    """Enrich one room with 4-tier lived-in details. Returns counts added per tier."""
    if dressing_level == "standard":
        return {"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0, "glass_partitions": 0}

    role = str(room.attributes.get("role") or room.room_type)
    poly = _room_poly(room)
    rng = _rng_for(seed, room.room_id)
    keepouts = _door_keepouts(room, spec.structure.openings)
    fps = _prop_footprints(spec.props, room.room_id)
    existing_ids = {p.prop_id for p in spec.props}

    def _uid(stem: str) -> str:
        base = f"{room.room_id}_{stem}"
        cand = base
        k = 1
        while cand in existing_ids:
            cand = f"{base}_{k}"
            k += 1
        existing_ids.add(cand)
        return cand

    counts = {"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0, "glass_partitions": 0}

    # --- Corridor dressing: wayfinding signage + fire-hydrant cabinets ---
    if room.room_type == "corridor":
        (x0, y0), (x1, y1) = room.bounds_xy
        span_x = x1 - x0
        if span_x >= 8.0:
            # Mount fire extinguisher/hydrant box & corridor wayfinding plaque on safe corridor wall
            for idx, frac in enumerate((0.18, 0.82)):
                px = round(x0 + span_x * frac, 3)
                py = round(y0 + 0.14, 3)
                if any(math.hypot(px - kx, py - ky) < krad + 0.45 for kx, ky, krad in keepouts):
                    py = round(y1 - 0.06, 3)
                    yaw = math.pi
                else:
                    py = round(y0 + 0.06, 3)
                    yaw = 0.0
                if any(math.hypot(px - kx, py - ky) < krad + 0.35 for kx, ky, krad in keepouts):
                    continue
                if idx == 0:
                    spec.props.append(
                        PropSpec(
                            prop_id=_uid("corridor_fire_cabinet"),
                            category="sign",
                            room_id=room.room_id,
                            placement="explicit",
                            pose_xyz_yaw=(px, py, round(room.elevation_z + 1.05, 4), round(yaw, 4)),
                            physics_mode="static",
                            attributes={
                                "size_xyz": [0.46, 0.08, 0.62],
                                "procedural": True,
                                "visual_only": True,
                                "dressing_tier": 3,
                                "sign": {
                                    "title": "FIRE HYDRANT",
                                    "color": "#b91c1c",
                                    "lines": ["EMERGENCY", "EXTINGUISHER", "FLOOR " + str(room.floor_index + 1)],
                                },
                            },
                        )
                    )
                else:
                    fl_lbl = str(room.attributes.get("floor_program_label", f"FLOOR {room.floor_index + 1}"))
                    spec.props.append(
                        PropSpec(
                            prop_id=_uid("corridor_wayfinding"),
                            category="sign",
                            room_id=room.room_id,
                            placement="explicit",
                            pose_xyz_yaw=(px, py, round(room.elevation_z + 1.72, 4), round(yaw, 4)),
                            physics_mode="static",
                            attributes={
                                "size_xyz": [0.95, 0.04, 0.36],
                                "procedural": True,
                                "visual_only": True,
                                "dressing_tier": 3,
                                "sign": {
                                    "title": f"LEVEL {room.floor_index + 1}",
                                    "color": "#0f3d5e",
                                    "lines": [fl_lbl[:28], "STAIRS ->  |  ELEVATOR ->"],
                                },
                            },
                        )
                    )
                counts["tier3"] += 1
        return counts

    if room.room_type == "stairwell" or role == "atrium_well":
        return counts

    # Compute corridor-facing interior glass partition panels FIRST so Tier 1 furniture keeps them unobstructed!
    if role in glass_partition_roles:
        from sillage.specs.structure import merged_room_wall_intervals

        rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
        corr_rooms = [
            r
            for r in spec.structure.rooms
            if r.room_id != room.room_id
            and r.floor_index == room.floor_index
            and (r.room_type == "corridor" or "corridor" in r.room_id)
        ]
        corr_door = next(
            (
                op
                for op in spec.structure.openings
                if room.room_id in op.connects
                and any(
                    c != room.room_id
                    and c in rooms_by_id
                    and (rooms_by_id[c].room_type == "corridor" or "corridor" in c)
                    for c in op.connects
                )
            ),
            None,
        )
        candidate_spans: list[tuple[float, float, float, float, float, float, float]] = []
        rm_intervals = merged_room_wall_intervals(poly)
        if corr_door is not None:
            dx, dy = float(corr_door.center_xy[0]), float(corr_door.center_xy[1])
            for sp_iv in rm_intervals:
                tx, ty, nx, ny, d_line, s0, s1 = sp_iv
                if abs(nx * dx + ny * dy - d_line) < 0.05:
                    sd = tx * dx + ty * dy
                    if s0 - 0.02 <= sd <= s1 + 0.02:
                        candidate_spans.append(sp_iv)
                        break
        elif corr_rooms:
            for crm in corr_rooms:
                c_intervals = merged_room_wall_intervals(_room_poly(crm))
                for tx, ty, nx, ny, d_line, s0, s1 in rm_intervals:
                    for ctx, cty, _, _, cd_line, cs0, cs1 in c_intervals:
                        if abs(tx - ctx) <= 1e-3 and abs(ty - cty) <= 1e-3 and abs(d_line - cd_line) <= 0.04:
                            ov_lo, ov_hi = max(s0, cs0), min(s1, cs1)
                            if ov_hi - ov_lo >= 1.2:
                                candidate_spans.append((tx, ty, nx, ny, d_line, ov_lo, ov_hi))
                                break
                    if candidate_spans:
                        break
                if candidate_spans:
                    break

        for tx, ty, nx, ny, d_line, s0, s1 in candidate_spans:
            # Collect all openings on this same wall span so glass panels never collide with doors
            wall_ops = []
            for op2 in spec.structure.openings:
                if room.room_id not in op2.connects:
                    continue
                ox2, oy2 = float(op2.center_xy[0]), float(op2.center_xy[1])
                if abs(nx * ox2 + ny * oy2 - d_line) < 0.05:
                    so2 = tx * ox2 + ty * oy2
                    if s0 - 0.05 <= so2 <= s1 + 0.05:
                        wall_ops.append((so2 - op2.width_m * 0.5 - 0.35, so2 + op2.width_m * 0.5 + 0.35))
            wall_ops.sort()
            # Build available clear sub-spans along [s0, s1]
            free_spans: list[tuple[float, float]] = []
            cur_s = s0
            for o_lo, o_hi in wall_ops:
                if o_lo > cur_s:
                    free_spans.append((cur_s, o_lo))
                cur_s = max(cur_s, o_hi)
            if s1 > cur_s:
                free_spans.append((cur_s, s1))

            gp_list = list(room.attributes.get("glass_partitions") or [])
            ox_l, oy_l = d_line * nx, d_line * ny
            axis_tag = "x" if abs(ty) < 0.02 else ("y" if abs(tx) < 0.02 else "oblique")
            for f_lo, f_hi in free_spans:
                span_len = f_hi - f_lo
                if span_len >= 1.2:
                    gw = round(min(2.6, span_len - 0.2), 2)
                    s_mid = 0.5 * (f_lo + f_hi)
                    gx = round(ox_l + tx * s_mid, 3)
                    gy = round(oy_l + ty * s_mid, 3)
                    gp_list.append(
                        {"center_xy": [gx, gy], "width_m": gw, "height_m": 2.15, "axis": axis_tag}
                    )
                    keepouts.append((gx, gy, gw * 0.52 + 0.35))
                    counts["glass_partitions"] += 1
            if gp_list:
                room.attributes["glass_partitions"] = gp_list
            break

    from sillage.specs.structure import is_axis_aligned, polygon_interior_point

    parts = (
        list(rectangles(room.polygon))
        if (room.polygon and is_axis_aligned(poly))
        else ([] if room.polygon else [room.bounds_xy])
    )
    # Pre-generate wall-aligned candidate poses along all polygon edges
    wall_cands: list[tuple[float, float, float]] = []
    corner_cands: list[tuple[float, float, float]] = []
    for (ax, ay), (bx, by) in edges(poly):
        seg = math.hypot(bx - ax, by - ay)
        if seg < 1.2:
            continue
        # Test inward normal
        tx, ty = (bx - ax) / seg, (by - ay) / seg
        nx, ny = -ty, tx
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        if not contains(poly, mx + nx * 0.25, my + ny * 0.25):
            nx, ny = -nx, -ny
        yaw_in = math.atan2(ny, nx)
        for frac in (0.22, 0.50, 0.78):
            cx = ax + (bx - ax) * frac + nx * 0.42
            cy = ay + (by - ay) * frac + ny * 0.42
            wall_cands.append((cx, cy, yaw_in))
        for end_f in (0.14, 0.86):
            cx = ax + (bx - ax) * end_f + nx * 0.38
            cy = ay + (by - ay) * end_f + ny * 0.38
            corner_cands.append((cx, cy, yaw_in))

    rng.shuffle(wall_cands)
    rng.shuffle(corner_cands)

    # =========================================================================
    # TIER 1 — Domain Hero Add-Ons (appliances, equipment, conveyors, lockers)
    # =========================================================================
    for idx, (cat, sz) in enumerate(_TIER1_BY_ROLE.get(role, [])):
        placed = _try_place_floor_item(
            spec, room, poly, keepouts, fps,
            prop_id=_uid(f"t1_{cat}_{idx}"),
            category=cat,
            size_xyz=sz,
            candidates=wall_cands,
            choose=choose,
            rng=rng,
            physics_mode="static",
            material_hint="steel" if cat in ("conveyor", "locker", "fume_hood", "iv_stand") else "frost",
            tier=1,
        )
        if placed is not None:
            counts["tier1"] += 1

    # =========================================================================
    # TIER 2 — Soft Furnishings (rugs, window curtains, corner plants, pillows)
    # =========================================================================
    # 2A. Area Rug beneath largest sub-rectangle or oblique polygon interior center
    if role in _RUG_PALETTE_BY_ROLE:
        if parts:
            (rx0, ry0), (rx1, ry1) = max(parts, key=lambda b: (b[1][0] - b[0][0]) * (b[1][1] - b[0][1]))
            rw = round(min(2.6, max(1.4, (rx1 - rx0) * 0.48)), 2)
            rd = round(min(1.9, max(1.1, (ry1 - ry0) * 0.44)), 2)
            rcx, rcy = round(0.5 * (rx0 + rx1), 3), round(0.5 * (ry0 + ry1), 3)
        else:
            (bx0, by0), (bx1, by1) = room.bounds_xy
            rw = round(min(2.2, max(1.2, (bx1 - bx0) * 0.35)), 2)
            rd = round(min(1.6, max(1.0, (by1 - by0) * 0.32)), 2)
            ix, iy = polygon_interior_point(poly)
            rcx, rcy = round(ix, 3), round(iy, 3)
        if _point_inside_room_with_margin(poly, rcx, rcy, rw * 0.48, rd * 0.48):
            spec.props.append(
                PropSpec(
                    prop_id=_uid("t2_rug"),
                    category="rug",
                    room_id=room.room_id,
                    placement="explicit",
                    pose_xyz_yaw=(rcx, rcy, round(room.elevation_z + 0.002, 4), 0.0),
                    physics_mode="static",
                    attributes={
                        "size_xyz": [rw, rd, 0.014],
                        "procedural": True,
                        "visual_only": True,
                        "material_hint": _RUG_PALETTE_BY_ROLE[role],
                        "dressing_tier": 2,
                    },
                )
            )
            counts["tier2"] += 1

    # 2B. Window Curtains snapped directly to exterior windows!
    for w_idx, op in enumerate(spec.structure.openings):
        if room.room_id not in op.connects or "exterior" not in op.connects:
            continue
        out_n = exterior_wall_outward_normal(room, op.center_xy)
        if out_n is None:
            continue
        # Step inward from exterior wall; align local +Y thickness with inward normal so drapery lies flat against window
        in_x, in_y = -out_n[0], -out_n[1]
        yaw_in = math.atan2(in_y, in_x) - math.pi / 2.0
        # Tangent vector along window width for left & right drapery panels
        tx, ty = -in_y, in_x
        half_span = op.width_m * 0.46
        for side_tag, sgn in (("L", -1.0), ("R", 1.0)):
            cx = op.center_xy[0] + in_x * 0.08 + tx * (sgn * half_span)
            cy = op.center_xy[1] + in_y * 0.08 + ty * (sgn * half_span)
            if not contains(poly, cx, cy):
                continue
            aid, extra_yaw, fit_scale = _resolve_asset(choose, "curtain", (0.42, 0.14, 1.85), rng)
            attrs: dict[str, Any] = {
                "size_xyz": [0.38, 0.12, 1.85],
                "visual_only": True,
                "dressing_tier": 2,
            }
            if aid is not None:
                attrs["fit_scale"] = fit_scale
            else:
                attrs["procedural"] = True
                attrs["material_hint"] = "linen" if role not in ("hotel_lobby", "exec_suite") else "cocoa"
            spec.props.append(
                PropSpec(
                    prop_id=_uid(f"t2_curtain_{w_idx}_{side_tag}"),
                    category="curtain",
                    room_id=room.room_id,
                    asset_id=aid,
                    placement="explicit",
                    pose_xyz_yaw=(round(cx, 4), round(cy, 4), round(room.elevation_z + 0.55, 4), round(yaw_in + extra_yaw, 4)),
                    physics_mode="static",
                    attributes=attrs,
                )
            )
            counts["tier2"] += 1

    # 2C. Corner Indoor Plant (non-industrial rooms)
    if role not in ("high_rack_storage", "loading_bay", "assembly_line", "tool_locker", "washroom"):
        p_plant = _try_place_floor_item(
            spec, room, poly, keepouts, fps,
            prop_id=_uid("t2_corner_plant"),
            category="plant",
            size_xyz=(0.46, 0.46, 1.30),
            candidates=corner_cands,
            choose=choose,
            rng=rng,
            physics_mode="static",
            material_hint="sage",
            tier=2,
        )
        if p_plant is not None:
            counts["tier2"] += 1

    # 2D. Pillows & Blankets on beds / couches
    room_props_now = [p for p in spec.props if p.room_id == room.room_id and p.parent_prop_id is None]
    for p_idx, host in enumerate(room_props_now):
        if host.category not in ("bed", "couch", "sofa", "hospital_bed") or host.pose_xyz_yaw is None:
            continue
        hx, hy, hz, hyaw = [float(v) for v in host.pose_xyz_yaw]
        hsz = host.attributes.get("size_xyz", (1.8, 1.0, 0.55))
        sup_z = float(host.attributes.get("support_top_z", hz + float(hsz[2]) * 0.65))
        c_y, s_y = math.cos(hyaw), math.sin(hyaw)
        for k, (lx, ly, cat_soft, ssz) in enumerate(
            [(-0.32, 0.0, "pillow", (0.42, 0.34, 0.14)), (0.28, 0.02, "blanket", (0.65, 0.50, 0.08))]
            if "bed" in host.category
            else [(-0.42, 0.0, "pillow", (0.38, 0.36, 0.16)), (0.42, 0.0, "pillow", (0.38, 0.36, 0.16))]
        ):
            wx = hx + lx * c_y - ly * s_y
            wy = hy + lx * s_y + ly * c_y
            aid, extra_yaw, fit_scale = _resolve_asset(choose, cat_soft, ssz, rng)
            attrs_s: dict[str, Any] = {
                "size_xyz": list(ssz),
                "visual_only": True,
                "dressing_tier": 2,
                "snap_to_support": False,
            }
            if aid is not None:
                attrs_s["fit_scale"] = fit_scale
            else:
                attrs_s["procedural"] = True
                attrs_s["material_hint"] = "linen" if k == 0 else "denim"
            spec.props.append(
                PropSpec(
                    prop_id=_uid(f"t2_{cat_soft}_{p_idx}_{k}"),
                    category=cat_soft,
                    room_id=room.room_id,
                    asset_id=aid,
                    parent_prop_id=host.prop_id,
                    placement="explicit",
                    pose_xyz_yaw=(round(wx, 4), round(wy, 4), round(sup_z, 4), round(hyaw + extra_yaw, 4)),
                    physics_mode="static",
                    attributes=attrs_s,
                )
            )
            counts["tier2"] += 1

    # =========================================================================
    # TIER 3 — Wall-Mounted Art, Whiteboards, Clocks, Mirrors & Glass Partitions
    # =========================================================================
    wall_art_specs = _WALL_ART_BY_ROLE.get(role, [("picture", "GALLERY PRINT", "#1e3a5f"), ("clock", "WALL CLOCK", "#334155")])
    art_placed = 0
    for (ax, ay), (bx, by) in edges(poly):
        if art_placed >= len(wall_art_specs):
            break
        seg = math.hypot(bx - ax, by - ay)
        if seg < 2.2:
            continue
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        # Skip exterior window walls or segments right at a door opening
        if any(math.hypot(mx - kx, my - ky) < krad + 0.55 for kx, ky, krad in keepouts):
            continue
        tx, ty = (bx - ax) / seg, (by - ay) / seg
        nx, ny = -ty, tx
        if not contains(poly, mx + nx * 0.20, my + ny * 0.20):
            nx, ny = -nx, -ny
        # Local X is artwork width, local Y is thin depth -> align local +Y with inward wall normal
        yaw_wall = math.atan2(ny, nx) - math.pi / 2.0
        wx = mx + nx * 0.045
        wy = my + ny * 0.045
        cat_art, title_art, color_art = wall_art_specs[art_placed]
        if cat_art == "whiteboard":
            asz = (1.35, 0.04, 0.85)
        elif cat_art == "clock":
            asz = (0.38, 0.05, 0.38)
        elif cat_art == "mirror":
            asz = (0.75, 0.04, 1.15)
        elif cat_art == "tv":
            asz = (1.20, 0.06, 0.72)
        else:
            asz = (0.85, 0.04, 0.62)

        use_sign = cat_art in ("sign", "whiteboard", "poster")
        aid = None
        fit_scale = 1.0
        extra_yaw = 0.0
        if not use_sign:
            aid, extra_yaw, fit_scale = _resolve_asset(choose, cat_art, asz, rng)
        attrs_w: dict[str, Any] = {
            "size_xyz": list(asz),
            "visual_only": True,
            "dressing_tier": 3,
        }
        if aid is not None:
            attrs_w["fit_scale"] = fit_scale
        else:
            attrs_w["procedural"] = True
            if cat_art == "mirror":
                attrs_w["material_hint"] = "mirror"
            else:
                attrs_w["sign"] = {
                    "title": title_art,
                    "color": color_art,
                    "lines": [role.replace("_", " ").upper(), f"LEVEL {room.floor_index + 1}"],
                }
        spec.props.append(
            PropSpec(
                prop_id=_uid(f"t3_wall_{cat_art}_{art_placed}"),
                category=cat_art,
                room_id=room.room_id,
                asset_id=aid,
                placement="explicit",
                pose_xyz_yaw=(round(wx, 4), round(wy, 4), round(room.elevation_z + 1.48, 4), round(yaw_wall + extra_yaw, 4)),
                physics_mode="static",
                attributes=attrs_w,
            )
        )
        art_placed += 1
        counts["tier3"] += 1

    # (Glass partitions already authored prior to Tier 1 so tall furniture keeps them clear.)

    # =========================================================================
    # TIER 4 — Dense Tabletop Micro-Clutter & Personal Floor Traces
    # =========================================================================
    # 4A. Trashcan tucked next to desks/counters
    if role not in ("high_rack_storage", "loading_bay"):
        tc = _try_place_floor_item(
            spec, room, poly, keepouts, fps,
            prop_id=_uid("t4_trashcan"),
            category="trashcan",
            size_xyz=(0.30, 0.30, 0.42),
            candidates=corner_cands + wall_cands,
            choose=choose,
            rng=rng,
            physics_mode="dynamic_pushable",
            mass_kg=1.8,
            material_hint="steel",
            tier=4,
        )
        if tc is not None:
            counts["tier4"] += 1

    # 4B. Personal lived-in floor items (luggage / backpack / shoe / basket) in residential/hotel/office
    floor_clutter_by_role: dict[str, list[tuple[str, tuple[float, float, float], float]]] = {
        "dorm_quad": [("backpack", (0.36, 0.26, 0.44), 2.0), ("shoe", (0.30, 0.24, 0.14), 0.6), ("basket", (0.42, 0.34, 0.32), 1.5)],
        "dorm_double": [("backpack", (0.36, 0.26, 0.44), 2.0), ("shoe", (0.30, 0.24, 0.14), 0.6)],
        "apt_living": [("basket", (0.42, 0.34, 0.32), 1.5), ("shoe", (0.30, 0.24, 0.14), 0.6)],
        "guest_king": [("luggage", (0.55, 0.32, 0.68), 8.0), ("shoe", (0.30, 0.24, 0.14), 0.6)],
        "exec_suite": [("luggage", (0.55, 0.32, 0.68), 8.0), ("basket", (0.40, 0.32, 0.30), 1.5)],
        "open_office": [("backpack", (0.36, 0.26, 0.44), 2.0), ("box", (0.42, 0.34, 0.32), 2.5)],
        "exec_office": [("backpack", (0.36, 0.26, 0.44), 2.0)],
        "wet_lab": [("box", (0.42, 0.34, 0.32), 3.0)],
        "pharmacy_lab": [("box", (0.42, 0.34, 0.32), 3.0)],
        "assembly_line": [("box", (0.48, 0.38, 0.36), 4.0), ("box", (0.42, 0.34, 0.30), 3.0), ("box", (0.36, 0.30, 0.28), 2.5)],
        "loading_bay": [("box", (0.52, 0.42, 0.40), 5.0), ("box", (0.44, 0.36, 0.34), 3.5), ("box", (0.38, 0.32, 0.28), 2.8)],
        "high_rack_storage": [("box", (0.50, 0.40, 0.38), 4.5), ("box", (0.42, 0.36, 0.32), 3.2), ("box", (0.36, 0.30, 0.26), 2.5)],
        "tool_locker": [("box", (0.42, 0.34, 0.30), 3.5), ("box", (0.36, 0.28, 0.26), 2.5)],
    }
    for f_idx, (f_cat, f_sz, f_mass) in enumerate(floor_clutter_by_role.get(role, [])):
        placed_f = _try_place_floor_item(
            spec, room, poly, keepouts, fps,
            prop_id=_uid(f"t4_{f_cat}_{f_idx}"),
            category=f_cat,
            size_xyz=f_sz,
            candidates=wall_cands + corner_cands,
            choose=choose,
            rng=rng,
            physics_mode="dynamic_pushable",
            mass_kg=f_mass,
            material_hint="cocoa" if f_cat in ("luggage", "backpack", "shoe") else "cardboard",
            tier=4,
        )
        if placed_f is not None:
            counts["tier4"] += 1

    # 4C. Dense collision-free tabletop micro-clutter (keyboards, mice, lamps, pens, books, plates, coffeemakers)
    # Skip industrial machine bays where tables/conveyors aren't office/dining surfaces.
    receptacles = (
        []
        if role in ("assembly_line", "high_rack_storage", "loading_bay")
        else [
            p for p in spec.props
            if p.room_id == room.room_id
            and p.parent_prop_id is None
            and p.category in ("desk", "table", "counter", "checkout_counter", "conference_table", "dining_table", "coffee_table", "cabinet")
            and p.pose_xyz_yaw is not None
        ]
    )
    # Index existing children positions per receptacle to guarantee ZERO overlap
    children_xy: dict[str, list[tuple[float, float, float]]] = {}
    for p in spec.props:
        if p.room_id == room.room_id and p.parent_prop_id and p.pose_xyz_yaw is not None:
            sz_c = p.attributes.get("size_xyz", (0.18, 0.18, 0.15))
            children_xy.setdefault(p.parent_prop_id, []).append(
                (float(p.pose_xyz_yaw[0]), float(p.pose_xyz_yaw[1]), max(float(sz_c[0]), float(sz_c[1])) * 0.55)
            )

    tabletop_kits: dict[str, list[tuple[str, tuple[float, float, float], float]]] = {
        "desk": [
            ("keyboard", (0.44, 0.16, 0.03), 0.6),
            ("mouse", (0.11, 0.07, 0.04), 0.15),
            ("lamp", (0.20, 0.20, 0.42), 1.2),
            ("pen", (0.15, 0.04, 0.03), 0.05),
            ("book", (0.24, 0.18, 0.04), 0.6),
        ],
        "counter": [
            ("coffeemaker" if role in ("break_lounge", "cafe_bistro", "all_day_dining") else "book", (0.26, 0.22, 0.32), 1.8),
            ("microwave" if role in ("break_lounge", "apt_living") else "bottle", (0.46, 0.34, 0.28) if role in ("break_lounge", "apt_living") else (0.10, 0.10, 0.24), 4.0 if role in ("break_lounge", "apt_living") else 0.5),
            ("cup", (0.10, 0.10, 0.12), 0.25),
            ("tray", (0.34, 0.24, 0.04), 0.4),
        ],
        "table": [
            ("plate" if role in ("cafe_bistro", "food_court", "all_day_dining", "break_lounge", "apt_living") else "book", (0.24, 0.24, 0.03), 0.35),
            ("bowl" if role in ("cafe_bistro", "food_court", "all_day_dining", "break_lounge") else "cup", (0.16, 0.16, 0.08), 0.3),
            ("lamp", (0.20, 0.20, 0.38), 1.0),
            ("pen", (0.15, 0.04, 0.03), 0.05),
        ],
    }

    # Index all non-visual explicit props in the room with generous clearance (accounts for GRScenes chair backs & mesh bounds)
    room_solids: list[tuple[str, float, float, float, float, float, float]] = []
    for p in spec.props:
        if p.room_id != room.room_id or p.attributes.get("visual_only") or p.pose_xyz_yaw is None:
            continue
        psz = p.attributes.get("size_xyz", (0.45, 0.45, 0.45))
        px, py, pz, pyaw = [float(v) for v in p.pose_xyz_yaw]
        cp, sp = abs(math.cos(pyaw)), abs(math.sin(pyaw))
        extra_xy = 0.24 if p.category in ("chair", "stool", "office_chair", "armchair", "bench") else 0.12
        extra_z = 0.35 if p.category in ("chair", "stool", "office_chair", "armchair") else 0.15
        phx = 0.5 * (float(psz[0]) * cp + float(psz[1]) * sp) + extra_xy
        phy = 0.5 * (float(psz[0]) * sp + float(psz[1]) * cp) + extra_xy
        room_solids.append((p.prop_id, px - phx, py - phy, pz - 0.10, px + phx, py + phy, pz + float(psz[2]) + extra_z))

    for r_idx, rec in enumerate(receptacles[:4]):
        rx, ry, rz, ryaw = [float(v) for v in rec.pose_xyz_yaw]  # type: ignore[misc]
        rsz = rec.attributes.get("size_xyz", (1.2, 0.65, 0.75))
        sup_z = float(rec.attributes.get("support_top_z", rz + float(rsz[2])))
        rel_h = sup_z - room.elevation_z
        if rel_h < 0.35 or rel_h > 1.18:
            continue
        c_y, s_y = math.cos(ryaw), math.sin(ryaw)

        kit_key = "desk" if rec.category == "desk" else ("counter" if "counter" in rec.category else "table")
        kit = tabletop_kits.get(kit_key, tabletop_kits["table"])
        # Up to 3 collision-free micro items strictly inside the receptacle footprint
        occupied = children_xy.setdefault(rec.prop_id, [])
        added_here = 0
        for k_idx, (cat_m, sz_m, mass_m) in enumerate(kit):
            if added_here >= 3:
                break
            rad_m = max(sz_m[0], sz_m[1]) * 0.52
            max_ox = 0.5 * float(rsz[0]) - rad_m - 0.05
            max_oy = 0.5 * float(rsz[1]) - rad_m - 0.05
            if max_ox < 0.0 or max_oy < 0.0:
                continue
            slot_grid = [
                (-max_ox * 0.85, -max_oy * 0.70),
                (0.0, -max_oy * 0.75),
                (max_ox * 0.85, -max_oy * 0.70),
                (-max_ox * 0.80, max_oy * 0.70),
                (max_ox * 0.80, max_oy * 0.70),
                (0.0, 0.0),
            ]
            for ox, oy in slot_grid:
                wx = rx + ox * c_y - oy * s_y
                wy = ry + ox * s_y + oy * c_y
                if not _point_inside_room_with_margin(poly, wx, wy, rad_m + 0.04, rad_m + 0.04):
                    continue
                if any(math.hypot(wx - ex, wy - ey) < (rad_m + erad + 0.05) for ex, ey, erad in occupied):
                    continue
                # Guarantee zero 3D overlap with any neighboring non-parent prop (e.g. adjacent desk/cabinet)
                mx0, my0, mz0 = wx - rad_m - 0.05, wy - rad_m - 0.05, sup_z - 0.02
                mx1, my1, mz1 = wx + rad_m + 0.05, wy + rad_m + 0.05, sup_z + sz_m[2] + 0.04
                if any(
                    oid != rec.prop_id
                    and not (mx1 <= ox0 or mx0 >= ox1 or my1 <= oy0 or my0 >= oy1 or mz1 <= oz0 or mz0 >= oz1)
                    for oid, ox0, oy0, oz0, ox1, oy1, oz1 in room_solids
                ):
                    continue
                aid, extra_yaw, fit_scale = _resolve_asset(choose, cat_m, sz_m, rng)
                attrs_m: dict[str, Any] = {
                    "size_xyz": list(sz_m),
                    "snap_to_support": True,
                    "dressing_tier": 4,
                }
                if aid is not None:
                    attrs_m["fit_scale"] = fit_scale
                else:
                    attrs_m["procedural"] = True
                    attrs_m["material_hint"] = "steel" if cat_m in ("keyboard", "mouse", "microwave", "coffeemaker") else "frost"
                prop_id_m = _uid(f"t4_{cat_m}_{r_idx}_{k_idx}")
                spec.props.append(
                    PropSpec(
                        prop_id=prop_id_m,
                        category=cat_m,
                        room_id=room.room_id,
                        asset_id=aid,
                        parent_prop_id=rec.prop_id,
                        placement="explicit",
                        pose_xyz_yaw=(round(wx, 4), round(wy, 4), round(sup_z, 4), round(ryaw + extra_yaw + rng.uniform(-0.18, 0.18), 4)),
                        # Tiny tabletop micro-clutter (< 1.5 kg) stays static on intact L1 so hollow GRScenes sinks/tables
                        # never drop a cup through a concave collider; `causal_planner` releases them to dynamic on disaster!
                        physics_mode="static" if mass_m < 1.5 else "dynamic_pushable",
                        mass_kg=mass_m,
                        attributes=attrs_m,
                    )
                )
                occupied.append((wx, wy, rad_m))
                room_solids.append((prop_id_m, wx - rad_m, wy - rad_m, sup_z, wx + rad_m, wy + rad_m, sup_z + sz_m[2]))
                added_here += 1
                counts["tier4"] += 1
                break

    return counts


def dress_building_interiors(
    spec: WorldSpec,
    *,
    choose: Callable | None = None,
    seed: int = 42,
    dressing_level: str = "rich",
    glass_partition_roles: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Run 4-tier dressing across every room in `spec` and return summary metrics."""
    totals = {"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0, "glass_partitions": 0}
    per_room: dict[str, dict[str, int]] = {}
    for idx, room in enumerate(spec.structure.rooms):
        res = dress_room_4tier(
            spec,
            room,
            choose=choose,
            seed=seed + idx * 13,
            dressing_level=dressing_level,
            glass_partition_roles=glass_partition_roles,
        )
        per_room[room.room_id] = res
        for k in totals:
            totals[k] += res[k]
    func_rooms = [r for r in spec.structure.rooms if r.room_type not in ("corridor", "stairwell") and r.attributes.get("role") != "atrium_well"]
    avg_props = round(len(spec.props) / max(1, len(func_rooms)), 2)
    return {
        "dressing_level": dressing_level,
        "totals": totals,
        "total_added": totals["tier1"] + totals["tier2"] + totals["tier3"] + totals["tier4"],
        "total_props": len(spec.props),
        "functional_rooms": len(func_rooms),
        "avg_props_per_functional_room": avg_props,
        "glass_partitions_added": totals["glass_partitions"],
    }
