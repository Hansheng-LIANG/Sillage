"""Room-Attribute-First Functional Grouping Furnisher & Collision-Free Actor Path Planner.

Pipeline for each room:
  Stage 1: Resolve Room Semantic Profile (room_type, style, density, allowed_asset_sources)
  Stage 2: Place Functional Groups (sofa+coffee_table+TV, desk+chair+monitor+cup,
           bed+nightstand+lamp, conference_table+chairs, warehouse racks+pallets+bins)
           with canonical facing orientation & keepout checks (never blocking doors/stairs)
  Stage 3: Enrich periphery (corner plants, wall bookshelves/cabinets, trash cans)
  Stage 4: Plan collision-free multi-waypoint pedestrian routes on a 2D occupancy grid
           (supporting both intra-room and cross-room social navigation without prop clipping).
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from typing import Any

from sillage.specs.world_spec import (
    ActorSpec,
    ElevationTransitionSpec,
    OpeningSpec,
    PropSpec,
    RoomSpec,
)

# Conservative nominal (width_x, depth_y) footprints in meters for layout reservation
# before exact USD bounding boxes are inspected by indoor_compiler.py.
NOMINAL_FOOTPRINT: dict[str, tuple[float, float]] = {
    "sofa": (2.0, 0.90),
    "bed": (2.0, 1.65),
    "coffee_table": (1.10, 0.65),
    "dining_table": (1.50, 0.90),
    "conference_table": (2.20, 1.10),
    "table": (1.20, 0.75),
    "desk": (1.40, 0.75),
    "packing_table": (1.50, 0.85),
    "cabinet": (1.20, 0.50),
    "bookshelf": (1.20, 0.45),
    "shelf": (1.30, 0.50),
    "industrial_rack": (1.60, 0.65),
    "nightstand": (0.50, 0.45),
    "chair": (0.58, 0.58),
    "office_chair": (0.62, 0.62),
    "armchair": (0.78, 0.78),
    "stool": (0.45, 0.45),
    "plant": (0.52, 0.52),
    "trash_can": (0.36, 0.36),
    "cardboard_box": (0.44, 0.40),
    "storage_box": (0.50, 0.45),
    "pallet": (1.20, 1.00),
    "klt_bin": (0.55, 0.42),
    "dolly": (0.90, 0.65),
    "shopping_trolley": (0.85, 0.58),
    "refrigerator": (0.75, 0.75),
    "washingmachine": (0.68, 0.68),
    "tv": (0.95, 0.20),
    "monitor": (0.52, 0.22),
    "laptop": (0.36, 0.26),
    "keyboard": (0.42, 0.16),
    "lamp": (0.28, 0.28),
    "book": (0.24, 0.18),
    "cup": (0.12, 0.12),
    "bottle": (0.10, 0.10),
    "plate": (0.26, 0.26),
    "decoration": (0.25, 0.25),
    "hospital_bed": (2.10, 1.00),
    "medical_monitor": (0.55, 0.50),
    "iv_stand": (0.50, 0.50),
    "fume_hood": (1.60, 0.85),
    "lab_bench": (1.80, 0.85),
    "microscope": (0.28, 0.26),
    "checkout_counter": (1.80, 0.80),
    "display_fridge": (1.00, 0.72),
    "rubble_pile": (0.95, 0.85),
}

ROOM_PROFILES: dict[str, dict[str, Any]] = {
    "living_room": {
        "style": "warm_home",
        "allowed_sources": ["grscenes_home"],
        "group_kind": "lounge",
        "peripherals": ["bookshelf", "plant", "plant", "trash_can"],
        "tabletop": ["book", "cup", "decoration"],
    },
    "lounge": {
        "style": "modern_corporate",
        "allowed_sources": ["grscenes_commercial", "grscenes_home"],
        "group_kind": "lounge",
        "peripherals": ["plant", "cabinet", "trash_can"],
        "tabletop": ["cup", "book"],
    },
    "bedroom": {
        "style": "warm_home",
        "allowed_sources": ["grscenes_home"],
        "group_kind": "bedroom",
        "peripherals": ["cabinet", "plant", "trash_can"],
        "tabletop": ["lamp", "book"],
    },
    "study": {
        "style": "warm_home",
        "allowed_sources": ["grscenes_home", "grscenes_commercial"],
        "group_kind": "workstation",
        "peripherals": ["bookshelf", "plant", "trash_can"],
        "tabletop": ["laptop", "book", "cup"],
    },
    "office": {
        "style": "modern_corporate",
        "allowed_sources": ["grscenes_commercial"],
        "group_kind": "workstation",
        "peripherals": ["cabinet", "bookshelf", "plant", "trash_can"],
        "tabletop": ["monitor", "keyboard", "cup"],
    },
    "meeting_room": {
        "style": "modern_corporate",
        "allowed_sources": ["grscenes_commercial"],
        "group_kind": "conference",
        "peripherals": ["cabinet", "plant", "trash_can"],
        "tabletop": ["laptop", "cup", "book"],
    },
    "dining_room": {
        "style": "warm_home",
        "allowed_sources": ["grscenes_home"],
        "group_kind": "dining",
        "peripherals": ["cabinet", "plant", "trash_can"],
        "tabletop": ["plate", "cup", "bottle"],
    },
    "cafe_area": {
        "style": "commercial",
        "allowed_sources": ["grscenes_commercial", "grscenes_home"],
        "group_kind": "dining",
        "peripherals": ["plant", "shelf", "trash_can"],
        "tabletop": ["cup", "plate", "bottle"],
    },
    "kitchen": {
        "style": "warm_home",
        "allowed_sources": ["grscenes_home"],
        "group_kind": "kitchen",
        "peripherals": ["refrigerator", "cabinet", "trash_can"],
        "tabletop": ["plate", "cup", "bottle"],
    },
    "storage_bay": {
        "style": "industrial",
        "allowed_sources": ["isaac_props", "grscenes_commercial"],
        "group_kind": "warehouse",
        "peripherals": ["pallet", "klt_bin", "storage_box"],
        "tabletop": ["klt_bin", "storage_box"],
    },
    "loading_zone": {
        "style": "industrial",
        "allowed_sources": ["isaac_props", "grscenes_commercial"],
        "group_kind": "warehouse",
        "peripherals": ["pallet", "dolly", "klt_bin"],
        "tabletop": ["storage_box"],
    },
    "packing_room": {
        "style": "industrial",
        "allowed_sources": ["isaac_props", "grscenes_commercial"],
        "group_kind": "warehouse",
        "peripherals": ["packing_table", "klt_bin", "storage_box"],
        "tabletop": ["klt_bin", "storage_box"],
    },
    "utility_room": {
        "style": "industrial",
        "allowed_sources": ["isaac_props", "grscenes_commercial"],
        "group_kind": "warehouse",
        "peripherals": ["shelf", "storage_box", "trash_can"],
        "tabletop": ["storage_box"],
    },
    "retail_hall": {
        "style": "commercial",
        "allowed_sources": ["grscenes_commercial"],
        "group_kind": "retail",
        "peripherals": ["shelf", "shopping_trolley", "plant", "trash_can"],
        "tabletop": ["bottle", "decoration", "cup"],
    },
    "showroom": {
        "style": "commercial",
        "allowed_sources": ["grscenes_commercial"],
        "group_kind": "retail",
        "peripherals": ["plant", "shelf", "cabinet"],
        "tabletop": ["decoration", "laptop"],
    },
    "lobby": {
        "style": "modern_corporate",
        "allowed_sources": ["grscenes_commercial"],
        "group_kind": "lobby",
        "peripherals": ["plant", "plant", "trash_can"],
        "tabletop": ["monitor", "book"],
    },
    "atrium": {
        "style": "commercial",
        "allowed_sources": ["grscenes_commercial"],
        "group_kind": "lobby",
        "peripherals": ["plant", "plant", "trash_can"],
        "tabletop": ["cup", "decoration"],
    },
    "clinic_room": {
        "style": "clinical",
        "allowed_sources": ["gen3d", "grscenes_commercial", "grscenes_home"],
        "group_kind": "clinic",
        "peripherals": ["medical_monitor", "cabinet", "trash_can", "plant"],
        "tabletop": ["monitor", "bottle"],
    },
    "ward": {
        "style": "clinical",
        "allowed_sources": ["gen3d", "grscenes_home", "grscenes_commercial"],
        "group_kind": "bedroom",
        "peripherals": ["iv_stand", "cabinet", "chair", "trash_can"],
        "tabletop": ["bottle", "cup"],
    },
    "classroom": {
        "style": "institutional",
        "allowed_sources": ["grscenes_commercial", "gen3d"],
        "group_kind": "classroom",
        "peripherals": ["bookshelf", "trash_can", "plant"],
        "tabletop": ["book", "laptop"],
    },
    "entryway": {
        "style": "warm_home",
        "allowed_sources": ["grscenes_home", "grscenes_commercial", "gen3d"],
        "group_kind": "corridor",
        "peripherals": ["cabinet", "plant", "trash_can"],
        "tabletop": ["decoration"],
    },
    "bathroom": {
        "style": "clinical",
        "allowed_sources": ["grscenes_home", "grscenes_commercial", "gen3d"],
        "group_kind": "corridor",
        "peripherals": ["cabinet", "trash_can"],
        "tabletop": ["bottle"],
    },
    "corridor": {
        "style": "corridor",
        "allowed_sources": ["grscenes_commercial", "isaac_props", "gen3d"],
        "group_kind": "corridor",
        "peripherals": ["trash_can", "plant"],
        "tabletop": [],
    },
}


@dataclass
class _PlacedBox:
    prop_id: str
    floor_index: int
    x0: float
    y0: float
    x1: float
    y1: float


def _box_overlaps(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 0.08,
) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _oriented_aabb(
    cx: float, cy: float, w: float, d: float, yaw: float
) -> tuple[float, float, float, float]:
    """Compute world AABB where local +X is forward depth `d` (facing direction `yaw`) and local +Y is width `w`."""
    c = abs(math.cos(yaw))
    s = abs(math.sin(yaw))
    hx = 0.5 * (d * c + w * s)
    hy = 0.5 * (d * s + w * c)
    return (cx - hx, cy - hy, cx + hx, cy + hy)


class _RoomPlacer:
    """Collision- and keepout-aware 2D placer scoped to a single room."""

    def __init__(
        self,
        room: RoomSpec,
        openings: list[OpeningSpec],
        transitions: list[ElevationTransitionSpec],
        rng: random.Random,
    ) -> None:
        self.room = room
        self.rng = rng
        (self.x0, self.y0), (self.x1, self.y1) = room.bounds_xy
        self.w = self.x1 - self.x0
        self.h = self.y1 - self.y0
        self.cx = (self.x0 + self.x1) * 0.5
        self.cy = (self.y0 + self.y1) * 0.5
        self.wall_margin = 0.16
        self.placed: list[_PlacedBox] = []
        self.keepouts: list[tuple[float, float, float, float]] = []

        # Doorways, windows, and stairs connecting this room define strict keepouts
        self.blocked_walls: set[str] = set()
        self.window_walls: set[str] = set()
        for op in openings:
            if room.room_id not in op.connects:
                continue
            ox, oy = op.center_xy
            r = max(0.85, op.width_m * 0.62)
            if "exterior" in op.connects:
                vertical = abs(ox - self.x0) < 0.01 or abs(ox - self.x1) < 0.01
                if vertical:
                    self.window_walls.add(
                        "west" if abs(ox - self.x0) < 0.01 else "east"
                    )
                else:
                    self.window_walls.add(
                        "south" if abs(oy - self.y0) < 0.01 else "north"
                    )
                dx, dy = 0.35, op.width_m * 0.5
                if not vertical:
                    dx, dy = dy, dx
                self.keepouts.append(
                    (
                        ox - dx,
                        oy - dy,
                        ox + dx,
                        oy + dy,
                    )
                )
            else:
                # Reserve the aperture width along the wall and the approach normal to it.
                rx, ry = r, r
                if op.door_mode == "open" or op.door_mode == "none":
                    if abs(ox - self.x0) < 0.25 or abs(ox - self.x1) < 0.25:
                        rx = min(rx, 1.15)
                    else:
                        ry = min(ry, 1.15)
                self.keepouts.append((ox - rx, oy - ry, ox + rx, oy + ry))
                if abs(ox - self.x0) < 0.25:
                    self.blocked_walls.add("west")
                elif abs(ox - self.x1) < 0.25:
                    self.blocked_walls.add("east")
                elif abs(oy - self.y0) < 0.25:
                    self.blocked_walls.add("south")
                elif abs(oy - self.y1) < 0.25:
                    self.blocked_walls.add("north")

        for tr in transitions:
            if room.room_id in (tr.from_room, tr.to_room):
                for px, py in (tr.start_xy, tr.end_xy):
                    self.keepouts.append((px - 1.15, py - 1.15, px + 1.15, py + 1.15))
                if tr.floor_cutout_xy is not None:
                    (cx0, cy0), (cx1, cy1) = tr.floor_cutout_xy
                    self.keepouts.append(
                        (cx0 - 0.55, cy0 - 0.55, cx1 + 0.55, cy1 + 0.55)
                    )

        # Protect robot spawn zone in start_hall
        if room.room_id == "start_hall":
            sx = self.x0 + self.w * 0.28
            sy = self.cy
            self.keepouts.append((sx - 0.95, sy - 0.95, sx + 0.95, sy + 0.95))

    def focal_wall(self) -> str:
        """Pick the cleanest interior wall (preferring walls without doors/windows)."""
        candidates = ["north", "south", "west", "east"]
        clear = [w for w in candidates if w not in self.blocked_walls]
        pool = clear if clear else candidates
        # Prefer longer wall for large furniture groups
        scored = []
        for w in pool:
            length = self.w if w in ("north", "south") else self.h
            scored.append((length + self.rng.uniform(-0.3, 0.3), w))
        scored.sort(reverse=True)
        return scored[0][1]

    def can_place(
        self, cx: float, cy: float, w: float, d: float, yaw: float, pad: float = 0.08
    ) -> bool:
        bx0, by0, bx1, by1 = _oriented_aabb(cx, cy, w, d, yaw)
        if bx0 < self.x0 + self.wall_margin or bx1 > self.x1 - self.wall_margin:
            return False
        if by0 < self.y0 + self.wall_margin or by1 > self.y1 - self.wall_margin:
            return False
        if self.room.polygon:
            from sillage.specs.structure import contains

            m = 0.14
            mx, my = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
            pts = (
                (bx0 - m, by0 - m),
                (bx0 - m, by1 + m),
                (bx1 + m, by0 - m),
                (bx1 + m, by1 + m),
                (mx, by0 - m),
                (mx, by1 + m),
                (bx0 - m, my),
                (bx1 + m, my),
                (mx, my),
            )
            if any(not contains(self.room.polygon, px, py) for px, py in pts):
                return False
        cand = (bx0, by0, bx1, by1)
        for ko in self.keepouts:
            if _box_overlaps(cand, ko, pad=0.0):
                return False
        for pb in self.placed:
            if _box_overlaps(cand, (pb.x0, pb.y0, pb.x1, pb.y1), pad=pad):
                return False
        return True

    def reserve(
        self, prop_id: str, cx: float, cy: float, w: float, d: float, yaw: float
    ) -> _PlacedBox:
        bx0, by0, bx1, by1 = _oriented_aabb(cx, cy, w, d, yaw)
        pb = _PlacedBox(
            prop_id=prop_id,
            floor_index=self.room.floor_index,
            x0=bx0,
            y0=by0,
            x1=bx1,
            y1=by1,
        )
        self.placed.append(pb)
        return pb

    def wall_anchor(
        self, wall: str, frac: float, depth: float
    ) -> tuple[float, float, float, tuple[float, float]]:
        """Return (x, y, yaw_facing_into_room, inward_unit_vec) along a wall."""
        pad = (
            0.40 if wall in self.window_walls else self.wall_margin + 0.08
        ) + depth * 0.5
        if wall == "north":
            return (self.x0 + self.w * frac, self.y1 - pad, -math.pi * 0.5, (0.0, -1.0))
        if wall == "south":
            return (self.x0 + self.w * frac, self.y0 + pad, math.pi * 0.5, (0.0, 1.0))
        if wall == "east":
            return (self.x1 - pad, self.y0 + self.h * frac, math.pi, (-1.0, 0.0))
        return (self.x0 + pad, self.y0 + self.h * frac, 0.0, (1.0, 0.0))


def furnish_rooms_with_groups(
    rooms: list[RoomSpec],
    openings: list[OpeningSpec],
    transitions: list[ElevationTransitionSpec],
    seed: int = 0,
    theme: str = "office_corridor",
) -> tuple[list[PropSpec], list[_PlacedBox]]:
    """Stage 1->2->3 semantic room furnisher returning PropSpecs + reserved 2D AABBs."""
    rng = random.Random(seed + 7919)
    props: list[PropSpec] = []
    all_boxes: list[_PlacedBox] = []
    counter = 0

    def _next_id(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}_{counter:03d}"

    def _add_prop(
        placer: _RoomPlacer,
        category: str,
        cx: float,
        cy: float,
        yaw: float,
        allowed_sources: list[str],
        group_id: str,
        physics_mode: str = "static",
        mass_kg: float | None = None,
        extra_attrs: dict[str, Any] | None = None,
        pad: float = 0.08,
    ) -> PropSpec | None:
        w, d = NOMINAL_FOOTPRINT.get(category, (0.65, 0.65))
        if not placer.can_place(cx, cy, w, d, yaw, pad=pad):
            return None
        pid = _next_id(f"{placer.room.room_id}_{category}")
        placer.reserve(pid, cx, cy, w, d, yaw)
        p = PropSpec(
            prop_id=pid,
            category=category,
            room_id=placer.room.room_id,
            placement="explicit",
            pose_xyz_yaw=(
                round(cx, 3),
                round(cy, 3),
                round(placer.room.elevation_z, 3),
                round(yaw, 4),
            ),
            group_id=group_id,
            allowed_sources=list(allowed_sources),
            physics_mode=physics_mode,  # type: ignore[arg-type]
            mass_kg=mass_kg,
            attributes={
                "theme": theme,
                "room_type": placer.room.room_type,
                **(extra_attrs or {}),
            },
        )
        props.append(p)
        return p

    def _add_tabletop_items(
        parent: PropSpec,
        categories: list[str],
        allowed_sources: list[str],
        group_id: str,
    ) -> None:
        for idx, cat in enumerate(categories):
            pid = _next_id(f"{parent.room_id}_{cat}")
            props.append(
                PropSpec(
                    prop_id=pid,
                    category=cat,
                    room_id=parent.room_id,
                    placement="on_surface",
                    parent_prop_id=parent.prop_id,
                    group_id=group_id,
                    allowed_sources=list(allowed_sources),
                    physics_mode="static",
                    attributes={"theme": theme, "surface_slot": idx},
                )
            )

    for room in rooms:
        # Stage 1: Populate Room Semantic Attributes
        profile = ROOM_PROFILES.get(room.room_type, ROOM_PROFILES["office"])
        if not room.allowed_asset_sources:
            room.allowed_asset_sources = list(profile["allowed_sources"])
        if room.style == "modern":
            room.style = str(profile["style"])
        room.attributes.setdefault("group_kind", profile["group_kind"])
        sources = room.allowed_asset_sources
        placer = _RoomPlacer(room, openings, transitions, rng)
        gkind = profile["group_kind"]
        density_mult = {"sparse": 0.65, "normal": 1.0, "cluttered": 1.35}.get(
            room.density, 1.0
        )

        # Stage 2: Functional Grouping Templates
        if gkind == "corridor":
            # Keep central corridor spine clear; place 1 dynamic pushable box near side wall
            dx_span = placer.w
            dy_span = placer.h
            if dx_span >= dy_span:
                bx = placer.x0 + dx_span * rng.uniform(0.38, 0.64)
                by = rng.choice([placer.y0 + 0.42, placer.y1 - 0.42])
            else:
                bx = rng.choice([placer.x0 + 0.42, placer.x1 - 0.42])
                by = placer.y0 + dy_span * rng.uniform(0.38, 0.64)
            _add_prop(
                placer,
                "cardboard_box",
                bx,
                by,
                rng.uniform(-0.2, 0.2),
                ["isaac_props", "grscenes_commercial"],
                group_id=f"{room.room_id}_corr_obs",
                physics_mode="dynamic_pushable",
                mass_kg=round(rng.uniform(2.0, 3.5), 1),
                extra_attrs={"pushable": True, "zone": "corridor"},
                pad=0.02,
            )

        elif gkind == "lounge":
            gid = f"{room.room_id}_lounge_grp"
            fw = placer.focal_wall()
            sx, sy, syaw, (ix, iy) = placer.wall_anchor(fw, 0.50, 0.90)
            sofa = _add_prop(placer, "sofa", sx, sy, syaw, sources, gid)
            if sofa is not None:
                # Coffee table directly in front of sofa
                tx, ty = sx + ix * 1.15, sy + iy * 1.15
                ctable = _add_prop(placer, "coffee_table", tx, ty, syaw, sources, gid)
                if ctable is not None:
                    _add_tabletop_items(ctable, profile["tabletop"][:2], sources, gid)
                # Side armchair angled toward coffee table
                perp_x, perp_y = -iy, ix
                for sign in (1.0, -1.0):
                    ax = tx + perp_x * sign * 1.15
                    ay = ty + perp_y * sign * 1.15
                    ayaw = math.atan2(ty - ay, tx - ax)
                    if (
                        _add_prop(
                            placer,
                            "armchair",
                            ax,
                            ay,
                            ayaw,
                            sources,
                            gid,
                            physics_mode="static",
                        )
                        is not None
                    ):
                        break
                # Opposite TV console + TV on_surface
                opp = {
                    "north": "south",
                    "south": "north",
                    "east": "west",
                    "west": "east",
                }[fw]
                for frac in (0.5, 0.68, 0.32, 0.80, 0.20):
                    vx, vy, vyaw, _ = placer.wall_anchor(opp, frac, 0.50)
                    tv_cab = _add_prop(placer, "cabinet", vx, vy, vyaw, sources, gid)
                    if tv_cab is not None:
                        _add_tabletop_items(tv_cab, ["tv"], sources, gid)
                        break

        elif gkind == "bedroom":
            gid = f"{room.room_id}_sleep_grp"
            fw = placer.focal_wall()
            bx, by, byaw, (ix, iy) = placer.wall_anchor(fw, 0.50, 1.65)
            bed = _add_prop(placer, "bed", bx, by, byaw, sources, gid)
            if bed is not None:
                perp_x, perp_y = -iy, ix
                for sign in (-1.0, 1.0):
                    nx = bx + perp_x * sign * 1.35 - ix * 0.45
                    ny = by + perp_y * sign * 1.35 - iy * 0.45
                    ns = _add_prop(placer, "nightstand", nx, ny, byaw, sources, gid)
                    if ns is not None:
                        _add_tabletop_items(
                            ns, ["lamp"] if sign < 0 else ["book"], sources, gid
                        )
            # Wardrobe against an adjacent clear wall
            for w_alt in ("west", "east", "north", "south"):
                if w_alt != fw and w_alt not in placer.blocked_walls:
                    wx, wy, wyaw, _ = placer.wall_anchor(w_alt, 0.50, 0.50)
                    if (
                        _add_prop(placer, "cabinet", wx, wy, wyaw, sources, gid)
                        is not None
                    ):
                        break

        elif gkind == "workstation":
            # Place 1–2 complete workstations (desk + chair facing desk + monitor/keyboard/cup + trash can)
            n_desks = 2 if (placer.w * placer.h >= 24.0 and density_mult >= 1.0) else 1
            walls_order = [
                w
                for w in ("north", "south", "west", "east")
                if w not in placer.blocked_walls
            ]
            if not walls_order:
                walls_order = ["north", "south"]
            placed_desks = 0
            for wi, wall in enumerate(walls_order):
                for frac in (
                    (0.33, 0.67)
                    if n_desks > 1
                    and (placer.w if wall in ("north", "south") else placer.h) >= 5.0
                    else (0.50,)
                ):
                    if placed_desks >= n_desks:
                        break
                    gid = f"{room.room_id}_ws_{placed_desks + 1:02d}"
                    dx, dy, dyaw, (ix, iy) = placer.wall_anchor(wall, frac, 0.75)
                    desk = _add_prop(placer, "desk", dx, dy, dyaw, sources, gid)
                    if desk is None:
                        continue
                    placed_desks += 1
                    _add_tabletop_items(desk, profile["tabletop"][:3], sources, gid)
                    # Chair tucked in front of desk facing the desk
                    cx, cy = dx + ix * 0.82, dy + iy * 0.82
                    chair_yaw = dyaw + math.pi
                    _add_prop(
                        placer,
                        "office_chair",
                        cx,
                        cy,
                        chair_yaw,
                        sources,
                        gid,
                        physics_mode="dynamic_pushable",
                        mass_kg=7.5,
                    )
                    # Trash can neatly beside desk
                    perp_x, perp_y = -iy, ix
                    _add_prop(
                        placer,
                        "trash_can",
                        dx + perp_x * 0.95,
                        dy + perp_y * 0.95,
                        dyaw,
                        sources,
                        gid,
                        physics_mode="dynamic_pushable",
                        mass_kg=2.0,
                    )

        elif gkind == "conference":
            gid = f"{room.room_id}_conf_grp"
            # Since local +X is depth and +Y is width, yaw=pi/2 aligns table's long axis along X (if w>=h)
            tyaw = math.pi * 0.5 if placer.w >= placer.h else 0.0
            ctab = _add_prop(
                placer, "conference_table", placer.cx, placer.cy, tyaw, sources, gid
            )
            if ctab is not None:
                _add_tabletop_items(ctab, profile["tabletop"][:3], sources, gid)
                # Long axis is local +Y = (-sin(tyaw), cos(tyaw)); short axis is local +X = (cos(tyaw), sin(tyaw))
                short_x, short_y = math.cos(tyaw), math.sin(tyaw)
                long_x, long_y = -short_y, short_x
                for side in (-1.0, 1.0):
                    for along in (-0.55, 0.55):
                        ch_x = placer.cx + long_x * along + short_x * side * 1.17
                        ch_y = placer.cy + long_y * along + short_y * side * 1.17
                        ch_yaw = math.atan2(-side * short_y, -side * short_x)
                        _add_prop(
                            placer,
                            "office_chair",
                            ch_x,
                            ch_y,
                            ch_yaw,
                            sources,
                            gid,
                            physics_mode="dynamic_pushable",
                            mass_kg=7.0,
                        )

        elif gkind == "dining":
            gid = f"{room.room_id}_dining_grp"
            tyaw = math.pi * 0.5 if placer.w >= placer.h else 0.0
            dtab = _add_prop(
                placer, "dining_table", placer.cx, placer.cy, tyaw, sources, gid
            )
            if dtab is not None:
                _add_tabletop_items(dtab, profile["tabletop"][:3], sources, gid)
                short_x, short_y = math.cos(tyaw), math.sin(tyaw)
                long_x, long_y = -short_y, short_x
                for side in (-1.0, 1.0):
                    for along in (-0.42, 0.42):
                        ch_x = placer.cx + long_x * along + short_x * side * 0.92
                        ch_y = placer.cy + long_y * along + short_y * side * 0.92
                        ch_yaw = math.atan2(-side * short_y, -side * short_x)
                        _add_prop(
                            placer,
                            "chair",
                            ch_x,
                            ch_y,
                            ch_yaw,
                            sources,
                            gid,
                            physics_mode="dynamic_pushable",
                            mass_kg=5.0,
                        )

        elif gkind == "kitchen":
            gid = f"{room.room_id}_kitchen_grp"
            fw = placer.focal_wall()
            kx, ky, kyaw, _ = placer.wall_anchor(fw, 0.35, 0.70)
            cab = _add_prop(placer, "cabinet", kx, ky, kyaw, sources, gid)
            if cab is not None:
                _add_tabletop_items(cab, profile["tabletop"][:2], sources, gid)
            fx, fy, fyaw, _ = placer.wall_anchor(fw, 0.75, 0.75)
            _add_prop(placer, "refrigerator", fx, fy, fyaw, sources, gid)

        elif gkind == "warehouse":
            gid = f"{room.room_id}_wh_grp"
            # Industrial racks / packing tables strictly aligned along clear walls — ZERO home furniture!
            clear_walls = [
                w
                for w in ("north", "south", "west", "east")
                if w not in placer.blocked_walls
            ]
            if not clear_walls:
                clear_walls = ["north", "south"]
            for wi, wall in enumerate(clear_walls[:3]):
                cat = (
                    "packing_table"
                    if wi == 0
                    and (len(clear_walls) > 1 or room.room_type != "storage_bay")
                    else "industrial_rack"
                )
                for frac in (0.30, 0.70):
                    wx, wy, wyaw, _ = placer.wall_anchor(wall, frac, 0.75)
                    unit = _add_prop(placer, cat, wx, wy, wyaw, sources, gid)
                    if unit is not None and cat == "packing_table":
                        _add_tabletop_items(
                            unit, ["klt_bin", "storage_box"], sources, gid
                        )
            # Pallets & pushable crates neatly stacked near corner/aisle edge
            for p_idx in range(2):
                px = placer.cx + rng.uniform(-0.8, 0.8)
                py = placer.cy + rng.uniform(-0.8, 0.8)
                _add_prop(
                    placer,
                    "pallet" if p_idx == 0 else "cardboard_box",
                    px,
                    py,
                    0.0,
                    sources,
                    gid,
                    physics_mode="dynamic_pushable" if p_idx == 1 else "static",
                    mass_kg=3.0 if p_idx == 1 else None,
                )

        elif gkind in ("retail", "lobby"):
            gid = f"{room.room_id}_comm_grp"
            fw = placer.focal_wall()
            rx, ry, ryaw, (ix, iy) = placer.wall_anchor(fw, 0.50, 0.75)
            desk = _add_prop(
                placer,
                "desk" if gkind == "lobby" else "shelf",
                rx,
                ry,
                ryaw,
                sources,
                gid,
            )
            if desk is not None:
                _add_tabletop_items(desk, profile["tabletop"][:2], sources, gid)
            # Opposite display shelf or waiting sofa
            opp = {"north": "south", "south": "north", "east": "west", "west": "east"}[
                fw
            ]
            if opp not in placer.blocked_walls:
                sx, sy, syaw, _ = placer.wall_anchor(opp, 0.50, 0.85)
                _add_prop(
                    placer,
                    "sofa" if gkind == "lobby" else "shelf",
                    sx,
                    sy,
                    syaw,
                    sources,
                    gid,
                )
            if gkind == "lobby":
                for wall in ("west", "east"):
                    xx, yy, angle, _ = placer.wall_anchor(wall, 0.5, 0.90)
                    if _add_prop(placer, "sofa", xx, yy, angle, sources, gid):
                        break
            if gkind == "retail":
                _add_prop(
                    placer,
                    "shopping_trolley",
                    placer.cx + 0.5,
                    placer.cy,
                    rng.uniform(-0.5, 0.5),
                    ["grscenes_commercial"],
                    gid,
                    physics_mode="dynamic_pushable",
                    mass_kg=8.0,
                )

        elif gkind == "clinic":
            gid = f"{room.room_id}_clinic_grp"
            fw = placer.focal_wall()
            dx, dy, dyaw, (ix, iy) = placer.wall_anchor(fw, 0.35, 0.75)
            desk = _add_prop(placer, "desk", dx, dy, dyaw, sources, gid)
            if desk is not None:
                _add_tabletop_items(desk, ["monitor", "bottle"], sources, gid)
                _add_prop(
                    placer,
                    "office_chair",
                    dx + ix * 0.82,
                    dy + iy * 0.82,
                    dyaw + math.pi,
                    sources,
                    gid,
                )
            bx, by, byaw, _ = placer.wall_anchor(fw, 0.76, 1.65)
            _add_prop(placer, "bed", bx, by, byaw, ["grscenes_home"], gid)

        elif gkind == "classroom":
            gid = f"{room.room_id}_class_grp"
            # Two neat rows of desks + chairs facing focal wall
            for row_i, fy in enumerate((0.36, 0.66)):
                for col_i, fx in enumerate((0.34, 0.66)):
                    dx = placer.x0 + placer.w * fx
                    dy = placer.y0 + placer.h * fy
                    d = _add_prop(placer, "desk", dx, dy, math.pi * 0.5, sources, gid)
                    if d is not None:
                        _add_tabletop_items(d, ["book"], sources, gid)
                        _add_prop(
                            placer, "chair", dx, dy - 0.84, math.pi * 0.5, sources, gid
                        )

        # Stage 3: Room Peripheral Enrichment (corner plants, wall bookshelves/cabinets, bins)
        if gkind != "corridor":
            n_periph = max(1, int(round(len(profile["peripherals"]) * density_mult)))
            periph_list = profile["peripherals"][:n_periph]
            corners = [
                (placer.x0 + 0.55, placer.y0 + 0.55, math.pi * 0.25),
                (placer.x1 - 0.55, placer.y0 + 0.55, math.pi * 0.75),
                (placer.x1 - 0.55, placer.y1 - 0.55, -math.pi * 0.75),
                (placer.x0 + 0.55, placer.y1 - 0.55, -math.pi * 0.25),
            ]
            rng.shuffle(corners)
            for p_cat in periph_list:
                if p_cat == "refrigerator" and any(
                    x.room_id == room.room_id and x.category == p_cat for x in props
                ):
                    continue
                placed_ok = False
                if p_cat in ("plant", "trash_can", "dolly", "klt_bin", "storage_box"):
                    for cx, cy, cyaw in corners:
                        if (
                            _add_prop(
                                placer,
                                p_cat,
                                cx,
                                cy,
                                cyaw,
                                sources,
                                f"{room.room_id}_periph",
                            )
                            is not None
                        ):
                            placed_ok = True
                            break
                if not placed_ok:
                    clear_walls = [
                        w
                        for w in ("north", "south", "west", "east")
                        if w not in placer.blocked_walls
                    ]
                    rng.shuffle(clear_walls)
                    for w in clear_walls:
                        for frac in (0.22, 0.78, 0.50):
                            wx, wy, wyaw, _ = placer.wall_anchor(
                                w, frac, NOMINAL_FOOTPRINT.get(p_cat, (0.6, 0.5))[1]
                            )
                            if (
                                _add_prop(
                                    placer,
                                    p_cat,
                                    wx,
                                    wy,
                                    wyaw,
                                    sources,
                                    f"{room.room_id}_periph",
                                )
                                is not None
                            ):
                                placed_ok = True
                                break
                        if placed_ok:
                            break

        if room.density == "cluttered" and gkind != "corridor":
            # Same primary layout, extra physically movable items along the perimeter.
            target = max(2, len(placer.placed) // 2)
            for side in ("south", "east", "west", "north"):
                for frac in (0.25, 0.75, 0.38, 0.62):
                    if target <= 0:
                        break
                    x, y, yaw, _ = placer.wall_anchor(side, frac, 0.5)
                    if _add_prop(
                        placer,
                        "cardboard_box",
                        x,
                        y,
                        yaw,
                        sources,
                        f"{room.room_id}_clutter",
                        physics_mode="dynamic_pushable",
                        mass_kg=2.5,
                    ):
                        target -= 1
        all_boxes.extend(placer.placed)

    return props, all_boxes


def plan_collision_free_actors(
    rooms: list[RoomSpec],
    openings: list[OpeningSpec],
    transitions: list[ElevationTransitionSpec],
    placed_boxes: list[_PlacedBox],
    num_actors: int = 2,
    seed: int = 0,
) -> list[ActorSpec]:
    """Build a 2D occupancy grid per floor and A*-plan prop-free multi-waypoint actor paths."""
    if num_actors <= 0 or not rooms:
        return []
    rng = random.Random(seed + 4242)

    # Group rooms by floor_index
    floors: dict[int, list[RoomSpec]] = {}
    for r in rooms:
        floors.setdefault(r.floor_index, []).append(r)

    actors: list[ActorSpec] = []
    res = 0.20  # 20 cm navigation grid cell
    robot_pad = 0.34  # pedestrian body clearance from walls & furniture

    floor_ids = sorted(floors.keys())
    for idx in range(num_actors):
        fl = floor_ids[idx % len(floor_ids)]
        f_rooms = floors[fl]
        f_boxes = [b for b in placed_boxes if b.floor_index == fl]
        fl_z = f_rooms[0].elevation_z

        min_x = min(r.bounds_xy[0][0] for r in f_rooms) - 0.5
        min_y = min(r.bounds_xy[0][1] for r in f_rooms) - 0.5
        max_x = max(r.bounds_xy[1][0] for r in f_rooms) + 0.5
        max_y = max(r.bounds_xy[1][1] for r in f_rooms) + 0.5
        nx = max(10, int(math.ceil((max_x - min_x) / res)))
        ny = max(10, int(math.ceil((max_y - min_y) / res)))

        # Mark cells inside rooms (with wall margin) and across interior doorway connectors as walkable
        walkable = [[False] * ny for _ in range(nx)]
        for r in f_rooms:
            (rx0, ry0), (rx1, ry1) = r.bounds_xy
            ix0 = max(0, int(math.ceil((rx0 + robot_pad - min_x) / res)))
            ix1 = min(nx - 1, int(math.floor((rx1 - robot_pad - min_x) / res)))
            iy0 = max(0, int(math.ceil((ry0 + robot_pad - min_y) / res)))
            iy1 = min(ny - 1, int(math.floor((ry1 - robot_pad - min_y) / res)))
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    walkable[ix][iy] = True

        room_ids_fl = {r.room_id for r in f_rooms}
        for op in openings:
            if op.connects[0] in room_ids_fl and op.connects[1] in room_ids_fl:
                ox, oy = op.center_xy
                half = max(0.30, op.width_m * 0.35)
                ix0 = max(0, int(math.floor((ox - half - min_x) / res)))
                ix1 = min(nx - 1, int(math.ceil((ox + half - min_x) / res)))
                iy0 = max(0, int(math.floor((oy - half - min_y) / res)))
                iy1 = min(ny - 1, int(math.ceil((oy + half - min_y) / res)))
                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        walkable[ix][iy] = True

        # Carve out placed furniture AABBs + stairwell cutouts
        for b in f_boxes:
            ix0 = max(0, int(math.floor((b.x0 - robot_pad - min_x) / res)))
            ix1 = min(nx - 1, int(math.ceil((b.x1 + robot_pad - min_x) / res)))
            iy0 = max(0, int(math.floor((b.y0 - robot_pad - min_y) / res)))
            iy1 = min(ny - 1, int(math.ceil((b.y1 + robot_pad - min_y) / res)))
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    walkable[ix][iy] = False

        for tr in transitions:
            if tr.floor_cutout_xy is not None:
                (cx0, cy0), (cx1, cy1) = tr.floor_cutout_xy
                ix0 = max(0, int(math.floor((cx0 - robot_pad - min_x) / res)))
                ix1 = min(nx - 1, int(math.ceil((cx1 + robot_pad - min_x) / res)))
                iy0 = max(0, int(math.floor((cy0 - robot_pad - min_y) / res)))
                iy1 = min(ny - 1, int(math.ceil((cy1 + robot_pad - min_y) / res)))
                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        walkable[ix][iy] = False

        # Collect walkable cells per room (preferring non-corridor rooms for start/goal)
        free_cells: list[tuple[int, int]] = [
            (ix, iy) for ix in range(nx) for iy in range(ny) if walkable[ix][iy]
        ]
        if len(free_cells) < 4:
            continue

        # Sample a well-separated pair of walkable points and run A* between them
        best_path: list[tuple[float, float]] = []
        for _ in range(18):
            s = rng.choice(free_cells)
            g = rng.choice(free_cells)
            dist = math.hypot((g[0] - s[0]) * res, (g[1] - s[1]) * res)
            if dist < 2.2 or dist > 9.5:
                continue
            path_cells = _astar(walkable, nx, ny, s, g)
            if path_cells and len(path_cells) >= 6:
                # Subsample every ~1.0 m so waypoint polylines are smooth and clean
                stride = max(1, int(round(1.0 / res)))
                sampled = (
                    [path_cells[0]] + path_cells[stride:-1:stride] + [path_cells[-1]]
                )
                best_path = [
                    (
                        round(min_x + (cx + 0.5) * res, 2),
                        round(min_y + (cy + 0.5) * res, 2),
                    )
                    for cx, cy in sampled
                ]
                break

        if not best_path:
            c0 = rng.choice(free_cells)
            c1 = max(free_cells, key=lambda c: math.hypot(c[0] - c0[0], c[1] - c0[1]))
            best_path = [
                (
                    round(min_x + (c0[0] + 0.5) * res, 2),
                    round(min_y + (c0[1] + 0.5) * res, 2),
                ),
                (
                    round(min_x + (c1[0] + 0.5) * res, 2),
                    round(min_y + (c1[1] + 0.5) * res, 2),
                ),
            ]

        beh_cycle = ("social_orca", "stop_in_doorway", "cross_path", "patrol")
        actors.append(
            ActorSpec(
                actor_id=f"pedestrian_{idx + 1:02d}",
                source="isaac_people",
                behavior=beh_cycle[idx % len(beh_cycle)],  # type: ignore[arg-type]
                animation="walk",
                floor_index=fl,
                elevation_z=fl_z,
                avoid_robot=True,
                speed_mps=round(rng.uniform(0.80, 1.25), 2),
                waypoints_xy=best_path,
            )
        )

    return actors


def _astar(
    walkable: list[list[bool]],
    nx: int,
    ny: int,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]] | None:
    pq: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, start)]
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.414),
        (1, -1, 1.414),
        (-1, 1, 1.414),
        (1, 1, 1.414),
    ]

    while pq:
        _, g_cur, cur = heapq.heappop(pq)
        if cur == goal:
            out: list[tuple[int, int]] = []
            node: tuple[int, int] | None = cur
            while node is not None:
                out.append(node)
                node = came_from[node]
            out.reverse()
            return out
        if g_cur > g_score.get(cur, 1e9):
            continue
        cx, cy = cur
        for dx, dy, cost in neighbors:
            nx_i, ny_i = cx + dx, cy + dy
            if not (0 <= nx_i < nx and 0 <= ny_i < ny) or not walkable[nx_i][ny_i]:
                continue
            ng = g_cur + cost
            nxt = (nx_i, ny_i)
            if ng < g_score.get(nxt, 1e9):
                g_score[nxt] = ng
                came_from[nxt] = cur
                h = math.hypot(goal[0] - nx_i, goal[1] - ny_i)
                heapq.heappush(pq, (ng + h, ng, nxt))
    return None


def furnishing_group(w, choose, room, key="", origin=(0, 0, 0), variant=0):
    """Place related objects in a local frame, selecting only measured source classes.

    The room owns static fixtures, explicit supports own surface details, and
    a positive mass opts a selected object into simulation.
    """
    x, y, deg = origin
    yaw = math.radians(deg)
    c, s = math.cos(yaw), math.sin(yaw)
    prefix = key + "_" if key else ""

    def place(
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
        u, v, z = xyz
        pos = x + c * u - s * v, y + s * u + c * v, z
        asset = None
        if mass is not None and mass <= 0:
            raise ValueError("Dynamic object needs positive mass")
        if material:
            attrs.update(material_hint=material, procedural=True, size_xyz=list(size))
        else:
            pool = choose(category, tuple(size))
            if not pool:
                raise ValueError(f"Missing asset: {category}")
            index = variant if selection is None else selection
            _, asset, turn, scale = pool[index % len(pool)]
            rotation += turn * 90
            attrs.update(fit_scale=scale)
        w.add_object(
            prefix + name,
            room,
            category,
            asset_id=asset,
            placement="explicit",
            group_id=key or room,
            pose_xyz_yaw=(*pos, yaw + math.radians(rotation)),
            parent_prop_id=prefix + support if support else None,
            physics_mode="dynamic_pushable" if mass else "static",
            mass_kg=mass,
            attributes=attrs,
        )

    return place
