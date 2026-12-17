"""Standard FloorplanTemplate schema decoupling real architectural layouts from WorldSpec."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.structure import rectangles
from sillage.specs.world_spec import WorldSpec

DEFAULT_ROOM_MATERIALS: dict[str, tuple[str, str]] = {
    "living_room": ("polyhaven/wood_floor", "polyhaven/painted_plaster_wall"),
    "bedroom": ("polyhaven/wood_floor", "polyhaven/beige_wall_001"),
    "study": ("polyhaven/laminate_floor_02", "polyhaven/painted_plaster_wall"),
    "dining_room": ("polyhaven/wood_floor", "polyhaven/painted_plaster_wall"),
    "kitchen": ("polyhaven/brown_floor_tiles", "polyhaven/painted_plaster_wall"),
    "bathroom": ("polyhaven/marble_01", "polyhaven/painted_plaster_wall"),
    "entryway": ("polyhaven/marble_01", "polyhaven/painted_plaster_wall"),
    "corridor": ("polyhaven/laminate_floor_02", "polyhaven/painted_plaster_wall"),
    "office": ("polyhaven/concrete_floor_01", "polyhaven/painted_plaster_wall"),
    "meeting_room": ("polyhaven/laminate_floor_02", "polyhaven/painted_plaster_wall"),
    "lobby": ("polyhaven/marble_01", "polyhaven/painted_plaster_wall"),
    "lounge": ("polyhaven/wood_floor", "polyhaven/beige_wall_001"),
    "clinic_room": ("polyhaven/marble_01", "polyhaven/painted_plaster_wall"),
    "ward": ("polyhaven/marble_01", "polyhaven/beige_wall_001"),
    "retail_hall": ("polyhaven/brown_floor_tiles", "polyhaven/painted_plaster_wall"),
    "cafe_area": ("polyhaven/wood_floor", "polyhaven/beige_wall_001"),
    "storage_bay": ("polyhaven/concrete_floor_worn_001", "polyhaven/red_brick"),
    "utility_room": ("polyhaven/concrete_tiles_02", "polyhaven/painted_plaster_wall"),
    "packing_room": ("polyhaven/concrete_tiles_02", "polyhaven/painted_plaster_wall"),
    "classroom": ("polyhaven/concrete_tiles_02", "polyhaven/painted_plaster_wall"),
}


class TemplateRoom(BaseModel):
    room_id: str
    room_type: str
    polygon: list[tuple[float, float]] | None = None
    bounds_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    floor_material: str | None = None
    wall_material: str | None = None
    density: str = "normal"

    def resolved_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        if self.polygon:
            xs = [p[0] for p in self.polygon]
            ys = [p[1] for p in self.polygon]
            return ((min(xs), min(ys)), (max(xs), max(ys)))
        if self.bounds_xy is None:
            raise ValueError(f"TemplateRoom {self.room_id} needs polygon or bounds_xy")
        return self.bounds_xy


class TemplateOpening(BaseModel):
    opening_id: str | None = None
    connects: tuple[str, str]
    center_xy: tuple[float, float]
    width_m: float = 1.2
    height_m: float = 2.15
    door_mode: str = "none"
    is_window: bool = False


class TemplateAnchor(BaseModel):
    anchor_id: str
    room_id: str
    xyz: tuple[float, float, float]


class FloorplanTemplate(BaseModel):
    template_id: str
    source: str = "builtin"  # builtin | cubicasa5k | rplan | vlm_import
    archetype: str = "apartment"
    ceiling_height: float = 3.0
    rooms: list[TemplateRoom]
    openings: list[TemplateOpening] = Field(default_factory=list)
    anchors: list[TemplateAnchor] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> FloorplanTemplate:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_world_builder(
        self,
        *,
        world_id: str | None = None,
        seed: int = 42,
        density: str = "normal",
        furnish: bool = True,
        add_exterior_windows: bool = True,
    ) -> WorldBuilder:
        wid = world_id or f"{self.template_id}_{density}"
        wb = WorldBuilder(wid, seed=seed)
        wb.meta.theme = self.archetype
        wb.meta.building_archetype = self.archetype
        wb.meta.tags.extend(["auto_resolve", f"template:{self.source}"])
        floor = wb.add_floor("main", height=self.ceiling_height)

        for r in self.rooms:
            fmat, wmat = DEFAULT_ROOM_MATERIALS.get(
                r.room_type, ("polyhaven/wood_floor", "polyhaven/painted_plaster_wall")
            )
            kwargs: dict[str, Any] = {
                "density": density,
                "floor_material": r.floor_material or fmat,
                "wall_material": r.wall_material or wmat,
            }
            if r.polygon:
                floor.add_room(r.room_id, r.room_type, polygon=r.polygon, **kwargs)
            else:
                floor.add_room(r.room_id, r.room_type, bounds_xy=r.bounds_xy, **kwargs)

        has_window = False
        for op in self.openings:
            if op.is_window or "exterior" in op.connects:
                has_window = True
                room_id = op.connects[0] if op.connects[1] == "exterior" else op.connects[1]
                floor.window(
                    room_id,
                    op.center_xy,
                    width_m=op.width_m,
                    height_m=op.height_m,
                    opening_id=op.opening_id,
                )
            else:
                floor.connect(
                    op.connects[0],
                    op.connects[1],
                    op.center_xy,
                    width_m=op.width_m,
                    height_m=op.height_m,
                    door_mode=op.door_mode,
                    opening_id=op.opening_id,
                )

        # Auto-add realistic exterior windows on outer perimeter edges if template lacks windows
        if add_exterior_windows and not has_window and wb.structure.rooms:
            from sillage.specs.structure import (
                is_axis_aligned,
                merged_room_wall_intervals,
                polygon_safe_interior_point,
            )
            from sillage.worldgen.compiler.geometry import outline

            all_spans = {r.room_id: merged_room_wall_intervals(outline(r)) for r in wb.structure.rooms}
            min_x = min(r.bounds_xy[0][0] for r in wb.structure.rooms)
            min_y = min(r.bounds_xy[0][1] for r in wb.structure.rooms)
            max_x = max(r.bounds_xy[1][0] for r in wb.structure.rooms)
            max_y = max(r.bounds_xy[1][1] for r in wb.structure.rooms)
            for room in wb.structure.rooms:
                if room.room_type in ("corridor", "entryway", "bathroom", "storage_bay", "utility_room"):
                    continue
                poly_rm = outline(room)
                if room.polygon and not is_axis_aligned(poly_rm):
                    # Pick the longest unshared exterior edge (horizontal, vertical, or oblique)
                    best_ext = None
                    for tx, ty, nx, ny, d, s0, s1 in all_spans[room.room_id]:
                        if s1 - s0 < 1.8:
                            continue
                        shared = False
                        for other in wb.structure.rooms:
                            if other.room_id == room.room_id or other.floor_index != room.floor_index:
                                continue
                            for otx, oty, _, _, od, os0, os1 in all_spans[other.room_id]:
                                if abs(tx - otx) <= 1e-3 and abs(ty - oty) <= 1e-3 and abs(d - od) <= 0.03:
                                    if min(s1, os1) - max(s0, os0) > 0.15:
                                        shared = True
                                        break
                            if shared:
                                break
                        if not shared and (best_ext is None or (s1 - s0) > (best_ext[6] - best_ext[5])):
                            best_ext = (tx, ty, nx, ny, d, s0, s1)
                    if best_ext is not None:
                        tx, ty, nx, ny, d, s0, s1 = best_ext
                        sm = 0.5 * (s0 + s1)
                        wx, wy = d * nx + tx * sm, d * ny + ty * sm
                        floor.window(room.room_id, (round(wx, 4), round(wy, 4)), width_m=round(min(2.0, (s1 - s0) * 0.5), 3))
                    continue

                (x0, y0), (x1, y1) = room.bounds_xy
                if room.polygon:
                    rects_rm = list(rectangles(room.polygon))
                    if rects_rm:
                        (x0, y0), (x1, y1) = max(
                            rects_rm,
                            key=lambda b: (b[1][0] - b[0][0]) * (b[1][1] - b[0][1]),
                        )
                if abs(y0 - min_y) < 0.05 and (x1 - x0) >= 2.2:
                    floor.window(room.room_id, ((x0 + x1) * 0.5, y0), width_m=min(2.0, (x1 - x0) * 0.5))
                elif abs(y1 - max_y) < 0.05 and (x1 - x0) >= 2.2:
                    floor.window(room.room_id, ((x0 + x1) * 0.5, y1), width_m=min(2.0, (x1 - x0) * 0.5))
                elif abs(x0 - min_x) < 0.05 and (y1 - y0) >= 2.2:
                    floor.window(room.room_id, (x0, (y0 + y1) * 0.5), width_m=min(2.0, (y1 - y0) * 0.5))
                elif abs(x1 - max_x) < 0.05 and (y1 - y0) >= 2.2:
                    floor.window(room.room_id, (x1, (y0 + y1) * 0.5), width_m=min(2.0, (y1 - y0) * 0.5))

        if self.anchors:
            for a in self.anchors:
                wb.anchor(a.anchor_id, a.room_id, a.xyz)
        elif wb.structure.rooms:
            from sillage.specs.structure import (
                is_axis_aligned,
                polygon_interior_point,
                polygon_safe_interior_point,
            )
            from sillage.worldgen.compiler.geometry import outline

            # Default spawn in entryway / living_room / lobby / first room
            pref = ("entryway", "lobby", "living_room", "corridor")
            chosen = next(
                (r for p in pref for r in wb.structure.rooms if r.room_type == p),
                wb.structure.rooms[0],
            )
            poly_c = outline(chosen)
            if chosen.polygon and is_axis_aligned(poly_c):
                rects_c = list(rectangles(chosen.polygon))
                if rects_c:
                    (x0, y0), (x1, y1) = max(
                        rects_c,
                        key=lambda b: (b[1][0] - b[0][0]) * (b[1][1] - b[0][1]),
                    )
                    sx, sy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                else:
                    sx, sy = polygon_safe_interior_point(poly_c) or polygon_interior_point(poly_c)
            elif chosen.polygon:
                sx, sy = polygon_safe_interior_point(poly_c) or polygon_interior_point(poly_c)
            else:
                (x0, y0), (x1, y1) = chosen.bounds_xy
                sx, sy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            wb.anchor("spawn", chosen.room_id, (round(sx, 4), round(sy, 4), chosen.elevation_z))

        if furnish:
            wb.furnish()
        return wb

    def to_world_spec(
        self,
        *,
        world_id: str | None = None,
        seed: int = 42,
        density: str = "normal",
        furnish: bool = True,
    ) -> WorldSpec:
        return self.to_world_builder(
            world_id=world_id, seed=seed, density=density, furnish=furnish
        ).build()
