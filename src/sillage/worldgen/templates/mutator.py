"""Topology-preserving mutations on FloorplanTemplate (scale, mirror, rotate, themes, open-plan)."""

from __future__ import annotations

import random

from .schema import FloorplanTemplate, TemplateAnchor, TemplateOpening, TemplateRoom

THEME_PALETTES: dict[str, dict[str, tuple[str, str]]] = {
    "modern_warm": {
        "default": ("polyhaven/wood_floor", "polyhaven/painted_plaster_wall"),
        "wet": ("polyhaven/marble_01", "polyhaven/painted_plaster_wall"),
    },
    "industrial_loft": {
        "default": ("polyhaven/concrete_floor_01", "polyhaven/red_brick"),
        "wet": ("polyhaven/concrete_tiles_02", "polyhaven/concrete_floor_01"),
    },
    "aged_rental": {
        "default": ("polyhaven/laminate_floor_02", "polyhaven/beige_wall_001"),
        "wet": ("polyhaven/brown_floor_tiles", "polyhaven/beige_wall_001"),
    },
    "clinical_clean": {
        "default": ("polyhaven/marble_01", "polyhaven/painted_plaster_wall"),
        "wet": ("polyhaven/concrete_tiles_02", "polyhaven/painted_plaster_wall"),
    },
}


def _transform_pt(
    x: float,
    y: float,
    *,
    sx: float,
    sy: float,
    mirror_x: bool,
    mirror_y: bool,
    rot90: int,
) -> tuple[float, float]:
    px, py = x * sx, y * sy
    if mirror_x:
        px = -px
    if mirror_y:
        py = -py
    for _ in range(rot90 % 4):
        px, py = -py, px
    return (round(px, 4), round(py, 4))


def mutate_template(
    template: FloorplanTemplate,
    *,
    seed: int = 42,
    scale_xy: tuple[float, float] = (1.0, 1.0),
    mirror_x: bool = False,
    mirror_y: bool = False,
    rotate_90: int = 0,
    open_plan_prob: float = 0.0,
    theme: str | None = None,
    suffix: str | None = None,
) -> FloorplanTemplate:
    """Create a geometrically valid mutated variant of a FloorplanTemplate."""
    rng = random.Random(seed)
    sx, sy = float(scale_xy[0]), float(scale_xy[1])
    if sx <= 0.5 or sy <= 0.5 or sx > 2.5 or sy > 2.5:
        raise ValueError("scale_xy must stay in (0.5, 2.5]")

    def xform(pt: tuple[float, float]) -> tuple[float, float]:
        return _transform_pt(
            pt[0], pt[1], sx=sx, sy=sy, mirror_x=mirror_x, mirror_y=mirror_y, rot90=rotate_90
        )

    # First pass: transform all room points to find bounding shift back to (0, 0)
    all_pts: list[tuple[float, float]] = []
    for r in template.rooms:
        if r.polygon:
            all_pts.extend(xform(p) for p in r.polygon)
        else:
            (x0, y0), (x1, y1) = r.resolved_bounds()
            all_pts.extend(xform(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    min_x = min(p[0] for p in all_pts)
    min_y = min(p[1] for p in all_pts)

    def norm(pt: tuple[float, float]) -> tuple[float, float]:
        tx, ty = xform(pt)
        return (round(tx - min_x, 4), round(ty - min_y, 4))

    palette = THEME_PALETTES.get(theme) if theme else None
    new_rooms: list[TemplateRoom] = []
    room_by_id: dict[str, TemplateRoom] = {}
    for r in template.rooms:
        fmat, wmat = r.floor_material, r.wall_material
        if palette:
            key = "wet" if r.room_type in ("kitchen", "bathroom", "entryway", "utility_room") else "default"
            fmat, wmat = palette[key]
        if r.polygon:
            poly = [norm(p) for p in r.polygon]
            # Mirroring flips polygon winding; restore CCW if needed
            area2 = sum(
                poly[i][0] * poly[(i + 1) % len(poly)][1]
                - poly[(i + 1) % len(poly)][0] * poly[i][1]
                for i in range(len(poly))
            )
            if area2 < 0:
                poly = list(reversed(poly))
            nr = TemplateRoom(
                room_id=r.room_id,
                room_type=r.room_type,
                polygon=poly,
                floor_material=fmat,
                wall_material=wmat,
                density=r.density,
            )
        else:
            (x0, y0), (x1, y1) = r.resolved_bounds()
            corners = [norm(p) for p in ((x0, y0), (x1, y1))]
            bx0 = min(c[0] for c in corners)
            by0 = min(c[1] for c in corners)
            bx1 = max(c[0] for c in corners)
            by1 = max(c[1] for c in corners)
            nr = TemplateRoom(
                room_id=r.room_id,
                room_type=r.room_type,
                bounds_xy=((bx0, by0), (bx1, by1)),
                floor_material=fmat,
                wall_material=wmat,
                density=r.density,
            )
        new_rooms.append(nr)
        room_by_id[nr.room_id] = nr

    scale_edge = min(sx, sy)
    new_openings: list[TemplateOpening] = []
    for op in template.openings:
        w = round(max(0.9, op.width_m * scale_edge), 3)
        door_mode = op.door_mode
        if (
            not op.is_window
            and open_plan_prob > 0
            and op.connects[0] in room_by_id
            and op.connects[1] in room_by_id
        ):
            t0 = room_by_id[op.connects[0]].room_type
            t1 = room_by_id[op.connects[1]].room_type
            if {t0, t1} <= {"living_room", "dining_room", "kitchen", "entryway", "lounge"}:
                if rng.random() < open_plan_prob:
                    w = min(w * 1.15, max(w, 1.8))
                    door_mode = "none"
        new_openings.append(
            TemplateOpening(
                opening_id=op.opening_id,
                connects=op.connects,
                center_xy=norm(op.center_xy),
                width_m=w,
                height_m=op.height_m,
                door_mode=door_mode,
                is_window=op.is_window,
            )
        )

    new_anchors = [
        TemplateAnchor(
            anchor_id=a.anchor_id,
            room_id=a.room_id,
            xyz=(*norm((a.xyz[0], a.xyz[1])), a.xyz[2]),
        )
        for a in template.anchors
    ]

    tag = suffix or f"mut_s{seed}"
    return FloorplanTemplate(
        template_id=f"{template.template_id}_{tag}",
        source=template.source,
        archetype=template.archetype,
        ceiling_height=template.ceiling_height,
        rooms=new_rooms,
        openings=new_openings,
        anchors=new_anchors,
        metadata={
            **template.metadata,
            "parent_template": template.template_id,
            "mutation": {
                "seed": seed,
                "scale_xy": [sx, sy],
                "mirror_x": mirror_x,
                "mirror_y": mirror_y,
                "rotate_90": rotate_90 % 4,
                "theme": theme,
            },
        },
    )
