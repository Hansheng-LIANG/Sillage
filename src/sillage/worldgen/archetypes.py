"""Functional layouts independent of any robot or navigation endpoints."""

from sillage.authoring.world_builder import WorldBuilder


def indoor_set():
    # Each floor plan specifies room type and width, grouped into wings.
    plans = {
        "dormitory": [[("bedroom", 5), ("study", 4)]],
        "apartment": [
            [("living_room", 7), ("dining_room", 5), ("kitchen", 4)],
            [("bedroom", 6), ("study", 5), ("bedroom", 5)],
        ],
        "office": [
            [("office", 6), ("meeting_room", 8), ("office", 6)],
            [("lobby", 8), ("office", 6), ("lounge", 6)],
        ],
        "laboratory": [
            [("study", 7), ("packing_room", 8), ("storage_bay", 6)],
            [("classroom", 12), ("utility_room", 9)],
        ],
        "warehouse": [[("loading_zone", 10), ("storage_bay", 15), ("packing_room", 8)]],
        "commercial": [
            [("retail_hall", 11), ("atrium", 10), ("showroom", 11)],
            [("cafe_area", 10), ("retail_hall", 12), ("cafe_area", 10)],
        ],
        "clinic": [
            [("ward", 5), ("ward", 5), ("ward", 5), ("ward", 5)],
            [("clinic_room", 6), ("lobby", 8), ("clinic_room", 6)],
        ],
    }
    for idx, (name, layout) in enumerate(plans.items()):
        for density in ("normal", "cluttered"):
            w = WorldBuilder(f"{name}_{density}", 500 + idx)
            w.meta.tags.append("auto_resolve")
            w.meta.theme = w.meta.building_archetype = name
            f = w.add_floor("main", height=4.5 if name == "warehouse" else 3.2)
            wings = layout
            length = sum(span for _, span in wings[0])
            if name == "dormitory":
                f.add_room(
                    "sleep", "bedroom", bounds_xy=((0, 0), (5, 5)), density=density
                )
                f.add_room(
                    "study", "study", bounds_xy=((5, 0), (9, 5)), density=density
                )
                f.connect("sleep", "study", (5, 2.5), width_m=1.4)
                w.anchor("spawn", "sleep", (2.5, 2.8, 0))
            elif name == "apartment":
                for rid, kind, a, b in [
                    ("living", "living_room", (0, 0), (7, 6)),
                    ("dining", "dining_room", (7, 0), (12, 6)),
                    ("kitchen", "kitchen", (12, 0), (16, 6)),
                    ("sleep", "bedroom", (0, 6), (6, 11)),
                    ("study", "study", (6, 6), (11, 11)),
                    ("guest", "bedroom", (11, 6), (16, 11)),
                ]:
                    f.add_room(rid, kind, bounds_xy=(a, b), density=density)
                for a, b, center, span in [
                    ("living", "dining", (7, 3), 3.2),
                    ("dining", "kitchen", (12, 3), 2.2),
                    ("living", "sleep", (3, 6), 1.3),
                    ("dining", "study", (9, 6), 1.3),
                    ("kitchen", "guest", (14, 6), 1.3),
                    ("study", "guest", (11, 8), 1.1),
                ]:
                    f.connect(a, b, center, width_m=span)
            width = {"warehouse": 4, "commercial": 5, "clinic": 3}.get(name, 2.2)
            if name in ("dormitory", "apartment"):
                wings = []
            if wings:
                f.add_room("passage", "corridor", bounds_xy=((0, 0), (length, width)))
            for j, wing in enumerate(wings):
                previous = None
                x = 0
                depth = {"warehouse": 10, "commercial": 8, "laboratory": 7}.get(
                    name, 5.5
                )
                y = -depth if j else width
                for i, (kind, span) in enumerate(wing):
                    rid = f"{kind}_{j}_{i}"
                    f.add_room(
                        rid,
                        kind,
                        bounds_xy=((x, y), (x + span, y + depth)),
                        density=density,
                    )
                    f.connect(
                        "passage",
                        rid,
                        (x + span * 0.5, 0 if j else width),
                        width_m=min(
                            width - 0.3,
                            3.4 if name in ("commercial", "warehouse") else 2,
                        ),
                    )
                    if i and name in (
                        "dormitory",
                        "laboratory",
                        "commercial",
                        "warehouse",
                    ):
                        f.connect(previous, rid, (x, y + depth * 0.5))
                    previous = rid
                    x += span
            material = {
                "warehouse": "concrete_floor_worn_001",
                "clinic": "marble_01",
                "commercial": "brown_floor_tiles",
                "laboratory": "concrete_tiles_02",
                "office": "concrete_floor_01",
            }.get(name, "wood_floor")
            for room in w.structure.rooms:
                room.floor_material = "polyhaven/" + material
                if name == "warehouse":
                    room.wall_material = "polyhaven/red_brick"
                if room.room_type in ("corridor", "storage_bay", "utility_room"):
                    continue
                (a, b), (c, d) = room.bounds_xy
                lower = min(r.bounds_xy[0][1] for r in w.structure.rooms)
                upper = max(r.bounds_xy[1][1] for r in w.structure.rooms)
                boundary = d if d == upper else b if b == lower else None
                if boundary is not None:
                    f.connect(
                        room.room_id,
                        "exterior",
                        ((a + c) / 2, boundary),
                        opening_id="window_" + room.room_id,
                        width_m=min((c - a) * 0.52, 3.4),
                        height_m=1.45,
                        door_mode="none",
                    )
            yield w.furnish().build()
