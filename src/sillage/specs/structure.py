"""Rectilinear floor plans. All distances are metres."""

from pydantic import BaseModel, Field

Point = tuple[float, float]


class FloorSpec(BaseModel):
    floor_id: str
    elevation_z: float
    height: float = Field(gt=0)


class RegionSpec(BaseModel):
    region_id: str
    bounds_xy: tuple[Point, Point]
    floor_index: int = 0
    z_range: tuple[float, float]


class AnchorSpec(BaseModel):
    anchor_id: str
    room_id: str
    xyz: tuple[float, float, float]
    yaw: float = 0


def edges(poly):
    return list(zip(poly, poly[1:] + poly[:1]))


def contains(poly, x, y):
    return sum((a[1] > y) != (b[1] > y) and a[0] > x for a, b in edges(poly)) % 2 == 1


def rectangles(poly):
    """Partition a simple orthogonal polygon into non-overlapping cells."""
    xs, ys = [sorted(set(v)) for v in zip(*poly)]
    for a, b in zip(xs, xs[1:]):
        for c, d in zip(ys, ys[1:]):
            if contains(poly, (a + b) / 2, (c + d) / 2):
                yield ((a, c), (b, d))


def check_polygon(poly):
    if len(poly) < 4 or len(set(poly)) != len(poly):
        raise ValueError("Expected distinct vertices, omit repeated closing vertex")
    lines = edges(poly)
    for i, (a, b) in enumerate(lines):
        if a[0] != b[0] and a[1] != b[1]:
            raise ValueError("Only axis-aligned polygons are supported")
        for j, (c, d) in enumerate(lines[:i]):
            if j == i - 1 or (j == 0 and i == len(lines) - 1):
                continue
            if all(
                max(min(a[k], b[k]), min(c[k], d[k]))
                <= min(max(a[k], b[k]), max(c[k], d[k]))
                for k in (0, 1)
            ):
                raise ValueError("Self-intersecting polygon")
    return tuple((min(v), max(v)) for v in zip(*poly))


def validate_layout(st):
    """Require a common wall over the whole aperture, not merely two known IDs."""
    by_id = {r.room_id: r for r in st.rooms}
    boxes = []
    for r in st.rooms:
        if st.floors and not 0 <= r.floor_index < len(st.floors):
            raise ValueError(f"Invalid floor {r.room_id}")
        for (x, y), (u, v) in rectangles(r.polygon) if r.polygon else [r.bounds_xy]:
            for idx, a, b, c, d, key in boxes:
                if (
                    idx == r.floor_index
                    and min(c, u) - max(x, a) > 1e-5
                    and min(d, v) - max(y, b) > 1e-5
                ):
                    raise ValueError(f"Overlapping rooms {key} and {r.room_id}")
            boxes.append((r.floor_index, x, y, u, v, r.room_id))
    for anchor in st.anchors:
        room = by_id.get(anchor.room_id)
        if not room:
            raise ValueError(anchor.room_id)
        (x, y), (u, v) = room.bounds_xy
        px, py, pz = anchor.xyz
        if (
            not contains(room.polygon or [(x, y), (u, y), (u, v), (x, v)], px, py)
            or not room.elevation_z <= pz <= room.elevation_z + room.ceiling_height
        ):
            raise ValueError(f"Anchor outside room: {anchor.anchor_id}")
    for region in st.regions:
        (x, y), (u, v) = region.bounds_xy
        if min(u - x, v - y, region.z_range[1] - region.z_range[0]) <= 0:
            raise ValueError(region.region_id)
    for op in st.openings:
        levels = set()
        for key in op.connects:
            if key == "exterior":
                continue
            r = by_id[key]
            levels.add((r.floor_index, r.elevation_z))
            (x, y), (u, v) = r.bounds_xy
            for a, b in edges(r.polygon or [(x, y), (u, y), (u, v), (x, v)]):
                k = int(a[0] == b[0])
                if (
                    abs(op.center_xy[1 - k] - a[1 - k]) < 1e-5
                    and min(a[k], b[k]) + op.width_m / 2 - 1e-5
                    <= op.center_xy[k]
                    <= max(a[k], b[k]) - op.width_m / 2 + 1e-5
                ):
                    break
            else:
                raise ValueError(f"{op.opening_id} does not fit wall of {key}")
        if len(levels) > 1:
            raise ValueError(f"Use a transition for {op.opening_id}")
    for t in st.elevation_transitions:
        if t.stair_shape != "straight" and (
            not t.floor_cutout_xy or t.num_steps < 2 or t.kind != "stairs"
        ):
            raise ValueError(f"{t.transition_id} needs a floor cutout and two flights")
        dz = by_id[t.to_room].elevation_z - by_id[t.from_room].elevation_z
        if dz <= 0 or (t.kind == "stairs" and dz / t.num_steps > 0.25 + 1e-6):
            raise ValueError(f"Check riser height for {t.transition_id}")
    for ev in getattr(st, "elevators", ()):
        (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
        if ex1 - ex0 < 1.2 or ey1 - ey0 < 1.2:
            raise ValueError(f"Elevator shaft too small: {ev.elevator_id}")
        if len(ev.floor_indices) < 2:
            raise ValueError(f"Elevator {ev.elevator_id} must serve >=2 floors")
        for fl, rid in ev.room_ids_by_floor.items():
            if rid not in by_id:
                raise ValueError(f"Elevator {ev.elevator_id} references unknown room {rid}")
            if by_id[rid].floor_index != int(fl):
                raise ValueError(f"Elevator {ev.elevator_id} room {rid} floor mismatch")
