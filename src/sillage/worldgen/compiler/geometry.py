"""Build walls once from the union of adjacent room faces minus portal apertures."""

from collections import defaultdict

from sillage.specs.structure import edges


def outline(room):
    (x, y), (u, v) = room.bounds_xy
    return room.polygon or [(x, y), (u, y), (u, v), (x, v)]


def spans(room):
    for a, b in edges(outline(room)):
        k = int(a[0] == b[0])
        yield k, a[1 - k], min(a[k], b[k]), max(a[k], b[k])


def subtract_cutouts_xy(
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    cutouts: list[tuple[tuple[float, float], tuple[float, float]]],
    min_span: float = 0.04,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Subtract arbitrary axis-aligned rectangular cutouts from `bounds_xy` with zero overlap."""
    (x0, y0), (x1, y1) = bounds_xy
    clipped: list[tuple[float, float, float, float]] = []
    for (cx0, cy0), (cx1, cy1) in cutouts:
        a, b = max(x0, min(x1, float(cx0))), max(x0, min(x1, float(cx1)))
        c, d = max(y0, min(y1, float(cy0))), max(y0, min(y1, float(cy1)))
        if b - a > 1e-4 and d - c > 1e-4:
            clipped.append((round(a, 4), round(c, 4), round(b, 4), round(d, 4)))
    if not clipped:
        return [((x0, y0), (x1, y1))]

    xs = sorted({round(x0, 4), round(x1, 4)} | {v for r in clipped for v in (r[0], r[2])})
    ys = sorted({round(y0, 4), round(y1, 4)} | {v for r in clipped for v in (r[1], r[3])})

    # Collect non-cutout cells and greedily merge horizontally contiguous cells with same y-span
    rects: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for j in range(len(ys) - 1):
        ya, yb = ys[j], ys[j + 1]
        if yb - ya < min_span:
            continue
        ym = 0.5 * (ya + yb)
        run_start: float | None = None
        run_end: float | None = None
        for i in range(len(xs) - 1):
            xa, xb = xs[i], xs[i + 1]
            if xb - xa < 1e-4:
                continue
            xm = 0.5 * (xa + xb)
            inside_cut = any(r[0] <= xm <= r[2] and r[1] <= ym <= r[3] for r in clipped)
            if not inside_cut:
                if run_start is None:
                    run_start = xa
                run_end = xb
            else:
                if run_start is not None and run_end is not None and (run_end - run_start) >= min_span:
                    rects.append(((run_start, ya), (run_end, yb)))
                run_start = run_end = None
        if run_start is not None and run_end is not None and (run_end - run_start) >= min_span:
            rects.append(((run_start, ya), (run_end, yb)))
    return rects


def wall_segments(structure):
    faces = defaultdict(list)
    holes = defaultdict(list)
    for room in structure.rooms:
        z = room.elevation_z
        for k, f, a, b in spans(room):
            key = k, round(f, 4), room.floor_index
            faces[key].append((a, b, z, z + room.ceiling_height, room.room_id))
            dmg = room.attributes.get("damage", {})
            raw_gaps = list(dmg.get("wall_gaps", []))
            if dmg.get("wall_gap"):
                raw_gaps.append(dmg["wall_gap"])
            for gap in raw_gaps:
                if gap and gap[0] == k and abs(gap[1] - f) < 0.005:
                    holes[key].append(tuple(gap[2:]))
            for gp in room.attributes.get("glass_partitions", []):
                gxy = gp.get("center_xy")
                gw = float(gp.get("width_m", 1.6))
                gh = float(gp.get("height_m", 2.05))
                z_sill = float(gp.get("sill_m", 0.35))
                if gxy and abs(float(gxy[1 - k]) - f) < 0.015 and a <= float(gxy[k]) <= b:
                    holes[key].append(
                        (
                            float(gxy[k]) - gw * 0.5,
                            float(gxy[k]) + gw * 0.5,
                            z + z_sill,
                            min(z + room.ceiling_height - 0.12, z + z_sill + gh),
                        )
                    )
            for op in structure.openings:
                if room.room_id not in op.connects:
                    continue
                xy = op.center_xy
                if abs(xy[1 - k] - f) < 0.001 and a <= xy[k] <= b:
                    h = z + (0.85 if "exterior" in op.connects else 0)
                    holes[key].append(
                        (
                            xy[k] - op.width_m / 2,
                            xy[k] + op.width_m / 2,
                            h,
                            h + op.height_m,
                        )
                    )
            for tr in structure.elevation_transitions:
                if room.room_id not in (tr.from_room, tr.to_room) or tr.floor_cutout_xy:
                    continue
                for xy in (tr.start_xy, tr.end_xy):
                    if abs(xy[1 - k] - f) < 0.001 and a <= xy[k] <= b:
                        holes[key].append(
                            (
                                xy[k] - tr.width_m / 2 - 0.1,
                                xy[k] + tr.width_m / 2 + 0.1,
                                z,
                                z + 2.45,
                            )
                        )
            for ev in getattr(structure, "elevators", ()):
                if ev.room_ids_by_floor.get(room.floor_index) != room.room_id:
                    continue
                (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
                ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
                if ev.door_side in ("S", "N"):
                    wall_y = ey0 if ev.door_side == "S" else ey1
                    if k == 0 and abs(wall_y - f) < 0.005 and a <= ecx <= b:
                        holes[key].append(
                            (
                                ecx - ev.door_width_m / 2,
                                ecx + ev.door_width_m / 2,
                                z,
                                z + ev.door_height_m,
                            )
                        )
                else:
                    wall_x = ex0 if ev.door_side == "W" else ex1
                    if k == 1 and abs(wall_x - f) < 0.005 and a <= ecy <= b:
                        holes[key].append(
                            (
                                ecy - ev.door_width_m / 2,
                                ecy + ev.door_width_m / 2,
                                z,
                                z + ev.door_height_m,
                            )
                        )
    for key, rects in faces.items():
        cuts = holes[key]
        xs = sorted({p for r in rects + cuts for p in r[:2]})
        zs = sorted({p for r in rects + cuts for p in r[2:4]})
        for x, u in zip(xs, xs[1:]):
            for z, h in zip(zs, zs[1:]):
                if min(u - x, h - z) < 1e-6:
                    continue

                def covers(r):
                    return r[0] <= x and u <= r[1] and r[2] <= z and h <= r[3]

                if not any(map(covers, cuts)):
                    owner = next((r[-1] for r in rects if covers(r)), None)
                    if owner:
                        yield owner, key[0], key[1], x, u, z, h


def components(rooms):
    graph = {r.room_id: set(r.neighbors) for r in rooms}
    remaining = set(graph)
    result = []
    while remaining:
        todo = [min(remaining)]
        group = set()
        while todo:
            key = todo.pop()
            if key not in remaining:
                continue
            remaining.remove(key)
            group.add(key)
            todo.extend(graph[key] - group)
        result.append(sorted(group))
    return result


def l_flights(t):
    """Rise along +Y, turn clockwise on a square landing, exit on +X."""
    (x, y), (u, v) = t.floor_cutout_xy
    w = t.width_m
    if min(u - x, v - y) <= w + 0.4:
        raise ValueError(f"Small L stairwell {t.transition_id}")
    first = v - y - w
    second = u - x - w
    n = min(t.num_steps - 1, max(1, round(t.num_steps * first / (first + second))))
    return x, y, u, v, w, first, second, n
