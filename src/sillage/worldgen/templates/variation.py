"""Seeded variations of furnished groups. All dimensions are in metres."""

import random
from copy import deepcopy

from .builtin_real import get_builtin_template


def extend_end_bay(r, extra):
    """Translate the end bay and its fixtures, leaving the entry fixed."""
    if extra < 0:
        raise ValueError("Extension must be nonnegative")

    def move(point):
        if point[1] >= r["reuse"]["end_bay_start"]:
            point[1] += extra

    for room in r["rooms"].values():
        for point in room["polygon"]:
            move(point)
    for op in r["openings"].values():
        move(op[2])
    for window in r["windows"]:
        move(window[1])
    for key in ("fixtures", "shared", "common_used", "used_parts"):
        for row in r.get(key, {}).values():
            move(row[2])
    for sign in r["signs"].values():
        move(sign["pos"])
    for pair in r["views"].values():
        for point in pair:
            move(point)


def wall_rows(r, rng):
    cfg = r["reuse"]
    polygon = r["rooms"]["sleep"]["polygon"]
    top = max(p[1] for p in polygon)
    walls = sorted(x for x, y in polygon if y == top)
    length = r["station_parts"]["deck"][2][0]
    low = cfg["row_start"] + length / 2
    high = top - cfg["end_clearance"] - length / 2
    rows = cfg["rows"]
    space = high - low - (len(rows) - 1) * (length + cfg["min_gap"])
    if (
        space < 0
        or walls[-1] - walls[0]
        < 2 * cfg["wall_offset"] + r["station_parts"]["deck"][2][1] + cfg["aisle"]
    ):
        raise ValueError("Lofts do not fit")
    active = set(rng.sample(list(r["stations"]), rng.randint(1, len(r["stations"]))))
    slack = sorted(rng.uniform(0, space) for _ in rows)
    for i, pair in enumerate(rows):
        y = low + i * (length + cfg["min_gap"]) + slack[i]
        for station, x, sign in zip(pair, walls, (1, -1), strict=True):
            r["stations"][station] = [x + sign * cfg["wall_offset"], y, 90 * sign]
            if station not in active:
                r["clutter"][station] = {"pull": 0, "turn": 0, "extras": []}
                r["profiles"][station].pop("used", None)
            else:
                c = r["clutter"][station]
                # Reserve the shared aisle even with a turned chair.
                seat = r["personal"]["seat"]
                budget = (
                    (walls[-1] - walls[0] - cfg["aisle"]) / 2
                    - cfg["wall_offset"]
                    + seat[1][1]
                    - max(seat[2][:2]) * 0.67
                )
                if budget < 0:
                    raise ValueError("No seated aisle clearance")
                c["pull"] = min(c["pull"] * rng.uniform(0.5, 1), budget)
                c["turn"] *= rng.uniform(0.4, 1)
    if rng.random() < 0.5:
        r["used_parts"] = {}
    return sorted(active)


def around_table(group, bounds, cfg, rng):
    """Reserve a passage on the entrance side and fit two opposed rows."""
    items = group["items"]
    top = items["top"]
    w, h, t = top[2]
    z = top[1][2] + t
    (x0, y0), (x1, y1) = bounds
    chair = items[cfg["rows"][0][0]]
    depth, width, _ = chair[2]
    if len(cfg["rows"]) != 2 or not cfg["rows"][0] or any(
        len(row) != len(cfg["rows"][0]) for row in cfg["rows"]
    ):
        raise ValueError("Expected two opposing rows of seats")
    per_row = len(cfg["rows"][0])
    if h / per_row < width + cfg["gap"]:
        raise ValueError("Seat pitch too small")
    occupied = rng.sample(
        cfg["settings"], rng.randint(1, min(2 * per_row, len(cfg["settings"])))
    )
    used = {}
    left = x0 + cfg["passage"] + w / 2 + depth + cfg["gap"]
    wall = cfg["wall_clearance"]
    right = x1 - w / 2 - depth - cfg["gap"] - wall
    north_clear = cfg.get("door_clearance", wall)
    south_clear = cfg.get("south_clearance", wall)
    if left > right or y1 - y0 < h + south_clear + north_clear:
        raise ValueError("No feasible dining group")
    for attempt in range(1, 65):
        cx = rng.uniform(left - cfg["gap"], right + cfg["gap"])
        cy = rng.uniform(y0 + h / 2 + south_clear, y1 - h / 2 - north_clear)
        if left <= cx <= right:
            break
    else:
        # A narrow interval can be missed even if the group fits.
        cx = (left + right) / 2
        attempt += 1
    group["origin"] = [cx, cy, 0]
    setting_offset = cfg.get("setting_offset", 0.05)
    setting_dy = cfg.get("setting_dy", 0.0)
    seat_rot = cfg.get("seat_rotations", [0, 180])
    for side, row, rot in zip((-1, 1), cfg["rows"], seat_rot, strict=True):
        for index, name in enumerate(row):
            y = ((per_row - 1) / 2 - index) * (h / per_row)
            seat = items[name]
            distance = w / 2 + depth / 2 + cfg["gap"]
            seat[1][:2] = [side * distance, y]
            seat[3]["rotation"] = rot
            edge = cx - x0 - cfg["passage"] if side < 0 else x1 - cx - wall
            pull = min(rng.uniform(0.04, 0.25), edge - distance - depth / 2)
            if pull > 0.02 and rng.random() < 0.75:
                used[name] = deepcopy(seat)
                used[name][1][0] += side * pull
            if occupied:
                key = occupied.pop()
                dish = group["used"][key]
                dx, dy, _ = dish[2]
                if dx > w / 2 - 0.11 or dy > h / per_row - 0.21:
                    raise ValueError("Setting too large")
                dish[1] = [side * (w / 4 + setting_offset), y + setting_dy, z]
                used[key] = dish
    group["used"] = used
    return attempt


def sample(recipe, seed, extra=0):
    r = deepcopy(recipe)
    rng = random.Random(seed)
    r["seed"] = seed
    r["id"] += f"_{seed}_{round(extra * 1000)}"
    cfg = r["reuse"]
    trace = {"seed": seed, "extension_m": extra}
    if cfg["rule"] == "wall_rows":
        extend_end_bay(r, extra)
        trace["active"] = wall_rows(r, rng)
        trace["stations"] = r["stations"]
        goal = list(cfg["goal"])
        goal[1] += extra
    elif cfg["rule"] == "around_table" and not extra:
        group = r["groups"][cfg["group"]]
        room = next(
            room
            for room in get_builtin_template(r["template"]).rooms
            if room.room_id == group["room"]
        )
        trace["attempts"] = around_table(group, room.resolved_bounds(), cfg, rng)
        for key, g in r["groups"].items():
            if key != cfg["group"] and rng.random() < 0.45:
                g.pop("used", None)
        trace["origin"] = group["origin"]
        trace["activities"] = {
            k: list(g["used"]) for k, g in r["groups"].items() if g.get("used")
        }
        goal = cfg["goal"]
    elif cfg["rule"] == "around_tables" and not extra:
        rooms = {
            room.room_id: room
            for room in get_builtin_template(r["template"]).rooms
        }
        targets = {}
        attempts = {}
        managed = set()
        for entry in cfg["targets"]:
            gname = entry["group"]
            managed.add(gname)
            group = r["groups"][gname]
            attempts[gname] = around_table(
                group, rooms[group["room"]].resolved_bounds(), entry, rng
            )
            targets[gname] = group["origin"]
        for key, g in r["groups"].items():
            if key not in managed and rng.random() < 0.45:
                g.pop("used", None)
        trace["attempts"] = attempts
        trace["origins"] = targets
        trace["activities"] = {
            k: list(g["used"]) for k, g in r["groups"].items() if g.get("used")
        }
        goal = cfg["goal"]
    else:
        raise ValueError("Unsupported rule or extension")
    trace["goal"] = goal
    return r, trace
