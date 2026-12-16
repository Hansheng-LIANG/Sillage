"""Converters from open-source structured floorplan datasets (CubiCasa5k SVG & RPLAN masks).

Both converters snap digitized rooms onto a clean axis-aligned architectural grid,
detect shared wall segments, place doors/passages between connected rooms, and emit
validated FloorplanTemplate objects compatible with WorldBuilder / indoor_compiler.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np

from .schema import FloorplanTemplate, TemplateOpening, TemplateRoom

# Mapping from CubiCasa5k space class names to Code-as-World ROOM_PROFILES types
CUBICASA_TYPE_MAP: dict[str, str] = {
    "livingroom": "living_room",
    "living": "living_room",
    "bedroom": "bedroom",
    "kitchen": "kitchen",
    "dining": "dining_room",
    "diningroom": "dining_room",
    "bath": "bathroom",
    "bathroom": "bathroom",
    "toilet": "bathroom",
    "wc": "bathroom",
    "sauna": "bathroom",
    "entry": "entryway",
    "foyer": "entryway",
    "hall": "corridor",
    "hallway": "corridor",
    "corridor": "corridor",
    "draughtlobby": "entryway",
    "study": "study",
    "office": "office",
    "storage": "utility_room",
    "closet": "utility_room",
    "utility": "utility_room",
    "garage": "storage_bay",
}

# Standard RPLAN room-type channel IDs (channel 1 of 256x256 PNG)
RPLAN_TYPE_MAP: dict[int, str] = {
    0: "living_room",
    1: "bedroom",      # master bedroom
    2: "kitchen",
    3: "bathroom",
    4: "dining_room",
    5: "bedroom",      # child room
    6: "study",
    7: "bedroom",      # second room
    8: "bedroom",      # guest room
    10: "entryway",
    11: "utility_room",  # storage
}


def _snap(val: float, grid: float = 0.1) -> float:
    return round(round(val / grid) * grid, 4)


def _snap_clusters(values: list[float], tol: float = 0.28) -> dict[float, float]:
    """Merge nearby wall coordinates so adjacent rooms share exact boundary lines."""
    if not values:
        return {}
    sorted_v = sorted(set(values))
    clusters: list[list[float]] = [[sorted_v[0]]]
    for v in sorted_v[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    mapping: dict[float, float] = {}
    for c in clusters:
        rep = _snap(sum(c) / len(c), 0.1)
        for v in c:
            mapping[v] = rep
    return mapping


def _rect_overlap_area(
    a: tuple[tuple[float, float], tuple[float, float]],
    b: tuple[tuple[float, float], tuple[float, float]],
) -> float:
    dx = min(a[1][0], b[1][0]) - max(a[0][0], b[0][0])
    dy = min(a[1][1], b[1][1]) - max(a[0][1], b[0][1])
    return max(0.0, dx) * max(0.0, dy)


def _shared_edge(
    a: tuple[tuple[float, float], tuple[float, float]],
    b: tuple[tuple[float, float], tuple[float, float]],
    tol: float = 0.05,
) -> tuple[tuple[float, float], float] | None:
    """Return ((cx, cy), shared_span_m) if two rectangles share an edge of length >= 0.85 m."""
    (ax0, ay0), (ax1, ay1) = a
    (bx0, by0), (bx1, by1) = b
    # Vertical shared wall (x = const)
    for x_a, x_b in ((ax1, bx0), (ax0, bx1)):
        if abs(x_a - x_b) <= tol:
            lo, hi = max(ay0, by0), min(ay1, by1)
            span = hi - lo
            if span >= 0.85:
                return ((round(0.5 * (x_a + x_b), 4), round(0.5 * (lo + hi), 4)), round(span, 4))
    # Horizontal shared wall (y = const)
    for y_a, y_b in ((ay1, by0), (ay0, by1)):
        if abs(y_a - y_b) <= tol:
            lo, hi = max(ax0, bx0), min(ax1, bx1)
            span = hi - lo
            if span >= 0.85:
                return ((round(0.5 * (lo + hi), 4), round(0.5 * (y_a + y_b), 4)), round(span, 4))
    return None


def _resolve_non_overlapping_rects(
    raw_rooms: list[tuple[str, tuple[tuple[float, float], tuple[float, float]]]],
    *,
    min_dim_m: float = 1.4,
    snap_tol_m: float = 0.30,
) -> list[TemplateRoom]:
    """Snap wall lines, drop tiny slivers, and resolve minor digitization overlaps."""
    xs = [c for _, ((x0, _), (x1, _)) in raw_rooms for c in (x0, x1)]
    ys = [c for _, ((_, y0), (_, y1)) in raw_rooms for c in (y0, y1)]
    x_map = _snap_clusters(xs, tol=snap_tol_m)
    y_map = _snap_clusters(ys, tol=snap_tol_m)

    snapped: list[tuple[str, tuple[tuple[float, float], tuple[float, float]]]] = []
    for rtype, ((x0, y0), (x1, y1)) in raw_rooms:
        nx0, nx1 = x_map[x0], x_map[x1]
        ny0, ny1 = y_map[y0], y_map[y1]
        if nx1 - nx0 < min_dim_m or ny1 - ny0 < min_dim_m:
            continue
        snapped.append((rtype, ((nx0, ny0), (nx1, ny1))))

    if not snapped:
        return []

    # Shift floorplan so min_x == 0, min_y == 0
    ox = min(r[1][0][0] for r in snapped)
    oy = min(r[1][0][1] for r in snapped)
    shifted = [
        (rt, ((round(x0 - ox, 4), round(y0 - oy, 4)), (round(x1 - ox, 4), round(y1 - oy, 4))))
        for rt, ((x0, y0), (x1, y1)) in snapped
    ]

    # Sort larger primary rooms first and trim/skip conflicting overlaps
    shifted.sort(key=lambda item: -((item[1][1][0] - item[1][0][0]) * (item[1][1][1] - item[1][0][1])))
    accepted: list[tuple[str, tuple[tuple[float, float], tuple[float, float]]]] = []
    for rtype, bounds in shifted:
        (x0, y0), (x1, y1) = bounds
        valid = True
        for _, other in accepted:
            if _rect_overlap_area(((x0, y0), (x1, y1)), other) <= 1e-4:
                continue
            (ox0, oy0), (ox1, oy1) = other
            # Try trimming the smaller overlap axis
            candidates = []
            if x0 < ox1 < x1 and (x1 - ox1) >= min_dim_m:
                candidates.append(((ox1, y0), (x1, y1)))
            if x0 < ox0 < x1 and (ox0 - x0) >= min_dim_m:
                candidates.append(((x0, y0), (ox0, y1)))
            if y0 < oy1 < y1 and (y1 - oy1) >= min_dim_m:
                candidates.append(((x0, oy1), (x1, y1)))
            if y0 < oy0 < y1 and (oy0 - y0) >= min_dim_m:
                candidates.append(((x0, y0), (x1, oy0)))
            best = max(
                (c for c in candidates if _rect_overlap_area(c, other) <= 1e-4),
                key=lambda c: (c[1][0] - c[0][0]) * (c[1][1] - c[0][1]),
                default=None,
            )
            if best is None:
                valid = False
                break
            (x0, y0), (x1, y1) = best
        if valid and all(_rect_overlap_area(((x0, y0), (x1, y1)), o) <= 1e-4 for _, o in accepted):
            accepted.append((rtype, ((round(x0, 4), round(y0, 4)), (round(x1, 4), round(y1, 4)))))

    counts: Counter[str] = Counter()
    rooms: list[TemplateRoom] = []
    for rtype, bounds in accepted:
        counts[rtype] += 1
        rid = f"{rtype}_{counts[rtype]}"
        rooms.append(TemplateRoom(room_id=rid, room_type=rtype, bounds_xy=bounds))
    return rooms


def _connect_rooms_from_adjacencies(
    rooms: list[TemplateRoom],
    door_hints_xy: list[tuple[float, float]] | None = None,
) -> tuple[list[TemplateRoom], list[TemplateOpening]]:
    """Keep the largest connected component of rooms and generate clean doorway openings."""
    if not rooms:
        return [], []
    edges: dict[tuple[int, int], tuple[tuple[float, float], float]] = {}
    adj: dict[int, list[int]] = {i: [] for i in range(len(rooms))}
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            sh = _shared_edge(rooms[i].resolved_bounds(), rooms[j].resolved_bounds())
            if sh is not None:
                edges[(i, j)] = sh
                adj[i].append(j)
                adj[j].append(i)

    # Extract largest connected component
    visited: set[int] = set()
    best_comp: list[int] = []
    for i in range(len(rooms)):
        if i in visited:
            continue
        comp = []
        q = deque([i])
        visited.add(i)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp

    keep = set(best_comp)
    kept_rooms = [rooms[i] for i in sorted(keep)]
    openings: list[TemplateOpening] = []
    hints = door_hints_xy or []
    op_idx = 0

    for (i, j), (mid, span) in sorted(edges.items()):
        if i not in keep or j not in keep:
            continue
        ri, rj = rooms[i], rooms[j]
        # Prefer placing the opening near a dataset door hint if one lies close to the shared edge
        center = mid
        (ax0, ay0), (ax1, ay1) = ri.resolved_bounds()
        (bx0, by0), (bx1, by1) = rj.resolved_bounds()
        is_vert = abs(ax1 - bx0) <= 0.06 or abs(ax0 - bx1) <= 0.06
        lo = max(ay0, by0) if is_vert else max(ax0, bx0)
        hi = min(ay1, by1) if is_vert else min(ax1, bx1)

        # Open-plan wide passage between living/dining/kitchen/corridor, standard door for bedrooms/bath
        types = {ri.room_type, rj.room_type}
        if types <= {"living_room", "dining_room", "kitchen", "entryway", "corridor"}:
            width = min(max(1.0, span - 0.5), 2.4)
            door_mode = "none"
        else:
            width = min(max(0.85, span - 0.4), 1.25)
            door_mode = "none"
        width = round(min(width, span - 0.16), 3)
        if width < 0.65:
            continue

        margin = width * 0.5 + 0.15
        if hints and (hi - lo) >= width + 0.30:
            near = min(hints, key=lambda p: math.hypot(p[0] - mid[0], p[1] - mid[1]))
            if math.hypot(near[0] - mid[0], near[1] - mid[1]) <= 1.2:
                if is_vert:
                    cy = max(lo + margin, min(hi - margin, near[1]))
                    center = (mid[0], round(cy, 4))
                else:
                    cx = max(lo + margin, min(hi - margin, near[0]))
                    center = (round(cx, 4), mid[1])

        op_idx += 1
        openings.append(
            TemplateOpening(
                opening_id=f"door_{op_idx:02d}",
                connects=(ri.room_id, rj.room_id),
                center_xy=center,
                width_m=round(width, 3),
                door_mode=door_mode,
            )
        )
    return kept_rooms, openings


def _parse_svg_points(points_str: str) -> list[tuple[float, float]]:
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", points_str)]
    return [(nums[k], nums[k + 1]) for k in range(0, len(nums) - 1, 2)]


def from_cubicasa_svg(
    svg_path: str | Path,
    *,
    template_id: str | None = None,
    pixels_per_meter: float | None = None,
) -> FloorplanTemplate:
    """Parse a CubiCasa5k `model.svg` floorplan into a validated FloorplanTemplate."""
    path = Path(svg_path)
    tree = ET.parse(path)
    root = tree.getroot()

    raw_polys: list[tuple[str, list[tuple[float, float]]]] = []
    raw_doors: list[tuple[float, float]] = []

    for elem in root.iter():
        cls = elem.attrib.get("class", "")
        if not cls:
            continue
        tokens = cls.split()
        if "Space" in tokens:
            mapped = None
            for tok in tokens:
                low = tok.lower()
                if low in CUBICASA_TYPE_MAP:
                    mapped = CUBICASA_TYPE_MAP[low]
                    break
            if mapped is None:
                continue
            for child in elem:
                if child.tag.endswith("polygon") and "points" in child.attrib:
                    pts = _parse_svg_points(child.attrib["points"])
                    if len(pts) >= 3:
                        raw_polys.append((mapped, pts))
                        break
        elif "Door" in tokens:
            for child in elem.iter():
                if child.tag.endswith("polygon") and "points" in child.attrib:
                    pts = _parse_svg_points(child.attrib["points"])
                    if pts:
                        cx = sum(p[0] for p in pts) / len(pts)
                        cy = sum(p[1] for p in pts) / len(pts)
                        raw_doors.append((cx, cy))
                        break

    if not raw_polys:
        raise ValueError(f"No CubiCasa5k Space polygons found in {path}")

    # Estimate scale: CubiCasa5k standard SVGs are ~100 px/m (1 cm/px) unless specified
    if pixels_per_meter is None:
        all_pts = [p for _, pts in raw_polys for p in pts]
        span_px = max(
            max(p[0] for p in all_pts) - min(p[0] for p in all_pts),
            max(p[1] for p in all_pts) - min(p[1] for p in all_pts),
        )
        # Heuristic: typical apartment span is 8–16 m; CubiCasa5k uses ~100 px/m
        pixels_per_meter = 100.0 if span_px > 200.0 else max(1.0, span_px / 11.0)

    scale = 1.0 / float(pixels_per_meter)
    raw_rooms: list[tuple[str, tuple[tuple[float, float], tuple[float, float]]]] = []
    for rtype, pts in raw_polys:
        xs = [p[0] * scale for p in pts]
        ys = [-p[1] * scale for p in pts]  # flip SVG Y-down to world Y-up
        raw_rooms.append((rtype, ((min(xs), min(ys)), (max(xs), max(ys)))))

    min_x = min(r[1][0][0] for r in raw_rooms)
    min_y = min(r[1][0][1] for r in raw_rooms)
    doors_m = [(x * scale - min_x, -y * scale - min_y) for x, y in raw_doors]

    rooms = _resolve_non_overlapping_rects(raw_rooms)
    kept_rooms, openings = _connect_rooms_from_adjacencies(rooms, door_hints_xy=doors_m)
    if len(kept_rooms) < 2:
        raise ValueError(f"CubiCasa5k SVG yielded fewer than 2 connected rooms: {path}")

    tid = template_id or f"cubicasa_{path.parent.name}_{path.stem}"
    return FloorplanTemplate(
        template_id=re.sub(r"[^a-zA-Z0-9_]+", "_", tid),
        source="cubicasa5k",
        archetype="apartment",
        ceiling_height=2.9,
        rooms=kept_rooms,
        openings=openings,
        metadata={"source_file": str(path), "pixels_per_meter": pixels_per_meter},
    )


def from_rplan_mask(
    mask_or_path: str | Path | np.ndarray,
    *,
    template_id: str | None = None,
    meters_per_pixel: float = 18.0 / 256.0,
) -> FloorplanTemplate:
    """Parse an RPLAN 256x256 semantic PNG (or numpy array) into a FloorplanTemplate.

    Expected RPLAN channels (H, W, >=3):
      - channel 1 (G): room semantic type ID (0..11, 17=interior door)
      - channel 2 (B): room instance ID (distinct per room)
    Also accepts a 2D array (H, W) of room semantic IDs (instances split by connected components).
    """
    if isinstance(mask_or_path, (str, Path)):
        from PIL import Image

        path = Path(mask_or_path)
        arr = np.asarray(Image.open(path))
        tid = template_id or f"rplan_{path.stem}"
        src_meta: dict[str, Any] = {"source_file": str(path)}
    else:
        arr = np.asarray(mask_or_path)
        tid = template_id or "rplan_inline"
        src_meta = {}

    if arr.ndim == 3 and arr.shape[2] >= 3:
        sem = arr[:, :, 1]
        inst = arr[:, :, 2]
    elif arr.ndim == 2:
        sem = arr
        inst = None
    else:
        raise ValueError(f"Unsupported RPLAN mask shape: {arr.shape}")

    h, w = sem.shape
    raw_rooms: list[tuple[str, tuple[tuple[float, float], tuple[float, float]]]] = []

    def _bbox_from_coords(ys: np.ndarray, xs: np.ndarray):
        x0 = float(xs.min()) * meters_per_pixel
        x1 = float(xs.max() + 1) * meters_per_pixel
        y0 = float(h - 1 - ys.max()) * meters_per_pixel
        y1 = float(h - ys.min()) * meters_per_pixel
        return ((x0, y0), (x1, y1))

    if inst is not None and len(np.unique(inst)) > 1:
        for iid in np.unique(inst):
            if int(iid) == 0:
                continue
            ys, xs = np.where(inst == iid)
            if len(xs) < 40:
                continue
            vals, cnts = np.unique(sem[ys, xs], return_counts=True)
            dom_sem = int(vals[np.argmax(cnts)])
            rtype = RPLAN_TYPE_MAP.get(dom_sem)
            if rtype is None:
                continue
            raw_rooms.append((rtype, _bbox_from_coords(ys, xs)))
    else:
        # 2D fallback: BFS connected components per semantic class
        visited = np.zeros((h, w), dtype=bool)
        for sem_id, rtype in RPLAN_TYPE_MAP.items():
            mask = sem == sem_id
            ys_all, xs_all = np.where(mask)
            for y0_s, x0_s in zip(ys_all.tolist(), xs_all.tolist()):
                if visited[y0_s, x0_s]:
                    continue
                q = deque([(y0_s, x0_s)])
                visited[y0_s, x0_s] = True
                pts_y, pts_x = [], []
                while q:
                    cy, cx = q.popleft()
                    pts_y.append(cy)
                    pts_x.append(cx)
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                if len(pts_x) >= 40:
                    raw_rooms.append(
                        (rtype, _bbox_from_coords(np.asarray(pts_y), np.asarray(pts_x)))
                    )

    if not raw_rooms:
        raise ValueError("RPLAN mask contained no valid mapped rooms")

    # Door hints (semantic ID 17 in RPLAN)
    dy, dx = np.where(sem == 17)
    min_x = min(r[1][0][0] for r in raw_rooms)
    min_y = min(r[1][0][1] for r in raw_rooms)
    door_hints = [
        (float(x) * meters_per_pixel - min_x, float(h - 1 - y) * meters_per_pixel - min_y)
        for y, x in zip(dy[::4].tolist(), dx[::4].tolist())
    ]

    rooms = _resolve_non_overlapping_rects(raw_rooms)
    kept_rooms, openings = _connect_rooms_from_adjacencies(rooms, door_hints_xy=door_hints)
    if len(kept_rooms) < 2:
        raise ValueError(f"RPLAN mask yielded fewer than 2 connected rooms ({tid})")

    return FloorplanTemplate(
        template_id=re.sub(r"[^a-zA-Z0-9_]+", "_", tid),
        source="rplan",
        archetype="apartment",
        ceiling_height=2.9,
        rooms=kept_rooms,
        openings=openings,
        metadata={**src_meta, "meters_per_pixel": meters_per_pixel},
    )


def batch_import_cubicasa(
    dataset_root: str | Path,
    out_dir: str | Path,
    *,
    limit: int = 100,
) -> dict[str, Any]:
    root = Path(dataset_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    imported, failed = [], []
    for svg in sorted(root.rglob("model.svg")):
        if len(imported) >= limit:
            break
        try:
            tpl = from_cubicasa_svg(svg)
            dst = out / f"{tpl.template_id}.json"
            tpl.save(dst)
            imported.append({"template_id": tpl.template_id, "rooms": len(tpl.rooms), "path": str(dst)})
        except Exception as exc:
            failed.append({"svg": str(svg), "error": str(exc)})
    index = {"source": "cubicasa5k", "imported": len(imported), "failed": len(failed), "templates": imported}
    (out / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    return index


def batch_import_rplan(
    dataset_root: str | Path,
    out_dir: str | Path,
    *,
    limit: int = 100,
) -> dict[str, Any]:
    root = Path(dataset_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    imported, failed = [], []
    for png in sorted(root.rglob("*.png")):
        if len(imported) >= limit:
            break
        try:
            tpl = from_rplan_mask(png)
            dst = out / f"{tpl.template_id}.json"
            tpl.save(dst)
            imported.append({"template_id": tpl.template_id, "rooms": len(tpl.rooms), "path": str(dst)})
        except Exception as exc:
            failed.append({"png": str(png), "error": str(exc)})
    index = {"source": "rplan", "imported": len(imported), "failed": len(failed), "templates": imported}
    (out / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    return index
