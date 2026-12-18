"""Structured CAD (ASCII DXF), multi-floor JSON, MansionWorld, and ProcTHOR importers (M10).

All importers normalize coordinates to Z-up meters, perform orthogonal snapping and shared-wall
gap closure within tolerance, align multi-floor stairwell/elevator shafts, emit a structured
geometry repair report, and compile into a unified editable `WorldSpec`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.structure import edges
from sillage.specs.world_spec import ElevatorCoreSpec, WorldSpec
from sillage.worldgen.modular.furniture_groups import (
    load_receptacle_priors,
    place_furniture_group,
    recipe_for_role,
)
from sillage.worldgen.modular.styles import get_building_style

_ROLE_MAP: dict[str, tuple[str, str]] = {
    # External category/label -> (room_type, modular_role)
    "corridor": ("corridor", "corridor"),
    "hallway": ("corridor", "corridor"),
    "hall": ("corridor", "corridor"),
    "stairwell": ("stairwell", "stairwell"),
    "stairs": ("stairwell", "stairwell"),
    "lobby": ("lobby", "lobby"),
    "foyer": ("lobby", "lobby"),
    "reception": ("lobby", "triage_lobby"),
    "livingroom": ("living_room", "apt_living"),
    "living_room": ("living_room", "apt_living"),
    "bedroom": ("bedroom", "dorm_double"),
    "masterbedroom": ("bedroom", "guest_king"),
    "kitchen": ("kitchen", "break_lounge"),
    "dining": ("living_room", "all_day_dining"),
    "bathroom": ("bathroom", "washroom"),
    "washroom": ("bathroom", "washroom"),
    "office": ("office", "open_office"),
    "study": ("office", "study_lounge"),
    "meeting": ("office", "meeting_room"),
    "conference": ("office", "meeting_room"),
    "lab": ("lab", "wet_lab"),
    "clinic": ("clinic", "clinic_exam"),
    "ward": ("clinic", "inpatient_ward"),
    "pharmacy": ("lab", "pharmacy_lab"),
    "warehouse": ("storage", "high_rack_storage"),
    "storage": ("storage", "high_rack_storage"),
    "shop": ("lobby", "fashion_boutique"),
    "cafe": ("lobby", "cafe_bistro"),
}


def _map_role(raw_label: str) -> tuple[str, str]:
    key = raw_label.strip().lower().replace(" ", "_").replace("-", "_")
    if key in _ROLE_MAP:
        return _ROLE_MAP[key]
    for k, v in _ROLE_MAP.items():
        if k in key:
            return v
    return ("office", "open_office")


def _cluster_snap(values: list[float], tol: float) -> dict[float, float]:
    """Cluster nearby 1D coordinates within `tol` and map every value to its cluster mean."""
    if not values:
        return {}
    uniq = sorted(set(values))
    clusters: list[list[float]] = [[uniq[0]]]
    for v in uniq[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    mapping: dict[float, float] = {}
    for cl in clusters:
        rep = round(sum(cl) / len(cl), 3)
        for v in cl:
            mapping[v] = rep
    return mapping


def _bounds_from_poly(poly: list[tuple[float, float]]) -> tuple[tuple[float, float], tuple[float, float]]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return ((min(xs), min(ys)), (max(xs), max(ys)))


def _shared_segments(
    poly_a: list[tuple[float, float]],
    poly_b: list[tuple[float, float]],
    tol: float = 0.03,
) -> list[tuple[float, float, float, float, float, float, float]]:
    """Return all shared collinear wall spans `(tx, ty, nx, ny, d, lo, hi)` across merged edges."""
    from sillage.specs.structure import merged_room_wall_intervals

    spans_a = merged_room_wall_intervals(poly_a, tol=min(tol, 0.01))
    spans_b = merged_room_wall_intervals(poly_b, tol=min(tol, 0.01))
    out: list[tuple[float, float, float, float, float, float, float]] = []
    for txa, tya, nxa, nya, da, sa0, sa1 in spans_a:
        for txb, tyb, _nxb, _nyb, db, sb0, sb1 in spans_b:
            dot = txa * txb + tya * tyb
            if abs(dot) < 0.998:
                continue
            if dot < 0.0:
                db = -db
                sb0, sb1 = -sb1, -sb0
            if abs(da - db) > tol:
                continue
            lo = max(sa0, sb0)
            hi = min(sa1, sb1)
            if hi - lo > 0.45:
                out.append((txa, tya, nxa, nya, da, lo, hi))
    return out


def _shared_segment(
    poly_a: list[tuple[float, float]],
    poly_b: list[tuple[float, float]],
    tol: float = 0.03,
) -> tuple[tuple[float, float], float] | None:
    """Return `(midpoint_xy, overlap_length)` of the longest shared collinear edge (orthogonal or oblique)."""
    segs = _shared_segments(poly_a, poly_b, tol=tol)
    if not segs:
        return None
    txa, tya, nxa, nya, da, lo, hi = max(segs, key=lambda s: s[6] - s[5])
    s_mid = 0.5 * (lo + hi)
    ox, oy = da * nxa, da * nya
    mid = (round(ox + txa * s_mid, 3), round(oy + tya * s_mid, 3))
    return (mid, hi - lo)


def _cluster_snap_2d(
    points: list[tuple[float, float]], tol: float
) -> dict[tuple[float, float], tuple[float, float]]:
    """Cluster nearby 2D vertices within Euclidean distance `tol` without distorting oblique walls."""
    clusters: list[list[tuple[float, float]]] = []
    for pt in points:
        placed = False
        for cl in clusters:
            cx = sum(p[0] for p in cl) / len(cl)
            cy = sum(p[1] for p in cl) / len(cl)
            if math.hypot(pt[0] - cx, pt[1] - cy) <= tol:
                cl.append(pt)
                placed = True
                break
        if not placed:
            clusters.append([pt])
    mapping: dict[tuple[float, float], tuple[float, float]] = {}
    for cl in clusters:
        rep = (round(sum(p[0] for p in cl) / len(cl), 4), round(sum(p[1] for p in cl) / len(cl), 4))
        for p in cl:
            mapping[p] = rep
    return mapping


def _has_oblique_edges(rooms: list[dict[str, Any]], angle_deg_tol: float = 1.5) -> bool:
    sin_tol = math.sin(math.radians(angle_deg_tol))
    for rm in rooms:
        poly = rm.get("polygon")
        if not poly or len(poly) < 3:
            continue
        pts = [(float(p[0]), float(p[1])) for p in poly]
        for (ax, ay), (bx, by) in edges(pts):
            dx, dy = abs(bx - ax), abs(by - ay)
            elen = math.hypot(dx, dy)
            if elen > 0.15 and min(dx, dy) > sin_tol * elen:
                return True
    return False


def repair_floorplan_geometry(
    building_data: dict[str, Any],
    *,
    snap_tol_m: float = 0.14,
    preserve_oblique: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Snap near-aligned room walls (preserving oblique angles & multi-floor alignment), close gaps & verify doors."""
    from sillage.specs.structure import (
        polygon_boolean_area,
        polygon_boolean_trapezoids,
        rect_to_polygon,
    )

    repaired = json.loads(json.dumps(building_data))
    repairs: list[str] = []
    errors: list[str] = []

    floors = repaired.get("floors", [])
    if not floors:
        raise ValueError("Building JSON must define at least one floor under 'floors'")

    all_rooms_flat = [rm for fl in floors for rm in fl.get("rooms", [])]
    use_oblique_snap = (
        _has_oblique_edges(all_rooms_flat) if preserve_oblique is None else bool(preserve_oblique)
    )

    # 1. Unified building-wide coordinate clustering & SINGLE global origin shift (preserves multi-floor setbacks!)
    if use_oblique_snap:
        all_pts: list[tuple[float, float]] = []
        for rm in all_rooms_flat:
            if rm.get("polygon"):
                all_pts.extend((float(px), float(py)) for px, py in rm["polygon"])
            elif rm.get("bounds"):
                (x0, y0), (x1, y1) = rm["bounds"]
                all_pts.extend(
                    [(float(x0), float(y0)), (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(y1))]
                )
        pt_map = _cluster_snap_2d(all_pts, snap_tol_m)
        ox = min((p[0] for p in pt_map.values()), default=0.0)
        oy = min((p[1] for p in pt_map.values()), default=0.0)
        xmap: dict[float, float] = {}
        ymap: dict[float, float] = {}
    else:
        xs: list[float] = []
        ys: list[float] = []
        for rm in all_rooms_flat:
            if rm.get("polygon"):
                for px, py in rm["polygon"]:
                    xs.append(float(px))
                    ys.append(float(py))
            elif rm.get("bounds"):
                (x0, y0), (x1, y1) = rm["bounds"]
                xs.extend([float(x0), float(x1)])
                ys.extend([float(y0), float(y1)])
        xmap = _cluster_snap(xs, snap_tol_m)
        ymap = _cluster_snap(ys, snap_tol_m)
        ox = min(xmap.values()) if xmap else 0.0
        oy = min(ymap.values()) if ymap else 0.0
        pt_map = {}

    all_polys_by_id: dict[str, list[tuple[float, float]]] = {}
    room_floor_by_id: dict[str, int] = {}

    for fl in floors:
        fl_rooms = fl.get("rooms", [])
        fi = int(fl.get("floor_index", 0))
        polys_by_id: dict[str, list[tuple[float, float]]] = {}
        for rm in fl_rooms:
            if use_oblique_snap:
                if rm.get("polygon"):
                    snapped = [
                        (round(pt_map[(float(px), float(py))][0] - ox, 4), round(pt_map[(float(px), float(py))][1] - oy, 4))
                        for px, py in rm["polygon"]
                    ]
                    clean_poly: list[tuple[float, float]] = []
                    for pt in snapped:
                        if not clean_poly or clean_poly[-1] != pt:
                            clean_poly.append(pt)
                    if len(clean_poly) > 1 and clean_poly[0] == clean_poly[-1]:
                        clean_poly.pop()
                    if clean_poly != [tuple(p) for p in rm["polygon"]]:
                        repairs.append(f"snapped_polygon_2d:{rm['id']}")
                    rm["polygon"] = [list(p) for p in clean_poly]
                    polys_by_id[rm["id"]] = clean_poly
                else:
                    (x0, y0), (x1, y1) = rm["bounds"]
                    p00 = pt_map[(float(x0), float(y0))]
                    p11 = pt_map[(float(x1), float(y1))]
                    nx0, nx1 = sorted([round(p00[0] - ox, 4), round(p11[0] - ox, 4)])
                    ny0, ny1 = sorted([round(p00[1] - oy, 4), round(p11[1] - oy, 4)])
                    rm["bounds"] = [[nx0, ny0], [nx1, ny1]]
                    polys_by_id[rm["id"]] = [(nx0, ny0), (nx1, ny0), (nx1, ny1), (nx0, ny1)]
            else:
                if rm.get("polygon"):
                    orig_pts = [(float(px), float(py)) for px, py in rm["polygon"]]
                    snapped = [(round(xmap[px] - ox, 3), round(ymap[py] - oy, 3)) for px, py in orig_pts]
                    clean_poly = []
                    for pt in snapped:
                        if not clean_poly or clean_poly[-1] != pt:
                            clean_poly.append(pt)
                    if len(clean_poly) > 1 and clean_poly[0] == clean_poly[-1]:
                        clean_poly.pop()
                    if clean_poly != orig_pts:
                        repairs.append(
                            f"snapped_polygon_ortho:{rm['id']}:orig={[[round(a,3),round(b,3)] for a,b in orig_pts]}->new={[[a,b] for a,b in clean_poly]}"
                        )
                    rm["polygon"] = [list(p) for p in clean_poly]
                    polys_by_id[rm["id"]] = clean_poly
                else:
                    (x0, y0), (x1, y1) = rm["bounds"]
                    nx0, nx1 = sorted([round(xmap[float(x0)] - ox, 3), round(xmap[float(x1)] - ox, 3)])
                    ny0, ny1 = sorted([round(ymap[float(y0)] - oy, 3), round(ymap[float(y1)] - oy, 3)])
                    if (nx0, ny0, nx1, ny1) != (x0, y0, x1, y1):
                        repairs.append(f"snapped_bounds:{rm['id']}")
                    rm["bounds"] = [[nx0, ny0], [nx1, ny1]]
                    polys_by_id[rm["id"]] = [(nx0, ny0), (nx1, ny0), (nx1, ny1), (nx0, ny1)]
            all_polys_by_id[rm["id"]] = polys_by_id[rm["id"]]
            room_floor_by_id[rm["id"]] = fi

        # Preserve explicit multi-door definitions by projecting each door center onto its shared wall segment (C04)
        fixed_doors: list[dict[str, Any]] = []
        connected_pairs: set[tuple[str, str]] = set()
        for d in fl.get("doors", []):
            ra, rb = d["rooms"][0], d["rooms"][1]
            if ra not in polys_by_id or rb not in polys_by_id:
                errors.append(f"door_unknown_room:{ra}:{rb}")
                continue
            segs = _shared_segments(polys_by_id[ra], polys_by_id[rb])
            if not segs:
                errors.append(f"door_no_shared_wall:{ra}:{rb}")
                continue
            raw_c = d.get("center")
            if raw_c is not None and len(raw_c) >= 2:
                dcx = float(raw_c[0]) - ox
                dcy = float(raw_c[1]) - oy
                # Pick shared segment closest to the authored door center
                best_seg = min(
                    segs,
                    key=lambda s: math.hypot(
                        s[2] * dcx + s[3] * dcy - s[4],
                        max(0.0, s[5] - (s[0] * dcx + s[1] * dcy), (s[0] * dcx + s[1] * dcy) - s[6]),
                    ),
                )
                txa, tya, nxa, nya, da, lo, hi = best_seg
                seg_len = hi - lo
                w_m = round(min(float(d.get("width", 1.1)), max(0.50, seg_len - 0.12)), 2)
                s_raw = txa * dcx + tya * dcy
                margin_s = w_m * 0.5 + 0.02
                if hi - lo >= 2.0 * margin_s:
                    s_proj = max(lo + margin_s, min(hi - margin_s, s_raw))
                else:
                    s_proj = 0.5 * (lo + hi)
                mid = (round(da * nxa + txa * s_proj, 4), round(da * nya + tya * s_proj, 4))
                # Enforce snap tolerance on total door center shift (projection + end clamp, C04)
                shift_m = math.hypot(mid[0] - dcx, mid[1] - dcy)
                if shift_m > snap_tol_m + 1e-6:
                    errors.append(
                        f"door_center_off_wall:{d.get('id', f'{ra}_{rb}')}:{ra}:{rb}:shift={shift_m:.3f}m>tol={snap_tol_m:.3f}m"
                    )
                    continue
            else:
                txa, tya, nxa, nya, da, lo, hi = max(segs, key=lambda s: s[6] - s[5])
                seg_len = hi - lo
                w_m = round(min(float(d.get("width", 1.1)), max(0.85, seg_len - 0.35)), 2)
                s_mid = 0.5 * (lo + hi)
                mid = (round(da * nxa + txa * s_mid, 4), round(da * nya + tya * s_mid, 4))
            pair = tuple(sorted((ra, rb)))
            # Only deduplicate exact coincident duplicate entries, NEVER drop distinct doors on the same wall!
            is_dup = any(
                tuple(sorted((fd["rooms"][0], fd["rooms"][1]))) == pair
                and math.hypot(fd["center"][0] - mid[0], fd["center"][1] - mid[1]) < 0.15
                for fd in fixed_doors
            )
            if not is_dup:
                connected_pairs.add(pair)
                fixed_doors.append(
                    {
                        "rooms": [ra, rb],
                        "center": [mid[0], mid[1]],
                        "width": w_m,
                        "door_mode": d.get("door_mode", "closed_pushable"),
                    }
                )
        # Auto-heal disconnected components by adding doors on shared walls
        room_ids = list(polys_by_id.keys())
        if len(room_ids) > 1:
            adj: dict[str, set[str]] = {r: set() for r in room_ids}
            for ra, rb in connected_pairs:
                adj[ra].add(rb)
                adj[rb].add(ra)
            visited: set[str] = set()
            stack = [room_ids[0]]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                stack.extend(adj[cur] - visited)
            while len(visited) < len(room_ids):
                bridged = False
                for u in sorted(visited):
                    for v in room_ids:
                        if v in visited:
                            continue
                        seg = _shared_segment(polys_by_id[u], polys_by_id[v])
                        if seg is not None:
                            mid, seg_len = seg
                            w_m = round(min(1.15, max(0.85, seg_len - 0.35)), 2)
                            fixed_doors.append({"rooms": [u, v], "center": [mid[0], mid[1]], "width": w_m, "door_mode": "closed_pushable"})
                            connected_pairs.add(tuple(sorted((u, v))))
                            adj[u].add(v)
                            adj[v].add(u)
                            repairs.append(f"auto_connected_shared_wall:{u}:{v}")
                            # Flood newly attached component
                            st2 = [v]
                            while st2:
                                c2 = st2.pop()
                                if c2 not in visited:
                                    visited.add(c2)
                                    st2.extend(adj[c2] - visited)
                            bridged = True
                            break
                    if bridged:
                        break
                if not bridged:
                    errors.append(f"floor_{fl.get('floor_index', 0)}_disconnected_rooms:{sorted(set(room_ids) - visited)}")
                    break
        fl["doors"] = fixed_doors

    # Shift explicit stairs & elevators by the SAME global (-ox, -oy) and validate vertical overlap (C05)
    for st in repaired.get("stairs", []):
        cut = st.get("cutout_xy")
        if cut and len(cut) == 2:
            c0 = [round(float(cut[0][0]) - ox, 4), round(float(cut[0][1]) - oy, 4)]
            c1 = [round(float(cut[1][0]) - ox, 4), round(float(cut[1][1]) - oy, 4)]
            st["cutout_xy"] = [[min(c0[0], c1[0]), min(c0[1], c1[1])], [max(c0[0], c1[0]), max(c0[1], c1[1])]]
            fr_id = str(st.get("from_room", ""))
            to_id = str(st.get("to_room", ""))
            if fr_id in all_polys_by_id and to_id in all_polys_by_id:
                cut_rect = (
                    (st["cutout_xy"][0][0], st["cutout_xy"][0][1]),
                    (st["cutout_xy"][1][0], st["cutout_xy"][1][1]),
                )
                cut_poly = rect_to_polygon(cut_rect)
                ov_both = polygon_boolean_area(
                    [all_polys_by_id[fr_id], all_polys_by_id[to_id], cut_poly],
                    require_all_include=True,
                )
                cut_area = max(1e-6, (cut_rect[1][0] - cut_rect[0][0]) * (cut_rect[1][1] - cut_rect[0][1]))
                # Stair cutout MUST be strictly contained inside `from_room ∩ to_room` (C05)
                if cut_area - ov_both > 1e-3 or cut_area < 0.25:
                    errors.append(f"stair_cutout_outside_rooms:{st.get('id', 'stair')}:{fr_id}->{to_id}")
            else:
                errors.append(f"stair_unknown_rooms:{st.get('id', 'stair')}:{fr_id}->{to_id}")

    for ev in repaired.get("elevators", []):
        sb = ev.get("shaft_bounds_xy")
        if sb and len(sb) == 2:
            s0 = [round(float(sb[0][0]) - ox, 4), round(float(sb[0][1]) - oy, 4)]
            s1 = [round(float(sb[1][0]) - ox, 4), round(float(sb[1][1]) - oy, 4)]
            ev["shaft_bounds_xy"] = [[min(s0[0], s1[0]), min(s0[1], s1[1])], [max(s0[0], s1[0]), max(s0[1], s1[1])]]

    # 2. Multi-floor stairwell vertical alignment verification
    stair_by_floor: dict[int, dict[str, Any]] = {}
    for fl in floors:
        fi = int(fl.get("floor_index", 0))
        for rm in fl.get("rooms", []):
            if str(rm.get("type", "")).lower() == "stairwell" or "stair" in str(rm.get("id", "")).lower():
                stair_by_floor[fi] = rm
                break
    if len(stair_by_floor) >= 2 and not repaired.get("stairs"):
        fl_keys = sorted(stair_by_floor)
        auto_stairs = []
        for f0, f1 in zip(fl_keys, fl_keys[1:]):
            r0, r1 = stair_by_floor[f0], stair_by_floor[f1]
            p0 = all_polys_by_id[r0["id"]]
            p1 = all_polys_by_id[r1["id"]]
            traps_ov = polygon_boolean_trapezoids([p0, p1], require_all_include=True)
            if not traps_ov:
                errors.append(f"stair_floors_no_overlap:{r0['id']}->{r1['id']}")
                continue
            # Find largest axis-aligned cutout rectangle strictly contained inside `p0 ∩ p1` (C05)
            def _cut_strictly_inside(rx0: float, ry0: float, rx1: float, ry1: float) -> bool:
                if rx1 - rx0 < 0.8 or ry1 - ry0 < 0.8:
                    return False
                cpoly = rect_to_polygon(((rx0, ry0), (rx1, ry1)))
                c_area = (rx1 - rx0) * (ry1 - ry0)
                ov_c = polygon_boolean_area([p0, p1, cpoly], require_all_include=True)
                return (c_area - ov_c) <= 1e-5

            ov_x0 = min(t[0] for t in traps_ov)
            ov_x1 = max(t[1] for t in traps_ov)
            ov_y0 = min(min(t[2], t[3]) for t in traps_ov)
            ov_y1 = max(max(t[4], t[5]) for t in traps_ov)
            best_rect: tuple[float, float, float, float] | None = None
            best_area = 0.0
            pad_x = min(0.25, max(0.05, (ov_x1 - ov_x0) * 0.1))
            pad_y = min(0.25, max(0.05, (ov_y1 - ov_y0) * 0.1))
            # Fast path for rectangular/aligned intersections
            cand_full = (round(ov_x0 + pad_x, 3), round(ov_y0 + pad_y, 3), round(ov_x1 - pad_x, 3), round(ov_y1 - pad_y, 3))
            if _cut_strictly_inside(*cand_full):
                best_rect = cand_full
                best_area = (cand_full[2] - cand_full[0]) * (cand_full[3] - cand_full[1])
            else:
                # Search inscribed axis-aligned rectangles inside intersection trapezoids (handles triangles/chamfers/L)
                for xl, xr, yl0, yr0, yl1, yr1 in traps_ov:
                    span_x = xr - xl
                    for fx0 in (0.05, 0.15, 0.25, 0.35, 0.45):
                        for fx1 in (0.55, 0.65, 0.75, 0.85, 0.95):
                            if fx1 <= fx0 + 0.1:
                                continue
                            rx0 = xl + span_x * fx0
                            rx1 = xl + span_x * fx1
                            y_bot = max(yl0 + (yr0 - yl0) * fx0, yl0 + (yr0 - yl0) * fx1)
                            y_top = min(yl1 + (yr1 - yl1) * fx0, yl1 + (yr1 - yl1) * fx1)
                            if y_top - y_bot < 0.9 or rx1 - rx0 < 0.9:
                                continue
                            pm = 0.05
                            cand_r = (round(rx0 + pm, 3), round(y_bot + pm, 3), round(rx1 - pm, 3), round(y_top - pm, 3))
                            ar = (cand_r[2] - cand_r[0]) * (cand_r[3] - cand_r[1])
                            if ar > best_area and _cut_strictly_inside(*cand_r):
                                best_area = ar
                                best_rect = cand_r
            if best_rect is None:
                errors.append(f"stair_floors_no_inscribed_cutout:{r0['id']}->{r1['id']}")
                continue
            auto_stairs.append(
                {
                    "id": f"stair_f{f0}_to_f{f1}",
                    "from_room": r0["id"],
                    "to_room": r1["id"],
                    "cutout_xy": [[best_rect[0], best_rect[1]], [best_rect[2], best_rect[3]]],
                }
            )
            repairs.append(f"auto_aligned_stair:f{f0}->f{f1}")
        repaired["stairs"] = auto_stairs

    return repaired, {
        "repairs": repairs,
        "errors": errors,
        "ok": len(errors) == 0,
        "preserve_oblique": use_oblique_snap,
        "origin_shift_xy": [round(ox, 4), round(oy, 4)],
    }


def import_building_json(
    source: str | Path | dict[str, Any],
    *,
    world_id: str | None = None,
    furnish: bool = True,
    seed: int = 10401,
    snap_tol_m: float = 0.14,
    preserve_oblique: bool | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Import a standardized multi-floor Building JSON into a validated editable `WorldSpec`."""
    raw = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else dict(source)
    repaired, repair_report = repair_floorplan_geometry(
        raw, snap_tol_m=snap_tol_m, preserve_oblique=preserve_oblique
    )
    if not repair_report["ok"]:
        raise ValueError(f"Floorplan geometry errors: {repair_report['errors']}")

    theme = str(repaired.get("theme", "office_lab"))
    style = get_building_style(theme, seed=seed)
    ceil_h = float(repaired.get("ceiling_height_m", style.ceiling_height_m))
    floor_step = round(ceil_h + 0.16, 4)
    wid = world_id or str(repaired.get("building_id", f"imported_{theme}_s{seed}"))

    w = WorldBuilder(wid, seed=seed)
    w.meta.theme = theme
    w.meta.building_archetype = f"imported_{repaired.get('source_format', 'json')}"
    w.meta.num_floors = len(repaired["floors"])
    w.meta.tags.extend(["imported_floorplan", f"source:{repaired.get('source_format', 'json')}"])

    priors = load_receptacle_priors()
    room_meta_list: list[tuple[str, str, list[tuple[float, float]], float]] = []

    for fl in sorted(repaired["floors"], key=lambda x: int(x.get("floor_index", 0))):
        fi = int(fl.get("floor_index", 0))
        ez = round(fi * floor_step, 4)
        fb = w.add_floor(f"floor_{fi}", elevation_z=ez, height=ceil_h)
        for rm in fl.get("rooms", []):
            rtype, role = _map_role(str(rm.get("role") or rm.get("type") or rm.get("label") or "office"))
            if rm.get("polygon"):
                poly = [(float(p[0]), float(p[1])) for p in rm["polygon"]]
                fb.add_room(
                    rm["id"],
                    rtype,
                    polygon=poly,
                    floor_material=style.floor_material_for(role),
                    wall_material=style.wall_material_for(role),
                    style=style.style_id,
                    attributes={"role": role, "lighting": dict(style.lighting)},
                )
            else:
                (x0, y0), (x1, y1) = rm["bounds"]
                poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                fb.add_room(
                    rm["id"],
                    rtype,
                    bounds_xy=((x0, y0), (x1, y1)),
                    floor_material=style.floor_material_for(role),
                    wall_material=style.wall_material_for(role),
                    style=style.style_id,
                    attributes={"role": role, "lighting": dict(style.lighting)},
                )
            room_meta_list.append((rm["id"], role, poly, ez))

        for di, d in enumerate(fl.get("doors", [])):
            fb.connect(
                d["rooms"][0],
                d["rooms"][1],
                (float(d["center"][0]), float(d["center"][1])),
                width_m=float(d.get("width", 1.1)),
                door_mode=str(d.get("door_mode", "closed_pushable")),
                opening_id=f"door_f{fi}_{di:02d}",
            )

    # Multi-floor stairs
    for st in repaired.get("stairs", []):
        cut = st["cutout_xy"]
        c0, c1 = (float(cut[0][0]), float(cut[0][1])), (float(cut[1][0]), float(cut[1][1]))
        n_steps = max(14, int(math.ceil(floor_step / 0.21)))
        w.transition(
            transition_id=str(st["id"]),
            kind="stairs",
            from_room=str(st["from_room"]),
            to_room=str(st["to_room"]),
            start_xy=(round(c0[0] + 0.45, 3), c0[1]),
            end_xy=(round(c1[0] - 0.45, 3), c0[1]),
            width_m=round(max(1.0, min(1.3, (c1[0] - c0[0]) * 0.42)), 2),
            step_height_m=round(floor_step / n_steps, 4),
            num_steps=n_steps,
            stair_shape="U_landing",
            floor_cutout_xy=(c0, c1),
            include_guardrails=True,
        )

    # Optional elevator core
    for ev in repaired.get("elevators", []):
        sb = ev["shaft_bounds_xy"]
        w.structure.elevators.append(
            ElevatorCoreSpec(
                elevator_id=str(ev.get("id", "elev_main")),
                kind=str(ev.get("kind", "passenger")),
                shaft_bounds_xy=((float(sb[0][0]), float(sb[0][1])), (float(sb[1][0]), float(sb[1][1]))),
                door_side=str(ev.get("door_side", "S")),
                floor_indices=[int(x) for x in ev["floor_indices"]],
                room_ids_by_floor={int(k): str(v) for k, v in ev["room_ids_by_floor"].items()},
            )
        )

    if furnish:
        for rid, role, poly, ez in room_meta_list:
            if role in ("corridor", "stairwell"):
                continue
            (x0, y0), (x1, y1) = _bounds_from_poly(poly)
            if (x1 - x0) < 2.2 or (y1 - y0) < 2.2:
                continue
            place_furniture_group(
                w,
                None,
                room_id=rid,
                room_role=role,
                room_polygon=poly,
                elevation_z=ez,
                door_side="N",
                door_openings=w.structure.openings,
                recipe=recipe_for_role(role),
                seed=seed + hash(rid) % 997,
                priors=priors,
                placed_footprints=[],
                emit_anchor=True,
            )

    from sillage.specs.structure import (
        polygon_interior_point,
        polygon_safe_interior_point,
        rect_to_polygon,
    )
    from sillage.worldgen.compiler.geometry import outline

    first_rm = w.structure.rooms[0]
    first_cuts = [
        rect_to_polygon(tr.floor_cutout_xy)
        for tr in w.structure.elevation_transitions
        if tr.to_room == first_rm.room_id and tr.floor_cutout_xy
    ]
    spawn_xy = polygon_safe_interior_point(outline(first_rm), holes=first_cuts, min_margin=0.25)
    if spawn_xy is None:
        spawn_xy = polygon_safe_interior_point(outline(first_rm), holes=first_cuts) or polygon_interior_point(outline(first_rm))
    w.anchor("spawn", first_rm.room_id, (round(spawn_xy[0], 4), round(spawn_xy[1], 4), first_rm.elevation_z))
    spec = w.build()
    return spec, {"repair_report": repair_report, "num_rooms": len(spec.structure.rooms), "num_props": len(spec.props)}


def write_sample_dxf(path: str | Path, building_data: dict[str, Any]) -> Path:
    """Write a standard R2000 ASCII DXF file representing multi-floor rooms (`LWPOLYLINE` + `TEXT` labels)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["0", "SECTION", "2", "ENTITIES"]
    for fl in building_data.get("floors", []):
        fi = int(fl.get("floor_index", 0))
        layer = f"ROOMS_F{fi}"
        for rm in fl.get("rooms", []):
            poly = rm.get("polygon") or [
                [rm["bounds"][0][0], rm["bounds"][0][1]],
                [rm["bounds"][1][0], rm["bounds"][0][1]],
                [rm["bounds"][1][0], rm["bounds"][1][1]],
                [rm["bounds"][0][0], rm["bounds"][1][1]],
            ]
            lines.extend(["0", "LWPOLYLINE", "8", layer, "90", str(len(poly)), "70", "1"])
            for px, py in poly:
                lines.extend(["10", f"{float(px):.4f}", "20", f"{float(py):.4f}"])
            from sillage.specs.structure import polygon_interior_point

            pts_f = [(float(p[0]), float(p[1])) for p in poly]
            cx, cy = polygon_interior_point(pts_f)
            label = f"{rm['id']}:{rm.get('role') or rm.get('type') or 'office'}"
            lines.extend(["0", "TEXT", "8", f"LABELS_F{fi}", "10", f"{cx:.4f}", "20", f"{cy:.4f}", "1", label])
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def import_dxf_floorplan(
    dxf_path: str | Path,
    *,
    theme: str = "office_lab",
    world_id: str | None = None,
    unit_scale: float = 1.0,
    furnish: bool = True,
    seed: int = 10411,
    preserve_oblique: bool | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Pure-Python ASCII DXF parser compiling closed `LWPOLYLINE` rooms & `TEXT` labels into `WorldSpec`."""
    from sillage.specs.structure import contains as _poly_contains_dxf
    raw_lines = [ln.strip() for ln in Path(dxf_path).read_text(encoding="utf-8", errors="ignore").splitlines()]
    pairs: list[tuple[str, str]] = [(raw_lines[i], raw_lines[i + 1]) for i in range(0, len(raw_lines) - 1, 2)]

    polys_by_floor: dict[int, list[list[tuple[float, float]]]] = {}
    labels_by_floor: dict[int, list[tuple[float, float, str]]] = {}

    def _floor_from_layer(layer_name: str) -> int:
        up = layer_name.upper()
        for tok in ("_F", "FLOOR_", "FL"):
            if tok in up:
                tail = up.split(tok, 1)[1]
                digits = "".join(ch for ch in tail if ch.isdigit())
                if digits:
                    return int(digits)
        return 0

    i = 0
    n = len(pairs)
    while i < n:
        code, val = pairs[i]
        if code == "0" and val == "LWPOLYLINE":
            layer = "ROOMS_F0"
            pts: list[tuple[float, float]] = []
            cur_x: float | None = None
            i += 1
            while i < n and pairs[i][0] != "0":
                c, v = pairs[i]
                if c == "8":
                    layer = v
                elif c == "10":
                    cur_x = float(v) * unit_scale
                elif c == "20" and cur_x is not None:
                    pts.append((round(cur_x, 4), round(float(v) * unit_scale, 4)))
                    cur_x = None
                i += 1
            if len(pts) >= 3:
                polys_by_floor.setdefault(_floor_from_layer(layer), []).append(pts)
        elif code == "0" and val in ("TEXT", "MTEXT"):
            layer = "LABELS_F0"
            tx = ty = 0.0
            txt = ""
            i += 1
            while i < n and pairs[i][0] != "0":
                c, v = pairs[i]
                if c == "8":
                    layer = v
                elif c == "10":
                    tx = float(v) * unit_scale
                elif c == "20":
                    ty = float(v) * unit_scale
                elif c == "1":
                    txt = v
                i += 1
            if txt:
                labels_by_floor.setdefault(_floor_from_layer(layer), []).append((tx, ty, txt))
        else:
            i += 1

    if not polys_by_floor:
        raise ValueError(f"No closed room LWPOLYLINE entities found in DXF: {dxf_path}")

    floors_out: list[dict[str, Any]] = []
    for fi in sorted(polys_by_floor):
        rooms_f: list[dict[str, Any]] = []
        fl_labels = labels_by_floor.get(fi, [])
        for ridx, poly in enumerate(polys_by_floor[fi]):
            (x0, y0), (x1, y1) = _bounds_from_poly(poly)
            rid = f"f{fi}_r{ridx}"
            role = "corridor" if (ridx == 0 and (x1 - x0) / max(y1 - y0, 0.1) > 2.5) else "office"
            for lx, ly, ltxt in fl_labels:
                if _poly_contains_dxf(poly, lx, ly):
                    if ":" in ltxt:
                        rid, role = [s.strip() for s in ltxt.split(":", 1)]
                    else:
                        role = ltxt.strip()
                    break
            rooms_f.append({"id": rid, "role": role, "type": _map_role(role)[0], "polygon": [list(p) for p in poly]})
        floors_out.append({"floor_index": fi, "rooms": rooms_f, "doors": []})

    building_dict = {
        "building_id": world_id or f"dxf_{Path(dxf_path).stem}",
        "source_format": "dxf",
        "theme": theme,
        "floors": floors_out,
    }
    return import_building_json(
        building_dict,
        world_id=world_id,
        furnish=furnish,
        seed=seed,
        preserve_oblique=preserve_oblique,
    )


def convert_mansion_world_json(
    data: dict[str, Any],
    *,
    world_id: str | None = None,
    furnish: bool = True,
    seed: int = 10421,
    preserve_oblique: bool | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Adapter converting MansionWorld floorplan JSON (`floors` / `rooms` / `portals`) to `WorldSpec`."""
    floors_in = data.get("floors") or [{"floor_index": 0, "rooms": data.get("rooms", []), "portals": data.get("portals", [])}]
    floors_norm: list[dict[str, Any]] = []
    for idx, fl in enumerate(floors_in):
        fi = int(fl.get("floor_index", fl.get("level", idx)))
        rooms_n = []
        for ridx, rm in enumerate(fl.get("rooms", [])):
            rid = str(rm.get("room_id") or rm.get("id") or f"mw_f{fi}_r{ridx}")
            role = str(rm.get("category") or rm.get("role") or rm.get("room_type") or "office")
            entry: dict[str, Any] = {"id": rid, "role": role, "type": _map_role(role)[0]}
            if rm.get("polygon"):
                entry["polygon"] = [[float(p[0]), float(p[1])] for p in rm["polygon"]]
            elif rm.get("bbox"):
                b = rm["bbox"]
                entry["bounds"] = [[float(b[0]), float(b[1])], [float(b[2]), float(b[3])]] if len(b) == 4 else b
            else:
                entry["bounds"] = rm["bounds"]
            rooms_n.append(entry)
        doors_n = []
        for pt in fl.get("portals", fl.get("doors", [])):
            rooms_pair = pt.get("rooms") or pt.get("connects")
            if rooms_pair and len(rooms_pair) == 2:
                doors_n.append(
                    {
                        "rooms": list(rooms_pair),
                        "center": pt.get("center", [0.0, 0.0]),
                        "width": float(pt.get("width", pt.get("width_m", 1.1))),
                        "door_mode": pt.get("door_mode", "closed_pushable"),
                    }
                )
        floors_norm.append({"floor_index": fi, "rooms": rooms_n, "doors": doors_n})

    building_dict = {
        "building_id": world_id or str(data.get("building_id") or data.get("id") or "mansion_world_import"),
        "source_format": "mansion_world",
        "theme": str(data.get("theme", "dorm_apartment")),
        "ceiling_height_m": float(data.get("ceiling_height_m", 3.1)),
        "floors": floors_norm,
    }
    return import_building_json(
        building_dict,
        world_id=world_id,
        furnish=furnish,
        seed=seed,
        preserve_oblique=preserve_oblique,
    )


def convert_procthor_house(
    house: dict[str, Any],
    *,
    world_id: str | None = None,
    furnish: bool = True,
    seed: int = 10431,
    preserve_oblique: bool | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Adapter converting AI2-THOR / ProcTHOR `house.json` (X-Z ground plane) to Z-up OpenUSD `WorldSpec`."""
    rooms_n: list[dict[str, Any]] = []
    for idx, rm in enumerate(house.get("rooms", [])):
        rid = str(rm.get("id", f"room|{idx}")).replace("|", "_")
        rtype_raw = str(rm.get("roomType", "LivingRoom"))
        fp = rm.get("floorPolygon", [])
        # ProcTHOR uses Unity Y-up with ground plane (x, z) -> map to OpenUSD Z-up (x, z)
        poly = [[float(pt["x"]), float(pt["z"])] for pt in fp]
        rooms_n.append({"id": rid, "role": rtype_raw, "type": _map_role(rtype_raw)[0], "polygon": poly})

    doors_n: list[dict[str, Any]] = []
    for d in house.get("doors", []):
        r0 = str(d.get("room0", "")).replace("|", "_")
        r1 = str(d.get("room1", "")).replace("|", "_")
        if not r0 or not r1 or r0 == r1 or "exterior" in r0.lower() or "exterior" in r1.lower():
            continue
        pos = d.get("assetPosition") or {"x": 0.0, "z": 0.0}
        doors_n.append(
            {
                "rooms": [r0, r1],
                "center": [float(pos.get("x", 0.0)), float(pos.get("z", 0.0))],
                "width": float(d.get("width", 1.05)),
                "door_mode": "closed_pushable",
            }
        )

    building_dict = {
        "building_id": world_id or str(house.get("metadata", {}).get("house_id", "procthor_house")),
        "source_format": "procthor",
        "theme": "dorm_apartment",
        "ceiling_height_m": float(house.get("proceduralParameters", {}).get("ceilingHeight", 3.0)),
        "floors": [{"floor_index": 0, "rooms": rooms_n, "doors": doors_n}],
    }
    return import_building_json(
        building_dict,
        world_id=world_id,
        furnish=furnish,
        seed=seed,
        preserve_oblique=preserve_oblique,
    )
