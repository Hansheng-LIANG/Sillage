"""Prior-driven causal disaster planner: turns intact WorldSpec + DisasterEventSpec into a pre-bake world.

Modularized into composable `DisasterOperator` functions (M9) so built-in disaster kinds
(D1-D8) and custom/M11 operators (fire/smoke, flood/water, power outage, irregular collapse)
share the same mother-world provenance ledger and entity-level RNG.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from sillage.assets.profiles import resolve_asset_profile
from sillage.specs.world_spec import (
    PhysicsForceSpec,
    PropSpec,
    RoomSpec,
    SmokeDustZoneSpec,
    SpatialFieldSpec,
    WorldSpec,
)
from sillage.specs.structure import (
    contains,
    edges,
    is_axis_aligned,
    polygon_interior_point,
    rectangles,
)
from sillage.worldgen.compiler.geometry import (
    WALL_THICKNESS,
    canonical_line_2d,
    filter_wall_obbs_for_room,
    max_wall_penetration_sat,
    obb3_from_box_pose,
    obb3_penetration_sat,
    oriented_wall_segments,
    outline,
    rot3_zyx,
    wall_segment_obbs,
)
from sillage.worldgen.damage.operator_base import (
    DisasterContext,
    get_disaster_operator,
    list_disaster_operators,
    register_disaster_operator,
)
from sillage.worldgen.rng import entity_rng

# Backward-compatible aliases kept for tests & internal callers
_rot3_zyx = rot3_zyx
_obb3_from_prop_pose = obb3_from_box_pose
_obb3_penetration_sat = obb3_penetration_sat

__all__ = [
    "DisasterContext",
    "DisasterEventSpec",
    "DisasterKind",
    "get_disaster_operator",
    "list_disaster_operators",
    "plan_causal_disaster",
    "register_disaster_operator",
    "sample_random_collapse_plan",
]

DisasterKind = Literal[
    "earthquake",
    "impact_or_blast",
    "ceiling_collapse",
    "wall_breach",
    "slanted_slab",
    "fallen_beam",
    "mixed_disaster",
    "secondary_drop",
    "floor_slab_breach",
    "vertical_core_blocked",
    "earthquake_irregular",
    "fire_smoke",
    "flood_water",
    "power_outage",
]


class DisasterEventSpec(BaseModel):
    """Declarative cause primitive for a post-disaster branch."""

    event_id: str
    kind: DisasterKind | str
    target_room_id: str
    epicenter_xyz: tuple[float, float, float] | None = None
    shock_dir_xy: tuple[float, float] = (1.0, 0.0)
    intensity: float = Field(default=0.75, ge=0.1, le=1.0)
    radius_m: float = Field(default=5.5, gt=0.5)
    include_secondary_hazards: bool = False
    include_secondary_drop: bool = False
    seed: int = 42
    natural_in_place: bool = True
    select_loaded_slab_zone: bool = True
    batched_release: bool = True
    fracture_style: Literal["box", "voronoi"] = "voronoi"
    params: dict[str, Any] = Field(default_factory=dict)


def _room_center_xyz(room: RoomSpec) -> tuple[float, float, float]:
    (x0, y0), (x1, y1) = room.bounds_xy
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    poly = outline(room)
    if contains(poly, cx, cy):
        return (cx, cy, room.elevation_z)
    if is_axis_aligned(poly):
        sub = list(rectangles(poly))
        if sub:
            best = max(sub, key=lambda r: (r[1][0] - r[0][0]) * (r[1][1] - r[0][1]))
            return (0.5 * (best[0][0] + best[1][0]), 0.5 * (best[0][1] + best[1][1]), room.elevation_z)
    ix, iy = polygon_interior_point(poly)
    return (ix, iy, room.elevation_z)


def _wall_material_debris(wall_mat: str) -> tuple[str, str]:
    low = wall_mat.lower()
    if "brick" in low:
        return ("brick_fragment", "brick_rubble")
    if "concrete" in low or "steel" in low or "industrial" in low:
        return ("slab_debris", "concrete_rubble")
    return ("rubble", "plaster_rubble")


def _wall_solid_area_in_rect(
    segs_on_plane: list[tuple[float, float, float, float]],
    g0: float,
    g1: float,
    gz0: float,
    gz1: float,
) -> float:
    """Compute exact solid wall area inside `[g0, g1] x [gz0, gz1]` from non-overlapping `wall_segments`."""
    total = 0.0
    for sx, su, sz, sh in segs_on_plane:
        ow = min(su, g1) - max(sx, g0)
        oh = min(sh, gz1) - max(sz, gz0)
        if ow > 1e-6 and oh > 1e-6:
            total += ow * oh
    return total


def _pick_wall_for_breach(
    room: RoomSpec,
    structure: Any,
    gz0: float,
    gz1: float,
) -> dict[str, Any] | None:
    """Find a solid wall breach window on `room` (horizontal, vertical, or arbitrary oblique edge).

    Strictly avoids overlapping existing doors/windows whenever a solid wall run exists,
    computes inward normal `(in_nx, in_ny)` by sampling `outline(room)` directly, and
    identifies the true opposite-side room for horizontal smoke/airflow breach coupling.
    """
    room_poly = outline(room)
    same_floor = [r for r in structure.rooms if r.floor_index == room.floor_index and r.room_id != room.room_id]
    nb_polys = [(nb.room_id, outline(nb)) for nb in same_floor]

    # Collect compiled solid wall segments indexed by canonical line key `(tx, ty, d, floor_index)`
    segs_by_line: dict[tuple[float, float, float, int], list[tuple[float, float, float, float]]] = {}
    line_geom: dict[tuple[float, float, float, int], tuple[float, float, float, float, float]] = {}
    for _owner, p0, p1, _yaw, sz, sh in oriented_wall_segments(structure):
        if sz >= gz1 - 1e-4 or sh <= gz0 + 1e-4:
            continue
        canon = canonical_line_2d(p0[0], p0[1], p1[0], p1[1])
        if canon is None:
            continue
        tx, ty, nx, ny, d, sa, sb = canon
        lkey = (round(tx, 4), round(ty, 4), round(d, 4), int(room.floor_index))
        if lkey not in line_geom:
            line_geom[lkey] = (tx, ty, nx, ny, d)
        else:
            tx, ty, nx, ny, d = line_geom[lkey]
            pa = tx * p0[0] + ty * p0[1]
            pb = tx * p1[0] + ty * p1[1]
            sa, sb = min(pa, pb), max(pa, pb)
        segs_by_line.setdefault(lkey, []).append((float(sa), float(sb), float(sz), float(sh)))

    req_h = max(0.1, gz1 - gz0)
    candidates: list[tuple[float, dict[str, Any]]] = []

    def _probe_sides(
        mx: float, my: float, nx: float, ny: float
    ) -> tuple[tuple[float, float], str | None, bool] | None:
        for eps in (0.22, 0.14):
            p_pos = (mx + nx * eps, my + ny * eps)
            p_neg = (mx - nx * eps, my - ny * eps)
            in_pos = contains(room_poly, p_pos[0], p_pos[1])
            in_neg = contains(room_poly, p_neg[0], p_neg[1])
            if in_pos != in_neg:
                in_vec = (nx, ny) if in_pos else (-nx, -ny)
                p_out = p_neg if in_pos else p_pos
                nb_id = next((nid for nid, npoly in nb_polys if contains(npoly, p_out[0], p_out[1])), None)
                has_deep = contains(room_poly, mx + in_vec[0] * 0.70, my + in_vec[1] * 0.70)
                return in_vec, nb_id, has_deep
        return None

    for (ax, ay), (bx, by) in edges(room_poly):
        canon = canonical_line_2d(ax, ay, bx, by)
        if canon is None:
            continue
        tx, ty, nx, ny, d, a, b = canon
        lkey = (round(tx, 4), round(ty, 4), round(d, 4), int(room.floor_index))
        if lkey in line_geom:
            tx, ty, nx, ny, d = line_geom[lkey]
            pa = tx * ax + ty * ay
            pb = tx * bx + ty * by
            a, b = min(pa, pb), max(pa, pb)
        span_len = b - a
        if span_len < 0.85:
            continue
        plane_segs = segs_by_line.get(lkey, [])
        if not plane_segs:
            continue

        bps = {float(a), float(b)}
        for sx, su, _sz, _sh in plane_segs:
            if su > a + 1e-4 and sx < b - 1e-4:
                bps.add(max(float(a), sx))
                bps.add(min(float(b), su))
        xs = sorted(bps)

        solid_runs: list[tuple[float, float]] = []
        run_s: float | None = None
        run_e: float | None = None
        for x0, x1 in zip(xs, xs[1:]):
            if x1 - x0 < 1e-4:
                continue
            covered_h = _wall_solid_area_in_rect(plane_segs, x0, x1, gz0, gz1) / (x1 - x0)
            if covered_h >= req_h - 0.02:
                if run_s is None:
                    run_s = x0
                run_e = x1
            else:
                if run_s is not None and run_e is not None:
                    solid_runs.append((run_s, run_e))
                run_s = run_e = None
        if run_s is not None and run_e is not None:
            solid_runs.append((run_s, run_e))

        ox, oy = d * nx, d * ny
        for r0, r1 in solid_runs:
            rlen = r1 - r0
            if rlen < 0.65:
                continue
            gap_w = round(min(1.65, max(0.65, min(rlen - 0.04 if rlen > 0.75 else rlen, max(0.95, rlen * 0.65)))), 3)
            g_mid = 0.5 * (r0 + r1)
            g0, g1 = round(g_mid - gap_w * 0.5, 4), round(g_mid + gap_w * 0.5, 4)
            mid_x, mid_y = ox + tx * g_mid, oy + ty * g_mid
            probed = _probe_sides(mid_x, mid_y, nx, ny)
            if probed is None:
                continue
            in_vec, nb_id, has_deep = probed
            solid_area = _wall_solid_area_in_rect(plane_segs, g0, g1, gz0, gz1)
            if solid_area < 0.25:
                continue
            score = (
                (1000.0 if nb_id is not None else 0.0)
                + (150.0 if has_deep else 0.0)
                + (50.0 if gap_w >= 0.95 else 0.0)
                + min(rlen, 5.0) * 10.0
                + solid_area
            )
            p0_gap = (round(ox + tx * g0, 4), round(oy + ty * g0, 4))
            p1_gap = (round(ox + tx * g1, 4), round(oy + ty * g1, 4))
            is_horiz = abs(ty) < 1e-4
            is_vert = abs(tx) < 1e-4
            candidates.append(
                (
                    score,
                    {
                        "tx": tx,
                        "ty": ty,
                        "nx": nx,
                        "ny": ny,
                        "d": d,
                        "g0": g0,
                        "g1": g1,
                        "p0": p0_gap,
                        "p1": p1_gap,
                        "inward_xy": in_vec,
                        "neighbor_room_id": nb_id,
                        "solid_area_m2": solid_area,
                        "axis_k": 0 if is_horiz else (1 if is_vert else None),
                        "axis_fixed": (
                            round(0.5 * (p0_gap[1] + p1_gap[1]), 4)
                            if is_horiz
                            else (round(0.5 * (p0_gap[0] + p1_gap[0]), 4) if is_vert else None)
                        ),
                    },
                )
            )

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _build_support_children(props: list[PropSpec]) -> dict[str, list[str]]:
    children: dict[str, list[str]] = {}
    for p in props:
        parent = p.parent_prop_id or p.attributes.get("supported_by")
        if parent:
            children.setdefault(str(parent), []).append(p.prop_id)
    return children


def _all_descendants(root_id: str, children_map: dict[str, list[str]]) -> list[str]:
    out: list[str] = []
    stack = list(children_map.get(root_id, []))
    seen: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        stack.extend(children_map.get(cur, []))
    return out


def _prop_size(prop: PropSpec) -> tuple[float, float, float]:
    sz = prop.attributes.get("size_xyz")
    if sz and len(sz) == 3:
        return (float(sz[0]), float(sz[1]), float(sz[2]))
    return (0.8, 0.6, 0.85)


def _clamp_in_room(room: RoomSpec, px: float, py: float, pad: float = 0.35) -> tuple[float, float]:
    """Clamp `(px, py)` strictly inside the true 2D room polygon `outline(room)` with inward margin."""
    poly = outline(room)
    if (
        contains(poly, px, py)
        and contains(poly, px - pad, py - pad)
        and contains(poly, px + pad, py - pad)
        and contains(poly, px - pad, py + pad)
        and contains(poly, px + pad, py + pad)
    ):
        return (px, py)

    if is_axis_aligned(poly):
        sub = list(rectangles(poly))
        if sub:
            best_pt: tuple[float, float] | None = None
            best_d2 = float("inf")
            for (x0, y0), (x1, y1) in sub:
                px_pad = min(pad, max(0.05, 0.45 * (x1 - x0)))
                py_pad = min(pad, max(0.05, 0.45 * (y1 - y0)))
                cx = max(x0 + px_pad, min(x1 - px_pad, px))
                cy = max(y0 + py_pad, min(y1 - py_pad, py))
                d2 = (cx - px) ** 2 + (cy - py) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_pt = (cx, cy)
            if best_pt is not None:
                return best_pt
    else:
        ix, iy = polygon_interior_point(poly)
        # Pull toward guaranteed interior point until strictly inside with margin `pad`
        def _pt_ok(qx: float, qy: float, m: float) -> bool:
            if not contains(poly, qx, qy):
                return False
            for (ax, ay), (bx, by) in edges(poly):
                dx, dy = bx - ax, by - ay
                den = dx * dx + dy * dy
                t = 0.0 if den <= 1e-12 else max(0.0, min(1.0, ((qx - ax) * dx + (qy - ay) * dy) / den))
                if math.hypot(qx - (ax + t * dx), qy - (ay + t * dy)) < m:
                    return False
            return True

        for margin in (pad, pad * 0.5, 0.05):
            if _pt_ok(px, py, margin):
                return (px, py)
            lo, hi = 0.0, 1.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                qx = px + (ix - px) * mid
                qy = py + (iy - py) * mid
                if _pt_ok(qx, qy, margin):
                    hi = mid
                else:
                    lo = mid
            qx = px + (ix - px) * hi
            qy = py + (iy - py) * hi
            if _pt_ok(qx, qy, margin):
                return (qx, qy)
        return (ix, iy)

    (x0, y0), (x1, y1) = room.bounds_xy
    lo_x, hi_x = min(x0 + pad, 0.5 * (x0 + x1)), max(x1 - pad, 0.5 * (x0 + x1))
    lo_y, hi_y = min(y0 + pad, 0.5 * (y0 + y1)), max(y1 - pad, 0.5 * (y0 + y1))
    return (max(lo_x, min(hi_x, px)), max(lo_y, min(hi_y, py)))


# ==============================================================================
# Modular Built-In Disaster Operators (D1 - D8)
# ==============================================================================


def _op_furniture_topple(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """D1: High-COM furniture toppling and support-tree cascade release."""
    epx, epy, _ = epicenter
    sdx, sdy = shock_dir
    released_ids: set[str] = set()
    for prop in list(ctx.out.props):
        if prop.room_id != room.room_id or prop.pose_xyz_yaw is None:
            continue
        if prop.attributes.get("locked") or prop.attributes.get("visual_only"):
            continue
        px, py, _, _ = prop.pose_xyz_yaw
        dist = math.hypot(px - epx, py - epy)
        if dist > ev.radius_m:
            continue
        size = _prop_size(prop)
        prof = resolve_asset_profile(prop.category, size, prop.attributes)
        susc = prof.topple_susceptibility(size)
        is_supported = bool(prop.parent_prop_id or prop.attributes.get("supported_by"))

        if ev.kind == "impact_or_blast" and dist > 0.15:
            dir_x, dir_y = (px - epx) / dist, (py - epy) / dist
        else:
            dir_x, dir_y = sdx, sdy
        atten = max(0.35, 1.0 - dist / max(ev.radius_m * 1.2, 1.0))

        if not is_supported and (prof.physics_role == "topple_prone" or susc >= 1.85):
            mass = prop.mass_kg or min(38.0, max(6.0, prof.mass_kg * 0.65))
            prop.physics_mode = "dynamic_pushable"
            prop.mass_kg = round(mass, 2)
            imp_mag = round(mass * (2.6 + 2.4 * ev.intensity) * atten, 2)
            prop.attributes["allow_overlap"] = True
            prop.attributes["bake_batch"] = 1 if ev.batched_release else 0
            prop.attributes["bake_impulse_Ns"] = [
                round(dir_x * imp_mag, 3),
                round(dir_y * imp_mag, 3),
                round(mass * 0.35, 3),
            ]
            prop.attributes["bake_apply_z_frac"] = 0.80
            prop.attributes["causal_mechanism"] = "toppled_by_shock"
            prop.attributes["provenance"] = {
                "source_world_id": ctx.intact_spec.meta.world_id,
                "source_prop_id": prop.prop_id,
                "event_id": ev.event_id,
                "mechanism": "toppled_by_shock",
                "topple_susceptibility": susc,
            }
            ctx.baked_body_ids.add(prop.prop_id)
            released_ids.add(prop.prop_id)
            ctx.provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

        elif not is_supported and prof.physics_role == "pushable" and prop.category not in ("rug",):
            mass = prop.mass_kg or max(1.5, min(14.0, prof.mass_kg))
            prop.physics_mode = "dynamic_pushable"
            prop.mass_kg = round(mass, 2)
            imp_mag = round(mass * (1.8 + 1.8 * ev.intensity) * atten, 2)
            p_rng = entity_rng(ev.seed, "d1_pushable", f"{ev.event_id}:{prop.prop_id}")
            prop.attributes["allow_overlap"] = True
            prop.attributes["bake_batch"] = 1 if ev.batched_release else 0
            prop.attributes["bake_impulse_Ns"] = [
                round((dir_x + p_rng.uniform(-0.25, 0.25)) * imp_mag, 3),
                round((dir_y + p_rng.uniform(-0.25, 0.25)) * imp_mag, 3),
                round(mass * 0.4, 3),
            ]
            prop.attributes["bake_apply_z_frac"] = 0.65
            prop.attributes["causal_mechanism"] = "displaced_by_shock"
            prop.attributes["provenance"] = {
                "source_world_id": ctx.intact_spec.meta.world_id,
                "source_prop_id": prop.prop_id,
                "event_id": ev.event_id,
                "mechanism": "displaced_by_shock",
            }
            ctx.baked_body_ids.add(prop.prop_id)
            released_ids.add(prop.prop_id)
            ctx.provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

        elif is_supported and prop.category not in ("panel", "post", "faucet", "sink", "mattress", "sign"):
            parent_id = prop.parent_prop_id or prop.attributes.get("supported_by")
            mass = prop.mass_kg or max(0.35, min(6.0, prof.mass_kg))
            prop.physics_mode = "dynamic_pushable"
            prop.mass_kg = round(mass, 2)
            prop.attributes["allow_overlap"] = True
            prop.attributes["former_supported_by"] = parent_id
            prop.attributes.pop("supported_by", None)
            prop.parent_prop_id = None
            p_rng = entity_rng(ev.seed, "d1_supported", f"{ev.event_id}:{prop.prop_id}")
            imp_mag = round(mass * (1.9 + 2.2 * ev.intensity) * atten, 3)
            prop.attributes["bake_batch"] = 2 if ev.batched_release else 0
            prop.attributes["bake_impulse_Ns"] = [
                round((dir_x + p_rng.uniform(-0.35, 0.35)) * imp_mag, 3),
                round((dir_y + p_rng.uniform(-0.35, 0.35)) * imp_mag, 3),
                round(mass * p_rng.uniform(0.3, 0.9), 3),
            ]
            prop.attributes["bake_apply_z_frac"] = 0.60
            prop.attributes["causal_mechanism"] = "released_from_support"
            prop.attributes["provenance"] = {
                "source_world_id": ctx.intact_spec.meta.world_id,
                "source_prop_id": prop.prop_id,
                "former_supported_by": parent_id,
                "event_id": ev.event_id,
                "mechanism": "released_from_support",
            }
            ctx.baked_body_ids.add(prop.prop_id)
            released_ids.add(prop.prop_id)
            ctx.provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

    for rid in list(released_ids):
        for desc_id in _all_descendants(rid, ctx.support_children):
            if desc_id in released_ids or desc_id not in ctx.props_by_id:
                continue
            dp = ctx.props_by_id[desc_id]
            if dp.attributes.get("visual_only"):
                continue
            prof = resolve_asset_profile(dp.category, _prop_size(dp), dp.attributes)
            dp.physics_mode = "dynamic_pushable"
            dp.mass_kg = round(dp.mass_kg or max(0.35, prof.mass_kg), 2)
            dp.attributes["allow_overlap"] = True
            dp.attributes["former_supported_by"] = dp.attributes.pop("supported_by", rid)
            dp.parent_prop_id = None
            dp.attributes["bake_impulse_Ns"] = [round(sdx * dp.mass_kg * 1.5, 3), round(sdy * dp.mass_kg * 1.5, 3), 0.3]
            dp.attributes["provenance"] = {
                "source_world_id": ctx.intact_spec.meta.world_id,
                "source_prop_id": dp.prop_id,
                "former_supported_by": rid,
                "event_id": ev.event_id,
                "mechanism": "cascade_from_toppled_parent",
            }
            ctx.baked_body_ids.add(dp.prop_id)
            ctx.provenance_ledger[dp.prop_id] = dp.attributes["provenance"]


def _obb3_corners(
    obb: tuple[tuple[float, float, float], tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]], tuple[float, float, float]]
) -> list[tuple[float, float, float]]:
    (cx, cy, cz), (u0, u1, u2), (hx, hy, hz) = obb
    pts: list[tuple[float, float, float]] = []
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            for sz in (-hz, hz):
                pts.append(
                    (
                        cx + sx * u0[0] + sy * u1[0] + sz * u2[0],
                        cy + sx * u0[1] + sy * u1[1] + sz * u2[1],
                        cz + sx * u0[2] + sy * u1[2] + sz * u2[2],
                    )
                )
    return pts


def _convex_hull_2d(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's monotone chain 2D convex hull (CCW)."""
    uniq = sorted({(round(p[0], 6), round(p[1], 6)) for p in pts})
    if len(uniq) <= 2:
        return uniq

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-10:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-10:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _obb_xy_inside_poly(
    obb: tuple[tuple[float, float, float], tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]], tuple[float, float, float]],
    poly: list[tuple[float, float]],
    *,
    wall_margin: float = 0.0,
    rm_edges: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
) -> bool:
    """Exact 2D convex-hull containment check for a rotated/tilted 3D OBB inside `poly` (D02/D03)."""
    from sillage.specs.structure import point_min_distance_to_boundary, polygon_boolean_area

    pts2 = [(c[0], c[1]) for c in _obb3_corners(obb)]
    for x, y in pts2:
        if not contains(poly, x, y):
            return False
        if wall_margin > 0.0 and rm_edges is not None:
            if point_min_distance_to_boundary(x, y, rm_edges) < wall_margin:
                return False
    hull = _convex_hull_2d(pts2)
    if len(hull) < 3:
        return True
    return polygon_boolean_area([hull], [poly]) <= 1e-6


def _rect_strictly_inside_poly(
    poly: list[tuple[float, float]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    wall_margin: float = 0.05,
) -> bool:
    """Return True iff closed rectangle `[x0,x1]x[y0,y1]` lies strictly inside `poly` with `wall_margin`."""
    from sillage.specs.structure import point_min_distance_to_boundary, polygon_intersection_area, rect_to_polygon

    if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4:
        return False
    b_edges = edges(poly)
    for px in (x0, 0.5 * (x0 + x1), x1):
        for py in (y0, 0.5 * (y0 + y1), y1):
            if not contains(poly, px, py):
                return False
            if wall_margin > 0.0 and point_min_distance_to_boundary(px, py, b_edges) < wall_margin - 1e-4:
                return False
    rect_area = (x1 - x0) * (y1 - y0)
    ov = polygon_intersection_area(rect_to_polygon(((x0, y0), (x1, y1))), poly)
    return abs(ov - rect_area) <= max(1e-4, rect_area * 1e-3)


def _op_ceiling_collapse(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """D2: Ceiling cutout strictly inside room polygon and overhead tiles / fixtures / duct debris."""
    from sillage.specs.structure import (
        point_min_distance_to_boundary,
        polygon_safe_interior_point,
    )

    epx, epy, _ = epicenter
    sdx, sdy = shock_dir
    room_poly = outline(room)
    rm_edges = edges(room_poly)
    (x0, y0), (x1, y1) = room.bounds_xy

    # Pick anchor strictly inside room polygon maximizing clearance (D02)
    safe_c = polygon_safe_interior_point(room_poly, min_margin=0.25) or polygon_safe_interior_point(room_poly)
    if safe_c is None:
        return
    if contains(room_poly, epx, epy) and point_min_distance_to_boundary(epx, epy, rm_edges) >= 0.45:
        hx, hy = float(epx), float(epy)
    else:
        hx, hy = float(safe_c[0]), float(safe_c[1])

    max_hw = min(1.2, (x1 - x0) * 0.28)
    max_hd = min(1.1, (y1 - y0) * 0.28)
    chosen_rect: tuple[float, float, float, float] | None = None
    # Try shrinking from requested size down to 0.35 m half-extent until hole fits strictly inside `room_poly`
    for anchor_x, anchor_y in ((hx, hy), (float(safe_c[0]), float(safe_c[1]))):
        for scale in (1.0, 0.85, 0.70, 0.55, 0.42, 0.32):
            hw = max_hw * scale
            hd = max_hd * scale
            if hw < 0.22 or hd < 0.22:
                continue
            if _rect_strictly_inside_poly(room_poly, anchor_x - hw, anchor_y - hd, anchor_x + hw, anchor_y + hd, wall_margin=0.10):
                chosen_rect = (anchor_x - hw, anchor_y - hd, anchor_x + hw, anchor_y + hd)
                hx, hy = anchor_x, anchor_y
                break
        if chosen_rect is not None:
            break

    if chosen_rect is None:
        # Room too narrow for a ceiling collapse hole: explicitly record skip without fake hole!
        ctx.structural_changes.append(
            {"event_id": ev.event_id, "room_id": room.room_id, "kind": "ceiling_hole", "skipped": True, "reason": "insufficient_interior_area"}
        )
        return

    rx0, ry0, rx1, ry1 = chosen_rect
    hw, hd = 0.5 * (rx1 - rx0), 0.5 * (ry1 - ry0)
    hole = [[round(rx0, 3), round(ry0, 3)], [round(rx1, 3), round(ry1, 3)]]
    dmg = dict(room.attributes.get("damage", {}))
    dmg["ceiling_hole"] = hole
    room.attributes["damage"] = dmg
    room.attributes.setdefault("ceiling_cutouts", []).append(
        {"bounds_xy": hole, "kind": "ceiling_collapse", "event_id": ev.event_id}
    )
    ctx.structural_changes.append(
        {"event_id": ev.event_id, "room_id": room.room_id, "kind": "ceiling_hole", "bounds_xy": hole}
    )

    from sillage.specs.structure import merged_room_wall_intervals as _cc_walls

    cc_wall_yaws = list(dict.fromkeys(round(math.atan2(w[1], w[0]), 4) for w in _cc_walls(room_poly)))
    cc_aligned_yaws = list(
        dict.fromkeys(
            cc_wall_yaws + [round(yw + math.pi * 0.5, 4) for yw in cc_wall_yaws]
        )
    ) or [0.0, round(math.pi * 0.5, 4)]
    room_walls_cc = filter_wall_obbs_for_room(
        wall_segment_obbs(ctx.out.structure, floor_index=room.floor_index),
        room.bounds_xy,
        pad=0.35,
    )

    def _cc_debris_fits(
        cx_v: float,
        cy_v: float,
        cz_v: float,
        yaw_v: float,
        sz_v: tuple[float, float, float],
        tilt_v: list[float],
    ) -> bool:
        obb_v = obb3_from_box_pose(cx_v, cy_v, cz_v, yaw_v, sz_v, tilt_v)
        if not _obb_xy_inside_poly(obb_v, room_poly):
            return False
        return max_wall_penetration_sat(obb_v, room_walls_cc, margin=0.003) <= 0.0

    z_drop = room.elevation_z + room.ceiling_height - 0.35
    n_tiles = 6 if ev.intensity >= 0.7 else 4
    spawned_cc_props = 0
    for i in range(n_tiles):
        tid = ctx.unique_id(f"ceil_tile_{ev.event_id}_{i}")
        base_sz = (
            min(rng.uniform(0.55, 0.78), max(0.28, hw * 1.4)),
            min(rng.uniform(0.52, 0.72), max(0.28, hd * 1.4)),
            0.045,
        )
        tz = round(z_drop - i * 0.14, 3)
        placed_tile = None
        for scale in (1.0, 0.78, 0.58, 0.42):
            tile_sz = (round(base_sz[0] * scale, 3), round(base_sz[1] * scale, 3), 0.045)
            for attempt in range(36):
                if attempt < 18:
                    cx_t = round(hx + rng.uniform(-max(0.02, hw * 0.65), max(0.02, hw * 0.65)), 3)
                    cy_t = round(hy + rng.uniform(-max(0.02, hd * 0.65), max(0.02, hd * 0.65)), 3)
                    yaw_t = round(rng.uniform(-0.8, 0.8), 5) if attempt < 10 else rng.choice(cc_aligned_yaws)
                elif attempt < 28:
                    cx_t = round(hx + rng.uniform(-max(0.01, hw * 0.28), max(0.01, hw * 0.28)), 3)
                    cy_t = round(hy + rng.uniform(-max(0.01, hd * 0.28), max(0.01, hd * 0.28)), 3)
                    yaw_t = cc_aligned_yaws[attempt % len(cc_aligned_yaws)]
                else:
                    ax_c, ay_c = (hx, hy) if attempt % 2 == 0 else (float(safe_c[0]), float(safe_c[1]))
                    cx_t, cy_t = round(ax_c, 3), round(ay_c, 3)
                    yaw_t = cc_aligned_yaws[attempt % len(cc_aligned_yaws)]
                tilt_t = [round(rng.uniform(-22, 22), 1), round(rng.uniform(-18, 18), 1)]
                if _cc_debris_fits(cx_t, cy_t, tz, yaw_t, tile_sz, tilt_t):
                    placed_tile = (cx_t, cy_t, yaw_t, tile_sz, tilt_t)
                    break
            if placed_tile is not None:
                break
        if placed_tile is None:
            continue
        tx, ty, yaw_t, tile_sz, tilt_t = placed_tile
        prov = {
            "source_world_id": ctx.intact_spec.meta.world_id,
            "source_structure": f"Room_{room.room_id}/Ceiling",
            "event_id": ev.event_id,
            "mechanism": "ceiling_collapse_debris",
        }
        ctx.out.props.append(
            PropSpec(
                prop_id=tid,
                room_id=room.room_id,
                category="ceiling_tile",
                placement="explicit",
                pose_xyz_yaw=(tx, ty, tz, yaw_t),
                physics_mode="dynamic_pushable",
                mass_kg=2.4,
                attributes={
                    "procedural": True,
                    "material_hint": "frost",
                    "size_xyz": list(tile_sz),
                    "allow_overlap": True,
                    "tilt_deg": tilt_t,
                    "bake_impulse_Ns": [round(rng.uniform(-0.8, 0.8), 3), round(rng.uniform(-0.8, 0.8), 3), -1.8],
                    "provenance": prov,
                },
            )
        )
        ctx.baked_body_ids.add(tid)
        ctx.provenance_ledger[tid] = prov
        spawned_cc_props += 1
    z_fix = round(z_drop - 0.55, 3)
    for tag, cat, sz_raw, mat, mass in (
        ("fixture", "task_light", (min(1.15, max(0.40, hw * 1.5)), 0.22, 0.06), "steel", 3.2),
        ("duct", "panel", (min(1.35, max(0.45, hw * 1.6)), 0.26, 0.22), "steel", 6.5),
    ):
        fid = ctx.unique_id(f"ceil_{tag}_{ev.event_id}")
        placed_fx = None
        for scale in (1.0, 0.78, 0.58, 0.42):
            sz_f = (round(float(sz_raw[0]) * scale, 3), round(float(sz_raw[1]) * scale, 3), round(float(sz_raw[2]), 3))
            for attempt in range(36):
                if attempt < 18:
                    cx_f = round(hx + rng.uniform(-min(0.35, hw * 0.45), min(0.35, hw * 0.45)), 3)
                    cy_f = round(hy + rng.uniform(-min(0.35, hd * 0.45), min(0.35, hd * 0.45)), 3)
                    yaw_f = round(rng.uniform(-1.0, 1.0), 5) if attempt < 10 else rng.choice(cc_aligned_yaws)
                elif attempt < 28:
                    cx_f = round(hx + rng.uniform(-min(0.18, hw * 0.25), min(0.18, hw * 0.25)), 3)
                    cy_f = round(hy + rng.uniform(-min(0.18, hd * 0.25), min(0.18, hd * 0.25)), 3)
                    yaw_f = cc_aligned_yaws[attempt % len(cc_aligned_yaws)]
                else:
                    ax_c, ay_c = (hx, hy) if attempt % 2 == 0 else (float(safe_c[0]), float(safe_c[1]))
                    cx_f, cy_f = round(ax_c, 3), round(ay_c, 3)
                    yaw_f = cc_aligned_yaws[attempt % len(cc_aligned_yaws)]
                tilt_f = [round(rng.uniform(-25, 25), 1), round(rng.uniform(-20, 20), 1)]
                if _cc_debris_fits(cx_f, cy_f, z_fix, yaw_f, sz_f, tilt_f):
                    placed_fx = (cx_f, cy_f, yaw_f, sz_f, tilt_f)
                    break
            if placed_fx is not None:
                break
        if placed_fx is None:
            continue
        fx_c, fy_c, yaw_f, sz_f, tilt_f = placed_fx
        prov = {
            "source_world_id": ctx.intact_spec.meta.world_id,
            "source_structure": f"Room_{room.room_id}/CeilingFixture",
            "event_id": ev.event_id,
            "mechanism": "ceiling_collapse_debris",
        }
        ctx.out.props.append(
            PropSpec(
                prop_id=fid,
                room_id=room.room_id,
                category=cat,
                placement="explicit",
                pose_xyz_yaw=(
                    fx_c,
                    fy_c,
                    z_fix,
                    yaw_f,
                ),
                physics_mode="dynamic_pushable",
                mass_kg=mass,
                attributes={
                    "procedural": True,
                    "material_hint": mat,
                    "size_xyz": list(sz_f),
                    "allow_overlap": True,
                    "tilt_deg": tilt_f,
                    "bake_impulse_Ns": [round(sdx * 1.2, 3), round(sdy * 1.2, 3), -2.5],
                    "provenance": prov,
                },
            )
        )
        ctx.baked_body_ids.add(fid)
        ctx.provenance_ledger[fid] = prov
        spawned_cc_props += 1
    if spawned_cc_props == 0:
        # Roll back ceiling hole if no debris could fit cleanly without wall penetration
        room.attributes["ceiling_cutouts"] = [
            c for c in room.attributes.get("ceiling_cutouts", []) if c.get("event_id") != ev.event_id
        ]
        dmg.pop("ceiling_hole", None)
        room.attributes["damage"] = dmg
        ctx.structural_changes[:] = [
            sc for sc in ctx.structural_changes if not (sc.get("event_id") == ev.event_id and sc.get("kind") == "ceiling_hole")
        ]
        ctx.structural_changes.append(
            {"event_id": ev.event_id, "room_id": room.room_id, "kind": "ceiling_hole", "skipped": True, "reason": "insufficient_interior_area"}
        )


def _op_wall_breach(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """D3: Wall breach on verified solid wall (orthogonal or oblique), exact USD-volume rubble & coupling."""
    rcx, rcy, _ = _room_center_xyz(room)
    room_poly = outline(room)
    gz0 = round(room.elevation_z + 0.15, 3)
    gz1 = round(min(room.elevation_z + room.ceiling_height - 0.35, room.elevation_z + 2.05), 3)
    picked = _pick_wall_for_breach(room, ctx.out.structure, gz0, gz1)
    if picked is None:
        return
    p0_gap = picked["p0"]
    p1_gap = picked["p1"]
    in_nx, in_ny = picked["inward_xy"]
    neighbor_room_id = picked["neighbor_room_id"]
    actual_solid_area_m2 = float(picked["solid_area_m2"])
    wk = picked["axis_k"]
    wf = picked["axis_fixed"]
    if wk is not None and wf is not None:
        a_lo, a_hi = sorted((p0_gap[wk], p1_gap[wk]))
        wall_gap: Any = [wk, wf, round(a_lo, 3), round(a_hi, 3), gz0, gz1]
    else:
        wall_gap = {
            "p0": [round(p0_gap[0], 4), round(p0_gap[1], 4)],
            "p1": [round(p1_gap[0], 4), round(p1_gap[1], 4)],
            "z0": gz0,
            "z1": gz1,
        }
    dmg = dict(room.attributes.get("damage", {}))
    gaps = list(dmg.get("wall_gaps", []))
    gaps.append(wall_gap)
    dmg["wall_gaps"] = gaps
    room.attributes["damage"] = dmg

    # Wire real horizontal airflow/smoke/flood coupling per distinct breach event (D06 & F05)!
    gap_len = max(0.25, math.hypot(p1_gap[0] - p0_gap[0], p1_gap[1] - p0_gap[1]))
    if neighbor_room_id is not None and actual_solid_area_m2 > 0.05:
        couplings = list(room.attributes.get("breach_couplings", []))
        p0_r = [round(p0_gap[0], 4), round(p0_gap[1], 4)]
        p1_r = [round(p1_gap[0], 4), round(p1_gap[1], 4)]
        seg_key = tuple(sorted((tuple(p0_r), tuple(p1_r))))
        same_seg = any(
            c.get("to_room") == neighbor_room_id
            and c.get("kind") == "wall_breach"
            and c.get("p0")
            and c.get("p1")
            and tuple(sorted((tuple(c["p0"]), tuple(c["p1"])))) == seg_key
            for c in couplings
        )
        if not same_seg:
            couplings.append(
                {
                    "breach_id": f"wall_breach_{ev.event_id}",
                    "to_room": neighbor_room_id,
                    "kind": "wall_breach",
                    "event_id": ev.event_id,
                    "p0": p0_r,
                    "p1": p1_r,
                    "width_m": round(gap_len, 4),
                    "sill_z": gz0,
                    "top_z": gz1,
                    "area_m2": round(actual_solid_area_m2, 4),
                    "area_scale": round(max(0.35, actual_solid_area_m2 / 2.2), 3),
                }
            )
            room.attributes["breach_couplings"] = couplings

    # Exact volume removed from USD architecture (`actual_solid_area_m2 * WALL_THICKNESS`)
    removed_vol_m3 = actual_solid_area_m2 * WALL_THICKNESS
    deb_cat, deb_mat = _wall_material_debris(room.wall_material)

    # Preload existing props in this room as 3D OBBs so rubble never spawns intersecting furniture or walls (D05)
    from sillage.specs.structure import point_min_distance_to_boundary

    rm_edges = edges(room_poly)
    wall_clear = WALL_THICKNESS * 0.5 + 0.015
    occupied_obbs: list[Any] = []
    for existing_p in ctx.out.props:
        if existing_p.room_id != room.room_id or existing_p.pose_xyz_yaw is None:
            continue
        if existing_p.attributes.get("visual_only"):
            continue
        epx_o, epy_o, epz_o, eyaw_o = [float(v) for v in existing_p.pose_xyz_yaw]
        esz = existing_p.attributes.get("size_xyz")
        if esz and len(esz) == 3:
            occupied_obbs.append(
                _obb3_from_prop_pose(
                    epx_o,
                    epy_o,
                    epz_o,
                    eyaw_o,
                    (float(esz[0]), float(esz[1]), float(esz[2])),
                    existing_p.attributes.get("tilt_deg"),
                    exact_center_z=bool(existing_p.attributes.get("exact_center_z")),
                )
            )
        else:
            occupied_obbs.append(
                _obb3_from_prop_pose(epx_o, epy_o, epz_o, eyaw_o, (0.65, 0.65, 0.85))
            )

    target_vol = removed_vol_m3 * 0.72
    acc_vol = 0.0
    unplaced_vol = 0.0
    idx_b = 0
    while acc_vol < target_vol and idx_b < 14:
        base_bsx = round(rng.uniform(0.22, 0.44), 3)
        base_bsy = round(rng.uniform(0.18, 0.36), 3)
        base_bsz = round(rng.uniform(0.14, 0.30), 3)
        chosen_pose = None
        for shrink in (1.0, 0.72):
            bsx = round(base_bsx * shrink, 3)
            bsy = round(base_bsy * shrink, 3)
            bsz = round(base_bsz * shrink, 3)
            for attempt in range(48):
                yaw_c = round(rng.uniform(-1.5, 1.5), 4)
                tilt_c = [round(rng.uniform(-18, 18), 1), round(rng.uniform(-18, 18), 1)]
                if attempt < 36:
                    frac = rng.uniform(0.10 / gap_len, max(0.15 / gap_len, 1.0 - 0.10 / gap_len))
                    in_off = rng.uniform(0.28, 1.45)
                    cand_x = p0_gap[0] + frac * (p1_gap[0] - p0_gap[0]) + in_nx * in_off
                    cand_y = p0_gap[1] + frac * (p1_gap[1] - p0_gap[1]) + in_ny * in_off
                else:
                    # Fallback near deepest room interior if breach vicinity is tight
                    cand_x = rcx + rng.uniform(-0.85, 0.85)
                    cand_y = rcy + rng.uniform(-0.85, 0.85)
                if attempt < 24:
                    tier = 0
                elif attempt < 36:
                    tier = 1
                elif attempt < 44:
                    tier = 2
                else:
                    tier = 3
                cand_z = room.elevation_z + 0.08 + tier * 0.38
                obb_c = _obb3_from_prop_pose(cand_x, cand_y, cand_z, yaw_c, (bsx, bsy, bsz), tilt_c)
                corners_c = _obb3_corners(obb_c)
                # Every rotated 3D corner MUST stay strictly inside room polygon & clear of walls/floor/ceiling (D05)
                if any(
                    c[2] < room.elevation_z + 0.002
                    or c[2] > room.elevation_z + room.ceiling_height - 0.05
                    or not contains(room_poly, c[0], c[1])
                    or point_min_distance_to_boundary(c[0], c[1], rm_edges) < wall_clear
                    for c in corners_c
                ):
                    continue
                if any(_obb3_penetration_sat(obb_c, o_other, margin=0.004) > 0.0 for o_other in occupied_obbs):
                    continue
                chosen_pose = (cand_x, cand_y, cand_z, yaw_c, tilt_c, bsx, bsy, bsz, obb_c)
                break
            if chosen_pose is not None:
                break

        if chosen_pose is None:
            unplaced_vol += base_bsx * base_bsy * base_bsz
            idx_b += 1
            continue

        bx, by, bz, yaw_b, tilt_b, bsx, bsy, bsz, obb_b = chosen_pose
        occupied_obbs.append(obb_b)
        acc_vol += bsx * bsy * bsz
        bid = ctx.unique_id(f"wall_rubble_{ev.event_id}_{idx_b}")
        mass = round(max(1.5, bsx * bsy * bsz * 1650.0 * 0.35), 2)
        imp_mag = mass * rng.uniform(1.0, 2.4)
        prov = {
            "source_world_id": ctx.intact_spec.meta.world_id,
            "source_structure": f"Room_{room.room_id}/Wall",
            "source_material": room.wall_material,
            "event_id": ev.event_id,
            "mechanism": "wall_breach_debris",
        }
        ctx.out.props.append(
            PropSpec(
                prop_id=bid,
                room_id=room.room_id,
                category=deb_cat,
                placement="explicit",
                pose_xyz_yaw=(round(bx, 3), round(by, 3), round(bz, 3), yaw_b),
                physics_mode="dynamic_pushable",
                mass_kg=mass,
                attributes={
                    "procedural": True,
                    "material_hint": deb_mat,
                    "size_xyz": [bsx, bsy, bsz],
                    "allow_overlap": True,
                    "tilt_deg": tilt_b,
                    "bake_impulse_Ns": [
                        round(imp_mag * in_nx, 3),
                        round(imp_mag * in_ny, 3),
                        -1.2,
                    ],
                    "provenance": prov,
                },
            )
        )
        ctx.baked_body_ids.add(bid)
        ctx.provenance_ledger[bid] = prov
        idx_b += 1

    ctx.structural_changes.append(
        {
            "event_id": ev.event_id,
            "room_id": room.room_id,
            "neighbor_room_id": neighbor_room_id,
            "kind": "wall_breach",
            "wall_gap": wall_gap,
            "removed_area_m2": round(actual_solid_area_m2, 4),
            "wall_thickness_m": WALL_THICKNESS,
            "removed_volume_m3": round(removed_vol_m3, 4),
            "placed_rubble_volume_m3": round(acc_vol, 4),
            "unplaced_volume_m3": round(unplaced_vol, 4),
            "source_wall_material": room.wall_material,
        }
    )

    win_op = next(
        (o for o in ctx.out.structure.openings if "exterior" in o.connects and room.room_id in o.connects),
        None,
    )
    if win_op is not None:
        wx, wy = win_op.center_xy
        vin_x, vin_y = rcx - wx, rcy - wy
        vd = max(math.hypot(vin_x, vin_y), 1e-4)
        vin_x, vin_y = vin_x / vd, vin_y / vd
        for gi in range(6):
            gid = ctx.unique_id(f"glass_shard_{ev.event_id}_{gi}")
            gx, gy = _clamp_in_room(
                room,
                wx + vin_x * rng.uniform(0.35, 1.35) + rng.uniform(-0.55, 0.55),
                wy + vin_y * rng.uniform(0.35, 1.35) + rng.uniform(-0.55, 0.55),
                pad=0.18,
            )
            prov = {
                "source_world_id": ctx.intact_spec.meta.world_id,
                "source_structure": f"Window_{win_op.opening_id}",
                "event_id": ev.event_id,
                "mechanism": "window_shatter",
            }
            ctx.out.props.append(
                PropSpec(
                    prop_id=gid,
                    room_id=room.room_id,
                    category="glass_shard",
                    placement="explicit",
                    pose_xyz_yaw=(round(gx, 3), round(gy, 3), round(room.elevation_z + 0.06, 3), rng.uniform(-3.1, 3.1)),
                    physics_mode="dynamic_pushable",
                    mass_kg=0.35,
                    attributes={
                        "procedural": True,
                        "material_hint": "glass",
                        "size_xyz": [round(rng.uniform(0.10, 0.22), 3), round(rng.uniform(0.08, 0.16), 3), 0.014],
                        "allow_overlap": True,
                        "bake_impulse_Ns": [round(vin_x * 0.4, 3), round(vin_y * 0.4, 3), -0.3],
                        "provenance": prov,
                    },
                )
            )
            ctx.baked_body_ids.add(gid)
            ctx.provenance_ledger[gid] = prov


def _op_slanted_slab(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """D4: Slanted concrete slab resting on a fulcrum creating a 3D crawlable void."""
    rcx, rcy, _ = _room_center_xyz(room)
    sdx, sdy = shock_dir
    sx, sy = _clamp_in_room(room, rcx + sdx * 0.35, rcy + sdy * 0.35, pad=1.05)
    fulcrum_id = ctx.unique_id(f"slab_fulcrum_{ev.event_id}")
    slab_id = ctx.unique_id(f"slanted_slab_{ev.event_id}")
    prov_f = {
        "source_world_id": ctx.intact_spec.meta.world_id,
        "source_structure": f"Room_{room.room_id}/Beam",
        "event_id": ev.event_id,
        "mechanism": "slanted_slab_collapse",
    }
    ctx.out.props.append(
        PropSpec(
            prop_id=fulcrum_id,
            room_id=room.room_id,
            category="rubble",
            placement="explicit",
            pose_xyz_yaw=(round(sx - 0.78, 3), round(sy, 3), room.elevation_z, 0.04),
            physics_mode="static",
            attributes={
                "procedural": True,
                "material_hint": "concrete_rubble",
                "size_xyz": [0.46, 0.95, 0.76],
                "allow_overlap": True,
                "provenance": prov_f,
            },
        )
    )
    ctx.out.props.append(
        PropSpec(
            prop_id=slab_id,
            room_id=room.room_id,
            category="slab_debris",
            placement="explicit",
            pose_xyz_yaw=(round(sx + 0.05, 3), round(sy, 3), round(room.elevation_z + 0.42, 3), 0.02),
            physics_mode="dynamic_pushable",
            mass_kg=75.0,
            attributes={
                "procedural": True,
                "material_hint": "concrete_rubble",
                "size_xyz": [1.95, 1.05, 0.12],
                "allow_overlap": True,
                "tilt_deg": [0.0, 25.0],
                "freeze_after_bake": True,
                "bake_impulse_Ns": [0.0, 0.0, -4.0],
                "provenance": prov_f,
            },
        )
    )
    ctx.baked_body_ids.add(slab_id)
    ctx.provenance_ledger[fulcrum_id] = prov_f
    ctx.provenance_ledger[slab_id] = prov_f


def _op_secondary_hazards(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """D5: Topology-coupled smoke BFS + lighting flicker + doorway water leak."""
    rcx, rcy, rz = _room_center_xyz(room)
    (x0, y0), (x1, y1) = room.bounds_xy
    primary_zone = SmokeDustZoneSpec(
        zone_id=f"causal_smoke_{ev.event_id}_{room.room_id}",
        center_xyz=(round(rcx, 3), round(rcy, 3), round(rz + 1.1, 3)),
        scale_xyz=(round(min(4.8, (x1 - x0) * 0.8), 3), round(min(4.8, (y1 - y0) * 0.8), 3), 2.2),
        density=round(0.45 + 0.25 * ev.intensity, 3),
        depth_beta=0.40,
    )
    ctx.out.disturbances.smoke_dust.append(primary_zone)
    ctx.secondary_hazards.append(
        {"event_id": ev.event_id, "kind": "smoke_origin", "room_id": room.room_id, "zone_id": primary_zone.zone_id, "density": primary_zone.density}
    )
    if room.room_id not in ctx.out.disturbances.lighting.flicker_rooms:
        ctx.out.disturbances.lighting.flicker_rooms.append(room.room_id)
    for nb_id, op in ctx.open_adj.get(room.room_id, [])[:2]:
        nb = ctx.rooms_by_id[nb_id]
        ox, oy = op.center_xy
        spread_zone = SmokeDustZoneSpec(
            zone_id=f"causal_smoke_spread_{ev.event_id}_{nb_id}",
            center_xyz=(round(ox, 3), round(oy, 3), round(nb.elevation_z + 1.0, 3)),
            scale_xyz=(3.0, 3.0, 2.0),
            density=round(primary_zone.density * 0.55, 3),
            depth_beta=0.25,
        )
        ctx.out.disturbances.smoke_dust.append(spread_zone)
        if nb_id not in ctx.out.disturbances.lighting.flicker_rooms:
            ctx.out.disturbances.lighting.flicker_rooms.append(nb_id)
        ctx.secondary_hazards.append(
            {
                "event_id": ev.event_id,
                "kind": "smoke_doorway_propagation",
                "from_room": room.room_id,
                "to_room": nb_id,
                "via_opening": op.opening_id,
                "density": spread_zone.density,
            }
        )
        wet_ev = PhysicsForceSpec(
            event_id=f"causal_leak_{ev.event_id}_{op.opening_id}",
            kind="friction_patch",
            bounds_xy=((round(ox - 1.2, 3), round(oy - 1.2, 3)), (round(ox + 1.2, 3), round(oy + 1.2, 3))),
            floor_index=nb.floor_index,
            room_id=nb.room_id,
            friction_static=0.22,
            friction_dynamic=0.18,
        )
        ctx.out.disturbances.physics_forces.append(wet_ev)
        ctx.secondary_hazards.append(
            {
                "event_id": ev.event_id,
                "kind": "water_leak_slippery_patch",
                "origin_room": room.room_id,
                "via_opening": op.opening_id,
                "friction_static": 0.22,
            }
        )


def _op_secondary_drop(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """D6: Metastable suspended debris triggered during subsequent rollout."""
    rcx, rcy, _ = _room_center_xyz(room)
    sdx, sdy = shock_dir
    dx, dy = _clamp_in_room(room, rcx, rcy, pad=0.75)
    z_hang = round(room.elevation_z + room.ceiling_height - 0.42, 3)
    for di in range(2):
        drop_id = ctx.unique_id(f"metastable_drop_{ev.event_id}_{di}")
        px_d = round(dx + (di - 0.5) * 0.55, 3)
        py_d = round(dy + (0.25 if di == 0 else -0.25), 3)
        prov_d = {
            "source_world_id": ctx.intact_spec.meta.world_id,
            "source_structure": f"Room_{room.room_id}/CeilingEdge",
            "event_id": ev.event_id,
            "mechanism": "secondary_drop_metastable",
        }
        drop_meta = {
            "prop_id": drop_id,
            "room_id": room.room_id,
            "trigger_time_s": round(1.8 + di * 0.9, 2),
            "trigger_radius_m": 1.8,
            "initial_xyz": [px_d, py_d, z_hang],
            "release_impulse_Ns": [round(sdx * 0.8, 3), round(sdy * 0.8, 3), -1.5],
        }
        ctx.out.props.append(
            PropSpec(
                prop_id=drop_id,
                room_id=room.room_id,
                category="ceiling_tile",
                placement="explicit",
                pose_xyz_yaw=(px_d, py_d, z_hang, 0.15 * di),
                physics_mode="dynamic_pushable",
                mass_kg=3.0,
                attributes={
                    "procedural": True,
                    "material_hint": "concrete_rubble",
                    "size_xyz": [0.62, 0.48, 0.06],
                    "allow_overlap": True,
                    "suspended": True,
                    "kinematic": True,
                    "secondary_drop": drop_meta,
                    "provenance": prov_d,
                },
            )
        )
        ctx.metastable_drops.append(drop_meta)
        ctx.provenance_ledger[drop_id] = prov_d


def _op_floor_slab_breach(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """D7: Cross-floor natural in-place slab punch-through collapse (exact polygon intersection, D01)."""
    from sillage.specs.structure import (
        polygon_boolean_trapezoids,
        polygon_intersection_area,
        polygon_safe_interior_point,
    )

    upper_rm: RoomSpec | None = None
    lower_rm: RoomSpec | None = None
    room_poly = outline(room)
    if room.floor_index >= 1:
        upper_rm = room
        for allow_stair in (False, True):
            cands = sorted(
                [
                    c
                    for c in ctx.out.structure.rooms
                    if c.floor_index == upper_rm.floor_index - 1 and (allow_stair or c.room_type != "stairwell")
                ],
                key=lambda c: c.room_id,
            )
            best_ov = 0.0
            for cand in cands:
                ov = polygon_intersection_area(room_poly, outline(cand))
                if ov > best_ov + 1e-6:
                    best_ov = ov
                    lower_rm = cand
            if lower_rm is not None:
                break
    else:
        lower_rm = room
        for allow_stair in (False, True):
            cands = sorted(
                [
                    c
                    for c in ctx.out.structure.rooms
                    if c.floor_index == lower_rm.floor_index + 1 and (allow_stair or c.room_type != "stairwell")
                ],
                key=lambda c: c.room_id,
            )
            best_ov = 0.0
            for cand in cands:
                ov = polygon_intersection_area(room_poly, outline(cand))
                if ov > best_ov + 1e-6:
                    best_ov = ov
                    upper_rm = cand
            if upper_rm is not None:
                break

    if upper_rm is None or lower_rm is None:
        return
    u_poly = outline(upper_rm)
    l_poly = outline(lower_rm)
    ov_traps = polygon_boolean_trapezoids([u_poly, l_poly], require_all_include=True)
    if not ov_traps:
        return

    ov_x0 = min(t[0] for t in ov_traps)
    ov_x1 = max(t[1] for t in ov_traps)
    ov_y0 = min(min(t[2], t[3]) for t in ov_traps)
    ov_y1 = max(max(t[4], t[5]) for t in ov_traps)
    if ov_x1 - ov_x0 < 1.0 or ov_y1 - ov_y0 < 1.0:
        return

    ix0, iy0 = ov_x0 + 0.55, ov_y0 + 0.55
    ix1, iy1 = ov_x1 - 0.55, ov_y1 - 0.55
    base_hw = min(2.4, max(1.0, (ix1 - ix0) * 0.62 if ix1 > ix0 else (ov_x1 - ov_x0) * 0.45))
    base_hd = min(2.2, max(1.0, (iy1 - iy0) * 0.62 if iy1 > iy0 else (ov_y1 - ov_y0) * 0.45))

    def _hole_fits_both(cx_h: float, cy_h: float, w_h: float, d_h: float) -> bool:
        hx0, hy0, hx1, hy1 = cx_h - w_h * 0.5, cy_h - d_h * 0.5, cx_h + w_h * 0.5, cy_h + d_h * 0.5
        return _rect_strictly_inside_poly(u_poly, hx0, hy0, hx1, hy1, wall_margin=0.10) and _rect_strictly_inside_poly(
            l_poly, hx0, hy0, hx1, hy1, wall_margin=0.10
        )

    # Candidate centers inside `u_poly ∩ l_poly`: best overlap trapezoid centers + upper props
    seed_centers: list[tuple[float, float]] = []
    # Add largest trapezoid centers sorted by area
    for xl, xr, yl0, yr0, yl1, yr1 in sorted(
        ov_traps, key=lambda t: 0.5 * ((t[4] - t[2]) + (t[5] - t[3])) * (t[1] - t[0]), reverse=True
    )[:6]:
        seed_centers.append((0.5 * (xl + xr), 0.25 * (yl0 + yr0 + yl1 + yr1)))
    if is_axis_aligned(u_poly) and is_axis_aligned(l_poly) and ix1 - ix0 >= 1.2 and iy1 - iy0 >= 1.2:
        seed_centers.insert(0, (0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1)))
    else:
        sp_u = polygon_safe_interior_point(u_poly)
        if sp_u is not None and contains(l_poly, sp_u[0], sp_u[1]):
            seed_centers.insert(0, sp_u)

    upper_cands = [
        p
        for p in ctx.out.props
        if p.room_id == upper_rm.room_id
        and p.pose_xyz_yaw is not None
        and not p.attributes.get("locked")
        and not p.attributes.get("visual_only")
    ]
    probe_centers = list(seed_centers)
    if ev.select_loaded_slab_zone and upper_cands:
        for p in upper_cands:
            px_p, py_p = float(p.pose_xyz_yaw[0]), float(p.pose_xyz_yaw[1])
            if contains(u_poly, px_p, py_p) and contains(l_poly, px_p, py_p):
                probe_centers.append((px_p, py_p))

    chosen_hole: tuple[float, float, float, float] | None = None
    for scale in (1.0, 0.85, 0.70, 0.55, 0.42):
        hw = base_hw * scale
        hd = base_hd * scale
        if hw < 0.75 or hd < 0.75:
            continue
        best_c: tuple[float, float] | None = None
        best_score = -1.0
        for cand_x, cand_y in probe_centers:
            if not _hole_fits_both(cand_x, cand_y, hw, hd):
                continue
            hx0, hx1 = cand_x - hw * 0.5, cand_x + hw * 0.5
            hy0, hy1 = cand_y - hd * 0.5, cand_y + hd * 0.5
            score = 0.0
            for p in upper_cands:
                if hx0 - 0.20 <= p.pose_xyz_yaw[0] <= hx1 + 0.20 and hy0 - 0.20 <= p.pose_xyz_yaw[1] <= hy1 + 0.20:
                    is_l2_mod = bool(
                        p.attributes.get("l2_moved_by")
                        or p.attributes.get("l2_moved_with_parent")
                        or p.attributes.get("l2_placed_by")
                    )
                    score += 3.0 if is_l2_mod else 1.0
            if score > best_score:
                best_score = score
                best_c = (cand_x, cand_y)
        if best_c is not None:
            chosen_hole = (best_c[0], best_c[1], hw, hd)
            break

    if chosen_hole is None:
        return
    hcx, hcy, hw, hd = chosen_hole
    hole_xy = (
        (round(hcx - hw * 0.5, 3), round(hcy - hd * 0.5, 3)),
        (round(hcx + hw * 0.5, 3), round(hcy + hd * 0.5, 3)),
    )
    upper_rm.attributes.setdefault("floor_cutouts", []).append(
        {"bounds_xy": [list(hole_xy[0]), list(hole_xy[1])], "kind": "breach_hole", "fracture_style": ev.fracture_style}
    )
    lower_rm.attributes.setdefault("ceiling_cutouts", []).append(
        {"bounds_xy": [list(hole_xy[0]), list(hole_xy[1])], "kind": "breach_hole", "fracture_style": ev.fracture_style}
    )
    if ev.fracture_style == "voronoi":
        u_dmg = dict(upper_rm.attributes.get("damage", {}))
        u_dmg["fracture_style"] = "voronoi"
        upper_rm.attributes["damage"] = u_dmg

    selected_upper_ids: set[str] = set()
    selected_upper: list[PropSpec] = []
    for p in upper_cands:
        px, py, _, _ = p.pose_xyz_yaw
        sx, sy, _ = _prop_size(p)
        overlaps_hole = (
            (px + sx * 0.45 >= hole_xy[0][0])
            and (px - sx * 0.45 <= hole_xy[1][0])
            and (py + sy * 0.45 >= hole_xy[0][1])
            and (py - sy * 0.45 <= hole_xy[1][1])
        )
        if overlaps_hole:
            if p.prop_id not in selected_upper_ids:
                selected_upper_ids.add(p.prop_id)
                selected_upper.append(p)
            for desc_id in _all_descendants(p.prop_id, ctx.support_children):
                if desc_id not in selected_upper_ids and desc_id in ctx.props_by_id:
                    selected_upper_ids.add(desc_id)
                    selected_upper.append(ctx.props_by_id[desc_id])

    relocated_count = 0
    if not ev.natural_in_place and len(selected_upper) < 4:
        upper_cands.sort(key=lambda p: math.hypot(p.pose_xyz_yaw[0] - hcx, p.pose_xyz_yaw[1] - hcy))
        for p in upper_cands:
            if len(selected_upper) >= 4:
                break
            if p.prop_id not in selected_upper_ids:
                selected_upper_ids.add(p.prop_id)
                selected_upper.append(p)

    for idx_p, prop in enumerate(selected_upper):
        px, py, pz, pyaw = prop.pose_xyz_yaw
        p_rng = entity_rng(ev.seed, "d7_prop", f"{ev.event_id}:{prop.prop_id}")
        if not ev.natural_in_place and idx_p < 4 and not (
            hole_xy[0][0] + 0.15 <= px <= hole_xy[1][0] - 0.15
            and hole_xy[0][1] + 0.15 <= py <= hole_xy[1][1] - 0.15
        ):
            off_x = (idx_p % 2 - 0.5) * min(0.75, hw * 0.36)
            off_y = (idx_p // 2 - 0.5) * min(0.65, hd * 0.36)
            px = round(hcx + off_x, 3)
            py = round(hcy + off_y, 3)
            prop.pose_xyz_yaw = (px, py, round(upper_rm.elevation_z + 0.08 + idx_p * 0.06, 3), pyaw)
            relocated_count += 1
        size = _prop_size(prop)
        prof = resolve_asset_profile(prop.category, size, prop.attributes)
        mass = prop.mass_kg or min(28.0, max(1.2, prof.mass_kg * 0.55))
        was_supported = bool(prop.parent_prop_id or prop.attributes.get("supported_by"))
        former_parent = prop.parent_prop_id or prop.attributes.get("supported_by")
        prop.physics_mode = "dynamic_pushable"
        prop.mass_kg = round(mass, 2)
        prop.parent_prop_id = None
        prop.attributes.pop("supported_by", None)
        prop.attributes["allow_overlap"] = True
        prop.attributes["freeze_after_bake"] = not (was_supported and mass <= 3.5)
        prop.attributes["bake_batch"] = 2 if (ev.batched_release and was_supported) else (1 if ev.batched_release else 0)
        prop.attributes["bake_impulse_Ns"] = [
            round(p_rng.uniform(-1.2, 1.2), 3),
            round(p_rng.uniform(-1.2, 1.2), 3),
            round(-mass * 1.4, 3),
        ]
        prop.attributes["provenance"] = {
            "source_world_id": ctx.intact_spec.meta.world_id,
            "source_prop_id": prop.prop_id,
            "origin_room_id": upper_rm.room_id,
            "origin_floor": upper_rm.floor_index,
            "former_supported_by": former_parent,
            "event_id": ev.event_id,
            "mechanism": "cross_floor_slab_collapse",
            "natural_in_place": ev.natural_in_place,
        }
        ctx.baked_body_ids.add(prop.prop_id)
        ctx.provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

    for prop in ctx.out.props:
        if (
            prop.room_id == lower_rm.room_id
            and prop.physics_mode == "dynamic_pushable"
            and prop.pose_xyz_yaw is not None
        ):
            px, py, _, _ = prop.pose_xyz_yaw
            if hole_xy[0][0] - 1.0 <= px <= hole_xy[1][0] + 1.0 and hole_xy[0][1] - 1.0 <= py <= hole_xy[1][1] + 1.0:
                prop.attributes["allow_overlap"] = True
                prop.attributes["freeze_after_bake"] = True
                prop.attributes["bake_batch"] = 0
                prop.attributes["provenance"] = {
                    "source_world_id": ctx.intact_spec.meta.world_id,
                    "source_prop_id": prop.prop_id,
                    "origin_room_id": lower_rm.room_id,
                    "origin_floor": lower_rm.floor_index,
                    "event_id": ev.event_id,
                    "mechanism": "displaced_by_falling_floor_debris",
                }
                ctx.baked_body_ids.add(prop.prop_id)
                ctx.provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

    gross_slab_vol = round(hw * hd * 0.16, 4)
    n_chunks = max(6, min(14, int(round(gross_slab_vol / 0.055))))
    large_vol = 0.0
    fine_vol = 0.0
    voronoi_chunks = None
    if ev.fracture_style == "voronoi":
        from sillage.worldgen.damage.fracture_mesh import generate_voronoi_slab_chunks

        voronoi_chunks = generate_voronoi_slab_chunks(
            hole_xy,
            num_chunks=n_chunks,
            thickness_m=0.14,
            shrink=0.90,
            seed=ev.seed + 313,
        )
        n_chunks = len(voronoi_chunks)

    for ci in range(n_chunks):
        cid = ctx.unique_id(f"d7_slab_chunk_{ev.event_id}_{ci}")
        c_rng = entity_rng(ev.seed, "d7_slab_chunk", f"{ev.event_id}:{ci}")
        is_large = ci < 4 if voronoi_chunks is not None else ci < 3
        col_i = ci % 3
        row_i = ci // 3
        if voronoi_chunks is not None:
            vc = voronoi_chunks[ci]
            cx_c, cy_c = vc["center_xy"]
            csx, csy, csz = vc["size_xyz"]
            chunk_vol = vc["volume_m3"]
            chunk_mass = vc["mass_kg"]
            vpoly = vc["local_poly_xy"]
            cz_c = round(upper_rm.elevation_z - 0.10 - ci * 0.10, 3)
        else:
            grid_x = (col_i - 1) * (hw * 0.24)
            grid_y = ((row_i % 2) - 0.5) * (hd * 0.30)
            cx_c = round(hcx + grid_x + c_rng.uniform(-0.08, 0.08), 3)
            cy_c = round(hcy + grid_y + c_rng.uniform(-0.08, 0.08), 3)
            cz_c = round(upper_rm.elevation_z - 0.22 - (row_i * 0.24) - (0.04 * col_i), 3)
            csx = round(c_rng.uniform(0.45, 0.68) if is_large else c_rng.uniform(0.18, 0.34), 3)
            csy = round(c_rng.uniform(0.38, 0.58) if is_large else c_rng.uniform(0.16, 0.30), 3)
            csz = round(c_rng.uniform(0.12, 0.16) if is_large else c_rng.uniform(0.08, 0.13), 3)
            chunk_vol = csx * csy * csz
            chunk_mass = round(16.0 if is_large else 3.5, 2)
            vpoly = None
        if is_large:
            large_vol += chunk_vol
        else:
            fine_vol += chunk_vol
        prov_c = {
            "source_world_id": ctx.intact_spec.meta.world_id,
            "source_structure": f"Room_{upper_rm.room_id}/FloorSlab",
            "origin_room_id": upper_rm.room_id,
            "origin_floor": upper_rm.floor_index,
            "event_id": ev.event_id,
            "mechanism": "floor_slab_breach_debris",
            "material_prior": "concrete",
            "fracture_style": ev.fracture_style,
            "debris_tier": "large_slab" if is_large else "fine_rubble",
            "volume_m3": round(chunk_vol, 4),
        }
        chunk_attrs: dict[str, Any] = {
            "procedural": True,
            "material_hint": "concrete_rubble" if (ci % 3 != 2 or voronoi_chunks is None) else "brick_rubble",
            "size_xyz": [csx, csy, csz],
            "allow_overlap": True,
            "freeze_after_bake": is_large,
            "bake_batch": 0 if is_large else (3 if ev.batched_release else 0),
            "bake_impulse_Ns": [
                round(c_rng.uniform(-1.8, 1.8), 3),
                round(c_rng.uniform(-1.8, 1.8), 3),
                -3.5 if is_large else -2.0,
            ],
            "provenance": prov_c,
        }
        if vpoly is not None:
            chunk_attrs["voronoi_poly_xy"] = [list(pt) for pt in vpoly]
        ctx.out.props.append(
            PropSpec(
                prop_id=cid,
                room_id=lower_rm.room_id,
                category="slab_debris" if is_large else "brick_fragment",
                placement="explicit",
                pose_xyz_yaw=(cx_c, cy_c, cz_c, round(c_rng.uniform(-1.5, 1.5), 3)),
                physics_mode="dynamic_pushable",
                mass_kg=chunk_mass,
                attributes=chunk_attrs,
            )
        )
        ctx.baked_body_ids.add(cid)
        ctx.provenance_ledger[cid] = prov_c

    if ev.fracture_style == "voronoi":
        for ri in range(3):
            rid_rebar = ctx.unique_id(f"d7_rebar_{ev.event_id}_{ri}")
            r_rng = entity_rng(ev.seed, "d7_rebar", f"{ev.event_id}:{ri}")
            rx_r = round(hcx + r_rng.uniform(-hw * 0.42, hw * 0.42), 3)
            ry_r = round(hcy + r_rng.uniform(-hd * 0.42, hd * 0.42), 3)
            prov_r = {
                "source_world_id": ctx.intact_spec.meta.world_id,
                "source_structure": f"Room_{upper_rm.room_id}/FloorSlabRebar",
                "origin_room_id": upper_rm.room_id,
                "origin_floor": upper_rm.floor_index,
                "event_id": ev.event_id,
                "mechanism": "exposed_rebar_debris",
            }
            ctx.out.props.append(
                PropSpec(
                    prop_id=rid_rebar,
                    room_id=lower_rm.room_id,
                    category="rubble",
                    placement="explicit",
                    pose_xyz_yaw=(rx_r, ry_r, round(lower_rm.elevation_z + 0.04 + ri * 0.03, 3), round(r_rng.uniform(-1.5, 1.5), 3)),
                    physics_mode="static",
                    attributes={
                        "procedural": True,
                        "visual_only": True,
                        "material_hint": "rusty_rebar",
                        "size_xyz": [round(r_rng.uniform(0.75, 1.35), 3), 0.028, 0.028],
                        "tilt_deg": [round(r_rng.uniform(-12, 12), 1), round(r_rng.uniform(-15, 15), 1)],
                        "provenance": prov_r,
                    },
                )
            )
            ctx.provenance_ledger[rid_rebar] = prov_r
        for gi in range(4):
            gid_sh = ctx.unique_id(f"d7_glass_{ev.event_id}_{gi}")
            g_rng = entity_rng(ev.seed, "d7_glass", f"{ev.event_id}:{gi}")
            gx_s = round(hcx + g_rng.uniform(-hw * 0.55, hw * 0.55), 3)
            gy_s = round(hcy + g_rng.uniform(-hd * 0.55, hd * 0.55), 3)
            ctx.out.props.append(
                PropSpec(
                    prop_id=gid_sh,
                    room_id=lower_rm.room_id,
                    category="glass_shard",
                    placement="explicit",
                    pose_xyz_yaw=(gx_s, gy_s, round(lower_rm.elevation_z + 0.004, 4), round(g_rng.uniform(-3.1, 3.1), 3)),
                    physics_mode="static",
                    attributes={
                        "procedural": True,
                        "visual_only": True,
                        "material_hint": "glass",
                        "size_xyz": [round(g_rng.uniform(0.14, 0.28), 3), round(g_rng.uniform(0.10, 0.22), 3), 0.008],
                    },
                )
            )

    ctx.structural_changes.append(
        {
            "event_id": ev.event_id,
            "kind": "floor_slab_breach",
            "upper_room_id": upper_rm.room_id,
            "lower_room_id": lower_rm.room_id,
            "origin_floor": upper_rm.floor_index,
            "target_floor": lower_rm.floor_index,
            "hole_bounds_xy": [list(hole_xy[0]), list(hole_xy[1])],
            "natural_in_place": ev.natural_in_place,
            "relocated_props_count": relocated_count,
            "original_props_released": len(selected_upper),
            "spawned_debris_chunks": n_chunks,
            "volume_accounting_m3": {
                "gross_slab_m3": gross_slab_vol,
                "large_chunks_m3": round(large_vol, 4),
                "fine_rubble_m3": round(fine_vol, 4),
                "unmodeled_dust_loss_m3": round(max(0.0, gross_slab_vol - large_vol - fine_vol), 4),
            },
        }
    )

    ctx.out.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id=f"d7_smoke_field_{ev.event_id}",
            channel="smoke_diffusion",
            floor_index=lower_rm.floor_index,
            host_unit_id=lower_rm.room_id,
            bounds_xyz=(
                (lower_rm.bounds_xy[0][0], lower_rm.bounds_xy[0][1], lower_rm.elevation_z),
                (lower_rm.bounds_xy[1][0], lower_rm.bounds_xy[1][1], lower_rm.elevation_z + lower_rm.ceiling_height),
            ),
            params={"source_density": 0.65, "event_id": ev.event_id},
        )
    )
    ctx.out.disturbances.smoke_dust.append(
        SmokeDustZoneSpec(
            zone_id=f"d7_dust_{ev.event_id}_{lower_rm.room_id}",
            center_xyz=(round(hcx, 3), round(hcy, 3), round(lower_rm.elevation_z + 1.1, 3)),
            scale_xyz=(round(hw + 1.4, 3), round(hd + 1.4, 3), 2.2),
            density=0.52,
            depth_beta=0.35,
        )
    )
    ctx.secondary_hazards.append(
        {"event_id": ev.event_id, "kind": "collapse_dust_plume", "room_id": lower_rm.room_id}
    )


def _op_vertical_core_blocked(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """D8: Stairwell blockage, elevator half-open jam, and vertical shaft chimney smoke."""
    stair_f0 = next(
        (r for r in ctx.out.structure.rooms if r.room_type == "stairwell" and r.floor_index == 0),
        room,
    )
    (sx0, sy0), (sx1, _) = stair_f0.bounds_xy
    scx = 0.5 * (sx0 + sx1)
    scy = sy0 + 0.35
    for bi in range(6):
        bid = ctx.unique_id(f"d8_stair_rubble_{ev.event_id}_{bi}")
        bx = round(scx + (bi % 3 - 1) * 0.72, 3)
        by = round(scy + (bi // 3) * 0.55, 3)
        bz = round(stair_f0.elevation_z + 0.35 + bi * 0.16, 3)
        bsx = round(1.15 if bi < 3 else rng.uniform(0.65, 0.95), 3)
        bsy = round(0.75 if bi < 3 else rng.uniform(0.55, 0.85), 3)
        bsz = round(0.52 if bi < 3 else rng.uniform(0.38, 0.58), 3)
        prov_b = {
            "source_world_id": ctx.intact_spec.meta.world_id,
            "source_structure": f"Room_{stair_f0.room_id}/StairwellCore",
            "event_id": ev.event_id,
            "mechanism": "vertical_core_stair_collapse",
            "material_prior": "concrete",
        }
        ctx.out.props.append(
            PropSpec(
                prop_id=bid,
                room_id=stair_f0.room_id,
                category="slab_debris" if bi < 3 else "rubble",
                placement="explicit",
                pose_xyz_yaw=(bx, by, bz, round(rng.uniform(-0.4, 0.4), 3)),
                physics_mode="dynamic_pushable",
                mass_kg=round(48.0 if bi < 3 else 24.0, 2),
                attributes={
                    "procedural": True,
                    "material_hint": "concrete_rubble",
                    "size_xyz": [bsx, bsy, bsz],
                    "allow_overlap": True,
                    "freeze_after_bake": True,
                    "bake_impulse_Ns": [0.0, round(-4.0 * ev.intensity, 3), -8.0],
                    "provenance": prov_b,
                },
            )
        )
        ctx.baked_body_ids.add(bid)
        ctx.provenance_ledger[bid] = prov_b

    for tr in ctx.out.structure.elevation_transitions:
        if tr.from_room == stair_f0.room_id:
            ctx.structural_changes.append(
                {
                    "event_id": ev.event_id,
                    "kind": "stairwell_blocked",
                    "transition_id": tr.transition_id,
                    "room_id": stair_f0.room_id,
                }
            )

    for ev_core in getattr(ctx.out.structure, "elevators", ()):
        ev_core.fault_mode = "jammed_half_open"
        ev_core.fault_floor = 0
        ctx.structural_changes.append(
            {
                "event_id": ev.event_id,
                "kind": "elevator_jammed",
                "elevator_id": ev_core.elevator_id,
                "fault_mode": "jammed_half_open",
                "fault_floor": 0,
            }
        )
        (ex0, ey0), (ex1, _) = ev_core.shaft_bounds_xy
        ecx = 0.5 * (ex0 + ex1)
        for idx_f, fl in enumerate(sorted(ev_core.floor_indices)):
            rid = ev_core.room_ids_by_floor.get(fl)
            rm_f = ctx.rooms_by_id.get(rid) if rid else None
            fz = rm_f.elevation_z if rm_f else fl * 3.2
            dens = round(0.62 * (0.78**idx_f), 3)
            ctx.out.disturbances.smoke_dust.append(
                SmokeDustZoneSpec(
                    zone_id=f"d8_chimney_{ev.event_id}_f{fl}",
                    center_xyz=(round(ecx, 3), round(ey0 - 0.7, 3), round(fz + 1.3, 3)),
                    scale_xyz=(3.2, 2.6, 2.3),
                    density=dens,
                    depth_beta=round(dens * 0.65, 3),
                )
            )
            if rid and rid not in ctx.out.disturbances.lighting.flicker_rooms:
                ctx.out.disturbances.lighting.flicker_rooms.append(rid)
            ctx.secondary_hazards.append(
                {
                    "event_id": ev.event_id,
                    "kind": "shaft_chimney_smoke",
                    "elevator_id": ev_core.elevator_id,
                    "floor_index": fl,
                    "density": dens,
                }
            )


def _op_fallen_beam(
    ctx: DisasterContext,
    ev: DisasterEventSpec,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """Fallen/bridging tilted steel or concrete structural beam with exact OBB clearance underneath."""
    from sillage.specs.structure import polygon_boolean_trapezoids, polygon_safe_interior_point

    poly = outline(room)
    fz = float(room.elevation_z)
    p = ev.params or {}
    beam_w = float(p.get("width_m", 0.28))
    beam_h = float(p.get("height_m", 0.22))
    if not (math.isfinite(beam_w) and math.isfinite(beam_h) and beam_w > 0.0 and beam_h > 0.0):
        raise ValueError(f"fallen_beam {ev.event_id} width_m and height_m must be finite and positive")
    mat_hint = str(p.get("material_hint", "steel_red"))
    is_dynamic = bool(p.get("dynamic", False))

    has_start = "start_xyz" in p and p["start_xyz"] is not None
    has_end = "end_xyz" in p and p["end_xyz"] is not None
    if has_start != has_end:
        raise ValueError(f"fallen_beam {ev.event_id} requires both start_xyz and end_xyz when specifying endpoints")

    room_walls_fb = filter_wall_obbs_for_room(
        wall_segment_obbs(ctx.out.structure, floor_index=room.floor_index),
        room.bounds_xy,
        pad=0.35,
    )

    if has_start and has_end:
        raw_s, raw_e = p["start_xyz"], p["end_xyz"]
        if len(raw_s) != 3 or len(raw_e) != 3:
            raise ValueError(f"fallen_beam {ev.event_id} start_xyz and end_xyz must be 3D vectors")
        s_xyz = (float(raw_s[0]), float(raw_s[1]), float(raw_s[2]))
        e_xyz = (float(raw_e[0]), float(raw_e[1]), float(raw_e[2]))
        if not all(math.isfinite(v) for v in (*s_xyz, *e_xyz)):
            raise ValueError(f"fallen_beam {ev.event_id} endpoints must be finite coordinates")
        raw_span = math.hypot(e_xyz[0] - s_xyz[0], e_xyz[1] - s_xyz[1], e_xyz[2] - s_xyz[2])
        if raw_span <= 1e-4:
            raise ValueError(f"fallen_beam {ev.event_id} start_xyz and end_xyz must be distinct (non-zero length)")
    else:
        from sillage.specs.structure import merged_room_wall_intervals as _fb_walls

        # Auto-pick beam endpoints whose EXACT final tilted 3D OBB stays inside `poly` AND clears every compiled `Wall_*` (D03)
        def _beam_obb_fits(s_cand: tuple[float, float, float], e_cand: tuple[float, float, float]) -> bool:
            dx_b = e_cand[0] - s_cand[0]
            dy_b = e_cand[1] - s_cand[1]
            dz_b = e_cand[2] - s_cand[2]
            hlen_b = math.hypot(dx_b, dy_b)
            slen_b = math.hypot(hlen_b, dz_b)
            if slen_b < 0.7:
                return False
            cx_b = round(0.5 * (s_cand[0] + e_cand[0]), 4)
            cy_b = round(0.5 * (s_cand[1] + e_cand[1]), 4)
            cz_b = round(0.5 * (s_cand[2] + e_cand[2]), 4)
            yaw_b = round(math.atan2(dy_b, dx_b) if hlen_b > 1e-7 else 0.0, 5)
            pitch_b = round(-math.degrees(math.atan2(dz_b, hlen_b)), 3)
            obb_b = obb3_from_box_pose(
                cx_b,
                cy_b,
                cz_b,
                yaw_b,
                (round(slen_b, 4), round(beam_w, 4), round(beam_h, 4)),
                [0.0, pitch_b],
                exact_center_z=True,
            )
            if not _obb_xy_inside_poly(obb_b, poly):
                return False
            return max_wall_penetration_sat(obb_b, room_walls_fb, margin=0.003) <= 0.0

        wall_pts: list[tuple[float, float]] = []
        for (ax, ay), (bx, by) in edges(poly):
            elen = math.hypot(bx - ax, by - ay)
            if elen >= 0.8:
                for frac in (0.25, 0.50, 0.75):
                    wall_pts.append((ax + (bx - ax) * frac, ay + (by - ay) * frac))

        best_pair: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        best_score = -1.0
        base_inset = max(0.28, WALL_THICKNESS * 0.5 + beam_w * 0.65 + beam_h * 0.45)
        for i in range(len(wall_pts)):
            for j in range(i + 1, len(wall_pts)):
                (ax, ay), (bx, by) = wall_pts[i], wall_pts[j]
                d_len = math.hypot(bx - ax, by - ay)
                if not (1.2 <= d_len <= 6.5):
                    continue
                z_hi = fz + rng.uniform(1.05, 1.45)
                z_lo = fz + rng.uniform(0.18, 0.85)
                dx_ab, dy_ab = bx - ax, by - ay
                picked_chord = None
                for extra_in in (0.0, 0.22, 0.45):
                    ins = base_inset + extra_in
                    if d_len <= 2.0 * ins + 0.72:
                        continue
                    s_try = (ax + dx_ab / d_len * ins, ay + dy_ab / d_len * ins, z_hi)
                    e_try = (bx - dx_ab / d_len * ins, by - dy_ab / d_len * ins, z_lo)
                    if _beam_obb_fits(s_try, e_try):
                        picked_chord = (s_try, e_try)
                        break
                if picked_chord is None:
                    continue
                s_try, e_try = picked_chord
                sc = math.hypot(e_try[0] - s_try[0], e_try[1] - s_try[1]) + rng.uniform(0.0, 1.5)
                if sc > best_score:
                    best_score = sc
                    best_pair = (s_try, e_try)

        if best_pair is not None:
            s_xyz, e_xyz = best_pair
        else:
            # Wall-parallel interior chords (cleanly handles narrow L/U/0.9 m corridor arms with >= 3 mm wall gap)
            wall_chords: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
            pad_s = max(0.28, WALL_THICKNESS * 0.5 + beam_h * 0.5 + 0.14)
            min_off_n = WALL_THICKNESS * 0.5 + beam_w * 0.5 + 0.06
            for tx_w, ty_w, nx_w, ny_w, d_l, s0_w, s1_w in _fb_walls(poly):
                wlen = s1_w - s0_w
                if wlen <= 2.0 * pad_s + 0.75:
                    continue
                ox_l, oy_l = d_l * nx_w, d_l * ny_w
                sm = 0.5 * (s0_w + s1_w)
                mx_w, my_w = ox_l + tx_w * sm, oy_l + ty_w * sm
                inx, iny = nx_w, ny_w
                if not contains(poly, mx_w + inx * 0.18, my_w + iny * 0.18):
                    inx, iny = -inx, -iny
                for off_n in (min_off_n, min_off_n + 0.12, 0.45, 0.65):
                    sa_c = s0_w + pad_s
                    sb_c = s1_w - pad_s
                    span_c = min(3.4, sb_c - sa_c)
                    if span_c < 0.75:
                        continue
                    for frac_start in (0.0, 0.5, 1.0):
                        st_s = sa_c + (sb_c - sa_c - span_c) * frac_start
                        en_s = st_s + span_c
                        z_hi = fz + rng.uniform(1.05, 1.40)
                        z_lo = fz + rng.uniform(0.20, 0.75)
                        s_t = (ox_l + tx_w * st_s + inx * off_n, oy_l + ty_w * st_s + iny * off_n, z_hi)
                        e_t = (ox_l + tx_w * en_s + inx * off_n, oy_l + ty_w * en_s + iny * off_n, z_lo)
                        if _beam_obb_fits(s_t, e_t):
                            wall_chords.append((s_t, e_t))
            if wall_chords:
                s_xyz, e_xyz = rng.choice(wall_chords)
            else:
                # Fallback across convex floor trapezoids & deepest interior point
                traps = polygon_boolean_trapezoids([poly])
                pad_xy = max(0.26, WALL_THICKNESS * 0.5 + beam_w * 0.5 + beam_h * 0.35 + 0.06)
                chosen_fb: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
                for xl, xr, yl0, yr0, yl1, yr1 in sorted(
                    traps, key=lambda t: 0.5 * ((t[4] - t[2]) + (t[5] - t[3])) * (t[1] - t[0]), reverse=True
                ):
                    xm = 0.5 * (xl + xr)
                    yb_m = 0.5 * (yl0 + yr0)
                    yt_m = 0.5 * (yl1 + yr1)
                    z_hi = fz + rng.uniform(1.05, 1.40)
                    z_lo = fz + rng.uniform(0.20, 0.75)
                    cands_t = [
                        ((xl + pad_xy, yb_m + 0.5 * (yt_m - yb_m), z_hi), (xr - pad_xy, yb_m + 0.5 * (yt_m - yb_m), z_lo)),
                        ((xm, yb_m + pad_xy, z_hi), (xm, yt_m - pad_xy, z_lo)),
                        ((xl + pad_xy, max(yl0, yr0) + pad_xy, z_hi), (xr - pad_xy, min(yl1, yr1) - pad_xy, z_lo)),
                    ]
                    for s_t, e_t in cands_t:
                        if _beam_obb_fits(s_t, e_t):
                            chosen_fb = (s_t, e_t)
                            break
                    if chosen_fb is not None:
                        break
                if chosen_fb is None:
                    sp_in = polygon_safe_interior_point(poly)
                    if sp_in is not None:
                        yaws_fb = list(dict.fromkeys(math.atan2(w[1], w[0]) for w in _fb_walls(poly))) or [0.0, math.pi * 0.5]
                        for hl in (0.75, 0.55, 0.40):
                            for yw in yaws_fb:
                                s_t = (sp_in[0] - hl * math.cos(yw), sp_in[1] - hl * math.sin(yw), fz + 1.15)
                                e_t = (sp_in[0] + hl * math.cos(yw), sp_in[1] + hl * math.sin(yw), fz + 0.30)
                                if _beam_obb_fits(s_t, e_t):
                                    chosen_fb = (s_t, e_t)
                                    break
                            if chosen_fb is not None:
                                break
                if chosen_fb is None:
                    ctx.structural_changes.append(
                        {"event_id": ev.event_id, "room_id": room.room_id, "kind": "fallen_beam", "skipped": True, "reason": "insufficient_interior_area"}
                    )
                    return
                s_xyz, e_xyz = chosen_fb

    dx = e_xyz[0] - s_xyz[0]
    dy = e_xyz[1] - s_xyz[1]
    dz = e_xyz[2] - s_xyz[2]
    horiz_len = math.hypot(dx, dy)
    span_len = math.hypot(horiz_len, dz)
    if span_len <= 1e-4:
        raise ValueError(f"fallen_beam {ev.event_id} collapsed to zero length")
    cx = round(0.5 * (s_xyz[0] + e_xyz[0]), 4)
    cy = round(0.5 * (s_xyz[1] + e_xyz[1]), 4)
    cz = round(0.5 * (s_xyz[2] + e_xyz[2]), 4)
    yaw_rad = round(math.atan2(dy, dx) if horiz_len > 1e-7 else 0.0, 5)
    # In Z-up right-handed USD, RotateY(+theta) maps (+X) -> (+cos*X, 0, -sin*Z)
    pitch_deg = round(-math.degrees(math.atan2(dz, horiz_len)), 3)
    final_beam_obb = obb3_from_box_pose(
        cx,
        cy,
        cz,
        yaw_rad,
        (round(span_len, 4), round(beam_w, 4), round(beam_h, 4)),
        [0.0, pitch_deg],
        exact_center_z=True,
    )
    wall_embed_m = round(max(0.0, max_wall_penetration_sat(final_beam_obb, room_walls_fb, margin=0.0)), 4)

    bid = ctx.unique_id(f"fallen_beam_{ev.event_id}")
    prov = {
        "source_world_id": ctx.intact_spec.meta.world_id,
        "source_structure": f"Room_{room.room_id}/StructuralBeam",
        "event_id": ev.event_id,
        "mechanism": "fallen_structural_beam",
    }
    ctx.out.props.append(
        PropSpec(
            prop_id=bid,
            room_id=room.room_id,
            category="structural_beam",
            placement="explicit",
            pose_xyz_yaw=(cx, cy, cz, yaw_rad),
            physics_mode="dynamic_pushable" if is_dynamic else "static",
            mass_kg=round(span_len * beam_w * beam_h * 950.0, 1) if is_dynamic else None,
            attributes={
                "procedural": True,
                "material_hint": mat_hint,
                "size_xyz": [round(span_len, 4), round(beam_w, 4), round(beam_h, 4)],
                "tilt_deg": [0.0, pitch_deg],
                "exact_center_z": True,
                "allow_overlap": True,
                "slanted_beam": True,
                "start_xyz": [round(v, 4) for v in s_xyz],
                "end_xyz": [round(v, 4) for v in e_xyz],
                "wall_support_embed": bool(p.get("wall_support_embed", False)),
                "wall_embed_m": wall_embed_m,
                "provenance": prov,
            },
        )
    )
    if is_dynamic:
        ctx.baked_body_ids.add(bid)
    ctx.provenance_ledger[bid] = prov
    ctx.structural_changes.append(
        {
            "event_id": ev.event_id,
            "room_id": room.room_id,
            "kind": "fallen_beam",
            "beam_id": bid,
            "start_xyz": [round(v, 4) for v in s_xyz],
            "end_xyz": [round(v, 4) for v in e_xyz],
            "span_m": round(span_len, 4),
            "pitch_deg": round(pitch_deg, 2),
            "wall_support_embed": bool(p.get("wall_support_embed", False)),
            "wall_embed_m": wall_embed_m,
        }
    )


def _op_impact_or_blast(ctx, ev, room, rng, epicenter, shock_dir):
    _op_furniture_topple(ctx, ev, room, rng, epicenter, shock_dir)
    _op_wall_breach(ctx, ev, room, rng, epicenter, shock_dir)


def _op_mixed_disaster(ctx, ev, room, rng, epicenter, shock_dir):
    _op_furniture_topple(ctx, ev, room, rng, epicenter, shock_dir)
    _op_ceiling_collapse(ctx, ev, room, rng, epicenter, shock_dir)
    _op_wall_breach(ctx, ev, room, rng, epicenter, shock_dir)
    _op_slanted_slab(ctx, ev, room, rng, epicenter, shock_dir)
    _op_secondary_hazards(ctx, ev, room, rng, epicenter, shock_dir)


# Register all built-in operators
register_disaster_operator("earthquake", _op_furniture_topple)
register_disaster_operator("impact_or_blast", _op_impact_or_blast)
register_disaster_operator("ceiling_collapse", _op_ceiling_collapse)
register_disaster_operator("wall_breach", _op_wall_breach)
register_disaster_operator("slanted_slab", _op_slanted_slab)
register_disaster_operator("fallen_beam", _op_fallen_beam)
register_disaster_operator("mixed_disaster", _op_mixed_disaster)
register_disaster_operator("secondary_drop", _op_secondary_drop)
register_disaster_operator("floor_slab_breach", _op_floor_slab_breach)
register_disaster_operator("vertical_core_blocked", _op_vertical_core_blocked)


def sample_random_collapse_plan(
    intact_spec: WorldSpec,
    *,
    seed: int = 42,
    severity: float = 0.75,
    num_events: int | None = None,
    include_flood: bool = False,
    include_fallen_beam: bool = True,
) -> tuple[list[DisasterEventSpec], dict[str, Any]]:
    """Deterministically sample a diverse multi-room random post-disaster collapse plan."""
    sev = max(0.15, min(1.0, float(severity)))
    rng = entity_rng(seed, "random_collapse_sampler", intact_spec.meta.world_id)
    rooms = list(intact_spec.structure.rooms)
    if not rooms:
        raise ValueError("Cannot sample random collapse on a building with no rooms")

    non_stair = [r for r in rooms if r.room_type != "stairwell"] or rooms
    upper_rooms = [r for r in non_stair if r.floor_index >= 1]
    ground_rooms = [r for r in non_stair if r.floor_index == 0] or non_stair

    target_count = int(num_events) if num_events is not None else max(3, min(len(non_stair) + 1, int(round(3 + 4 * sev))))
    pool_kinds: list[str] = ["wall_breach", "ceiling_collapse", "slanted_slab", "earthquake_irregular"]
    if include_fallen_beam:
        pool_kinds.append("fallen_beam")

    events: list[DisasterEventSpec] = []
    used_pairs: set[tuple[str, str]] = set()

    # Build an exact round-robin multi-room schedule over all unique `(room, kind)` combinations (D07)
    # so requests <= max_combos ALWAYS return exact `target_count` and cover >= 2 rooms whenever target_count >= 2!
    shuffled_rooms = list(non_stair)
    rng.shuffle(shuffled_rooms)
    used_rooms: set[str] = set()

    if upper_rooms and sev >= 0.65 and len(events) < target_count:
        ur = rng.choice(upper_rooms)
        events.append(
            DisasterEventSpec(
                event_id=f"rand_floor_breach_{seed}",
                kind="floor_slab_breach",
                target_room_id=ur.room_id,
                intensity=round(max(0.5, min(1.0, sev + rng.uniform(-0.08, 0.08))), 3),
                seed=seed + 101,
                fracture_style="voronoi",
                natural_in_place=True,
                select_loaded_slab_zone=True,
                batched_release=True,
            )
        )
        used_pairs.add((ur.room_id, "floor_slab_breach"))
        used_rooms.add(ur.room_id)

    if include_fallen_beam and len(events) < target_count:
        # Prefer a room not yet hit so 2+ events automatically span >=2 distinct rooms
        br = next((r for r in shuffled_rooms if r.room_id not in used_rooms), shuffled_rooms[0])
        events.append(
            DisasterEventSpec(
                event_id=f"rand_fallen_beam_{seed}",
                kind="fallen_beam",
                target_room_id=br.room_id,
                intensity=round(sev, 3),
                seed=seed + 202,
            )
        )
        used_pairs.add((br.room_id, "fallen_beam"))
        used_rooms.add(br.room_id)

    # Order rooms putting unvisited rooms first, then cycle rounds across per-room shuffled kind pools
    ordered_rooms = [r for r in shuffled_rooms if r.room_id not in used_rooms] + [
        r for r in shuffled_rooms if r.room_id in used_rooms
    ]
    kind_queues: dict[str, list[str]] = {}
    for rm in ordered_rooms:
        ks = [k for k in pool_kinds if (rm.room_id, k) not in used_pairs]
        rng.shuffle(ks)
        kind_queues[rm.room_id] = ks

    round_idx = 0
    while len(events) < target_count:
        added_in_round = False
        for rm in ordered_rooms:
            if len(events) >= target_count:
                break
            kq = kind_queues[rm.room_id]
            if not kq:
                continue
            kind = kq.pop(0)
            used_pairs.add((rm.room_id, kind))
            used_rooms.add(rm.room_id)
            ang = rng.uniform(-math.pi, math.pi)
            events.append(
                DisasterEventSpec(
                    event_id=f"rand_{kind}_{len(events)}_{seed}",
                    kind=kind,
                    target_room_id=rm.room_id,
                    shock_dir_xy=(round(math.cos(ang), 4), round(math.sin(ang), 4)),
                    intensity=round(max(0.25, min(1.0, sev + rng.uniform(-0.15, 0.12))), 3),
                    seed=seed + 300 + len(events) * 17,
                    fracture_style="voronoi",
                )
            )
            added_in_round = True
        round_idx += 1
        if not added_in_round:
            break

    extra_flood_count = 0
    if include_flood:
        fr = rng.choice(ground_rooms)
        events.append(
            DisasterEventSpec(
                event_id=f"rand_flood_{seed}",
                kind="flood_water",
                target_room_id=fr.room_id,
                intensity=round(max(0.35, min(1.0, sev)), 3),
                seed=seed + 909,
            )
        )
        extra_flood_count = 1

    summary = {
        "seed": int(seed),
        "severity": sev,
        "requested_event_count": target_count,
        "extra_flood_count": extra_flood_count,
        "event_count": len(events),
        "kinds": [str(e.kind) for e in events],
        "affected_rooms": sorted({e.target_room_id for e in events}),
    }
    return events, summary


def plan_causal_disaster(
    intact_spec: WorldSpec,
    events: list[DisasterEventSpec],
    *,
    branch_suffix: str = "damaged",
) -> tuple[WorldSpec, dict[str, Any]]:
    """Derive a physics-ready pre-bake post-disaster WorldSpec + full causal provenance ledger."""
    if not events:
        raise ValueError("At least one DisasterEventSpec is required")

    out = intact_spec.model_copy(deep=True)
    out.meta.world_id = f"{intact_spec.meta.world_id}_{branch_suffix}"
    out.meta.tags.extend(
        [
            f"derived_from:{intact_spec.meta.world_id}",
            "causal_disaster_m5",
            f"branch:{branch_suffix}",
        ]
    )

    rooms_by_id = {r.room_id: r for r in out.structure.rooms}
    props_by_id = {p.prop_id: p for p in out.props}
    support_children = _build_support_children(out.props)

    open_adj: dict[str, list[tuple[str, Any]]] = {r.room_id: [] for r in out.structure.rooms}
    for op in out.structure.openings:
        a, b = op.connects
        if a in open_adj and b in open_adj:
            open_adj[a].append((b, op))
            open_adj[b].append((a, op))

    ctx = DisasterContext(
        intact_spec=intact_spec,
        out=out,
        rooms_by_id=rooms_by_id,
        props_by_id=props_by_id,
        support_children=support_children,
        open_adj=open_adj,
        existing_ids=set(props_by_id.keys()),
    )

    for ev in events:
        if ev.target_room_id not in ctx.rooms_by_id:
            raise KeyError(f"Unknown target_room_id {ev.target_room_id!r}")
        room = ctx.rooms_by_id[ev.target_room_id]
        rng = entity_rng(ev.seed, "causal_event", f"{intact_spec.meta.world_id}:{ev.event_id}")
        rcx, rcy, rz = _room_center_xyz(room)
        epicenter = ev.epicenter_xyz or (rcx, rcy, rz + 1.0)
        s_norm = max(math.hypot(ev.shock_dir_xy[0], ev.shock_dir_xy[1]), 1e-6)
        shock_dir = (ev.shock_dir_xy[0] / s_norm, ev.shock_dir_xy[1] / s_norm)

        op_fn = get_disaster_operator(str(ev.kind))
        if op_fn is None:
            raise ValueError(f"Unknown disaster operator kind: {ev.kind!r} (registered: {list_disaster_operators()})")
        op_fn(ctx, ev, room, rng, epicenter, shock_dir)

        if ev.include_secondary_hazards and ev.kind != "mixed_disaster":
            _op_secondary_hazards(ctx, ev, room, rng, epicenter, shock_dir)
        if ev.include_secondary_drop and ev.kind != "secondary_drop":
            _op_secondary_drop(ctx, ev, room, rng, epicenter, shock_dir)

    causal_plan = {
        "source_world_id": intact_spec.meta.world_id,
        "target_world_id": out.meta.world_id,
        "events": [e.model_dump(mode="json") for e in events],
        "baked_body_ids": sorted(ctx.baked_body_ids),
        "structural_changes": ctx.structural_changes,
        "secondary_hazards": ctx.secondary_hazards,
        "metastable_drops": ctx.metastable_drops,
        "provenance": ctx.provenance_ledger,
        "custom_fields": ctx.custom_fields,
    }
    return out, causal_plan


# Auto-register M11 multi-disaster operators (earthquake_irregular, fire_smoke, power_outage, flood_water)
import sillage.worldgen.damage.operators as _m11_operators  # noqa: E402, F401
