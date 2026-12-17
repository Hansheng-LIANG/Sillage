"""Produce non-destructive physics-driven post-disaster indoor branches with stable source IDs."""

import math
import random

from sillage.specs.world_spec import (
    PhysicsForceSpec,
    PropSpec,
    SmokeDustZoneSpec,
)
from sillage.worldgen.compiler.geometry import spans


def _pick_exterior_wall(room, all_rooms):
    """Find an exterior wall span of `room` not shared with any other room on the same floor."""
    others = [
        o for o in all_rooms if o.room_id != room.room_id and o.floor_index == room.floor_index
    ]
    for k, f, a, b in spans(room):
        if b - a < 1.6:
            continue
        shared = False
        for o in others:
            for ok, of, oa, ob in spans(o):
                if ok == k and abs(of - f) < 0.05 and min(b, ob) - max(a, oa) > 0.2:
                    shared = True
                    break
            if shared:
                break
        if not shared:
            return k, f, a, b
    return None


def damaged(source, level, opening_id, *, topple_furniture=False):
    if level not in ("intact", "light", "medium", "heavy"):
        raise ValueError(level)
    result = source.model_copy(deep=True)
    result.meta.world_id = source.meta.world_id + "_" + level
    result.meta.tags.extend(["derived_from_" + source.meta.world_id, level])
    if level == "intact":
        return result
    op = next(o for o in result.structure.openings if o.opening_id == opening_id)
    rooms_by_id = {rm.room_id: rm for rm in result.structure.rooms}
    from sillage.specs.structure import contains as _poly_contains, polygon_safe_interior_point
    from sillage.worldgen.compiler.geometry import opening_wall_yaw, outline as _rm_outline

    r = next(rooms_by_id[k] for k in op.connects if k in rooms_by_id)
    (a, b), (u, v) = r.bounds_xy
    rm_poly = _rm_outline(r)
    x, y = float(op.center_xy[0]), float(op.center_xy[1])
    z = r.elevation_z
    wyaw = opening_wall_yaw(r, (x, y))
    tx, ty = math.cos(wyaw), math.sin(wyaw)
    in_x, in_y = -ty, tx
    if not _poly_contains(rm_poly, x + 0.22 * in_x, y + 0.22 * in_y):
        in_x, in_y = -in_x, -in_y
    rcx, rcy = polygon_safe_interior_point(rm_poly) or ((a + u) * 0.5, (b + v) * 0.5)

    width = op.width_m
    count = {"light": 1, "medium": 2, "heavy": 3}[level]
    # Author textured rubble blockage strictly along the doorway tangent & inside target room `r` (N04)
    for i in range(count):
        w = width * 0.31
        offset = (i - 1) * width * 0.31
        h = (0.42, 0.76, 1.12)[i]
        px_d = x + offset * tx + 0.30 * in_x
        py_d = y + offset * ty + 0.30 * in_y
        if not _poly_contains(rm_poly, px_d, py_d):
            # Pull inward toward room interior if doorway edge is close to an acute corner
            for step_in in (0.45, 0.65, 0.85):
                cand_x = x + offset * 0.5 * tx + step_in * in_x
                cand_y = y + offset * 0.5 * ty + step_in * in_y
                if _poly_contains(rm_poly, cand_x, cand_y):
                    px_d, py_d = cand_x, cand_y
                    break
            else:
                px_d, py_d = rcx, rcy
        result.props.append(
            PropSpec(
                prop_id=f"debris_{i}",
                room_id=r.room_id,
                category="rubble",
                placement="explicit",
                pose_xyz_yaw=(
                    round(px_d, 4),
                    round(py_d, 4),
                    z,
                    round(wyaw, 5),
                ),
                attributes={
                    "procedural": True,
                    "material_hint": "concrete_rubble",
                    "size_xyz": (w, 0.53, h),
                    "damage": "blockage",
                    "traversability": "blocked",
                },
            )
        )

    def _clamp_in_room(px, py, sx, sy):
        pad_x = sx * 0.5 + 0.18
        pad_y = sy * 0.5 + 0.18
        lo_x, hi_x = a + pad_x, u - pad_x
        lo_y, hi_y = b + pad_y, v - pad_y
        cx = rcx if lo_x > hi_x else max(lo_x, min(hi_x, px))
        cy = rcy if lo_y > hi_y else max(lo_y, min(hi_y, py))
        if _poly_contains(rm_poly, cx, cy):
            return cx, cy
        return rcx, rcy

    if count >= 2:
        result.disturbances.smoke_dust.append(
            SmokeDustZoneSpec(
                zone_id="damage_dust",
                center_xyz=(x, y, z + 1.1),
                scale_xyz=(4, 4, 2.2),
                density=0.55 if level == "heavy" else 0.38,
            )
        )
        if r.room_id not in result.disturbances.lighting.flicker_rooms:
            result.disturbances.lighting.flicker_rooms.append(r.room_id)
        lx, ly = _clamp_in_room(x + 0.75 * in_x, y + 0.75 * in_y, 0.24, 0.16)
        result.props.append(
            PropSpec(
                prop_id="loose_fragment",
                category="rubble",
                room_id=r.room_id,
                placement="explicit",
                pose_xyz_yaw=(lx, ly, z, 0.15),
                physics_mode="dynamic_pushable",
                mass_kg=1.6,
                attributes={
                    "procedural": True,
                    "material_hint": "concrete_rubble",
                    "size_xyz": (0.24, 0.16, 0.12),
                    "traversability": "step_over",
                },
            )
        )

    if topple_furniture and count >= 2:
        rng = random.Random(source.meta.seed + count * 97)
        toppled = 0
        for prop in result.props:
            if (
                prop.room_id == r.room_id
                and prop.category not in ("rubble", "drawer")
                and prop.placement != "on_surface"
                and not prop.attributes.get("locked")
                and toppled < (2 if level == "heavy" else 1)
            ):
                prop.physics_mode = "dynamic_pushable"
                prop.mass_kg = prop.mass_kg or 12.0
                prop.attributes["tilt_deg"] = [
                    round(rng.choice((-1.0, 1.0)) * rng.uniform(62.0, 84.0), 1),
                    round(rng.uniform(-12.0, 12.0), 1),
                ]
                prop.attributes["damage"] = "toppled_furniture"
                toppled += 1

    # Deliberately severed routes must not silently become a route through an interior wall.
    if level == "heavy":
        ext_wall = _pick_exterior_wall(r, result.structure.rooms)
        hole_x0 = a + min(0.7, (u - a) * 0.2)
        hole_y0 = b + min(0.7, (v - b) * 0.2)
        hole_x1 = min(u - 0.3, hole_x0 + min(1.0, (u - a) * 0.3))
        hole_y1 = min(v - 0.3, hole_y0 + min(1.0, (v - b) * 0.3))
        dmg_meta = dict(ceiling_hole=[[hole_x0, hole_y0], [hole_x1, hole_y1]])
        if ext_wall is not None:
            wk, wf, wa, wb = ext_wall
            g0 = wa + min(0.5, (wb - wa) * 0.2)
            g1 = min(wb - 0.2, g0 + min(0.9, (wb - wa) * 0.3))
            dmg_meta["wall_gap"] = [wk, wf, g0, g1, z + 1.2, min(z + r.ceiling_height - 0.3, z + 2.3)]
        r.attributes["damage"] = dmg_meta

        for name, rx, ry, sz, mode, mat_hint, trav in [
            (
                "ceiling_panel",
                (hole_x0 + hole_x1) * 0.5,
                (hole_y0 + hole_y1) * 0.5,
                (0.98, 0.98, 0.08),
                "dynamic_pushable",
                "gypsum_board",
                "step_over",
            ),
            (
                "broken_floor",
                a + min(2.7, (u - a) * 0.52),
                b + min(1.1, (v - b) * 0.28),
                (1.0, 0.75, 0.09),
                "static",
                "concrete_rubble",
                "step_over",
            ),
            (
                "fallen_board",
                a + min(3.7, (u - a) * 0.68),
                b + min(3.9, (v - b) * 0.72),
                (min(1.45, max(0.6, (u - a) * 0.3)), 0.23, 0.06),
                "dynamic_pushable",
                "wood_plank",
                "step_over",
            ),
        ]:
            px, py = _clamp_in_room(rx, ry, sz[0], sz[1])
            result.props.append(
                PropSpec(
                    prop_id=name,
                    category="rubble",
                    room_id=r.room_id,
                    placement="explicit",
                    pose_xyz_yaw=(
                        px,
                        py,
                        z + r.ceiling_height - 0.12 if name == "ceiling_panel" else z,
                        0.0 if name == "ceiling_panel" else 0.22,
                    ),
                    physics_mode=mode,
                    attributes=dict(
                        procedural=True,
                        material_hint=mat_hint,
                        size_xyz=sz,
                        suspended=name == "ceiling_panel",
                        traversability=trav,
                        damage="collapse_debris",
                    ),
                )
            )
        # Add dust-coated low-friction rubble floor patch for locomotion stress testing
        p_x0, p_y0 = _clamp_in_room(rcx - 0.6, rcy - 0.5, 0.2, 0.2)
        p_x1, p_y1 = _clamp_in_room(rcx + 0.6, rcy + 0.5, 0.2, 0.2)
        if p_x1 > p_x0 + 0.3 and p_y1 > p_y0 + 0.3:
            result.disturbances.physics_forces.append(
                PhysicsForceSpec(
                    event_id="rubble_dust_slip",
                    kind="friction_patch",
                    bounds_xy=((p_x0, p_y0), (p_x1, p_y1)),
                    friction_static=0.45,
                    friction_dynamic=0.35,
                )
            )
    result.actors = []
    return result


def damage_manifest(source, result):
    def index(seq):
        return {x.prop_id: x for x in seq}

    a, b = index(source.props), index(result.props)
    return dict(
        source=source.meta.world_id,
        world=result.meta.world_id,
        added=sorted(b.keys() - a.keys()),
        removed=sorted(a.keys() - b.keys()),
        modified=sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
        structural_changes={
            r.room_id: r.attributes["damage"]
            for r in result.structure.rooms
            if "damage" in r.attributes
        },
        disturbances=result.disturbances.model_dump(mode="json"),
    )
