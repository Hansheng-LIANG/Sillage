"""Prior-driven causal disaster planner: turns intact WorldSpec + DisasterEventSpec into a pre-bake world.

Every piece of debris, fallen prop, structural breach, and secondary hazard is
derived from pre-disaster architectural, material, support-tree, and functional
priors — preserving 100% mother-world ID traceability and mass/material provenance.
"""

from __future__ import annotations

from collections import deque
import math
import random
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
from sillage.worldgen.compiler.geometry import spans
from sillage.worldgen.rng import entity_rng

DisasterKind = Literal[
    "earthquake",
    "impact_or_blast",
    "ceiling_collapse",
    "wall_breach",
    "slanted_slab",
    "mixed_disaster",
    "secondary_drop",
    "floor_slab_breach",
    "vertical_core_blocked",
]


class DisasterEventSpec(BaseModel):
    """Declarative cause primitive for a post-disaster branch."""

    event_id: str
    kind: DisasterKind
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


def _room_center_xyz(room: RoomSpec) -> tuple[float, float, float]:
    (x0, y0), (x1, y1) = room.bounds_xy
    return ((x0 + x1) * 0.5, (y0 + y1) * 0.5, room.elevation_z)


def _wall_material_debris(wall_mat: str) -> tuple[str, str]:
    low = wall_mat.lower()
    if "brick" in low:
        return "brick_fragment", "red_brick"
    if "concrete" in low:
        return "rubble", "concrete_rubble"
    if "glass" in low:
        return "glass_shard", "glass"
    return "brick_fragment", "concrete_rubble"


def _pick_wall_for_breach(room: RoomSpec, all_rooms: list[RoomSpec]) -> tuple[int, float, float, float, float] | None:
    """Pick a clean wall span (prefer exterior) and return (k, f, a, b, inward_sign)."""
    (x0, y0), (x1, y1) = room.bounds_xy
    rcx, rcy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    others = [o for o in all_rooms if o.room_id != room.room_id and o.floor_index == room.floor_index]

    best_ext = None
    best_any = None
    for k, f, a, b in spans(room):
        if b - a < 1.8:
            continue
        inward = (1.0 if rcy >= f else -1.0) if k == 0 else (1.0 if rcx >= f else -1.0)
        cand = (k, f, a, b, inward)
        if best_any is None or (b - a) > (best_any[3] - best_any[2]):
            best_any = cand
        shared = False
        for o in others:
            for ok, of, oa, ob in spans(o):
                if ok == k and abs(of - f) < 0.05 and min(b, ob) - max(a, oa) > 0.25:
                    shared = True
                    break
            if shared:
                break
        if not shared and (best_ext is None or (b - a) > (best_ext[3] - best_ext[2])):
            best_ext = cand
    return best_ext or best_any


def _build_support_children(props: list[PropSpec]) -> dict[str, list[str]]:
    """Map parent_prop_id -> list of direct child prop_ids using pre-disaster support priors."""
    children: dict[str, list[str]] = {}
    for p in props:
        parent = p.parent_prop_id or p.attributes.get("supported_by")
        if parent:
            children.setdefault(str(parent), []).append(p.prop_id)
    return children


def _all_descendants(root_id: str, children_map: dict[str, list[str]]) -> list[str]:
    out: list[str] = []
    q = deque(children_map.get(root_id, []))
    seen = {root_id}
    while q:
        cur = q.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        q.extend(children_map.get(cur, []))
    return out


def _prop_size(prop: PropSpec) -> tuple[float, float, float]:
    sz = prop.attributes.get("size_xyz")
    if sz and len(sz) == 3:
        return (float(sz[0]), float(sz[1]), float(sz[2]))
    return (0.5, 0.5, 0.8)


def _clamp_in_room(room: RoomSpec, px: float, py: float, pad: float = 0.35) -> tuple[float, float]:
    (x0, y0), (x1, y1) = room.bounds_xy
    lo_x, hi_x = x0 + pad, x1 - pad
    lo_y, hi_y = y0 + pad, y1 - pad
    return (
        max(lo_x, min(hi_x, px)) if lo_x <= hi_x else (x0 + x1) * 0.5,
        max(lo_y, min(hi_y, py)) if lo_y <= hi_y else (y0 + y1) * 0.5,
    )


def plan_causal_disaster(
    intact_spec: WorldSpec,
    events: list[DisasterEventSpec],
    *,
    branch_suffix: str = "damaged",
) -> tuple[WorldSpec, dict[str, Any]]:
    """Derive a physics-ready pre-bake post-disaster WorldSpec + full causal provenance ledger.

    Does not mutate `intact_spec`. All released/spawned bodies carry `bake_impulse_Ns`
    and `provenance` so `physics_baker.py` can run 3–5s of real PhysX settling and
    freeze the settled poses back into a clean USD bundle.
    """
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

    # Opening adjacency for topology-coupled smoke & hazard propagation (never across solid walls)
    open_adj: dict[str, list[tuple[str, Any]]] = {r.room_id: [] for r in out.structure.rooms}
    for op in out.structure.openings:
        a, b = op.connects
        if a in open_adj and b in open_adj:
            open_adj[a].append((b, op))
            open_adj[b].append((a, op))

    provenance_ledger: dict[str, dict[str, Any]] = {}
    baked_body_ids: set[str] = set()
    structural_changes: list[dict[str, Any]] = []
    secondary_hazards: list[dict[str, Any]] = []
    metastable_drops: list[dict[str, Any]] = []
    existing_ids = set(props_by_id.keys())

    def _unique_id(base: str) -> str:
        cand = base
        idx = 1
        while cand in existing_ids:
            cand = f"{base}_{idx}"
            idx += 1
        existing_ids.add(cand)
        return cand

    for ev in events:
        if ev.target_room_id not in rooms_by_id:
            raise KeyError(f"Unknown target_room_id {ev.target_room_id!r}")
        room = rooms_by_id[ev.target_room_id]
        rng = entity_rng(ev.seed, "causal_event", f"{intact_spec.meta.world_id}:{ev.event_id}")
        rcx, rcy, rz = _room_center_xyz(room)
        epx, epy, epz = ev.epicenter_xyz or (rcx, rcy, rz + 1.0)
        s_norm = max(math.hypot(ev.shock_dir_xy[0], ev.shock_dir_xy[1]), 1e-6)
        sdx, sdy = ev.shock_dir_xy[0] / s_norm, ev.shock_dir_xy[1] / s_norm

        do_topple = ev.kind in ("earthquake", "impact_or_blast", "mixed_disaster")
        do_ceiling = ev.kind in ("ceiling_collapse", "mixed_disaster")
        do_wall = ev.kind in ("wall_breach", "impact_or_blast", "mixed_disaster")
        do_slab = ev.kind in ("slanted_slab", "mixed_disaster")
        do_drop = ev.kind == "secondary_drop" or ev.include_secondary_drop
        do_hazards = ev.kind == "mixed_disaster" or ev.include_secondary_hazards
        do_slab_breach = ev.kind == "floor_slab_breach"
        do_vertical_block = ev.kind == "vertical_core_blocked"

        # ------------------------------------------------------------------
        # 1. High-COM Furniture Toppling + Support-Tree Cascade Release (D1)
        # ------------------------------------------------------------------
        if do_topple:
            released_ids: set[str] = set()
            for prop in list(out.props):
                if prop.room_id != room.room_id or prop.pose_xyz_yaw is None:
                    continue
                if prop.attributes.get("locked") or prop.attributes.get("visual_only"):
                    continue
                px, py, pz, pyaw = prop.pose_xyz_yaw
                dist = math.hypot(px - epx, py - epy)
                if dist > ev.radius_m:
                    continue
                size = _prop_size(prop)
                prof = resolve_asset_profile(prop.category, size, prop.attributes)
                susc = prof.topple_susceptibility(size)
                is_supported = bool(prop.parent_prop_id or prop.attributes.get("supported_by"))

                # Compute directional shock vector (radial for blast, directional for quake)
                if ev.kind == "impact_or_blast" and dist > 0.15:
                    dir_x, dir_y = (px - epx) / dist, (py - epy) / dist
                else:
                    dir_x, dir_y = sdx, sdy
                atten = max(0.35, 1.0 - dist / max(ev.radius_m * 1.2, 1.0))

                # High-COM tall furniture: release to dynamic & apply upper-COM toppling impulse
                if not is_supported and (prof.physics_role == "topple_prone" or susc >= 1.85):
                    mass = prop.mass_kg or min(38.0, max(6.0, prof.mass_kg * 0.65))
                    prop.physics_mode = "dynamic_pushable"
                    prop.mass_kg = round(mass, 2)
                    # Strong lateral impulse applied near top (0.78 * height) to reliably tip tall furniture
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
                        "source_world_id": intact_spec.meta.world_id,
                        "source_prop_id": prop.prop_id,
                        "event_id": ev.event_id,
                        "mechanism": "toppled_by_shock",
                        "topple_susceptibility": susc,
                    }
                    baked_body_ids.add(prop.prop_id)
                    released_ids.add(prop.prop_id)
                    provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

                # Movable floor furniture (chairs, trashcans, boxes, carts)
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
                        "source_world_id": intact_spec.meta.world_id,
                        "source_prop_id": prop.prop_id,
                        "event_id": ev.event_id,
                        "mechanism": "displaced_by_shock",
                    }
                    baked_body_ids.add(prop.prop_id)
                    released_ids.add(prop.prop_id)
                    provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

                # Surface-supported props on shaken tables/desks/shelves -> release from support tree!
                elif is_supported and prop.category not in ("panel", "post", "faucet", "sink", "mattress", "sign"):
                    parent_id = prop.parent_prop_id or prop.attributes.get("supported_by")
                    mass = prop.mass_kg or max(0.35, min(6.0, prof.mass_kg))
                    prop.physics_mode = "dynamic_pushable"
                    prop.mass_kg = round(mass, 2)
                    prop.attributes["allow_overlap"] = True
                    prop.attributes["former_supported_by"] = parent_id
                    prop.attributes.pop("supported_by", None)
                    prop.parent_prop_id = None
                    # Give inertial horizontal throw so items slide/tumble off desk/shelf edges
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
                        "source_world_id": intact_spec.meta.world_id,
                        "source_prop_id": prop.prop_id,
                        "former_supported_by": parent_id,
                        "event_id": ev.event_id,
                        "mechanism": "released_from_support",
                    }
                    baked_body_ids.add(prop.prop_id)
                    released_ids.add(prop.prop_id)
                    provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

            # Ensure all transitive descendants of any toppled support are also released
            for rid in list(released_ids):
                for desc_id in _all_descendants(rid, support_children):
                    if desc_id in released_ids or desc_id not in props_by_id:
                        continue
                    dp = props_by_id[desc_id]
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
                        "source_world_id": intact_spec.meta.world_id,
                        "source_prop_id": dp.prop_id,
                        "former_supported_by": rid,
                        "event_id": ev.event_id,
                        "mechanism": "cascade_from_toppled_parent",
                    }
                    baked_body_ids.add(dp.prop_id)
                    provenance_ledger[dp.prop_id] = dp.attributes["provenance"]

        # ------------------------------------------------------------------
        # 2. Ceiling Collapse (D2): Cutout + Overhead Tiles/Light/Duct Drop
        # ------------------------------------------------------------------
        if do_ceiling:
            (x0, y0), (x1, y1) = room.bounds_xy
            hw = min(1.2, (x1 - x0) * 0.28)
            hd = min(1.1, (y1 - y0) * 0.28)
            hx, hy = _clamp_in_room(room, epx, epy, pad=max(hw, hd) + 0.25)
            hole = [[round(hx - hw, 3), round(hy - hd, 3)], [round(hx + hw, 3), round(hy + hd, 3)]]
            dmg = dict(room.attributes.get("damage", {}))
            dmg["ceiling_hole"] = hole
            room.attributes["damage"] = dmg
            structural_changes.append(
                {
                    "event_id": ev.event_id,
                    "room_id": room.room_id,
                    "kind": "ceiling_hole",
                    "bounds_xy": hole,
                }
            )
            z_drop = room.elevation_z + room.ceiling_height - 0.35
            n_tiles = 6 if ev.intensity >= 0.7 else 4
            for i in range(n_tiles):
                tid = _unique_id(f"ceil_tile_{ev.event_id}_{i}")
                tx = hx + rng.uniform(-hw * 0.75, hw * 0.75)
                ty = hy + rng.uniform(-hd * 0.75, hd * 0.75)
                tz = z_drop - i * 0.14
                tile_sz = (round(rng.uniform(0.55, 0.78), 3), round(rng.uniform(0.52, 0.72), 3), 0.045)
                prov = {
                    "source_world_id": intact_spec.meta.world_id,
                    "source_structure": f"Room_{room.room_id}/Ceiling",
                    "event_id": ev.event_id,
                    "mechanism": "ceiling_collapse_debris",
                }
                p_tile = PropSpec(
                    prop_id=tid,
                    room_id=room.room_id,
                    category="ceiling_tile",
                    placement="explicit",
                    pose_xyz_yaw=(round(tx, 3), round(ty, 3), round(tz, 3), rng.uniform(-0.8, 0.8)),
                    physics_mode="dynamic_pushable",
                    mass_kg=2.4,
                    attributes={
                        "procedural": True,
                        "material_hint": "frost",
                        "size_xyz": list(tile_sz),
                        "allow_overlap": True,
                        "tilt_deg": [round(rng.uniform(-22, 22), 1), round(rng.uniform(-18, 18), 1)],
                        "bake_impulse_Ns": [round(rng.uniform(-0.8, 0.8), 3), round(rng.uniform(-0.8, 0.8), 3), -1.8],
                        "provenance": prov,
                    },
                )
                out.props.append(p_tile)
                baked_body_ids.add(tid)
                provenance_ledger[tid] = prov
            # Fallen broken light fixture + metal duct bar
            for tag, cat, sz, mat, mass in (
                ("fixture", "task_light", (1.15, 0.22, 0.06), "steel", 3.2),
                ("duct", "panel", (1.35, 0.26, 0.22), "steel", 6.5),
            ):
                fid = _unique_id(f"ceil_{tag}_{ev.event_id}")
                prov = {
                    "source_world_id": intact_spec.meta.world_id,
                    "source_structure": f"Room_{room.room_id}/CeilingFixture",
                    "event_id": ev.event_id,
                    "mechanism": "ceiling_collapse_debris",
                }
                out.props.append(
                    PropSpec(
                        prop_id=fid,
                        room_id=room.room_id,
                        category=cat,
                        placement="explicit",
                        pose_xyz_yaw=(
                            round(hx + rng.uniform(-0.4, 0.4), 3),
                            round(hy + rng.uniform(-0.4, 0.4), 3),
                            round(z_drop - 0.55, 3),
                            rng.uniform(-1.0, 1.0),
                        ),
                        physics_mode="dynamic_pushable",
                        mass_kg=mass,
                        attributes={
                            "procedural": True,
                            "material_hint": mat,
                            "size_xyz": list(sz),
                            "allow_overlap": True,
                            "tilt_deg": [round(rng.uniform(-25, 25), 1), round(rng.uniform(-20, 20), 1)],
                            "bake_impulse_Ns": [round(sdx * 1.2, 3), round(sdy * 1.2, 3), -2.5],
                            "provenance": prov,
                        },
                    )
                )
                baked_body_ids.add(fid)
                provenance_ledger[fid] = prov

        # ------------------------------------------------------------------
        # 3. Wall Breach & Material-Conserving Rubble + Shattered Glass (D3)
        # ------------------------------------------------------------------
        if do_wall:
            picked = _pick_wall_for_breach(room, out.structure.rooms)
            if picked is not None:
                wk, wf, wa, wb, inward = picked
                span_len = wb - wa
                gap_w = round(min(1.65, max(0.95, span_len * 0.34)), 3)
                g_mid = 0.5 * (wa + wb)
                g0, g1 = round(g_mid - gap_w * 0.5, 3), round(g_mid + gap_w * 0.5, 3)
                gz0 = round(room.elevation_z + 0.15, 3)
                gz1 = round(min(room.elevation_z + room.ceiling_height - 0.35, room.elevation_z + 2.05), 3)
                wall_gap = [wk, wf, g0, g1, gz0, gz1]
                dmg = dict(room.attributes.get("damage", {}))
                gaps = list(dmg.get("wall_gaps", []))
                gaps.append(wall_gap)
                dmg["wall_gaps"] = gaps
                room.attributes["damage"] = dmg

                removed_vol_m3 = gap_w * (gz1 - gz0) * 0.16
                deb_cat, deb_mat = _wall_material_debris(room.wall_material)
                structural_changes.append(
                    {
                        "event_id": ev.event_id,
                        "room_id": room.room_id,
                        "kind": "wall_breach",
                        "wall_gap": wall_gap,
                        "removed_volume_m3": round(removed_vol_m3, 4),
                        "source_wall_material": room.wall_material,
                    }
                )
                # Spawn volume-conserving rubble blocks right inside the breach
                target_vol = removed_vol_m3 * 0.72
                acc_vol = 0.0
                idx_b = 0
                while acc_vol < target_vol and idx_b < 14:
                    bsx = round(rng.uniform(0.22, 0.44), 3)
                    bsy = round(rng.uniform(0.18, 0.36), 3)
                    bsz = round(rng.uniform(0.14, 0.30), 3)
                    acc_vol += bsx * bsy * bsz
                    along = rng.uniform(g0 + 0.12, g1 - 0.12)
                    in_off = rng.uniform(0.28, 1.05) * inward
                    bx, by = (along, wf + in_off) if wk == 0 else (wf + in_off, along)
                    bx, by = _clamp_in_room(room, bx, by, pad=0.22)
                    bz = room.elevation_z + 0.12 + (idx_b % 4) * 0.34
                    bid = _unique_id(f"wall_rubble_{ev.event_id}_{idx_b}")
                    mass = round(max(1.5, bsx * bsy * bsz * 1650.0 * 0.35), 2)
                    imp_in = mass * rng.uniform(1.0, 2.4) * inward
                    prov = {
                        "source_world_id": intact_spec.meta.world_id,
                        "source_structure": f"Room_{room.room_id}/Wall",
                        "source_material": room.wall_material,
                        "event_id": ev.event_id,
                        "mechanism": "wall_breach_debris",
                    }
                    out.props.append(
                        PropSpec(
                            prop_id=bid,
                            room_id=room.room_id,
                            category=deb_cat,
                            placement="explicit",
                            pose_xyz_yaw=(round(bx, 3), round(by, 3), round(bz, 3), rng.uniform(-1.5, 1.5)),
                            physics_mode="dynamic_pushable",
                            mass_kg=mass,
                            attributes={
                                "procedural": True,
                                "material_hint": deb_mat,
                                "size_xyz": [bsx, bsy, bsz],
                                "allow_overlap": True,
                                "tilt_deg": [round(rng.uniform(-18, 18), 1), round(rng.uniform(-18, 18), 1)],
                                "bake_impulse_Ns": [
                                    round(0.0 if wk == 0 else imp_in, 3),
                                    round(imp_in if wk == 0 else 0.0, 3),
                                    -1.2,
                                ],
                                "provenance": prov,
                            },
                        )
                    )
                    baked_body_ids.add(bid)
                    provenance_ledger[bid] = prov
                    idx_b += 1

                # If room has an exterior window, fan glass shards inward from it
                win_op = next(
                    (o for o in out.structure.openings if "exterior" in o.connects and room.room_id in o.connects),
                    None,
                )
                if win_op is not None:
                    wx, wy = win_op.center_xy
                    vin_x, vin_y = rcx - wx, rcy - wy
                    vd = max(math.hypot(vin_x, vin_y), 1e-4)
                    vin_x, vin_y = vin_x / vd, vin_y / vd
                    for gi in range(6):
                        gid = _unique_id(f"glass_shard_{ev.event_id}_{gi}")
                        gx, gy = _clamp_in_room(
                            room,
                            wx + vin_x * rng.uniform(0.35, 1.35) + rng.uniform(-0.55, 0.55),
                            wy + vin_y * rng.uniform(0.35, 1.35) + rng.uniform(-0.55, 0.55),
                            pad=0.18,
                        )
                        prov = {
                            "source_world_id": intact_spec.meta.world_id,
                            "source_structure": f"Window_{win_op.opening_id}",
                            "event_id": ev.event_id,
                            "mechanism": "window_shatter",
                        }
                        out.props.append(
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
                        baked_body_ids.add(gid)
                        provenance_ledger[gid] = prov

        # ------------------------------------------------------------------
        # 4. Slanted Structural Slab / Bridge (D4)
        # ------------------------------------------------------------------
        if do_slab:
            # Place a support concrete block + large tilted concrete slab leaning over it to create a 3D ramp & crawl cavity
            sx, sy = _clamp_in_room(room, rcx + sdx * 0.35, rcy + sdy * 0.35, pad=1.05)
            fulcrum_id = _unique_id(f"slab_fulcrum_{ev.event_id}")
            slab_id = _unique_id(f"slanted_slab_{ev.event_id}")
            prov_f = {
                "source_world_id": intact_spec.meta.world_id,
                "source_structure": f"Room_{room.room_id}/Beam",
                "event_id": ev.event_id,
                "mechanism": "slanted_slab_collapse",
            }
            out.props.append(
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
            out.props.append(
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
            baked_body_ids.add(slab_id)
            provenance_ledger[fulcrum_id] = prov_f
            provenance_ledger[slab_id] = prov_f

        # ------------------------------------------------------------------
        # 5. Topology-Coupled Secondary Hazards (D5): Smoke BFS + Flicker + Wet Floor
        # ------------------------------------------------------------------
        if do_hazards:
            # Smoke in epicenter room + attenuated propagation through doorways ONLY (1 hop)
            (x0, y0), (x1, y1) = room.bounds_xy
            primary_zone = SmokeDustZoneSpec(
                zone_id=f"causal_smoke_{ev.event_id}_{room.room_id}",
                center_xyz=(round(rcx, 3), round(rcy, 3), round(rz + 1.1, 3)),
                scale_xyz=(round(min(4.8, (x1 - x0) * 0.8), 3), round(min(4.8, (y1 - y0) * 0.8), 3), 2.2),
                density=round(0.45 + 0.25 * ev.intensity, 3),
                depth_beta=0.40,
            )
            out.disturbances.smoke_dust.append(primary_zone)
            secondary_hazards.append(
                {
                    "event_id": ev.event_id,
                    "kind": "smoke_origin",
                    "room_id": room.room_id,
                    "zone_id": primary_zone.zone_id,
                    "density": primary_zone.density,
                }
            )
            if room.room_id not in out.disturbances.lighting.flicker_rooms:
                out.disturbances.lighting.flicker_rooms.append(room.room_id)
            for nb_id, op in open_adj.get(room.room_id, [])[:2]:
                nb = rooms_by_id[nb_id]
                ox, oy = op.center_xy
                spread_zone = SmokeDustZoneSpec(
                    zone_id=f"causal_smoke_spread_{ev.event_id}_{nb_id}",
                    center_xyz=(round(ox, 3), round(oy, 3), round(nb.elevation_z + 1.0, 3)),
                    scale_xyz=(3.0, 3.0, 2.0),
                    density=round(primary_zone.density * 0.55, 3),
                    depth_beta=0.25,
                )
                out.disturbances.smoke_dust.append(spread_zone)
                if nb_id not in out.disturbances.lighting.flicker_rooms:
                    out.disturbances.lighting.flicker_rooms.append(nb_id)
                secondary_hazards.append(
                    {
                        "event_id": ev.event_id,
                        "kind": "smoke_doorway_propagation",
                        "from_room": room.room_id,
                        "to_room": nb_id,
                        "via_opening": op.opening_id,
                        "density": spread_zone.density,
                    }
                )
                # Coupled wet floor spill from doorway into adjacent corridor
                wet_ev = PhysicsForceSpec(
                    event_id=f"causal_leak_{ev.event_id}_{op.opening_id}",
                    kind="friction_patch",
                    bounds_xy=((round(ox - 1.2, 3), round(oy - 1.2, 3)), (round(ox + 1.2, 3), round(oy + 1.2, 3))),
                    friction_static=0.22,
                    friction_dynamic=0.18,
                )
                out.disturbances.physics_forces.append(wet_ev)
                secondary_hazards.append(
                    {
                        "event_id": ev.event_id,
                        "kind": "water_leak_slippery_patch",
                        "origin_room": room.room_id,
                        "via_opening": op.opening_id,
                        "friction_static": 0.22,
                    }
                )

        # ------------------------------------------------------------------
        # 6. Metastable Secondary Drop Trigger (D6)
        # ------------------------------------------------------------------
        if do_drop:
            dx, dy = _clamp_in_room(room, rcx, rcy, pad=0.75)
            z_hang = round(room.elevation_z + room.ceiling_height - 0.42, 3)
            for di in range(2):
                drop_id = _unique_id(f"metastable_drop_{ev.event_id}_{di}")
                px_d = round(dx + (di - 0.5) * 0.55, 3)
                py_d = round(dy + (0.25 if di == 0 else -0.25), 3)
                prov_d = {
                    "source_world_id": intact_spec.meta.world_id,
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
                out.props.append(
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
                metastable_drops.append(drop_meta)
                provenance_ledger[drop_id] = prov_d

        # ------------------------------------------------------------------
        # 7. Cross-Floor Slab Punch-Through Collapse (D7)
        # ------------------------------------------------------------------
        if do_slab_breach:
            upper_rm: RoomSpec | None = None
            lower_rm: RoomSpec | None = None
            if room.floor_index >= 1:
                upper_rm = room
                # Find overlapping room directly below on floor_index - 1
                (ux0, uy0), (ux1, uy1) = upper_rm.bounds_xy
                best_ov = 0.0
                for cand in out.structure.rooms:
                    if cand.floor_index != upper_rm.floor_index - 1 or cand.room_type in ("stairwell",):
                        continue
                    (lx0, ly0), (lx1, ly1) = cand.bounds_xy
                    ov = max(0.0, min(ux1, lx1) - max(ux0, lx0)) * max(0.0, min(uy1, ly1) - max(uy0, ly0))
                    if ov > best_ov:
                        best_ov = ov
                        lower_rm = cand
            else:
                lower_rm = room
                (lx0, ly0), (lx1, ly1) = lower_rm.bounds_xy
                best_ov = 0.0
                for cand in out.structure.rooms:
                    if cand.floor_index != lower_rm.floor_index + 1 or cand.room_type in ("stairwell",):
                        continue
                    (ux0, uy0), (ux1, uy1) = cand.bounds_xy
                    ov = max(0.0, min(ux1, lx1) - max(ux0, lx0)) * max(0.0, min(uy1, ly1) - max(uy0, ly0))
                    if ov > best_ov:
                        best_ov = ov
                        upper_rm = cand

            if upper_rm is not None and lower_rm is not None:
                (ux0, uy0), (ux1, uy1) = upper_rm.bounds_xy
                (lx0, ly0), (lx1, ly1) = lower_rm.bounds_xy
                ix0, iy0 = max(ux0, lx0) + 0.55, max(uy0, ly0) + 0.55
                ix1, iy1 = min(ux1, lx1) - 0.55, min(uy1, ly1) - 0.55
                if ix1 - ix0 >= 1.2 and iy1 - iy0 >= 1.2:
                    hw = min(2.4, max(1.5, (ix1 - ix0) * 0.62))
                    hd = min(2.2, max(1.4, (iy1 - iy0) * 0.62))

                    # Collect real in-place upper-room props (never relocated when natural_in_place=True)
                    upper_cands = [
                        p
                        for p in out.props
                        if p.room_id == upper_rm.room_id
                        and p.pose_xyz_yaw is not None
                        and not p.attributes.get("locked")
                        and not p.attributes.get("visual_only")
                    ]
                    if ev.select_loaded_slab_zone and upper_cands:
                        # Choose breach center inside the valid overlap region that naturally maximizes real in-place prop overlap
                        best_center = (0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1))
                        best_hits = -1
                        cx_lo = ix0 + hw * 0.5
                        cx_hi = ix1 - hw * 0.5
                        cy_lo = iy0 + hd * 0.5
                        cy_hi = iy1 - hd * 0.5
                        probe_centers = [best_center] + [
                            (
                                max(cx_lo, min(cx_hi, p.pose_xyz_yaw[0])) if cx_lo <= cx_hi else best_center[0],
                                max(cy_lo, min(cy_hi, p.pose_xyz_yaw[1])) if cy_lo <= cy_hi else best_center[1],
                            )
                            for p in upper_cands
                        ]
                        for cand_x, cand_y in probe_centers:
                            hx0, hx1 = cand_x - hw * 0.5, cand_x + hw * 0.5
                            hy0, hy1 = cand_y - hd * 0.5, cand_y + hd * 0.5
                            hits = sum(
                                1
                                for p in upper_cands
                                if hx0 - 0.20 <= p.pose_xyz_yaw[0] <= hx1 + 0.20
                                and hy0 - 0.20 <= p.pose_xyz_yaw[1] <= hy1 + 0.20
                            )
                            if hits > best_hits:
                                best_hits = hits
                                best_center = (cand_x, cand_y)
                        hcx, hcy = best_center
                    else:
                        hcx, hcy = 0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1)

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

                    # Release ONLY props whose real in-place footprint/support intersects the breach zone (+ their support descendants)
                    selected_upper_ids: set[str] = set()
                    selected_upper: list[PropSpec] = []
                    for p in upper_cands:
                        px, py, _, _ = p.pose_xyz_yaw
                        sx, sy, _ = _prop_size(p)
                        # Foot/support intersection with breach hole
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
                            for desc_id in _all_descendants(p.prop_id, support_children):
                                if desc_id not in selected_upper_ids and desc_id in props_by_id:
                                    selected_upper_ids.add(desc_id)
                                    selected_upper.append(props_by_id[desc_id])

                    # Legacy demo mode only if caller explicitly sets natural_in_place=False
                    relocated_count = 0
                    if not ev.natural_in_place and len(selected_upper) < 4:
                        upper_cands.sort(
                            key=lambda p: math.hypot(p.pose_xyz_yaw[0] - hcx, p.pose_xyz_yaw[1] - hcy)
                        )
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
                            "source_world_id": intact_spec.meta.world_id,
                            "source_prop_id": prop.prop_id,
                            "origin_room_id": upper_rm.room_id,
                            "origin_floor": upper_rm.floor_index,
                            "former_supported_by": former_parent,
                            "event_id": ev.event_id,
                            "mechanism": "cross_floor_slab_collapse",
                            "natural_in_place": ev.natural_in_place,
                        }
                        baked_body_ids.add(prop.prop_id)
                        provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

                    # Also include dynamic props in lower_rm under the impact zone so falling debris pushes & settles them cleanly
                    for prop in out.props:
                        if (
                            prop.room_id == lower_rm.room_id
                            and prop.physics_mode == "dynamic_pushable"
                            and prop.pose_xyz_yaw is not None
                        ):
                            px, py, _, _ = prop.pose_xyz_yaw
                            if (
                                hole_xy[0][0] - 1.0 <= px <= hole_xy[1][0] + 1.0
                                and hole_xy[0][1] - 1.0 <= py <= hole_xy[1][1] + 1.0
                            ):
                                prop.attributes["allow_overlap"] = True
                                prop.attributes["freeze_after_bake"] = True
                                prop.attributes["bake_batch"] = 0
                                prop.attributes["provenance"] = {
                                    "source_world_id": intact_spec.meta.world_id,
                                    "source_prop_id": prop.prop_id,
                                    "origin_room_id": lower_rm.room_id,
                                    "origin_floor": lower_rm.floor_index,
                                    "event_id": ev.event_id,
                                    "mechanism": "displaced_by_falling_floor_debris",
                                }
                                baked_body_ids.add(prop.prop_id)
                                provenance_ledger[prop.prop_id] = prop.attributes["provenance"]

                    # Explicit volume-accounted concrete slab chunks (Voronoi jagged slabs + rebar + multi-scale debris)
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
                        cid = _unique_id(f"d7_slab_chunk_{ev.event_id}_{ci}")
                        c_rng = entity_rng(ev.seed, "d7_slab_chunk", f"{ev.event_id}:{ci}")
                        is_large = ci < 4
                        if voronoi_chunks is not None:
                            vc = voronoi_chunks[ci]
                            cx_c, cy_c = vc["center_xy"]
                            csx, csy, csz = vc["size_xyz"]
                            chunk_vol = vc["volume_m3"]
                            chunk_mass = vc["mass_kg"]
                            vpoly = vc["local_poly_xy"]
                        else:
                            cx_c = round(hcx + c_rng.uniform(-hw * 0.36, hw * 0.36), 3)
                            cy_c = round(hcy + c_rng.uniform(-hd * 0.36, hd * 0.36), 3)
                            csx = round(c_rng.uniform(0.45, 0.72) if is_large else c_rng.uniform(0.18, 0.34), 3)
                            csy = round(c_rng.uniform(0.38, 0.62) if is_large else c_rng.uniform(0.16, 0.30), 3)
                            csz = round(c_rng.uniform(0.12, 0.16) if is_large else c_rng.uniform(0.08, 0.13), 3)
                            chunk_vol = csx * csy * csz
                            chunk_mass = round(16.0 if is_large else 3.5, 2)
                            vpoly = None
                        cz_c = round(upper_rm.elevation_z - 0.10 - ci * 0.10, 3)
                        if is_large:
                            large_vol += chunk_vol
                        else:
                            fine_vol += chunk_vol
                        prov_c = {
                            "source_world_id": intact_spec.meta.world_id,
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
                            "material_hint": "concrete_rubble" if (ci % 3 != 2) else "brick_rubble",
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
                        out.props.append(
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
                        baked_body_ids.add(cid)
                        provenance_ledger[cid] = prov_c

                    # v0.2 W3: Multi-scale rebar fragments & fine shattered glass shards on lower impact floor
                    if ev.fracture_style == "voronoi":
                        for ri in range(3):
                            rid_rebar = _unique_id(f"d7_rebar_{ev.event_id}_{ri}")
                            r_rng = entity_rng(ev.seed, "d7_rebar", f"{ev.event_id}:{ri}")
                            rx_r = round(hcx + r_rng.uniform(-hw * 0.42, hw * 0.42), 3)
                            ry_r = round(hcy + r_rng.uniform(-hd * 0.42, hd * 0.42), 3)
                            prov_r = {
                                "source_world_id": intact_spec.meta.world_id,
                                "source_structure": f"Room_{upper_rm.room_id}/FloorSlabRebar",
                                "origin_room_id": upper_rm.room_id,
                                "origin_floor": upper_rm.floor_index,
                                "event_id": ev.event_id,
                                "mechanism": "exposed_rebar_debris",
                            }
                            out.props.append(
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
                            provenance_ledger[rid_rebar] = prov_r
                        for gi in range(4):
                            gid_sh = _unique_id(f"d7_glass_{ev.event_id}_{gi}")
                            g_rng = entity_rng(ev.seed, "d7_glass", f"{ev.event_id}:{gi}")
                            gx_s = round(hcx + g_rng.uniform(-hw * 0.55, hw * 0.55), 3)
                            gy_s = round(hcy + g_rng.uniform(-hd * 0.55, hd * 0.55), 3)
                            out.props.append(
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

                    structural_changes.append(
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

                    # Dynamic smoke diffusion field originating in lower impact room (propagates through open doors!)
                    out.disturbances.spatial_fields.append(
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

                    # Dust cloud at impact zone in lower room
                    out.disturbances.smoke_dust.append(
                        SmokeDustZoneSpec(
                            zone_id=f"d7_dust_{ev.event_id}_{lower_rm.room_id}",
                            center_xyz=(round(hcx, 3), round(hcy, 3), round(lower_rm.elevation_z + 1.1, 3)),
                            scale_xyz=(round(hw + 1.4, 3), round(hd + 1.4, 3), 2.2),
                            density=0.52,
                            depth_beta=0.35,
                        )
                    )
                    secondary_hazards.append(
                        {
                            "event_id": ev.event_id,
                            "kind": "collapse_dust_plume",
                            "room_id": lower_rm.room_id,
                        }
                    )

        # ------------------------------------------------------------------
        # 8. Vertical Core Blockage + Elevator Jam + Shaft Chimney Smoke (D8)
        # ------------------------------------------------------------------
        if do_vertical_block:
            stair_f0 = next(
                (r for r in out.structure.rooms if r.room_type == "stairwell" and r.floor_index == 0),
                room,
            )
            (sx0, sy0), (sx1, sy1) = stair_f0.bounds_xy
            scx = 0.5 * (sx0 + sx1)
            scy = sy0 + 0.85
            # Drop heavy concrete collapse lintels + rubble across stairwell entry & first flight
            for bi in range(6):
                bid = _unique_id(f"d8_stair_rubble_{ev.event_id}_{bi}")
                bx = round(scx + (bi % 3 - 1) * 0.72, 3)
                by = round(scy + (bi // 3) * 0.55, 3)
                bz = round(stair_f0.elevation_z + 0.35 + bi * 0.16, 3)
                bsx = round(1.15 if bi < 3 else rng.uniform(0.65, 0.95), 3)
                bsy = round(0.75 if bi < 3 else rng.uniform(0.55, 0.85), 3)
                bsz = round(0.52 if bi < 3 else rng.uniform(0.38, 0.58), 3)
                prov_b = {
                    "source_world_id": intact_spec.meta.world_id,
                    "source_structure": f"Room_{stair_f0.room_id}/StairwellCore",
                    "event_id": ev.event_id,
                    "mechanism": "vertical_core_stair_collapse",
                    "material_prior": "concrete",
                }
                out.props.append(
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
                baked_body_ids.add(bid)
                provenance_ledger[bid] = prov_b

            for tr in out.structure.elevation_transitions:
                if tr.from_room == stair_f0.room_id:
                    structural_changes.append(
                        {
                            "event_id": ev.event_id,
                            "kind": "stairwell_blocked",
                            "transition_id": tr.transition_id,
                            "room_id": stair_f0.room_id,
                        }
                    )

            # Jam every elevator core half-open on floor 0 & propagate vertical chimney smoke
            for ev_core in getattr(out.structure, "elevators", ()):
                ev_core.fault_mode = "jammed_half_open"
                ev_core.fault_floor = 0
                structural_changes.append(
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
                    rm_f = rooms_by_id.get(rid) if rid else None
                    fz = rm_f.elevation_z if rm_f else fl * 3.2
                    dens = round(0.62 * (0.78**idx_f), 3)
                    out.disturbances.smoke_dust.append(
                        SmokeDustZoneSpec(
                            zone_id=f"d8_chimney_{ev.event_id}_f{fl}",
                            center_xyz=(round(ecx, 3), round(ey0 - 0.7, 3), round(fz + 1.3, 3)),
                            scale_xyz=(3.2, 2.6, 2.3),
                            density=dens,
                            depth_beta=round(dens * 0.65, 3),
                        )
                    )
                    if rid and rid not in out.disturbances.lighting.flicker_rooms:
                        out.disturbances.lighting.flicker_rooms.append(rid)
                    secondary_hazards.append(
                        {
                            "event_id": ev.event_id,
                            "kind": "shaft_chimney_smoke",
                            "elevator_id": ev_core.elevator_id,
                            "floor_index": fl,
                            "density": dens,
                        }
                    )

    causal_plan = {
        "source_world_id": intact_spec.meta.world_id,
        "target_world_id": out.meta.world_id,
        "events": [e.model_dump(mode="json") for e in events],
        "baked_body_ids": sorted(baked_body_ids),
        "structural_changes": structural_changes,
        "secondary_hazards": secondary_hazards,
        "metastable_drops": metastable_drops,
        "provenance": provenance_ledger,
    }
    return out, causal_plan
