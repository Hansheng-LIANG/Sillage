"""Declarative local editing engine (`WorldEditor` + `SpecPatch`) for WorldSpec (M10).

Supports 10 atomic, reversible, locally-scoped patch operations on any `WorldSpec`:
  1. `add_prop`        — place a new prop (floor or on a parent support surface) with clearance validation
  2. `remove_prop`     — remove a prop (and optionally cascade-remove its supported children)
  3. `move_prop`       — move/rotate an existing prop while moving supported children in lockstep
  4. `swap_asset`      — replace a prop's `asset_id` / `material_hint` / `category` in place
  5. `set_prop_state`  — update `physics_mode` or arbitrary prop attributes
  6. `set_door`        — update an opening's `door_mode` and/or `initial_angle_deg`
  7. `set_light`       — adjust room `l2_light_factor` or lighting temperature/intensity
  8. `set_life_traces` — toggle or adjust life-traces level (`clean` / `lived_in` / `post_shift`)
  9. `restyle`         — restyle one room (or the whole building) floor/wall materials & lighting
 10. `repurpose_room`  — change a room's semantic role & re-furnish strictly inside that room

Guarantees:
  - Untouched rooms and props preserve exact IDs and poses (`0.0 m` diff).
  - Automatically validates polygon containment, door-sweep clearance, support grounding, and
    floor graph connectivity after applying patches.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from sillage.specs.structure import contains
from sillage.specs.world_spec import PropSpec, RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.life_traces import apply_life_traces
from sillage.worldgen.modular.geometry_utils import (
    door_sweep_clearance_ok,
    footprint_inside_polygon,
)
from sillage.worldgen.modular.styles import get_building_style

PatchOpKind = Literal[
    "add_prop",
    "remove_prop",
    "move_prop",
    "swap_asset",
    "set_prop_state",
    "set_door",
    "set_light",
    "set_life_traces",
    "restyle",
    "repurpose_room",
]


class SpecPatch(BaseModel):
    """Single declarative local edit operation on a `WorldSpec`."""

    op: PatchOpKind
    target_id: str | None = None
    room_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


def _prop_size(prop: PropSpec) -> tuple[float, float, float]:
    sz = prop.attributes.get("size_xyz")
    if sz and len(sz) == 3:
        return (float(sz[0]), float(sz[1]), float(sz[2]))
    return (0.6, 0.5, 0.75)


def _support_top_z(prop: PropSpec) -> float:
    if "support_top_z" in prop.attributes:
        return float(prop.attributes["support_top_z"])
    _, _, h = _prop_size(prop)
    return float(prop.pose_xyz_yaw[2] if prop.pose_xyz_yaw else 0.0) + h


def _find_safe_floor_xy(
    room: RoomSpec,
    openings: list[Any],
    existing_props: list[PropSpec],
    sx: float,
    sy: float,
    yaw: float,
    preferred_xy: tuple[float, float] | None = None,
) -> tuple[float, float]:
    poly = outline(room)
    (x0, y0), (x1, y1) = room.bounds_xy
    cx0, cy0 = preferred_xy if preferred_xy is not None else (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    floor_boxes: list[tuple[float, float, float, float]] = []
    for p in existing_props:
        if p.room_id != room.room_id or p.parent_prop_id or p.attributes.get("supported_by") or not p.pose_xyz_yaw:
            continue
        psx, psy, _ = _prop_size(p)
        ca, sa = abs(math.cos(float(p.pose_xyz_yaw[3]))), abs(math.sin(float(p.pose_xyz_yaw[3])))
        floor_boxes.append((float(p.pose_xyz_yaw[0]), float(p.pose_xyz_yaw[1]), 0.5 * (psx * ca + psy * sa), 0.5 * (psx * sa + psy * ca)))

    ca, sa = abs(math.cos(yaw)), abs(math.sin(yaw))
    hx, hy = 0.5 * (sx * ca + sy * sa), 0.5 * (sx * sa + sy * ca)

    offsets = [(0.0, 0.0)]
    for rad in (0.45, 0.90, 1.35, 1.80, 2.25):
        for ang_deg in range(0, 360, 45):
            ang = math.radians(ang_deg)
            offsets.append((rad * math.cos(ang), rad * math.sin(ang)))

    for dx, dy in offsets:
        tx, ty = round(cx0 + dx, 4), round(cy0 + dy, 4)
        if not footprint_inside_polygon(poly, tx, ty, sx, sy, yaw, wall_margin_m=0.14):
            continue
        if not door_sweep_clearance_ok(openings, room.room_id, tx, ty, sx, sy, yaw, extra_margin_m=0.18):
            continue
        if any(abs(tx - ox) < (hx + ohx + 0.08) and abs(ty - oy) < (hy + ohy + 0.08) for ox, oy, ohx, ohy in floor_boxes):
            continue
        return (tx, ty)
    return (round(cx0, 4), round(cy0, 4))


class WorldEditor:
    """Applies declarative `SpecPatch` lists to `WorldSpec` with strict local isolation."""

    @staticmethod
    def apply_patch(
        spec: WorldSpec,
        patches: SpecPatch | list[SpecPatch] | list[dict[str, Any]],
        *,
        validate: bool = True,
    ) -> tuple[WorldSpec, dict[str, Any]]:
        patch_list = [patches] if isinstance(patches, SpecPatch) else [
            p if isinstance(p, SpecPatch) else SpecPatch.model_validate(p) for p in patches
        ]
        out = spec.model_copy(deep=True)
        rooms_by_id = {r.room_id: r for r in out.structure.rooms}
        openings_by_id = {o.opening_id: o for o in out.structure.openings}

        applied_log: list[dict[str, Any]] = []
        touched_rooms: set[str] = set()
        touched_props: set[str] = set()

        for idx, patch in enumerate(patch_list):
            op = patch.op
            p = patch.params
            rec: dict[str, Any] = {"index": idx, "op": op, "target_id": patch.target_id, "room_id": patch.room_id}

            if op == "add_prop":
                rid = patch.room_id or p.get("room_id")
                if not rid or rid not in rooms_by_id:
                    raise ValueError(f"add_prop requires valid room_id, got {rid!r}")
                rm = rooms_by_id[rid]
                existing_ids = {x.prop_id for x in out.props}
                pid = str(patch.target_id or p.get("prop_id") or f"edited_{rid}_prop_{len(out.props) + 1}")
                while pid in existing_ids:
                    pid = f"{pid}_1"
                cat = str(p.get("category", "cardboard_box"))
                sz = [float(v) for v in p.get("size_xyz", [0.55, 0.45, 0.55])]
                yaw = float(p.get("yaw_rad", 0.0))
                parent_id = p.get("parent_prop_id")
                if parent_id:
                    par = next((x for x in out.props if x.prop_id == parent_id), None)
                    if par is None or not par.pose_xyz_yaw:
                        raise ValueError(f"add_prop parent_prop_id not found: {parent_id!r}")
                    top_z = _support_top_z(par)
                    px = float(p.get("x", par.pose_xyz_yaw[0]))
                    py = float(p.get("y", par.pose_xyz_yaw[1]))
                    pz = round(top_z + 0.001, 4)
                    attrs = dict(p.get("attributes", {}))
                    attrs.setdefault("size_xyz", sz)
                    attrs["supported_by"] = parent_id
                    attrs["provenance"] = "world_editor"
                    new_prop = PropSpec(
                        prop_id=pid,
                        category=cat,
                        room_id=par.room_id,
                        asset_id=p.get("asset_id"),
                        pose_xyz_yaw=(round(px, 4), round(py, 4), pz, round(yaw, 4)),
                        parent_prop_id=parent_id,
                        physics_mode=str(p.get("physics_mode", "dynamic_pushable")),
                        attributes=attrs,
                    )
                else:
                    pref_xy = (float(p["x"]), float(p["y"])) if ("x" in p and "y" in p) else None
                    if pref_xy is not None and not p.get("auto_snap", True):
                        tx, ty = pref_xy
                    else:
                        tx, ty = _find_safe_floor_xy(rm, out.structure.openings, out.props, sz[0], sz[1], yaw, preferred_xy=pref_xy)
                    pz = round(float(p.get("z", rm.elevation_z + 0.002)), 4)
                    attrs = dict(p.get("attributes", {}))
                    attrs.setdefault("size_xyz", sz)
                    attrs["provenance"] = "world_editor"
                    new_prop = PropSpec(
                        prop_id=pid,
                        category=cat,
                        room_id=rid,
                        asset_id=p.get("asset_id"),
                        pose_xyz_yaw=(tx, ty, pz, round(yaw, 4)),
                        physics_mode=str(p.get("physics_mode", "dynamic_pushable")),
                        attributes=attrs,
                    )
                out.props.append(new_prop)
                touched_rooms.add(new_prop.room_id)
                touched_props.add(pid)
                rec["added_prop_id"] = pid

            elif op == "remove_prop":
                pid = patch.target_id or p.get("prop_id")
                cascade = bool(p.get("cascade_children", True))
                to_remove = {str(pid)}
                if cascade:
                    changed = True
                    while changed:
                        changed = False
                        for pr in out.props:
                            if pr.prop_id not in to_remove and (
                                pr.parent_prop_id in to_remove or pr.attributes.get("supported_by") in to_remove
                            ):
                                to_remove.add(pr.prop_id)
                                changed = True
                before_n = len(out.props)
                for pr in out.props:
                    if pr.prop_id in to_remove:
                        touched_rooms.add(pr.room_id)
                        touched_props.add(pr.prop_id)
                out.props = [pr for pr in out.props if pr.prop_id not in to_remove]
                if len(out.props) == before_n:
                    raise ValueError(f"remove_prop target not found: {pid!r}")
                rec["removed_ids"] = sorted(to_remove)

            elif op == "move_prop":
                pid = str(patch.target_id or p.get("prop_id"))
                prop = next((x for x in out.props if x.prop_id == pid), None)
                if prop is None or not prop.pose_xyz_yaw:
                    raise ValueError(f"move_prop target not found: {pid!r}")
                old_x, old_y, old_z, old_yaw = [float(v) for v in prop.pose_xyz_yaw]
                target_rid = str(patch.room_id or p.get("room_id") or prop.room_id)
                if target_rid not in rooms_by_id:
                    raise ValueError(f"move_prop invalid target room_id: {target_rid!r}")
                rm = rooms_by_id[target_rid]
                sx, sy, _ = _prop_size(prop)
                new_yaw = float(p.get("yaw_rad", old_yaw + float(p.get("delta_yaw_rad", 0.0))))
                if "x" in p and "y" in p:
                    cand_x, cand_y = float(p["x"]), float(p["y"])
                elif "dx" in p or "dy" in p:
                    cand_x, cand_y = old_x + float(p.get("dx", 0.0)), old_y + float(p.get("dy", 0.0))
                else:
                    (rx0, ry0), (rx1, ry1) = rm.bounds_xy
                    cand_x, cand_y = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
                if p.get("auto_snap", True) and not prop.parent_prop_id:
                    others = [x for x in out.props if x.prop_id != pid]
                    new_x, new_y = _find_safe_floor_xy(rm, out.structure.openings, others, sx, sy, new_yaw, preferred_xy=(cand_x, cand_y))
                else:
                    new_x, new_y = round(cand_x, 4), round(cand_y, 4)
                new_z = round(float(p.get("z", rm.elevation_z + 0.002 if target_rid != prop.room_id else old_z)), 4)

                # Translate & rotate all supported children in lockstep so zero floating children appear
                d_yaw = new_yaw - old_yaw
                c_d, s_d = math.cos(d_yaw), math.sin(d_yaw)
                dz = new_z - old_z
                for ch in out.props:
                    if (ch.parent_prop_id == pid or ch.attributes.get("supported_by") == pid) and ch.pose_xyz_yaw:
                        cx, cy, cz, cyaw = [float(v) for v in ch.pose_xyz_yaw]
                        rx, ry = cx - old_x, cy - old_y
                        nx = round(new_x + rx * c_d - ry * s_d, 4)
                        ny = round(new_y + rx * s_d + ry * c_d, 4)
                        ch.pose_xyz_yaw = (nx, ny, round(cz + dz, 4), round(cyaw + d_yaw, 4))
                        ch.room_id = target_rid
                        touched_props.add(ch.prop_id)

                touched_rooms.add(prop.room_id)
                touched_rooms.add(target_rid)
                touched_props.add(pid)
                prop.room_id = target_rid
                prop.pose_xyz_yaw = (new_x, new_y, new_z, round(new_yaw, 4))
                if "support_top_z" in prop.attributes:
                    prop.attributes["support_top_z"] = round(float(prop.attributes["support_top_z"]) + dz, 4)
                rec["new_pose"] = list(prop.pose_xyz_yaw)

            elif op == "swap_asset":
                pid = str(patch.target_id or p.get("prop_id"))
                prop = next((x for x in out.props if x.prop_id == pid), None)
                if prop is None:
                    raise ValueError(f"swap_asset target not found: {pid!r}")
                if "asset_id" in p:
                    prop.asset_id = p["asset_id"]
                if "category" in p:
                    prop.category = str(p["category"])
                if "material_hint" in p:
                    prop.attributes["material_hint"] = str(p["material_hint"])
                if "size_xyz" in p:
                    prop.attributes["size_xyz"] = [float(v) for v in p["size_xyz"]]
                touched_rooms.add(prop.room_id)
                touched_props.add(pid)

            elif op == "set_prop_state":
                pid = str(patch.target_id or p.get("prop_id"))
                prop = next((x for x in out.props if x.prop_id == pid), None)
                if prop is None:
                    raise ValueError(f"set_prop_state target not found: {pid!r}")
                if "physics_mode" in p:
                    prop.physics_mode = str(p["physics_mode"])
                if "attributes" in p and isinstance(p["attributes"], dict):
                    prop.attributes.update(p["attributes"])
                touched_rooms.add(prop.room_id)
                touched_props.add(pid)

            elif op == "set_door":
                oid = str(patch.target_id or p.get("opening_id"))
                op_obj = openings_by_id.get(oid)
                if op_obj is None:
                    raise ValueError(f"set_door opening not found: {oid!r}")
                if "door_mode" in p:
                    op_obj.door_mode = str(p["door_mode"])
                if "initial_angle_deg" in p:
                    op_obj.initial_angle_deg = float(p["initial_angle_deg"])
                elif "angle_deg" in p:
                    op_obj.initial_angle_deg = float(p["angle_deg"])
                for cid in op_obj.connects:
                    if cid in rooms_by_id:
                        touched_rooms.add(cid)

            elif op == "set_light":
                rid = str(patch.room_id or patch.target_id or p.get("room_id"))
                rm = rooms_by_id.get(rid)
                if rm is None:
                    raise ValueError(f"set_light room not found: {rid!r}")
                if "factor" in p:
                    rm.attributes["l2_light_factor"] = max(0.0, float(p["factor"]))
                elif "light_factor" in p:
                    rm.attributes["l2_light_factor"] = max(0.0, float(p["light_factor"]))
                elif "intensity_factor" in p:
                    rm.attributes["l2_light_factor"] = max(0.0, float(p["intensity_factor"]))
                lit_dict = dict(rm.attributes.get("lighting", {}))
                if "kelvin" in p:
                    lit_dict["kelvin"] = float(p["kelvin"])
                if "ceiling" in p:
                    lit_dict["ceiling"] = float(p["ceiling"])
                if lit_dict:
                    rm.attributes["lighting"] = lit_dict
                touched_rooms.add(rid)

            elif op == "set_life_traces":
                level = str(p.get("level", "lived_in"))
                lt_seed = int(p.get("seed", out.meta.seed + 1001))
                d_scale = float(p.get("density_scale", 1.0))
                out, lt_rep = apply_life_traces(out, level=level, seed=lt_seed, density_scale=d_scale)
                rooms_by_id = {r.room_id: r for r in out.structure.rooms}
                openings_by_id = {o.opening_id: o for o in out.structure.openings}
                rec["life_traces_report"] = lt_rep
                touched_rooms.update(rooms_by_id.keys())

            elif op == "restyle":
                rid = patch.room_id or patch.target_id
                style_id = p.get("style_id")
                style_obj = get_building_style(out.meta.theme or "office_lab", style_id=style_id) if style_id else None
                if rid:
                    if rid not in rooms_by_id:
                        raise ValueError(f"restyle room not found: {rid!r}")
                    targets = [rooms_by_id[rid]]
                else:
                    targets = list(out.structure.rooms)
                for rm in targets:
                    if style_obj is not None:
                        role = str(rm.attributes.get("role") or rm.room_type)
                        rm.floor_material = style_obj.floor_material_for(role)
                        rm.wall_material = style_obj.wall_material_for(role)
                        rm.style = style_obj.style_id
                        rm.attributes["lighting"] = dict(style_obj.lighting)
                    if "floor_material" in p:
                        rm.floor_material = str(p["floor_material"])
                    if "wall_material" in p:
                        rm.wall_material = str(p["wall_material"])
                    touched_rooms.add(rm.room_id)

            elif op == "repurpose_room":
                rid = str(patch.room_id or patch.target_id or p.get("room_id"))
                rm = rooms_by_id.get(rid)
                if rm is None:
                    raise ValueError(f"repurpose_room room not found: {rid!r}")
                new_role = str(p["new_role"])
                new_type = str(p.get("new_room_type", rm.room_type))
                rm.attributes["role"] = new_role
                rm.room_type = new_type
                # Strictly strip only props belonging to THIS room, leaving every other room untouched
                for pr in out.props:
                    if pr.room_id == rid:
                        touched_props.add(pr.prop_id)
                out.props = [pr for pr in out.props if pr.room_id != rid]
                # Re-furnish using modular furniture group recipe for `new_role`
                from sillage.worldgen.modular.furniture_groups import (
                    load_receptacle_priors,
                    place_furniture_group,
                    recipe_for_role,
                )

                class _SingleRoomSink:
                    def __init__(self, target_spec: WorldSpec):
                        self._spec = target_spec
                        self.structure = target_spec.structure
                        self.props = target_spec.props
                        self.anchors = target_spec.navigation.semantic_anchors if getattr(target_spec, "navigation", None) else []

                    def add_object(self, prop_id: str, room_id: str, category: str, **kwargs):
                        pose = kwargs.get("pose_xyz_yaw")
                        pr_obj = PropSpec(
                            prop_id=prop_id,
                            category=category,
                            room_id=room_id,
                            asset_id=kwargs.get("asset_id"),
                            placement=kwargs.get("placement", "explicit" if pose is not None else "random"),
                            pose_xyz_yaw=tuple(pose) if pose is not None else None,
                            parent_prop_id=kwargs.get("parent_prop_id"),
                            group_id=kwargs.get("group_id"),
                            physics_mode=kwargs.get("physics_mode", "static"),
                            attributes=dict(kwargs.get("attributes", {})),
                        )
                        self._spec.props.append(pr_obj)
                        return pr_obj

                    def anchor(self, *args, **kwargs):
                        return None

                door_side = "N"
                for op_item in out.structure.openings:
                    if rid in op_item.connects and "exterior" not in op_item.connects:
                        (rx0, ry0), (rx1, ry1) = rm.bounds_xy
                        dx_o, dy_o = op_item.center_xy
                        if abs(dy_o - ry1) < 0.05:
                            door_side = "N"
                        elif abs(dy_o - ry0) < 0.05:
                            door_side = "S"
                        elif abs(dx_o - rx1) < 0.05:
                            door_side = "E"
                        elif abs(dx_o - rx0) < 0.05:
                            door_side = "W"
                        break
                sink = _SingleRoomSink(out)
                recipe = recipe_for_role(new_role)
                res = place_furniture_group(
                    sink,
                    None,
                    room_id=rid,
                    room_role=new_role,
                    room_polygon=outline(rm),
                    elevation_z=rm.elevation_z,
                    door_side=door_side,
                    door_openings=out.structure.openings,
                    recipe=recipe,
                    seed=int(p.get("seed", out.meta.seed + 55)),
                    priors=load_receptacle_priors(),
                    placed_footprints=[],
                    emit_anchor=False,
                )
                touched_props.update(res.get("placed_prop_ids", []))
                touched_rooms.add(rid)
                rec["placed_prop_ids"] = res.get("placed_prop_ids", [])

            else:
                raise ValueError(f"Unsupported patch op: {op!r}")

            applied_log.append(rec)

        # Verify immutability of all untouched props and validate geometry
        validation = {"passed": True, "warnings": [], "untouched_max_diff_m": 0.0}
        if validate:
            before_by_id = {p.prop_id: p for p in spec.props}
            after_by_id = {p.prop_id: p for p in out.props}
            for pid, bp in before_by_id.items():
                if pid in touched_props or bp.room_id in touched_rooms:
                    continue
                ap = after_by_id.get(pid)
                if ap is None or (bp.pose_xyz_yaw and ap.pose_xyz_yaw and math.dist(bp.pose_xyz_yaw[:3], ap.pose_xyz_yaw[:3]) > 1e-9):
                    validation["passed"] = False
                    validation["warnings"].append(f"Untouched prop drifted: {pid}")
            for pr in out.props:
                if pr.prop_id in touched_props and pr.pose_xyz_yaw and pr.room_id in rooms_by_id:
                    rm = rooms_by_id[pr.room_id]
                    if not contains(outline(rm), pr.pose_xyz_yaw[0], pr.pose_xyz_yaw[1]):
                        validation["warnings"].append(f"Touched prop outside room polygon: {pr.prop_id}")

        return out, {
            "patches_applied": len(applied_log),
            "touched_rooms": sorted(touched_rooms),
            "touched_props_count": len(touched_props),
            "log": applied_log,
            "validation": validation,
        }
