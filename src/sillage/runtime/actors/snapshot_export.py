"""Physics-grounded L2 snapshot exporter (M9).

Separates measured physical transforms (`WorldState.transforms`, measured door angles, exact actor
3D poses/orientations/transit zones) from behavior intentions (`moved_props` commands) so re-opened
L2 OpenUSD layers match runtime snapshots within <= 1 mm and <= 0.5 deg.
"""

from __future__ import annotations

import math
from typing import Any

from sillage.specs.structure import contains
from sillage.specs.world_spec import PhysicsForceSpec, PropSpec, RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline


def _flat16_from_transform_state(state: dict[str, Any]) -> list[float]:
    if "matrix" in state:
        mat = state["matrix"]
        if len(mat) == 4 and isinstance(mat[0], (list, tuple)):
            return [float(mat[r][c]) for r in range(4) for c in range(4)]
        if len(mat) == 16:
            return [float(v) for v in mat]
    if "pose" in state:
        tx, ty, tz, qw, qx, qy, qz = [float(v) for v in state["pose"]]
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy + qw * qz)
        r02 = 2.0 * (qx * qz - qw * qy)
        r10 = 2.0 * (qx * qy - qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz + qw * qx)
        r20 = 2.0 * (qx * qz + qw * qy)
        r21 = 2.0 * (qy * qz - qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        return [
            r00, r01, r02, 0.0,
            r10, r11, r12, 0.0,
            r20, r21, r22, 0.0,
            tx, ty, tz, 1.0,
        ]
    raise KeyError(f"Unsupported transform state: {list(state.keys())}")


def _extract_prop_transforms_by_id(body_transforms: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not body_transforms:
        return out
    for path, state in body_transforms.items():
        if "/Props/" not in path:
            continue
        pid = path.rsplit("/Props/", 1)[1]
        if "/" in pid:
            continue
        out[pid] = {
            "flat16": _flat16_from_transform_state(state),
            "velocity": list(state.get("velocity", [0.0, 0.0, 0.0])),
            "angular": list(state.get("angular", [0.0, 0.0, 0.0])),
        }
    return out


def _resolve_room_for_xyz(rooms: list[RoomSpec], x: float, y: float, z: float) -> RoomSpec | None:
    best: tuple[float, RoomSpec] | None = None
    for r in rooms:
        if not (r.elevation_z - 0.35 <= z <= r.elevation_z + r.ceiling_height + 0.25):
            continue
        if contains(outline(r), x, y):
            cand = (abs(z - r.elevation_z), r)
            if best is None or cand[0] < best[0]:
                best = cand
    return best[1] if best is not None else None


def _resolve_actor_floor_and_transit(
    spec: WorldSpec, x: float, y: float, z: float
) -> tuple[int, str, str | None, int | None, int | None]:
    """Determine accurate floor_index & transit metadata from true 3D `(x, y, z)`."""
    rooms = spec.structure.rooms
    elev_to_floor = sorted({(int(r.floor_index), float(r.elevation_z)) for r in rooms})

    # 1. Check elevator shaft
    for ev in getattr(spec.structure, "elevators", ()):
        (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
        if ex0 - 0.12 <= x <= ex1 + 0.12 and ey0 - 0.12 <= y <= ey1 + 0.12:
            nearest_fl = min(elev_to_floor, key=lambda pair: abs(pair[1] - z))[0] if elev_to_floor else 0
            fls = sorted(ev.floor_indices) if ev.floor_indices else [nearest_fl]
            return nearest_fl, "elevator_shaft", ev.elevator_id, fls[0], fls[-1]

    # 2. Check room containing (x, y, z)
    rm = _resolve_room_for_xyz(rooms, x, y, z)
    if rm is not None:
        if rm.room_type == "stairwell":
            if abs(z - rm.elevation_z) > 0.12:
                # Find matching stair transition spanning z
                for tr in spec.structure.elevation_transitions:
                    rf = next((r for r in rooms if r.room_id == tr.from_room), None)
                    rt = next((r for r in rooms if r.room_id == tr.to_room), None)
                    if rf and rt:
                        zlo, zhi = min(rf.elevation_z, rt.elevation_z), max(rf.elevation_z, rt.elevation_z)
                        if zlo - 0.1 <= z <= zhi + 0.1:
                            nearest_fl = rf.floor_index if abs(z - rf.elevation_z) <= abs(z - rt.elevation_z) else rt.floor_index
                            return nearest_fl, "stairwell_flight", tr.transition_id, rf.floor_index, rt.floor_index
                return rm.floor_index, "stairwell_flight", None, None, None
            return rm.floor_index, "stairwell_landing", None, None, None
        return rm.floor_index, "floor", None, None, None

    # 3. Fallback: nearest floor elevation
    nearest_fl = min(elev_to_floor, key=lambda pair: abs(pair[1] - z))[0] if elev_to_floor else 0
    return nearest_fl, "floor", None, None, None


def export_snapshot_as_world_spec(
    base_spec: WorldSpec,
    behavior_summary: dict[str, Any],
    *,
    actor_states: dict[str, Any] | None = None,
    body_transforms: dict[str, Any] | None = None,
    door_measured_angles_deg: dict[str, float] | None = None,
    sim_time_s: float = 90.0,
    branch_suffix: str = "L2_snapshot",
) -> tuple[WorldSpec, dict[str, Any]]:
    """Extract a self-contained L2 initial-state `WorldSpec` and `L1 -> L2` change ledger.

    When `body_transforms` (from `WorldState.transforms`) is provided, every dynamic prop inherits
    its exact measured 4x4 physical matrix (stored in `baked_matrix`) while behavior commands are
    recorded separately under `l2_commanded_pose_xyz_yaw`. Actuated hinged doors preserve their
    `closed_pushable` hinge with measured angle, and actors preserve exact yaw, Z, and floor labels.
    """
    out = base_spec.model_copy(deep=True)
    out.meta.world_id = f"{base_spec.meta.world_id}_{branch_suffix}"
    out.meta.tags = [t for t in out.meta.tags if not t.startswith("l2_from:")] + [
        f"l2_from:{base_spec.meta.world_id}",
        f"snapshot_t_s:{round(sim_time_s, 3)}",
    ]

    # 1. Bake retained door opening angles ONLY for actuable hinged doors
    door_deltas: list[dict[str, Any]] = []
    door_angles_src = (
        door_measured_angles_deg
        if door_measured_angles_deg is not None
        else behavior_summary.get("door_angles_deg", {})
    )
    for op in out.structure.openings:
        if op.door_mode != "closed_pushable":
            continue
        if op.opening_id in door_angles_src:
            new_ang = max(-105.0, min(105.0, round(float(door_angles_src[op.opening_id]), 2)))
            old_ang = float(op.initial_angle_deg)
            if abs(new_ang - old_ang) > 0.5:
                op.initial_angle_deg = new_ang
                # Preserve `closed_pushable` hinge so L2 retains real actuated joints!
                door_deltas.append(
                    {
                        "opening_id": op.opening_id,
                        "before_deg": old_ang,
                        "after_deg": op.initial_angle_deg,
                        "source": "usd_measured" if door_measured_angles_deg is not None else "behavior_state",
                    }
                )

    # 2. Bake dynamic & moved props: physical `body_transforms` is ground truth; behavior target is intent
    phys_by_id = _extract_prop_transforms_by_id(body_transforms)
    moved_deltas: list[dict[str, Any]] = []
    moved_child_deltas: list[dict[str, Any]] = []
    moved_props = behavior_summary.get("moved_props", {})
    moved_child_props = behavior_summary.get("moved_child_props", {})
    parent_pose_changes: dict[str, tuple[tuple[float, float, float, float], tuple[float, float, float, float], str]] = {}

    for prop in out.props:
        in_phys = prop.prop_id in phys_by_id
        in_moved = prop.prop_id in moved_props
        if not in_phys and not in_moved:
            continue

        old_pose = list(prop.pose_xyz_yaw) if prop.pose_xyz_yaw else None
        old_room = prop.room_id

        if in_phys:
            flat16 = phys_by_id[prop.prop_id]["flat16"]
            tx, ty, tz = flat16[12], flat16[13], flat16[14]
            yaw = math.atan2(flat16[1], flat16[0])
            # Convert procedural box center Z back to floor-bottom Z for pose_xyz_yaw consistency
            is_proc = bool(prop.attributes.get("procedural")) or (
                prop.asset_id is None and prop.attributes.get("size_xyz") is not None
            )
            sz_h = float(prop.attributes.get("size_xyz", [0.5, 0.5, 0.8])[2])
            bottom_z = tz - (sz_h * 0.5 + 0.002) if is_proc else tz
            new_pose_t = (round(tx, 5), round(ty, 5), round(bottom_z, 5), round(yaw, 5))
            rm_phys = _resolve_room_for_xyz(out.structure.rooms, tx, ty, bottom_z)
            new_room = rm_phys.room_id if rm_phys is not None else (
                str(moved_props[prop.prop_id]["room_id"]) if in_moved else prop.room_id
            )
            prop.attributes["baked_matrix"] = [round(float(v), 7) for v in flat16]
            prop.attributes["l2_pose_source"] = "physx_snapshot"
            prop.attributes["l2_velocity"] = [round(float(v), 5) for v in phys_by_id[prop.prop_id]["velocity"]]
            prop.attributes["l2_angular_velocity"] = [round(float(v), 5) for v in phys_by_id[prop.prop_id]["angular"]]
            if in_moved:
                mv = moved_props[prop.prop_id]
                prop.attributes["l2_commanded_pose_xyz_yaw"] = [
                    float(mv["xyz"][0]),
                    float(mv["xyz"][1]),
                    float(mv["xyz"][2]),
                    float(mv.get("yaw_rad", yaw)),
                ]
                prop.attributes["l2_moved_by"] = mv.get("moved_by")
        else:
            mv = moved_props[prop.prop_id]
            xyz = mv["xyz"]
            yaw = float(mv.get("yaw_rad", prop.pose_xyz_yaw[3] if prop.pose_xyz_yaw else 0.0))
            new_pose_t = (float(xyz[0]), float(xyz[1]), float(xyz[2]), yaw)
            new_room = str(mv["room_id"])
            prop.attributes["l2_pose_source"] = "behavior_command_offline"
            prop.attributes["l2_moved_by"] = mv.get("moved_by")

        if old_pose is not None:
            parent_pose_changes[prop.prop_id] = (
                (float(old_pose[0]), float(old_pose[1]), float(old_pose[2]), float(old_pose[3])),
                new_pose_t,
                new_room,
            )

        prop.pose_xyz_yaw = new_pose_t
        prop.room_id = new_room
        if "support_top_z" in prop.attributes and old_pose is not None:
            dz_p = float(new_pose_t[2]) - float(old_pose[2])
            prop.attributes["support_top_z"] = round(float(prop.attributes["support_top_z"]) + dz_p, 4)

        moved_dist = (
            math.dist(old_pose[:3], new_pose_t[:3]) if old_pose is not None else 0.0
        )
        if in_moved or moved_dist > 0.02:
            prop.attributes["l2_moved_from_room"] = old_room
            prop.attributes["l2_origin_pose_xyz_yaw"] = old_pose
            prop.attributes["allow_overlap"] = True
            moved_deltas.append(
                {
                    "prop_id": prop.prop_id,
                    "category": prop.category,
                    "from_room": old_room,
                    "to_room": prop.room_id,
                    "from_pose": old_pose,
                    "to_pose": list(prop.pose_xyz_yaw),
                    "pose_source": prop.attributes.get("l2_pose_source"),
                    "moved_by": prop.attributes.get("l2_moved_by"),
                }
            )

    # Apply carried child prop transforms (only for children NOT already updated directly from `body_transforms`)
    for prop in out.props:
        if prop.prop_id in phys_by_id or prop.prop_id in moved_props:
            continue
        par_id = prop.parent_prop_id or prop.attributes.get("supported_by")
        if par_id and str(par_id) in parent_pose_changes and prop.pose_xyz_yaw is not None:
            (ox, oy, oz, oyaw), (nx, ny, nz, nyaw), new_room = parent_pose_changes[str(par_id)]
            old_pose = list(prop.pose_xyz_yaw)
            old_room = prop.room_id
            dx, dy, dz = old_pose[0] - ox, old_pose[1] - oy, old_pose[2] - oz
            c0, s0 = math.cos(-oyaw), math.sin(-oyaw)
            lx = dx * c0 - dy * s0
            ly = dx * s0 + dy * c0
            c1, s1 = math.cos(nyaw), math.sin(nyaw)
            wx = round(nx + lx * c1 - ly * s1, 4)
            wy = round(ny + lx * s1 + ly * c1, 4)
            wz = round(nz + dz, 4)
            wyaw = round(nyaw + (old_pose[3] - oyaw), 4)
            prop.pose_xyz_yaw = (wx, wy, wz, wyaw)
            prop.room_id = new_room
            prop.attributes["l2_moved_with_parent"] = str(par_id)
            prop.attributes["l2_moved_from_room"] = old_room
            prop.attributes["l2_origin_pose_xyz_yaw"] = old_pose
            prop.attributes["allow_overlap"] = True
            moved_child_deltas.append(
                {
                    "prop_id": prop.prop_id,
                    "parent_prop_id": str(par_id),
                    "category": prop.category,
                    "from_room": old_room,
                    "to_room": prop.room_id,
                    "from_pose": old_pose,
                    "to_pose": list(prop.pose_xyz_yaw),
                }
            )
        elif prop.prop_id in moved_child_props:
            mv = moved_child_props[prop.prop_id]
            old_pose = list(prop.pose_xyz_yaw) if prop.pose_xyz_yaw else None
            old_room = prop.room_id
            xyz = mv["xyz"]
            yaw = float(mv.get("yaw_rad", prop.pose_xyz_yaw[3] if prop.pose_xyz_yaw else 0.0))
            prop.pose_xyz_yaw = (float(xyz[0]), float(xyz[1]), float(xyz[2]), yaw)
            prop.room_id = str(mv["room_id"])
            prop.attributes["l2_moved_with_parent"] = str(mv.get("parent_prop_id") or par_id or "")
            prop.attributes["l2_moved_from_room"] = old_room
            prop.attributes["l2_origin_pose_xyz_yaw"] = old_pose
            prop.attributes["allow_overlap"] = True
            moved_child_deltas.append(
                {
                    "prop_id": prop.prop_id,
                    "parent_prop_id": prop.attributes["l2_moved_with_parent"],
                    "category": prop.category,
                    "from_room": old_room,
                    "to_room": prop.room_id,
                    "from_pose": old_pose,
                    "to_pose": list(prop.pose_xyz_yaw),
                }
            )

    # 3. Materialize spawned surface small objects as real PropSpecs with `parent_prop_id`
    spawned_deltas: list[dict[str, Any]] = []
    existing_ids = {p.prop_id for p in out.props}
    for iid, irec in behavior_summary.get("spawned_surface_items", {}).items():
        if iid in existing_ids:
            continue
        px, py, pz = [float(v) for v in irec["pose_xyz"]]
        iyaw = float(irec.get("yaw_rad", 0.0))
        iroom = str(irec["room_id"])
        par_id = str(irec["parent_prop_id"])
        if par_id in parent_pose_changes and irec.get("parent_local_xyz"):
            _, (nx, ny, nz, nyaw), new_room = parent_pose_changes[par_id]
            lx, ly, lz = [float(v) for v in irec["parent_local_xyz"]]
            c1, s1 = math.cos(nyaw), math.sin(nyaw)
            px = round(nx + lx * c1 - ly * s1, 4)
            py = round(ny + lx * s1 + ly * c1, 4)
            pz = round(nz + lz, 4)
            iyaw = round(nyaw + float(irec.get("parent_local_yaw", 0.0)), 4)
            iroom = new_room
        out.props.append(
            PropSpec(
                prop_id=iid,
                category=str(irec["category"]),
                room_id=iroom,
                placement="explicit",
                parent_prop_id=par_id,
                pose_xyz_yaw=(px, py, pz, iyaw),
                physics_mode="static",
                attributes={
                    "size_xyz": list(irec["size_xyz"]),
                    "material_hint": str(irec.get("material_hint", "glass")),
                    "procedural": True,
                    "supported_by": par_id,
                    "snap_to_support": True,
                    "allow_overlap": True,
                    "l2_placed_by": irec.get("placed_by"),
                    "l2_tag": irec.get("tag"),
                },
            )
        )
        rec_out = dict(irec)
        rec_out["pose_xyz"] = [px, py, pz]
        rec_out["yaw_rad"] = iyaw
        rec_out["room_id"] = iroom
        spawned_deltas.append(rec_out)

    # 4. Bake active dynamic wet spills as floor-bound friction patches
    active_spills: list[dict[str, Any]] = []
    for sid, srec in behavior_summary.get("dynamic_spills", {}).items():
        if not srec.get("active"):
            continue
        (x0, y0), (x1, y1) = srec["bounds_xy"]
        out.disturbances.physics_forces.append(
            PhysicsForceSpec(
                event_id=sid,
                kind="friction_patch",
                bounds_xy=((float(x0), float(y0)), (float(x1), float(y1))),
                floor_index=int(srec.get("floor_index", 0)),
                room_id=str(srec.get("room_id", "")),
                friction_static=float(srec["friction_static"]),
                friction_dynamic=float(srec["friction_dynamic"]),
            )
        )
        active_spills.append(dict(srec))

    # 5. Record lighting overrides & exact actor poses/orientations/floors at snapshot time t
    light_overrides = dict(behavior_summary.get("light_overrides", {}))
    for r in out.structure.rooms:
        if r.room_id in light_overrides:
            r.attributes["l2_light_factor"] = light_overrides[r.room_id]

    actor_snapshots: list[dict[str, Any]] = []
    if actor_states:
        for actor in out.actors:
            st = actor_states.get(actor.actor_id)
            if st is None:
                continue
            x = float(st["x"] if isinstance(st, dict) else st.x)
            y = float(st["y"] if isinstance(st, dict) else st.y)
            z = float(st["z"] if isinstance(st, dict) else st.z)
            yaw = float(st["yaw_rad"] if isinstance(st, dict) else st.yaw_rad)
            act_lbl = str(st["activity"] if isinstance(st, dict) else st.activity)
            fl_idx, t_zone, t_fac, t_from, t_to = _resolve_actor_floor_and_transit(out, x, y, z)
            actor.floor_index = fl_idx
            actor.elevation_z = z
            actor.initial_yaw_rad = yaw
            actor.transit_zone = t_zone
            actor.transit_facility_id = t_fac
            actor.transit_from_floor = t_from
            actor.transit_to_floor = t_to
            actor.waypoints_xyz = [(round(x, 5), round(y, 5), round(z, 5))]
            actor.waypoints_xy = [(round(x, 5), round(y, 5))]
            actor_snapshots.append(
                {
                    "actor_id": actor.actor_id,
                    "role": actor.role,
                    "floor_index": fl_idx,
                    "transit_zone": t_zone,
                    "transit_facility_id": t_fac,
                    "transit_from_floor": t_from,
                    "transit_to_floor": t_to,
                    "xyz": [round(x, 5), round(y, 5), round(z, 5)],
                    "yaw_rad": round(yaw, 5),
                    "activity": act_lbl,
                    "source": "continuous_from_L2",
                }
            )

    ledger = {
        "source_L1_world_id": base_spec.meta.world_id,
        "L2_world_id": out.meta.world_id,
        "snapshot_time_s": round(sim_time_s, 3),
        "has_physical_transforms": bool(phys_by_id),
        "door_deltas": door_deltas,
        "moved_props": moved_deltas,
        "moved_child_props": moved_child_deltas,
        "spawned_surface_items": spawned_deltas,
        "removed_surface_items": list(behavior_summary.get("removed_surface_items", [])),
        "light_overrides": light_overrides,
        "active_spills": active_spills,
        "all_spills": list(behavior_summary.get("dynamic_spills", {}).values()),
        "contention_log": list(behavior_summary.get("contention_log", [])),
        "actor_snapshots": actor_snapshots,
    }
    return out, ledger
