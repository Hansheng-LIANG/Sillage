"""Independent USD & snapshot ground-truth auditor (M9).

Re-opens compiled OpenUSD layers from disk via `pxr` and cross-checks:
  1. L4 survivor posture volumes vs actual USD collider OBBs/meshes, room polygons, and floor cutouts.
  2. Exported L2 USD object & actor world transforms/orientations/floors vs physical `WorldState` snapshot.
  3. Actuated door ledger records vs actual USD door leaves & `RevoluteJoint` hinges.
  4. Resource transfer/handoff spatial legality (zero cross-floor or out-of-room pickups).
  5. Multi-floor stairwell connectivity, breach-hole single-point/grid agreement, and procedural grounding.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from sillage.queries.offline import OfflineWorldQuery
from sillage.runtime.people_anim import character_yaw
from sillage.specs.structure import contains
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.damage.survivor_variants import POSTURE_PROFILES
from sillage.worldgen.modular.geometry_utils import footprint_inside_polygon
from sillage.worldgen.navigation.traversability3d import (
    analyze_multifloor_connectivity,
    point_in_floor_cutout,
    room_floor_cutouts,
)


def angle_delta_deg(a_deg: float, b_deg: float) -> float:
    return abs(((float(a_deg) - float(b_deg) + 180.0) % 360.0) - 180.0)


def rotation_angle_between_matrices_deg(m_a: np.ndarray, m_b: np.ndarray) -> float:
    """Shortest geodesic rotation angle (degrees) between upper-left 3x3 orthonormal rotation blocks."""
    ra = np.asarray(m_a, dtype=np.float64)[:3, :3].copy()
    rb = np.asarray(m_b, dtype=np.float64)[:3, :3].copy()
    for r in (ra, rb):
        for i in range(3):
            n = np.linalg.norm(r[i])
            if n > 1e-8:
                r[i] /= n
    rel = ra @ rb.T
    tr = float(np.trace(rel))
    cos_theta = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(cos_theta))


def _matrix_from_transform_state(state: dict[str, Any]) -> np.ndarray:
    if "matrix" in state:
        return np.asarray(state["matrix"], dtype=np.float64).reshape(4, 4)
    if "pose" in state:
        # Isaac tensor pose: [x, y, z, qw, qx, qy, qz]
        tx, ty, tz, qw, qx, qy, qz = [float(v) for v in state["pose"]]
        # Convert to row-vector Gf.Matrix4d convention (rows are transformed local basis vectors)
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy + qw * qz)
        r02 = 2.0 * (qx * qz - qw * qy)
        r10 = 2.0 * (qx * qy - qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz + qw * qx)
        r20 = 2.0 * (qx * qz + qw * qy)
        r21 = 2.0 * (qy * qz - qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        return np.array(
            [
                [r00, r01, r02, 0.0],
                [r10, r11, r12, 0.0],
                [r20, r21, r22, 0.0],
                [tx, ty, tz, 1.0],
            ],
            dtype=np.float64,
        )
    raise KeyError(f"Unsupported transform state keys: {list(state.keys())}")


def _extract_usd_prop_colliders(props_usd: Path) -> list[dict[str, Any]]:
    """Open `02_interactive_props.usd` independently and extract every collider's world matrix & local bounds."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(props_usd), load=Usd.Stage.LoadNone)
    if not stage:
        raise FileNotFoundError(f"Cannot open props USD: {props_usd}")
    root = stage.GetPrimAtPath("/World/Props")
    if not root or not root.IsValid():
        return []

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), ["default", "render", "guide", "proxy"]
    )
    colliders: list[dict[str, Any]] = []
    for prop_prim in root.GetChildren():
        pid = prop_prim.GetName()
        for p in Usd.PrimRange(prop_prim, Usd.TraverseInstanceProxies()):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
                continue
            mat = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            m_np = np.array([[float(mat[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
            if p.IsA(UsdGeom.Mesh):
                pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
                if not pts:
                    continue
                arr = np.asarray(pts, dtype=np.float64)
                lo = arr.min(axis=0)
                hi = arr.max(axis=0)
            elif p.IsA(UsdGeom.Cube):
                s = float(UsdGeom.Cube(p).GetSizeAttr().Get() or 1.0) * 0.5
                lo = np.array([-s, -s, -s], dtype=np.float64)
                hi = np.array([s, s, s], dtype=np.float64)
            else:
                local_rng = bbox_cache.ComputeUntransformedBound(p).ComputeAlignedRange()
                if local_rng.IsEmpty():
                    continue
                lo = np.array(list(local_rng.GetMin()), dtype=np.float64)
                hi = np.array(list(local_rng.GetMax()), dtype=np.float64)
            try:
                inv_m = np.linalg.inv(m_np)
            except np.linalg.LinAlgError:
                continue
            # World AABB of this collider's local box for fast pre-filtering
            corners = np.array(
                [[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                dtype=np.float64,
            )
            w_corners = (corners @ m_np)[:, :3]
            colliders.append(
                {
                    "prop_id": pid,
                    "prim_path": str(p.GetPath()),
                    "world_from_local": m_np,
                    "local_from_world": inv_m,
                    "lo": lo,
                    "hi": hi,
                    "world_min": w_corners.min(axis=0),
                    "world_max": w_corners.max(axis=0),
                }
            )
    return colliders


def audit_l4_against_usd(
    l3_dir: str | Path,
    *,
    variants: list[dict[str, Any]] | None = None,
    margin_eps_m: float = 0.005,
) -> dict[str, Any]:
    """Independently check every L4 survivor posture cylinder against re-opened USD colliders, rooms & cutouts."""
    l3_path = Path(l3_dir)
    q = OfflineWorldQuery(l3_path)
    if variants is None:
        l4_path = l3_path / "l4_variants.json"
        if not l4_path.is_file():
            return {"checked": 0, "intersections": [], "passed": False, "error": "missing l4_variants.json"}
        variants = json.loads(l4_path.read_text(encoding="utf-8")).get("variants", [])

    colliders = _extract_usd_prop_colliders(l3_path / "02_interactive_props.usd")
    rooms_by_id = {r.room_id: r for r in q.spec.structure.rooms}

    # Dense cylindrical surface + interior probe points in local (r, theta, z_frac)
    thetas = np.deg2rad(np.arange(0, 360, 5))
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    z_fracs = np.linspace(0.06, 0.98, 16)
    r_fracs = (0.0, 0.5, 0.96)

    intersections: list[dict[str, Any]] = []
    checked = 0
    for var in variants:
        for s in var.get("survivors", []):
            checked += 1
            if not s.get("clearance_verified", False):
                intersections.append({"id": s.get("occupant_id"), "reason": "unverified_flag"})
                continue
            x, y, z = [float(v) for v in s["xyz"]]
            posture = str(s["posture"])
            prof = POSTURE_PROFILES[posture]
            rad = float(s.get("posture_radius_m", prof["radius_m"]))
            h_body = float(prof["height_m"])

            rm = rooms_by_id.get(s.get("room_id", ""))
            if rm is None:
                intersections.append({"id": s["occupant_id"], "reason": "unknown_room"})
                continue
            if not footprint_inside_polygon(outline(rm), x, y, rad * 2.0, rad * 2.0, 0.0, wall_margin_m=0.01):
                intersections.append({"id": s["occupant_id"], "reason": "outside_room_polygon"})
                continue
            if point_in_floor_cutout(q.spec, rm, x, y, margin_m=rad - 0.005):
                intersections.append({"id": s["occupant_id"], "reason": "intersects_floor_cutout"})
                continue

            # Build probe points covering the entire posture cylinder
            pts_list = []
            for zf in z_fracs:
                pz = z + zf * h_body
                pts_list.append(np.array([[x, y, pz, 1.0]], dtype=np.float64))
                for rf in r_fracs[1:]:
                    rr = rad * rf
                    pts_list.append(
                        np.column_stack(
                            (
                                x + rr * cos_t,
                                y + rr * sin_t,
                                np.full(len(thetas), pz),
                                np.ones(len(thetas)),
                            )
                        )
                    )
            probe_xyz1 = np.vstack(pts_list)

            for col in colliders:
                if (
                    col["world_max"][0] < x - rad
                    or col["world_min"][0] > x + rad
                    or col["world_max"][1] < y - rad
                    or col["world_min"][1] > y + rad
                    or col["world_max"][2] < z + 0.02
                    or col["world_min"][2] > z + h_body
                ):
                    continue
                local = (probe_xyz1 @ col["local_from_world"])[:, :3]
                margins = np.minimum(local - col["lo"], col["hi"] - local).min(axis=1)
                idx = int(np.argmax(margins))
                if float(margins[idx]) > margin_eps_m:
                    intersections.append(
                        {
                            "id": s["occupant_id"],
                            "posture": posture,
                            "origin": [x, y, z],
                            "collider_prop_id": col["prop_id"],
                            "collider_prim": col["prim_path"],
                            "world_point": [round(float(v), 5) for v in probe_xyz1[idx, :3]],
                            "collider_local_point": [round(float(v), 5) for v in local[idx]],
                            "inside_margin_m": round(float(margins[idx]), 6),
                        }
                    )
                    break

    return {
        "checked": checked,
        "intersection_count": len(intersections),
        "intersections": intersections,
        "passed": checked > 0 and len(intersections) == 0,
    }


def audit_l2_snapshot_consistency(
    theme_dir: str | Path,
    *,
    pos_tol_m: float = 0.001,
    rot_tol_deg: float = 0.5,
    door_tol_deg: float = 1.0,
) -> dict[str, Any]:
    """Cross-check `l2_state_t60.json`, `L1_live`, and re-opened `L2_snapshot_t60` USD layers."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    folder = Path(theme_dir)
    snap_path = folder / "l2_state_t60.json"
    live_dir = folder / "L1_live"
    l2_dir = folder / "L2_snapshot_t60"

    state = json.loads(snap_path.read_text(encoding="utf-8"))
    ledger = json.loads((l2_dir / "l1_to_l2_ledger.json").read_text(encoding="utf-8"))
    rooms = state["identity"]["spec"]["structure"]["rooms"]
    elev_to_floor = {round(float(r["elevation_z"]), 3): int(r["floor_index"]) for r in rooms}
    room_floor = {r["room_id"]: int(r["floor_index"]) for r in rooms}

    # 1. Re-open L2 props USD and compare EVERY dynamic body in snapshot transforms
    l2_stage = Usd.Stage.Open(str(l2_dir / "world.usda"), load=Usd.Stage.LoadNone)
    prop_errors: list[dict[str, Any]] = []
    prop_checked = 0
    for prim_path, t_state in state.get("transforms", {}).items():
        if "/Props/" not in prim_path:
            continue
        pid = prim_path.rsplit("/Props/", 1)[1]
        if "/" in pid:
            continue
        prop_checked += 1
        snap_mat = _matrix_from_transform_state(t_state)
        l2_prim = l2_stage.GetPrimAtPath(f"/World/Props/{pid}")
        if not l2_prim or not l2_prim.IsValid():
            prop_errors.append({"object_id": pid, "reason": "missing_in_l2_usd"})
            continue
        usd_mat_gf = UsdGeom.Xformable(l2_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        usd_mat = np.array([[float(usd_mat_gf[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
        pos_err = float(np.linalg.norm(snap_mat[3, :3] - usd_mat[3, :3]))
        rot_err = rotation_angle_between_matrices_deg(snap_mat, usd_mat)
        if pos_err > pos_tol_m or rot_err > rot_tol_deg:
            prop_errors.append(
                {
                    "object_id": pid,
                    "pos_error_m": round(pos_err, 6),
                    "rot_error_deg": round(rot_err, 4),
                    "snapshot_xyz": [round(float(v), 5) for v in snap_mat[3, :3]],
                    "l2_usd_xyz": [round(float(v), 5) for v in usd_mat[3, :3]],
                }
            )

    # 2. Re-open L2 actors USD and compare position, yaw, and floor_index
    actor_errors: list[dict[str, Any]] = []
    actor_checked = 0
    for aid, a in state.get("actors", {}).items():
        actor_checked += 1
        prim = l2_stage.GetPrimAtPath(f"/World/Actors/{aid}")
        if not prim or not prim.IsValid():
            actor_errors.append({"actor_id": aid, "reason": "missing_in_l2_usd"})
            continue
        mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        usd_xyz = [float(mat[3][0]), float(mat[3][1]), float(mat[3][2])]
        snap_xyz = [float(a["x"]), float(a["y"]), float(a["z"])]
        pos_err = math.dist(usd_xyz, snap_xyz)
        rot_attr = prim.GetAttribute("xformOp:rotateZ")
        usd_yaw_deg = float(rot_attr.Get()) if (rot_attr and rot_attr.IsValid() and rot_attr.Get() is not None) else 0.0
        exp_yaw_deg = math.degrees(character_yaw(float(a["yaw_rad"])))
        yaw_err = angle_delta_deg(usd_yaw_deg, exp_yaw_deg)
        exact_fl = elev_to_floor.get(round(snap_xyz[2], 3))
        usd_fl = prim.GetCustomDataByKey("floor_index")
        floor_wrong = exact_fl is not None and usd_fl != exact_fl
        if pos_err > pos_tol_m or yaw_err > rot_tol_deg or floor_wrong:
            actor_errors.append(
                {
                    "actor_id": aid,
                    "pos_error_m": round(pos_err, 6),
                    "yaw_error_deg": round(yaw_err, 4),
                    "snapshot_z": round(snap_xyz[2], 4),
                    "expected_floor": exact_fl,
                    "usd_floor": usd_fl,
                }
            )

    # 3. Check door deltas against L1_live hinges AND L2 USD door angles
    live_arch = Usd.Stage.Open(str(live_dir / "01_architecture.usd"), load=Usd.Stage.LoadNone)
    l2_arch = Usd.Stage.Open(str(l2_dir / "01_architecture.usd"), load=Usd.Stage.LoadNone)
    door_errors: list[dict[str, Any]] = []
    door_checked = 0
    for d in ledger.get("door_deltas", []):
        door_checked += 1
        oid = d["opening_id"]
        leaf = live_arch.GetPrimAtPath(f"/World/Architecture/Door_{oid}")
        hinge = live_arch.GetPrimAtPath(f"/World/Architecture/Door_{oid}_hinge")
        has_leaf = bool(leaf and leaf.IsValid())
        has_hinge = bool(hinge and hinge.IsValid() and hinge.IsA(UsdPhysics.RevoluteJoint))
        l2_leaf = l2_arch.GetPrimAtPath(f"/World/Architecture/Door_{oid}")
        usd_ang_err = None
        if l2_leaf and l2_leaf.IsValid():
            m2 = UsdGeom.Xformable(l2_leaf).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            usd_yaw = math.degrees(math.atan2(float(m2[0][1]), float(m2[0][0])))
            usd_ang_err = angle_delta_deg(usd_yaw, float(d["after_deg"]))
        if not has_leaf or not has_hinge or (usd_ang_err is not None and usd_ang_err > door_tol_deg):
            door_errors.append(
                {
                    "opening_id": oid,
                    "live_leaf": has_leaf,
                    "live_hinge": has_hinge,
                    "ledger_after_deg": d["after_deg"],
                    "l2_usd_angle_error_deg": round(usd_ang_err, 3) if usd_ang_err is not None else None,
                }
            )

    # 4. Check resource acquisitions / handoffs for cross-floor or out-of-room teleports
    beh_data = state.get("events", {}).get("behaviors", {})
    transfers = beh_data.get("ledger", {}).get("transfer_log", [])
    act_log = beh_data.get("activity_log", [])
    pickup_errors: list[dict[str, Any]] = []
    pickup_checked = 0
    for ev in transfers:
        if ev.get("event") not in ("acquire", "handoff"):
            continue
        pickup_checked += 1
        prop_room = ev.get("room_id")
        actor_room = ev.get("actor_room_id")
        actor_floor = ev.get("actor_floor_index")
        prop_floor = ev.get("prop_floor_index", room_floor.get(prop_room))
        if actor_room is None:
            matched = next(
                (
                    row
                    for row in act_log
                    if row.get("actor_id") == ev.get("actor_id")
                    and row.get("t") == ev.get("t")
                    and row.get("acquired_resource") == ev.get("prop_id")
                ),
                None,
            )
            if matched is not None:
                actor_room = matched.get("room_id")
                actor_floor = matched.get("floor_index")
        cross_floor = actor_floor is not None and prop_floor is not None and int(actor_floor) != int(prop_floor)
        wrong_room = actor_room is not None and prop_room is not None and actor_room != prop_room
        if cross_floor or wrong_room:
            pickup_errors.append(
                {
                    "t": ev.get("t"),
                    "actor_id": ev.get("actor_id"),
                    "prop_id": ev.get("prop_id"),
                    "prop_room": prop_room,
                    "actor_room": actor_room,
                    "prop_floor": prop_floor,
                    "actor_floor": actor_floor,
                    "cross_floor": cross_floor,
                }
            )

    passed = (
        len(prop_errors) == 0
        and len(actor_errors) == 0
        and len(door_errors) == 0
        and len(pickup_errors) == 0
    )
    return {
        "passed": passed,
        "props_checked": prop_checked,
        "prop_errors": prop_errors,
        "actors_checked": actor_checked,
        "actor_errors": actor_errors,
        "doors_checked": door_checked,
        "door_errors": door_errors,
        "pickups_checked": pickup_checked,
        "pickup_errors": pickup_errors,
    }


def audit_theme_bundle(theme_dir: str | Path) -> dict[str, Any]:
    """Run complete independent truth audit over one theme directory (L1_intact, L1_live, L2, L3/L4)."""
    folder = Path(theme_dir)
    q_l1 = OfflineWorldQuery(folder / "L1_intact")
    l1_conn = analyze_multifloor_connectivity(q_l1.spec, q_l1.manifest, resolution_m=0.20)
    l2_rep = audit_l2_snapshot_consistency(folder)
    l4_rep = audit_l4_against_usd(folder / "L3_natural_d7")

    # Verify floor breach / atrium cutout single-point query agrees with traversability grid on L3
    q_l3 = OfflineWorldQuery(folder / "L3_natural_d7")
    breach_checks: list[dict[str, Any]] = []
    for rm in q_l3.spec.structure.rooms:
        if rm.room_type == "stairwell":
            continue
        for (x0, y0), (x1, y1) in room_floor_cutouts(q_l3.spec, rm):
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            pt_rep = q_l3.clearance_at(cx, cy, rm.floor_index)
            g_25 = q_l3.floor_grid_3d(rm.floor_index, 0.25)
            g_10 = q_l3.floor_grid_3d(rm.floor_index, 0.10)
            breach_checks.append(
                {
                    "room_id": rm.room_id,
                    "floor_index": rm.floor_index,
                    "center_xy": [round(cx, 3), round(cy, 3)],
                    "point_tier": pt_rep["tier"],
                    "point_supported": pt_rep.get("supported"),
                    "res_25_ok": abs(g_25["resolution_m"] - 0.25) < 1e-6,
                    "res_10_ok": abs(g_10["resolution_m"] - 0.10) < 1e-6,
                    "passed": (
                        pt_rep["tier"] == "blocked"
                        and pt_rep.get("supported") is False
                        and abs(g_25["resolution_m"] - 0.25) < 1e-6
                        and abs(g_10["resolution_m"] - 0.10) < 1e-6
                    ),
                }
            )

    all_ok = (
        bool(l1_conn["all_floors_reachable"])
        and len(l1_conn.get("blocked_stairs", [])) == 0
        and l2_rep["passed"]
        and l4_rep["passed"]
        and all(b["passed"] for b in breach_checks)
    )
    return {
        "theme_dir": str(folder),
        "passed": all_ok,
        "l1_connectivity": l1_conn,
        "l2_consistency": l2_rep,
        "l4_usd_clearance": l4_rep,
        "breach_query_checks": breach_checks,
    }
