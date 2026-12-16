"""Offline PhysX disaster baker: settles causal pre-bake worlds and emits causal_damage_manifest.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from sillage.specs.world_spec import WorldSpec

SETTLE_POS_TOL_M = 0.005
SETTLE_LIN_VEL_TOL_MPS = 0.02
SETTLE_ANG_VEL_TOL_RPS = 0.15


def _matrix_to_flat_list(mat) -> list[float]:
    return [float(mat[r][c]) for r in range(4) for c in range(4)]


def _tilt_angle_deg(mat) -> float:
    """Compute angle (deg) between the object's transformed local +Z axis and world +Z."""
    # In Gf.Matrix4d row-vector convention, row 2 is the transformed local Z axis
    zx, zy, zz = float(mat[2][0]), float(mat[2][1]), float(mat[2][2])
    norm = max(math.sqrt(zx * zx + zy * zy + zz * zz), 1e-8)
    cos_a = max(-1.0, min(1.0, zz / norm))
    return round(math.degrees(math.acos(cos_a)), 2)


def _rotation_delta_rad(mat_a: Sequence[float], mat_b: Sequence[float]) -> float:
    """Compute exact 3D rotation angle (rad) between two flat row-vector 4x4 matrices."""
    trace = 0.0
    for row in range(3):
        off = row * 4
        ax, ay, az = float(mat_a[off]), float(mat_a[off + 1]), float(mat_a[off + 2])
        bx, by, bz = float(mat_b[off]), float(mat_b[off + 1]), float(mat_b[off + 2])
        na = max(math.sqrt(ax * ax + ay * ay + az * az), 1e-8)
        nb = max(math.sqrt(bx * bx + by * by + bz * bz), 1e-8)
        trace += (ax * bx + ay * by + az * bz) / (na * nb)
    cos_ang = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return math.acos(cos_ang)


def building_bounds_xyz(
    spec: WorldSpec,
    *,
    margin_xy: float = 0.5,
    below_lowest_floor_m: float = 0.35,
    above_roof_m: float = 1.5,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute valid 3D world bounds enclosing all building rooms."""
    if not spec.structure.rooms:
        return ((-margin_xy, -margin_xy, -below_lowest_floor_m), (20.0 + margin_xy, 20.0 + margin_xy, 10.0))
    xs = [float(pt[0]) for r in spec.structure.rooms for pt in r.bounds_xy]
    ys = [float(pt[1]) for r in spec.structure.rooms for pt in r.bounds_xy]
    z_min = min(float(r.elevation_z) for r in spec.structure.rooms) - below_lowest_floor_m
    z_max = max(float(r.elevation_z) + float(r.ceiling_height) for r in spec.structure.rooms) + above_roof_m
    return (
        (min(xs) - margin_xy, min(ys) - margin_xy, z_min),
        (max(xs) + margin_xy, max(ys) + margin_xy, z_max),
    )


def is_within_building_bounds(
    pos: Sequence[float],
    bmin: Sequence[float],
    bmax: Sequence[float],
) -> bool:
    """Return True iff `pos` is finite and lies inside `(bmin, bmax)`."""
    if len(pos) < 3:
        return False
    return all(
        math.isfinite(float(pos[i])) and float(bmin[i]) <= float(pos[i]) <= float(bmax[i])
        for i in range(3)
    )


def evaluate_baked_body(
    *,
    prop: Any,
    init_pos: Sequence[float],
    final_pos: Sequence[float],
    tilt_deg: float,
    residual_m: float,
    lin_vel_mps: float,
    ang_vel_rps: float,
    origin_floor: int,
    floor_elevs: Sequence[tuple[int, float]],
    bmin: Sequence[float],
    bmax: Sequence[float],
    landed_room: str | None,
    room_z: float,
    is_intact_prop: bool,
    pos_tol_m: float = SETTLE_POS_TOL_M,
    lin_vel_tol_mps: float = SETTLE_LIN_VEL_TOL_MPS,
    ang_vel_tol_rps: float = SETTLE_ANG_VEL_TOL_RPS,
) -> dict[str, Any]:
    """Evaluate pre-freeze settling convergence, building bounds, floor landing, and freeze tier."""
    in_bounds = is_within_building_bounds(final_pos, bmin, bmax)
    settled = (
        in_bounds
        and residual_m <= pos_tol_m
        and lin_vel_mps <= lin_vel_tol_mps
        and ang_vel_rps <= ang_vel_tol_rps
    )

    if not in_bounds:
        resting_floor: int | None = None
        physics_mode = "static"
        post_bake_tier = "invalid_escaped"
        status = "escaped_out_of_bounds"
        return {
            "in_bounds": False,
            "settled": False,
            "resting_floor": resting_floor,
            "physics_mode": physics_mode,
            "post_bake_tier": post_bake_tier,
            "status": status,
        }

    resting_floor = (
        min(floor_elevs, key=lambda it: abs(it[1] - float(final_pos[2])))[0]
        if floor_elevs
        else 0
    )
    disp = round(math.dist(init_pos, final_pos), 4)
    mass = float(prop.mass_kg or 5.0)
    # Freeze heavy slabs, structural debris, toppled/perched furniture — NEVER silently freeze solely to hide unsettled bodies
    is_perched_or_tilted = (float(final_pos[2]) - float(room_z)) > 0.06 or tilt_deg > 8.0
    freeze_structural = bool(
        prop.attributes.get("freeze_after_bake")
        or mass >= 18.0
        or is_perched_or_tilted
        or prop.category in ("slab_debris", "rubble", "bookshelf", "shelf", "refrigerator", "wardrobe")
    )
    if freeze_structural:
        physics_mode = "static"
        post_bake_tier = "frozen_heavy"
    else:
        physics_mode = "dynamic_pushable"
        post_bake_tier = "interactive_pushable"

    if not is_intact_prop:
        status = "spawned_debris"
    elif resting_floor < origin_floor:
        status = "fell_through_floor"
    elif tilt_deg >= 35.0:
        status = "toppled"
    elif prop.attributes.get("former_supported_by"):
        status = "scattered_from_support" if disp > 0.05 else "shifted_on_support"
    elif disp > 0.05:
        status = "shifted"
    else:
        status = "disturbed_in_place"

    return {
        "in_bounds": True,
        "settled": settled,
        "resting_floor": resting_floor,
        "physics_mode": physics_mode,
        "post_bake_tier": post_bake_tier,
        "status": status,
    }


def summarize_causal_bake(
    *,
    source_world_id: str,
    baked_world_id: str,
    bake_seconds: float,
    bake_elapsed_seconds: float,
    causal_plan: dict[str, Any],
    total_objects: int,
    object_diffs: list[dict[str, Any]],
    released_batches: Sequence[int],
) -> dict[str, Any]:
    """Build honest pre-freeze convergence and categorized cross-floor fall summary."""
    escaped_ids = [d["prop_id"] for d in object_diffs if not d.get("in_bounds", True)]
    unsettled_ids = [
        d["prop_id"]
        for d in object_diffs
        if d.get("in_bounds", True)
        and d.get("post_bake_tier") != "metastable_trigger"
        and not d.get("settled_before_freeze", True)
    ]
    valid_falls = [
        d
        for d in object_diffs
        if d.get("in_bounds", True)
        and d.get("resting_floor") is not None
        and d.get("origin_floor") is not None
        and int(d["resting_floor"]) < int(d["origin_floor"])
    ]
    orig_falls = [d for d in valid_falls if d.get("status") != "spawned_debris"]
    debris_falls = [d for d in valid_falls if d.get("status") == "spawned_debris"]
    frozen_cnt = sum(1 for d in object_diffs if d.get("post_bake_tier") == "frozen_heavy")
    interactive_cnt = sum(1 for d in object_diffs if d.get("post_bake_tier") == "interactive_pushable")

    return {
        "source_world_id": source_world_id,
        "baked_world_id": baked_world_id,
        "geometry_stage": "physx_baked",
        "bake_seconds": bake_seconds,
        "bake_elapsed_seconds": round(bake_elapsed_seconds, 3),
        "events": causal_plan["events"],
        "structural_changes": causal_plan["structural_changes"],
        "secondary_hazards": causal_plan["secondary_hazards"],
        "metastable_drops": causal_plan["metastable_drops"],
        "total_objects": total_objects,
        "affected_count": len(object_diffs),
        "original_props_affected_count": sum(
            1 for d in object_diffs if d["status"] not in ("spawned_debris", "escaped_out_of_bounds")
            or d.get("is_original_prop", False)
        ),
        "toppled_count": sum(1 for d in object_diffs if d["status"] == "toppled"),
        "fell_through_floor_count": len(valid_falls),
        "original_props_fell_through_floor_count": len(orig_falls),
        "spawned_debris_fell_through_floor_count": len(debris_falls),
        "escaped_out_of_bounds_count": len(escaped_ids),
        "escaped_out_of_bounds_ids": escaped_ids,
        "unsettled_before_freeze_count": len(unsettled_ids),
        "unsettled_before_freeze_ids": unsettled_ids,
        "pre_freeze_converged": len(escaped_ids) == 0 and len(unsettled_ids) == 0,
        "frozen_affected_count": frozen_cnt,
        "interactive_affected_count": interactive_cnt,
        "scattered_from_support_count": sum(1 for d in object_diffs if d["status"] == "scattered_from_support"),
        "spawned_debris_count": sum(1 for d in object_diffs if d["status"] == "spawned_debris"),
        "bake_batches_executed": sorted(int(b) for b in released_batches),
        "max_settle_residual_m": max((float(d.get("settle_residual_m", 0.0)) for d in object_diffs), default=0.0),
        "max_linear_vel_mps": max((float(d.get("linear_vel_mps", 0.0)) for d in object_diffs), default=0.0),
        "max_angular_vel_rps": max((float(d.get("angular_vel_rps", 0.0)) for d in object_diffs), default=0.0),
        "objects": object_diffs,
    }


def bake_causal_world(
    pre_bake_dir: Path,
    intact_spec: WorldSpec,
    causal_plan: dict[str, Any],
    out_dir: Path,
    registry: Any,
    *,
    bake_seconds: float = 4.0,
    max_bake_seconds: float | None = None,
    hz: float = 60.0,
    settle_pos_tol_m: float = SETTLE_POS_TOL_M,
    settle_lin_vel_tol_mps: float = SETTLE_LIN_VEL_TOL_MPS,
    settle_ang_vel_tol_rps: float = SETTLE_ANG_VEL_TOL_RPS,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Run headless PhysX simulation on `pre_bake_dir`, check convergence/bounds, freeze heavy rubble, and recompile `out_dir`.

    Must be invoked inside an active Isaac Sim `SimulationApp`.
    """
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics

    from sillage.runtime.world_env import WorldEnv
    from sillage.worldgen.indoor_compiler import compile_indoor_world

    pre_spec = WorldSpec.from_yaml(pre_bake_dir / "source_spec.yaml")
    baked_ids = set(causal_plan.get("baked_body_ids", []))
    intact_props = {p.prop_id: p for p in intact_spec.props}
    bmin, bmax = building_bounds_xyz(pre_spec)

    env = WorldEnv(pre_bake_dir)
    final_matrices: dict[str, list[float]] = {}
    final_translations: dict[str, list[float]] = {}
    final_tilts: dict[str, float] = {}
    initial_translations: dict[str, list[float]] = {}
    settle_residual_m: dict[str, float] = {}
    final_lin_vel: dict[str, float] = {}
    final_ang_vel: dict[str, float] = {}
    elapsed_ticks = 0

    try:
        env.load()
        # Enable Continuous Collision Detection (CCD) on PhysicsScene & dynamic props to prevent tunneling through slabs
        try:
            from pxr import PhysxSchema

            scene_prim = env.stage.GetPrimAtPath("/World/PhysicsScene")
            if scene_prim and scene_prim.IsValid():
                px_scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
                px_scene.CreateEnableCCDAttr(True)
                px_scene.CreateEnableStabilizationAttr(True)
        except Exception:
            PhysxSchema = None

        env.reset()

        def _world_mat(path: str):
            prim = env.stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                return None
            return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        # Record pre-impulse world positions for planned baked bodies AND all other dynamic props
        all_tracked_ids = set(baked_ids) | {
            p.prop_id for p in pre_spec.props if p.physics_mode == "dynamic_pushable"
        }
        # Group baked bodies into RubbleSim-style sequential causal release batches
        batches: dict[int, list[Any]] = {}
        held_kinematic_ids: set[str] = set()
        for prop in pre_spec.props:
            if prop.prop_id not in baked_ids:
                continue
            b_idx = int(prop.attributes.get("bake_batch", 0))
            batches.setdefault(b_idx, []).append(prop)
            if b_idx > 0:
                held_kinematic_ids.add(prop.prop_id)
        sorted_batch_ids = sorted(batches.keys())

        def _configure_dynamic_body(prim: Any, *, enable_ccd: bool) -> None:
            if PhysxSchema is None or not prim or not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return
            try:
                px_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                if enable_ccd:
                    px_rb.CreateEnableCCDAttr(True)
                px_rb.CreateLinearDampingAttr(0.45)
                px_rb.CreateAngularDampingAttr(1.10)
                px_rb.CreateStabilizationThresholdAttr(0.01)
                px_rb.CreateSleepThresholdAttr(0.005)
            except Exception:
                pass

        for pid in all_tracked_ids:
            prim = env.stage.GetPrimAtPath(f"/World/Props/{pid}")
            if prim and prim.IsValid():
                # Only enable CCD on non-kinematic bodies (PhysX rejects CCD on kinematic bodies)
                _configure_dynamic_body(prim, enable_ccd=(pid not in held_kinematic_ids))
                m = _world_mat(f"/World/Props/{pid}")
                if m is not None:
                    t = m.ExtractTranslation()
                    initial_translations[pid] = [float(t[0]), float(t[1]), float(t[2])]

        # Hold later batches (>0) kinematic until their causal release tick
        for b_idx in sorted_batch_ids:
            if b_idx == 0:
                continue
            for prop in batches[b_idx]:
                prim = env.stage.GetPrimAtPath(f"/World/Props/{prop.prop_id}")
                if prim and prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)

        stage_id = omni.usd.get_context().get_stage_id()
        iface = get_physx_simulation_interface()

        def _release_batch(b_idx: int) -> None:
            for prop in batches.get(b_idx, ()):
                prim = env.stage.GetPrimAtPath(f"/World/Props/{prop.prop_id}")
                if not prim or not prim.IsValid():
                    continue
                if b_idx > 0 and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
                    _configure_dynamic_body(prim, enable_ccd=True)
                imp = prop.attributes.get("bake_impulse_Ns")
                if not imp:
                    continue
                m = _world_mat(f"/World/Props/{prop.prop_id}")
                if m is None:
                    continue
                t = m.ExtractTranslation()
                sz = prop.attributes.get("size_xyz", [0.5, 0.5, 0.8])
                z_frac = float(prop.attributes.get("bake_apply_z_frac", 0.65))
                apply_pt = Gf.Vec3f(float(t[0]), float(t[1]), float(t[2]) + float(sz[2]) * z_frac)
                handle = PhysicsSchemaTools.sdfPathToInt(prim.GetPath())
                iface.apply_force_at_pos(stage_id, handle, Gf.Vec3f(*[float(v) for v in imp]), apply_pt, "Impulse")

        # Warm up 6 ticks then release Batch 0; release subsequent batches at 0.55s intervals
        for _ in range(6):
            env.step(render=False)

        batch_interval_ticks = max(12, int(round(0.55 * hz)))
        batch_schedule = {b_idx: idx_pos * batch_interval_ticks for idx_pos, b_idx in enumerate(sorted_batch_ids)}
        released_batches: set[int] = set()
        if 0 in batch_schedule:
            _release_batch(0)
            released_batches.add(0)

        # Run offline PhysX settling and extend dynamically until in-bounds bodies converge (or cap reached)
        min_tail_ticks = max(120, int(round(bake_seconds * hz)))
        last_batch_tick = max(batch_schedule.values(), default=0)
        base_ticks = max(min_tail_ticks, last_batch_tick + int(round(4.0 * hz)))
        eff_max_s = max_bake_seconds if max_bake_seconds is not None else max(bake_seconds + 10.0, 20.0)
        max_ticks = max(base_ticks, int(round(eff_max_s * hz)))
        window_ticks = max(15, int(round(0.5 * hz)))
        window_s = window_ticks / hz
        extend_step_ticks = max(30, int(round(1.0 * hz)))

        def _sample_transforms() -> dict[str, tuple[list[float], list[float]]]:
            out_tf: dict[str, tuple[list[float], list[float]]] = {}
            for pid in all_tracked_ids:
                m = _world_mat(f"/World/Props/{pid}")
                if m is not None:
                    t = m.ExtractTranslation()
                    out_tf[pid] = ([float(t[0]), float(t[1]), float(t[2])], _matrix_to_flat_list(m))
            return out_tf

        prev_window_tf: dict[str, tuple[list[float], list[float]]] = {}
        for tick in range(base_ticks):
            for b_idx, trig_tick in batch_schedule.items():
                if b_idx not in released_batches and tick >= trig_tick:
                    _release_batch(b_idx)
                    released_batches.add(b_idx)
            env.step(render=False)
            elapsed_ticks += 1
            if tick == max(0, base_ticks - window_ticks - 1):
                prev_window_tf = _sample_transforms()

        def _window_motion(
            prev_tf: dict[str, tuple[list[float], list[float]]],
            cur_tf: dict[str, tuple[list[float], list[float]]],
            pid: str,
        ) -> tuple[float, float, float]:
            """Measure exact translation residual, linear speed, and angular speed over `window_s`."""
            if pid not in prev_tf or pid not in cur_tf:
                return (0.0, 0.0, 0.0)
            p0, m0 = prev_tf[pid]
            p1, m1 = cur_tf[pid]
            res = math.dist(p0, p1)
            lin = res / window_s
            ang = _rotation_delta_rad(m0, m1) / window_s
            return (round(res, 5), round(lin, 5), round(ang, 5))

        def _needs_more_settling(prev_tf: dict[str, tuple[list[float], list[float]]]) -> bool:
            cur_tf = _sample_transforms()
            for pid, (pos, _) in cur_tf.items():
                if not is_within_building_bounds(pos, bmin, bmax):
                    continue
                res, lin, ang = _window_motion(prev_tf, cur_tf, pid)
                if res > settle_pos_tol_m or lin > settle_lin_vel_tol_mps or ang > settle_ang_vel_tol_rps:
                    return True
            return False

        while elapsed_ticks < max_ticks and _needs_more_settling(prev_window_tf):
            run_ticks = min(extend_step_ticks, max_ticks - elapsed_ticks)
            for idx_e in range(run_ticks):
                env.step(render=False)
                elapsed_ticks += 1
                if idx_e == max(0, run_ticks - window_ticks - 1):
                    prev_window_tf = _sample_transforms()

        final_tf = _sample_transforms()
        for pid in all_tracked_ids:
            m = _world_mat(f"/World/Props/{pid}")
            if m is None:
                continue
            t = m.ExtractTranslation()
            pos = [float(t[0]), float(t[1]), float(t[2])]
            init_p = initial_translations.get(pid, pos)
            if pid not in baked_ids and math.dist(init_p, pos) <= 0.005:
                continue
            final_matrices[pid] = _matrix_to_flat_list(m)
            final_translations[pid] = pos
            final_tilts[pid] = _tilt_angle_deg(m)
            res, lin, ang = _window_motion(prev_window_tf, final_tf, pid)
            settle_residual_m[pid] = res
            final_lin_vel[pid] = lin
            final_ang_vel[pid] = ang
    finally:
        env.close()

    # Build clean baked WorldSpec with exact settled 3D transforms & honest interaction tiers
    baked_spec = pre_spec.model_copy(deep=True)
    if "physx_baked" not in baked_spec.meta.tags:
        baked_spec.meta.tags.append("physx_baked")
    floor_elevs = sorted({(r.floor_index, float(r.elevation_z)) for r in baked_spec.structure.rooms})

    def _floor_for_z(z_val: float) -> int:
        if not floor_elevs:
            return 0
        return min(floor_elevs, key=lambda it: abs(it[1] - z_val))[0]

    def _room_for_xyz(x: float, y: float, z: float) -> str | None:
        from sillage.specs.structure import contains
        from sillage.worldgen.compiler.geometry import outline

        best = None
        for r in baked_spec.structure.rooms:
            if not (r.elevation_z - 0.25 <= z <= r.elevation_z + r.ceiling_height + 0.15):
                continue
            if contains(outline(r), x, y):
                cand = (abs(z - r.elevation_z), r.room_id)
                if best is None or cand < best:
                    best = cand
        return best[1] if best else None

    object_diffs: list[dict[str, Any]] = []
    for prop in baked_spec.props:
        pid = prop.prop_id
        prov = prop.attributes.get("provenance")
        if pid in final_matrices:
            pos = final_translations[pid]
            init_pos = initial_translations.get(pid, pos)
            disp = round(math.dist(init_pos, pos), 4)
            tilt = final_tilts[pid]
            origin_fl = (
                int(prov["origin_floor"])
                if isinstance(prov, dict) and prov.get("origin_floor") is not None
                else _floor_for_z(init_pos[2])
            )
            landed_room = _room_for_xyz(pos[0], pos[1], pos[2])
            room_z = next(
                (r.elevation_z for r in baked_spec.structure.rooms if r.room_id == (landed_room or prop.room_id)),
                0.0,
            )
            ev = evaluate_baked_body(
                prop=prop,
                init_pos=init_pos,
                final_pos=pos,
                tilt_deg=tilt,
                residual_m=settle_residual_m.get(pid, 0.0),
                lin_vel_mps=final_lin_vel.get(pid, 0.0),
                ang_vel_rps=final_ang_vel.get(pid, 0.0),
                origin_floor=origin_fl,
                floor_elevs=floor_elevs,
                bmin=bmin,
                bmax=bmax,
                landed_room=landed_room,
                room_z=room_z,
                is_intact_prop=(pid in intact_props),
                pos_tol_m=settle_pos_tol_m,
                lin_vel_tol_mps=settle_lin_vel_tol_mps,
                ang_vel_tol_rps=settle_ang_vel_tol_rps,
            )
            resting_fl = ev["resting_floor"]
            if ev["in_bounds"] and landed_room is not None and resting_fl != origin_fl:
                prop.room_id = landed_room

            prop.attributes["baked_matrix"] = final_matrices[pid]
            prop.attributes["baked_displacement_m"] = disp
            prop.attributes["baked_tilt_deg"] = tilt
            prop.attributes["origin_floor"] = origin_fl
            prop.attributes["resting_floor"] = resting_fl
            prop.attributes["baked_in_bounds"] = ev["in_bounds"]
            prop.attributes["baked_settled_before_freeze"] = ev["settled"]
            prop.attributes["allow_overlap"] = True
            prop.attributes.pop("bake_impulse_Ns", None)
            prop.attributes.pop("bake_apply_z_frac", None)
            if prop.pose_xyz_yaw is not None:
                prop.pose_xyz_yaw = (round(pos[0], 4), round(pos[1], 4), round(pos[2], 4), prop.pose_xyz_yaw[3])

            prop.physics_mode = ev["physics_mode"]
            prop.attributes["post_bake_tier"] = ev["post_bake_tier"]

            object_diffs.append(
                {
                    "prop_id": pid,
                    "room_id": prop.room_id if ev["in_bounds"] else "out_of_bounds",
                    "category": prop.category,
                    "status": ev["status"],
                    "is_original_prop": pid in intact_props,
                    "in_bounds": ev["in_bounds"],
                    "settled_before_freeze": ev["settled"],
                    "origin_floor": origin_fl,
                    "resting_floor": resting_fl,
                    "vertical_drop_m": round(init_pos[2] - pos[2], 4),
                    "before_xyz": [round(v, 4) for v in init_pos],
                    "after_xyz": [round(v, 4) for v in pos],
                    "displacement_m": disp,
                    "tilt_deg": tilt,
                    "settle_residual_m": settle_residual_m.get(pid, 0.0),
                    "linear_vel_mps": final_lin_vel.get(pid, 0.0),
                    "angular_vel_rps": final_ang_vel.get(pid, 0.0),
                    "post_bake_tier": ev["post_bake_tier"],
                    "provenance": prov,
                }
            )
        elif prop.attributes.get("secondary_drop"):
            object_diffs.append(
                {
                    "prop_id": pid,
                    "room_id": prop.room_id,
                    "category": prop.category,
                    "status": "metastable_drop",
                    "is_original_prop": pid in intact_props,
                    "in_bounds": True,
                    "settled_before_freeze": True,
                    "before_xyz": list(prop.attributes["secondary_drop"]["initial_xyz"]),
                    "after_xyz": list(prop.attributes["secondary_drop"]["initial_xyz"]),
                    "displacement_m": 0.0,
                    "tilt_deg": 0.0,
                    "post_bake_tier": "metastable_trigger",
                    "provenance": prov,
                }
            )

    # Compile final baked 5-layer USD bundle
    manifest = compile_indoor_world(baked_spec, registry, out_dir)
    causal_manifest = summarize_causal_bake(
        source_world_id=intact_spec.meta.world_id,
        baked_world_id=baked_spec.meta.world_id,
        bake_seconds=bake_seconds,
        bake_elapsed_seconds=elapsed_ticks / hz,
        causal_plan=causal_plan,
        total_objects=len(manifest.objects),
        object_diffs=object_diffs,
        released_batches=sorted(released_batches),
    )
    (out_dir / "causal_damage_manifest.json").write_text(
        json.dumps(causal_manifest, indent=2, ensure_ascii=False)
    )
    return baked_spec, causal_manifest
