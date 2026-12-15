"""Offline PhysX disaster baker: settles causal pre-bake worlds and emits causal_damage_manifest.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sillage.specs.world_spec import WorldSpec


def _matrix_to_flat_list(mat) -> list[float]:
    return [float(mat[r][c]) for r in range(4) for c in range(4)]


def _tilt_angle_deg(mat) -> float:
    """Compute angle (deg) between the object's transformed local +Z axis and world +Z."""
    # In Gf.Matrix4d row-vector convention, row 2 is the transformed local Z axis
    zx, zy, zz = float(mat[2][0]), float(mat[2][1]), float(mat[2][2])
    norm = max(math.sqrt(zx * zx + zy * zy + zz * zz), 1e-8)
    cos_a = max(-1.0, min(1.0, zz / norm))
    return round(math.degrees(math.acos(cos_a)), 2)


def bake_causal_world(
    pre_bake_dir: Path,
    intact_spec: WorldSpec,
    causal_plan: dict[str, Any],
    out_dir: Path,
    registry: Any,
    *,
    bake_seconds: float = 4.0,
    hz: float = 60.0,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Run headless PhysX simulation on `pre_bake_dir`, freeze settled poses, and recompile `out_dir`.

    Must be invoked inside an active Isaac Sim `SimulationApp`.
    """
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom

    from sillage.runtime.world_env import WorldEnv
    from sillage.worldgen.indoor_compiler import compile_indoor_world

    pre_spec = WorldSpec.from_yaml(pre_bake_dir / "source_spec.yaml")
    baked_ids = set(causal_plan.get("baked_body_ids", []))
    intact_props = {p.prop_id: p for p in intact_spec.props}

    env = WorldEnv(pre_bake_dir)
    final_matrices: dict[str, list[float]] = {}
    final_translations: dict[str, list[float]] = {}
    final_tilts: dict[str, float] = {}
    initial_translations: dict[str, list[float]] = {}
    settle_residual_m: dict[str, float] = {}

    try:
        env.load()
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
        for pid in all_tracked_ids:
            m = _world_mat(f"/World/Props/{pid}")
            if m is not None:
                t = m.ExtractTranslation()
                initial_translations[pid] = [float(t[0]), float(t[1]), float(t[2])]

        # Group baked bodies into RubbleSim-style sequential causal release batches
        # Batch 0 (structural) -> Batch 1 (heavy furniture/carts) -> Batch 2 (tabletop smalls) -> Batch 3 (fine debris)
        from pxr import UsdPhysics

        batches: dict[int, list[Any]] = {}
        for prop in pre_spec.props:
            if prop.prop_id not in baked_ids:
                continue
            b_idx = int(prop.attributes.get("bake_batch", 0))
            batches.setdefault(b_idx, []).append(prop)
        sorted_batch_ids = sorted(batches.keys())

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

        # Run offline PhysX settling (ensure enough tail settle time after final batch)
        min_tail_ticks = max(120, int(round(bake_seconds * hz)))
        last_batch_tick = max(batch_schedule.values(), default=0)
        total_ticks = max(min_tail_ticks, last_batch_tick + int(round(4.0 * hz)))
        mid_translations: dict[str, list[float]] = {}
        for tick in range(total_ticks):
            for b_idx, trig_tick in batch_schedule.items():
                if b_idx not in released_batches and tick >= trig_tick:
                    _release_batch(b_idx)
                    released_batches.add(b_idx)
            env.step(render=False)
            if tick == total_ticks - 30:
                for pid in all_tracked_ids:
                    m = _world_mat(f"/World/Props/{pid}")
                    if m is not None:
                        t = m.ExtractTranslation()
                        mid_translations[pid] = [float(t[0]), float(t[1]), float(t[2])]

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
            if pid in mid_translations:
                settle_residual_m[pid] = round(math.dist(mid_translations[pid], pos), 5)
    finally:
        env.close()

    # Build clean baked WorldSpec with exact settled 3D transforms & interaction tiers
    baked_spec = pre_spec.model_copy(deep=True)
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
            resting_fl = _floor_for_z(pos[2])
            landed_room = _room_for_xyz(pos[0], pos[1], pos[2])
            if landed_room is not None and resting_fl != origin_fl:
                prop.room_id = landed_room

            prop.attributes["baked_matrix"] = final_matrices[pid]
            prop.attributes["baked_displacement_m"] = disp
            prop.attributes["baked_tilt_deg"] = tilt
            prop.attributes["origin_floor"] = origin_fl
            prop.attributes["resting_floor"] = resting_fl
            prop.attributes["allow_overlap"] = True
            prop.attributes.pop("bake_impulse_Ns", None)
            prop.attributes.pop("bake_apply_z_frac", None)
            if prop.pose_xyz_yaw is not None:
                prop.pose_xyz_yaw = (round(pos[0], 4), round(pos[1], 4), round(pos[2], 4), prop.pose_xyz_yaw[3])

            # Freeze heavy slabs, tilted/perched rubble piles, residual sliders & toppled furniture; keep flat floor-resting small items pushable
            mass = float(prop.mass_kg or 5.0)
            room_z = next((r.elevation_z for r in baked_spec.structure.rooms if r.room_id == prop.room_id), 0.0)
            is_perched_or_tilted = (pos[2] - room_z) > 0.06 or tilt > 8.0 or settle_residual_m.get(pid, 0.0) > 0.002
            if (
                prop.attributes.get("freeze_after_bake")
                or mass >= 18.0
                or is_perched_or_tilted
                or resting_fl < origin_fl
                or prop.category in ("slab_debris", "brick_fragment", "rubble", "bookshelf", "shelf", "refrigerator", "wardrobe")
            ):
                prop.physics_mode = "static"
                prop.attributes["post_bake_tier"] = "frozen_heavy"
            else:
                prop.physics_mode = "dynamic_pushable"
                prop.attributes["post_bake_tier"] = "interactive_pushable"

            if pid not in intact_props:
                status = "spawned_debris"
            elif resting_fl < origin_fl:
                status = "fell_through_floor"
            elif tilt >= 35.0:
                status = "toppled"
            elif prop.attributes.get("former_supported_by"):
                status = "scattered_from_support" if disp > 0.05 else "shifted_on_support"
            elif disp > 0.05:
                status = "shifted"
            else:
                status = "disturbed_in_place"

            object_diffs.append(
                {
                    "prop_id": pid,
                    "room_id": prop.room_id,
                    "category": prop.category,
                    "status": status,
                    "origin_floor": origin_fl,
                    "resting_floor": resting_fl,
                    "vertical_drop_m": round(init_pos[2] - pos[2], 4),
                    "before_xyz": [round(v, 4) for v in init_pos],
                    "after_xyz": [round(v, 4) for v in pos],
                    "displacement_m": disp,
                    "tilt_deg": tilt,
                    "settle_residual_m": settle_residual_m.get(pid, 0.0),
                    "post_bake_tier": prop.attributes["post_bake_tier"],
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
    causal_manifest = {
        "source_world_id": intact_spec.meta.world_id,
        "baked_world_id": baked_spec.meta.world_id,
        "bake_seconds": bake_seconds,
        "events": causal_plan["events"],
        "structural_changes": causal_plan["structural_changes"],
        "secondary_hazards": causal_plan["secondary_hazards"],
        "metastable_drops": causal_plan["metastable_drops"],
        "total_objects": len(manifest.objects),
        "affected_count": len(object_diffs),
        "original_props_affected_count": sum(1 for d in object_diffs if d["status"] != "spawned_debris"),
        "toppled_count": sum(1 for d in object_diffs if d["status"] == "toppled"),
        "fell_through_floor_count": sum(
            1 for d in object_diffs if d.get("resting_floor", 0) < d.get("origin_floor", 0)
        ),
        "scattered_from_support_count": sum(1 for d in object_diffs if d["status"] == "scattered_from_support"),
        "spawned_debris_count": sum(1 for d in object_diffs if d["status"] == "spawned_debris"),
        "bake_batches_executed": sorted(int(b) for b in released_batches),
        "max_settle_residual_m": max(settle_residual_m.values(), default=0.0),
        "objects": object_diffs,
    }
    (out_dir / "causal_damage_manifest.json").write_text(
        json.dumps(causal_manifest, indent=2, ensure_ascii=False)
    )
    return baked_spec, causal_manifest
