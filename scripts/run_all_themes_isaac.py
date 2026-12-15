"""M8 Full 6-Theme Parity Build, GPU PhysX/RTX Verification, and Report Runner (Isaac Sim 5.1 GPU).

Verifies all 6 building themes (hospital_clinic, office_lab, dorm_apartment,
warehouse_factory, retail_mall, hotel_residence) against the M7 hospital standard:
  1. Empty-shell reverse inference + irregular wing partitioning + 36-role furniture groups
     + large-room dual groups + multi-bay corridor lighting (L1_intact)
  2. 120s robot-free SimLife rollout with contention & 5 environmental side effects +
     60s exact disk snapshot/restore + L2_snapshot export (L1_live -> L2)
  3. Snapshot-branched batched PhysX causal disaster (0 relocation natural D7 + ceiling
     slanted slab) + 30s settle + OBB void pockets + L1->L2->L3 lifecycle diff +
     continuous L2 occupants + 3 frozen L4 survivor variants (L2 -> L3 -> L4)

Stages:
  build_all                - CPU/USD compile L1_intact + L1_live for all 6 themes
  verify_theme --theme X   - Single SimulationApp GPU run verifying L1 -> L2 -> L3 -> L4 for theme X
  report                   - Aggregate all 6 themes into m8_all_themes_summary.json + gallery + collage
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

ALL_THEMES = (
    "hospital_clinic",
    "office_lab",
    "dorm_apartment",
    "warehouse_factory",
    "retail_mall",
    "hotel_residence",
)


def _find_gen3d_dir(data_root: Path) -> Path | None:
    for cand in (
        data_root / "assets/generated_m6",
        data_root / "reports/m6/generated_assets",
        data_root / "assets/generated",
    ):
        if cand.exists():
            return cand
    return None


def _world_stage_leaks() -> int:
    from pxr import UsdUtils

    return len(
        [
            st
            for st in UsdUtils.StageCache.Get().GetAllStages()
            if st.GetRootLayer().identifier.endswith("world.usda")
        ]
    )


def _render_views_bright(
    env: Any,
    rgb: Any,
    views: dict[str, Any],
    out_dir: Path,
    *,
    prefix: str = "",
) -> list[str]:
    import imageio.v2 as imageio
    import numpy as np
    from sillage.runtime.embodiments.base import CameraPoseCommand

    out_dir.mkdir(parents=True, exist_ok=True)
    prev_flicker = list(env.engine.lighting.flicker_rooms)
    env.engine.lighting.flicker_rooms = []
    for rid in prev_flicker:
        try:
            env.engine.lighting.set_room(env.stage, rid, 1.0)
        except Exception:
            pass

    saved: list[str] = []
    try:
        for name, (eye, look) in views.items():
            cmd = CameraPoseCommand(pos_xyz=eye, lookat_xyz=look, mode="pose")
            for _ in range(10):
                env.step(cmd, render=True)
            data = rgb.get_data()
            if data is not None and data.size:
                arr = np.asarray(data)[..., :3].copy().astype(np.uint8)
                fname = f"{prefix}{name}.jpg"
                imageio.imwrite(out_dir / fname, arr, quality=88)
                saved.append(fname)
    finally:
        env.engine.lighting.flicker_rooms = prev_flicker
    return saved


def _measure_max_drift_mm(env: Any, steps: int) -> float:
    from pxr import Usd, UsdGeom, UsdPhysics

    from sillage.runtime.embodiments.base import CameraPoseCommand

    props_root = env.stage.GetPrimAtPath("/World/Props")
    dyn_prims = []
    if props_root and props_root.IsValid():
        for p in props_root.GetChildren():
            if not p.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            rb = UsdPhysics.RigidBodyAPI(p)
            if rb.GetKinematicEnabledAttr().Get() or not rb.GetRigidBodyEnabledAttr().Get():
                continue
            dyn_prims.append(p)

    # Settle warmup 1.0s (60 steps) before baseline sample
    cmd = CameraPoseCommand(pos_xyz=(2.0, 6.5, 1.7), lookat_xyz=(10.0, 6.5, 1.4), mode="pose")
    for _ in range(60):
        env.step(cmd, render=False)

    t0_pos = {
        p.GetName(): tuple(
            UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        )
        for p in dyn_prims
    }
    for _ in range(steps):
        env.step(cmd, render=False)

    max_mm = 0.0
    for p in dyn_prims:
        p0 = t0_pos[p.GetName()]
        p1 = tuple(
            UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        )
        d_mm = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2) * 1000.0
        if d_mm > max_mm:
            max_mm = d_mm
    return round(max_mm, 4)


def run_build_all(out_root: Path, themes: list[str]) -> None:
    from sillage.assets.registry import AssetRegistry
    from sillage.runtime.actors.behavior_system import attach_simlife_behaviors
    from sillage.worldgen.indoor_compiler import compile_indoor_world
    from sillage.worldgen.modular.building_v2 import build_v2_building
    from sillage.worldgen.templates.residence import catalog

    out_root.mkdir(parents=True, exist_ok=True)
    data_root = Path(os.environ.get("SILLAGE_ASSETS_DIR", os.environ.get("DATA_INFRA_ROOT", str(Path.home() / ".cache" / "sillage" / "assets"))))
    assets = AssetRegistry.load(data_root / "assets/registry/asset_index.json")
    gen3d_dir = _find_gen3d_dir(data_root)
    choose = catalog(Path("audit"), extra_assets_dir=gen3d_dir)

    summary_rows: dict[str, Any] = {}
    for idx, theme in enumerate(themes):
        seed = 8100 + idx * 17
        t_dir = out_root / theme
        t_dir.mkdir(parents=True, exist_ok=True)

        l1_spec, meta = build_v2_building(
            theme=theme,
            world_id=f"m8_{theme}",
            seed=seed,
            state="normal",
            choose=choose,
            reverse_infer_from_shell=True,
        )
        l1_dir = t_dir / "L1_intact"
        if l1_dir.exists():
            shutil.rmtree(l1_dir)
        l1_manifest = compile_indoor_world(l1_spec, assets, l1_dir)
        (l1_dir / "modular_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        live_base = l1_spec.model_copy(deep=True)
        for op in live_base.structure.openings:
            if op.door_mode == "closed_pushable":
                op.door_mode = "ajar"
                op.initial_angle_deg = 25.0
        live_spec, attach_meta = attach_simlife_behaviors(live_base, theme=theme, num_actors=6, seed=seed)
        live_dir = t_dir / "L1_live"
        if live_dir.exists():
            shutil.rmtree(live_dir)
        live_manifest = compile_indoor_world(live_spec, assets, live_dir)
        (live_dir / "simlife_meta.json").write_text(json.dumps(attach_meta, indent=2, ensure_ascii=False))

        hy3d_count = sum(1 for o in l1_manifest.objects if "hy3d" in (o.asset_id or ""))
        row = {
            "theme": theme,
            "seed": seed,
            "inferred_theme": meta["program_plan"]["inferred_theme"],
            "program_mode": meta["program_plan"]["mode"],
            "style_id": meta["program_plan"]["style_id"],
            "num_floors": l1_spec.meta.num_floors,
            "rooms_count": len(l1_spec.structure.rooms),
            "irregular_rooms_count": len(meta["irregular_room_ids"]),
            "secondary_groups_count": len(meta["secondary_groups_placed"]),
            "l1_objects": len(l1_manifest.objects),
            "hy3d_specialty_objects": hy3d_count,
            "has_elevator": len(l1_spec.structure.elevators) > 0,
            "has_atrium": bool(meta["shell"]["has_atrium"]),
            "l1_live_actors": len(live_spec.actors),
            "layered_fingerprints": meta["layered_fingerprints"],
        }
        summary_rows[theme] = row
        (t_dir / "build_summary.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
        print(
            f"[M8 BUILD] {theme}: inferred={row['inferred_theme']} rooms={row['rooms_count']} "
            f"(irregular={row['irregular_rooms_count']}) objs={row['l1_objects']} "
            f"sec_groups={row['secondary_groups_count']} hy3d={hy3d_count}",
            flush=True,
        )

    (out_root / "build_all_summary.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False))


def run_verify_theme(out_root: Path, theme: str, sim_seconds: float = 120.0) -> None:
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "physics_gpu": 0,
            "extra_args": [
                arg
                for ext in (
                    "omni.anim.graph.schema",
                    "omni.anim.graph.core",
                    "omni.anim.retarget.core",
                    "omni.anim.people",
                )
                for arg in ("--enable", ext)
            ],
        }
    )
    try:
        import imageio.v2 as imageio
        import numpy as np
        import omni.replicator.core as rep
        from pxr import Usd, UsdGeom, UsdPhysics

        from sillage.assets.registry import AssetRegistry
        from sillage.queries.offline import diff_lifecycle
        from sillage.runtime.actors.behavior_system import export_snapshot_as_world_spec
        from sillage.runtime.embodiments.base import CameraPoseCommand
        from sillage.runtime.embodiments.free_camera import FreeCameraAgent
        from sillage.runtime.world_env import WorldEnv
        from sillage.runtime.world_state import WorldState
        from sillage.specs.manifest import WorldManifest
        from sillage.specs.world_spec import WorldSpec
        from sillage.worldgen.damage.causal_planner import (
            DisasterEventSpec,
            plan_causal_disaster,
        )
        from sillage.worldgen.damage.physics_baker import bake_causal_world
        from sillage.worldgen.damage.survivor_variants import (
            evaluate_continuous_l2_actors,
            generate_frozen_l4_variants,
        )
        from sillage.worldgen.indoor_compiler import compile_indoor_world
        from sillage.worldgen.navigation.traversability3d import measure_void_pockets

        t_dir = out_root / theme
        img_dir = t_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        data_root = Path(os.environ.get("SILLAGE_ASSETS_DIR", os.environ.get("DATA_INFRA_ROOT", str(Path.home() / ".cache" / "sillage" / "assets"))))
        assets = AssetRegistry.load(data_root / "assets/registry/asset_index.json")

        l1_dir = t_dir / "L1_intact"
        live_dir = t_dir / "L1_live"
        meta = json.loads((l1_dir / "modular_meta.json").read_text())

        # =====================================================================
        # 1. Verify L1_intact: 30s settle + door hinge probe + RTX renders
        # =====================================================================
        cam1 = FreeCameraAgent(focal_length_mm=10.5, control_hz=60)
        env = WorldEnv(l1_dir, cam1)
        rp = rgb = None
        try:
            env.load()
            rp = rep.create.render_product(cam1.camera_path, (960, 540))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach([rp])
            env.reset()

            # 30s PhysX settle (1800 steps @ 60 Hz)
            l1_drift_mm = _measure_max_drift_mm(env, steps=1800)

            # Door hinge actuation probe (measure real door leaf yaw delta)
            probe_door_id = meta.get("probe_door")
            door_angle_ok = False
            door_peak_deg = 0.0
            if probe_door_id:
                joint = env.stage.GetPrimAtPath(f"/World/Architecture/Door_{probe_door_id}_hinge")
                dprim = env.stage.GetPrimAtPath(f"/World/Architecture/Door_{probe_door_id}")
                if joint and joint.IsValid() and dprim and dprim.IsValid():
                    drive = UsdPhysics.DriveAPI.Get(joint, "angular")
                    if drive:
                        if not drive.GetTargetPositionAttr().HasAuthoredValue():
                            drive.CreateTargetPositionAttr(0.0)
                        m0 = UsdGeom.Xformable(dprim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        yaw0 = math.degrees(math.atan2(float(m0[0][1]), float(m0[0][0])))
                        drive.GetStiffnessAttr().Set(120.0)
                        drive.GetTargetPositionAttr().Set(45.0)
                        for _ in range(90):
                            env.step(render=False)
                        m1 = UsdGeom.Xformable(dprim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        yaw1 = math.degrees(math.atan2(float(m1[0][1]), float(m1[0][0])))
                        door_peak_deg = round(abs(((yaw1 - yaw0 + 180.0) % 360.0) - 180.0), 2)
                        drive.GetTargetPositionAttr().Set(0.0)
                        for _ in range(90):
                            env.step(render=False)
                        door_angle_ok = abs(door_peak_deg - 45.0) < 6.0

            # Render clean L1 multi-view showcase
            pick_views = {}
            for k in list(meta["views"].keys()):
                if k.startswith("f0_") or k in ("f1_corridor", "f1_core_view"):
                    pick_views[k] = meta["views"][k]
            l1_images = _render_views_bright(env, rgb, pick_views, img_dir, prefix="L1_")
        finally:
            try:
                if rp is not None:
                    if rgb is not None:
                        rgb.detach([rp.path])
                    rp.destroy()
            finally:
                env.close()

        l1_leaks = _world_stage_leaks()

        # =====================================================================
        # 2. Verify L1_live -> L2: 120s SimLife + 60s disk snapshot/restore + L2 export
        # =====================================================================
        live_spec = WorldSpec.from_yaml(live_dir / "source_spec.yaml")
        cam2 = FreeCameraAgent(focal_length_mm=10.5, control_hz=60)
        env2 = WorldEnv(live_dir, cam2)
        rp2 = rgb2 = None
        snap_path = t_dir / "l2_state_t60.json"
        if snap_path.exists():
            snap_path.unlink()
        l2_dir = t_dir / "L2_snapshot_t60"
        try:
            env2.load()
            rp2 = rep.create.render_product(cam2.camera_path, (960, 540))
            rgb2 = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb2.attach([rp2])
            env2.reset()
            f0_eye, f0_look = meta["views"]["f0_corridor"]
            cmd = CameraPoseCommand(pos_xyz=f0_eye, lookat_xyz=f0_look, mode="pose")
            actor_ids = [a.actor_id for a in live_spec.actors]
            pos_hist: dict[str, list[tuple[float, float, float]]] = {aid: [] for aid in actor_ids}
            anim_missing = 0
            total_s = float(sim_seconds)
            total_ticks = int(total_s * 60)
            snap_tick = int((total_s * 0.5) * 60)
            cont_ticks = int(10.0 * 60)
            post_snap_ref: dict[str, tuple[float, float, float]] = {}
            l2_actor_states_t60: dict[str, dict[str, Any]] = {}
            l2_keyframes: list[str] = []

            for tick in range(total_ticks):
                render_now = (0 <= (snap_tick - tick) <= 4) or (tick == total_ticks - 1)
                env2.step(cmd, render=render_now)
                if tick % 30 == 0:
                    for aid, st in env2.engine.actors._states.items():
                        pos_hist[aid].append((st.x, st.y, st.z))
                    for tel in env2.engine.actors.telemetry.values():
                        if not tel.get("animation_driven", True):
                            anim_missing += 1
                if tick == snap_tick:
                    snap = env2.snapshot()
                    snap.save(snap_path)
                    l2_actor_states_t60 = {
                        aid: {
                            "x": st.x, "y": st.y, "z": st.z,
                            "yaw_rad": st.yaw_rad, "activity": st.activity,
                        }
                        for aid, st in env2.engine.actors._states.items()
                    }
                    data = rgb2.get_data()
                    if data is not None and data.size:
                        arr = np.asarray(data)[..., :3].copy().astype(np.uint8)
                        imageio.imwrite(img_dir / "L2_live_t60.jpg", arr, quality=88)
                        l2_keyframes.append("L2_live_t60.jpg")
                if tick == snap_tick + cont_ticks:
                    post_snap_ref = {
                        aid: (st.x, st.y, st.z)
                        for aid, st in env2.engine.actors._states.items()
                    }

            full_beh_summary = env2.engine.behaviors.summary()
            elev_trips = (
                int(env2.engine.elevators._states["elev_main"].trips_completed)
                if "elev_main" in env2.engine.elevators._states
                else 0
            )

            # Restore t=60s snapshot from disk & verify 0.0m determinism
            loaded = WorldState.load(snap_path, env2)
            env2.restore(loaded)
            restore_err = max(
                (
                    math.sqrt(
                        (env2.engine.actors._states[aid].x - l2_actor_states_t60[aid]["x"]) ** 2
                        + (env2.engine.actors._states[aid].y - l2_actor_states_t60[aid]["y"]) ** 2
                        + (env2.engine.actors._states[aid].z - l2_actor_states_t60[aid]["z"]) ** 2
                    )
                    for aid in actor_ids
                ),
                default=0.0,
            )
            for _ in range(cont_ticks):
                env2.step(cmd, render=False)
            cont_err = max(
                (
                    math.sqrt(
                        (env2.engine.actors._states[aid].x - post_snap_ref[aid][0]) ** 2
                        + (env2.engine.actors._states[aid].y - post_snap_ref[aid][1]) ** 2
                        + (env2.engine.actors._states[aid].z - post_snap_ref[aid][2]) ** 2
                    )
                    for aid in actor_ids
                    if aid in post_snap_ref
                ),
                default=0.0,
            )

            final_actors = {
                aid: {
                    "x": st.x, "y": st.y, "z": st.z,
                    "yaw_rad": st.yaw_rad, "activity": st.activity,
                }
                for aid, st in env2.engine.actors._states.items()
            }
        finally:
            try:
                if rp2 is not None:
                    if rgb2 is not None:
                        rgb2.detach([rp2.path])
                    rp2.destroy()
            finally:
                env2.close()

        l2_leaks = _world_stage_leaks()
        moving_actors = sum(
            1 for pts in pos_hist.values()
            if len(pts) >= 2 and sum(
                math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
                for k in range(len(pts) - 1)
            ) > 1.5
        )
        multifloor_actors = sum(
            1 for pts in pos_hist.values()
            if len(pts) >= 2 and (max(p[2] for p in pts) - min(p[2] for p in pts)) > 1.5
        )

        # Export & compile L2 snapshot
        l2_spec, l1_l2_ledger = export_snapshot_as_world_spec(
            live_spec,
            full_beh_summary,
            actor_states=l2_actor_states_t60 or final_actors,
            sim_time_s=total_s,
            branch_suffix="L2_snapshot",
        )
        if l2_dir.exists():
            shutil.rmtree(l2_dir)
        l2_manifest = compile_indoor_world(l2_spec, assets, l2_dir)
        (l2_dir / "l1_to_l2_ledger.json").write_text(json.dumps(l1_l2_ledger, indent=2, ensure_ascii=False))

        # =====================================================================
        # 3. Verify L2 -> L3 -> L4: Natural D7 (0 relocation) + Slanted Slab + Batched Bake + OBB Voids + L4
        # =====================================================================
        l3_dir = t_dir / "L3_natural_d7"
        upper_f1 = next(r for r in l2_spec.structure.rooms if r.floor_index == 1 and r.room_id.startswith("f1_s"))
        f0_corr = next(r for r in l2_spec.structure.rooms if r.room_id == "corridor_f0")
        events = [
            DisasterEventSpec(
                event_id=f"{theme}_natural_d7",
                kind="floor_slab_breach",
                target_room_id=upper_f1.room_id,
                intensity=0.85,
                natural_in_place=True,
                select_loaded_slab_zone=True,
                batched_release=True,
                seed=8401,
            ),
            DisasterEventSpec(
                event_id=f"{theme}_corridor_slabs",
                kind="slanted_slab",
                target_room_id=f0_corr.room_id,
                intensity=0.80,
                batched_release=True,
                seed=8402,
            ),
        ]
        pre_l3_spec, plan_rep = plan_causal_disaster(l2_spec, events, branch_suffix="L3_natural_d7")
        pre_l3_dir = t_dir / "L3_natural_d7_pre"
        if pre_l3_dir.exists():
            shutil.rmtree(pre_l3_dir)
        if l3_dir.exists():
            shutil.rmtree(l3_dir)
        compile_indoor_world(pre_l3_spec, assets, pre_l3_dir)
        baked_spec, causal_manifest = bake_causal_world(
            pre_l3_dir, l2_spec, plan_rep, l3_dir, assets, bake_seconds=7.0
        )
        shutil.rmtree(pre_l3_dir, ignore_errors=True)
        (l3_dir / "disaster_plan.json").write_text(json.dumps(plan_rep, indent=2, ensure_ascii=False))

        # Settle & render L3_natural_d7
        l3_spec = WorldSpec.from_yaml(l3_dir / "source_spec.yaml")
        l3_manifest = WorldManifest.load(l3_dir / "world_manifest.json")
        cam3 = FreeCameraAgent(focal_length_mm=10.5, control_hz=60)
        env3 = WorldEnv(l3_dir, cam3)
        rp3 = rgb3 = None
        try:
            env3.load()
            rp3 = rep.create.render_product(cam3.camera_path, (960, 540))
            rgb3 = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb3.attach([rp3])
            env3.reset()
            l3_drift_mm = _measure_max_drift_mm(env3, steps=1800)
            sc_d7 = next(s for s in plan_rep["structural_changes"] if s["kind"] == "floor_slab_breach")
            lower_rm = next(r for r in baked_spec.structure.rooms if r.room_id == sc_d7["lower_room_id"])
            l3_views = {
                "f0_corridor_rubble": meta["views"]["f0_corridor"],
                "f1_breach_room": [
                    [upper_f1.bounds_xy[0][0] + 0.65, upper_f1.bounds_xy[1][1] - 0.55, upper_f1.elevation_z + 1.85],
                    [
                        0.5 * (upper_f1.bounds_xy[0][0] + upper_f1.bounds_xy[1][0]),
                        0.5 * (upper_f1.bounds_xy[0][1] + upper_f1.bounds_xy[1][1]),
                        upper_f1.elevation_z + 0.45,
                    ],
                ],
                "f0_lower_impact": [
                    [lower_rm.bounds_xy[0][0] + 0.65, lower_rm.bounds_xy[1][1] - 0.55, lower_rm.elevation_z + 1.85],
                    [
                        0.5 * (lower_rm.bounds_xy[0][0] + lower_rm.bounds_xy[1][0]),
                        0.5 * (lower_rm.bounds_xy[0][1] + lower_rm.bounds_xy[1][1]),
                        lower_rm.elevation_z + 0.65,
                    ],
                ],
            }
            l3_images = _render_views_bright(env3, rgb3, l3_views, img_dir, prefix="L3_")
        finally:
            try:
                if rp3 is not None:
                    if rgb3 is not None:
                        rgb3.detach([rp3.path])
                    rp3.destroy()
            finally:
                env3.close()

        l3_leaks = _world_stage_leaks()

        # OBB void pockets + dual-stage L1->L2->L3 lifecycle diff + continuous L2 + 3 L4 variants
        voids_f0 = measure_void_pockets(l3_spec, l3_manifest, floor_index=0, resolution_m=0.25)
        lifecycle = diff_lifecycle(l1_dir, l2_dir, l3_dir)
        cont_l2 = evaluate_continuous_l2_actors(l3_spec, l3_manifest, l1_l2_ledger["actor_snapshots"])
        l4_vars = generate_frozen_l4_variants(
            l3_spec, l3_manifest, num_variants=3, survivors_per_variant=5, base_seed=8500
        )
        (l3_dir / "lifecycle_diff.json").write_text(json.dumps(lifecycle, indent=2, ensure_ascii=False))
        (l3_dir / "l4_variants.json").write_text(
            json.dumps({"continuous_from_L2": cont_l2, "variants": l4_vars}, indent=2, ensure_ascii=False)
        )

        all_spills = list(full_beh_summary.get("dynamic_spills", {}).values())
        spills_created = len(all_spills)
        spills_cleaned = sum(1 for s in all_spills if not s.get("active"))
        total_leaks = l1_leaks + l2_leaks + l3_leaks

        passed = (
            l1_drift_mm < 1.0
            and l3_drift_mm < 1.0
            and door_angle_ok
            and moving_actors == len(actor_ids)
            and anim_missing == 0
            and restore_err < 1e-4
            and cont_err < 1e-3
            and full_beh_summary["contentions"] >= 1
            and len(full_beh_summary["moved_props"]) >= 1
            and sc_d7["relocated_props_count"] == 0
            and len(cont_l2) == 6
            and all(v["all_clearances_verified"] for v in l4_vars)
            and total_leaks == 0
        )

        result = {
            "theme": theme,
            "passed": passed,
            "L1": {
                "drift_30s_mm": l1_drift_mm,
                "door_hinge_probe_ok": door_angle_ok,
                "door_peak_deg": door_peak_deg,
                "images": l1_images,
                "stage_cache_leaks": l1_leaks,
            },
            "L2": {
                "sim_seconds": total_s,
                "moving_actors": moving_actors,
                "actor_count": len(actor_ids),
                "multifloor_actors": multifloor_actors,
                "elevator_trips": elev_trips,
                "anim_missing_steps": anim_missing,
                "restore_60s_err_m": round(restore_err, 6),
                "continue_10s_err_m": round(cont_err, 6),
                "activities_logged": full_beh_summary["activities_logged"],
                "resource_contentions": full_beh_summary["contentions"],
                "moved_props_count": len(full_beh_summary["moved_props"]),
                "spawned_surface_items_count": len(full_beh_summary["spawned_surface_items"]),
                "light_overrides_count": len(full_beh_summary["light_overrides"]),
                "spills_created": spills_created,
                "spills_cleaned": spills_cleaned,
                "l2_objects": len(l2_manifest.objects),
                "keyframes": l2_keyframes,
                "stage_cache_leaks": l2_leaks,
            },
            "L3_L4": {
                "relocated_props_count": sc_d7["relocated_props_count"],
                "original_props_released": sc_d7["original_props_released"],
                "bake_batches_executed": causal_manifest.get("bake_batches_executed", []),
                "original_props_affected": causal_manifest.get("original_props_affected_count", 0),
                "cross_floor_falls": causal_manifest.get("cross_floor_falls_count", 0),
                "drift_30s_mm": l3_drift_mm,
                "obb_void_cells": voids_f0["void_cells"],
                "obb_recovered_from_aabb_blocked": voids_f0["recovered_from_aabb_blocked"],
                "lifecycle_summary": {
                    "L1_to_L2_changed_count": lifecycle["L1_to_L2_changed_count"],
                    "L2_to_L3_changed_count": lifecycle["L2_to_L3_changed_count"],
                    "daily_then_damaged_count": lifecycle["daily_then_damaged_count"],
                    "cross_floor_falls_count": lifecycle["cross_floor_falls_count"],
                },
                "continuous_l2_occupants": len(cont_l2),
                "l4_variants_verified": sum(1 for v in l4_vars if v["all_clearances_verified"]),
                "images": l3_images,
                "stage_cache_leaks": l3_leaks,
            },
        }
        (t_dir / "verify_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(
            f"[M8 VERIFY] {theme}: passed={passed} L1_drift={l1_drift_mm}mm L3_drift={l3_drift_mm}mm "
            f"moving={moving_actors}/{len(actor_ids)} multiF={multifloor_actors} "
            f"contentions={full_beh_summary['contentions']} moved={len(full_beh_summary['moved_props'])} "
            f"reloc={sc_d7['relocated_props_count']} obb_rec={voids_f0['recovered_from_aabb_blocked']} "
            f"leaks={total_leaks}",
            flush=True,
        )
        if not passed:
            print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        app.close()


def run_report(out_root: Path, themes: list[str]) -> None:
    import imageio.v2 as imageio
    import numpy as np

    build_all = json.loads((out_root / "build_all_summary.json").read_text()) if (out_root / "build_all_summary.json").exists() else {}
    rows: dict[str, Any] = {}
    collage_tiles: list[tuple[str, Any]] = []
    for theme in themes:
        t_dir = out_root / theme
        v_path = t_dir / "verify_summary.json"
        if not v_path.exists():
            continue
        v = json.loads(v_path.read_text())
        b = build_all.get(theme, {})
        rows[theme] = {"build": b, "verify": v}
        # Pick primary corridor view for 6-theme overview collage
        corr_img = t_dir / "images" / "L1_f0_corridor.jpg"
        if corr_img.exists():
            collage_tiles.append((theme, imageio.imread(corr_img)))

    all_passed = len(rows) == len(themes) and all(r["verify"]["passed"] for r in rows.values())
    summary = {
        "themes_verified": len(rows),
        "all_passed": all_passed,
        "results": rows,
    }
    (out_root / "m8_all_themes_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Compose 2x3 overview collage if all 6 corridor images exist
    if len(collage_tiles) == 6:
        h, w, _ = collage_tiles[0][1].shape
        grid = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
        for idx, (_, img) in enumerate(collage_tiles):
            r, c = divmod(idx, 3)
            grid[r * h : (r + 1) * h, c * w : (c + 1) * w, :] = img[:h, :w, :3]
        imageio.imwrite(out_root / "m8_six_themes_overview.jpg", grid, quality=90)

    # Simple offline HTML gallery
    cards = []
    for theme, rec in rows.items():
        v = rec["verify"]
        b = rec["build"]
        imgs_html = ""
        for fname in (v["L1"]["images"][:2] + v["L2"]["keyframes"][:1] + v["L3_L4"]["images"][:2]):
            rel = f"{theme}/images/{fname}"
            imgs_html += f'<figure><img src="{html.escape(rel)}" /><figcaption>{html.escape(fname)}</figcaption></figure>'
        cards.append(
            f"<section><h2>{html.escape(theme)} — passed={v['passed']}</h2>"
            f"<p>Rooms: {b.get('rooms_count')} (irregular={b.get('irregular_rooms_count')}), "
            f"Objs: {b.get('l1_objects')}, L1 drift: {v['L1']['drift_30s_mm']} mm, "
            f"L3 drift: {v['L3_L4']['drift_30s_mm']} mm, Contentions: {v['L2']['resource_contentions']}, "
            f"Moved: {v['L2']['moved_props_count']}, OBB recovered: {v['L3_L4']['obb_recovered_from_aabb_blocked']}</p>"
            f"<div class='grid'>{imgs_html}</div></section>"
        )
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Sillage M8 6-Theme Parity Verification</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:24px;background:#111;color:#eee}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}"
        "figure{margin:0;background:#1c1c1c;padding:8px;border-radius:8px}img{width:100%;border-radius:4px}"
        "figcaption{font-size:12px;color:#aaa;margin-top:4px}</style></head><body>"
        f"<h1>M8 Full 6-Theme Verification (all_passed={all_passed})</h1>"
        + "".join(cards)
        + "</body></html>"
    )
    (out_root / "index.html").write_text(html_doc, encoding="utf-8")
    print(f"[M8 REPORT] themes={len(rows)}/{len(themes)} all_passed={all_passed}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build_all", "verify_theme", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--theme", default=None)
    ap.add_argument("--themes", default=",".join(ALL_THEMES))
    ap.add_argument("--sim-seconds", type=float, default=120.0)
    args = ap.parse_args()

    out_root = Path(args.out)
    themes = [t.strip() for t in args.themes.split(",") if t.strip()]
    if args.stage == "build_all":
        run_build_all(out_root, themes)
    elif args.stage == "verify_theme":
        if not args.theme:
            raise SystemExit("--theme is required for verify_theme")
        run_verify_theme(out_root, args.theme, sim_seconds=args.sim_seconds)
    elif args.stage == "report":
        run_report(out_root, themes)


if __name__ == "__main__":
    main()
