"""M8 Full 6-Theme Parity Build, GPU PhysX/RTX Verification, and Report Runner (4090-3).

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
import time
import traceback
import uuid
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


def _measure_drift_stats(
    env: Any,
    steps: int,
    *,
    affected_ids: set[str] | None = None,
) -> dict[str, Any]:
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
    affected_max_mm = 0.0
    affected_dyn_count = 0
    for p in dyn_prims:
        name = p.GetName()
        p0 = t0_pos[name]
        p1 = tuple(
            UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        )
        d_mm = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2) * 1000.0
        if d_mm > max_mm:
            max_mm = d_mm
        if affected_ids is not None and name in affected_ids:
            affected_dyn_count += 1
            if d_mm > affected_max_mm:
                affected_max_mm = d_mm
    return {
        "max_drift_mm": round(max_mm, 4),
        "dynamic_bodies_measured": len(dyn_prims),
        "affected_dynamic_bodies_measured": affected_dyn_count,
        "affected_max_drift_mm": round(affected_max_mm, 4),
    }


def _measure_max_drift_mm(env: Any, steps: int) -> float:
    return float(_measure_drift_stats(env, steps)["max_drift_mm"])


def _find_audit_dir(data_root: Path) -> Path:
    for cand in (
        Path("audit"),
        data_root / "assets/registry/audit",
        data_root / "reports/m4/phase1_jOG7sy/audit",
    ):
        if cand.exists() and any(cand.glob("part*.jsonl")):
            return cand
    return Path("audit")


def _resolve_assets_and_catalog(procedural_only: bool = False) -> tuple[Any, Any]:
    from sillage.assets.registry import AssetRegistry
    from sillage.config import default_assets_dir
    from sillage.worldgen.templates.residence import catalog

    if procedural_only:
        return AssetRegistry([]), None

    data_root = default_assets_dir()
    idx_path = data_root / "assets/registry/asset_index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(
            f"Asset index not found at {idx_path}. Run `python -m sillage.assets.registry` "
            f"or pass `--procedural-only` for zero-external-asset procedural runs."
        )
    assets = AssetRegistry.load(idx_path)
    gen3d_dir = _find_gen3d_dir(data_root)
    audit_dir = _find_audit_dir(data_root)
    choose = catalog(audit_dir, extra_assets_dir=gen3d_dir)
    return assets, choose


def _capture_stage_state_signature(stage: Any, world_root: str = "/World") -> dict[str, Any]:
    from pxr import UsdGeom

    vis_items: set[str] = set()
    props_root = stage.GetPrimAtPath(f"{world_root}/Props")
    if props_root and props_root.IsValid():
        for p in props_root.GetChildren():
            if p.GetName().startswith("live_item_"):
                if UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible:
                    vis_items.add(p.GetName())

    vis_spills: set[str] = set()
    phys_root = stage.GetPrimAtPath(f"{world_root}/PhysicsOverrides")
    if phys_root and phys_root.IsValid():
        for p in phys_root.GetChildren():
            if p.GetName().startswith("live_spill_"):
                if UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible:
                    vis_spills.add(p.GetName())

    light_intensities: dict[str, float] = {}
    lights_root = stage.GetPrimAtPath(f"{world_root}/Disturbances/Lights")
    if lights_root and lights_root.IsValid():
        for p in lights_root.GetChildren():
            if p.GetName().startswith("RoomLight_"):
                attr = p.GetAttribute("inputs:intensity")
                if attr and attr.IsValid():
                    val = attr.Get()
                    if val is not None:
                        light_intensities[p.GetName()] = round(float(val), 2)

    return {
        "visible_live_items": sorted(vis_items),
        "visible_live_spills": sorted(vis_spills),
        "room_light_intensities": light_intensities,
    }


def run_build_all(out_root: Path, themes: list[str], *, procedural_only: bool = False) -> None:
    from sillage.runtime.actors.behavior_system import attach_simlife_behaviors
    from sillage.worldgen.indoor_compiler import compile_indoor_world
    from sillage.worldgen.modular.building_v2 import build_v2_building

    if not themes:
        raise ValueError("Refusing to run build_all with an empty theme list")

    out_root.mkdir(parents=True, exist_ok=True)
    batch_id = f"batch_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    assets, choose = _resolve_assets_and_catalog(procedural_only=procedural_only)

    # Invalidate stale top-level report so old results can never mask a new build
    for stale_top in ("m8_all_themes_summary.json", "m9_all_themes_summary.json", "index.html"):
        p_stale = out_root / stale_top
        if p_stale.exists():
            p_stale.unlink()

    summary_rows: dict[str, Any] = {}
    for idx, theme in enumerate(themes):
        seed = 8100 + idx * 17
        t_dir = out_root / theme
        t_dir.mkdir(parents=True, exist_ok=True)

        # Immediately invalidate stale per-theme verification artifacts on rebuild
        for stale_name in (
            "verify_summary.json",
            "l2_state_t60.json",
            "L2_snapshot_t60",
            "L3_natural_d7",
            "L3_natural_d7_pre",
            "images",
        ):
            sp = t_dir / stale_name
            if sp.exists():
                if sp.is_dir():
                    shutil.rmtree(sp)
                else:
                    sp.unlink()

        l1_spec, meta = build_v2_building(
            theme=theme,
            world_id=f"m9_{theme}",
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

        # Preserve real hinged doors (`closed_pushable`) in L1_live so actuators drive real RevoluteJoints
        live_base = l1_spec.model_copy(deep=True)
        for op in live_base.structure.openings:
            if op.door_mode == "closed_pushable":
                op.initial_angle_deg = 25.0
        live_spec, attach_meta = attach_simlife_behaviors(live_base, theme=theme, num_actors=6, seed=seed)
        live_dir = t_dir / "L1_live"
        if live_dir.exists():
            shutil.rmtree(live_dir)
        live_manifest = compile_indoor_world(live_spec, assets, live_dir)
        (live_dir / "simlife_meta.json").write_text(json.dumps(attach_meta, indent=2, ensure_ascii=False))

        hy3d_count = sum(1 for o in l1_manifest.objects if "hy3d" in (o.asset_id or ""))
        row = {
            "batch_id": batch_id,
            "procedural_only": bool(procedural_only),
            "l1_spec_sha256": l1_manifest.spec_sha256,
            "live_spec_sha256": live_manifest.spec_sha256,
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
            f"[M9 BUILD] batch={batch_id} {theme}: inferred={row['inferred_theme']} rooms={row['rooms_count']} "
            f"(irregular={row['irregular_rooms_count']}) objs={row['l1_objects']} "
            f"sec_groups={row['secondary_groups_count']} hy3d={hy3d_count}",
            flush=True,
        )

    batch_meta = {
        "batch_id": batch_id,
        "procedural_only": bool(procedural_only),
        "expected_themes": list(themes),
        "themes": summary_rows,
    }
    (out_root / "build_all_summary.json").write_text(json.dumps(batch_meta, indent=2, ensure_ascii=False))


def run_verify_theme(
    out_root: Path,
    theme: str,
    sim_seconds: float = 120.0,
    *,
    procedural_only: bool = False,
) -> None:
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
        build_summary_path = t_dir / "build_summary.json"
        if not build_summary_path.is_file():
            raise FileNotFoundError(f"Missing build_summary.json in {t_dir}; run --stage build_all first")
        build_meta = json.loads(build_summary_path.read_text(encoding="utf-8"))
        batch_id = build_meta.get("batch_id")
        if bool(build_meta.get("procedural_only", False)) != bool(procedural_only):
            raise ValueError(
                f"Asset mode mismatch for {theme}: build procedural_only={build_meta.get('procedural_only')} "
                f"!= verify procedural_only={procedural_only}"
            )
        img_dir = t_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        assets, _ = _resolve_assets_and_catalog(procedural_only=procedural_only)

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
            l2_beh_summary_t60: dict[str, Any] | None = None
            l2_body_transforms_t60: dict[str, Any] = {}
            l2_door_measured_t60: dict[str, float] = {}
            l2_snap_time_s: float = total_s * 0.5
            l2_snap_tick_actual: int = snap_tick
            l2_stage_sig_t60: dict[str, Any] = {}
            l2_keyframes: list[str] = []

            for tick in range(total_ticks):
                render_now = (0 <= (snap_tick - (tick + 1)) <= 4) or (tick == total_ticks - 1)
                env2.step(cmd, render=render_now)
                if tick % 30 == 0:
                    for aid, st in env2.engine.actors._states.items():
                        pos_hist[aid].append((st.x, st.y, st.z))
                    for tel in env2.engine.actors.telemetry.values():
                        if not tel.get("animation_driven", True):
                            anim_missing += 1
                if env2.clock.tick == snap_tick:
                    snap = env2.snapshot()
                    snap.save(snap_path)
                    l2_snap_tick_actual = int(env2.clock.tick)
                    l2_snap_time_s = round(env2.clock.seconds, 3)
                    l2_beh_summary_t60 = env2.engine.behaviors.summary()
                    l2_body_transforms_t60 = snap.transforms
                    l2_door_measured_t60 = dict(snap.events.get("door_measured_angles_deg", {}))
                    l2_actor_states_t60 = {
                        aid: {
                            "x": st.x, "y": st.y, "z": st.z,
                            "yaw_rad": st.yaw_rad, "activity": st.activity,
                        }
                        for aid, st in env2.engine.actors._states.items()
                    }
                    l2_stage_sig_t60 = _capture_stage_state_signature(env2.stage, env2.world_root)
                    data = rgb2.get_data()
                    if data is not None and data.size:
                        arr = np.asarray(data)[..., :3].copy().astype(np.uint8)
                        imageio.imwrite(img_dir / "L2_live_t60.jpg", arr, quality=88)
                        l2_keyframes.append("L2_live_t60.jpg")
                if env2.clock.tick == snap_tick + cont_ticks:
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

            # Restore t=60s snapshot from disk & verify 0.0m determinism + stage prim & light cleanliness
            loaded = WorldState.load(snap_path, env2)
            env2.restore(loaded)
            restored_stage_sig = _capture_stage_state_signature(env2.stage, env2.world_root)
            restore_items_ok = restored_stage_sig["visible_live_items"] == l2_stage_sig_t60.get("visible_live_items", [])
            restore_spills_ok = restored_stage_sig["visible_live_spills"] == l2_stage_sig_t60.get("visible_live_spills", [])
            ref_lights = l2_stage_sig_t60.get("room_light_intensities", {})
            cur_lights = restored_stage_sig["room_light_intensities"]
            restore_light_err = max(
                (abs(cur_lights.get(k, -1.0) - v) for k, v in ref_lights.items()),
                default=0.0,
            )
            restore_stage_ok = bool(restore_items_ok and restore_spills_ok and restore_light_err < 1.0)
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

        # Export & compile L2 snapshot strictly from the single synchronized `snap_tick` physical capture
        assert l2_beh_summary_t60 is not None
        l2_spec, l1_l2_ledger = export_snapshot_as_world_spec(
            live_spec,
            l2_beh_summary_t60,
            actor_states=l2_actor_states_t60,
            body_transforms=l2_body_transforms_t60,
            door_measured_angles_deg=l2_door_measured_t60,
            sim_time_s=l2_snap_time_s,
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
            affected_id_set = {d["prop_id"] for d in causal_manifest["objects"]}
            l3_drift_stats = _measure_drift_stats(env3, steps=1800, affected_ids=affected_id_set)
            l3_drift_mm = float(l3_drift_stats["max_drift_mm"])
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
            json.dumps(
                {
                    "geometry_stage": "physx_baked",
                    "physx_baked": True,
                    "continuous_from_L2": cont_l2,
                    "variants": l4_vars,
                },
                indent=2,
                ensure_ascii=False,
            )
        )

        all_spills = list(full_beh_summary.get("dynamic_spills", {}).values())
        spills_created = len(all_spills)
        spills_cleaned = sum(1 for s in all_spills if not s.get("active"))
        total_leaks = l1_leaks + l2_leaks + l3_leaks

        # Fail loudly if required causal_manifest keys are missing
        pre_freeze_ok = bool(causal_manifest["pre_freeze_converged"])
        escaped_oob_count = int(causal_manifest["escaped_out_of_bounds_count"])
        fell_through_floor_total = int(causal_manifest["fell_through_floor_count"])
        orig_fell_count = int(causal_manifest["original_props_fell_through_floor_count"])
        debris_fell_count = int(causal_manifest["spawned_debris_fell_through_floor_count"])
        unsettled_count = int(causal_manifest["unsettled_before_freeze_count"])

        # Independent USD & snapshot truth audit (re-opens layers from disk)
        from sillage.verification.truth_audit import audit_theme_bundle

        truth_audit = audit_theme_bundle(t_dir)
        (t_dir / "truth_audit.json").write_text(json.dumps(truth_audit, indent=2, ensure_ascii=False))

        passed = (
            l1_drift_mm < 1.0
            and pre_freeze_ok
            and escaped_oob_count == 0
            and l3_drift_mm < 1.0
            and door_angle_ok
            and moving_actors == len(actor_ids)
            and anim_missing == 0
            and restore_err < 1e-4
            and restore_stage_ok
            and cont_err < 0.01
            and full_beh_summary["contentions"] >= 1
            and len(full_beh_summary["moved_props"]) >= 1
            and sc_d7["relocated_props_count"] == 0
            and len(cont_l2) == 6
            and bool(l4_vars)
            and all(v["all_clearances_verified"] for v in l4_vars)
            and total_leaks == 0
            and bool(truth_audit["passed"])
        )

        result = {
            "batch_id": batch_id,
            "procedural_only": bool(procedural_only),
            "l1_spec_sha256": build_meta.get("l1_spec_sha256"),
            "live_spec_sha256": build_meta.get("live_spec_sha256"),
            "stage_completed": True,
            "theme": theme,
            "passed": passed,
            "truth_audit_passed": bool(truth_audit["passed"]),
            "truth_audit_summary": {
                "all_floors_reachable": truth_audit["l1_connectivity"]["all_floors_reachable"],
                "blocked_stairs": truth_audit["l1_connectivity"]["blocked_stairs"],
                "prop_errors": len(truth_audit["l2_consistency"]["prop_errors"]),
                "actor_errors": len(truth_audit["l2_consistency"]["actor_errors"]),
                "door_errors": len(truth_audit["l2_consistency"]["door_errors"]),
                "pickup_errors": len(truth_audit["l2_consistency"]["pickup_errors"]),
                "l4_usd_intersections": truth_audit["l4_usd_clearance"]["intersection_count"],
                "breach_checks_passed": all(b["passed"] for b in truth_audit["breach_query_checks"]),
            },
            "L1": {
                "drift_30s_mm": l1_drift_mm,
                "door_hinge_probe_ok": door_angle_ok,
                "door_peak_deg": door_peak_deg,
                "images": l1_images,
                "stage_cache_leaks": l1_leaks,
            },
            "L2": {
                "sim_seconds": total_s,
                "snapshot_tick": l2_snap_tick_actual,
                "snapshot_time_s": l2_snap_time_s,
                "moving_actors": moving_actors,
                "actor_count": len(actor_ids),
                "multifloor_actors": multifloor_actors,
                "elevator_trips": elev_trips,
                "anim_missing_steps": anim_missing,
                "restore_60s_err_m": round(restore_err, 6),
                "restore_stage_clean": restore_stage_ok,
                "restore_light_err": round(restore_light_err, 4),
                "continue_10s_err_m": round(cont_err, 6),
                "activities_logged": full_beh_summary["activities_logged"],
                "resource_contentions": full_beh_summary["contentions"],
                "moved_props_count": len(full_beh_summary["moved_props"]),
                "snapshot_moved_props_count": len(l2_beh_summary_t60["moved_props"]),
                "spawned_surface_items_count": len(full_beh_summary["spawned_surface_items"]),
                "snapshot_spawned_surface_items_count": len(l2_beh_summary_t60["spawned_surface_items"]),
                "light_overrides_count": len(full_beh_summary["light_overrides"]),
                "snapshot_light_overrides_count": len(l2_beh_summary_t60["light_overrides"]),
                "spills_created": spills_created,
                "spills_cleaned": spills_cleaned,
                "snapshot_active_spills_count": len(l1_l2_ledger["active_spills"]),
                "l2_objects": len(l2_manifest.objects),
                "keyframes": l2_keyframes,
                "stage_cache_leaks": l2_leaks,
            },
            "L3_L4": {
                "geometry_stage": "physx_baked",
                "relocated_props_count": sc_d7["relocated_props_count"],
                "original_props_released": sc_d7["original_props_released"],
                "bake_batches_executed": causal_manifest["bake_batches_executed"],
                "original_props_affected": causal_manifest["original_props_affected_count"],
                "pre_freeze_converged": pre_freeze_ok,
                "max_settle_residual_m": causal_manifest["max_settle_residual_m"],
                "unsettled_before_freeze_count": unsettled_count,
                "escaped_out_of_bounds_count": escaped_oob_count,
                "frozen_affected_count": causal_manifest["frozen_affected_count"],
                "interactive_affected_count": causal_manifest["interactive_affected_count"],
                "cross_floor_falls": fell_through_floor_total,
                "original_props_fell_through_floor": orig_fell_count,
                "spawned_debris_fell_through_floor": debris_fell_count,
                "drift_30s_mm": l3_drift_mm,
                "dynamic_bodies_measured": l3_drift_stats["dynamic_bodies_measured"],
                "affected_dynamic_bodies_measured": l3_drift_stats["affected_dynamic_bodies_measured"],
                "affected_dynamic_drift_30s_mm": l3_drift_stats["affected_max_drift_mm"],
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
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(2)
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

    if not themes:
        raise SystemExit("ERROR: report requires at least one theme")

    build_all_path = out_root / "build_all_summary.json"
    if not build_all_path.is_file():
        raise SystemExit(f"ERROR: missing {build_all_path}; run --stage build_all first")
    build_raw = json.loads(build_all_path.read_text(encoding="utf-8"))
    expected_batch_id = build_raw.get("batch_id") if isinstance(build_raw, dict) and "themes" in build_raw else None
    expected_proc_only = build_raw.get("procedural_only") if isinstance(build_raw, dict) and "themes" in build_raw else None
    build_all = build_raw["themes"] if isinstance(build_raw, dict) and "themes" in build_raw else build_raw

    rows: dict[str, Any] = {}
    errors: list[str] = []
    collage_tiles: list[tuple[str, Any]] = []
    for theme in themes:
        t_dir = out_root / theme
        b_path = t_dir / "build_summary.json"
        v_path = t_dir / "verify_summary.json"
        if not b_path.is_file():
            errors.append(f"{theme}: missing build_summary.json")
            continue
        b = json.loads(b_path.read_text(encoding="utf-8"))
        if expected_batch_id and b.get("batch_id") != expected_batch_id:
            errors.append(f"{theme}: build batch_id mismatch ({b.get('batch_id')} != {expected_batch_id})")
        if not v_path.is_file():
            errors.append(f"{theme}: missing verify_summary.json (verification stage not run)")
            continue
        v = json.loads(v_path.read_text(encoding="utf-8"))
        if not v.get("stage_completed", False):
            errors.append(f"{theme}: verify_summary missing stage_completed=True")
        if b.get("batch_id") is None or v.get("batch_id") != b.get("batch_id"):
            errors.append(f"{theme}: verify batch_id mismatch ({v.get('batch_id')} != {b.get('batch_id')})")
        if bool(v.get("procedural_only", False)) != bool(b.get("procedural_only", False)):
            errors.append(f"{theme}: procedural_only mismatch between build and verify")
        if b.get("l1_spec_sha256") and v.get("l1_spec_sha256") != b.get("l1_spec_sha256"):
            errors.append(f"{theme}: l1_spec_sha256 mismatch between build and verify")
        if not v.get("passed", False):
            errors.append(f"{theme}: verification failed")
        rows[theme] = {"build": b, "verify": v}
        corr_img = t_dir / "images" / "L1_f0_corridor.jpg"
        if corr_img.exists():
            collage_tiles.append((theme, imageio.imread(corr_img)))

    all_passed = (
        len(themes) > 0
        and len(rows) == len(themes)
        and len(errors) == 0
        and all(r["verify"].get("passed", False) for r in rows.values())
    )
    summary = {
        "batch_id": expected_batch_id,
        "procedural_only": expected_proc_only,
        "expected_themes": list(themes),
        "themes_verified": len(rows),
        "all_passed": all_passed,
        "errors": errors,
        "results": rows,
    }
    (out_root / "m9_all_themes_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_root / "m8_all_themes_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    if len(collage_tiles) == 6:
        h, w, _ = collage_tiles[0][1].shape
        grid = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
        for idx, (_, img) in enumerate(collage_tiles):
            r, c = divmod(idx, 3)
            grid[r * h : (r + 1) * h, c * w : (c + 1) * w, :] = img[:h, :w, :3]
        imageio.imwrite(out_root / "m9_six_themes_overview.jpg", grid, quality=90)

    cards = []
    for theme, rec in rows.items():
        v = rec["verify"]
        b = rec["build"]
        imgs_html = ""
        for fname in (v["L1"]["images"][:2] + v["L2"]["keyframes"][:1] + v["L3_L4"]["images"][:2]):
            rel = f"{theme}/images/{fname}"
            imgs_html += f'<figure><img src="{html.escape(rel)}" /><figcaption>{html.escape(fname)}</figcaption></figure>'
        lc = v["L3_L4"].get("lifecycle_summary", {})
        cards.append(
            f"<section><h2>{html.escape(theme)} — passed={v['passed']}</h2>"
            f"<p>Rooms: {b.get('rooms_count')} (irregular={b.get('irregular_rooms_count')}), "
            f"Objs: {b.get('l1_objects')}, L1 drift: {v['L1']['drift_30s_mm']} mm, "
            f"L3 drift: {v['L3_L4']['drift_30s_mm']} mm, Contentions: {v['L2']['resource_contentions']}, "
            f"Moved: {v['L2']['moved_props_count']}, Daily→Damaged: {lc.get('daily_then_damaged_count', 0)}, "
            f"OBB recovered: {v['L3_L4']['obb_recovered_from_aabb_blocked']}, "
            f"TruthAudit: {v.get('truth_audit_passed')}</p>"
            f"<div class='grid'>{imgs_html}</div></section>"
        )
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Sillage M9 6-Theme Truth-Verified Parity</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:24px;background:#111;color:#eee}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}"
        "figure{margin:0;background:#1c1c1c;padding:8px;border-radius:8px}img{width:100%;border-radius:4px}"
        "figcaption{font-size:12px;color:#aaa;margin-top:4px}</style></head><body>"
        f"<h1>M9 Full 6-Theme Truth-Verified Report (all_passed={all_passed}, batch={expected_batch_id})</h1>"
        + (f"<pre>{html.escape(json.dumps(errors, indent=2))}</pre>" if errors else "")
        + "".join(cards)
        + "</body></html>"
    )
    (out_root / "index.html").write_text(html_doc, encoding="utf-8")
    print(f"[M9 REPORT] batch={expected_batch_id} themes={len(rows)}/{len(themes)} all_passed={all_passed} errors={len(errors)}", flush=True)
    if not all_passed:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build_all", "verify_theme", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--theme", default=None)
    ap.add_argument("--themes", default=",".join(ALL_THEMES))
    ap.add_argument("--sim-seconds", type=float, default=120.0)
    ap.add_argument(
        "--procedural-only",
        action="store_true",
        help="Build/run with procedural geometry and zero external asset packs (empty AssetRegistry).",
    )
    args = ap.parse_args()

    out_root = Path(args.out)
    themes = [t.strip() for t in args.themes.split(",") if t.strip()]
    if args.stage == "build_all":
        run_build_all(out_root, themes, procedural_only=args.procedural_only)
    elif args.stage == "verify_theme":
        if not args.theme:
            raise SystemExit("--theme is required for verify_theme")
        run_verify_theme(
            out_root,
            args.theme,
            sim_seconds=args.sim_seconds,
            procedural_only=args.procedural_only,
        )
    elif args.stage == "report":
        run_report(out_root, themes)


if __name__ == "__main__":
    main()
