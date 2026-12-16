"""M12 Verification Suite: Realtime Locomotion APIs, 50-Cycle Zero-Leak Stress, Offline SDK & HDF5/EQA Exporters."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from pxr import UsdUtils

from sillage.assets.registry import AssetRegistry
from sillage.exporters import (
    EQA_TASK_TYPES,
    export_eqa_jsonl_dataset,
    export_trajectory_hdf5,
    verify_eqa_evidence_traceability,
)
from sillage.queries.offline import OfflineWorldQuery, query_object_history
from sillage.runtime.branching import BranchManager, InterventionSpec
from sillage.runtime.isaac_adapter import IsaacLabWorldAdapter
from sillage.runtime.world_env import WorldEnv
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.life_traces import apply_life_traces
from sillage.worldgen.modular.building_v2 import build_v2_building


def _build_m12_world_bundle(tmp_path: Path):
    base, _ = build_v2_building(theme="office_lab", num_floors=2, seed=12001, reverse_infer_from_shell=False)
    l2_spec, _ = apply_life_traces(base, level="lived_in", seed=12002, density_scale=0.75)

    l1_dir = tmp_path / "L1"
    l2_dir = tmp_path / "L2"
    compile_indoor_world(base, registry=AssetRegistry([]), output_dir=l1_dir)
    compile_indoor_world(l2_spec, registry=AssetRegistry([]), output_dir=l2_dir)

    door = next(
        o
        for o in l2_spec.structure.openings
        if "corridor_f0" in o.connects and "exterior" not in o.connects and o.door_mode == "closed_pushable"
    )
    src_rm = door.connects[0] if door.connects[1] == "corridor_f0" else door.connects[1]

    bm = BranchManager(l2_dir, tmp_path / "branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=12010)
    _, b_fire_quake = bm.fork_branch(
        "quake_fire",
        disaster="composite_quake_fire",
        severity=0.80,
        target_room_id=src_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=door.opening_id, params={"initial_angle_deg": 80.0, "door_mode": "open"})],
        seed=12010,
    )
    _, b_flood = bm.fork_branch(
        "flood",
        disaster="flood",
        severity=0.85,
        target_room_id=src_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=door.opening_id, params={"initial_angle_deg": 80.0, "door_mode": "open"})],
        seed=12010,
    )
    return {
        "l1_dir": l1_dir,
        "l2_dir": l2_dir,
        "bm": bm,
        "b_norm": Path(b_norm.branch_dir),
        "b_quake_fire": Path(b_fire_quake.branch_dir),
        "b_flood": Path(b_flood.branch_dir),
        "src_rm": src_rm,
        "l2_spec": l2_spec,
    }


def test_m12_world_env_50_resets_and_50_branch_switches_zero_leaks(tmp_path: Path):
    bundle = _build_m12_world_bundle(tmp_path)
    stages_before = len(UsdUtils.StageCache.Get().GetAllStages())

    env = WorldEnv(bundle["b_norm"])
    env.load(stage_only=True)
    env.reset()
    base_prims_norm = env.prim_count()
    assert base_prims_norm > 50

    # 50 consecutive resets -> 0 Prim leaks!
    for _ in range(50):
        env.reset()
        assert env.prim_count() == base_prims_norm

    # Record composite branch prim count once, then run 50 alternating switch_branch() calls
    env.switch_branch(bundle["b_quake_fire"])
    base_prims_qf = env.prim_count()
    assert base_prims_qf > base_prims_norm

    for i in range(50):
        target = bundle["b_norm"] if i % 2 == 0 else bundle["b_quake_fire"]
        expected = base_prims_norm if i % 2 == 0 else base_prims_qf
        info = env.switch_branch(target)
        assert info["prim_count"] == expected

    env.close()
    stages_after = len(UsdUtils.StageCache.Get().GetAllStages())
    assert stages_after <= stages_before


def test_m12_perception_locomotion_realtime_apis_and_isaac_adapter(tmp_path: Path):
    bundle = _build_m12_world_bundle(tmp_path)
    src_rm = next(r for r in bundle["l2_spec"].structure.rooms if r.room_id == bundle["src_rm"])
    cx = 0.5 * (src_rm.bounds_xy[0][0] + src_rm.bounds_xy[1][0])
    cy = 0.5 * (src_rm.bounds_xy[0][1] + src_rm.bounds_xy[1][1])

    adapter = IsaacLabWorldAdapter(bundle["b_flood"], stage_only=True)
    obs0 = adapter.reset()
    assert obs0["world_id"].endswith("_flood")

    # 1. Local elevation & clearance slice
    sl = adapter.env.query_local_elevation_and_clearance_slice((cx, cy), floor_index=0, radius_m=1.2, resolution_m=0.30)
    assert sl["shape_yx"][0] >= 5 and len(sl["elevation_m"]) == sl["shape_yx"][0]
    assert len(sl["free_headroom_m"]) == sl["shape_yx"][0]

    # 2. Floor-isolated surface friction & flood water query
    w_f0 = adapter.env.query_surface_friction_and_water((cx, cy, src_rm.elevation_z + 0.02), floor_index=0)
    w_f1 = adapter.env.query_surface_friction_and_water((cx, cy, src_rm.elevation_z + 3.40), floor_index=1)
    assert w_f0["flooded"] is True and w_f0["water_depth_m"] > 0.04 and w_f0["drag_coeff"] > 0.3
    assert w_f1["flooded"] is False and w_f1["water_depth_m"] == 0.0

    # 3. Live doors & elevators query
    de = adapter.env.query_door_and_elevator_states()
    assert len(de["doors"]) >= 3

    # 4. Dual-channel RGB-D capture preserving clean ground truth
    rgb = np.full((64, 64, 3), 175, dtype=np.uint8)
    depth = np.linspace(0.8, 6.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    sem = np.ones((64, 64), dtype=np.int32)
    inst = np.arange(64 * 64, dtype=np.int32).reshape(64, 64)

    adapter.switch_branch(bundle["b_quake_fire"])
    dual = adapter.env.capture_dual_channel_rgbd(
        rgb, depth, cam_pose_xyz=(cx, cy, src_rm.elevation_z + 1.3), semantic_ids=sem, instance_ids=inst, seed=5
    )
    assert np.array_equal(dual["clean_rgb"], rgb)
    assert np.array_equal(dual["clean_depth"], depth)
    assert not np.array_equal(dual["degraded_rgb"], rgb)
    assert dual["smoke_density"] > 0.3
    assert dual["semantic_ids"].shape == (64, 64)

    # 5. Contact forces (graceful empty dict when camera-only) + set_curriculum live & branch-fork
    assert adapter.env.query_contact_forces() == {}
    c_live = adapter.set_curriculum(0.90)
    assert c_live["mode"] == "live_in_place" and c_live["scaled_smoke_zones"] >= 1
    c_fork = adapter.set_curriculum(0.50, disaster_preset="flood", branch_manager=bundle["bm"], target_room_id=bundle["src_rm"])
    assert c_fork["mode"] == "branch_fork" and c_fork["prim_count"] > 50

    obs_step, info_step = adapter.step(rgb=rgb, depth=depth, semantic_ids=sem, instance_ids=inst)
    assert "rgbd_dual_channel" in obs_step and info_step["tick"] == 1
    adapter.close()


def test_m12_offline_sdk_hdf5_and_five_task_eqa_100pct_traceability(tmp_path: Path):
    bundle = _build_m12_world_bundle(tmp_path)
    q_l1 = OfflineWorldQuery(bundle["l1_dir"])
    q_l2 = OfflineWorldQuery(bundle["l2_dir"])
    q_qf = OfflineWorldQuery(bundle["b_quake_fire"])

    # 1. All 5 Offline SDK queries
    sample_pid = q_l1.manifest.objects[0].object_id
    hist = query_object_history(sample_pid, [bundle["l1_dir"], bundle["l2_dir"], bundle["b_quake_fire"]])
    assert hist["snapshot_count"] == 3 and hist["timeline"][0]["present"] is True

    f0_rooms = [r for r in q_qf.spec.structure.rooms if r.floor_index == 0]
    r0, r1 = f0_rooms[0], f0_rooms[-1]
    p0 = (0.5 * (r0.bounds_xy[0][0] + r0.bounds_xy[1][0]), 0.5 * (r0.bounds_xy[0][1] + r0.bounds_xy[1][1]))
    p1 = (0.5 * (r1.bounds_xy[0][0] + r1.bounds_xy[1][0]), 0.5 * (r1.bounds_xy[0][1] + r1.bounds_xy[1][1]))
    reach_s = q_qf.query_reachability(p0, p1, posture="standing", floor_index=0)
    reach_p = q_qf.query_reachability(p0, p1, posture="prone", floor_index=0)
    assert "reachable" in reach_s and "required_tier" in reach_p

    vis = q_qf.query_visibility(
        (r0.bounds_xy[0][0] + 0.4, r0.bounds_xy[0][1] + 0.4, r0.elevation_z + 1.4),
        (p0[0], p0[1], r0.elevation_z + 0.8),
    )
    assert isinstance(vis["visible_object_ids"], list) and "estimated_transmittance_4m" in vis

    st_diff = q_l1.diff_states(bundle["l2_dir"])
    br_diff = q_l2.diff_branches(bundle["b_quake_fire"])
    assert st_diff["changed_object_count"] >= 5
    assert len(br_diff["causal_attribution_edges"]) >= 5

    # 2. Synchronized HDF5 trajectory export (with per-frame world_id, branch_id, room_id, cam_pose & lookat)
    frames = []
    for fi in range(6):
        rgb = np.full((32, 32, 3), 100 + fi * 10, dtype=np.uint8)
        depth = np.full((32, 32), 2.5 + fi * 0.2, dtype=np.float32)
        frames.append(
            {
                "timestamp_s": fi * 0.1,
                "world_id": q_qf.spec.meta.world_id if fi >= 3 else q_l2.spec.meta.world_id,
                "branch_id": "quake_fire" if fi >= 3 else "normal",
                "cam_pose_xyz": [p0[0], p0[1], 1.4],
                "lookat_xyz": [p1[0], p1[1], 0.9],
                "clean_rgb": rgb,
                "degraded_rgb": (rgb * 0.7).astype(np.uint8),
                "clean_depth": depth,
                "degraded_depth": depth + 0.05,
                "semantic_ids": np.full((32, 32), fi + 1, dtype=np.int32),
                "instance_ids": np.full((32, 32), fi + 10, dtype=np.int32),
                "room_id": r0.room_id,
                "field_sample": {"smoke_density": 0.4},
                "door_states": {},
                "events": [f"step_{fi}"],
            }
        )
    h5_path = tmp_path / "episode_001.h5"
    h5_rep = export_trajectory_hdf5(frames, h5_path, metadata={"world_id": q_qf.spec.meta.world_id})
    assert h5_rep["num_frames"] == 6 and h5_rep["has_semantic"] and h5_rep["has_instance"]
    with h5py.File(h5_path, "r") as hf:
        assert hf["observations/clean_rgb"].shape == (6, 32, 32, 3)
        assert hf["observations/degraded_depth"].shape == (6, 32, 32)
        assert hf["observations/semantic_ids"].shape == (6, 32, 32)
        assert hf["timestamps_s"].shape == (6,)
        assert "world_ids" in hf["world_states"]

    # 3. 5-family EQA JSONL export + strict per-world & frame/viewpoint traceability verification
    jsonl_path = tmp_path / "eqa_samples.jsonl"
    eqa_rep = export_eqa_jsonl_dataset(
        l1_dir=bundle["l1_dir"],
        l2_dir=bundle["l2_dir"],
        branch_a_dir=bundle["b_norm"],
        branch_b_dir=bundle["b_quake_fire"],
        out_jsonl=jsonl_path,
        hdf5_path=h5_path,
    )
    assert eqa_rep["sample_count"] == 5
    assert set(eqa_rep["task_types"]) == set(EQA_TASK_TYPES)

    trace = verify_eqa_evidence_traceability(
        jsonl_path,
        [bundle["l1_dir"], bundle["l2_dir"], bundle["b_norm"], bundle["b_quake_fire"]],
        hdf5_path=h5_path,
    )
    assert trace["passed"], f"EQA traceability failed: {trace}"
    assert trace["traceability_rate"] == 1.0
    assert trace["entity_traceability_rate"] == 1.0
    assert trace["frame_grounding_rate"] == 1.0
    assert trace["missing_refs"] == []
    assert trace["frame_mismatches"] == []
