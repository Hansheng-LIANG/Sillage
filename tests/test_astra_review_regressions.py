"""Dedicated regression suite encoding all 16 Astra review findings (P1-01..P1-10, P2-11..P2-16)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from sillage.assets.providers.base import RawAssetBundle
from sillage.assets.registry import AssetRegistry
from sillage.authoring.editor import SpecPatch, WorldEditor
from sillage.exporters import (
    export_eqa_jsonl_dataset,
    export_trajectory_hdf5,
    verify_eqa_evidence_traceability,
)
from sillage.providers.asset3d_base import ingest_generated_mesh
from sillage.queries.offline import (
    OfflineWorldQuery,
    diff_branches,
    diff_loaded_branches,
    diff_loaded_worlds,
)
from sillage.runtime.branching import (
    BranchManager,
    InterventionSpec,
    verify_counterfactual_isolation,
)
from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine
from sillage.runtime.world_env import WorldEnv
from sillage.specs.structure import contains
from sillage.specs.world_spec import PropSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.damage.operators import (
    extract_locomotion_recon_voids,
    plan_composite_disaster,
    solve_flood_water_depths,
    verify_recon_voids_on_usd,
)
from sillage.worldgen.damage.operators.flood_water import _polygon_area_m2
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.life_traces import apply_life_traces
from sillage.worldgen.modular.building_v2 import build_v2_building
from sillage.worldgen.navigation.traversability3d import classify_point_3d


def _quick_building(theme: str = "hospital_clinic", num_floors: int = 2, seed: int = 19001) -> WorldSpec:
    spec, _ = build_v2_building(theme=theme, num_floors=num_floors, seed=seed, reverse_infer_from_shell=False)
    return spec


# ---------------------------------------------------------------------------
# P1-01: Branch directory safety, no unmanaged deletion, no split-brain mix
# ---------------------------------------------------------------------------
def test_p1_01_branch_safety_and_no_split_brain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _quick_building("hospital_clinic", num_floors=1, seed=19001)
    l2_dir = tmp_path / "l2_base"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=l2_dir)

    branches_root = tmp_path / "branches"
    bm = BranchManager(l2_dir, branches_root, registry=AssetRegistry([]))

    # 1. Path traversal & parent L2 overlap rejected
    with pytest.raises(ValueError):
        bm.fork_branch("../escape", disaster="normal")
    with pytest.raises(ValueError):
        bm.fork_branch("a/b", disaster="normal")
    bm_overlap = BranchManager(l2_dir, tmp_path, registry=AssetRegistry([]))
    with pytest.raises(ValueError):
        bm_overlap.fork_branch("l2_base", disaster="normal", overwrite=True)

    # 2. Unmanaged existing directory MUST NOT be deleted even with overwrite=True
    unmanaged = branches_root / "user_files"
    unmanaged.mkdir(parents=True, exist_ok=True)
    sentinel = unmanaged / "important.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        bm.fork_branch("user_files", disaster="normal", overwrite=True)
    assert sentinel.read_text(encoding="utf-8") == "keep me"

    # 3. Managed branch refuses accidental duplicate unless overwrite=True
    _, rec_comp = bm.fork_branch("exp1", disaster="earthquake", severity=0.7, compile_usd=True)
    assert (Path(rec_comp.branch_dir) / "world.usda").is_file()
    assert (Path(rec_comp.branch_dir) / "recon_voids.json").is_file()
    with pytest.raises(FileExistsError):
        bm.fork_branch("exp1", disaster="flood", severity=0.8, compile_usd=False)

    # 4. Atomic rollback on compile failure preserves existing branch untouched
    from sillage.worldgen import indoor_compiler as ic

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated compile crash")

    monkeypatch.setattr(ic, "compile_indoor_world", _boom)
    with pytest.raises(RuntimeError, match="simulated compile crash"):
        bm.fork_branch("exp1", disaster="flood", severity=0.8, compile_usd=True, overwrite=True)
    assert (Path(rec_comp.branch_dir) / "world.usda").is_file()
    assert (Path(rec_comp.branch_dir) / "branch_meta.json").is_file()
    monkeypatch.undo()

    # 5. Overwriting compiled branch with compile_usd=False removes stale USD/manifest/voids (no split-brain!)
    _, rec_spec = bm.fork_branch("exp1", disaster="flood", severity=0.8, compile_usd=False, overwrite=True)
    bdir = Path(rec_spec.branch_dir)
    assert (bdir / "source_spec.yaml").is_file()
    assert not (bdir / "world.usda").exists()
    assert not (bdir / "world_spec.yaml").exists()
    assert not (bdir / "world_manifest.json").exists()
    assert not (bdir / "recon_voids.json").exists()

    # 6. set_curriculum uses distinct branch IDs for distinct rooms/seeds (no silent collision!)
    _, b_init = bm.fork_branch("base_run", disaster="normal", severity=0.0, compile_usd=True)
    f0_rooms = [r.room_id for r in spec.structure.rooms if r.floor_index == 0 and r.room_type not in ("corridor", "stairwell")]
    env = WorldEnv(b_init.branch_dir)
    env.load(stage_only=True)
    env.reset()
    c1 = env.set_curriculum(0.6, disaster_preset="flood", branch_manager=bm, target_room_id=f0_rooms[0], seed=101)
    c2 = env.set_curriculum(0.6, disaster_preset="flood", branch_manager=bm, target_room_id=f0_rooms[-1], seed=202)
    assert c1["branch_id"] != c2["branch_id"]
    env.close()


# ---------------------------------------------------------------------------
# P1-02: Realtime terrain slice reflects live USD transforms & reset() restore
# ---------------------------------------------------------------------------
def test_p1_02_live_terrain_slice_tracks_stage_moves_and_reset(tmp_path: Path) -> None:
    from pxr import Gf, Usd, UsdGeom

    spec = _quick_building("hospital_clinic", num_floors=1, seed=19002)
    corr = next(r for r in spec.structure.rooms if r.room_type == "corridor" and r.floor_index == 0)
    (x0, y0), (x1, y1) = corr.bounds_xy
    cx0 = round(x0 + 1.5, 3)
    cy0 = round(0.5 * (y0 + y1), 3)
    cx1 = round(min(x1 - 1.0, cx0 + 2.0), 3)
    assert cx1 - cx0 >= 1.5

    # Remove existing props in corridor and place one pushable wheelchair at (cx0, cy0)
    spec.props = [p for p in spec.props if p.room_id != corr.room_id]
    spec.props.append(
        PropSpec(
            prop_id="live_test_wheelchair",
            category="wheelchair",
            room_id=corr.room_id,
            placement="explicit",
            pose_xyz_yaw=(cx0, cy0, corr.elevation_z, 0.0),
            physics_mode="dynamic_pushable",
            attributes={"size_xyz": [0.75, 0.65, 0.85]},
        )
    )
    wdir = tmp_path / "live_slice_world"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=wdir)

    env = WorldEnv(wdir)
    env.load(stage_only=True)
    env.reset()

    # Before moving: old position blocked/pushable (~0.85m obstacle), target position clear (0m)
    sl_old_0 = env.query_local_elevation_and_clearance_slice((cx0, cy0), floor_index=0, radius_m=0.25, resolution_m=0.25)
    sl_new_0 = env.query_local_elevation_and_clearance_slice((cx1, cy0), floor_index=0, radius_m=0.25, resolution_m=0.25)
    mid = sl_old_0["shape_yx"][0] // 2
    assert sl_old_0["traversability_tier"][mid][mid] != "clear"
    assert sl_old_0["max_obstacle_height_m"] >= 0.70
    assert sl_new_0["traversability_tier"][mid][mid] == "clear"
    assert sl_new_0["max_obstacle_height_m"] == 0.0

    # Translate wheelchair +2m in USD session layer (exact Astra repro!)
    prim = env.stage.GetPrimAtPath("/World/Props/live_test_wheelchair")
    assert prim.IsValid()
    with Usd.EditContext(env.stage, env.stage.GetSessionLayer()):
        xf = UsdGeom.Xformable(prim)
        for op in xf.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                cur_t = op.Get()
                op.Set(Gf.Vec3d(cx1, cy0, float(cur_t[2])))
                break

    sl_old_1 = env.query_local_elevation_and_clearance_slice((cx0, cy0), floor_index=0, radius_m=0.25, resolution_m=0.25)
    sl_new_1 = env.query_local_elevation_and_clearance_slice((cx1, cy0), floor_index=0, radius_m=0.25, resolution_m=0.25)
    assert sl_old_1["traversability_tier"][mid][mid] == "clear"
    assert sl_old_1["max_obstacle_height_m"] == 0.0
    assert sl_new_1["traversability_tier"][mid][mid] != "clear"
    assert sl_new_1["max_obstacle_height_m"] >= 0.70

    # reset() must restore wheelchair back to (cx0, cy0)
    env.reset()
    sl_old_2 = env.query_local_elevation_and_clearance_slice((cx0, cy0), floor_index=0, radius_m=0.25, resolution_m=0.25)
    sl_new_2 = env.query_local_elevation_and_clearance_slice((cx1, cy0), floor_index=0, radius_m=0.25, resolution_m=0.25)
    assert sl_old_2["traversability_tier"][mid][mid] != "clear"
    assert sl_new_2["traversability_tier"][mid][mid] == "clear"
    env.close()


# ---------------------------------------------------------------------------
# P1-03: query_reachability returns real clear / low_clearance / blocked results
# ---------------------------------------------------------------------------
def test_p1_03_query_reachability_all_tiers(tmp_path: Path) -> None:
    spec = _quick_building("dorm_apartment", num_floors=1, seed=19003)
    corr = next(r for r in spec.structure.rooms if r.room_type == "corridor" and r.floor_index == 0)
    (x0, y0), (x1, y1) = corr.bounds_xy
    cy = round(0.5 * (y0 + y1), 3)
    spec.props = [p for p in spec.props if p.room_id != corr.room_id]

    # 1. Unobstructed 1.2 m corridor segment -> standing MUST be reachable!
    w_clear = tmp_path / "w_clear"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=w_clear)
    q_clear = OfflineWorldQuery(w_clear)
    s_xy = (x0 + 1.0, cy)
    g_xy = (x0 + 2.2, cy)
    r_stand = q_clear.query_reachability(s_xy, g_xy, posture="standing", floor_index=0)
    assert r_stand["reachable"] is True
    assert r_stand["min_required_tier"] == "clear"
    assert r_stand["required_tier"] == "clear"
    assert r_stand["path_length_m"] is not None and 1.0 <= r_stand["path_length_m"] <= 1.6
    assert r_stand["weighted_cost_m"] is not None
    assert sum(r_stand["tiers"].values()) > 0

    # 2. Overhead beam spanning full corridor width at z=0.85..1.45 -> standing blocked, prone reachable!
    spec_low = spec.model_copy(deep=True)
    spec_low.props.append(
        PropSpec(
            prop_id="low_beam_barrier",
            category="slab_debris",
            room_id=corr.room_id,
            placement="explicit",
            pose_xyz_yaw=(x0 + 1.6, cy, 0.85, 0.0),
            physics_mode="static",
            attributes={"size_xyz": [0.40, max(1.0, y1 - y0), 0.60]},
        )
    )
    w_low = tmp_path / "w_low"
    compile_indoor_world(spec_low, registry=AssetRegistry([]), output_dir=w_low)
    q_low = OfflineWorldQuery(w_low)
    r_low_stand = q_low.query_reachability(s_xy, g_xy, posture="standing", floor_index=0)
    r_low_prone = q_low.query_reachability(s_xy, g_xy, posture="prone", floor_index=0)
    assert r_low_stand["reachable"] is False
    assert r_low_prone["reachable"] is True
    assert r_low_prone["min_required_tier"] == "low_clearance"
    assert r_low_prone["weighted_cost_m"] > r_low_prone["path_length_m"]

    # 3. Full-height solid wall barrier -> all postures blocked
    spec_blk = spec.model_copy(deep=True)
    spec_blk.props.append(
        PropSpec(
            prop_id="solid_rubble_wall",
            category="slab_debris",
            room_id=corr.room_id,
            placement="explicit",
            pose_xyz_yaw=(x0 + 1.6, cy, 0.0, 0.0),
            physics_mode="static",
            attributes={"size_xyz": [0.50, max(1.0, y1 - y0), 2.2]},
        )
    )
    w_blk = tmp_path / "w_blk"
    compile_indoor_world(spec_blk, registry=AssetRegistry([]), output_dir=w_blk)
    q_blk = OfflineWorldQuery(w_blk)
    assert q_blk.query_reachability(s_xy, g_xy, posture="standing", floor_index=0)["reachable"] is False
    assert q_blk.query_reachability(s_xy, g_xy, posture="prone", floor_index=0)["reachable"] is False
    assert q_blk.query_reachability(s_xy, g_xy, posture="prone", floor_index=0)["min_required_tier"] == "blocked"


# ---------------------------------------------------------------------------
# P1-04: Self-diff on baked post-disaster L3 world reports strictly 0 changes
# ---------------------------------------------------------------------------
def test_p1_04_self_diff_on_l3_world_is_zero(tmp_path: Path) -> None:
    # 1. Test against bundled L3_natural_d7 in either Data-Infra or Sillage layout
    root_p = Path(__file__).resolve().parents[1]
    demo_l3 = next(
        (p for p in (root_p / "demo_data" / "L3_natural_d7", root_p / "Sillage" / "demo_data" / "L3_natural_d7") if (p / "world_manifest.json").is_file()),
        None,
    )
    if demo_l3 is not None:
        q_demo = OfflineWorldQuery(demo_l3)
        d_demo = diff_loaded_worlds(q_demo, q_demo)
        assert d_demo["changed_object_count"] == 0, f"Self-diff non-zero on L3_natural_d7: {d_demo['objects'][:3]}"
        assert d_demo["cross_floor_falls_count"] == 0
        db_demo = diff_loaded_branches(q_demo, q_demo)
        assert db_demo["changed_object_count"] == 0
        assert db_demo["affected_rooms"] == []

    # 2. Test on freshly generated earthquake world with debris + slanted slab + tilted objects
    spec = _quick_building("hospital_clinic", num_floors=2, seed=19004)
    l3_spec, plan = plan_composite_disaster(spec, "earthquake", severity=0.8, seed=19004)
    w_l3 = tmp_path / "l3_self"
    compile_indoor_world(l3_spec, registry=AssetRegistry([]), output_dir=w_l3)
    (w_l3 / "causal_damage_manifest.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    q_l3 = OfflineWorldQuery(w_l3)
    d_self = diff_loaded_worlds(q_l3, q_l3)
    assert d_self["changed_object_count"] == 0
    assert d_self["objects"] == []
    assert d_self["cross_floor_falls_count"] == 0


# ---------------------------------------------------------------------------
# P1-05: Per-effect causal attribution never blames door for debris/elevator
# ---------------------------------------------------------------------------
def test_p1_05_causal_attribution_per_effect_accuracy(tmp_path: Path) -> None:
    spec = _quick_building("hospital_clinic", num_floors=2, seed=19005)
    door_op = next(o for o in spec.structure.openings if "exterior" not in o.connects and o.door_mode == "closed_pushable")
    target_rm = next(r for r in door_op.connects if r != "corridor_f0")

    bm = BranchManager(spec, tmp_path / "branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=19005)
    _, b_comp = bm.fork_branch(
        "composite",
        disaster="composite_quake_fire",
        severity=0.80,
        target_room_id=target_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=19005,
    )

    diff = diff_branches(b_norm.branch_dir, b_comp.branch_dir)
    edges = diff["causal_attribution_edges"]
    assert len(edges) >= diff["changed_object_count"]  # No [:60] truncation

    obj_edges = [e for e in edges if e["effect_type"].startswith("object:")]
    assert len(obj_edges) >= 5
    # Debris & earthquake objects MUST NOT be attributed to door_angle!
    assert not any("door_angle" in e["cause"] for e in obj_edges), f"Door falsely blamed for debris: {obj_edges[:5]}"
    assert any("earthquake" in e["cause"] for e in obj_edges)

    # Power outage & elevator fault MUST NOT be attributed to door_angle!
    power_edges = [e for e in edges if e["effect_type"] in ("field:power_outage", "field:light_factor", "elevator_fault")]
    assert len(power_edges) >= 2
    assert not any("door_angle" in e["cause"] for e in power_edges), f"Door falsely blamed for power/elevator: {power_edges[:5]}"
    assert any("power_outage" in e["cause"] for e in power_edges)

    # Smoke diffusion SHOULD include both fire_smoke event AND door_angle intervention!
    smoke_edges = [e for e in edges if e["effect_type"] == "field:smoke_density"]
    assert any("fire_smoke" in e["cause"] for e in smoke_edges)
    assert any("door_angle" in e["cause"] for e in smoke_edges)


# ---------------------------------------------------------------------------
# P1-06: Visibility blocks through solid ceilings/walls/closed doors (USD-verified)
# ---------------------------------------------------------------------------
def test_p1_06_visibility_blocks_through_ceilings_walls_and_closed_doors(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom

    spec = _quick_building("dorm_apartment", num_floors=2, seed=19006)
    wdir = tmp_path / "vis_world"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=wdir)
    q = OfflineWorldQuery(wdir)

    corr_f0 = next(r for r in spec.structure.rooms if r.floor_index == 0 and r.room_type == "corridor")
    (x0, y0), (x1, y1) = corr_f0.bounds_xy
    cam_pose = (x0 + 0.5, 0.5 * (y0 + y1), corr_f0.elevation_z + 1.45)
    # Look diagonally upward toward upper-floor rooms!
    lookat = (x1 - 0.5, 0.5 * (y0 + y1), corr_f0.elevation_z + 3.8)
    vis = q.query_visibility(cam_pose, lookat, fov_deg=90.0, max_range_m=18.0)

    # No upper-floor object located behind an intact slab should be reported visible!
    for oid in vis["visible_object_ids"]:
        obj = q.objects_by_id[oid]
        rm_obj = q.rooms_by_id.get(obj.room_id)
        if rm_obj is not None and rm_obj.floor_index >= 1:
            assert rm_obj.room_type in ("stairwell", "atrium"), f"Saw F1+ object {oid} through solid slab!"

    # Independent USD floor/ceiling mesh intersection check: confirm 0 visible rays pierce solid slabs
    arch_stage = Usd.Stage.Open(str(wdir / "01_architecture.usd"))
    slab_planes: list[tuple[float, tuple[float, float, float], tuple[float, float, float]]] = []
    for prim in arch_stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pname = str(prim.GetPath()).lower()
        if "floor" in pname or "ceil" in pname:
            pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if pts:
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                zs = [float(p[2]) for p in pts]
                if max(zs) - min(zs) <= 0.35:
                    slab_planes.append((0.5 * (min(zs) + max(zs)), (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))))

    for oid in vis["visible_object_ids"]:
        obj = q.objects_by_id[oid]
        oc = (0.5 * (obj.aabb_min[0] + obj.aabb_max[0]), 0.5 * (obj.aabb_min[1] + obj.aabb_max[1]), 0.5 * (obj.aabb_min[2] + obj.aabb_max[2]))
        dz = oc[2] - cam_pose[2]
        if abs(dz) < 1e-4:
            continue
        for zp, mn, mx in slab_planes:
            t = (zp - cam_pose[2]) / dz
            if 0.03 < t < 0.97:
                ix = cam_pose[0] + t * (oc[0] - cam_pose[0])
                iy = cam_pose[1] + t * (oc[1] - cam_pose[1])
                assert not (mn[0] + 0.05 <= ix <= mx[0] - 0.05 and mn[1] + 0.05 <= iy <= mx[1] - 0.05), (
                    f"Visible object {oid} ray pierced USD slab at z={zp:.3f} ({ix:.2f}, {iy:.2f})"
                )

    # Closed door blocks object in adjacent room; opening that door unblocks it
    door = next(o for o in spec.structure.openings if "exterior" not in o.connects and corr_f0.room_id in o.connects and o.door_mode == "closed_pushable")
    adj_rid = next(cid for cid in door.connects if cid != corr_f0.room_id)
    adj_rm = q.rooms_by_id[adj_rid]
    # Place target prop directly in front of the doorway inside adj_rm
    dx_in = (0.5 * (adj_rm.bounds_xy[0][0] + adj_rm.bounds_xy[1][0])) - door.center_xy[0]
    dy_in = (0.5 * (adj_rm.bounds_xy[0][1] + adj_rm.bounds_xy[1][1])) - door.center_xy[1]
    dnorm = max(1e-4, math.hypot(dx_in, dy_in))
    ux, uy = dx_in / dnorm, dy_in / dnorm
    spec_door_closed = spec.model_copy(deep=True)
    spec_door_closed.props = [
        PropSpec(
            prop_id="door_test_target",
            category="chair",
            room_id=adj_rid,
            placement="explicit",
            pose_xyz_yaw=(door.center_xy[0] + ux * 0.9, door.center_xy[1] + uy * 0.9, adj_rm.elevation_z, 0.0),
            physics_mode="static",
            attributes={"size_xyz": [0.5, 0.5, 0.9]},
        )
    ]
    for o in spec_door_closed.structure.openings:
        if o.opening_id == door.opening_id:
            o.initial_angle_deg = 0.0
    w_dc = tmp_path / "w_door_closed"
    compile_indoor_world(spec_door_closed, registry=AssetRegistry([]), output_dir=w_dc)
    cam_door = (door.center_xy[0] - ux * 0.9, door.center_xy[1] - uy * 0.9, corr_f0.elevation_z + 1.0)
    tgt_door = (door.center_xy[0] + ux * 0.9, door.center_xy[1] + uy * 0.9, adj_rm.elevation_z + 0.45)
    v_closed = OfflineWorldQuery(w_dc).query_visibility(cam_door, tgt_door)
    assert "door_test_target" not in v_closed["visible_object_ids"]
    assert any(b.startswith("door:") for b in v_closed["occluded_by"].get("door_test_target", []))

    spec_door_open = spec_door_closed.model_copy(deep=True)
    for o in spec_door_open.structure.openings:
        if o.opening_id == door.opening_id:
            o.initial_angle_deg = 80.0
    w_do = tmp_path / "w_door_open"
    compile_indoor_world(spec_door_open, registry=AssetRegistry([]), output_dir=w_do)
    v_open = OfflineWorldQuery(w_do).query_visibility(cam_door, tgt_door)
    assert "door_test_target" in v_open["visible_object_ids"]


# ---------------------------------------------------------------------------
# P1-07: EQA per-world entity scoping & frame/viewpoint negative controls
# ---------------------------------------------------------------------------
def test_p1_07_eqa_verifier_rejects_cross_branch_and_viewpoint_mismatch(tmp_path: Path) -> None:
    spec = _quick_building("hospital_clinic", num_floors=2, seed=19007)
    l1_dir = tmp_path / "l1"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=l1_dir)
    bm = BranchManager(l1_dir, tmp_path / "branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=19007)
    _, b_comp = bm.fork_branch("composite", disaster="composite_quake_fire", severity=0.8, seed=19007)

    q_norm = OfflineWorldQuery(b_norm.branch_dir)
    q_comp = OfflineWorldQuery(b_comp.branch_dir)
    corr = next(r for r in q_comp.spec.structure.rooms if r.floor_index == 0 and r.room_type == "corridor")
    (x0, y0), (x1, y1) = corr.bounds_xy
    eye = [round(x0 + 0.5, 3), round(0.5 * (y0 + y1), 3), 1.45]
    lookat = [round(x1 - 0.5, 3), round(0.5 * (y0 + y1), 3), 0.9]

    frames = []
    for idx, (wid, bid) in enumerate(
        [(q_norm.spec.meta.world_id, "normal")] * 2 + [(q_comp.spec.meta.world_id, "composite")] * 2
    ):
        frames.append(
            {
                "timestamp_s": idx * 0.2,
                "world_id": wid,
                "branch_id": bid,
                "room_id": corr.room_id,
                "cam_pose_xyz": eye,
                "lookat_xyz": lookat,
                "clean_rgb": np.full((16, 16, 3), 120, dtype=np.uint8),
                "clean_depth": np.full((16, 16), 2.5, dtype=np.float32),
            }
        )
    h5_path = tmp_path / "traj.h5"
    export_trajectory_hdf5(frames, h5_path)
    eqa_path = tmp_path / "eqa.jsonl"
    export_eqa_jsonl_dataset(
        l1_dir=l1_dir,
        l2_dir=b_norm.branch_dir,
        branch_a_dir=b_norm.branch_dir,
        branch_b_dir=b_comp.branch_dir,
        out_jsonl=eqa_path,
        hdf5_path=h5_path,
    )

    tr_ok = verify_eqa_evidence_traceability(eqa_path, [l1_dir, b_norm.branch_dir, b_comp.branch_dir], hdf5_path=h5_path)
    assert tr_ok["passed"] and tr_ok["traceability_rate"] == 1.0 and tr_ok["frame_grounding_rate"] == 1.0

    # Negative control 1: Put a composite-only debris ID inside normal-only eqa_01 -> MUST FAIL!
    comp_only_ids = sorted(set(q_comp.objects_by_id) - set(q_norm.objects_by_id))
    assert comp_only_ids
    rows = [json.loads(ln) for ln in eqa_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad_ent = [dict(r) for r in rows]
    bad_ent[0]["evidence_ids"] = list(bad_ent[0]["evidence_ids"]) + [comp_only_ids[0]]
    bad_ent_path = tmp_path / "eqa_bad_ent.jsonl"
    bad_ent_path.write_text("\n".join(json.dumps(r) for r in bad_ent) + "\n", encoding="utf-8")
    tr_bad_ent = verify_eqa_evidence_traceability(bad_ent_path, [l1_dir, b_norm.branch_dir, b_comp.branch_dir], hdf5_path=h5_path)
    assert tr_bad_ent["passed"] is False and tr_bad_ent["entity_traceability_rate"] < 1.0

    # Negative control 2: Assign composite frame index (2) to normal-only eqa_01 -> MUST FAIL!
    bad_fr = [dict(r) for r in rows]
    bad_fr[0]["frame_indices"] = [2]
    bad_fr_path = tmp_path / "eqa_bad_fr.jsonl"
    bad_fr_path.write_text("\n".join(json.dumps(r) for r in bad_fr) + "\n", encoding="utf-8")
    tr_bad_fr = verify_eqa_evidence_traceability(bad_fr_path, [l1_dir, b_norm.branch_dir, b_comp.branch_dir], hdf5_path=h5_path)
    assert tr_bad_fr["passed"] is False and tr_bad_fr["frame_grounding_rate"] < 1.0

    # Negative control 3: Shift eqa_03 viewpoint pose away from recorded HDF5 frame -> MUST FAIL!
    bad_vp = [json.loads(json.dumps(r)) for r in rows]
    bad_vp[2]["ground_truth_payload"]["visibility"]["cam_pose_xyz"] = [eye[0] + 5.0, eye[1] + 5.0, 1.45]
    bad_vp_path = tmp_path / "eqa_bad_vp.jsonl"
    bad_vp_path.write_text("\n".join(json.dumps(r) for r in bad_vp) + "\n", encoding="utf-8")
    tr_bad_vp = verify_eqa_evidence_traceability(bad_vp_path, [l1_dir, b_norm.branch_dir, b_comp.branch_dir], hdf5_path=h5_path)
    assert tr_bad_vp["passed"] is False and tr_bad_vp["frame_grounding_rate"] < 1.0


# ---------------------------------------------------------------------------
# P1-08: Counterfactual isolation catches elevator-only leaks & rejects tautology
# ---------------------------------------------------------------------------
def test_p1_08_counterfactual_isolation_catches_elevator_leak(tmp_path: Path) -> None:
    spec_a = _quick_building("hospital_clinic", num_floors=2, seed=19008)
    assert spec_a.structure.elevators, "Need elevator for elevator-only leak test"
    spec_b = spec_a.model_copy(deep=True)
    spec_b.structure.elevators[0].fault_mode = "power_off"
    spec_b.structure.elevators[0].fault_floor = 0

    dir_a, dir_b = tmp_path / "ea", tmp_path / "eb"
    compile_indoor_world(spec_a, registry=AssetRegistry([]), output_dir=dir_a)
    compile_indoor_world(spec_b, registry=AssetRegistry([]), output_dir=dir_b)

    # Expecting zero changes MUST fail because elev_main changed!
    iso_fail = verify_counterfactual_isolation(dir_a, dir_b, expected_affected_rooms=set())
    assert iso_fail["isolation_passed"] is False
    assert spec_a.structure.elevators[0].elevator_id in iso_fail["unexpected_leak_elevators"]

    # Explicitly allowing that elevator passes isolation
    iso_ok = verify_counterfactual_isolation(
        dir_a,
        dir_b,
        expected_affected_rooms=set(),
        expected_affected_elevators={spec_a.structure.elevators[0].elevator_id},
    )
    assert iso_ok["isolation_passed"] is True and iso_ok["has_negative_control_rooms"] is True

    # Calling without expected_affected_rooms MUST NOT self-certify as True!
    iso_unchecked = verify_counterfactual_isolation(dir_a, dir_b, expected_affected_rooms=None)
    assert iso_unchecked["isolation_checked"] is False
    assert iso_unchecked["isolation_passed"] is None


# ---------------------------------------------------------------------------
# P1-09: Non-rectangular room flood volume conservation & polygon sampling
# ---------------------------------------------------------------------------
def test_p1_09_irregular_polygon_flood_conservation_and_sampling() -> None:
    spec = _quick_building("office_lab", num_floors=2, seed=19009)
    # Find an irregular non-rectangular room on F0 (polygon area strictly less than bbox area)
    f0_rooms = [r for r in spec.structure.rooms if r.floor_index == 0]
    src = f0_rooms[0].room_id
    sol = solve_flood_water_depths(spec, src, total_water_volume_m3=8.5, threshold_height_m=0.03)
    assert sol["pre_norm_conservation_error_m3"] < 1e-6

    # Independent shoelace polygon volume recomputation across every flooded room
    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    recomp_vol = sum(
        depth * _polygon_area_m2(outline(rooms_by_id[rid]))
        for rid, depth in sol["room_depths_m"].items()
    )
    rel_err = abs(sol["input_volume_m3"] - (recomp_vol + sol["sub_threshold_volume_m3"])) / sol["input_volume_m3"]
    assert rel_err < 0.01, f"Polygon flood volume mismatch {rel_err:.4%}"

    # Verify SpatialFieldEngine samples exact room polygon (no bbox bleed between interlocking rooms)
    flood_spec, _ = plan_composite_disaster(spec, "flood", severity=0.85, target_room_id=src, seed=19009)
    sf = SpatialFieldEngine(flood_spec)
    for r in [rm for rm in flood_spec.structure.rooms if rm.floor_index == 0]:
        poly = outline(r)
        expected_depth = float(r.attributes.get("water_depth_m", 0.0))
        # Probe grid points inside this room's polygon (including concave corners near neighbor bboxes)
        (x0, y0), (x1, y1) = r.bounds_xy
        checked = 0
        for gx in np.linspace(x0 + 0.15, x1 - 0.15, 7):
            for gy in np.linspace(y0 + 0.15, y1 - 0.15, 7):
                if contains(poly, float(gx), float(gy)):
                    res = sf.sample_water_and_drag((float(gx), float(gy), r.elevation_z + 0.04), floor_index=0)
                    assert abs(res["water_depth_m"] - expected_depth) <= 1e-4, (
                        f"Point ({gx:.2f},{gy:.2f}) in {r.room_id} got wrong depth {res['water_depth_m']} != {expected_depth} (matched {res['room_id']})"
                    )
                    checked += 1
        assert checked >= 1


# ---------------------------------------------------------------------------
# P2-11..15: Editor restyle error, outage_enabled=False, connected voids,
#            empty OBJ QA fail, idempotent/reversible life traces
# ---------------------------------------------------------------------------
def test_p2_11_to_15_all_p2_regressions(tmp_path: Path) -> None:
    spec = _quick_building("hospital_clinic", num_floors=2, seed=19010)

    # P2-11: restyle with invalid room_id MUST raise ValueError (never silently edit whole building)
    with pytest.raises(ValueError, match="restyle room not found"):
        WorldEditor.apply_patch(
            spec,
            SpecPatch(op="restyle", room_id="wrong-room-id", params={"wall_material": "polyhaven/brick_wall"}),
        )

    # P2-12: power_elevator_outage(outage_enabled=False) removes power_outage from fire_outage preset
    f0_room = next(r.room_id for r in spec.structure.rooms if r.floor_index == 0 and r.room_type != "corridor")
    bm = BranchManager(spec, tmp_path / "p2_branches", registry=AssetRegistry([]))
    sp_on, _ = bm.fork_branch(
        "fire_outage_on",
        disaster="fire_outage",
        severity=0.8,
        target_room_id=f0_room,
        interventions=[InterventionSpec(kind="power_elevator_outage", room_id=f0_room, params={"outage_enabled": True})],
        seed=19010,
        compile_usd=False,
    )
    sp_off, _ = bm.fork_branch(
        "fire_outage_off",
        disaster="fire_outage",
        severity=0.8,
        target_room_id=f0_room,
        interventions=[InterventionSpec(kind="power_elevator_outage", room_id=f0_room, params={"outage_enabled": False})],
        seed=19010,
        compile_usd=False,
    )
    assert any(r.attributes.get("power_outage_active") for r in sp_on.structure.rooms)
    assert not any(r.attributes.get("power_outage_active") for r in sp_off.structure.rooms)
    assert all(ev.fault_mode != "power_off" for ev in sp_off.structure.elevators)
    assert any(float(r.attributes.get("smoke_density", 0.0)) > 0.1 for r in sp_off.structure.rooms)

    # P2-13: Disconnected low_clearance areas in one room split into separate voids & missing USD fails audit
    spec_void = _quick_building("dorm_apartment", num_floors=1, seed=19013)
    corr = next(r for r in spec_void.structure.rooms if r.floor_index == 0 and r.room_type == "corridor")
    (x0, y0), (x1, y1) = corr.bounds_xy
    cy = round(0.5 * (y0 + y1), 3)
    spec_void.props = [
        PropSpec(
            prop_id="low_slab_a",
            category="slab_debris",
            room_id=corr.room_id,
            placement="explicit",
            pose_xyz_yaw=(x0 + 1.4, cy, 0.85, 0.0),
            physics_mode="static",
            attributes={"size_xyz": [0.8, 0.8, 0.5]},
        ),
        PropSpec(
            prop_id="solid_mid_block",
            category="slab_debris",
            room_id=corr.room_id,
            placement="explicit",
            pose_xyz_yaw=(x0 + 3.0, cy, 0.0, 0.0),
            physics_mode="static",
            attributes={"size_xyz": [0.8, 0.8, 1.8]},
        ),
        PropSpec(
            prop_id="low_slab_b",
            category="slab_debris",
            room_id=corr.room_id,
            placement="explicit",
            pose_xyz_yaw=(x0 + 4.6, cy, 0.85, 0.0),
            physics_mode="static",
            attributes={"size_xyz": [0.8, 0.8, 0.5]},
        ),
    ]
    w_void = tmp_path / "w_void"
    manifest_void = compile_indoor_world(spec_void, registry=AssetRegistry([]), output_dir=w_void)
    vrep = extract_locomotion_recon_voids(spec_void, manifest_void)
    corr_voids = [v for v in vrep["voids"] if v["room_id"] == corr.room_id]
    assert len(corr_voids) == 2, f"Expected 2 disconnected voids in {corr.room_id}, got {len(corr_voids)}"
    for v in corr_voids:
        tier, _, _ = classify_point_3d(v["centroid_xy"][0], v["centroid_xy"][1], corr.elevation_z, manifest_void.objects, radius_m=0.18, use_obb_slices=True)
        assert tier == "low_clearance", f"Void centroid landed in {tier} instead of low_clearance!"
    # Missing 02_interactive_props.usd MUST fail verify_recon_voids_on_usd!
    (w_void / "02_interactive_props.usd").unlink()
    bad_audit = verify_recon_voids_on_usd(w_void, vrep)
    assert bad_audit["passed"] is False and "Missing" in bad_audit.get("error", "")

    # P2-14: Empty OBJ MUST fail physics ingest QA gate
    empty_obj = tmp_path / "empty.obj"
    empty_obj.write_text("# empty mesh\n", encoding="utf-8")
    gate = ingest_generated_mesh(
        RawAssetBundle(asset_name="bad_empty", category="chair", mesh_path=empty_obj, source="test"),
        cache_dir=tmp_path / "ingest_cache",
    )
    assert gate.mesh_parsed is False
    assert gate.used_placeholder_box is True
    assert gate.qa_passed is False
    assert len(gate.warnings) >= 1

    # P2-15: apply_life_traces is strictly idempotent on repeated calls & clean restores exact baseline
    orig_yaws = {p.prop_id: p.pose_xyz_yaw[3] for p in spec.props if p.pose_xyz_yaw is not None}
    orig_lights = {r.room_id: r.attributes.get("l2_light_factor") for r in spec.structure.rooms}
    ps1, _ = apply_life_traces(spec, level="post_shift", seed=12002)
    ps2, _ = apply_life_traces(ps1, level="post_shift", seed=12002)
    yaws_1 = {p.prop_id: p.pose_xyz_yaw[3] for p in ps1.props if p.pose_xyz_yaw is not None}
    yaws_2 = {p.prop_id: p.pose_xyz_yaw[3] for p in ps2.props if p.pose_xyz_yaw is not None}
    assert yaws_1 == yaws_2, "Repeated post_shift drifted chair yaws!"
    lights_1 = {r.room_id: r.attributes.get("l2_light_factor") for r in ps1.structure.rooms}
    lights_2 = {r.room_id: r.attributes.get("l2_light_factor") for r in ps2.structure.rooms}
    assert lights_1 == lights_2, "Repeated post_shift drifted room lights!"

    cleaned, _ = apply_life_traces(ps1, level="clean", seed=12002)
    clean_yaws = {p.prop_id: p.pose_xyz_yaw[3] for p in cleaned.props if p.pose_xyz_yaw is not None}
    clean_lights = {r.room_id: r.attributes.get("l2_light_factor") for r in cleaned.structure.rooms}
    assert clean_yaws == orig_yaws, "clean did not restore original chair yaws!"
    assert clean_lights == orig_lights, "clean did not restore original room light factors!"


# ---------------------------------------------------------------------------
# R1: No-op open->open door intervention MUST emit 0 field causal edges
# ---------------------------------------------------------------------------
def test_r1_noop_open_door_emits_zero_field_causal_edges(tmp_path: Path) -> None:
    spec = _quick_building("hospital_clinic", num_floors=2, seed=21001)
    open_op = next(o for o in spec.structure.openings if o.door_mode == "open" and "exterior" not in o.connects)
    closed_op = next(o for o in spec.structure.openings if o.door_mode == "closed_pushable" and "exterior" not in o.connects)
    target_rm = next(r for r in closed_op.connects if r != "corridor_f0")

    bm = BranchManager(spec, tmp_path / "r1_branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=21001)

    # No-op intervention: already-open opening changed from open 0° -> open 75° (0 conductance delta!)
    _, b_fire_noop = bm.fork_branch(
        "fire_noop_door",
        disaster="fire_outage",
        severity=0.80,
        target_room_id=target_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=open_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=21001,
    )
    _, b_flood_noop = bm.fork_branch(
        "flood_noop_door",
        disaster="flood",
        severity=0.85,
        target_room_id=target_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=open_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=21001,
    )

    for br in (b_fire_noop, b_flood_noop):
        diff = diff_branches(b_norm.branch_dir, br.branch_dir)
        spurious = [
            e
            for e in diff["causal_attribution_edges"]
            if e["effect_type"] in ("field:smoke_density", "field:water_depth_m", "field:surface_friction")
            and "door_angle" in e["cause"]
        ]
        assert spurious == [], f"No-op open->open door emitted spurious field causal edges: {spurious[:5]}"

    # Positive control: real closed_pushable 0° -> open 75° MUST emit door_angle field edges
    _, b_fire_real = bm.fork_branch(
        "fire_real_door",
        disaster="fire_outage",
        severity=0.80,
        target_room_id=target_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=closed_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=21001,
    )
    diff_real = diff_branches(b_norm.branch_dir, b_fire_real.branch_dir)
    real_door_smoke = [
        e
        for e in diff_real["causal_attribution_edges"]
        if e["effect_type"] == "field:smoke_density" and "door_angle" in e["cause"]
    ]
    assert len(real_door_smoke) >= 1, "Real closed->open door should emit smoke causal edges"


# ---------------------------------------------------------------------------
# R2: EQA verifier rejects missing HDF5, reversed lookat, wrong branch, & fake 1.0
# ---------------------------------------------------------------------------
def test_r2_eqa_verifier_rejects_missing_hdf5_reversed_lookat_and_wrong_branch(tmp_path: Path) -> None:
    spec = _quick_building("hospital_clinic", num_floors=2, seed=21002)
    l1_dir = tmp_path / "L1"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=l1_dir)
    l2_spec, _ = apply_life_traces(spec, level="lived_in", seed=21002, density_scale=0.6)
    door_op = next(o for o in l2_spec.structure.openings if o.door_mode == "closed_pushable" and "exterior" not in o.connects)
    src_rm = next(r for r in door_op.connects if r != "corridor_f0")

    bm = BranchManager(l2_spec, tmp_path / "r2_branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=21002)
    _, b_comp = bm.fork_branch(
        "composite",
        disaster="composite_quake_fire",
        severity=0.80,
        target_room_id=src_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=21002,
    )

    q_l1 = OfflineWorldQuery(l1_dir)
    q_norm = OfflineWorldQuery(b_norm.branch_dir)
    q_comp = OfflineWorldQuery(b_comp.branch_dir)
    corr = q_norm.rooms_by_id["corridor_f0"]
    (x0, y0), (x1, y1) = corr.bounds_xy
    eye = [round(x0 + 0.55, 3), round(y0 + 0.55, 3), round(corr.elevation_z + 1.45, 3)]
    lookat = [round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3), round(corr.elevation_z + 0.75, 3)]

    def _make_frames(*, reverse_comp: bool = False, wrong_branch_comp: bool = False) -> list[dict]:
        out = []
        for idx, (wid, bid) in enumerate(
            [(q_norm.spec.meta.world_id, "normal")] * 3 + [(q_comp.spec.meta.world_id, "composite")] * 3
        ):
            la = list(lookat)
            eff_bid = bid
            if idx >= 3 and reverse_comp:
                la = [round(2 * eye[0] - lookat[0], 3), round(2 * eye[1] - lookat[1], 3), lookat[2]]
            if idx >= 3 and wrong_branch_comp:
                eff_bid = "normal"
            out.append(
                {
                    "timestamp_s": idx * 0.1,
                    "world_id": wid,
                    "branch_id": eff_bid,
                    "cam_pose_xyz": eye,
                    "lookat_xyz": la,
                    "clean_rgb": np.full((16, 16, 3), 120, dtype=np.uint8),
                    "degraded_rgb": np.full((16, 16, 3), 100, dtype=np.uint8),
                    "clean_depth": np.full((16, 16), 2.5, dtype=np.float32),
                    "degraded_depth": np.full((16, 16), 2.6, dtype=np.float32),
                    "room_id": "corridor_f0",
                    "field_sample": {},
                    "door_states": {},
                    "events": [],
                }
            )
        return out

    h5_ok = tmp_path / "ok.h5"
    export_trajectory_hdf5(_make_frames(), h5_ok)
    eqa_path = tmp_path / "eqa.jsonl"
    export_eqa_jsonl_dataset(
        l1_dir=l1_dir,
        l2_dir=b_norm.branch_dir,
        branch_a_dir=b_norm.branch_dir,
        branch_b_dir=b_comp.branch_dir,
        out_jsonl=eqa_path,
        hdf5_path=h5_ok,
    )

    # Check honest per-world hybrid mode on eqa_02 (L1 has no trajectory frames, L2 has frames)
    rows = [json.loads(line) for line in eqa_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    eqa02 = next(r for r in rows if r["sample_id"] == "eqa_02_cross_timepoint_change")
    assert eqa02["evidence_mode"] == "hybrid_trajectory_and_snapshot"
    assert eqa02["evidence_sources_by_world"][q_l1.spec.meta.world_id]["mode"] == "world_snapshot"
    assert eqa02["evidence_sources_by_world"][q_norm.spec.meta.world_id]["mode"] == "trajectory_frames"

    worlds = [l1_dir, b_norm.branch_dir, b_comp.branch_dir]
    tr_ok = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_ok)
    assert tr_ok["passed"] is True and tr_ok["frame_grounding_checked"] is True and tr_ok["frame_grounding_rate"] == 1.0

    # Negative 1: Missing HDF5 file MUST fail cleanly (never silently pass!)
    tr_missing = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=tmp_path / "nonexistent.h5")
    assert tr_missing["passed"] is False and tr_missing["frame_grounding_rate"] == 0.0 and tr_missing["traceability_rate"] == 0.0
    with pytest.raises(FileNotFoundError):
        export_eqa_jsonl_dataset(
            l1_dir=l1_dir,
            l2_dir=b_norm.branch_dir,
            branch_a_dir=b_norm.branch_dir,
            branch_b_dir=b_comp.branch_dir,
            out_jsonl=tmp_path / "should_fail.jsonl",
            hdf5_path=tmp_path / "nonexistent.h5",
        )

    # Negative 2: Reversed camera lookat direction (180° flip) MUST fail!
    h5_rev = tmp_path / "rev.h5"
    export_trajectory_hdf5(_make_frames(reverse_comp=True), h5_rev)
    tr_rev = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_rev)
    assert tr_rev["passed"] is False and tr_rev["frame_grounding_rate"] < 1.0
    assert any("view_angle_error_deg" in m for m in tr_rev["frame_mismatches"])

    # Negative 3: Wrong branch_id in composite frames MUST fail!
    h5_bad_br = tmp_path / "bad_branch.h5"
    export_trajectory_hdf5(_make_frames(wrong_branch_comp=True), h5_bad_br)
    tr_br = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_bad_br)
    assert tr_br["passed"] is False and tr_br["frame_grounding_rate"] < 1.0
    assert any("expected_branch_id" in m for m in tr_br["frame_mismatches"])

    # Negative 4: Claiming trajectory_grounded on multi-world eqa_02 without L1 frames MUST fail!
    tampered = [json.loads(json.dumps(r)) for r in rows]
    for r in tampered:
        if r["sample_id"] == "eqa_02_cross_timepoint_change":
            r["evidence_mode"] = "trajectory_grounded"
    tampered_path = tmp_path / "eqa_tampered_mode.jsonl"
    tampered_path.write_text("\n".join(json.dumps(r) for r in tampered) + "\n", encoding="utf-8")
    tr_tamp = verify_eqa_evidence_traceability(tampered_path, worlds, hdf5_path=h5_ok)
    assert tr_tamp["passed"] is False
    assert any(m.get("error") == "trajectory_grounded_missing_world_frames" for m in tr_tamp["frame_mismatches"])

    # Negative 5: Without trajectory input, verifier MUST report frame_grounding_checked=False, rate=None (never fake 1.0)
    tr_unchecked = verify_eqa_evidence_traceability(eqa_path, worlds)
    assert tr_unchecked["frame_grounding_checked"] is False
    assert tr_unchecked["frame_grounding_rate"] is None


# ---------------------------------------------------------------------------
# R4 & R9: In-place rotation detected in diff/isolation; editor insert -> spawned_object
# ---------------------------------------------------------------------------
def test_r4_r9_inplace_rotation_and_editor_spawn_status(tmp_path: Path) -> None:
    spec = _quick_building("office_lab", num_floors=2, seed=12001)
    chair = next(p for p in spec.props if p.category == "chair" and not p.parent_prop_id and p.pose_xyz_yaw is not None)

    bm = BranchManager(spec, tmp_path / "r4_branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=12001)
    _, b_rot = bm.fork_branch(
        "rot_chair",
        disaster="normal",
        severity=0.0,
        interventions=[
            InterventionSpec(
                kind="l2_prop_move",
                target_id=chair.prop_id,
                params={"dx": 0.0, "dy": 0.0, "delta_yaw_rad": math.pi, "auto_snap": False},
            )
        ],
        seed=12001,
    )
    _, b_ins = bm.fork_branch(
        "insert_box",
        disaster="normal",
        severity=0.0,
        interventions=[
            InterventionSpec(
                kind="l2_prop_move",
                room_id=chair.room_id,
                target_id="editor_test_box",
                params={"insert_new": True, "category": "cardboard_box"},
            )
        ],
        seed=12001,
    )

    # R4: 180° in-place rotation MUST be detected as status="rotated" and caught by isolation!
    d_rot = diff_branches(b_norm.branch_dir, b_rot.branch_dir)
    rot_objs = [o for o in d_rot["objects"] if o["object_id"] == chair.prop_id]
    assert len(rot_objs) == 1, f"In-place rotation missed: {d_rot['objects']}"
    assert rot_objs[0]["status"] == "rotated"
    assert rot_objs[0]["rotation_delta_deg"] >= 175.0
    iso_fail = verify_counterfactual_isolation(b_norm.branch_dir, b_rot.branch_dir, expected_affected_rooms=set())
    assert iso_fail["isolation_passed"] is False and chair.room_id in iso_fail["unexpected_leak_rooms"]
    iso_ok = verify_counterfactual_isolation(b_norm.branch_dir, b_rot.branch_dir, expected_affected_rooms={chair.room_id})
    assert iso_ok["isolation_passed"] is True

    # Self-diff remains 0 (including q == -q equivalence)
    q_rot = OfflineWorldQuery(b_rot.branch_dir)
    assert diff_loaded_worlds(q_rot, q_rot)["changed_object_count"] == 0

    # R9: World-editor insertion MUST classify as spawned_object, NOT spawned_debris!
    d_ins = diff_branches(b_norm.branch_dir, b_ins.branch_dir)
    ins_objs = [o for o in d_ins["objects"] if o["object_id"] == "editor_test_box"]
    assert len(ins_objs) == 1 and ins_objs[0]["status"] == "spawned_object"
    ins_edges = [e for e in d_ins["causal_attribution_edges"] if e["target"] == "editor_test_box"]
    assert any(e["effect_type"] == "object:spawned_object" for e in ins_edges)
    assert not any("debris" in e["effect_type"] for e in ins_edges)


# ---------------------------------------------------------------------------
# R5 & R8: Runtime USD spawn in live slice + standing camera floor water query
# ---------------------------------------------------------------------------
def test_r5_r8_runtime_spawn_slice_and_standing_camera_floor_water(tmp_path: Path) -> None:
    from pxr import Gf, Usd, UsdGeom

    spec = _quick_building("hospital_clinic", num_floors=2, seed=21005)
    bm = BranchManager(spec, tmp_path / "r5_r8_branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=21005)

    # R5: Author a brand-new Cube directly in USD session layer under /World/Props -> no Pydantic error!
    env = WorldEnv(b_norm.branch_dir)
    env.load(stage_only=True)
    corr = next(r for r in env.spec.structure.rooms if r.room_id == "corridor_f0")
    (x0, y0), (x1, y1) = corr.bounds_xy
    cx, cy, z0 = round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3), float(corr.elevation_z)

    # Pick a guaranteed-clear corridor spot
    probe_xy = (cx, cy)
    for ox in (0.0, 0.8, -0.8, 1.5, -1.5):
        cand = (round(cx + ox, 3), cy)
        sl0 = env.query_local_elevation_and_clearance_slice(cand, floor_index=0, radius_m=0.25, resolution_m=0.25)
        mid = sl0["shape_yx"][0] // 2
        if sl0["traversability_tier"][mid][mid] == "clear":
            probe_xy = cand
            break

    sl_before = env.query_local_elevation_and_clearance_slice(probe_xy, floor_index=0, radius_m=0.25, resolution_m=0.25)
    mid = sl_before["shape_yx"][0] // 2
    assert sl_before["traversability_tier"][mid][mid] == "clear"

    stage = env.stage
    assert stage is not None
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        cube = UsdGeom.Cube.Define(stage, "/World/Props/runtime_test_cube")
        cube.CreateSizeAttr(0.6)
        xform = UsdGeom.Xformable(cube.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(probe_xy[0], probe_xy[1], z0 + 0.30))

    sl_spawn = env.query_local_elevation_and_clearance_slice(probe_xy, floor_index=0, radius_m=0.25, resolution_m=0.25)
    assert sl_spawn["elevation_m"][mid][mid] >= 0.50
    assert sl_spawn["traversability_tier"][mid][mid] != "clear"

    # Move runtime cube 2.5m away -> original spot returns to clear
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        prim = stage.GetPrimAtPath("/World/Props/runtime_test_cube")
        UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Set(Gf.Vec3d(probe_xy[0] + 2.5, probe_xy[1], z0 + 0.30))
    sl_moved = env.query_local_elevation_and_clearance_slice(probe_xy, floor_index=0, radius_m=0.25, resolution_m=0.25)
    assert sl_moved["traversability_tier"][mid][mid] == "clear"

    # Remove runtime cube / reset -> stays clear cleanly
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.RemovePrim("/World/Props/runtime_test_cube")
    env.reset()
    sl_reset = env.query_local_elevation_and_clearance_slice(probe_xy, floor_index=0, radius_m=0.25, resolution_m=0.25)
    assert sl_reset["traversability_tier"][mid][mid] == "clear"
    env.close()

    # R8: Standing camera at z=1.55m in flooded F0 room MUST read real floor water & apply reflection!
    f0_src = next(r.room_id for r in spec.structure.rooms if r.floor_index == 0 and r.room_type not in ("corridor", "stairwell"))
    _, b_flood = bm.fork_branch("flood", disaster="flood", severity=0.85, target_room_id=f0_src, seed=21005)
    env_f = WorldEnv(b_flood.branch_dir)
    env_f.load(stage_only=True)
    rm_f0 = next(r for r in env_f.spec.structure.rooms if r.room_id == f0_src)
    (fx0, fy0), (fx1, fy1) = rm_f0.bounds_xy
    fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)

    rgb = np.full((64, 64, 3), 170, dtype=np.uint8)
    depth = np.full((64, 64), 3.0, dtype=np.float32)
    dual_f0 = env_f.capture_dual_channel_rgbd(
        rgb, depth, cam_pose_xyz=(fcx, fcy, rm_f0.elevation_z + 1.55), seed=11
    )
    assert dual_f0["water_depth_m"] >= 0.03, f"Standing camera missed floor water: {dual_f0}"
    assert dual_f0["degradation_metrics"]["water_reflection_ratio"] > 0.0
    assert not np.array_equal(dual_f0["degraded_depth"], depth)

    # Non-flooded F1 room at standing camera height MUST report 0 water & 0 water reflection
    rm_f1 = next(r for r in env_f.spec.structure.rooms if r.floor_index == 1 and r.room_type not in ("corridor", "stairwell"))
    (ux0, uy0), (ux1, uy1) = rm_f1.bounds_xy
    dual_f1 = env_f.capture_dual_channel_rgbd(
        rgb, depth, cam_pose_xyz=(0.5 * (ux0 + ux1), 0.5 * (uy0 + uy1), rm_f1.elevation_z + 1.55), seed=11
    )
    assert dual_f1["water_depth_m"] == 0.0
    assert dual_f1["degradation_metrics"].get("water_reflection_ratio", 0.0) == 0.0
    env_f.close()


# ---------------------------------------------------------------------------
# R6, R7, R10: Double-rename backup safety, strict USD ref audit & M11 sys exit
# ---------------------------------------------------------------------------
def test_r6_r7_r10_atomic_backup_strict_usd_ref_and_exit_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    from pxr import Gf, Usd, UsdGeom

    # R6 (BranchManager): If publish AND rollback rename both fail, backup_dir MUST survive!
    spec = _quick_building("dorm_apartment", num_floors=1, seed=21006)
    bm = BranchManager(spec, tmp_path / "r6_branches", registry=AssetRegistry([]))
    _, b_orig = bm.fork_branch("safe_branch", disaster="normal", severity=0.0, seed=21006)
    orig_marker = Path(b_orig.branch_dir) / "world.usda"
    assert orig_marker.is_file()

    real_rename = Path.rename
    call_count = {"n": 0}

    def _failing_rename(self_p, target):
        call_count["n"] += 1
        if call_count["n"] == 1:
            # First rename moves old live dir -> backup_dir (succeeds)
            return real_rename(self_p, target)
        # Second (staging -> live) AND third (backup -> live rollback) BOTH fail!
        raise OSError("injected double rename failure")

    monkeypatch.setattr(Path, "rename", _failing_rename)
    with pytest.raises(RuntimeError, match="original branch preserved"):
        bm.fork_branch("safe_branch", disaster="normal", severity=0.0, seed=21006, overwrite=True)
    monkeypatch.undo()

    backups = list((tmp_path / "r6_branches").glob(".backup_safe_branch_*"))
    assert len(backups) == 1 and (backups[0] / "world.usda").is_file(), "Backup was destroyed after rollback failure!"

    # Server-script regressions (run in Data-Infra; skipped gracefully in public Sillage repo)
    repo_root = Path(__file__).resolve().parents[1]
    m10_script = repo_root / "scripts/server/run_m10_verify.py"
    m11_script = repo_root / "scripts/server/run_m11_matrix.py"
    if not (m10_script.is_file() and m11_script.is_file()):
        return

    spec_m10 = importlib.util.spec_from_file_location("run_m10_verify_test", m10_script)
    assert spec_m10 and spec_m10.loader
    mod_m10 = importlib.util.module_from_spec(spec_m10)
    spec_m10.loader.exec_module(mod_m10)

    # R6 (_compile_target): Failed recompile MUST NOT destroy existing source_spec.yaml or world.usda
    tdir = tmp_path / "m10_target"
    tdir.mkdir()
    src_yaml = tdir / "source_spec.yaml"
    src_yaml.write_text("dummy: true\n", encoding="utf-8")
    (tdir / "world.usda").write_text("#usda 1.0\n", encoding="utf-8")

    def _boom(*args, **kwargs):
        raise RuntimeError("injected compile error")

    import sillage.worldgen.indoor_compiler as _ic_mod

    monkeypatch.setattr(_ic_mod, "compile_indoor_world", _boom)
    with pytest.raises(RuntimeError, match="injected compile error"):
        mod_m10._compile_target(spec, AssetRegistry([]), tdir)
    monkeypatch.undo()
    assert src_yaml.is_file() and (tdir / "world.usda").is_file()

    # R7 (_audit_generated_assets_in_usd): Same-basename missing reference MUST FAIL; valid resolved mesh MUST PASS!
    good_dir = tmp_path / "good"
    good_dir.mkdir()
    good_asset = good_dir / "piece.usda"
    st_good = Usd.Stage.CreateNew(str(good_asset))
    root_x = UsdGeom.Xform.Define(st_good, "/Asset")
    st_good.SetDefaultPrim(root_x.GetPrim())
    m = UsdGeom.Mesh.Define(st_good, "/Asset/Mesh")
    m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    st_good.GetRootLayer().Save()

    spec_ref = spec.model_copy(deep=True)
    spec_ref.props = [
        PropSpec(
            prop_id="p1",
            category="chair",
            room_id=spec.structure.rooms[0].room_id,
            placement="explicit",
            pose_xyz_yaw=(1.0, 1.0, 0.0, 0.0),
            physics_mode="static",
            attributes={"generated_usd_path": str(good_asset)},
        )
    ]

    bad_wdir = tmp_path / "bad_ref_world"
    bad_wdir.mkdir()
    st_bad = Usd.Stage.CreateNew(str(bad_wdir / "02_interactive_props.usd"))
    p_bad = st_bad.DefinePrim("/World/Props/p1", "Xform")
    p_bad.GetReferences().AddReference("../missing/piece.usda")
    st_bad.GetRootLayer().Save()

    audit_bad = mod_m10._audit_generated_assets_in_usd(spec_ref, bad_wdir)
    assert audit_bad["passed"] is False and audit_bad["matched"] == 0

    ok_wdir = tmp_path / "ok_ref_world"
    ok_wdir.mkdir()
    st_ok = Usd.Stage.CreateNew(str(ok_wdir / "02_interactive_props.usd"))
    p_ok = st_ok.DefinePrim("/World/Props/p1", "Xform")
    p_ok.GetReferences().AddReference("../good/piece.usda")
    st_ok.GetRootLayer().Save()

    audit_ok = mod_m10._audit_generated_assets_in_usd(spec_ref, ok_wdir)
    assert audit_ok["passed"] is True and audit_ok["matched"] == 1

    # R10 (run_m11_matrix): sys is imported and BOTH failure exit paths raise SystemExit(1), NOT NameError!
    spec_m11 = importlib.util.spec_from_file_location("run_m11_matrix_test", m11_script)
    assert spec_m11 and spec_m11.loader
    mod_m11 = importlib.util.module_from_spec(spec_m11)
    spec_m11.loader.exec_module(mod_m11)
    assert hasattr(mod_m11, "sys")

    monkeypatch.setattr(
        mod_m11,
        "stage_build_matrix",
        lambda *args, **kwargs: {"buildings": {"h": {"branches": {"b": {"void_audit": {"passed": False}}}}}},
    )
    monkeypatch.setattr(mod_m11.sys, "argv", ["run_m11_matrix.py", "--stage", "build_matrix", "--out", str(tmp_path / "m11_out")])
    with pytest.raises(SystemExit) as exc_build:
        mod_m11.main()
    assert exc_build.value.code == 1

    monkeypatch.setattr(mod_m11, "stage_verify_gpu", lambda *args, **kwargs: {"gpu": {"all_passed": False}})
    monkeypatch.setattr(mod_m11.sys, "argv", ["run_m11_matrix.py", "--stage", "verify_gpu", "--out", str(tmp_path / "m11_out")])
    with pytest.raises(SystemExit) as exc_gpu:
        mod_m11.main()
    assert exc_gpu.value.code == 1


# ---------------------------------------------------------------------------
# R3-01, R3-02, R3-03: Solid wall breach volume matches USD, polygon rubble & smoke edge, unobstructed camera
# ---------------------------------------------------------------------------
def test_r3_01_02_03_breach_usd_volume_polygon_rubble_smoke_coupling_and_camera(tmp_path: Path) -> None:
    import importlib.util
    from pxr import Usd, UsdGeom, UsdPhysics

    def _usd_wall_volume(world_dir: Path) -> float:
        st = Usd.Stage.Open(str(world_dir / "01_architecture.usd"))
        total_v = 0.0
        for prim in st.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            pname = str(prim.GetPath()).lower()
            if "wall" not in pname or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if not pts:
                continue
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            wpts = [xf.Transform(p) for p in pts]
            xs = [float(p[0]) for p in wpts]
            ys = [float(p[1]) for p in wpts]
            zs = [float(p[2]) for p in wpts]
            total_v += (max(xs) - min(xs)) * (max(ys) - min(ys)) * (max(zs) - min(zs))
        return total_v

    for theme, seed in (("hospital_clinic", 23001), ("office_lab", 23002)):
        spec = _quick_building(theme, num_floors=2, seed=seed)
        # Prefer a non-convex room if present on F0 (exercises concave inward normal & camera selection!)
        f0_rooms = [r for r in spec.structure.rooms if r.floor_index == 0 and r.room_type not in ("corridor", "stairwell")]
        target_rm = next((r for r in f0_rooms if len(outline(r)) > 4), f0_rooms[0])

        bm = BranchManager(spec, tmp_path / f"r3_{theme}", registry=AssetRegistry([]))
        _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=seed)
        eq_spec, b_eq = bm.fork_branch("earthquake", disaster="earthquake", severity=0.78, target_room_id=target_rm.room_id, seed=seed)

        # R3-02: Recorded wall breach removed_volume_m3 MUST match real USD wall volume delta!
        cm = json.loads((Path(b_eq.branch_dir) / "causal_damage_manifest.json").read_text(encoding="utf-8"))
        breaches = [sc for sc in cm.get("structural_changes", []) if sc.get("kind") == "wall_breach"]
        assert len(breaches) >= 1
        rec_vol = sum(float(b["removed_volume_m3"]) for b in breaches)
        usd_delta_vol = _usd_wall_volume(Path(b_norm.branch_dir)) - _usd_wall_volume(Path(b_eq.branch_dir))
        assert abs(rec_vol - usd_delta_vol) <= 0.015, (
            f"{theme}: recorded breach vol {rec_vol:.4f} != USD wall vol delta {usd_delta_vol:.4f}"
        )

        # R3-03: Every wall_rubble prop MUST lie strictly inside target room's true 2D polygon!
        t_rm_after = next(r for r in eq_spec.structure.rooms if r.room_id == target_rm.room_id)
        t_poly = outline(t_rm_after)
        rubble_props = [p for p in eq_spec.props if p.prop_id.startswith("wall_rubble_")]
        assert len(rubble_props) >= 1
        for rp in rubble_props:
            assert rp.pose_xyz_yaw is not None
            rx, ry = float(rp.pose_xyz_yaw[0]), float(rp.pose_xyz_yaw[1])
            assert contains(t_poly, rx, ry), f"{theme}: {rp.prop_id} at ({rx},{ry}) landed OUTSIDE {target_rm.room_id}!"

        # R3-03: Breached interior wall MUST wire a direct smoke diffusion edge in SpatialFieldEngine!
        nb_id = breaches[0].get("neighbor_room_id")
        if nb_id is not None:
            sf = SpatialFieldEngine(eq_spec)
            has_direct_edge = any(
                {e["a"], e["b"]} == {target_rm.room_id, nb_id} and e["opening_id"] is None
                for e in sf.room_edges
            )
            assert has_direct_edge, f"{theme}: wall breach between {target_rm.room_id} and {nb_id} missing from SpatialFieldEngine.room_edges"

        # R3-01 (server script): Unobstructed camera selector MUST pass independent USD wall audit!
        m11_script = Path(__file__).resolve().parents[1] / "scripts/server/run_m11_matrix.py"
        if m11_script.is_file():
            sp_m11 = importlib.util.spec_from_file_location("run_m11_cam_test", m11_script)
            assert sp_m11 and sp_m11.loader
            mod_m11 = importlib.util.module_from_spec(sp_m11)
            sp_m11.loader.exec_module(mod_m11)
            view, audit = mod_m11._select_unobstructed_room_camera(
                target_rm, [Path(b_norm.branch_dir), Path(b_eq.branch_dir)]
            )
            assert audit["passed"] is True
            assert audit["in_expected_room"] is True
            assert audit["center_wall_hits"] == 0
            assert audit["frustum_near_wall_hits"] == 0
            assert audit["eye_wall_clearance_m"] >= 0.28
            assert len(view) == 2


# ---------------------------------------------------------------------------
# R3-04: EQA verifier rejects deleted HDF5 datasets & tampered per-world frame lists
# ---------------------------------------------------------------------------
def test_r3_04_eqa_verifier_rejects_deleted_h5_fields_and_tampered_world_sources(tmp_path: Path) -> None:
    import shutil
    import h5py

    spec = _quick_building("hospital_clinic", num_floors=2, seed=23004)
    l1_dir = tmp_path / "L1"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=l1_dir)
    l2_spec, _ = apply_life_traces(spec, level="lived_in", seed=23004, density_scale=0.6)
    door_op = next(o for o in l2_spec.structure.openings if o.door_mode == "closed_pushable" and "exterior" not in o.connects)
    src_rm = next(r for r in door_op.connects if r != "corridor_f0")

    bm = BranchManager(l2_spec, tmp_path / "r3_04_branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=23004)
    _, b_comp = bm.fork_branch(
        "composite",
        disaster="composite_quake_fire",
        severity=0.80,
        target_room_id=src_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=23004,
    )

    q_norm = OfflineWorldQuery(b_norm.branch_dir)
    q_comp = OfflineWorldQuery(b_comp.branch_dir)
    corr = q_norm.rooms_by_id["corridor_f0"]
    (x0, y0), (x1, y1) = corr.bounds_xy
    eye = [round(x0 + 0.55, 3), round(y0 + 0.55, 3), round(corr.elevation_z + 1.45, 3)]
    lookat = [round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3), round(corr.elevation_z + 0.75, 3)]

    frames = [
        {
            "timestamp_s": idx * 0.1,
            "world_id": q_norm.spec.meta.world_id if idx < 3 else q_comp.spec.meta.world_id,
            "branch_id": "normal" if idx < 3 else "composite",
            "cam_pose_xyz": eye,
            "lookat_xyz": lookat,
            "clean_rgb": np.full((16, 16, 3), 120, dtype=np.uint8),
            "degraded_rgb": np.full((16, 16, 3), 100, dtype=np.uint8),
            "clean_depth": np.full((16, 16), 2.5, dtype=np.float32),
            "degraded_depth": np.full((16, 16), 2.6, dtype=np.float32),
            "room_id": "corridor_f0",
            "field_sample": {},
            "door_states": {},
            "events": [],
        }
        for idx in range(6)
    ]
    h5_ok = tmp_path / "ok.h5"
    export_trajectory_hdf5(frames, h5_ok)
    eqa_path = tmp_path / "eqa.jsonl"
    export_eqa_jsonl_dataset(
        l1_dir=l1_dir,
        l2_dir=b_norm.branch_dir,
        branch_a_dir=b_norm.branch_dir,
        branch_b_dir=b_comp.branch_dir,
        out_jsonl=eqa_path,
        hdf5_path=h5_ok,
    )
    worlds = [l1_dir, b_norm.branch_dir, b_comp.branch_dir]
    assert verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_ok)["passed"] is True

    # Tamper 1: Delete camera_lookat_xyz -> MUST FAIL
    h5_no_look = tmp_path / "no_lookat.h5"
    shutil.copy2(h5_ok, h5_no_look)
    with h5py.File(h5_no_look, "r+") as hf:
        del hf["camera_lookat_xyz"]
    tr_no_look = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_no_look)
    assert tr_no_look["passed"] is False and any(m.get("error") == "missing_frame_lookat_xyz" for m in tr_no_look["frame_mismatches"])

    # Tamper 2: Delete world_states/branch_ids -> MUST FAIL
    h5_no_bid = tmp_path / "no_bid.h5"
    shutil.copy2(h5_ok, h5_no_bid)
    with h5py.File(h5_no_bid, "r+") as hf:
        del hf["world_states/branch_ids"]
    tr_no_bid = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_no_bid)
    assert tr_no_bid["passed"] is False and any(m.get("error") == "missing_frame_branch_id" for m in tr_no_bid["frame_mismatches"])

    # Tamper 3: Delete entire observations group -> MUST FAIL
    h5_no_obs = tmp_path / "no_obs.h5"
    shutil.copy2(h5_ok, h5_no_obs)
    with h5py.File(h5_no_obs, "r+") as hf:
        del hf["observations"]
    tr_no_obs = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_no_obs)
    assert tr_no_obs["passed"] is False and tr_no_obs["frame_grounding_rate"] == 0.0

    # Tamper 4: Swap normal & composite sublists inside eqa_04 evidence_sources_by_world -> MUST FAIL
    rows = [json.loads(line) for line in eqa_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    swapped = [json.loads(json.dumps(r)) for r in rows]
    for r in swapped:
        if r["sample_id"] == "eqa_04_causal_attribution":
            ev_s = r["evidence_sources_by_world"]
            w0, w1 = q_norm.spec.meta.world_id, q_comp.spec.meta.world_id
            ev_s[w0]["frame_indices"], ev_s[w1]["frame_indices"] = ev_s[w1]["frame_indices"], ev_s[w0]["frame_indices"]
    swap_path = tmp_path / "eqa_swapped.jsonl"
    swap_path.write_text("\n".join(json.dumps(r) for r in swapped) + "\n", encoding="utf-8")
    tr_swap = verify_eqa_evidence_traceability(swap_path, worlds, hdf5_path=h5_ok)
    assert tr_swap["passed"] is False and any(m.get("error") == "evidence_source_world_frame_mismatch" for m in tr_swap["frame_mismatches"])

    # Tamper 5: Inject out-of-range frame index 9999 into evidence_sources_by_world -> MUST FAIL
    oob_rows = [json.loads(json.dumps(r)) for r in rows]
    for r in oob_rows:
        if r["sample_id"] == "eqa_04_causal_attribution":
            r["evidence_sources_by_world"][q_comp.spec.meta.world_id]["frame_indices"] = [9999]
    oob_path = tmp_path / "eqa_oob_src.jsonl"
    oob_path.write_text("\n".join(json.dumps(r) for r in oob_rows) + "\n", encoding="utf-8")
    tr_oob = verify_eqa_evidence_traceability(oob_path, worlds, hdf5_path=h5_ok)
    assert tr_oob["passed"] is False and any(m.get("error") == "evidence_source_invalid_frame_index" for m in tr_oob["frame_mismatches"])


# ---------------------------------------------------------------------------
# R3-05, R3-06, R3-08: Source-room 0 door edge, Adapter water parity, User-file overwrite guard
# ---------------------------------------------------------------------------
def test_r3_05_06_08_source_room_zero_door_edge_adapter_water_parity_and_user_file_guard(tmp_path: Path) -> None:
    from sillage.runtime.isaac_adapter import IsaacLabWorldAdapter

    spec = _quick_building("hospital_clinic", num_floors=2, seed=23005)
    door_op = next(
        o for o in spec.structure.openings
        if "corridor_f0" in o.connects and "exterior" not in o.connects and o.door_mode == "closed_pushable"
    )
    src_rm = next(r for r in door_op.connects if r != "corridor_f0")

    bm = BranchManager(spec, tmp_path / "r3_05_branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=23005)
    _, b_comp = bm.fork_branch(
        "composite",
        disaster="composite_quake_fire",
        severity=0.80,
        target_room_id=src_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=23005,
    )

    # R3-05: Fire source room (pinned by source floor) MUST NOT have a door_angle smoke edge,
    #        while downstream corridor_f0 (whose smoke genuinely increases) MUST have one!
    diff = diff_branches(b_norm.branch_dir, b_comp.branch_dir)
    src_door_smoke = [
        e for e in diff["causal_attribution_edges"]
        if e["effect_type"] == "field:smoke_density" and e["target"] == src_rm and "door_angle" in e["cause"]
    ]
    corr_door_smoke = [
        e for e in diff["causal_attribution_edges"]
        if e["effect_type"] == "field:smoke_density" and e["target"] == "corridor_f0" and "door_angle" in e["cause"]
    ]
    assert src_door_smoke == [], f"Source room {src_rm} got spurious door_angle smoke edge: {src_door_smoke}"
    assert len(corr_door_smoke) >= 1, "Downstream corridor_f0 missing real door_angle smoke edge"

    # R3-06: IsaacLabWorldAdapter.get_observations() MUST report identical floor water_depth_m
    #        in surface_and_water and rgbd_dual_channel even at standing camera height z=1.55m!
    _, b_flood = bm.fork_branch("flood", disaster="flood", severity=0.85, target_room_id=src_rm, seed=23005)
    adapter = IsaacLabWorldAdapter(b_flood.branch_dir, stage_only=True)
    adapter.reset()
    rm_obj = next(r for r in adapter.env.spec.structure.rooms if r.room_id == src_rm)
    (fx0, fy0), (fx1, fy1) = rm_obj.bounds_xy
    cx, cy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
    rgb = np.full((32, 32, 3), 165, dtype=np.uint8)
    depth = np.full((32, 32), 2.8, dtype=np.float32)

    obs_stand = adapter.get_observations(query_xyz=(cx, cy, rm_obj.elevation_z + 1.55), rgb=rgb, depth=depth)
    wd_surf = obs_stand["surface_and_water"]["water_depth_m"]
    wd_rgbd = obs_stand["rgbd_dual_channel"]["water_depth_m"]
    assert wd_surf >= 0.03 and wd_surf == wd_rgbd, f"Water depth mismatch: surface={wd_surf} vs rgbd={wd_rgbd}"
    assert obs_stand["surface_and_water"]["camera_submerged"] is False

    obs_low = adapter.get_observations(query_xyz=(cx, cy, rm_obj.elevation_z + 0.02), rgb=rgb, depth=depth)
    assert obs_low["surface_and_water"]["water_depth_m"] == wd_surf
    assert obs_low["surface_and_water"]["camera_submerged"] is True
    adapter.close()

    # R3-08: Managed branch with extra user file notes.txt MUST reject overwrite=True unless force_clean=True!
    notes = Path(b_norm.branch_dir) / "notes.txt"
    notes.write_text("user experiment notes", encoding="utf-8")
    with pytest.raises(RuntimeError, match="notes.txt"):
        bm.fork_branch("normal", disaster="normal", severity=0.0, seed=23005, overwrite=True)
    assert notes.is_file() and notes.read_text(encoding="utf-8") == "user experiment notes"
    bm.fork_branch("normal", disaster="normal", severity=0.0, seed=23005, overwrite=True, force_clean=True)
    assert not notes.exists()


# ---------------------------------------------------------------------------
# R4-01: Legacy/corrupt/branch_meta-only branches MUST protect unmanaged user files
# ---------------------------------------------------------------------------
def test_r4_01_legacy_corrupt_and_meta_only_branch_guards_user_files(tmp_path: Path) -> None:
    spec = _quick_building("hospital_clinic", num_floors=1, seed=24001)
    bm = BranchManager(spec, tmp_path / "r4_01_branches", registry=AssetRegistry([]))
    _, rec = bm.fork_branch("legacy_br", disaster="normal", severity=0.0, seed=24001, compile_usd=False)
    bdir = Path(rec.branch_dir)
    marker = bdir / ".sillage_branch_managed"
    notes = bdir / "notes.txt"
    notes.write_text("precious user notes", encoding="utf-8")

    # 1. Legacy 4a8b03e marker format (only branch_id & compile_usd, no managed_entries)
    marker.write_text(json.dumps({"branch_id": "legacy_br", "compile_usd": False}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="notes.txt"):
        bm.fork_branch("legacy_br", disaster="normal", severity=0.0, seed=24001, compile_usd=False, overwrite=True)
    assert notes.is_file() and notes.read_text(encoding="utf-8") == "precious user notes"

    # 2. Unparseable / corrupt marker JSON
    marker.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt"):
        bm.fork_branch("legacy_br", disaster="normal", severity=0.0, seed=24001, compile_usd=False, overwrite=True)
    assert notes.is_file() and notes.read_text(encoding="utf-8") == "precious user notes"

    # 3. Directory with branch_meta.json only (marker removed)
    marker.unlink()
    with pytest.raises(RuntimeError, match="notes.txt"):
        bm.fork_branch("legacy_br", disaster="normal", severity=0.0, seed=24001, compile_usd=False, overwrite=True)
    assert notes.is_file() and notes.read_text(encoding="utf-8") == "precious user notes"

    # 4. Once extra user file is removed, legacy branch migrates cleanly under overwrite=True
    notes.unlink()
    bm.fork_branch("legacy_br", disaster="normal", severity=0.0, seed=24001, compile_usd=False, overwrite=True)
    assert marker.is_file()
    migrated = json.loads(marker.read_text(encoding="utf-8"))
    assert "managed_entries" in migrated and len(migrated["managed_entries"]) >= 2

    # 5. Explicit force_clean=True removes extra user files intentionally
    notes.write_text("disposable", encoding="utf-8")
    bm.fork_branch("legacy_br", disaster="normal", severity=0.0, seed=24001, compile_usd=False, overwrite=True, force_clean=True)
    assert not notes.exists()


# ---------------------------------------------------------------------------
# R4-02: EQA verifier rejects zero view vector, NaN poses, 1D RGB, missing degraded & incomplete hybrid sources
# ---------------------------------------------------------------------------
def test_r4_02_eqa_verifier_rejects_degenerate_observations_and_incomplete_hybrid_sources(tmp_path: Path) -> None:
    import shutil
    import h5py

    spec = _quick_building("hospital_clinic", num_floors=2, seed=24002)
    l1_dir = tmp_path / "L1"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=l1_dir)
    l2_spec, _ = apply_life_traces(spec, level="lived_in", seed=24002, density_scale=0.6)
    door_op = next(
        o for o in l2_spec.structure.openings
        if "corridor_f0" in o.connects and "exterior" not in o.connects and o.door_mode == "closed_pushable"
    )
    src_rm = next(r for r in door_op.connects if r != "corridor_f0")

    bm = BranchManager(l2_spec, tmp_path / "r4_02_branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=24002)
    _, b_comp = bm.fork_branch(
        "composite",
        disaster="composite_quake_fire",
        severity=0.80,
        target_room_id=src_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=24002,
    )

    q_l1 = OfflineWorldQuery(l1_dir)
    q_norm = OfflineWorldQuery(b_norm.branch_dir)
    q_comp = OfflineWorldQuery(b_comp.branch_dir)
    corr = q_norm.rooms_by_id["corridor_f0"]
    (x0, y0), (x1, y1) = corr.bounds_xy
    eye = [round(x0 + 0.55, 3), round(y0 + 0.55, 3), round(corr.elevation_z + 1.45, 3)]
    lookat = [round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3), round(corr.elevation_z + 0.75, 3)]

    frames = [
        {
            "timestamp_s": idx * 0.1,
            "world_id": q_norm.spec.meta.world_id if idx < 3 else q_comp.spec.meta.world_id,
            "branch_id": "normal" if idx < 3 else "composite",
            "cam_pose_xyz": eye,
            "lookat_xyz": lookat,
            "clean_rgb": np.full((16, 16, 3), 120, dtype=np.uint8),
            "degraded_rgb": np.full((16, 16, 3), 100, dtype=np.uint8),
            "clean_depth": np.full((16, 16), 2.5, dtype=np.float32),
            "degraded_depth": np.full((16, 16), 2.6, dtype=np.float32),
            "room_id": "corridor_f0",
            "field_sample": {},
            "door_states": {},
            "events": [],
        }
        for idx in range(6)
    ]
    h5_ok = tmp_path / "ok.h5"
    export_trajectory_hdf5(frames, h5_ok)
    eqa_path = tmp_path / "eqa.jsonl"
    export_eqa_jsonl_dataset(
        l1_dir=l1_dir,
        l2_dir=b_norm.branch_dir,
        branch_a_dir=b_norm.branch_dir,
        branch_b_dir=b_comp.branch_dir,
        out_jsonl=eqa_path,
        hdf5_path=h5_ok,
    )
    worlds = [l1_dir, b_norm.branch_dir, b_comp.branch_dir]
    assert verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_ok)["passed"] is True

    # Attack 1: lookat == cam_pose (zero viewing direction on frames 3..5) -> MUST FAIL
    h5_zero_dir = tmp_path / "zero_dir.h5"
    shutil.copy2(h5_ok, h5_zero_dir)
    with h5py.File(h5_zero_dir, "r+") as hf:
        poses = np.asarray(hf["camera_poses_xyz"][...], dtype=np.float32)
        look_arr = np.asarray(hf["camera_lookat_xyz"][...], dtype=np.float32)
        look_arr[3:6] = poses[3:6]
        hf["camera_lookat_xyz"][...] = look_arr
    rep1 = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_zero_dir)
    assert rep1["passed"] is False and any(m.get("error") == "degenerate_zero_view_direction" for m in rep1["frame_mismatches"])

    # Attack 2: NaN poses on frames 3..5 -> MUST FAIL
    h5_nan = tmp_path / "nan_pose.h5"
    shutil.copy2(h5_ok, h5_nan)
    with h5py.File(h5_nan, "r+") as hf:
        poses = np.asarray(hf["camera_poses_xyz"][...], dtype=np.float32)
        poses[3:6] = np.nan
        hf["camera_poses_xyz"][...] = poses
    rep2 = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_nan)
    assert rep2["passed"] is False and any(m.get("error") == "non_finite_frame_cam_pose" for m in rep2["frame_mismatches"])

    # Attack 3: 1D scalar clean_rgb shape (6,) -> MUST FAIL
    h5_1d = tmp_path / "scalar_rgb.h5"
    shutil.copy2(h5_ok, h5_1d)
    with h5py.File(h5_1d, "r+") as hf:
        del hf["observations/clean_rgb"]
        hf["observations"].create_dataset("clean_rgb", data=np.zeros((6,), dtype=np.uint8))
    rep3 = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_1d)
    assert rep3["passed"] is False and rep3["frame_grounding_rate"] == 0.0

    # Attack 4: Delete degraded_rgb & degraded_depth -> MUST FAIL when dual-channel verification is enabled (default)
    h5_no_deg = tmp_path / "no_degraded.h5"
    shutil.copy2(h5_ok, h5_no_deg)
    with h5py.File(h5_no_deg, "r+") as hf:
        del hf["observations/degraded_rgb"]
        del hf["observations/degraded_depth"]
    rep4 = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_no_deg)
    assert rep4["passed"] is False and rep4["frame_grounding_rate"] == 0.0
    # Clean-only opt-out still works explicitly when requested
    rep4_clean_only = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_no_deg, require_dual_channel=False)
    assert rep4_clean_only["passed"] is True

    # Attack 5: Delete L1 snapshot entry from eqa_02 evidence_sources_by_world -> MUST FAIL
    rows = [json.loads(line) for line in eqa_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        if r["sample_id"] == "eqa_02_cross_timepoint_change":
            r["evidence_sources_by_world"].pop(q_l1.spec.meta.world_id, None)
    incomplete_path = tmp_path / "eqa_missing_l1_src.jsonl"
    incomplete_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep5 = verify_eqa_evidence_traceability(incomplete_path, worlds, hdf5_path=h5_ok)
    assert rep5["passed"] is False and any(m.get("error") == "evidence_sources_missing_world_ids" for m in rep5["frame_mismatches"])


# ---------------------------------------------------------------------------
# R5-01: File-level manifest guards nested user files (floors/ & assets/) on CLI & legacy branch overwrites
# ---------------------------------------------------------------------------
def test_r5_01_nested_user_file_retention_cli_and_legacy_branch(tmp_path: Path) -> None:
    from sillage.cli import main as cli_main

    # 1. CLI spec-only hospital build -> user places floors/manual_label.txt -> --overwrite MUST refuse & preserve!
    h_dir = tmp_path / "cli_hosp"
    assert cli_main(["build", "--theme", "hospital_clinic", "--spec-only", "--out", str(h_dir)]) == 0
    managed_meta = json.loads((h_dir / ".sillage_managed.json").read_text(encoding="utf-8"))
    assert managed_meta.get("schema_version") == 2
    assert "floors" not in managed_meta.get("managed_files", [])

    nested_user = h_dir / "floors" / "manual_label.txt"
    nested_user.parent.mkdir(parents=True, exist_ok=True)
    nested_user.write_text("do not delete user annotation", encoding="utf-8")

    # Under v2 file-level manifest, --overwrite replaces only registered files & preserves nested user files!
    assert cli_main(["build", "--theme", "hospital_clinic", "--spec-only", "--overwrite", "--out", str(h_dir)]) == 0
    assert nested_user.is_file() and nested_user.read_text(encoding="utf-8") == "do not delete user annotation"

    # Under legacy v1 manifest (which listed bare directory "floors"), --overwrite STILL preserves nested user files
    # because `floors` is never bulk-deleted (`rmtree`); corrupt manifests refuse overwrite cleanly!
    (h_dir / ".sillage_managed.json").write_text(
        json.dumps({"managed_files": ["world_spec.yaml", "source_spec.yaml", "world_manifest.json", "floors"]}),
        encoding="utf-8",
    )
    assert cli_main(["build", "--theme", "hospital_clinic", "--spec-only", "--overwrite", "--out", str(h_dir)]) == 0
    assert nested_user.is_file() and nested_user.read_text(encoding="utf-8") == "do not delete user annotation"

    (h_dir / ".sillage_managed.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Corrupt"):
        cli_main(["build", "--theme", "hospital_clinic", "--spec-only", "--overwrite", "--out", str(h_dir)])
    assert nested_user.is_file() and nested_user.read_text(encoding="utf-8") == "do not delete user annotation"

    # 2. Streaming tower (v2) -> user adds floors/manual_label.txt -> overwrite to hospital deletes floor_XX USD files
    #    while strictly preserving floors/manual_label.txt!
    t_dir = tmp_path / "tower_with_user_file"
    assert cli_main(
        ["build", "--theme", "skyscraper_mixed", "--floors", "6", "--streaming", "--procedural-only", "--out", str(t_dir)]
    ) == 0
    assert (t_dir / "floors" / "floor_00" / "arch.usd").is_file()
    tower_user = t_dir / "floors" / "manual_label.txt"
    tower_user.write_text("tower user note", encoding="utf-8")
    assert cli_main(["build", "--theme", "hospital_clinic", "--procedural-only", "--overwrite", "--out", str(t_dir)]) == 0
    assert tower_user.is_file() and tower_user.read_text(encoding="utf-8") == "tower user note"
    assert not (t_dir / "floors" / "floor_00").exists()

    # Removing extra user file allows empty floors/ directory to prune cleanly on next overwrite
    tower_user.unlink()
    (t_dir / "floors").rmdir()
    assert not (t_dir / "floors").exists()

    # 3. Legacy branch (only branch_id & compile_usd) with assets/manual_label.txt -> overwrite=True MUST refuse!
    spec = _quick_building("hospital_clinic", num_floors=1, seed=25001)
    bm = BranchManager(spec, tmp_path / "r5_01_branches", registry=AssetRegistry([]))
    _, rec = bm.fork_branch("legacy_nested", disaster="normal", severity=0.0, seed=25001, compile_usd=False)
    bdir = Path(rec.branch_dir)
    (bdir / ".sillage_branch_managed").write_text(
        json.dumps({"branch_id": "legacy_nested", "compile_usd": False}), encoding="utf-8"
    )
    asset_note = bdir / "assets" / "manual_label.txt"
    asset_note.parent.mkdir(parents=True, exist_ok=True)
    asset_note.write_text("precious custom mesh label", encoding="utf-8")

    with pytest.raises(RuntimeError, match="assets/manual_label.txt"):
        bm.fork_branch("legacy_nested", disaster="normal", severity=0.0, seed=25001, compile_usd=False, overwrite=True)
    assert asset_note.is_file() and asset_note.read_text(encoding="utf-8") == "precious custom mesh label"


# ---------------------------------------------------------------------------
# R5-02: EQA positive schema blocks empty hybrid bypass, normal zero-lookat, NaN ts, byte-str RGB, float/null fi
# ---------------------------------------------------------------------------
def test_r5_02_eqa_positive_schema_blocks_all_bypass_vectors(tmp_path: Path) -> None:
    import shutil
    import h5py

    spec = _quick_building("hospital_clinic", num_floors=2, seed=25002)
    l1_dir = tmp_path / "L1"
    compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=l1_dir)
    l2_spec, _ = apply_life_traces(spec, level="lived_in", seed=25002, density_scale=0.6)
    door_op = next(
        o for o in l2_spec.structure.openings
        if "corridor_f0" in o.connects and "exterior" not in o.connects and o.door_mode == "closed_pushable"
    )
    src_rm = next(r for r in door_op.connects if r != "corridor_f0")

    bm = BranchManager(l2_spec, tmp_path / "r5_02_branches", registry=AssetRegistry([]))
    _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=25002)
    _, b_comp = bm.fork_branch(
        "composite",
        disaster="composite_quake_fire",
        severity=0.80,
        target_room_id=src_rm,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_op.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
        seed=25002,
    )

    q_norm = OfflineWorldQuery(b_norm.branch_dir)
    q_comp = OfflineWorldQuery(b_comp.branch_dir)
    corr = q_norm.rooms_by_id["corridor_f0"]
    (x0, y0), (x1, y1) = corr.bounds_xy
    eye = [round(x0 + 0.55, 3), round(y0 + 0.55, 3), round(corr.elevation_z + 1.45, 3)]
    lookat = [round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3), round(corr.elevation_z + 0.75, 3)]

    frames = [
        {
            "timestamp_s": idx * 0.1,
            "world_id": q_norm.spec.meta.world_id if idx < 3 else q_comp.spec.meta.world_id,
            "branch_id": "normal" if idx < 3 else "composite",
            "cam_pose_xyz": eye,
            "lookat_xyz": lookat,
            "clean_rgb": np.full((16, 16, 3), 120, dtype=np.uint8),
            "degraded_rgb": np.full((16, 16, 3), 100, dtype=np.uint8),
            "clean_depth": np.full((16, 16), 2.5, dtype=np.float32),
            "degraded_depth": np.full((16, 16), 2.6, dtype=np.float32),
            "room_id": "corridor_f0",
            "field_sample": {},
            "door_states": {},
            "events": [],
        }
        for idx in range(6)
    ]
    h5_ok = tmp_path / "ok.h5"
    export_trajectory_hdf5(frames, h5_ok)
    eqa_path = tmp_path / "eqa.jsonl"
    export_eqa_jsonl_dataset(
        l1_dir=l1_dir,
        l2_dir=b_norm.branch_dir,
        branch_a_dir=b_norm.branch_dir,
        branch_b_dir=b_comp.branch_dir,
        out_jsonl=eqa_path,
        hdf5_path=h5_ok,
    )
    worlds = [l1_dir, b_norm.branch_dir, b_comp.branch_dir]
    base_rows = [json.loads(line) for line in eqa_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_ok)["passed"] is True

    def _write_rows(name: str, mod_rows: list[dict]) -> Path:
        p = tmp_path / name
        p.write_text("\n".join(json.dumps(r) for r in mod_rows) + "\n", encoding="utf-8")
        return p

    # 1. Clearing frame_indices=[] and evidence_sources_by_world={} on hybrid eqa_02 MUST fail & stay in denominator (5)!
    rows_empty_hyb = [json.loads(json.dumps(r)) for r in base_rows]
    for r in rows_empty_hyb:
        if r["sample_id"] == "eqa_02_cross_timepoint_change":
            r["frame_indices"] = []
            r["evidence_sources_by_world"] = {}
    rep_hyb1 = verify_eqa_evidence_traceability(_write_rows("hyb1.jsonl", rows_empty_hyb), worlds, hdf5_path=h5_ok)
    assert rep_hyb1["passed"] is False
    assert rep_hyb1["frame_citing_samples"] == 5
    assert rep_hyb1["frame_grounding_rate"] < 1.0

    # 2. Setting ALL 5 rows to empty hybrid MUST fail with frame_grounding_rate == 0.0 (never None/passed=True!)
    rows_all_empty_hyb = [json.loads(json.dumps(r)) for r in base_rows]
    for r in rows_all_empty_hyb:
        r["evidence_mode"] = "hybrid_trajectory_and_snapshot"
        r["frame_indices"] = []
        r["evidence_sources_by_world"] = {}
    rep_hyb_all = verify_eqa_evidence_traceability(_write_rows("hyb_all.jsonl", rows_all_empty_hyb), worlds, hdf5_path=h5_ok)
    assert rep_hyb_all["passed"] is False and rep_hyb_all["frame_grounding_rate"] == 0.0

    # 3. Setting ALL 5 rows to snapshot_grounded while passing trajectory HDF5 MUST fail!
    rows_all_snap = [json.loads(json.dumps(r)) for r in base_rows]
    for r in rows_all_snap:
        r["evidence_mode"] = "snapshot_grounded"
        r["frame_indices"] = []
        r["evidence_sources_by_world"] = {wid: {"mode": "world_snapshot", "frame_indices": []} for wid in r["world_ids"]}
    rep_snap_bypass = verify_eqa_evidence_traceability(_write_rows("snap_all.jsonl", rows_all_snap), worlds, hdf5_path=h5_ok)
    assert rep_snap_bypass["passed"] is False
    assert any(m.get("error") == "trajectory_provided_but_zero_frames_cited" for m in rep_snap_bypass["frame_mismatches"])

    # 4. Normal branch frames 0..2 lookat == cam_pose MUST fail!
    h5_norm_zero = tmp_path / "norm_zero_look.h5"
    shutil.copy2(h5_ok, h5_norm_zero)
    with h5py.File(h5_norm_zero, "r+") as hf:
        poses = np.asarray(hf["camera_poses_xyz"][...], dtype=np.float32)
        look_arr = np.asarray(hf["camera_lookat_xyz"][...], dtype=np.float32)
        look_arr[0:3] = poses[0:3]
        hf["camera_lookat_xyz"][...] = look_arr
    rep_nz = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_norm_zero)
    assert rep_nz["passed"] is False
    assert any(m.get("error") == "degenerate_zero_view_direction" for m in rep_nz["frame_mismatches"])

    # 5. NaN timestamps MUST fail!
    h5_nan_ts = tmp_path / "nan_ts.h5"
    shutil.copy2(h5_ok, h5_nan_ts)
    with h5py.File(h5_nan_ts, "r+") as hf:
        ts = np.asarray(hf["timestamps_s"][...], dtype=np.float64)
        ts[1] = np.nan
        hf["timestamps_s"][...] = ts
    rep_ts = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_nan_ts)
    assert rep_ts["passed"] is False and rep_ts["frame_grounding_rate"] == 0.0

    # 6. Byte-string RGB array of identical 4D shape MUST fail!
    h5_str_rgb = tmp_path / "str_rgb.h5"
    shutil.copy2(h5_ok, h5_str_rgb)
    with h5py.File(h5_str_rgb, "r+") as hf:
        del hf["observations/clean_rgb"]
        hf["observations"].create_dataset("clean_rgb", data=np.full((6, 16, 16, 3), b"abc", dtype="|S3"))
    rep_srgb = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_str_rgb)
    assert rep_srgb["passed"] is False
    assert any("invalid_clean_rgb_dtype" in str(m.get("error", "")) for m in rep_srgb["frame_mismatches"])

    # 7. Deleting `visibility` from visibility question MUST fail!
    rows_no_vis = [json.loads(json.dumps(r)) for r in base_rows]
    for r in rows_no_vis:
        if r["task_type"] == "occlusion_object_permanence":
            r["ground_truth_payload"].pop("visibility", None)
    rep_nv = verify_eqa_evidence_traceability(_write_rows("no_vis.jsonl", rows_no_vis), worlds, hdf5_path=h5_ok)
    assert rep_nv["passed"] is False
    assert any(m.get("error") == "missing_visibility_ground_truth_viewpoint" for m in rep_nv["frame_mismatches"])

    # 8. Float frame index 0.9 AND null (None) frame index MUST fail cleanly (zero TypeError)!
    rows_float_fi = [json.loads(json.dumps(r)) for r in base_rows]
    rows_float_fi[0]["frame_indices"][0] = 0.9
    rep_ffi = verify_eqa_evidence_traceability(_write_rows("float_fi.jsonl", rows_float_fi), worlds, hdf5_path=h5_ok)
    assert rep_ffi["passed"] is False
    assert any(m.get("error") == "non_integer_frame_index" for m in rep_ffi["frame_mismatches"])

    rows_null_fi = [json.loads(json.dumps(r)) for r in base_rows]
    rows_null_fi[0]["frame_indices"][0] = None
    rep_nfi = verify_eqa_evidence_traceability(_write_rows("null_fi.jsonl", rows_null_fi), worlds, hdf5_path=h5_ok)
    assert rep_nfi["passed"] is False
    assert any(m.get("error") == "non_integer_frame_index" for m in rep_nfi["frame_mismatches"])

    # 9. Empty world_id="" in HDF5 frames AND duplicate sample_id MUST fail!
    h5_empty_wid = tmp_path / "empty_wid.h5"
    shutil.copy2(h5_ok, h5_empty_wid)
    with h5py.File(h5_empty_wid, "r+") as hf:
        wids = [b"" if i == 0 else x for i, x in enumerate(hf["world_states/world_ids"][...])]
        del hf["world_states/world_ids"]
        hf["world_states"].create_dataset("world_ids", data=np.asarray(wids, dtype=h5py.string_dtype("utf-8")))
    rep_ewid = verify_eqa_evidence_traceability(eqa_path, worlds, hdf5_path=h5_empty_wid)
    assert rep_ewid["passed"] is False

    rows_dup_id = [json.loads(json.dumps(r)) for r in base_rows]
    rows_dup_id[1]["sample_id"] = rows_dup_id[0]["sample_id"]
    rep_dup = verify_eqa_evidence_traceability(_write_rows("dup_id.jsonl", rows_dup_id), worlds, hdf5_path=h5_ok)
    assert rep_dup["passed"] is False
    assert any(m.get("error") == "duplicate_sample_id" for m in rep_dup["missing_refs"])

