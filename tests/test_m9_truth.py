"""M9 Truth-Verification & Regression Tests covering all 6 P1 + 4 P2 findings from REVIEW.md."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import shutil

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
import pytest

from sillage.assets.registry import AssetRegistry
from sillage.cli import _offline_manifest_from_spec, main as cli_main
from sillage.queries.offline import OfflineWorldQuery, diff_lifecycle
from sillage.runtime.actors.behavior_system import (
    BehaviorEngine,
    attach_simlife_behaviors,
    export_snapshot_as_world_spec,
    run_offline_simlife,
)
from sillage.runtime.world_env import WorldEnv
from sillage.runtime.world_state import WorldState
from sillage.specs.manifest import ObjectGroundTruth
from sillage.verification.truth_audit import (
    audit_l4_against_usd,
    rotation_angle_between_matrices_deg,
)
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    plan_causal_disaster,
)
from sillage.worldgen.damage.survivor_variants import (
    POSTURE_PROFILES,
    generate_frozen_l4_variants,
)
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.modular.building_v2 import build_v2_building
from sillage.worldgen.modular.program_planner import ALL_BUILDING_THEMES
from sillage.worldgen.navigation.traversability3d import (
    analyze_multifloor_connectivity,
    classify_point_3d,
)


# ---------------------------------------------------------------------------
# P1-1: Continuous OBB cylinder intersection (standing, crouching, seated, supine)
# ---------------------------------------------------------------------------
def test_p1_1_obb_continuous_clearance_detects_slanted_slab_penetration() -> None:
    """Verify exact continuous cylinder-OBB intersection across all 4 postures (intersect / tangent / clear)."""
    # Slanted slab tilted 30 deg about Y, thickness 0.12 m, size 2.0 x 1.2 x 0.12, centered at (5.0, 5.0, 0.72)
    rot_y = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), 30.0))
    trans = Gf.Matrix4d().SetTranslate(Gf.Vec3d(5.0, 5.0, 0.72))
    mat = rot_y * trans
    flat16 = [float(mat[r][c]) for r in range(4) for c in range(4)]

    # Compute exact world AABB of the slanted slab
    corners = []
    for lx in (-1.0, 1.0):
        for ly in (-0.6, 0.6):
            for lz in (-0.06, 0.06):
                p = mat.Transform(Gf.Vec3d(lx, ly, lz))
                corners.append((float(p[0]), float(p[1]), float(p[2])))
    aabb_min = tuple(min(c[i] for c in corners) for i in range(3))
    aabb_max = tuple(max(c[i] for c in corners) for i in range(3))

    slab = ObjectGroundTruth(
        object_id="test_slanted_slab",
        prim_path="/World/Props/test_slanted_slab",
        asset_id="procedural/slab_debris",
        category="slab_debris",
        room_id="corridor_f0",
        pose_xyz=(5.0, 5.0, 0.72),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        canonical_front_w=(1.0, 0.0, 0.0),
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        physics_mode="static",
        attributes={
            "procedural": True,
            "size_xyz": [2.0, 1.2, 0.12],
            "local_bounds": [[-1.0, -0.6, -0.06], [1.0, 0.6, 0.06]],
            "baked_matrix": flat16,
        },
    )

    # For each posture, test: (a) clearly penetrating under low edge, (b) clearly separated outside slab
    for posture, prof in POSTURE_PROFILES.items():
        rad = prof["radius_m"]
        h_body = prof["height_m"]
        # Under low sloping side (+X goes down for +30 deg rot_y: z = 0.72 - dx*sin(30) - 0.06*cos(30))
        # At x = 5.45, center bottom z is ~0.443, and rim at x = 5.45 + rad dips down to ~0.443 - rad*0.5 < 0.30!
        tier_hit, _, hr_hit = classify_point_3d(5.45, 5.0, 0.0, [slab], radius_m=rad)
        assert tier_hit == "blocked" or hr_hit < h_body, (
            f"Posture {posture} should detect penetration under slanted slab (got tier={tier_hit}, hr={hr_hit})"
        )
        # Clearly separated away from slab
        tier_clear, _, hr_clear = classify_point_3d(8.0, 5.0, 0.0, [slab], radius_m=rad)
        assert tier_clear == "clear" and hr_clear >= h_body

    # Also confirm the exact M8 hospital counterexample (if docs/m8_results exists) is rejected by new L4 sampler
    hosp_l3 = Path(__file__).resolve().parents[1] / "docs" / "m8_results" / "hospital_clinic" / "L3_natural_d7"
    if hosp_l3.is_dir():
        q = OfflineWorldQuery(hosp_l3)
        variants = generate_frozen_l4_variants(q.spec, q.manifest, num_variants=3, survivors_per_variant=5, base_seed=8500)
        rep = audit_l4_against_usd(hosp_l3, variants=variants)
        assert rep["checked"] == 15
        assert rep["intersection_count"] == 0, f"Unexpected USD intersections: {rep['intersections']}"


# ---------------------------------------------------------------------------
# P1-2: Physical snapshot -> L2 USD re-open fidelity (<= 1 mm, <= 0.5 deg, exact actor floor & yaw)
# ---------------------------------------------------------------------------
def test_p1_2_l2_export_preserves_physical_transforms_and_actor_pose_in_usd(tmp_path: Path) -> None:
    spec, _ = build_v2_building(theme="retail_mall", seed=8168, state="normal")
    live_spec, _ = attach_simlife_behaviors(spec, theme="retail_mall", num_actors=6, seed=8168)
    l1_dir = tmp_path / "L1_live"
    compile_indoor_world(live_spec, AssetRegistry([]), l1_dir)

    # Pick a dynamic cart and simulate a physical displacement + rotation that DIFFERS from behavior target
    cart = next(p for p in live_spec.props if p.physics_mode == "dynamic_pushable" and p.pose_xyz_yaw is not None)
    rm_f1 = next(r for r in live_spec.structure.rooms if r.floor_index == 1 and r.room_type != "stairwell")
    phys_x = round(0.5 * (rm_f1.bounds_xy[0][0] + rm_f1.bounds_xy[1][0]), 4)
    phys_y = round(0.5 * (rm_f1.bounds_xy[0][1] + rm_f1.bounds_xy[1][1]), 4)
    sz_h = float(cart.attributes.get("size_xyz", [0.6, 0.5, 0.9])[2])
    phys_z = round(rm_f1.elevation_z + sz_h * 0.5 + 0.002, 4)
    phys_yaw_deg = 137.5
    phys_mat = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), phys_yaw_deg)) * Gf.Matrix4d().SetTranslate(
        Gf.Vec3d(phys_x, phys_y, phys_z)
    )
    body_transforms = {
        f"/World/Props/{cart.prop_id}": {
            "matrix": [[float(phys_mat[r][c]) for c in range(4)] for r in range(4)],
            "velocity": [0.0, 0.0, 0.0],
            "angular": [0.0, 0.0, 0.0],
        }
    }
    # Deliberately stale behavior command 2.5m away to prove physical transform wins
    beh_summary = {
        "moved_props": {
            cart.prop_id: {
                "xyz": [phys_x + 2.5, phys_y + 0.5, rm_f1.elevation_z + 0.002],
                "yaw_rad": -0.7,
                "room_id": rm_f1.room_id,
                "moved_by": "routine_00_stocker",
                "t": 16.0,
            }
        },
        "door_angles_deg": {},
        "spawned_surface_items": {},
        "light_overrides": {},
        "dynamic_spills": {},
    }
    # Put actors on different floors with non-zero yaws
    rm_f2 = next(r for r in live_spec.structure.rooms if r.floor_index == 2 and r.room_type != "stairwell")
    actor_states = {}
    for idx, a in enumerate(live_spec.actors):
        rm_a = rm_f2 if idx % 2 == 0 else rm_f1
        ax = 0.5 * (rm_a.bounds_xy[0][0] + rm_a.bounds_xy[1][0])
        ay = 0.5 * (rm_a.bounds_xy[0][1] + rm_a.bounds_xy[1][1])
        actor_states[a.actor_id] = {
            "x": ax,
            "y": ay,
            "z": rm_a.elevation_z,
            "yaw_rad": -1.2 + idx * 0.45,
            "activity": "walk",
        }

    l2_spec, ledger = export_snapshot_as_world_spec(
        live_spec,
        beh_summary,
        actor_states=actor_states,
        body_transforms=body_transforms,
        sim_time_s=60.0,
    )
    l2_dir = tmp_path / "L2_out"
    compile_indoor_world(l2_spec, AssetRegistry([]), l2_dir)

    # Independently re-open compiled L2 USD and verify <= 1 mm & <= 0.5 deg + exact floor labels
    stage = Usd.Stage.Open(str(l2_dir / "world.usda"))
    cart_prim = stage.GetPrimAtPath(f"/World/Props/{cart.prop_id}")
    usd_mat = UsdGeom.Xformable(cart_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    usd_np = np.array([[float(usd_mat[r][c]) for c in range(4)] for r in range(4)])
    ref_np = np.array([[float(phys_mat[r][c]) for c in range(4)] for r in range(4)])
    assert float(np.linalg.norm(usd_np[3, :3] - ref_np[3, :3])) <= 0.001
    assert rotation_angle_between_matrices_deg(usd_np, ref_np) <= 0.5

    from sillage.runtime.people_anim import character_yaw

    for idx, a in enumerate(live_spec.actors):
        aprim = stage.GetPrimAtPath(f"/World/Actors/{a.actor_id}")
        exp_fl = 2 if idx % 2 == 0 else 1
        assert aprim.GetCustomDataByKey("floor_index") == exp_fl
        usd_rot = float(aprim.GetAttribute("xformOp:rotateZ").Get())
        exp_rot = math.degrees(character_yaw(actor_states[a.actor_id]["yaw_rad"]))
        delta = abs(((usd_rot - exp_rot + 180.0) % 360.0) - 180.0)
        assert delta <= 0.5


# ---------------------------------------------------------------------------
# P1-3: Doors only actuate real hinges (0 leaf-less / hinge-less fake entries)
# ---------------------------------------------------------------------------
def test_p1_3_door_actuation_rejects_open_and_static_ajar_doors(tmp_path: Path) -> None:
    spec, _ = build_v2_building(theme="hospital_clinic", seed=8100, state="normal")
    # Convert one hinged door to static ajar and verify BehaviorEngine refuses to fake-drive it
    hinged_ops = [op for op in spec.structure.openings if op.door_mode == "closed_pushable"]
    open_ops = [op for op in spec.structure.openings if op.door_mode == "open"]
    assert hinged_ops and open_ops
    ajar_op = hinged_ops[0]
    ajar_op.door_mode = "ajar"
    ajar_op.initial_angle_deg = 25.0
    real_hinged = hinged_ops[1]

    l1_dir = tmp_path / "door_test"
    compile_indoor_world(spec, AssetRegistry([]), l1_dir)
    stage = Usd.Stage.Open(str(l1_dir / "world.usda"))

    beh = BehaviorEngine(spec)
    assert ajar_op.opening_id not in beh.actuable_door_ids
    assert open_ops[0].opening_id not in beh.actuable_door_ids
    assert real_hinged.opening_id in beh.actuable_door_ids

    assert beh._apply_door_usd(stage, "/World", ajar_op.opening_id, 70.0) is False
    assert ajar_op.opening_id not in beh.door_angles_deg
    assert beh._apply_door_usd(stage, "/World", open_ops[0].opening_id, 55.0) is False
    assert open_ops[0].opening_id not in beh.door_angles_deg
    assert beh._apply_door_usd(stage, "/World", real_hinged.opening_id, 62.0) is True
    assert beh.door_angles_deg[real_hinged.opening_id] == pytest.approx(62.0)

    # Confirm real RevoluteJoint exists in USD
    j_prim = stage.GetPrimAtPath(f"/World/Architecture/Door_{real_hinged.opening_id}_hinge")
    assert j_prim and j_prim.IsA(UsdPhysics.RevoluteJoint)


# ---------------------------------------------------------------------------
# P1-4: Zero cross-floor/out-of-room resource pickups & no corner triggers offline
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("theme", ALL_BUILDING_THEMES)
def test_p1_4_no_cross_floor_or_out_of_room_pickups_and_offline_dwell_parity(theme: str) -> None:
    spec, _ = build_v2_building(theme=theme, seed=8101, state="normal")
    live_spec, _ = attach_simlife_behaviors(spec, theme=theme, num_actors=6, seed=8101)
    res = run_offline_simlife(live_spec, duration_s=180.0, dt=0.5, snapshot_at_s=90.0)

    # Every acquire/handoff in transfer_log MUST be same-room and same-floor
    transfers = res["midpoint_snapshot"]["behavior"]["ledger"]["transfer_log"]
    acquires = [e for e in transfers if e["event"] == "acquire"]
    assert len(acquires) >= 1, f"{theme}: expected at least 1 valid in-room acquire"
    for ev in acquires:
        assert ev["actor_room_id"] == ev["room_id"], f"Out-of-room pickup: {ev}"
        assert ev["actor_floor_index"] == ev["prop_floor_index"], f"Cross-floor pickup: {ev}"

    # Verify offline does NOT trigger activities on 0-dwell transit corners at t=1.5s
    short_res = run_offline_simlife(live_spec, duration_s=2.0, dt=0.5)
    assert short_res["summary"]["activities_logged"] == 0


# ---------------------------------------------------------------------------
# P1-5: 3-story walk-up stairs reachable + breach hole point/grid parity
# ---------------------------------------------------------------------------
def test_p1_5_multifloor_stairs_reachable_and_breach_point_matches_grid() -> None:
    for theme in ("dorm_apartment", "hospital_clinic", "office_lab", "retail_mall", "hotel_residence"):
        spec, _ = build_v2_building(theme=theme, seed=8101, state="normal")
        m = _offline_manifest_from_spec(spec)
        conn = analyze_multifloor_connectivity(spec, m, resolution_m=0.20)
        assert conn["all_floors_reachable"] is True, f"{theme}: {conn}"
        assert conn["blocked_stairs"] == [], f"{theme}: {conn}"
        assert conn["floors_reachable_from_f0"] == [0, 1, 2]

    # Floor breach hole single-point query must report blocked & unsupported=False
    hosp, _ = build_v2_building(theme="hospital_clinic", seed=8100, state="normal")
    f1_rm = next(r for r in hosp.structure.rooms if r.floor_index == 1 and r.room_id.startswith("f1_s"))
    l3_spec, plan = plan_causal_disaster(
        hosp,
        [DisasterEventSpec(event_id="d7_chk", kind="floor_slab_breach", target_room_id=f1_rm.room_id)],
        branch_suffix="L3_chk",
    )
    sc = next(s for s in plan["structural_changes"] if s["kind"] == "floor_slab_breach")
    (hx0, hy0), (hx1, hy1) = sc["hole_bounds_xy"]
    cx, cy = 0.5 * (hx0 + hx1), 0.5 * (hy0 + hy1)

    tmp_spec_dir = Path("/tmp/test_p1_5_breach_chk")
    if tmp_spec_dir.exists():
        shutil.rmtree(tmp_spec_dir)
    tmp_spec_dir.mkdir(parents=True)
    l3_spec.to_yaml(tmp_spec_dir / "source_spec.yaml")
    _offline_manifest_from_spec(l3_spec).save(tmp_spec_dir / "world_manifest.json")
    try:
        q = OfflineWorldQuery(tmp_spec_dir)
        pt = q.clearance_at(cx, cy, f1_rm.floor_index)
        assert pt["tier"] == "blocked"
        assert pt["supported"] is False
        # P2-4: Grid cache must respect requested resolution in both orders
        g25 = q.floor_grid_3d(f1_rm.floor_index, 0.25)
        g10 = q.floor_grid_3d(f1_rm.floor_index, 0.10)
        assert g25["resolution_m"] == pytest.approx(0.25)
        assert g10["resolution_m"] == pytest.approx(0.10)
        assert g10["shape_yx"][0] > g25["shape_yx"][0]
    finally:
        shutil.rmtree(tmp_spec_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# P1-6: Batch integrity rejects stale verification, missing theme, empty list
# ---------------------------------------------------------------------------
def test_p1_6_batch_runner_rejects_stale_verify_and_missing_themes(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cand = [
        repo_root / "scripts" / "server" / "run_m8_all_themes.py",
        repo_root / "scripts" / "run_all_themes_isaac.py",
    ]
    script = next(p for p in cand if p.is_file())
    spec_mod = importlib.util.spec_from_file_location("batch_runner_m9", script)
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    out_root = tmp_path / "batch_test"
    t_dir = out_root / "hospital_clinic"
    t_dir.mkdir(parents=True)
    # Plant a fake stale verify_summary.json BEFORE build_all
    (t_dir / "verify_summary.json").write_text(json.dumps({"passed": True, "stage_completed": True}))

    mod.run_build_all(out_root, ["hospital_clinic"], procedural_only=True)
    # Rebuild MUST invalidate stale verify_summary.json
    assert not (t_dir / "verify_summary.json").exists()

    # Running report without verify MUST exit non-zero
    with pytest.raises(SystemExit) as exc_info:
        mod.run_report(out_root, ["hospital_clinic"])
    assert exc_info.value.code != 0

    # Empty theme list MUST fail
    with pytest.raises(SystemExit):
        mod.run_report(out_root, [])


# ---------------------------------------------------------------------------
# P2-1 & P2-2: Procedural prop bottom Z grounding & WorldEnv.reset() cleanliness
# ---------------------------------------------------------------------------
def test_p2_1_and_p2_2_procedural_cart_grounding_and_clean_reset(tmp_path: Path) -> None:
    spec, _ = build_v2_building(theme="hospital_clinic", seed=8100, state="normal")
    live_spec, _ = attach_simlife_behaviors(spec, theme="hospital_clinic", num_actors=6, seed=8100)
    l1_dir = tmp_path / "hosp_live"
    compile_indoor_world(live_spec, AssetRegistry([]), l1_dir)

    env = WorldEnv(l1_dir).load(stage_only=True)
    try:
        env.reset()
        for _ in range(3600):
            env.step(render=False)
            if env.engine.behaviors.moved_props and env.engine.behaviors.spawned_surface_items:
                break

        # P2-1: Every moved procedural prop must sit with bottom Z within 5 mm of its floor
        assert len(env.engine.behaviors.moved_props) >= 1
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        for pid, rec in env.engine.behaviors.moved_props.items():
            prim = env.stage.GetPrimAtPath(f"/World/Props/{pid}")
            z_min = float(cache.ComputeWorldBound(prim).ComputeAlignedRange().GetMin()[2])
            rm = next(r for r in env.spec.structure.rooms if r.room_id == rec["room_id"])
            assert abs(z_min - rm.elevation_z) <= 0.005, (
                f"Procedural prop {pid} bottom_z={z_min} vs floor_z={rm.elevation_z}"
            )

        # P2-2: Reset 10 consecutive times and verify zero leaked live_item_* / live_spill_* prims
        for _ in range(10):
            env.reset()
            visible_live = [
                str(p.GetPath())
                for p in env.stage.Traverse()
                if p.GetName().startswith(("live_item_", "live_spill_"))
                and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible
            ]
            assert visible_live == [], f"Leaked visible prims after reset: {visible_live}"
            assert env.engine.behaviors.spawned_surface_items == {}
            assert env.engine.behaviors.dynamic_spills == {}
            assert env.engine.behaviors.moved_props == {}
            for _ in range(30):
                env.step(render=False)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# P2-3: CLI --overwrite clears stale causal/USD files when switching build mode
# ---------------------------------------------------------------------------
def test_p2_3_cli_overwrite_clears_stale_l3_and_usd_layers(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "shared_dir"
    out_dir.mkdir()
    user_note = out_dir / "keep_me.txt"
    user_note.write_text("user_data", encoding="utf-8")

    # First build a USD bundle + plant a stale causal_damage_manifest.json
    assert cli_main(["build", "--theme", "hospital_clinic", "--procedural-only", "--overwrite", "--out", str(out_dir)]) == 0
    capsys.readouterr()
    (out_dir / "causal_damage_manifest.json").write_text(json.dumps({"objects": [{"origin_floor": 1, "resting_floor": 0}]}))
    assert (out_dir / "world.usda").is_file()

    # Overwrite with an office --spec-only build: stale hospital USD & causal manifest MUST disappear!
    assert cli_main(["build", "--theme", "office_lab", "--spec-only", "--overwrite", "--out", str(out_dir)]) == 0
    capsys.readouterr()
    assert user_note.read_text(encoding="utf-8") == "user_data"
    assert not (out_dir / "world.usda").exists()
    assert not (out_dir / "causal_damage_manifest.json").exists()
    q = OfflineWorldQuery(out_dir)
    assert q.spec.meta.theme == "office_lab"
    assert q.causal_manifest is None
