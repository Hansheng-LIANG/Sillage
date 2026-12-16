"""Comprehensive regression tests covering all 17 findings from the Data-Infra / Sillage audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from sillage.assets.registry import AssetRegistry
from sillage.cli import _offline_manifest_from_spec, main as cli_main
from sillage.queries.offline import diff_lifecycle
from sillage.runtime.actors.behavior_system import (
    BehaviorEngine,
    attach_simlife_behaviors,
    export_snapshot_as_world_spec,
    run_offline_simlife,
)
from sillage.runtime.disturbances.lighting import LightingDisturbanceController
from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine
from sillage.specs.manifest import (
    ObjectGroundTruth,
    WorldManifest,
    infer_geometry_stage,
    rotation_from_row_matrix4d,
)
from sillage.specs.world_spec import PhysicsForceSpec, PropSpec
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    plan_causal_disaster,
)
from sillage.worldgen.damage.physics_baker import (
    building_bounds_xyz,
    evaluate_baked_body,
    summarize_causal_bake,
)
from sillage.worldgen.damage.survivor_variants import (
    POSTURE_PROFILES,
    evaluate_continuous_l2_actors,
    generate_frozen_l4_variants,
)
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.modular.building_v2 import build_v2_building
from sillage.worldgen.modular.furniture_groups import load_receptacle_priors
from sillage.worldgen.navigation.traversability3d import (
    build_floor_traversability_grid,
    classify_point_3d,
    point_in_floor_cutout,
)


def _quat_rotate_vec(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = q
    vx, vy, vz = v
    # q * (0, v) * q^-1
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


# ---------------------------------------------------------------------------
# Item 01: CLI non-empty directory protection & input/output collision guard
# ---------------------------------------------------------------------------
def test_item01_cli_refuses_non_empty_and_preserves_unrelated_files(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()
    sentinel = out_dir / "keep_my_notes.txt"
    sentinel.write_text("do not delete", encoding="utf-8")

    # Default (no --overwrite) must refuse both Tier 0 and Tier 1 without deleting sentinel
    with pytest.raises(FileExistsError):
        cli_main(["build", "--theme", "hospital_clinic", "--spec-only", "--out", str(out_dir)])
    assert sentinel.read_text(encoding="utf-8") == "do not delete"

    with pytest.raises(FileExistsError):
        cli_main(["build", "--theme", "hospital_clinic", "--procedural-only", "--out", str(out_dir)])
    assert sentinel.read_text(encoding="utf-8") == "do not delete"

    # Explicit --overwrite replaces only managed artifacts and keeps unrelated user files
    assert (
        cli_main(
            [
                "build",
                "--theme",
                "hospital_clinic",
                "--procedural-only",
                "--overwrite",
                "--out",
                str(out_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert sentinel.read_text(encoding="utf-8") == "do not delete"
    assert (out_dir / "world.usda").is_file()
    assert (out_dir / "world_manifest.json").is_file()

    # Branching with output == input must be rejected even with --overwrite
    with pytest.raises(ValueError, match="overlaps"):
        cli_main(
            [
                "branch",
                "--l2",
                str(out_dir),
                "--procedural-only",
                "--overwrite",
                "--out",
                str(out_dir),
            ]
        )
    assert sentinel.read_text(encoding="utf-8") == "do not delete"
    assert (out_dir / "source_spec.yaml").is_file()


# ---------------------------------------------------------------------------
# Item 02 & Item 11: Physics baker bounds, pre-freeze convergence, metrics
# ---------------------------------------------------------------------------
def test_item02_and_11_physics_baker_flags_oob_unsettled_and_separates_falls() -> None:
    spec, _ = build_v2_building(theme="hospital_clinic", seed=8101, state="normal")
    bmin, bmax = building_bounds_xyz(spec)
    floor_elevs = sorted({(r.floor_index, float(r.elevation_z)) for r in spec.structure.rooms})

    # 1. Escaped out-of-bounds tray at Z=-149.7 m must NEVER be marked resting_floor=0 or converged
    tray = PropSpec(
        prop_id="tray_escaped",
        room_id="f1_s0_clinic_exam",
        category="tray",
        placement="explicit",
        pose_xyz_yaw=(2.4, 2.2, 4.1, 0.0),
        mass_kg=1.2,
    )
    ev_oob = evaluate_baked_body(
        prop=tray,
        init_pos=[2.4, 2.2, 4.1],
        final_pos=[-6.04, -2.63, -149.7],
        tilt_deg=36.5,
        residual_m=25.36,
        lin_vel_mps=50.0,
        ang_vel_rps=2.0,
        origin_floor=1,
        floor_elevs=floor_elevs,
        bmin=bmin,
        bmax=bmax,
        landed_room=None,
        room_z=0.0,
        is_intact_prop=True,
    )
    assert ev_oob["in_bounds"] is False
    assert ev_oob["settled"] is False
    assert ev_oob["resting_floor"] is None
    assert ev_oob["status"] == "escaped_out_of_bounds"
    assert ev_oob["post_bake_tier"] == "invalid_escaped"

    # 2. Unsettled in-bounds body must record settled=False and NOT be silently masked as converged
    cup = PropSpec(
        prop_id="cup_sliding",
        room_id="f0_s0_triage_lobby",
        category="cup",
        placement="explicit",
        pose_xyz_yaw=(2.0, 2.0, 0.01, 0.0),
        mass_kg=0.5,
    )
    ev_unsettled = evaluate_baked_body(
        prop=cup,
        init_pos=[2.0, 2.0, 3.5],
        final_pos=[2.2, 2.1, 0.02],
        tilt_deg=2.0,
        residual_m=0.06,
        lin_vel_mps=0.25,
        ang_vel_rps=0.05,
        origin_floor=1,
        floor_elevs=floor_elevs,
        bmin=bmin,
        bmax=bmax,
        landed_room="f0_s0_triage_lobby",
        room_z=0.0,
        is_intact_prop=True,
    )
    assert ev_unsettled["in_bounds"] is True
    assert ev_unsettled["settled"] is False
    # Lightweight flat-resting body stays interactive_pushable (not forcibly frozen to hide residual)
    assert ev_unsettled["post_bake_tier"] == "interactive_pushable"
    assert ev_unsettled["physics_mode"] == "dynamic_pushable"

    # 3. Summary separates original props vs spawned debris falls and rejects escaped bodies
    plan = {"events": [], "structural_changes": [], "secondary_hazards": [], "metastable_drops": []}
    diffs = [
        {
            "prop_id": "tray_escaped",
            "status": "escaped_out_of_bounds",
            "is_original_prop": True,
            "in_bounds": False,
            "settled_before_freeze": False,
            "origin_floor": 1,
            "resting_floor": None,
            "settle_residual_m": 25.36,
            "linear_vel_mps": 50.0,
            "angular_vel_rps": 2.0,
            "post_bake_tier": "invalid_escaped",
        },
        {
            "prop_id": "desk_fell",
            "status": "fell_through_floor",
            "is_original_prop": True,
            "in_bounds": True,
            "settled_before_freeze": True,
            "origin_floor": 1,
            "resting_floor": 0,
            "settle_residual_m": 0.0,
            "linear_vel_mps": 0.0,
            "angular_vel_rps": 0.0,
            "post_bake_tier": "frozen_heavy",
        },
        {
            "prop_id": "chunk_0",
            "status": "spawned_debris",
            "is_original_prop": False,
            "in_bounds": True,
            "settled_before_freeze": True,
            "origin_floor": 1,
            "resting_floor": 0,
            "settle_residual_m": 0.001,
            "linear_vel_mps": 0.0,
            "angular_vel_rps": 0.0,
            "post_bake_tier": "frozen_heavy",
        },
    ]
    cm = summarize_causal_bake(
        source_world_id="src",
        baked_world_id="dst",
        bake_seconds=7.0,
        bake_elapsed_seconds=8.0,
        causal_plan=plan,
        total_objects=100,
        object_diffs=diffs,
        released_batches=[0, 1, 2, 3],
    )
    assert cm["pre_freeze_converged"] is False
    assert cm["escaped_out_of_bounds_count"] == 1
    assert cm["fell_through_floor_count"] == 2
    assert cm["original_props_fell_through_floor_count"] == 1
    assert cm["spawned_debris_fell_through_floor_count"] == 1


# ---------------------------------------------------------------------------
# Item 03: Synchronized L2 snapshot (no future spills/items/actors mixup)
# ---------------------------------------------------------------------------
def test_item03_offline_simlife_exports_synchronized_snapshot_time() -> None:
    spec, _ = build_v2_building(theme="hospital_clinic", seed=8101, state="normal")
    live_spec, _ = attach_simlife_behaviors(spec, theme="hospital_clinic", num_actors=6, seed=8101)
    res = run_offline_simlife(live_spec, duration_s=120.0, dt=0.5, snapshot_at_s=60.0)

    ledger = res["ledger"]
    assert ledger["snapshot_time_s"] == pytest.approx(60.0, abs=1e-3)
    assert "snapshot_t_s:60.0" in res["l2_spec"].meta.tags

    # Zero events after 60.0s may leak into the exported L2 ledger
    for sp in ledger["all_spills"]:
        assert sp["created_t"] <= 60.0 + 1e-6
    for sp in ledger["active_spills"]:
        assert sp["created_t"] <= 60.0 + 1e-6
    for it in ledger["spawned_surface_items"]:
        assert it["t"] <= 60.0 + 1e-6
    for c in ledger["contention_log"]:
        assert c["t"] <= 60.0 + 1e-6

    # Exported actor snapshots must match midpoint_snapshot actors exactly
    mid_actors = res["midpoint_snapshot"]["actors"]
    for a in ledger["actor_snapshots"]:
        ma = mid_actors[a["actor_id"]]
        assert math.dist(a["xyz"], [ma["x"], ma["y"], ma["z"]]) < 1e-3


# ---------------------------------------------------------------------------
# Item 04: L4 clearance rejects floor holes, enforces posture radius & count
# ---------------------------------------------------------------------------
def test_item04_l4_clearance_excludes_holes_checks_posture_radius_and_count() -> None:
    spec, _ = build_v2_building(theme="dorm_apartment", seed=8134, state="normal")
    upper_f1 = next(r for r in spec.structure.rooms if r.floor_index == 1 and r.room_id.startswith("f1_s"))
    ev = DisasterEventSpec(
        event_id="dorm_d7",
        kind="floor_slab_breach",
        target_room_id=upper_f1.room_id,
        natural_in_place=True,
        select_loaded_slab_zone=True,
        seed=8401,
    )
    l3_spec, _ = plan_causal_disaster(spec, [ev], branch_suffix="L3_test")
    manifest = _offline_manifest_from_spec(l3_spec)
    rooms = {r.room_id: r for r in l3_spec.structure.rooms}

    variants = generate_frozen_l4_variants(
        l3_spec, manifest, num_variants=3, survivors_per_variant=5, base_seed=8500
    )
    for v in variants:
        assert v["survivor_count"] == 5
        assert v["all_clearances_verified"] is True
        for s in v["survivors"]:
            rm = rooms[s["room_id"]]
            x, y, z = s["xyz"]
            rad = POSTURE_PROFILES[s["posture"]]["radius_m"]
            assert not point_in_floor_cutout(l3_spec, rm, x, y, margin_m=rad)
            tier, _, hr = classify_point_3d(x, y, z, manifest.objects, radius_m=rad)
            assert tier != "blocked"
            assert hr >= POSTURE_PROFILES[s["posture"]]["min_headroom_m"]

    # Empty-candidate guard: all_clearances_verified must be False if target count cannot be met
    empty_spec = l3_spec.model_copy(deep=True)
    empty_spec.structure.rooms = [r for r in empty_spec.structure.rooms if r.room_type == "stairwell"]
    empty_vars = generate_frozen_l4_variants(
        empty_spec, manifest, num_variants=1, survivors_per_variant=5, base_seed=8500
    )
    assert empty_vars[0]["survivor_count"] == 0
    assert empty_vars[0]["all_clearances_verified"] is False


# ---------------------------------------------------------------------------
# Item 05: Moving a cart synchronously moves its L1 & L2 supported children
# ---------------------------------------------------------------------------
def test_item05_moved_cart_keeps_children_attached_in_l2_and_usd(tmp_path: Path) -> None:
    spec, _ = build_v2_building(theme="hospital_clinic", seed=8101, state="normal")
    live_spec, _ = attach_simlife_behaviors(spec, theme="hospital_clinic", num_actors=6, seed=8101)
    beh = BehaviorEngine(live_spec)

    # Pick a movable cart that already has L1 supported children
    cart = next(
        p for p in live_spec.props
        if p.category == "crash_cart"
        and any(c.parent_prop_id == p.prop_id for c in live_spec.props)
    )
    l1_children = [c.prop_id for c in live_spec.props if c.parent_prop_id == cart.prop_id]
    assert len(l1_children) >= 1

    # Also place a runtime L2 surface item on the cart BEFORE moving it
    slot = beh._find_free_surface_slot(cart, [0.08, 0.08, 0.18])
    assert slot is not None
    p0 = cart.pose_xyz_yaw
    assert p0 is not None
    c0, s0 = math.cos(-p0[3]), math.sin(-p0[3])
    dx0, dy0, dz0 = slot[0] - p0[0], slot[1] - p0[1], slot[2] - p0[2]
    beh.spawned_surface_items["live_item_001_test_vial"] = {
        "prop_id": "live_item_001_test_vial",
        "category": "bottle",
        "room_id": cart.room_id,
        "parent_prop_id": cart.prop_id,
        "pose_xyz": list(slot),
        "yaw_rad": p0[3],
        "parent_local_xyz": [dx0 * c0 - dy0 * s0, dx0 * s0 + dy0 * c0, dz0],
        "parent_local_yaw": 0.0,
        "size_xyz": [0.08, 0.08, 0.18],
        "material_hint": "glass",
        "tag": "test_vial",
        "placed_by": "routine_00_doctor",
        "t": 5.0,
    }

    # Move cart to a room on Floor 2 and rotate by 90 deg
    f2_corr = next(r for r in live_spec.structure.rooms if r.room_id == "corridor_f2")
    new_xyz = [
        round(0.5 * (f2_corr.bounds_xy[0][0] + f2_corr.bounds_xy[1][0]), 4),
        round(0.5 * (f2_corr.bounds_xy[0][1] + f2_corr.bounds_xy[1][1]), 4),
        round(f2_corr.elevation_z + 0.002, 4),
    ]
    new_yaw = p0[3] + math.pi * 0.5
    beh.moved_props[cart.prop_id] = {
        "xyz": new_xyz,
        "yaw_rad": new_yaw,
        "room_id": f2_corr.room_id,
        "floor_index": f2_corr.floor_index,
        "moved_by": "routine_00_doctor",
        "t": 30.0,
    }
    beh._sync_children_of_parent(
        None, "/World", cart.prop_id, new_xyz, new_yaw, f2_corr.room_id, f2_corr.floor_index, "routine_00_doctor", 30.0
    )

    l2_spec, ledger = export_snapshot_as_world_spec(live_spec, beh.summary(), sim_time_s=60.0)
    assert len(ledger["moved_child_props"]) == len(l1_children)

    # Compile to real USD and verify horizontal XY overlap & vertical support gap for EVERY child
    manifest = compile_indoor_world(l2_spec, AssetRegistry([]), tmp_path / "l2_usd")
    by_id = {o.object_id: o for o in manifest.objects}
    p_obj = by_id[cart.prop_id]
    for cid in [*l1_children, "live_item_001_test_vial"]:
        c_obj = by_id[cid]
        assert c_obj.room_id == f2_corr.room_id
        assert c_obj.attributes["support_xy_valid"] is True, f"Detached child {cid}: {c_obj.attributes}"
        assert abs(c_obj.pose_xyz[0] - p_obj.pose_xyz[0]) < 0.6
        assert abs(c_obj.pose_xyz[1] - p_obj.pose_xyz[1]) < 0.6
        assert abs(c_obj.attributes["support_gap_m"]) < 0.05


# ---------------------------------------------------------------------------
# Item 06 & Item 07: USD time rollback cleanliness & L2 light persistence
# ---------------------------------------------------------------------------
def test_item06_and_07_usd_time_rollback_and_l2_light_persistence(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom

    spec, _ = build_v2_building(theme="hospital_clinic", seed=8101, state="normal")
    live_spec, _ = attach_simlife_behaviors(spec, theme="hospital_clinic", num_actors=6, seed=8101)
    l1_dir = tmp_path / "l1_usd"
    compile_indoor_world(live_spec, AssetRegistry([]), l1_dir)
    stage = Usd.Stage.Open(str(l1_dir / "world.usda"))

    beh = BehaviorEngine(live_spec)
    sf = SpatialFieldEngine(live_spec)
    lit = LightingDisturbanceController(live_spec)

    # Snapshot at t=60s before future item, spill, and light dim
    beh_snap_t60 = beh.snapshot()
    sf_snap_t60 = sf.snapshot()

    lights_root_init = stage.GetPrimAtPath("/World/Disturbances/Lights")
    target_room = next(
        r
        for r in live_spec.structure.rooms
        if r.floor_index == 0
        and r.room_type not in {"corridor", "stairwell", "atrium"}
        and stage.GetPrimAtPath(f"/World/Disturbances/Lights/RoomLight_{r.room_id}").IsValid()
    )
    light_prim = stage.GetPrimAtPath(f"/World/Disturbances/Lights/RoomLight_{target_room.room_id}")
    base_i = float(light_prim.GetAttribute("inputs:intensity").Get())

    # Simulate future t=90s mutations on stage
    future_item = {
        "prop_id": "live_item_004_med_tray",
        "category": "tray",
        "room_id": target_room.room_id,
        "parent_prop_id": live_spec.props[0].prop_id,
        "pose_xyz": [5.0, 2.0, 0.9],
        "yaw_rad": 0.0,
        "size_xyz": [0.28, 0.20, 0.04],
        "tag": "med_tray",
        "placed_by": "routine_01_nurse",
        "t": 87.6,
    }
    beh.spawned_surface_items[future_item["prop_id"]] = future_item
    beh._apply_surface_item_usd(stage, "/World", future_item, visible=True)

    future_spill = {
        "spill_id": "live_spill_03_f0_s2_pharmacy_lab",
        "floor_index": 0,
        "room_id": target_room.room_id,
        "elevation_z": 0.0,
        "bounds_xy": [[14.0, 1.5], [15.3, 2.8]],
        "friction_static": 0.22,
        "friction_dynamic": 0.18,
        "active": True,
        "created_t": 87.7,
    }
    beh.dynamic_spills[future_spill["spill_id"]] = future_spill
    sf.register_dynamic_friction_patch(future_spill, stage=stage, world_root="/World")
    assert sf.friction_patches[future_spill["spill_id"]]["has_runtime_collider"] is False

    beh._apply_light(stage, lit, target_room.room_id, 0.22)
    assert float(light_prim.GetAttribute("inputs:intensity").Get()) == pytest.approx(base_i * 0.22, rel=1e-3)

    # Roll back to t=60s: future item, spill, and dim light must ALL revert on stage
    beh.restore(beh_snap_t60, stage=stage, lighting_ctrl=lit, spatial_fields=sf, world_root="/World")
    sf.restore(sf_snap_t60, stage=stage, world_root="/World")

    item_prim = stage.GetPrimAtPath("/World/Props/live_item_004_med_tray")
    spill_prim = stage.GetPrimAtPath("/World/PhysicsOverrides/live_spill_03_f0_s2_pharmacy_lab")
    assert UsdGeom.Imageable(item_prim).ComputeVisibility() == UsdGeom.Tokens.invisible
    assert UsdGeom.Imageable(spill_prim).ComputeVisibility() == UsdGeom.Tokens.invisible
    assert future_spill["spill_id"] not in sf.friction_patches
    assert float(light_prim.GetAttribute("inputs:intensity").Get()) == pytest.approx(base_i, rel=1e-3)

    # Item 07: Export L2 with dimmed single-light & multi-panel corridor rooms, recompile, verify intensities + restore
    corridor_r = next(
        r
        for r in live_spec.structure.rooms
        if r.floor_index == 0
        and r.room_type == "corridor"
        and len([p for p in lights_root_init.GetChildren() if p.GetName().startswith(f"RoomLight_{r.room_id}_panel_")]) >= 2
    )
    beh._apply_light(stage, lit, target_room.room_id, 0.22)
    beh._apply_light(stage, lit, corridor_r.room_id, 0.25)
    l2_spec, _ = export_snapshot_as_world_spec(live_spec, beh.summary(), sim_time_s=60.0)
    l2_dir = tmp_path / "l2_lit_usd"
    compile_indoor_world(l2_spec, AssetRegistry([]), l2_dir)
    l2_stage = Usd.Stage.Open(str(l2_dir / "world.usda"))

    l2_room_light = l2_stage.GetPrimAtPath(f"/World/Disturbances/Lights/RoomLight_{target_room.room_id}")
    l2_base = float(l2_room_light.GetCustomDataByKey("base_intensity"))
    assert float(l2_room_light.GetAttribute("inputs:intensity").Get()) == pytest.approx(l2_base * 0.22, rel=1e-3)

    # Multi-panel corridor must also have dimmed panels
    lights_root = l2_stage.GetPrimAtPath("/World/Disturbances/Lights")
    corr_panels = [p for p in lights_root.GetChildren() if p.GetName().startswith(f"RoomLight_{corridor_r.room_id}_panel_")]
    assert len(corr_panels) >= 2
    for panel in corr_panels:
        pbase = float(panel.GetCustomDataByKey("base_intensity"))
        assert float(panel.GetAttribute("inputs:intensity").Get()) == pytest.approx(pbase * 0.25, rel=1e-3)

    # Reload LightingDisturbanceController on L2: step_usd must NOT double-dim, and set_room(..., 1.0) recovers 100%
    lit2 = LightingDisturbanceController(l2_spec)
    assert lit2.overrides[target_room.room_id] == pytest.approx(0.22)
    lit2.step_usd(l2_stage, 1.0)
    assert float(l2_room_light.GetAttribute("inputs:intensity").Get()) == pytest.approx(l2_base * 0.22, rel=1e-3)
    lit2.set_room(l2_stage, target_room.room_id, 1.0)
    assert float(l2_room_light.GetAttribute("inputs:intensity").Get()) == pytest.approx(l2_base, rel=1e-3)


# ---------------------------------------------------------------------------
# Item 08: Continuous L2 actors retain exact 3D Z on stairs / elevators
# ---------------------------------------------------------------------------
def test_item08_continuous_l2_actors_preserve_true_z() -> None:
    spec, _ = build_v2_building(theme="hotel_residence", seed=8185, state="normal")
    manifest = _offline_manifest_from_spec(spec)
    stair_f1 = next(r for r in spec.structure.rooms if r.room_id == "stair_f1")
    sx = 0.5 * (stair_f1.bounds_xy[0][0] + stair_f1.bounds_xy[1][0])
    sy = 0.5 * (stair_f1.bounds_xy[0][1] + stair_f1.bounds_xy[1][1])
    elev = spec.structure.elevators[0]
    ex = 0.5 * (elev.shaft_bounds_xy[0][0] + elev.shaft_bounds_xy[1][0])
    ey = 0.5 * (elev.shaft_bounds_xy[0][1] + elev.shaft_bounds_xy[1][1])

    snaps = [
        {"actor_id": "guest_stair", "role": "guest", "xyz": [sx, sy, 6.231], "yaw_rad": 0.0, "activity": "walk"},
        {"actor_id": "guest_elev", "role": "guest", "xyz": [ex, ey, 4.95], "yaw_rad": 0.0, "activity": "ride_elevator"},
    ]
    res = evaluate_continuous_l2_actors(spec, manifest, snaps)
    by_id = {r["occupant_id"]: r for r in res}
    assert by_id["guest_stair"]["xyz"][2] == pytest.approx(6.231, abs=1e-4)
    assert by_id["guest_stair"]["projected_floor_xyz"][2] == pytest.approx(stair_f1.elevation_z, abs=1e-4)
    assert by_id["guest_stair"]["transit_zone"] == "stairwell_flight"
    assert by_id["guest_elev"]["xyz"][2] == pytest.approx(4.95, abs=1e-4)
    assert by_id["guest_elev"]["transit_zone"] == "elevator_shaft"


# ---------------------------------------------------------------------------
# Item 09: Retail mall atrium cutout & glass guardrails compiled in USD + nav
# ---------------------------------------------------------------------------
def test_item09_retail_mall_atrium_cutout_guardrails_and_grid(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom

    spec, _ = build_v2_building(theme="retail_mall", seed=8168, state="normal")
    out_dir = tmp_path / "mall_l1"
    manifest = compile_indoor_world(spec, AssetRegistry([]), out_dir)
    stage = Usd.Stage.Open(str(out_dir / "01_architecture.usd"))

    atrium_f1 = next(r for r in spec.structure.rooms if r.room_id == "atrium_well_f1")
    cuts = atrium_f1.attributes.get("floor_cutouts", [])
    assert len(cuts) == 1
    assert cuts[0]["kind"] == "atrium_void"
    assert cuts[0]["guardrail"] is True
    (cx0, cy0), (cx1, cy1) = cuts[0]["bounds_xy"]
    mid_x, mid_y = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)

    # Floor must be split into Strip_* under an Xform, with NO strip covering the opening center
    fl_prim = stage.GetPrimAtPath("/World/Architecture/Room_atrium_well_f1/Floor")
    assert fl_prim.GetTypeName() == "Xform"
    strips = list(fl_prim.GetChildren())
    assert len(strips) >= 2
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    for strip in strips:
        r = bbox_cache.ComputeWorldBound(strip).ComputeAlignedRange()
        bmin, bmax = r.GetMin(), r.GetMax()
        assert not (bmin[0] < mid_x < bmax[0] and bmin[1] < mid_y < bmax[1])

    # Guardrail prim hierarchy must exist on floor 1 & floor 2
    assert stage.GetPrimAtPath("/World/Architecture/Room_atrium_well_f1/AtriumGuardrail_0").IsValid()
    assert stage.GetPrimAtPath("/World/Architecture/Room_atrium_well_f2/AtriumGuardrail_0").IsValid()

    # Traversability grid must block atrium cutout center
    grid = build_floor_traversability_grid(spec, manifest, floor_index=1, resolution_m=0.25)
    ox, oy = grid["origin_xy"]
    ix = int((mid_x - ox) / 0.25)
    iy = int((mid_y - oy) / 0.25)
    assert grid["cells"][iy][ix] == "blocked"
    assert "floor_cutout:atrium_well_f1" in grid["cell_blockers"].get((ix, iy), [])


# ---------------------------------------------------------------------------
# Item 10: Tilted object quat_wxyz & canonical_front_w match USD matrix
# ---------------------------------------------------------------------------
def test_item10_tilted_object_quat_and_front_match_world_matrix(tmp_path: Path) -> None:
    from pxr import Gf

    spec, _ = build_v2_building(theme="hospital_clinic", seed=8101, state="normal")
    target = next(p for p in spec.props if p.parent_prop_id is None and p.pose_xyz_yaw is not None)

    # Author a strongly tilted (101.3 deg about X, then 35 deg about Z) baked_matrix
    rot_x = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 101.3))
    rot_z = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 35.0))
    trans = Gf.Matrix4d().SetTranslate(Gf.Vec3d(3.0, 2.0, 0.5))
    mat = rot_x * rot_z * trans
    flat16 = [float(mat[r][c]) for r in range(4) for c in range(4)]

    target.attributes["procedural"] = True
    target.attributes["size_xyz"] = [0.6, 0.5, 1.0]
    target.attributes["baked_matrix"] = flat16
    target.attributes["allow_overlap"] = True

    manifest = compile_indoor_world(spec, AssetRegistry([]), tmp_path / "tilted_usd")
    obj = next(o for o in manifest.objects if o.object_id == target.prop_id)
    assert abs(obj.quat_wxyz[1]) > 0.1 or abs(obj.quat_wxyz[2]) > 0.1

    # Local +Z and +X transformed by quat_wxyz must match mat row 2 and row 0
    z_from_q = _quat_rotate_vec(obj.quat_wxyz, (0.0, 0.0, 1.0))
    x_from_q = _quat_rotate_vec(obj.quat_wxyz, (1.0, 0.0, 0.0))
    assert math.dist(z_from_q, (float(mat[2][0]), float(mat[2][1]), float(mat[2][2]))) < 1e-3
    assert math.dist(x_from_q, (float(mat[0][0]), float(mat[0][1]), float(mat[0][2]))) < 1e-3
    assert math.dist(obj.canonical_front_w, x_from_q) < 1e-3


# ---------------------------------------------------------------------------
# Item 12: Package-data priors loader works & raises on missing explicit path
# ---------------------------------------------------------------------------
def test_item12_receptacle_priors_loaded_and_explicit_missing_raises(tmp_path: Path) -> None:
    priors = load_receptacle_priors()
    assert len(priors.get("receptacles", {})) >= 5
    with pytest.raises(FileNotFoundError):
        load_receptacle_priors(tmp_path / "does_not_exist.json")


# ---------------------------------------------------------------------------
# Item 13 & Item 15: Explicit geometry_stage, --from-baked, & daily item diff
# ---------------------------------------------------------------------------
def test_item13_and_15_geometry_stage_from_baked_and_daily_diff_label(tmp_path: Path, capsys) -> None:
    l1_dir = tmp_path / "L1"
    live_dir = tmp_path / "live"
    l3_plan_dir = tmp_path / "L3_plan"

    assert cli_main(["build", "--theme", "hospital_clinic", "--spec-only", "--out", str(l1_dir)]) == 0
    capsys.readouterr()
    assert (
        cli_main(
            [
                "run",
                "--spec",
                str(l1_dir),
                "--duration",
                "120",
                "--snapshot-at",
                "60",
                "--spec-only",
                "--out",
                str(live_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        cli_main(
            [
                "branch",
                "--l2",
                str(live_dir / "L2_snapshot"),
                "--l1",
                str(l1_dir),
                "--spec-only",
                "--out",
                str(l3_plan_dir),
            ]
        )
        == 0
    )
    br_out = json.loads(capsys.readouterr().out)
    assert br_out["geometry_stage"] == "pre_bake_planned"
    assert br_out["physx_baked"] is False
    l4_data = json.loads((l3_plan_dir / "l4_variants.json").read_text(encoding="utf-8"))
    assert l4_data["geometry_stage"] == "pre_bake_planned"

    # Item 15: L1->L2 daily-life spawned items must NOT be labeled spawned_debris
    lc = diff_lifecycle(l1_dir, live_dir / "L2_snapshot", l3_plan_dir)
    assert "spawned_debris" not in lc["L1_to_L2_summary"]
    if any(o["L1_to_L2"]["status"] == "spawned_daily_item" for o in lc["objects"] if o["L1_to_L2"]):
        assert lc["L1_to_L2_summary"].get("spawned_daily_item", 0) >= 1
    assert lc["L2_to_L3_summary"].get("spawned_debris", 0) >= 1

    # Item 13: --from-baked evaluates a physx_baked directory and reports physx_baked=True
    baked_dir = tmp_path / "L3_baked"
    baked_dir.mkdir()
    spec_l3 = (l3_plan_dir / "source_spec.yaml").read_text(encoding="utf-8")
    (baked_dir / "source_spec.yaml").write_text(spec_l3, encoding="utf-8")
    wm = WorldManifest.load(l3_plan_dir / "world_manifest.json")
    wm.geometry_stage = "physx_baked"
    wm.save(baked_dir / "world_manifest.json")
    eval_out_dir = tmp_path / "L4_eval"
    assert (
        cli_main(
            [
                "branch",
                "--from-baked",
                str(baked_dir),
                "--l2",
                str(live_dir / "L2_snapshot"),
                "--out",
                str(eval_out_dir),
            ]
        )
        == 0
    )
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["geometry_stage"] == "physx_baked"
    assert ev_out["physx_baked"] is True
    assert ev_out["all_l4_verified"] is True


# ---------------------------------------------------------------------------
# Item 14: Pure-Python manifest matches procedural USD rotated AABBs & yaw
# ---------------------------------------------------------------------------
def test_item14_offline_manifest_matches_usd_rotated_aabb(tmp_path: Path) -> None:
    spec, _ = build_v2_building(theme="hospital_clinic", seed=8101, state="normal")
    offline_m = _offline_manifest_from_spec(spec)
    usd_m = compile_indoor_world(spec, AssetRegistry([]), tmp_path / "hosp_usd")

    off_by_id = {o.object_id: o for o in offline_m.objects}
    usd_by_id = {o.object_id: o for o in usd_m.objects}
    assert set(off_by_id) == set(usd_by_id)

    rotated_checked = 0
    for oid, off_o in off_by_id.items():
        usd_o = usd_by_id[oid]
        off_dx = off_o.aabb_max[0] - off_o.aabb_min[0]
        off_dy = off_o.aabb_max[1] - off_o.aabb_min[1]
        usd_dx = usd_o.aabb_max[0] - usd_o.aabb_min[0]
        usd_dy = usd_o.aabb_max[1] - usd_o.aabb_min[1]
        assert abs(off_dx - usd_dx) < 0.01, f"{oid}: offline dx={off_dx} vs usd dx={usd_dx}"
        assert abs(off_dy - usd_dy) < 0.01, f"{oid}: offline dy={off_dy} vs usd dy={usd_dy}"
        if abs(usd_o.quat_wxyz[3]) > 0.1:
            rotated_checked += 1
            assert abs(abs(off_o.quat_wxyz[3]) - abs(usd_o.quat_wxyz[3])) < 1e-3
    assert rotated_checked >= 5


# ---------------------------------------------------------------------------
# Item 16: Six-theme runner supports --procedural-only with empty assets dir
# ---------------------------------------------------------------------------
def test_item16_m8_runner_procedural_only_without_assets(tmp_path: Path, monkeypatch) -> None:
    import importlib.util

    empty_assets = tmp_path / "empty_assets"
    empty_assets.mkdir()
    monkeypatch.setenv("DATA_INFRA_ROOT", str(empty_assets))
    monkeypatch.setenv("SILLAGE_ASSETS_DIR", str(empty_assets))

    # Locate runner script relative to repo root
    repo_root = Path(__file__).resolve().parents[1]
    cand_scripts = [
        repo_root / "scripts" / "server" / "run_m8_all_themes.py",
        repo_root / "scripts" / "run_all_themes_isaac.py",
    ]
    script_path = next(p for p in cand_scripts if p.is_file())
    spec_mod = importlib.util.spec_from_file_location("m8_runner_mod", script_path)
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    out_root = tmp_path / "m8_proc"
    mod.run_build_all(out_root, ["hospital_clinic"], procedural_only=True)
    assert (out_root / "hospital_clinic" / "L1_intact" / "world.usda").is_file()
    assert (out_root / "hospital_clinic" / "L1_live" / "world.usda").is_file()


# ---------------------------------------------------------------------------
# Item 17: S10 wheel_observations enforces floor Z and separates query fields
# ---------------------------------------------------------------------------
def test_item17_s10_wheel_observations_floor_isolation_and_dynamic_query() -> None:
    import numpy as np
    from sillage.runtime.disturbances.spatial_fields import (
        evaluate_wheel_friction_patches,
    )

    spec, _ = build_v2_building(theme="hospital_clinic", seed=8101, state="normal")
    # Author a static friction patch strictly on Floor 1 (z ~ 3.46)
    spec.disturbances.physics_forces.append(
        PhysicsForceSpec(
            event_id="f1_wet_patch",
            kind="friction_patch",
            bounds_xy=((4.0, 5.0), (6.0, 7.0)),
            floor_index=1,
            room_id="corridor_f1",
            friction_static=0.2,
            friction_dynamic=0.15,
        )
    )
    sf = SpatialFieldEngine(spec)
    assert sf.friction_patches["f1_wet_patch"]["has_runtime_collider"] is True

    # Register a dynamic spill on Floor 0 at same XY
    sf.register_dynamic_friction_patch(
        {
            "spill_id": "live_spill_f0",
            "floor_index": 0,
            "room_id": "corridor_f0",
            "elevation_z": 0.0,
            "bounds_xy": [[4.0, 5.0], [6.0, 7.0]],
            "friction_static": 0.22,
            "friction_dynamic": 0.18,
            "active": True,
        }
    )
    assert sf.friction_patches["live_spill_f0"]["has_runtime_collider"] is False

    # Robot wheels on Floor 0 (z = 0.081 -> wheel bottom at z = 0.0) inside XY [4..6, 5..7]
    f0_wheels = np.array([[5.0, 6.0, 0.081]] * 4, dtype=np.float64)
    on_patch_f0, on_query_f0 = evaluate_wheel_friction_patches(f0_wheels, spec, spatial_fields=sf)
    # Floor 1 static patch must NOT trigger on_patch on Floor 0
    assert not any(on_patch_f0)
    # Dynamic Floor 0 query patch IS reported separately in on_query_friction_patch
    assert all(on_query_f0)

    # Robot wheels on Floor 1 (z = 3.46 + 0.081) inside same XY DO trigger Floor 1 static patch
    f1_z = next(r.elevation_z for r in spec.structure.rooms if r.room_id == "corridor_f1")
    f1_wheels = np.array([[5.0, 6.0, f1_z + 0.081]] * 4, dtype=np.float64)
    on_patch_f1, on_query_f1 = evaluate_wheel_friction_patches(f1_wheels, spec, spatial_fields=sf)
    assert all(on_patch_f1)
    assert all(on_query_f1)


# ---------------------------------------------------------------------------
# GPU-discovered fixes: exterior window glazing collider & PortalQueue floor pruning
# ---------------------------------------------------------------------------


def test_exterior_windows_have_bounding_cube_glazing_collider(tmp_path: Path) -> None:
    """Exterior windows must include a transparent physics GlassPane collider so debris cannot fly into void."""
    from pxr import Usd, UsdPhysics

    from sillage.assets.registry import AssetRegistry
    from sillage.worldgen.indoor_compiler import compile_indoor_world
    from sillage.worldgen.modular.building_v2 import build_v2_building

    spec, _ = build_v2_building(theme="warehouse_factory", seed=8401)
    out_dir = tmp_path / "wh"
    compile_indoor_world(spec, AssetRegistry([]), out_dir)
    stage = Usd.Stage.Open(str(out_dir / "01_architecture.usd"))
    panes = [
        p
        for p in stage.Traverse()
        if p.GetName() == "GlassPane" and "/Frame_win_" in str(p.GetPath())
    ]
    assert len(panes) >= 1
    for pane in panes:
        assert pane.HasAPI(UsdPhysics.CollisionAPI)
        assert pane.HasAPI(UsdPhysics.MeshCollisionAPI)
        assert UsdPhysics.MeshCollisionAPI(pane).GetApproximationAttr().Get() == "boundingCube"
        assert pane.GetAttribute("primvars:doNotCastShadows").Get() is True


def test_portal_queue_prunes_actors_who_changed_floors(tmp_path: Path) -> None:
    """PortalQueue must prune actors who moved to another floor instead of deadlocking two floors."""
    from sillage.runtime.actors.manager import _ActorState
    from sillage.runtime.actors.portals import PortalQueue
    from sillage.worldgen.modular.building_v2 import build_v2_building

    spec, _ = build_v2_building(theme="hotel_residence", seed=8601)
    pq = PortalQueue(spec)

    # Find a Floor-1 door gate and seed a stale Floor-1 entry for actor A who is now on Floor 0
    f1_key = next(k for k, (_, _, z) in pq.gates.items() if z > 1.0)
    center, _, z1 = pq.gates[f1_key]
    pq.waiting[f1_key].append(("actor_a", 1, 5.0))
    pq.waiting[f1_key].append(("actor_b", 1, 10.0))

    class _DummyGrid:
        def clear(self, a, b):
            return True

        def nearest(self, p):
            return tuple(p)

        def xy(self, p):
            return tuple(p)

    states = {
        "actor_a": _ActorState(x=center[0], y=center[1] + 1.0, z=0.0, yaw_rad=0.0),
        "actor_b": _ActorState(x=center[0], y=center[1] + 1.0, z=z1, yaw_rad=0.0),
    }
    goals = pq.goals([], states, {z1: _DummyGrid()}, now=11.0)
    assert "actor_a" not in goals
    assert all(e[0] != "actor_a" for e in pq.waiting[f1_key])

