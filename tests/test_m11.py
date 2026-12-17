"""M11 Verification Suite: Multi-Disaster Causal Evolution, Recon Voids & 16-Pair Counterfactual Branching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Usd

from sillage.assets.registry import AssetRegistry
from sillage.queries.offline import OfflineWorldQuery, diff_branches
from sillage.runtime.branching import (
    BranchManager,
    InterventionSpec,
    verify_counterfactual_isolation,
)
from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    list_disaster_operators,
    plan_causal_disaster,
)
from sillage.worldgen.damage.operators import (
    apply_fire_sensor_degradation,
    circuit_for_room,
    compute_room_smoke_propagation,
    extract_locomotion_recon_voids,
    partition_building_circuits,
    plan_composite_disaster,
    solve_flood_water_depths,
    verify_recon_voids_on_usd,
)
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.life_traces import apply_life_traces
from sillage.worldgen.modular.building_v2 import build_v2_building


def _sample_l2_building(theme: str = "hospital_clinic", num_floors: int = 2, seed: int = 11001):
    spec, _ = build_v2_building(
        theme=theme,
        num_floors=num_floors,
        seed=seed,
        reverse_infer_from_shell=False,
    )
    lived, _ = apply_life_traces(spec, level="lived_in", seed=seed + 7, density_scale=0.8)
    return lived


def test_m11_operators_registered():
    ops = set(list_disaster_operators())
    for required in ("earthquake_irregular", "fire_smoke", "power_outage", "flood_water"):
        assert required in ops, f"Missing M11 operator {required} in {sorted(ops)}"


def test_m11_earthquake_irregular_rim_and_independent_usd_void_audit(tmp_path: Path):
    base = _sample_l2_building("hospital_clinic", num_floors=2, seed=11101)
    upper_rm = next(r for r in base.structure.rooms if r.floor_index == 1 and r.room_type not in ("corridor", "stairwell"))

    quake_spec, plan = plan_composite_disaster(
        base,
        "earthquake",
        severity=0.82,
        target_room_id=upper_rm.room_id,
        seed=11102,
    )
    # Must spawn irregular jagged rim fragments, exposed rebar, hanging panels & dangling cables
    assert any(p.attributes.get("breach_rim_fragment") for p in quake_spec.props)
    assert any(p.attributes.get("exposed_rebar") for p in quake_spec.props)
    assert any(p.attributes.get("hanging_ceiling_panel") for p in quake_spec.props)
    assert any(p.attributes.get("dangling_cable") for p in quake_spec.props)
    assert any(sc.get("kind") == "irregular_ceiling_fracture" for sc in plan["structural_changes"])

    wdir = tmp_path / "quake_usd"
    manifest = compile_indoor_world(quake_spec, registry=AssetRegistry([]), output_dir=wdir)

    # Extract locomotion 3D recon voids & independently audit against disk USD colliders
    voids = extract_locomotion_recon_voids(quake_spec, manifest)
    assert voids["void_count"] >= 1, "Expected at least 1 slanted-slab recon void pocket"
    first_v = voids["voids"][0]
    assert first_v["entry_width_m"] > 0.0
    assert "min_m" in first_v["internal_headroom_profile_m"]
    assert len(first_v["traversable_postures"]) >= 1

    usd_audit = verify_recon_voids_on_usd(wdir, voids)
    assert usd_audit["passed"], f"Independent USD void audit failed: {usd_audit}"
    assert usd_audit["penetration_count"] == 0
    assert usd_audit["checked_samples"] >= 1


def test_m11_fire_smoke_door_gating_usd_and_dual_channel_degradation(tmp_path: Path):
    base = _sample_l2_building("office_lab", num_floors=2, seed=11201)
    # Pick a non-corridor room with a hinged door to corridor_f0
    door = next(
        o
        for o in base.structure.openings
        if "corridor_f0" in o.connects and "exterior" not in o.connects and o.door_mode == "closed_pushable"
    )
    src_room = door.connects[0] if door.connects[1] == "corridor_f0" else door.connects[1]

    # Door closed (0 deg) vs Door wide open (85 deg) smoke propagation
    smoke_closed = compute_room_smoke_propagation(base, src_room, source_density=0.95, duration_s=50.0, door_angle_overrides={door.opening_id: 0.0})
    smoke_open = compute_room_smoke_propagation(base, src_room, source_density=0.95, duration_s=50.0, door_angle_overrides={door.opening_id: 85.0})
    assert smoke_open.get("corridor_f0", 0.0) > smoke_closed.get("corridor_f0", 0.0) + 0.08

    fire_spec, plan = plan_composite_disaster(base, "fire_smoke", severity=0.80, target_room_id=src_room, seed=11202)
    wdir = tmp_path / "fire_usd"
    compile_indoor_world(fire_spec, registry=AssetRegistry([]), output_dir=wdir)

    # Verify FireAndChar & FireGlow prims exist in compiled 04_disturbance_env.usda
    env_stage = Usd.Stage.Open(str(wdir / "04_disturbance_env.usda"))
    assert env_stage.GetPrimAtPath("/World/Disturbances/FireAndChar").IsValid()
    lights_root = env_stage.GetPrimAtPath("/World/Disturbances/Lights")
    assert any(p.GetName().startswith("FireGlow_") for p in lights_root.GetChildren())

    # Verify dual-channel RGB-D sensor degradation keeps clean ground truth untouched
    clean_rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    clean_depth = np.linspace(1.0, 8.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    clean_rgb_copy = clean_rgb.copy()
    clean_depth_copy = clean_depth.copy()

    deg_rgb, deg_depth, metrics = apply_fire_sensor_degradation(
        clean_rgb, clean_depth, smoke_density=0.85, light_factor=0.30, fire_glow=0.6, seed=7
    )
    assert np.array_equal(clean_rgb, clean_rgb_copy)
    assert np.array_equal(clean_depth, clean_depth_copy)
    assert not np.array_equal(deg_rgb, clean_rgb)
    assert metrics["mean_transmittance"] < 0.75
    assert metrics["depth_dropout_ratio"] > 0.0


def test_m11_power_outage_circuit_isolation_and_elevator_coupling(tmp_path: Path):
    base = _sample_l2_building("hospital_clinic", num_floors=2, seed=11301)
    circuits = partition_building_circuits(base)
    assert len(circuits) >= 4  # 2 floors x (west, east)

    target_cid = "circuit_f0_west"
    target_rooms = set(circuits[target_cid])
    target_room = sorted(target_rooms)[0]
    other_rooms = {r.room_id for r in base.structure.rooms} - target_rooms

    outage_spec, plan = plan_composite_disaster(base, "power_outage", severity=0.85, target_room_id=target_room, seed=11302)
    rooms_by_id = {r.room_id: r for r in outage_spec.structure.rooms}

    # Affected circuit rooms must be dimmed and flagged
    for rid in target_rooms:
        assert float(rooms_by_id[rid].attributes.get("l2_light_factor", 1.0)) <= 0.25
        assert rooms_by_id[rid].attributes.get("power_outage_active") is True

    # ZERO cross-talk to any room on another circuit!
    for rid in other_rooms:
        assert float(rooms_by_id[rid].attributes.get("l2_light_factor", 1.0)) == 1.0
        assert not rooms_by_id[rid].attributes.get("power_outage_active", False)

    # Compile and confirm Emergency light prims exist in 04_disturbance_env.usda
    wdir = tmp_path / "outage_usd"
    compile_indoor_world(outage_spec, registry=AssetRegistry([]), output_dir=wdir)
    env_stage = Usd.Stage.Open(str(wdir / "04_disturbance_env.usda"))
    lights_root = env_stage.GetPrimAtPath("/World/Disturbances/Lights")
    assert any(p.GetName().startswith("Emergency_") for p in lights_root.GetChildren())


def test_m11_flood_water_conservation_floor_isolation_specular_usd_and_buoyancy(tmp_path: Path):
    base = _sample_l2_building("hotel_residence", num_floors=2, seed=11401)
    door = next(
        o
        for o in base.structure.openings
        if "corridor_f0" in o.connects and "exterior" not in o.connects and o.door_mode == "closed_pushable"
    )
    src_room = door.connects[0] if door.connects[1] == "corridor_f0" else door.connects[1]

    # 1. Exact volume conservation & strict floor isolation
    sol_closed = solve_flood_water_depths(base, src_room, total_water_volume_m3=4.5, door_angle_overrides={door.opening_id: 0.0})
    sol_open = solve_flood_water_depths(base, src_room, total_water_volume_m3=4.5, door_angle_overrides={door.opening_id: 85.0})
    assert sol_closed["conservation_error_m3"] < 1e-6
    assert sol_open["conservation_error_m3"] < 1e-6
    assert sol_closed["flooded_floors"] == [0]
    assert sol_open["flooded_floors"] == [0]
    # Open door must let strictly more water spill into corridor_f0 than closed door!
    assert sol_open["room_depths_m"].get("corridor_f0", 0.0) > sol_closed["room_depths_m"].get("corridor_f0", 0.0) + 0.005

    # 2. Full operator + specular water USD + SpatialFieldEngine floor-isolated water/drag query
    flood_spec, plan = plan_composite_disaster(base, "flood", severity=0.85, target_room_id=src_room, seed=11402)
    wdir = tmp_path / "flood_usd"
    compile_indoor_world(flood_spec, registry=AssetRegistry([]), output_dir=wdir)

    env_stage = Usd.Stage.Open(str(wdir / "04_disturbance_env.usda"))
    water_root = env_stage.GetPrimAtPath("/World/Disturbances/WaterSurfaces")
    assert water_root.IsValid() and len(water_root.GetChildren()) >= 2

    # Check strict floor isolation in SpatialFieldEngine.sample_water_and_drag
    sf = SpatialFieldEngine(flood_spec)
    rm0 = next(r for r in flood_spec.structure.rooms if r.room_id == src_room)
    cx = 0.5 * (rm0.bounds_xy[0][0] + rm0.bounds_xy[1][0])
    cy = 0.5 * (rm0.bounds_xy[0][1] + rm0.bounds_xy[1][1])
    q_f0 = sf.sample_water_and_drag((cx, cy, rm0.elevation_z + 0.02), floor_index=0)
    q_f1 = sf.sample_water_and_drag((cx, cy, rm0.elevation_z + 3.40), floor_index=1)
    assert q_f0["flooded"] is True and q_f0["water_depth_m"] > 0.05 and q_f0["drag_coeff"] > 0.3
    assert q_f1["flooded"] is False and q_f1["water_depth_m"] == 0.0 and q_f1["drag_coeff"] == 0.0

    # Check buoyancy vs heavy furniture retention
    fl_cf = plan["custom_fields"]["flood_water"]
    assert fl_cf["heavy_retained_count"] >= 1


def test_m11_composite_disasters_and_continuous_curriculum():
    base = _sample_l2_building("office_lab", num_floors=2, seed=11501)
    f0_room = next(r.room_id for r in base.structure.rooms if r.floor_index == 0 and r.room_type not in ("corridor", "stairwell"))

    # Continuous severity curriculum 0.0 -> 0.3 -> 0.7 -> 1.0 on composite_quake_fire
    smoke_vals = []
    for sev in (0.0, 0.3, 0.7, 1.0):
        sp, pl = plan_composite_disaster(base, "composite_quake_fire", severity=sev, target_room_id=f0_room, seed=11502)
        if sev == 0.0:
            assert len(pl["events"]) == 0
            smoke_vals.append(0.0)
        else:
            assert len(pl["events"]) == 3
            smoke_vals.append(pl["custom_fields"]["fire_smoke_rooms"].get(f0_room, 0.0))
    assert smoke_vals[0] == 0.0
    assert smoke_vals[1] < smoke_vals[2] < smoke_vals[3]

    # Composite quake + flood
    qf_spec, qf_plan = plan_composite_disaster(base, "composite_quake_flood", severity=0.75, target_room_id=f0_room, seed=11503)
    assert len(qf_plan["events"]) == 2
    assert "flood_water" in qf_plan["custom_fields"]
    assert any(p.attributes.get("breach_rim_fragment") for p in qf_spec.props)


def test_m11_sixteen_counterfactual_pairs_and_strict_isolation(tmp_path: Path):
    """Verify >= 15 strict single-variable counterfactual pairs covering all 5 intervention classes + negative controls."""
    base = _sample_l2_building("hospital_clinic", num_floors=2, seed=11601)
    bm = BranchManager(base, tmp_path / "branches", registry=AssetRegistry([]))

    door_f0 = next(
        o
        for o in base.structure.openings
        if "corridor_f0" in o.connects and "exterior" not in o.connects and o.door_mode == "closed_pushable"
    )
    src_f0 = door_f0.connects[0] if door_f0.connects[1] == "corridor_f0" else door_f0.connects[1]
    f1_east_rooms = partition_building_circuits(base)["circuit_f1_east"]
    f1_iso_room = next(
        r
        for r in f1_east_rooms
        if not r.startswith("corridor")
        and not r.startswith("stair")
        and any(p.room_id == r and not p.parent_prop_id and p.pose_xyz_yaw for p in base.props)
    )
    f1_iso_prop = next(p for p in base.props if p.room_id == f1_iso_room and not p.parent_prop_id and p.pose_xyz_yaw)
    f0_prop = next(p for p in base.props if p.room_id == src_f0 and not p.parent_prop_id and p.pose_xyz_yaw)

    # Fork canonical branches (18 branches -> 16 verified single-variable pairs!)
    _, b_norm_a = bm.fork_branch("b_norm_a", disaster="normal", severity=0.0, seed=11601)
    _, b_norm_b = bm.fork_branch("b_norm_b", disaster="normal", severity=0.0, seed=11601)
    _, b_fire_a = bm.fork_branch("b_fire_a", disaster="fire_smoke", severity=0.8, target_room_id=src_f0, seed=11601)
    _, b_fire_b = bm.fork_branch("b_fire_b", disaster="fire_smoke", severity=0.8, target_room_id=src_f0, seed=11601)

    # 1) door_angle pairs (closed 0° vs open 85°, bounded 12s fire diffusion so closed F1 interior rooms stay negative controls)
    _, b_fire_door_closed = bm.fork_branch(
        "b_fire_door_closed", disaster="fire_smoke", severity=0.8, target_room_id=src_f0, seed=11601,
        interventions=[
            InterventionSpec(kind="door_angle", target_id=door_f0.opening_id, params={"initial_angle_deg": 0.0, "door_mode": "closed_pushable"}),
            InterventionSpec(kind="trigger_time", params={"trigger_time_s": 78.0, "horizon_s": 90.0}),
        ],
    )
    _, b_fire_door_open = bm.fork_branch(
        "b_fire_door_open", disaster="fire_smoke", severity=0.8, target_room_id=src_f0, seed=11601,
        interventions=[
            InterventionSpec(kind="door_angle", target_id=door_f0.opening_id, params={"initial_angle_deg": 85.0, "door_mode": "open"}),
            InterventionSpec(kind="trigger_time", params={"trigger_time_s": 78.0, "horizon_s": 90.0}),
        ],
    )
    _, b_flood_door_closed = bm.fork_branch(
        "b_flood_door_closed", disaster="flood", severity=0.85, target_room_id=src_f0, seed=11601,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_f0.opening_id, params={"initial_angle_deg": 0.0, "door_mode": "closed_pushable"})],
    )
    _, b_flood_door_open = bm.fork_branch(
        "b_flood_door_open", disaster="flood", severity=0.85, target_room_id=src_f0, seed=11601,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_f0.opening_id, params={"initial_angle_deg": 85.0, "door_mode": "open"})],
    )
    _, b_norm_door_open = bm.fork_branch(
        "b_norm_door_open", disaster="normal", severity=0.0, seed=11601,
        interventions=[InterventionSpec(kind="door_angle", target_id=door_f0.opening_id, params={"initial_angle_deg": 75.0, "door_mode": "open"})],
    )

    # 2) power_elevator_outage pairs (including toggling outage inside fire_outage while holding fire fixed)
    _, b_outage_f0w = bm.fork_branch(
        "b_outage_f0w", disaster="normal", severity=0.0, seed=11601,
        interventions=[InterventionSpec(kind="power_elevator_outage", room_id=src_f0, params={"outage_enabled": True})],
    )
    _, b_outage_f1e = bm.fork_branch(
        "b_outage_f1e", disaster="normal", severity=0.0, seed=11601,
        interventions=[InterventionSpec(kind="power_elevator_outage", room_id=f1_iso_room, params={"outage_enabled": True})],
    )
    _, b_fire_outage_off = bm.fork_branch(
        "b_fire_outage_off", disaster="fire_outage", severity=0.8, target_room_id=src_f0, seed=11601,
        interventions=[InterventionSpec(kind="power_elevator_outage", room_id=src_f0, params={"outage_enabled": False})],
    )
    _, b_fire_outage_on = bm.fork_branch(
        "b_fire_outage_on", disaster="fire_outage", severity=0.8, target_room_id=src_f0, seed=11601,
        interventions=[InterventionSpec(kind="power_elevator_outage", room_id=src_f0, params={"outage_enabled": True})],
    )

    # 3) l2_prop_move pairs (including isolated-room negative controls!)
    _, b_iso_move = bm.fork_branch(
        "b_iso_move", disaster="normal", severity=0.0, seed=11601,
        interventions=[InterventionSpec(kind="l2_prop_move", target_id=f1_iso_prop.prop_id, params={"dx": 0.18, "dy": -0.10})],
    )
    _, b_iso_insert = bm.fork_branch(
        "b_iso_insert", disaster="normal", severity=0.0, seed=11601,
        interventions=[InterventionSpec(kind="l2_prop_move", room_id=f1_iso_room, target_id="cf_blocker_f1", params={"insert_new": True, "category": "cardboard_box"})],
    )
    _, b_f0_move = bm.fork_branch(
        "b_f0_move", disaster="normal", severity=0.0, seed=11601,
        interventions=[InterventionSpec(kind="l2_prop_move", target_id=f0_prop.prop_id, params={"dx": 0.22, "dy": 0.08})],
    )

    # 4) disaster_kind_severity pairs (all hold door_f0 closed at 0° -> strict single-variable comparisons)
    _, b_quake_low = bm.fork_branch(
        "b_quake_low", disaster="normal", severity=0.0, seed=11601,
        interventions=[InterventionSpec(kind="disaster_kind_severity", room_id=src_f0, params={"preset_or_ops": "earthquake", "severity": 0.25})],
    )
    _, b_quake_high = bm.fork_branch(
        "b_quake_high", disaster="normal", severity=0.0, seed=11601,
        interventions=[InterventionSpec(kind="disaster_kind_severity", room_id=src_f0, params={"preset_or_ops": "earthquake", "severity": 0.85})],
    )

    # 5) trigger_time pairs (same open door; t=86s vs t=76s -> 4s vs 14s diffusion, keeping closed F1 rooms untouched)
    _, b_fire_early = bm.fork_branch(
        "b_fire_early", disaster="fire_smoke", severity=0.8, target_room_id=src_f0, seed=11601,
        interventions=[
            InterventionSpec(kind="door_angle", target_id=door_f0.opening_id, params={"initial_angle_deg": 80.0, "door_mode": "open"}),
            InterventionSpec(kind="trigger_time", params={"trigger_time_s": 76.0, "horizon_s": 90.0}),
        ],
    )
    _, b_fire_late = bm.fork_branch(
        "b_fire_late", disaster="fire_smoke", severity=0.8, target_room_id=src_f0, seed=11601,
        interventions=[
            InterventionSpec(kind="door_angle", target_id=door_f0.opening_id, params={"initial_angle_deg": 80.0, "door_mode": "open"}),
            InterventionSpec(kind="trigger_time", params={"trigger_time_s": 86.0, "horizon_s": 90.0}),
        ],
    )

    f0_rooms_set = {r.room_id for r in base.structure.rooms if r.floor_index == 0}
    f1_circ_set = {
        r.room_id
        for r in base.structure.rooms
        if r.floor_index == 1 and r.room_type in ("corridor", "concourse", "stairwell")
    }
    f1_interior_set = {
        r.room_id for r in base.structure.rooms if r.floor_index == 1 and r.room_id not in f1_circ_set
    }
    src_rm_obj = next(r for r in base.structure.rooms if r.room_id == src_f0)
    (sx0, sy0), (sx1, sy1) = src_rm_obj.bounds_xy
    f1_above_src_set = {
        r.room_id
        for r in base.structure.rooms
        if r.floor_index == 1
        and min(r.bounds_xy[1][0], sx1) - max(r.bounds_xy[0][0], sx0) > 0.5
        and min(r.bounds_xy[1][1], sy1) - max(r.bounds_xy[0][1], sy0) > 0.5
    }

    pairs_passed = 0

    # Pair 1 & 2: No-op repeat negative controls (MUST be 0 diff & pass strict empty-expectation isolation!)
    for a, b in ((b_norm_a, b_norm_b), (b_fire_a, b_fire_b)):
        iso_noop = verify_counterfactual_isolation(a.branch_dir, b.branch_dir, expected_affected_rooms=set())
        d = iso_noop["diff"]
        assert d["changed_object_count"] == 0
        assert d["field_deltas_by_room"] == {}
        assert d["door_deltas"] == []
        assert d["elevator_deltas"] == []
        assert iso_noop["isolation_passed"] and iso_noop["has_negative_control_rooms"]
        pairs_passed += 1

    # Pair 3 & 4: Isolated-room negative controls (strictly ONLY f1_iso_room changes; all other rooms/elevators 0 diff!)
    for b_iso in (b_iso_move, b_iso_insert):
        iso = verify_counterfactual_isolation(b_norm_a.branch_dir, b_iso.branch_dir, expected_affected_rooms={f1_iso_room})
        assert iso["isolation_passed"] and iso["has_negative_control_rooms"], f"Isolation leaked: {iso}"
        assert iso["unaffected_rooms_count"] >= 10
        assert iso["unaffected_rooms_discrete_diff_count"] == 0
        pairs_passed += 1

    # Pair 5: door_angle on fire_smoke -> open door spreads strictly MORE smoke to corridor_f0 while closed F1 rooms stay 0-diff
    iso_fd = verify_counterfactual_isolation(
        b_fire_door_closed.branch_dir,
        b_fire_door_open.branch_dir,
        expected_affected_rooms=f0_rooms_set | f1_circ_set,
        expected_affected_doors={door_f0.opening_id},
    )
    d_fd = iso_fd["diff"]
    assert iso_fd["isolation_passed"] and iso_fd["has_negative_control_rooms"], f"Fire door leaked: {iso_fd}"
    assert f1_interior_set.issubset(set(d_fd["unaffected_rooms"]))
    assert d_fd["field_deltas_by_room"]["corridor_f0"]["smoke_density"]["delta"] > 0.15
    assert d_fd["elevator_deltas"] == []
    assert any("door_angle" in e["cause"] for e in d_fd["causal_attribution_edges"] if e["effect_type"] == "field:smoke_density")
    pairs_passed += 1

    # Pair 6: door_angle on flood_water -> open door spills strictly MORE water to corridor_f0 (F1 remains 0!)
    iso_wd = verify_counterfactual_isolation(
        b_flood_door_closed.branch_dir,
        b_flood_door_open.branch_dir,
        expected_affected_rooms=f0_rooms_set,
        expected_affected_doors={door_f0.opening_id},
    )
    d_wd = iso_wd["diff"]
    assert d_wd["field_deltas_by_room"]["corridor_f0"]["water_depth_m"]["delta"] > 0.005
    assert f1_iso_room in d_wd["unaffected_rooms"]
    assert iso_wd["isolation_passed"] and iso_wd["has_negative_control_rooms"]
    pairs_passed += 1

    # Pair 7: door_angle on normal -> ONLY door opening & its 2 connected rooms touched
    iso_door = verify_counterfactual_isolation(
        b_norm_a.branch_dir,
        b_norm_door_open.branch_dir,
        expected_affected_rooms=set(door_f0.connects),
        expected_affected_doors={door_f0.opening_id},
    )
    assert iso_door["isolation_passed"] and iso_door["has_negative_control_rooms"]
    assert len(iso_door["diff"]["door_deltas"]) == 1
    assert iso_door["diff"]["field_deltas_by_room"] == {}
    pairs_passed += 1

    # Pair 8 & 9: power_elevator_outage on F0 west vs normal & F1 east vs normal (zero cross-circuit/elevator leak!)
    _, f0w_rooms = circuit_for_room(base, src_f0)
    f0w_elevs = {
        ev.elevator_id for ev in getattr(base.structure, "elevators", ()) if set(ev.room_ids_by_floor.values()) & set(f0w_rooms)
    }
    iso_p0 = verify_counterfactual_isolation(
        b_norm_a.branch_dir,
        b_outage_f0w.branch_dir,
        expected_affected_rooms=set(f0w_rooms),
        expected_affected_elevators=f0w_elevs,
    )
    assert iso_p0["isolation_passed"] and iso_p0["has_negative_control_rooms"], f"F0 west outage leaked: {iso_p0}"
    assert iso_p0["diff"]["field_deltas_by_room"][src_f0]["light_factor"]["delta"] < -0.5
    pairs_passed += 1

    _, f1e_rooms = circuit_for_room(base, f1_iso_room)
    f1e_elevs = {
        ev.elevator_id for ev in getattr(base.structure, "elevators", ()) if set(ev.room_ids_by_floor.values()) & set(f1e_rooms)
    }
    iso_p1 = verify_counterfactual_isolation(
        b_norm_a.branch_dir,
        b_outage_f1e.branch_dir,
        expected_affected_rooms=set(f1e_rooms),
        expected_affected_elevators=f1e_elevs,
    )
    assert iso_p1["isolation_passed"] and iso_p1["has_negative_control_rooms"], f"F1 east outage leaked: {iso_p1}"
    assert src_f0 in iso_p1["diff"]["unaffected_rooms"]
    pairs_passed += 1

    # Pair 10: l2_prop_move on F0 room isolated strictly to src_f0
    iso_m0 = verify_counterfactual_isolation(b_norm_a.branch_dir, b_f0_move.branch_dir, expected_affected_rooms={src_f0})
    assert iso_m0["isolation_passed"] and iso_m0["has_negative_control_rooms"]
    pairs_passed += 1

    # Pair 11: l2_prop_move F0 vs F1 -> disjoint affected rooms, 0 shared leak
    iso_m01 = verify_counterfactual_isolation(
        b_f0_move.branch_dir,
        b_iso_move.branch_dir,
        expected_affected_rooms={src_f0, f1_iso_room},
    )
    assert set(iso_m01["affected_rooms"]) == {src_f0, f1_iso_room}
    assert iso_m01["isolation_passed"] and iso_m01["has_negative_control_rooms"]
    pairs_passed += 1

    # Pair 12: disaster_kind_severity (normal vs earthquake severity=0.25) strictly isolated to F0 + vertical column over src_f0
    quake_scope = f0_rooms_set | f1_above_src_set
    iso_nq = verify_counterfactual_isolation(
        b_norm_a.branch_dir,
        b_quake_low.branch_dir,
        expected_affected_rooms=quake_scope,
    )
    d_nq = iso_nq["diff"]
    assert iso_nq["isolation_passed"] and iso_nq["has_negative_control_rooms"], f"Quake low leaked: {iso_nq}"
    assert f1_iso_room in d_nq["unaffected_rooms"]
    assert d_nq["changed_object_count"] >= 5 and len(d_nq["causal_attribution_edges"]) >= 1
    pairs_passed += 1

    # Pair 13: disaster_kind_severity (earthquake severity 0.25 vs 0.90) strictly isolated to earthquake zone
    iso_qlh = verify_counterfactual_isolation(
        b_quake_low.branch_dir,
        b_quake_high.branch_dir,
        expected_affected_rooms=quake_scope,
    )
    d_qlh = iso_qlh["diff"]
    assert iso_qlh["isolation_passed"] and iso_qlh["has_negative_control_rooms"], f"Quake severity delta leaked: {iso_qlh}"
    assert f1_iso_room in d_qlh["unaffected_rooms"]
    assert d_qlh["changed_object_count"] >= 1
    pairs_passed += 1

    # Pair 14: disaster_kind_severity (strict single-variable disaster-kind switch: earthquake 0.85 vs flood 0.85, BOTH closed door at 0°)
    assert b_quake_high.severity == b_flood_door_closed.severity == 0.85
    iso_qf = verify_counterfactual_isolation(
        b_quake_high.branch_dir,
        b_flood_door_closed.branch_dir,
        expected_affected_rooms=quake_scope,
    )
    d_qf = iso_qf["diff"]
    assert iso_qf["isolation_passed"] and iso_qf["has_negative_control_rooms"], f"Quake vs flood leaked: {iso_qf}"
    assert f1_iso_room in d_qf["unaffected_rooms"]
    assert d_qf["door_deltas"] == []  # Single-variable guarantee: door state & severity held identical!
    assert d_qf["field_deltas_by_room"][src_f0]["water_depth_m"]["delta"] > 0.05
    pairs_passed += 1

    # Pair 15: trigger_time (late t=86s vs early t=76s, identical open door -> longer diffusion yields MORE corridor smoke; closed F1 untouched)
    iso_tt = verify_counterfactual_isolation(
        b_fire_late.branch_dir,
        b_fire_early.branch_dir,
        expected_affected_rooms=f0_rooms_set | f1_circ_set,
    )
    d_tt = iso_tt["diff"]
    assert iso_tt["isolation_passed"] and iso_tt["has_negative_control_rooms"], f"Trigger time leaked: {iso_tt}"
    assert f1_interior_set.issubset(set(d_tt["unaffected_rooms"]))
    assert d_tt["field_deltas_by_room"]["corridor_f0"]["smoke_density"]["delta"] > 0.05
    assert d_tt["door_deltas"] == [] and d_tt["elevator_deltas"] == []
    pairs_passed += 1

    # Pair 16: power_elevator_outage toggle inside fire_outage (outage_enabled=False vs True -> smoke 0-diff, strict circuit isolation!)
    iso_p_fire = verify_counterfactual_isolation(
        b_fire_outage_off.branch_dir,
        b_fire_outage_on.branch_dir,
        expected_affected_rooms=set(f0w_rooms),
        expected_affected_elevators=f0w_elevs,
    )
    d_pf = iso_p_fire["diff"]
    assert iso_p_fire["isolation_passed"] and iso_p_fire["has_negative_control_rooms"], f"Fire+outage toggle leaked: {iso_p_fire}"
    assert d_pf["field_deltas_by_room"][src_f0]["power_outage"] == {"a": False, "b": True}
    assert d_pf["field_deltas_by_room"][src_f0]["light_factor"]["delta"] < -0.25
    assert all("smoke_density" not in deltas for deltas in d_pf["field_deltas_by_room"].values())
    pairs_passed += 1

    assert pairs_passed == 16

    # Separate API parity check (not counted among the 16 strict counterfactual isolation pairs)
    q_a = OfflineWorldQuery(b_norm_a.branch_dir)
    d_method = q_a.diff_branches(b_outage_f0w.branch_dir)
    assert d_method["field_deltas_by_room"][src_f0]["power_outage"] == {"a": False, "b": True}
