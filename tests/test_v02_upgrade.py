"""Comprehensive Tier 0 / Tier 1 verification suite for Sillage v0.2 (Workstreams W1-W5)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from sillage.assets.registry import AssetRegistry
from sillage.cli import main as cli_main
from sillage.runtime.actors.evacuation import EvacuationEngine
from sillage.runtime.actors.living_entropy import apply_living_entropy
from sillage.runtime.disturbances.acoustics import AcousticPropagationEngine
from sillage.runtime.disturbances.fire_thermal import FireThermalEngine
from sillage.runtime.disturbances.flood_hydro import FloodHydroEngine
from sillage.worldgen.damage.causal_planner import DisasterEventSpec, plan_causal_disaster
from sillage.worldgen.damage.fracture_mesh import generate_voronoi_slab_chunks
from sillage.worldgen.damage.hazard_dag import (
    CascadingHazardDAG,
    HazardNodeSpec,
    apply_hazard_dag_to_spec,
    default_cascading_dag,
)
from sillage.worldgen.modular.building_v2 import build_v2_building
from sillage.worldgen.modular.program_planner import ALL_BUILDING_THEMES
from sillage.worldgen.modular.skyscraper import build_skyscraper

HAS_PXR = importlib.util.find_spec("pxr") is not None


def test_w1_four_tier_dressing_and_glass_partitions_all_6_themes() -> None:
    for idx, theme in enumerate(ALL_BUILDING_THEMES):
        spec_std, meta_std = build_v2_building(theme=theme, seed=9100 + idx, dressing="standard")
        spec_rich, meta_rich = build_v2_building(theme=theme, seed=9100 + idx, dressing="rich", time_of_day="golden_hour")
        ds = meta_rich["dressing_summary"]
        assert len(spec_rich.props) >= len(spec_std.props) * 2.0, f"{theme} rich dressing too sparse"
        assert ds["avg_props_per_functional_room"] >= 13.5
        assert ds["glass_partitions_added"] >= 2
        assert ds["totals"]["tier2"] >= 8  # rugs, curtains, plants, pillows
        assert ds["totals"]["tier3"] >= 8  # wall art, signs, fire cabinets
        assert ds["totals"]["tier4"] >= 10  # keyboards, mice, trashcans, clutter
        assert "time_of_day:golden_hour" in spec_rich.meta.tags


def test_w1_fast_forward_living_entropy_ledger() -> None:
    l1, _ = build_v2_building(theme="office_lab", seed=9110, dressing="rich")
    l2, ledger = apply_living_entropy(l1, time_of_day="afternoon_cluttered", aging_days=10, entropy_level=0.75, seed=9110)
    assert ledger["doors_changed_count"] >= 1
    assert ledger["props_moved_count"] >= 1
    assert ledger["props_added_count"] >= 1
    assert ledger["spills_added_count"] >= 1
    assert len(l2.props) == len(l1.props) + ledger["props_added_count"]
    assert "lifecycle:L2_entropy" in l2.meta.tags


def test_w3_voronoi_fracture_chunks_and_causal_rebar() -> None:
    chunks = generate_voronoi_slab_chunks(((1.0, 1.0), (3.4, 3.0)), num_chunks=10, seed=42)
    assert len(chunks) >= 6
    for ch in chunks:
        assert len(ch["local_poly_xy"]) >= 3
        assert ch["volume_m3"] > 0
        assert ch["mass_kg"] >= 1.8

    l1, _ = build_v2_building(theme="hospital_clinic", seed=9120, dressing="rich")
    upper = next(r for r in l1.structure.rooms if r.floor_index == 1 and r.room_type not in ("corridor", "stairwell"))
    l3, rep = plan_causal_disaster(
        l1,
        [DisasterEventSpec(event_id="eq_v", kind="floor_slab_breach", target_room_id=upper.room_id, fracture_style="voronoi", seed=9120)],
    )
    vor_props = [p for p in l3.props if p.attributes.get("voronoi_poly_xy")]
    rebar_props = [p for p in l3.props if p.attributes.get("material_hint") == "rusty_rebar"]
    glass_props = [p for p in l3.props if p.category == "glass_shard"]
    assert len(vor_props) >= 6
    assert len(rebar_props) >= 3
    assert len(glass_props) >= 4
    assert any(c.get("fracture_style") == "voronoi" for r in l3.structure.rooms for c in r.attributes.get("floor_cutouts", []))
    assert rep["structural_changes"]


def test_w4_cascading_dag_fire_door_isolation_sprinkler_and_thermal_ir() -> None:
    l1, _ = build_v2_building(theme="hospital_clinic", seed=9130, dressing="standard")
    # Cycle rejection check
    cyc = CascadingHazardDAG(
        dag_id="bad",
        nodes=[
            HazardNodeSpec(node_id="a", kind="fire", target_room_id=l1.structure.rooms[0].room_id, parent_node_id="b"),
            HazardNodeSpec(node_id="b", kind="flood", target_room_id=l1.structure.rooms[0].room_id, parent_node_id="a"),
        ],
    )
    with pytest.raises(ValueError, match="Cycle"):
        cyc.resolve_schedule()

    dag = default_cascading_dag(l1, hazards=("earthquake", "fire", "flood"), seed=9130)
    l3, dag_meta = apply_hazard_dag_to_spec(l1, dag)
    assert dag_meta["scheduled_nodes"] >= 4
    assert any(z.vdb_asset == "openvdb/fire.vdb" for z in l3.disturbances.smoke_dust)

    # Door-gated thermal spread test (0 deg closed vs 75 deg open!)
    fire_rm = next(n["target_room_id"] for n in dag_meta["schedule"] if n["kind"] == "fire")
    corridor_ids = {r.room_id for r in l3.structure.rooms if r.room_type == "corridor"}
    door_op = next(
        op for op in l3.structure.openings
        if fire_rm in op.connects and (set(op.connects) & corridor_ids)
    )
    corr_f0 = next(c for c in door_op.connects if c != fire_rm)

    eng_closed = FireThermalEngine(l3)
    eng_open = FireThermalEngine(l3)
    for t in range(1, 55):
        eng_closed.step(float(t), door_angles_deg={door_op.opening_id: 0.0}, dt=1.0)
        eng_open.step(float(t), door_angles_deg={door_op.opening_id: 75.0}, dt=1.0)

    assert eng_open.states[corr_f0].temp_upper_c > eng_closed.states[corr_f0].temp_upper_c + 5.0
    assert eng_open.states[corr_f0].smoke_density > eng_closed.states[corr_f0].smoke_density + 0.05
    assert eng_open.states[fire_rm].sprinkler_active is True
    assert eng_open.states[fire_rm].soot_exposure > 0.10

    # Thermal IR penetrates smoke and resolves human body heat (36.8 C vs 22 C ambient)
    temp_map, rgb = eng_open.render_thermal_ir_frame(
        eye_xyz=(1.5, 6.8, 1.5),
        look_xyz=(10.0, 6.8, 1.4),
        actor_positions=[(5.5, 6.8, 0.0)],
    )
    assert rgb.shape == (180, 320, 3)
    assert float(temp_map.max()) >= 36.5


def test_w4_flood_volume_conservation_cross_floor_drainage_and_buoyancy() -> None:
    l1, _ = build_v2_building(theme="office_lab", seed=9140, dressing="standard")
    upper = next(r for r in l1.structure.rooms if r.floor_index == 1 and r.room_type not in ("corridor", "stairwell"))
    l3, _ = plan_causal_disaster(
        l1,
        [DisasterEventSpec(event_id="eq_fl", kind="floor_slab_breach", target_room_id=upper.room_id, seed=9140)],
    )
    flood = FloodHydroEngine(l3)
    flood.add_water_source(upper.room_id, inflow_m3_per_s=0.6, start_time_s=0.0, max_depth_m=0.55)
    for t in range(1, 35):
        flood.step(float(t), dt=1.0)

    # Volume strictly conserved against total injected water
    assert abs(flood.total_water_volume_m3() - flood.total_injected_m3) < 1e-2
    # Water drained down from breached 2F room into 1F directly below!
    f0_total_depth = sum(st.depth_m for st in flood.states.values() if st.floor_index == 0)
    assert f0_total_depth > 0.05

    # Buoyancy: lightweight chair floats (`F_b > mg`), heavy 80 kg safe sinks!
    flooded_rm = max(flood.states.values(), key=lambda s: s.depth_m).room_id
    light = flood.compute_buoyancy_and_drag(
        room_id=flooded_rm, prop_mass_kg=3.0, prop_size_xyz=(0.55, 0.55, 0.45), prop_bottom_z=flood.states[flooded_rm].elevation_z
    )
    heavy = flood.compute_buoyancy_and_drag(
        room_id=flooded_rm, prop_mass_kg=95.0, prop_size_xyz=(0.55, 0.55, 0.45), prop_bottom_z=flood.states[flooded_rm].elevation_z
    )
    assert light["floating"] is True
    assert heavy["floating"] is False


def test_w5_evacuation_rerouting_and_door_gated_3d_acoustics() -> None:
    l1, _ = build_v2_building(theme="hospital_clinic", seed=9150, dressing="standard")
    upper = next(r for r in l1.structure.rooms if r.floor_index == 1 and r.room_type not in ("corridor", "stairwell"))
    evac = EvacuationEngine(l1)
    evac.register_occupant("staff_ok", "corridor_f0", role="nurse")
    evac.register_occupant("patient_trapped", upper.room_id, role="patient")
    # Blocking all stairwells traps upper-floor occupant while ground-floor occupant evacuates cleanly!
    all_stairs = {r.room_id for r in l1.structure.rooms if r.room_type == "stairwell"}
    res = evac.trigger_and_step(blocked_rooms=all_stairs)
    assert res["evacuees"]["staff_ok"]["status"] in ("evacuating", "evacuated")
    assert res["evacuees"]["patient_trapped"]["status"] == "sheltering_trapped"
    assert res["evacuees"]["patient_trapped"]["distress_active"] is True

    # Door-gated 3D acoustics: open door (75 deg) >= 10 dB louder than closed door (0 deg)
    corridor_f0_ids = {r.room_id for r in l1.structure.rooms if r.floor_index == 0 and r.room_type == "corridor"}
    door_op = next(
        op for op in l1.structure.openings
        if (set(op.connects) & corridor_f0_ids) and not (set(op.connects) <= corridor_f0_ids) and "exterior" not in op.connects
    )
    f0_room_id = next(c for c in door_op.connects if c not in corridor_f0_ids)
    f0_room = next(r for r in l1.structure.rooms if r.room_id == f0_room_id)
    corr_room = next(r for r in l1.structure.rooms if r.room_id in corridor_f0_ids and r.room_id in door_op.connects)
    (rx0, ry0), (rx1, ry1) = f0_room.bounds_xy
    (cx0, cy0), (cx1, cy1) = corr_room.bounds_xy
    ac = AcousticPropagationEngine(l1)
    ac.add_emitter("help", kind="survivor_call", room_id=f0_room.room_id, pos_xyz=(0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1), 1.0), spl_1m_db=82.0)
    listener = (float(door_op.center_xy[0]), 0.5 * (cy0 + cy1), 1.2)
    q_closed = ac.query_sound_field(listener, door_angles_deg={door_op.opening_id: 0.0})
    q_open = ac.query_sound_field(listener, door_angles_deg={door_op.opening_id: 75.0})
    assert q_open["sources"][0]["spl_db"] >= q_closed["sources"][0]["spl_db"] + 10.0


def test_w2_20story_skyscraper_and_usd_streaming(tmp_path: Path) -> None:
    spec, meta = build_skyscraper(num_floors=20, seed=9160, dressing="rich")
    assert spec.meta.num_floors == 20
    assert spec.meta.streaming_enabled is True
    assert meta["total_height_m"] > 65.0
    assert len(meta["elevator_banks"]) == 2
    assert meta["stairwell_cores"] == 2
    assert meta["rooms_count"] >= 130
    assert meta["props_count"] >= 1000

    # Verify Tier 0 CLI skyscraper + cascading hazards workflow
    cli_dir = tmp_path / "cli_sky"
    assert cli_main(["build", "--theme", "skyscraper_mixed", "--floors", "10", "--spec-only", "--out", str(cli_dir)]) == 0
    assert (cli_dir / "source_spec.yaml").is_file()

    if HAS_PXR:
        from pxr import Usd
        from sillage.worldgen.compiler.streaming import ActiveFloorStreamer, compile_streaming_tower

        # Compile an 8-floor streaming tower fast in unit tests to verify per-floor OpenUSD Payload Load/Unload
        spec8, _ = build_skyscraper(num_floors=8, seed=9161, dressing="standard")
        out_usd = tmp_path / "stream_8f"
        idx = compile_streaming_tower(spec8, AssetRegistry([]), out_usd)
        assert idx["num_floors"] == 8
        assert Path(idx["world_usd"]).is_file()
        assert Path(idx["proxy_usd"]).is_file()

        stage = Usd.Stage.Open(idx["world_usd"], Usd.Stage.LoadNone)
        streamer = ActiveFloorStreamer(stage, num_floors=8, half_window=1)
        r0 = streamer.update_focus_floor(0)
        assert r0["resident"] == [0, 1]
        r4 = streamer.update_focus_floor(4)
        assert r4["resident"] == [3, 4, 5]
        assert set(r4["unloaded"]) == {0, 1}
        r7 = streamer.update_focus_floor(7)
        assert r7["resident"] == [6, 7]
        assert len(streamer.loaded_floors()) <= 3


def test_r4_03_04_streaming_tower_overwrite_manifest_stairs_and_elevators(tmp_path: Path) -> None:
    from sillage.queries.offline import OfflineWorldQuery
    from sillage.worldgen.compiler.streaming import _slice_spec_for_floor

    # 20-floor skyscraper slice preservation: ALL 38 stairs & 2 elevator banks preserved!
    spec20, _ = build_skyscraper(num_floors=20, seed=9200, dressing="rich")
    sliced_transitions = sum(
        len(_slice_spec_for_floor(spec20, f).structure.elevation_transitions) for f in range(20)
    )
    sliced_elevators = {
        e.elevator_id for f in range(20) for e in _slice_spec_for_floor(spec20, f).structure.elevators
    }
    assert sliced_transitions == len(spec20.structure.elevation_transitions) == 38
    assert len(sliced_elevators) == len(spec20.structure.elevators) == 2

    if not HAS_PXR:
        return

    from pxr import Usd, UsdPhysics
    from sillage.runtime.elevators.controller import ElevatorController
    from sillage.runtime.world_env import WorldEnv
    from sillage.worldgen.compiler.streaming import ActiveFloorStreamer

    # Empty dir streaming build -> source_spec.yaml, world_spec.yaml, world_manifest.json, OfflineWorldQuery & WorldEnv work!
    s_dir = tmp_path / "stream_empty"
    assert cli_main(["build", "--theme", "skyscraper_mixed", "--floors", "6", "--streaming", "--procedural-only", "--out", str(s_dir)]) == 0
    assert (s_dir / "source_spec.yaml").is_file()
    assert (s_dir / "world_spec.yaml").is_file()
    assert (s_dir / "world_manifest.json").is_file()
    q_s = OfflineWorldQuery(s_dir)
    assert q_s.spec.meta.world_id.startswith("sillage_skyscraper_6f")
    env_s = WorldEnv(s_dir)
    env_s.load(stage_only=True)
    env_s.reset()
    env_s.step()
    assert len(env_s.query_door_and_elevator_states()["elevators"]) == 2
    env_s.close()

    # Cross-floor collidable stairs & always-resident elevator cars across ActiveFloorStreamer window switches
    stage_s = Usd.Stage.Open(str(s_dir / "world.usda"), Usd.Stage.LoadNone)
    streamer = ActiveFloorStreamer(stage_s, num_floors=6, half_window=1)
    ec = ElevatorController(q_s.spec)
    for focus in (0, 3, 5):
        streamer.update_focus_floor(focus)
        elev_cars = [p for p in stage_s.Traverse() if "/Architecture/Elevator_" in str(p.GetPath()) and p.GetName() == "Car"]
        stair_colliders = [p for p in stage_s.Traverse() if "/Architecture/Transition_" in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI)]
        ec.step(stage_s, float(focus) * 2.0 + 1.0)
        assert len(elev_cars) == 2
        assert len(stair_colliders) >= 20

    # Both-direction overwrites: hospital spec-only -> streaming skyscraper -> regular hospital (zero stale files!)
    o_dir = tmp_path / "overwrite_both"
    assert cli_main(["build", "--theme", "hospital_clinic", "--spec-only", "--out", str(o_dir)]) == 0
    assert cli_main(["build", "--theme", "skyscraper_mixed", "--floors", "6", "--streaming", "--procedural-only", "--overwrite", "--out", str(o_dir)]) == 0
    assert OfflineWorldQuery(o_dir).spec.meta.world_id.startswith("sillage_skyscraper_6f")
    assert cli_main(["build", "--theme", "hospital_clinic", "--procedural-only", "--overwrite", "--out", str(o_dir)]) == 0
    assert "hospital" in OfflineWorldQuery(o_dir).spec.meta.world_id
    for stale in ("floors", "00_tower_shell_proxy.usd", "00_tower_vertical_cores.usd", "tower_streaming_index.json"):
        assert not (o_dir / stale).exists(), f"Stale streaming artifact remained after overwrite: {stale}"


def test_r4_05_hazard_dag_worldenv_timeline_and_reset(tmp_path: Path) -> None:
    from sillage.queries.offline import _room_field_summary
    from sillage.runtime.disturbances.flood_hydro import _room_interior_xy
    from sillage.worldgen.indoor_compiler import compile_indoor_world

    sp_off, _ = build_v2_building(theme="office_lab", seed=9140, dressing="standard")
    dag = default_cascading_dag(sp_off, hazards=("earthquake", "fire", "flood"), seed=9140)
    sp_dag, dag_meta = apply_hazard_dag_to_spec(sp_off, dag)
    fire_rid = next(n["target_room_id"] for n in dag_meta["schedule"] if n["kind"] == "fire")
    flood_rid = next(n["target_room_id"] for n in dag_meta["schedule"] if n["kind"] == "flood")
    flood_rm = next(r for r in sp_dag.structure.rooms if r.room_id == flood_rid)
    fx, fy = _room_interior_xy(flood_rm)

    # Pre-ignition offline summary MUST report 0.0 smoke & 0.0 water depth
    off_sum = _room_field_summary(sp_dag)
    assert off_sum[fire_rid]["smoke_density"] == 0.0
    assert off_sum[flood_rid]["water_depth_m"] == 0.0

    if not HAS_PXR:
        return

    from sillage.runtime.world_env import WorldEnv

    wdir = tmp_path / "dag_env"
    compile_indoor_world(sp_dag, AssetRegistry([]), wdir)
    env = WorldEnv(wdir, hz=10.0)
    env.load(stage_only=True)
    env.reset()
    fire_ref = FireThermalEngine(sp_dag)
    flood_ref = FloodHydroEngine(sp_dag)

    def _assert_synced(expect_active_flood: bool, expect_active_fire: bool) -> None:
        vdb_dens = [z.density for z in env.engine.smoke.zones if z.zone_id.startswith("vdb_")]
        env_smoke = env.engine.spatial_fields.room_smoke_density[fire_rid]
        ref_smoke = fire_ref.states[fire_rid].smoke_density
        env_w = env.query_surface_friction_and_water((fx, fy, 0.02))["water_depth_m"]
        env_fw = env.query_floor_surface_and_water((fx, fy, 1.55))["water_depth_m"]
        ref_w = flood_ref.states[flood_rid].depth_m
        assert all(abs(d - ref_smoke) < 2e-4 for d in vdb_dens)
        assert abs(env_smoke - ref_smoke) < 2e-4
        assert abs(env_w - ref_w) < 2e-4 and abs(env_fw - ref_w) < 2e-4
        if expect_active_flood:
            assert env_w > 0.05
        else:
            assert env_w == 0.0
        if expect_active_fire:
            assert env_smoke > 0.002
        else:
            assert env_smoke == 0.0

    _assert_synced(expect_active_flood=False, expect_active_fire=False)
    for step_i in range(1, 201):
        env.step()
        t_now = step_i / 10.0
        fire_ref.step(t_now)
        flood_ref.step(t_now)
        if step_i == 40:
            _assert_synced(expect_active_flood=False, expect_active_fire=False)
        elif step_i == 120:
            _assert_synced(expect_active_flood=True, expect_active_fire=True)
        elif step_i == 200:
            _assert_synced(expect_active_flood=True, expect_active_fire=True)

    # Reset MUST cleanly restore 0.0 smoke & 0.0 water depth
    env.reset()
    assert all(z.density == 0.0 for z in env.engine.smoke.zones if z.zone_id.startswith("vdb_"))
    assert env.engine.spatial_fields.room_smoke_density[fire_rid] == 0.0
    assert env.query_surface_friction_and_water((fx, fy, 0.02))["water_depth_m"] == 0.0
    env.close()


def test_r4_06_07_08_substepping_polygon_volumes_static_flood_and_evacuation_reroutes() -> None:
    from sillage.worldgen.compiler.geometry import outline
    from sillage.worldgen.damage.operators.flood_water import _polygon_area_m2

    # R4-06 & R4-07: Exact 4.5 m^3 polygon-integral volume at 1 Hz, 20 Hz, 60 Hz + zero duplicate-step inflow + static flood compat
    for theme, seed in [("hospital_clinic", 9140), ("office_lab", 9140), ("hotel_residence", 9140)]:
        sp, _ = build_v2_building(theme=theme, seed=seed, dressing="standard")
        target = next(r for r in sp.structure.rooms if r.floor_index == 0 and r.room_type not in ("corridor", "stairwell"))
        if theme == "office_lab":
            target = next((r for r in sp.structure.rooms if "open_office" in r.room_id), target)
        for hz in (1, 20, 60):
            eng = FloodHydroEngine(sp)
            eng.add_water_source(target.room_id, inflow_m3_per_s=0.45, start_time_s=0.0, max_depth_m=0.85)
            for i in range(1, 10 * hz + 1):
                eng.step(i / hz)
            poly_vol = sum(eng.states[r.room_id].depth_m * _polygon_area_m2(outline(r)) for r in sp.structure.rooms)
            assert abs(eng.total_water_volume_m3() - 4.5) < 1e-3
            assert abs(poly_vol - 4.5) < 1e-3
            prev_inj = eng.total_injected_m3
            eng.step(10.0)
            assert abs(eng.total_injected_m3 - prev_inj) < 1e-12

        # M11 static flood compatibility: initial depths preserved & zero spurious inflow sources created
        l3_fl, _ = plan_causal_disaster(
            sp, [DisasterEventSpec(event_id="fl", kind="flood_water", target_room_id=target.room_id, intensity=0.8, seed=seed)]
        )
        eng_static = FloodHydroEngine(l3_fl)
        assert all(st.inflow_m3_per_s == 0.0 for st in eng_static.states.values())
        assert eng_static.states[target.room_id].depth_m > 0.01
        v0 = eng_static.total_water_volume_m3()
        eng_static.step(10.0)
        assert eng_static.total_injected_m3 == 0.0
        assert abs(eng_static.total_water_volume_m3() - v0) < 1e-4

    # R4-07 concave point-in-polygon membership on office_lab seed=12001: (4.513, 0.117) is in open_office, NOT lobby
    sp12, _ = build_v2_building(theme="office_lab", seed=12001, dressing="standard")
    open12 = next(r for r in sp12.structure.rooms if "open_office" in r.room_id)
    f12 = FloodHydroEngine(sp12)
    f12.add_water_source(open12.room_id, inflow_m3_per_s=0.45, start_time_s=0.0)
    for i in range(1, 11):
        f12.step(float(i))
    ws12 = f12.sample_wading_state(4.513, 0.117, 0.02)
    assert ws12["room_id"] == open12.room_id and ws12["water_depth_m"] > 0.01

    ft12 = FireThermalEngine(sp12)
    ft12.ignite_room(open12.room_id, start_time_s=0.0)
    for i in range(1, 21):
        ft12.step(float(i))
    assert ft12.sample_temperature_c(4.513, 0.117, 2.2) > 35.0
    # Fire duplicate timestamp is also a no-op
    t_before = ft12.states[open12.room_id].temp_upper_c
    ft12.step(20.0)
    assert ft12.states[open12.room_id].temp_upper_c == t_before

    # R4-08: Unblocked evacuation has reroutes_count == 0; mid-route blockage causes exactly 1 reroute
    sp_h, _ = build_v2_building(theme="hospital_clinic", seed=9150, dressing="standard")
    upper_h = next(r for r in sp_h.structure.rooms if r.floor_index == 1 and r.room_type not in ("corridor", "stairwell"))
    ev_clean = EvacuationEngine(sp_h)
    ev_clean.register_occupant("walker", upper_h.room_id, role="staff")
    for _ in range(12):
        ev_clean.trigger_and_step(advance_hops=1)
        if ev_clean.evacuees["walker"].status == "evacuated":
            break
    assert ev_clean.evacuees["walker"].status == "evacuated"
    assert ev_clean.evacuees["walker"].reroutes_count == 0

    sp_sky, _ = build_skyscraper(num_floors=6, seed=9155, dressing="standard")
    upper_s = next(r for r in sp_sky.structure.rooms if r.floor_index == 2 and r.room_type not in ("corridor", "stairwell"))
    ev_block = EvacuationEngine(sp_sky)
    ev_block.register_occupant("w2", upper_s.room_id, role="staff")
    init_route, _ = ev_block.plan_safe_route(upper_s.room_id)
    ev_block.trigger_and_step(advance_hops=1)
    assert ev_block.evacuees["w2"].reroutes_count == 0
    stair_on_route = next(rid for rid in init_route[2:] if "stair" in rid)
    for _ in range(25):
        ev_block.trigger_and_step(blocked_rooms={stair_on_route}, advance_hops=1)
        if ev_block.evacuees["w2"].status == "evacuated":
            break
    assert ev_block.evacuees["w2"].status == "evacuated"
    assert ev_block.evacuees["w2"].reroutes_count == 1
