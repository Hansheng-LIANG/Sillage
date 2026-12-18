"""Comprehensive Tier 0 / Tier 1 verification suite for Sillage v0.2 (Workstreams W1-W5)."""

from __future__ import annotations

import importlib.util
import json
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


def test_r5_03_04_tower_stairwell_spawns_supported_doors_lighting_and_audit(tmp_path: Path) -> None:
    from sillage.worldgen.navigation.traversability3d import (
        compute_safe_spawns_for_room,
        point_in_floor_cutout,
    )

    # 1. 20F skyscraper (seed=9200, rich): ALL 38 upper stairwells MUST have safe_spawn_xyz OUTSIDE floor cutouts!
    spec20, _ = build_skyscraper(num_floors=20, seed=9200, dressing="rich")
    upper_stairs = [r for r in spec20.structure.rooms if r.room_type == "stairwell" and r.floor_index >= 1]
    assert len(upper_stairs) == 38
    for sr in upper_stairs:
        pts = compute_safe_spawns_for_room(spec20, sr)
        assert len(pts) >= 1, f"Stairwell {sr.room_id} has no safe spawn points!"
        for sx, sy, sz in pts:
            assert not point_in_floor_cutout(spec20, sr, sx, sy), (
                f"Stairwell {sr.room_id} spawn ({sx}, {sy}) fell inside floor_cutout!"
            )
            assert abs(sz - sr.elevation_z) < 1e-4

    if not HAS_PXR:
        return

    from pxr import Usd, UsdGeom, UsdLux, UsdPhysics
    from sillage.runtime.world_env import WorldEnv
    from sillage.runtime.world_state import WorldState
    from sillage.verification.audit import architecture as audit_architecture
    from sillage.worldgen.compiler.streaming import ActiveFloorStreamer, compile_streaming_tower

    # 2. Actual 20F OpenUSD collider slab support check at focus floors 0, 9, 19 + single sky light + InnerCore occlusion fix
    t20_dir = tmp_path / "tower_20f_usd"
    compile_streaming_tower(spec20, AssetRegistry([]), t20_dir)
    manifest20 = json.loads((t20_dir / "world_manifest.json").read_text(encoding="utf-8"))
    assert manifest20["verification"]["connectivity_ratio"] == 1.0
    rooms_gt_by_id = {r["room_id"]: r for r in manifest20["rooms"]}

    # Default LoadAll stage: InnerCore_FXX MUST be invisible by default, and sky lights authored ONCE
    stage_all = Usd.Stage.Open(str(t20_dir / "world.usda"))
    domes = [p for p in stage_all.Traverse() if p.IsA(UsdLux.DomeLight)]
    dist_suns = [p for p in stage_all.Traverse() if p.IsA(UsdLux.DistantLight)]
    assert len(domes) == 1, f"Expected 1 DomeLight, found {len(domes)}"
    assert len(dist_suns) == 1, f"Expected 1 DistantLight, found {len(dist_suns)}"
    core09_all = stage_all.GetPrimAtPath("/World/TowerProxy/FacadeSE/InnerCore_F09")
    assert core09_all.IsValid()
    assert UsdGeom.Imageable(core09_all).ComputeVisibility() == UsdGeom.Tokens.invisible
    assert audit_architecture(stage_all, spec20) == []

    # Streaming LoadNone window checks at focus 0, 9, 19: verify USD collider slab directly under stairwell spawns!
    stage_stream = Usd.Stage.Open(str(t20_dir / "world.usda"), Usd.Stage.LoadNone)
    streamer = ActiveFloorStreamer(stage_stream, num_floors=20, half_window=1)
    for focus_fl in (0, 9, 19):
        streamer.update_focus_floor(focus_fl)
        # Focus floor InnerCore hidden; distant unloaded floor InnerCore visible
        if focus_fl != 9:
            c09 = stage_stream.GetPrimAtPath("/World/TowerProxy/FacadeSE/InnerCore_F09")
            assert UsdGeom.Imageable(c09).ComputeVisibility() != UsdGeom.Tokens.invisible
        else:
            c09 = stage_stream.GetPrimAtPath("/World/TowerProxy/FacadeSE/InnerCore_F09")
            assert UsdGeom.Imageable(c09).ComputeVisibility() == UsdGeom.Tokens.invisible

        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        colliders = []
        for p in stage_stream.Traverse():
            if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
                rng = bbox_cache.ComputeWorldBound(p).ComputeAlignedRange()
                if not rng.IsEmpty():
                    colliders.append((rng.GetMin(), rng.GetMax()))

        for side in ("w", "e"):
            rid = f"stair_{side}_f{focus_fl:02d}"
            spawns = rooms_gt_by_id[rid]["safe_spawn_xyz"]
            assert len(spawns) >= 1
            sx, sy, sz = spawns[0]
            has_support = any(
                (bmin[0] - 0.03) <= sx <= (bmax[0] + 0.03)
                and (bmin[1] - 0.03) <= sy <= (bmax[1] + 0.03)
                and abs(float(bmax[2]) - float(sz)) <= 0.03
                for bmin, bmax in colliders
            )
            assert has_support, f"Focus floor {focus_fl} stairwell {rid} spawn {(sx, sy, sz)} lacks USD floor support!"

    # 3. R5-04: 6F streaming tower BehaviorEngine door actuation, angle measurement, unloaded floor safety & snapshot restore
    t6_dir = tmp_path / "tower_6f_doors"
    assert cli_main(
        ["build", "--theme", "skyscraper_mixed", "--floors", "6", "--streaming", "--procedural-only", "--out", str(t6_dir)]
    ) == 0
    env6 = WorldEnv(t6_dir, hz=10.0)
    env6.load(stage_only=True)
    streamer6 = ActiveFloorStreamer(env6.stage, num_floors=6, half_window=1)
    streamer6.update_focus_floor(0)  # Unloads floors 2..5!
    env6.reset()

    # Setting room light on unloaded floor 5 MUST NOT raise KeyError
    unloaded_rid = next(r.room_id for r in env6.spec.structure.rooms if r.floor_index == 5 and r.room_type != "stairwell")
    assert env6.engine.lighting.set_room(env6.stage, unloaded_rid, 0.5) == []

    door_id = "door_f00_s1_fashion_boutique"
    assert door_id in env6.engine.behaviors.actuable_door_ids
    ok_set = env6.engine.behaviors.set_door_angle_usd(env6.stage, door_id, 60.0, world_root=env6.world_root)
    assert ok_set is True
    hinge_prim = env6.stage.GetPrimAtPath(f"/World/Floors/Floor_00/Architecture/Door_{door_id}_hinge")
    assert hinge_prim.IsValid()
    assert abs(float(UsdPhysics.DriveAPI.Get(hinge_prim, "angular").GetTargetPositionAttr().Get()) - 60.0) < 1e-4

    measured = env6.engine.behaviors.measure_door_angles_usd(env6.stage, world_root=env6.world_root)
    assert abs(measured.get(door_id, 0.0) - 60.0) < 1e-3
    assert abs(env6.query.door_angle(door_id) - 60.0) < 1e-3

    snap6 = env6.snapshot()
    # Unstepped CPU stage: geometric measured angle stays 0° while target_deg records 60° (V02)
    assert abs(snap6.events["door_measured_angles_deg"].get(door_id, 0.0) - 0.0) < 1e-3
    assert abs(float(snap6.events["door_states"][door_id]["target_deg"]) - 60.0) < 1e-3
    snap6_file = tmp_path / "tower6_snap.json"
    snap6.save(snap6_file)

    env6.engine.behaviors.set_door_angle_usd(env6.stage, door_id, 0.0, world_root=env6.world_root)
    assert abs(float(UsdPhysics.DriveAPI.Get(hinge_prim, "angular").GetTargetPositionAttr().Get())) < 1e-4
    loaded6 = WorldState.load(snap6_file, env6)
    env6.restore(loaded6)
    assert abs(float(UsdPhysics.DriveAPI.Get(hinge_prim, "angular").GetTargetPositionAttr().Get()) - 60.0) < 1e-4
    env6.close()


def test_r5_05_06_07_08_aftershock_runtime_monotonic_dt_water_mesh_and_full_precision_replay(tmp_path: Path) -> None:
    from sillage.worldgen.damage.hazard_dag import CascadingHazardDAG

    # 1. R5-05: Aftershock node produces distinct WorldSpec AND executes at t=90s in WorldEnv!
    sp_off, _ = build_v2_building(theme="office_lab", seed=9140, dressing="standard")
    dag_eq = default_cascading_dag(sp_off, hazards=("earthquake",), seed=9140)
    dag_ctrl = CascadingHazardDAG(
        dag_id=dag_eq.dag_id,
        seed=dag_eq.seed,
        nodes=[n for n in dag_eq.nodes if n.kind != "aftershock"],
    )
    sp_with_as, _ = apply_hazard_dag_to_spec(sp_off, dag_eq)
    sp_no_as, _ = apply_hazard_dag_to_spec(sp_off, dag_ctrl)

    # Multi-floor flicker_floors=[0, 1] expanded to rooms on BOTH floor 0 and floor 1
    flicker_floors_hit = {
        r.floor_index for r in sp_with_as.structure.rooms if r.room_id in sp_with_as.disturbances.lighting.flicker_rooms
    }
    assert flicker_floors_hit == {0, 1}

    # Even after stripping `hazard_dag`, specs differ causally (aftershock force + spatial field + tag)
    sp_a_strip = sp_with_as.model_copy(deep=True)
    sp_b_strip = sp_no_as.model_copy(deep=True)
    sp_a_strip.disturbances.hazard_dag = None
    sp_b_strip.disturbances.hazard_dag = None
    assert sp_a_strip.model_dump(mode="json") != sp_b_strip.model_dump(mode="json")

    # 2. R5-06: Explicit dt MUST reject duplicate and backward time intervals in BOTH FloodHydroEngine & FireThermalEngine!
    open_rm = next(r for r in sp_off.structure.rooms if "open_office" in r.room_id)
    fh = FloodHydroEngine(sp_off)
    fh.add_water_source(open_rm.room_id, inflow_m3_per_s=0.45, start_time_s=0.0)
    fh.step(1.0, dt=1.0)
    assert abs(fh.total_injected_m3 - 0.45) < 1e-6
    fh.step(1.0, dt=1.0)  # Duplicate interval -> 0 additional water!
    assert abs(fh.total_injected_m3 - 0.45) < 1e-9
    fh.step(0.5, dt=0.5)  # Backward timestamp -> 0 additional water!
    assert abs(fh.total_injected_m3 - 0.45) < 1e-9

    ft = FireThermalEngine(sp_off)
    ft.ignite_room(open_rm.room_id, peak_hrr_kw=850.0, start_time_s=0.0)
    ft.step(1.0, dt=1.0)
    t_upper_1 = ft.states[open_rm.room_id].temp_upper_c
    assert t_upper_1 > 25.0
    ft.step(1.0, dt=1.0)  # Duplicate interval -> unchanged temperature!
    assert ft.states[open_rm.room_id].temp_upper_c == t_upper_1
    ft.step(0.5, dt=0.5)  # Backward timestamp -> unchanged temperature!
    assert ft.states[open_rm.room_id].temp_upper_c == t_upper_1

    if not HAS_PXR:
        return

    from pxr import Usd, UsdGeom
    from sillage.runtime.world_env import WorldEnv
    from sillage.runtime.world_state import WorldState
    from sillage.worldgen.indoor_compiler import compile_indoor_world

    # Runtime verification of R5-05 at 2 Hz up to 92s
    eq_dir = tmp_path / "eq_aftershock_world"
    ctrl_dir = tmp_path / "eq_ctrl_world"
    compile_indoor_world(sp_with_as, AssetRegistry([]), eq_dir)
    compile_indoor_world(sp_no_as, AssetRegistry([]), ctrl_dir)

    env_eq = WorldEnv(eq_dir, hz=2.0).load(stage_only=True)
    env_eq.reset()
    mainshock_steps = []
    aftershock_steps = []
    for step_idx in range(185):  # 0.0s .. 92.0s @ 2 Hz
        t_cur = env_eq.clock.seconds
        _, evs = env_eq.step()
        if any("seismic_trigger:earthquake:eq_mainshock" in e for e in evs):
            mainshock_steps.append(t_cur)
        if any("seismic_trigger:aftershock:eq_aftershock" in e and "scale=0.45" in e for e in evs):
            aftershock_steps.append(t_cur)
    assert mainshock_steps == [0.0]
    assert aftershock_steps == [90.0]
    assert len(env_eq.engine.seismic_execution_log) == 2
    env_eq.close()

    env_ctrl = WorldEnv(ctrl_dir, hz=2.0).load(stage_only=True)
    env_ctrl.reset()
    ctrl_aftershocks = []
    for _ in range(185):
        _, evs = env_ctrl.step()
        if any("aftershock" in e for e in evs):
            ctrl_aftershocks.append(evs)
    assert ctrl_aftershocks == []
    env_ctrl.close()

    # 3. R5-07: Sparse (0 -> 10s -> 11s) USD water surface height MUST match water depth query to < 0.1 mm!
    stage_w = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage_w, "/World")
    fh_sparse = FloodHydroEngine(sp_off)
    fh_sparse.add_water_source(open_rm.room_id, inflow_m3_per_s=0.45, start_time_s=0.0)
    fh_sparse.step(10.0)
    fh_sparse.sync_water_meshes(stage_w)
    fh_sparse.step(11.0)
    fh_sparse.sync_water_meshes(stage_w)

    true_d11 = fh_sparse.states[open_rm.room_id].depth_m
    w_prim = stage_w.GetPrimAtPath(f"/World/Disturbances/FloodWater/Water_{open_rm.room_id}")
    assert w_prim.IsValid()
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(w_prim).ComputeAlignedRange()
    assert abs(float(bb.GetMin()[2]) - float(open_rm.elevation_z)) < 1e-4
    assert abs(float(bb.GetMax()[2]) - float(open_rm.elevation_z + true_d11)) < 1e-4

    # 4. R5-08: Full-precision snapshot/save/load/restore at 20s -> replay to 25s + dynamic intervene() + 0 Prim leak reset!
    dag_all = default_cascading_dag(sp_off, hazards=("earthquake", "fire", "flood"), seed=9140)
    sp_all, all_meta = apply_hazard_dag_to_spec(sp_off, dag_all)
    fire_rid = next(n["target_room_id"] for n in all_meta["schedule"] if n["kind"] == "fire")
    replay_dir = tmp_path / "replay_world"
    compile_indoor_world(sp_all, AssetRegistry([]), replay_dir)

    env_r = WorldEnv(replay_dir, hz=10.0).load(stage_only=True)
    env_r.reset()
    prim_count_t0 = env_r.prim_count()

    for _ in range(200):  # Advance to 20.0s
        env_r.step()
    # Trigger a live dynamic intervention before snapshot to verify dynamic_events serialization
    env_r.intervene("light", fire_rid, 0.4, duration=8.0, restore=True)

    vol_t20 = sum(st.volume_m3 for st in env_r.engine.flood_hydro.states.values())
    smoke_t20 = env_r.engine.fire_thermal.states[fire_rid].smoke_density
    snap_t20 = env_r.snapshot()
    snap_file = tmp_path / "snap_t20.json"
    snap_t20.save(snap_file)

    for _ in range(50):  # Advance to 25.0s
        env_r.step()
    vol_t25 = sum(st.volume_m3 for st in env_r.engine.flood_hydro.states.values())
    smoke_t25 = env_r.engine.fire_thermal.states[fire_rid].smoke_density

    # Restore from disk JSON (even after a full reset!) and verify bit-exact 20s & 25s replay
    env_r.reset()
    assert env_r.prim_count() == prim_count_t0  # Zero leaked FireGlow / FireFX / FloodWater / spill prims!

    loaded_t20 = WorldState.load(snap_file, env_r)
    env_r.restore(loaded_t20)
    vol_t20_restored = sum(st.volume_m3 for st in env_r.engine.flood_hydro.states.values())
    smoke_t20_restored = env_r.engine.fire_thermal.states[fire_rid].smoke_density
    assert abs(vol_t20_restored - vol_t20) < 1e-12
    assert abs(smoke_t20_restored - smoke_t20) < 1e-12

    for _ in range(50):  # Replay 20.0s -> 25.0s
        env_r.step()
    vol_t25_replayed = sum(st.volume_m3 for st in env_r.engine.flood_hydro.states.values())
    smoke_t25_replayed = env_r.engine.fire_thermal.states[fire_rid].smoke_density
    assert abs(vol_t25_replayed - vol_t25) < 1e-12
    assert abs(smoke_t25_replayed - smoke_t25) < 1e-12
    env_r.close()


def test_deep_audit_stair_drainage_sprinkler_refuge_entropy_and_frozen_schemas() -> None:
    from sillage.specs.manifest import WorldManifest
    from sillage.specs.world_spec import (
        ActorSpec,
        DisturbanceSpec,
        PropSpec,
        SpatialFieldSpec,
        StructureSpec,
        WorldSpec,
    )
    from sillage.worldgen.compiler.geometry import outline
    from sillage.specs.structure import contains

    # 1. Stairwell cutouts register vertical flood drainage & acoustic coupling automatically
    sp_hosp, _ = build_v2_building(theme="hospital_clinic", seed=9180, dressing="standard")
    fh_h = FloodHydroEngine(sp_hosp)
    assert any("stair" in up_id for up_id, _low_id, _area in fh_h._vertical_drains)
    ac_h = AcousticPropagationEngine(sp_hosp)
    upper_st = next(r.room_id for r in sp_hosp.structure.rooms if r.room_type == "stairwell" and r.floor_index == 1)
    assert len(ac_h._vertical_open[upper_st]) >= 1

    # 2. Skyscraper mechanical refuge floor is recognized as an EvacuationEngine safe exit
    sp_sky10, _ = build_skyscraper(num_floors=10, seed=9181, dressing="minimal")
    ev_sky = EvacuationEngine(sp_sky10)
    refuge_exits = [
        r.room_id
        for r in sp_sky10.structure.rooms
        if r.attributes.get("zone_name") == "refuge_mechanical" and r.room_id in ev_sky.exit_rooms
    ]
    assert len(refuge_exits) >= 2

    # 3. Living entropy keeps raw ceiling intensity intact (uses l2_light_factor), moves cart children, & keeps corridor boxes inside polygon
    sp_cart = sp_hosp.model_copy(deep=True)
    corr0 = next(r for r in sp_cart.structure.rooms if r.room_id == "corridor_f0")
    cx_c = 0.5 * (corr0.bounds_xy[0][0] + corr0.bounds_xy[1][0])
    cy_c = 0.5 * (corr0.bounds_xy[0][1] + corr0.bounds_xy[1][1])
    sp_cart.props.append(
        PropSpec(
            prop_id="test_mobile_cart",
            category="crash_cart",
            room_id="corridor_f0",
            placement="explicit",
            pose_xyz_yaw=(cx_c, cy_c, 0.0, 0.0),
            physics_mode="dynamic_pushable",
        )
    )
    sp_cart.props.append(
        PropSpec(
            prop_id="test_cart_tray",
            category="plate",
            room_id="corridor_f0",
            placement="on_surface",
            parent_prop_id="test_mobile_cart",
            pose_xyz_yaw=(cx_c, cy_c, 0.85, 0.0),
            physics_mode="static",
        )
    )
    orig_ceil = {
        r.room_id: (r.attributes.get("lighting") or {}).get("ceiling")
        for r in sp_cart.structure.rooms
    }
    l2_ent, ent_ledger = apply_living_entropy(sp_cart, time_of_day="night_shift", aging_days=10, entropy_level=0.95, seed=7)
    assert ent_ledger["lights_dimmed_count"] >= 1
    for r in l2_ent.structure.rooms:
        assert (r.attributes.get("lighting") or {}).get("ceiling") == orig_ceil[r.room_id]
        if r.attributes.get("entropy_light_on") is False:
            assert r.attributes.get("l2_light_factor") == 0.18

    cart_after = next(p for p in l2_ent.props if p.prop_id == "test_mobile_cart")
    tray_after = next(p for p in l2_ent.props if p.prop_id == "test_cart_tray")
    assert cart_after.pose_xyz_yaw is not None and tray_after.pose_xyz_yaw is not None
    assert abs(cart_after.pose_xyz_yaw[0] - tray_after.pose_xyz_yaw[0]) < 1e-4
    assert abs(cart_after.pose_xyz_yaw[1] - tray_after.pose_xyz_yaw[1]) < 1e-4

    rooms_l2 = {r.room_id: r for r in l2_ent.structure.rooms}
    for p in l2_ent.props:
        if p.prop_id.startswith("entropy_delivery_box_"):
            assert p.pose_xyz_yaw is not None
            assert contains(outline(rooms_l2[p.room_id]), p.pose_xyz_yaw[0], p.pose_xyz_yaw[1])

    # 4. Frozen JSON Schema parity check (runs whenever schemas/v1.0/ is present in Sillage or Data-Infra)
    repo_root = Path(__file__).resolve().parents[1]
    schema_dir = repo_root / "schemas" / "v1.0"
    if not schema_dir.is_dir():
        schema_dir = repo_root / "Sillage" / "schemas" / "v1.0"
    if schema_dir.is_dir():
        models = {
            "WorldSpec": WorldSpec,
            "WorldManifest": WorldManifest,
            "StructureSpec": StructureSpec,
            "DisturbanceSpec": DisturbanceSpec,
            "SpatialFieldSpec": SpatialFieldSpec,
            "ActorSpec": ActorSpec,
        }
        for name, cls in models.items():
            frozen = json.loads((schema_dir / f"{name}.schema.json").read_text(encoding="utf-8"))
            frozen_body = {k: v for k, v in frozen.items() if k not in ("$id", "$schema")}
            assert frozen_body == cls.model_json_schema(), f"Frozen schema drift in {name}.schema.json!"


def test_deep_audit_final_6_signoff_invariants(tmp_path: Path) -> None:
    from sillage.exporters.multimodal_exporter import (
        export_eqa_jsonl_dataset,
        verify_eqa_evidence_traceability,
    )
    from sillage.runtime.branching import BranchManager
    from sillage.specs.world_spec import ActorSpec

    # 1. `_cmd_build` records `modular_meta.json` in `.sillage_managed.json`
    b_cli = tmp_path / "cli_meta_track"
    assert cli_main(["build", "--theme", "office_lab", "--spec-only", "--out", str(b_cli)]) == 0
    m_meta = json.loads((b_cli / ".sillage_managed.json").read_text(encoding="utf-8"))
    assert "modular_meta.json" in m_meta["managed_files"]

    # 5. Malformed in-memory `frames` (`timestamp_s=None`, `cam_pose_xyz=None`) fail gracefully with passed=False (no TypeError!)
    eqa_p = tmp_path / "eqa_mem.jsonl"
    export_eqa_jsonl_dataset(
        l1_dir=b_cli,
        l2_dir=b_cli,
        branch_a_dir=b_cli,
        branch_b_dir=b_cli,
        out_jsonl=eqa_p,
    )
    rep_none_ts = verify_eqa_evidence_traceability(
        eqa_p, [b_cli], frames=[{"world_id": "x", "timestamp_s": None}]
    )
    assert rep_none_ts["passed"] is False and rep_none_ts["frame_grounding_rate"] == 0.0
    rep_none_pose = verify_eqa_evidence_traceability(
        eqa_p, [b_cli], frames=[{"world_id": "x", "cam_pose_xyz": None}]
    )
    assert rep_none_pose["passed"] is False and rep_none_pose["frame_grounding_rate"] == 0.0

    if not HAS_PXR:
        return

    from pxr import Usd
    from sillage.runtime.world_env import WorldEnv
    from sillage.worldgen.compiler.streaming import ActiveFloorStreamer, compile_streaming_tower

    # 2 & 4. Cross-floor L2 actor on streaming tower compiles to EXACTLY 1 floor prim (zero duplicate)
    #        + `BranchManager.fork_branch` & legacy `branch_meta` handle `actors.usd` + `{prop_id}.png` & rewrite `tower_streaming_index.json`!
    sp6, _ = build_skyscraper(num_floors=6, seed=9210, dressing="rich")
    f0_home = next(r.room_id for r in sp6.structure.rooms if r.floor_index == 0 and r.room_type != "stairwell")
    f1_rm = next(r for r in sp6.structure.rooms if r.floor_index == 1 and r.room_type != "stairwell")
    cx1 = 0.5 * (f1_rm.bounds_xy[0][0] + f1_rm.bounds_xy[1][0])
    cy1 = 0.5 * (f1_rm.bounds_xy[0][1] + f1_rm.bounds_xy[1][1])
    sp6.actors.append(
        ActorSpec(
            actor_id="actor_cross_l2",
            home_room_id=f0_home,
            floor_index=1,
            elevation_z=float(f1_rm.elevation_z),
            waypoints_xyz=[(cx1, cy1, float(f1_rm.elevation_z))],
        )
    )
    dag6 = default_cascading_dag(sp6, hazards=("fire",), seed=9210)
    sp6_fire, _ = apply_hazard_dag_to_spec(sp6, dag6)

    bm6 = BranchManager(sp6_fire, tmp_path / "stream_branches", registry=AssetRegistry([]))
    _, rec6 = bm6.fork_branch("b_tower", disaster="normal", severity=0.0, compile_usd=True)
    b6_dir = Path(rec6.branch_dir)

    # Fix #2: tower_streaming_index.json points to final b6_dir (existing files, NOT deleted staging dir!)
    s_idx = json.loads((b6_dir / "tower_streaming_index.json").read_text(encoding="utf-8"))
    assert Path(s_idx["world_usd"]).is_file()
    assert Path(s_idx["proxy_usd"]).is_file()
    assert Path(s_idx["vertical_cores_usd"]).is_file()

    # Fix #1: Downgrade marker to legacy format (`branch_id` + `compile_usd` only) -> overwrite=True succeeds
    #         despite `floors/floor_XX/actors.usd` and compiled `{prop_id}.png` signage files!
    (b6_dir / ".sillage_branch_managed").write_text(
        json.dumps({"branch_id": "b_tower", "compile_usd": True}), encoding="utf-8"
    )
    bm6.fork_branch("b_tower", disaster="normal", severity=0.0, compile_usd=True, overwrite=True)

    # Fix #4: `actor_cross_l2` exists ONLY under Floor_01 (never duplicated under Floor_00!)
    st_all = Usd.Stage.Open(str(b6_dir / "world.usda"))
    actor_paths = [str(p.GetPath()) for p in st_all.Traverse() if p.GetName() == "actor_cross_l2"]
    assert actor_paths == ["/World/Floors/Floor_01/Actors/actor_cross_l2"]

    # Fix #3 & #6: Streaming tower `WorldEnv.reset()` leaks 0 Prims after spill/sprinkler,
    #              and `env.query.clearance(..., live=False)` works cleanly on unloaded floor 4!
    t_clean = tmp_path / "tower_leak_and_clearance"
    compile_streaming_tower(sp6_fire, AssetRegistry([]), t_clean)
    env_t = WorldEnv(t_clean, hz=4.0).load(stage_only=True)
    streamer_t = ActiveFloorStreamer(env_t.stage, num_floors=6, half_window=1)
    streamer_t.update_focus_floor(0)  # Floor 4 is UNLOADED!
    env_t.reset()
    base_prims = env_t.prim_count()

    # Query clearance(live=False) and clearance(live=True) on unloaded floor 4 -> zero crash!
    f4_rm = next(r for r in env_t.spec.structure.rooms if r.floor_index == 4 and r.room_type != "stairwell")
    f4_x = 0.5 * (f4_rm.bounds_xy[0][0] + f4_rm.bounds_xy[1][0])
    f4_y = 0.5 * (f4_rm.bounds_xy[0][1] + f4_rm.bounds_xy[1][1])
    cl_static = env_t.query.clearance(f4_x, f4_y, f4_rm.elevation_z, live=False)
    cl_live = env_t.query.clearance(f4_x, f4_y, f4_rm.elevation_z, live=True)
    assert isinstance(cl_static["free"], bool) and isinstance(cl_live["free"], bool)
    assert f4_rm.elevation_z not in env_t.query.grids  # Unloaded fallback never pollutes grid cache!

    # Run until fire sprinkler triggers & register a dynamic spill, then reset() -> exact 0 Prim leak!
    env_t.engine.spatial_fields.register_dynamic_friction_patch(
        {
            "spill_id": "live_spill_test_tower",
            "floor_index": 0,
            "room_id": f0_home,
            "elevation_z": 0.0,
            "bounds_xy": ((1.0, 1.0), (2.0, 2.0)),
        },
        stage=env_t.stage,
        world_root=env_t.world_root,
    )
    for _ in range(120):
        env_t.step()
    assert env_t.prim_count() > base_prims
    env_t.reset()
    assert env_t.prim_count() == base_prims, (
        f"Streaming tower reset leaked prims: before={base_prims}, after={env_t.prim_count()}"
    )
    env_t.close()


