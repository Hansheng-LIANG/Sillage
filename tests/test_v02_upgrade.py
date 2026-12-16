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
        assert ds["avg_props_per_functional_room"] >= 15.0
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
    corr_f0 = "corridor_f0"
    door_op = next(op for op in l3.structure.openings if set(op.connects) == {fire_rm, corr_f0})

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
    # Blocking stairwell traps upper-floor occupant while ground-floor occupant evacuates cleanly!
    res = evac.trigger_and_step(blocked_rooms={"stair_f0", "stair_f1"})
    assert res["evacuees"]["staff_ok"]["status"] in ("evacuating", "evacuated")
    assert res["evacuees"]["patient_trapped"]["status"] == "sheltering_trapped"
    assert res["evacuees"]["patient_trapped"]["distress_active"] is True

    # Door-gated 3D acoustics: open door (75 deg) >= 10 dB louder than closed door (0 deg)
    f0_room = next(r for r in l1.structure.rooms if r.floor_index == 0 and r.room_type not in ("corridor", "stairwell"))
    door_op = next(op for op in l1.structure.openings if set(op.connects) == {f0_room.room_id, "corridor_f0"})
    (rx0, ry0), (rx1, ry1) = f0_room.bounds_xy
    ac = AcousticPropagationEngine(l1)
    ac.add_emitter("help", kind="survivor_call", room_id=f0_room.room_id, pos_xyz=(0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1), 1.0), spl_1m_db=82.0)
    listener = (float(door_op.center_xy[0]), 6.8, 1.2)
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
