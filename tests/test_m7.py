"""Comprehensive unit tests for M7 (P0-P4): 3-Floor Hospital Flagship Vertical Deepening."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

import numpy as np
import pytest

from sillage.queries.offline import diff_lifecycle
from sillage.runtime.actors.behavior_system import (
    BehaviorEngine,
    attach_hospital_simlife_behaviors,
    export_snapshot_as_world_spec,
)
from sillage.runtime.disturbances.smoke_dust import SmokeDustController
from sillage.runtime.disturbances.spatial_fields import (
    SpatialFieldEngine,
    resolve_window_glare_field,
)
from sillage.specs.manifest import ObjectGroundTruth, WorldManifest
from sillage.specs.world_spec import (
    OpeningSpec,
    RoomSpec,
    SpatialFieldSpec,
    WorldSpec,
)
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    plan_causal_disaster,
)
from sillage.worldgen.damage.survivor_variants import (
    evaluate_continuous_l2_actors,
    generate_frozen_l4_variants,
)
from sillage.worldgen.modular import (
    EmptyShellSpec,
    WingRoomRequest,
    assemble_building,
    build_m7_hospital_flagship,
    partition_wing,
    plan_building_program,
)
from sillage.worldgen.modular.geometry_utils import (
    door_sweep_clearance_ok,
    exterior_wall_outward_normal,
    footprint_inside_polygon,
    normal_to_cardinal,
)
from sillage.worldgen.navigation.traversability3d import (
    classify_point_3d,
    measure_void_pockets,
)
from sillage.worldgen.rng import entity_rng


def test_p0_isolated_entity_rng():
    r1 = entity_rng(42, "debris", "wall_a")
    r2 = entity_rng(42, "debris", "wall_a")
    r3 = entity_rng(42, "debris", "wall_b")
    assert [r1.random() for _ in range(5)] == [r2.random() for _ in range(5)]
    assert r1.random() != r3.random()


def test_p0_polygon_and_door_sweep_clearance():
    # L-shaped concave room: missing top-right quadrant [3..6, 3..6]
    l_poly = [(0.0, 0.0), (6.0, 0.0), (6.0, 3.0), (3.0, 3.0), (3.0, 6.0), (0.0, 6.0)]
    assert footprint_inside_polygon(l_poly, 1.5, 4.5, 1.0, 0.8, 0.0)
    assert not footprint_inside_polygon(l_poly, 4.5, 4.5, 1.0, 0.8, 0.0)  # inside concave notch!

    op = OpeningSpec(
        opening_id="door_test",
        connects=("corridor_f0", "room_a"),
        center_xy=(1.5, 0.0),
        width_m=1.2,
        door_mode="closed_pushable",
    )
    assert not door_sweep_clearance_ok([op], "room_a", 1.5, 0.45, 0.8, 0.5, 0.0)
    assert door_sweep_clearance_ok([op], "room_a", 4.5, 1.5, 0.8, 0.5, 0.0)


def test_p0_layered_fingerprints_separate_style_from_topology():
    g1 = assemble_building("hospital_clinic", num_floors=2, seed=101, style_id="hospital_clinical_white", topology="double_loaded")
    g2 = assemble_building("hospital_clinic", num_floors=2, seed=101, style_id="clinic_warm_oak", topology="double_loaded")
    fp1 = g1.layered_fingerprints()
    fp2 = g2.layered_fingerprints()
    assert fp1["topology_graph_hash"] == fp2["topology_graph_hash"]
    assert fp1["program_hash"] == fp2["program_hash"]
    assert fp1["style_hash"] != fp2["style_hash"]


def test_p1_empty_shell_reverse_inference():
    hosp_shell = EmptyShellSpec("s_hosp", 21.0, 13.6, num_floors=3, ceiling_height_m=3.2, has_stairs=True, has_elevator=True, corridor_width_m=2.8)
    wh_shell = EmptyShellSpec("s_wh", 22.0, 14.0, num_floors=1, ceiling_height_m=4.6, has_stairs=False, has_elevator=False, corridor_width_m=2.4)
    mall_shell = EmptyShellSpec("s_mall", 22.0, 15.0, num_floors=3, ceiling_height_m=3.5, has_stairs=True, has_elevator=True, has_atrium=True, corridor_width_m=2.8)

    p_hosp = plan_building_program(hosp_shell)
    p_wh = plan_building_program(wh_shell)
    p_mall = plan_building_program(mall_shell)

    assert p_hosp.mode == "reverse_inferred" and p_hosp.inferred_theme == "hospital_clinic"
    assert p_wh.inferred_theme == "warehouse_factory"
    assert p_mall.inferred_theme == "retail_mall"


def test_p1_irregular_wing_partition_and_3layer_topology():
    # Ensure upstream global RNGs are untouched
    random.seed(999)
    np.random.seed(999)
    py_before = random.getstate()
    np_before = np.random.get_state()[1].copy()

    reqs = [
        WingRoomRequest("r0", "triage_lobby", "lobby", 0.34, 1.35, 3.8),
        WingRoomRequest("r1", "emergency_bay", "clinic", 0.34, 1.35, 3.8),
        WingRoomRequest("r2", "pharmacy_lab", "lab", 0.32, 1.20, 3.6),
    ]
    res = partition_wing(
        "test_south",
        ((0.0, 0.0), (21.0, 5.4)),
        reqs,
        corridor_side="N",
        corridor_room_id="corridor_f0",
        required_adjacency=[("triage_lobby", "emergency_bay")],
        seed=7001,
        prefer_irregular=True,
    )
    assert res.all_corridor_access_satisfied
    assert len(res.rooms) == 3
    assert any(len(r.polygon) > 4 for r in res.rooms)
    assert len(res.passable_opening_graph["corridor_f0"]) == 3
    assert random.getstate() == py_before
    assert np.array_equal(np.random.get_state()[1], np_before)


@pytest.fixture(scope="module")
def flagship_bundle():
    return build_m7_hospital_flagship(seed=7001)


def _make_manifest(world_id: str, objects: list[ObjectGroundTruth]) -> WorldManifest:
    return WorldManifest(
        world_id=world_id,
        spec_sha256="0" * 64,
        compiled_at="2026-12-15T00:00:00Z",
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(21.0, 13.6, 10.5),
        objects=objects,
    )


def test_p1_hospital_flagship_group_vs_support_decoupling(flagship_bundle):
    spec, meta = flagship_bundle
    assert meta["program_plan"]["inferred_theme"] == "hospital_clinic"
    assert len(meta["irregular_room_ids"]) >= 4
    assert spec.meta.num_floors == 3
    assert len(spec.structure.elevators) == 1
    assert len(spec.structure.elevation_transitions) == 2

    # Chairs belong to semantic group_id WITHOUT declaring physical parent_prop_id / supported_by
    chairs = [p for p in spec.props if p.category == "chair"]
    assert len(chairs) >= 6
    for ch in chairs:
        assert ch.group_id is not None
        assert ch.parent_prop_id is None
        assert "supported_by" not in ch.attributes

    # Tabletop small items from receptacle_priors.json DO declare both group_id AND parent_prop_id/supported_by
    tabletop = [p for p in spec.props if p.attributes.get("receptacle_prior_tag")]
    assert len(tabletop) >= 10
    prop_ids = {p.prop_id for p in spec.props}
    for item in tabletop:
        assert item.parent_prop_id in prop_ids
        assert item.attributes.get("supported_by") == item.parent_prop_id


@dataclass
class _DummyActorState:
    x: float
    y: float
    z: float
    yaw_rad: float = 0.0
    stops_completed: int = 0
    activity: str = "walk"


def test_p2_simlife_behaviors_contention_5_side_effects_and_l2_export(flagship_bundle):
    l1_spec, _ = flagship_bundle
    live_spec, b_meta = attach_hospital_simlife_behaviors(l1_spec, num_actors=6, seed=7001)
    assert b_meta["profiles_attached"] == 6

    eng = BehaviorEngine(live_spec)
    sf = SpatialFieldEngine(live_spec)
    assert eng.enabled

    rooms_by_role: dict[str, RoomSpec] = {}
    for r in live_spec.structure.rooms:
        role = str(r.attributes.get("role") or r.room_type)
        rooms_by_role.setdefault(role, r)

    def _center(rm: RoomSpec):
        (x0, y0), (x1, y1) = rm.bounds_xy
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1), rm.elevation_z)

    a_ids = [a.actor_id for a in live_spec.actors]
    nurse_a, nurse_b, pharma, doc, orderly, cleaner = a_ids[:6]
    ns_c = _center(rooms_by_role["nurse_station"])
    ward_c = _center(rooms_by_role["inpatient_ward"])
    ph_c = _center(rooms_by_role["pharmacy_lab"])
    ex_c = _center(rooms_by_role["clinic_exam"])
    tr_c = _center(rooms_by_role["triage_lobby"])

    states = {
        nurse_a: _DummyActorState(*ns_c, stops_completed=0),
        nurse_b: _DummyActorState(*ns_c, stops_completed=0),
        pharma: _DummyActorState(*ph_c, stops_completed=0),
        doc: _DummyActorState(*ex_c, stops_completed=0),
        orderly: _DummyActorState(*tr_c, stops_completed=0),
        cleaner: _DummyActorState(*ph_c, stops_completed=0),
    }

    # Step 1: Nurse A grabs f0 crash cart; Nurse B requests same cart -> GENUINE CONTENTION!
    states[nurse_a].stops_completed = 1
    eng.step(None, 10.0, states, spatial_fields=sf)
    states[nurse_b].stops_completed = 1
    eng.step(None, 12.0, states, spatial_fields=sf)
    assert len(eng.ledger.contention_log) >= 1

    # Step 2: Pharmacist creates spill + vial; Doctor places chart; Orderly grabs wheelchair
    states[pharma].stops_completed = 1
    states[doc].stops_completed = 1
    states[orderly].stops_completed = 1
    eng.step(None, 20.0, states, spatial_fields=sf)
    assert any(sp["active"] for sp in eng.dynamic_spills.values())
    assert len(eng.spawned_surface_items) >= 2

    # Step 3: Nurse A moves with cart to ward (stop 2: ward round, stop 3: park cart); Cleaner cleans spill
    states[nurse_a].x, states[nurse_a].y, states[nurse_a].z = ward_c
    states[nurse_a].stops_completed = 2
    states[cleaner].stops_completed = 1
    eng.step(None, 45.0, states, spatial_fields=sf)
    states[nurse_a].stops_completed = 3
    eng.step(None, 55.0, states, spatial_fields=sf)
    assert len(eng.moved_props) >= 1
    assert any(not sp["active"] and sp["cleaned_by"] == cleaner for sp in eng.dynamic_spills.values())
    assert len(eng.light_overrides) >= 1
    assert any(abs(ang) >= 30.0 for ang in eng.door_angles_deg.values())

    # Snapshot / restore round-trip exactness
    snap = eng.snapshot()
    eng2 = BehaviorEngine(live_spec)
    eng2.restore(snap)
    assert eng2.snapshot() == snap

    # Export L2 WorldSpec
    l2_spec, ledger = export_snapshot_as_world_spec(
        live_spec, eng.summary(), actor_states=states, sim_time_s=90.0
    )
    assert len(ledger["moved_props"]) >= 1
    assert len(ledger["door_deltas"]) >= 1
    assert len(ledger["spawned_surface_items"]) >= 1
    assert any(p.prop_id.startswith("live_item_") for p in l2_spec.props)


def test_p3_3d_spatial_fields_wind_friction_smoke_and_concave_glare(flagship_bundle):
    spec = flagship_bundle[0].model_copy(deep=True)
    # 1. Add 3D doorway wind field on F0 only
    op_f0 = next(o for o in spec.structure.openings if "corridor_f0" in o.connects and "exterior" not in o.connects)
    ox, oy = op_f0.center_xy
    spec.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id="wind_f0_door",
            channel="wind_force",
            floor_index=0,
            host_unit_id=op_f0.opening_id,
            bounds_xyz=((ox - 0.8, oy - 0.8, 0.0), (ox + 0.8, oy + 0.8, 2.2)),
            active_window_s=(0.0, 20.0),
            params={"force_n": [0.0, 20.0, 0.0]},
        )
    )
    # 2. Add 2F wet friction patch (must NOT bleed to 1F at same XY!)
    corr_f1 = next(r for r in spec.structure.rooms if r.room_id == "corridor_f1")
    spec.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id="wet_f1_only",
            channel="surface_friction",
            floor_index=1,
            host_unit_id="corridor_f1",
            bounds_xyz=((8.0, 6.0, corr_f1.elevation_z - 0.08), (12.0, 7.5, corr_f1.elevation_z + 0.15)),
            params={"friction_static": 0.22, "friction_dynamic": 0.18},
        )
    )
    # 3. Add smoke source in f0_s2_pharmacy_lab (has closed_pushable door to corridor_f0)
    src_rm = next(r for r in spec.structure.rooms if r.room_id == "f0_s2_pharmacy_lab")
    spec.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id="smoke_src_pharma",
            channel="smoke_diffusion",
            floor_index=0,
            host_unit_id=src_rm.room_id,
            bounds_xyz=((src_rm.bounds_xy[0][0], src_rm.bounds_xy[0][1], 0.0), (src_rm.bounds_xy[1][0], src_rm.bounds_xy[1][1], 3.0)),
            params={"source_density": 0.90},
        )
    )

    # Test 3D wind field: inside F0 door vs outside F0 door vs F1 same XY
    sf = SpatialFieldEngine(spec)
    f_in, m_in = sf.sample_wind_force((ox, oy, 0.8), 5.0)
    f_out, m_out = sf.sample_wind_force((ox + 3.0, oy, 0.8), 5.0)
    f_up, m_up = sf.sample_wind_force((ox, oy, 3.8), 5.0)
    assert f_in[1] == 20.0 and len(m_in) == 1
    assert f_out == (0.0, 0.0, 0.0) and not m_out
    assert f_up == (0.0, 0.0, 0.0) and not m_up

    # Test floor-bound friction isolation: 2F wet vs 1F dry at same (10.0, 6.8)
    fric_f1 = sf.sample_surface_friction((10.0, 6.8, corr_f1.elevation_z), floor_index=1)
    fric_f0 = sf.sample_surface_friction((10.0, 6.8, 0.0), floor_index=0)
    assert fric_f1["friction_static"] == 0.22 and fric_f1["matched_field_id"] == "wet_f1_only"
    assert fric_f0["friction_static"] == 2.0 and fric_f0["matched_field_id"] is None

    # Test door-gated smoke diffusion: door closed (0 deg) vs open (75 deg) over 25s
    door_id = f"door_{src_rm.room_id}"
    sf_closed = SpatialFieldEngine(spec)
    sc_closed = SmokeDustController(spec)
    sf_open = SpatialFieldEngine(spec)
    sc_open = SmokeDustController(spec)
    for step_i in range(1, 101):
        t = step_i * 0.25
        sf_closed.step_smoke_diffusion(t, door_angles_deg={door_id: 0.0}, smoke_ctrl=sc_closed)
        sf_open.step_smoke_diffusion(t, door_angles_deg={door_id: 75.0}, smoke_ctrl=sc_open)
    c_closed = sf_closed.room_smoke_density["corridor_f0"]
    c_open = sf_open.room_smoke_density["corridor_f0"]
    assert c_open > c_closed * 4.0 and c_open > 0.20

    # Test concave exterior wall normal glare
    concave_room = RoomSpec(
        room_id="concave_test",
        room_type="clinic",
        bounds_xy=((0.0, 0.0), (6.0, 6.0)),
        polygon=[(0.0, 0.0), (6.0, 0.0), (6.0, 3.0), (3.0, 3.0), (3.0, 6.0), (0.0, 6.0)],
    )
    # Recessed exterior wall at x=3.0, y in [3..6] faces EAST (+X), NOT on outer bbox x=6.0!
    n_east = exterior_wall_outward_normal(concave_room, (3.0, 4.5))
    assert n_east is not None and normal_to_cardinal(*n_east) == "E"
    glare_field, glare_info = resolve_window_glare_field(spec, floor_index=0)
    assert glare_field.channel == "window_glare"
    assert glare_info["window_facing"] in ("N", "S", "E", "W")


def test_p4_natural_d7_no_relocation_and_batched_accounting(flagship_bundle):
    spec = flagship_bundle[0].model_copy(deep=True)
    # Target a 2F room above 1F
    target_f1 = next(r for r in spec.structure.rooms if r.floor_index == 1 and r.room_id.startswith("f1_s"))
    ev = DisasterEventSpec(
        event_id="d7_natural",
        kind="floor_slab_breach",
        target_room_id=target_f1.room_id,
        natural_in_place=True,
        select_loaded_slab_zone=True,
        batched_release=True,
        seed=77,
    )
    pre_spec, plan = plan_causal_disaster(spec, [ev], branch_suffix="L3_d7")
    sc = next(s for s in plan["structural_changes"] if s["kind"] == "floor_slab_breach")
    assert sc["natural_in_place"] is True
    assert sc["relocated_props_count"] == 0
    assert sc["original_props_released"] >= 1
    assert sc["volume_accounting_m3"]["gross_slab_m3"] > 0.0
    batches_seen = {p.attributes.get("bake_batch") for p in pre_spec.props if "bake_batch" in p.attributes}
    assert 0 in batches_seen and (1 in batches_seen or 3 in batches_seen)


def test_p4_obb_slanted_slab_void_recovery_and_l4_variants(flagship_bundle):
    spec = flagship_bundle[0].model_copy(deep=True)
    rm = next(r for r in spec.structure.rooms if r.room_id == "corridor_f0")
    cx, cy, fz = 10.0, 6.8, rm.elevation_z

    # Construct a 2.6m x 1.6m x 0.14m concrete slab tilted 36 deg around Y axis
    # One end rests on the floor near x=8.95, high end rises to z~1.65 at x=11.05
    theta = math.radians(-36.0)
    ct, st = math.cos(theta), math.sin(theta)
    # Row-vector Gf.Matrix4d for RotateY(theta) + Translate(cx, cy, fz + 0.88)
    tz = fz + 0.88
    bmat = [
        ct, 0.0, -st, 0.0,
        0.0, 1.0, 0.0, 0.0,
        st, 0.0, ct, 0.0,
        cx, cy, tz, 1.0,
    ]
    slab = ObjectGroundTruth(
        object_id="slanted_slab_test",
        prim_path="/World/Props/slanted_slab_test",
        asset_id="procedural/slab_debris",
        category="slab_debris",
        room_id=rm.room_id,
        pose_xyz=(cx, cy, tz),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        canonical_front_w=(1.0, 0.0, 0.0),
        aabb_min=(cx - 1.15, cy - 0.85, fz + 0.05),
        aabb_max=(cx + 1.15, cy + 0.85, fz + 1.72),
        physics_mode="static",
        attributes={"procedural": True, "size_xyz": [2.6, 1.6, 0.14], "baked_matrix": bmat},
    )
    manifest = _make_manifest(spec.meta.world_id, [slab])

    # Under the high end of the slanted slab (x = cx + 0.70, y = cy):
    # Naive AABB falsely marks it `blocked`, while OBB slice recovers real crawlable `low_clearance`!
    tier_aabb, _, hr_aabb = classify_point_3d(cx + 0.70, cy, fz, [slab], use_obb_slices=False)
    tier_obb, _, hr_obb = classify_point_3d(cx + 0.70, cy, fz, [slab], use_obb_slices=True)
    assert tier_aabb == "blocked" and hr_aabb == 0.0
    assert tier_obb == "low_clearance" and hr_obb >= 0.65

    voids = measure_void_pockets(spec, manifest, floor_index=0, resolution_m=0.20)
    assert voids["void_cells"] > 0 and voids["recovered_from_aabb_blocked"] > 0

    # Test DisasterWorld L4 frozen-geometry variants + continuous L2 evaluation
    cont = evaluate_continuous_l2_actors(
        spec,
        manifest,
        [{"actor_id": "nurse_0", "role": "nurse", "xyz": [cx + 0.70, cy, fz], "yaw_rad": 0.0, "activity": "ward_round"}],
    )
    assert cont[0]["source"] == "continuous_from_L2"
    assert cont[0]["l3_clearance_tier"] == "low_clearance"

    l4_vars = generate_frozen_l4_variants(spec, manifest, num_variants=3, survivors_per_variant=5, base_seed=7400)
    assert len(l4_vars) == 3
    for v in l4_vars:
        assert v["all_clearances_verified"] is True
        assert v["survivor_count"] == 5
        assert v["void_pocket_survivors"] >= 1


def test_p4_dual_stage_lifecycle_diff(tmp_path: Path, flagship_bundle):
    spec = flagship_bundle[0].model_copy(deep=True)
    cart = next(p for p in spec.props if p.attributes.get("resource_type") == "crash_cart")
    px, py, pz, pyaw = cart.pose_xyz_yaw

    def _write_bundle(folder: Path, s: WorldSpec, objs: list[ObjectGroundTruth]):
        folder.mkdir(parents=True, exist_ok=True)
        s.to_yaml(folder / "source_spec.yaml")
        _make_manifest(s.meta.world_id, objs).save(folder / "world_manifest.json")

    def _obj(oid, room_id, x, y, z, attrs=None):
        return ObjectGroundTruth(
            object_id=oid,
            prim_path=f"/World/Props/{oid}",
            asset_id="procedural/crash_cart",
            category="crash_cart",
            room_id=room_id,
            pose_xyz=(x, y, z),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            canonical_front_w=(1.0, 0.0, 0.0),
            aabb_min=(x - 0.3, y - 0.25, z),
            aabb_max=(x + 0.3, y + 0.25, z + 0.95),
            physics_mode="dynamic_pushable",
            attributes=dict(attrs or {}),
        )

    s1 = spec.model_copy(deep=True)
    s2 = spec.model_copy(deep=True)
    s2.meta.world_id = "m7_L2"
    s3 = spec.model_copy(deep=True)
    s3.meta.world_id = "m7_L3"

    _write_bundle(tmp_path / "L1", s1, [_obj(cart.prop_id, cart.room_id, px, py, pz)])
    # In L2: nurse moved the cart into corridor_f0
    _write_bundle(tmp_path / "L2", s2, [_obj(cart.prop_id, "corridor_f0", 10.0, 6.8, 0.0)])
    # In L3: disaster toppled/shifted the cart inside corridor_f0
    _write_bundle(tmp_path / "L3", s3, [_obj(cart.prop_id, "corridor_f0", 10.8, 7.2, 0.0, {"baked_tilt_deg": 78.0})])

    lc = diff_lifecycle(tmp_path / "L1", tmp_path / "L2", tmp_path / "L3", resolution_m=0.40)
    assert lc["L1_to_L2_changed_count"] == 1
    assert lc["L2_to_L3_changed_count"] == 1
    assert lc["daily_then_damaged_count"] == 1
