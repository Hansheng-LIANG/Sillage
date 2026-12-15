"""Unit tests for M6 Horizontal Expansion (P0-P4): multi-cutout slabs, elevators, 6 themes x 6 topologies,
Hunyuan3D specialty asset resolver, D7/D8 cross-floor disasters, multi-floor 3D connectivity & 36-world matrix.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from sillage.assets.profiles import CATEGORY_PROFILES, resolve_asset_profile
from sillage.assets.specialty import SpecialtyAssetResolver, load_specialty_catalog
from sillage.queries.offline import OfflineWorldQuery, diff_worlds
from sillage.runtime.actors.routines import populate_routine_actors
from sillage.runtime.disturbances.spatial import (
    DEFAULT_SPATIAL_DISTURBANCE_RECIPE,
    apply_spatial_disturbances,
)
from sillage.runtime.elevators.controller import ElevatorController
from sillage.specs.manifest import ObjectGroundTruth, RoomTopologyNode, WorldManifest
from sillage.verification.scale_qa import generate_m6_filterable_gallery
from sillage.worldgen.compiler.geometry import subtract_cutouts_xy
from sillage.worldgen.damage.causal_planner import DisasterEventSpec, plan_causal_disaster
from sillage.worldgen.modular import assemble_building, build_modular_world, diversity_metrics
from sillage.worldgen.modular.assembler import TOPOLOGIES
from sillage.worldgen.navigation.traversability3d import analyze_multifloor_connectivity
from sillage.worldgen.templates.residence import apply_furnishing_delta, furnishing_delta


def _mock_compile(spec, folder: Path) -> WorldManifest:
    folder.mkdir(parents=True, exist_ok=True)
    spec.to_yaml(folder / "source_spec.yaml")
    objs = []
    for p in spec.props:
        if p.pose_xyz_yaw is None:
            continue
        px, py, pz, _ = p.pose_xyz_yaw
        sx, sy, sz = p.attributes.get("size_xyz", [0.5, 0.5, 0.6])
        objs.append(
            ObjectGroundTruth(
                object_id=p.prop_id,
                prim_path=f"/World/Props/{p.prop_id}",
                asset_id=p.asset_id or "procedural",
                category=p.category,
                room_id=p.room_id,
                physics_mode=p.physics_mode,
                pose_xyz=(px, py, pz),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                yaw_rad=0.0,
                canonical_front_w=(1.0, 0.0, 0.0),
                aabb_min=(px - sx / 2, py - sy / 2, pz),
                aabb_max=(px + sx / 2, py + sy / 2, pz + sz),
                attributes=dict(p.attributes),
            )
        )
    manifest = WorldManifest(
        world_id=spec.meta.world_id,
        spec_sha256="test",
        compiled_at="2026-12-15",
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(25.0, 20.0, 10.0),
        rooms=[
            RoomTopologyNode(
                room_id=r.room_id,
                room_type=r.room_type,
                floor_index=r.floor_index,
                elevation_z=r.elevation_z,
                bounds_xy=r.bounds_xy,
                spawn_point_xyz=(
                    0.5 * (r.bounds_xy[0][0] + r.bounds_xy[1][0]),
                    0.5 * (r.bounds_xy[0][1] + r.bounds_xy[1][1]),
                    r.elevation_z,
                ),
            )
            for r in spec.structure.rooms
        ],
        objects=objs,
    )
    manifest.save(folder / "world_manifest.json")
    return manifest


def test_m6_p0_multi_cutout_subtraction_and_specialty_resolver():
    # Two disjoint cutouts inside a 10x8 slab -> exact area conservation & zero overlap
    cuts = [((2.0, 2.0), (4.0, 5.0)), ((6.0, 3.0), (8.0, 6.0))]
    rects = subtract_cutouts_xy(((0.0, 0.0), (10.0, 8.0)), cuts)
    total_area = sum((x1 - x0) * (y1 - y0) for (x0, y0), (x1, y1) in rects)
    expected = 10.0 * 8.0 - (2.0 * 3.0) - (2.0 * 3.0)
    assert abs(total_area - expected) < 1e-4
    # No two output rects overlap
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            (a0, b0), (a1, b1) = rects[i]
            (c0, d0), (c1, d1) = rects[j]
            assert min(a1, c1) - max(a0, c0) <= 1e-4 or min(b1, d1) - max(b0, d0) <= 1e-4

    # Specialty asset catalog & 3-tier offline resolver
    catalog = load_specialty_catalog(Path("configs/m6/specialty_assets.yaml"))
    assert len(catalog) == 16
    assert "wheelchair" in CATEGORY_PROFILES and "pallet_jack" in CATEGORY_PROFILES
    assert resolve_asset_profile("vending_machine", (0.96, 0.80, 1.88)).breakable is True

    resolver = SpecialtyAssetResolver(registry=None, hunyuan_provider=None)
    res = resolver.resolve(catalog[0], allow_generate=False)
    assert res.tier == "procedural_fallback"
    assert res.profile["category"] == catalog[0].category


def test_m6_p1_six_topologies_elevator_runtime_and_snapshot_restore():
    # Build 3-floor retail mall with open atrium + elevator core
    g = assemble_building(
        "retail_mall",
        num_floors=3,
        seed=6501,
        topology="atrium_loop",
        vertical_core="stairs_and_elevator",
    )
    spec, meta = build_modular_world(g, state="cluttered")
    assert len(spec.structure.elevators) == 1
    assert any(r.attributes.get("floor_cutouts") for r in spec.structure.rooms if r.floor_index == 1)
    assert any(r.attributes.get("ceiling_cutouts") for r in spec.structure.rooms if r.floor_index == 0)

    # Exercise ElevatorController state machine & exact snapshot/restore
    ctrl = ElevatorController(spec, auto_patrol=True)
    ctrl.request_floor("elev_main", 2)
    snap = None
    ref_t30 = None
    for tick in range(1800):  # 30s at 60 Hz
        ctrl.step(None, tick / 60.0)
        if tick == 900:
            snap = ctrl.snapshot()
        if tick == 1500:
            ref_t30 = dict(ctrl.telemetry["elev_main"])
    assert ctrl.telemetry["elev_main"]["trips_completed"] >= 2
    assert snap is not None and ref_t30 is not None
    ctrl.restore(snap, stage=None)
    for tick in range(901, 1501):
        ctrl.step(None, tick / 60.0)
    assert abs(ctrl.telemetry["elev_main"]["z"] - ref_t30["z"]) < 1e-6

    # Multi-floor routines on atrium + elevator + atrium/chimney disturbances
    live_spec, rsum = populate_routine_actors(spec, count=6, seed=77, allow_multifloor=True)
    assert rsum["actor_count"] == 6 and rsum["multifloor_actors"] >= 3
    m6_recipe = list(DEFAULT_SPATIAL_DISTURBANCE_RECIPE) + [
        {"rule_id": "atrium_glare", "kind": "atrium_skylight_glare"},
        {"rule_id": "shaft_smoke", "kind": "shaft_chimney_smoke"},
    ]
    dist_spec, drep = apply_spatial_disturbances(live_spec, m6_recipe)
    assert drep["rules_resolved"] >= 6
    assert any("shaft_smoke" in z.zone_id for z in dist_spec.disturbances.smoke_dust)


def test_m6_p2_and_p4_world_matrix_36_unique_worlds():
    entries = yaml.safe_load(Path("configs/m6/world_matrix.yaml").read_text())["matrix"]
    assert len(entries) == 36
    graphs = []
    for e in entries:
        g = assemble_building(
            e["theme"],
            num_floors=e["num_floors"],
            seed=e["seed"],
            style_id=e.get("style_id"),
            topology=e["topology"],
            vertical_core=e.get("vertical_core", "stairs_only"),
            building_id=e["world_id"],
        )
        graphs.append(g)
        if e.get("flagship"):
            sn, _ = build_modular_world(g, state="normal")
            sc, _ = build_modular_world(g, state="cluttered")
            rebuilt = apply_furnishing_delta(sn, furnishing_delta(sn, sc))
            assert len(rebuilt.props) == len(sc.props)
    dm = diversity_metrics(graphs)
    assert dm["unique_fingerprints"] == 36
    assert dm["unique_ratio"] == 1.0
    assert len(dm["themes"]) == 6
    assert len(dm["topologies"]) == 6
    assert len(dm["styles"]) == 12
    assert dm["mean_pairwise_dissimilarity"] >= 0.90


def test_m6_p3_d7_cross_floor_breach_and_d8_vertical_core_block(tmp_path: Path):
    g = assemble_building(
        "hospital_clinic",
        num_floors=3,
        seed=6301,
        topology="T_junction",
        vertical_core="stairs_and_elevator",
    )
    intact, _ = build_modular_world(g, state="cluttered")
    f1_ward = next(r.room_id for r in intact.structure.rooms if r.floor_index == 1 and r.room_type != "corridor")

    # D7: cross-floor slab breach cuts hole in F1 floor & F0 ceiling and releases upper props
    d7_spec, d7_plan = plan_causal_disaster(
        intact,
        [DisasterEventSpec(event_id="ev_d7", kind="floor_slab_breach", target_room_id=f1_ward, intensity=0.85, seed=1)],
    )
    assert any(s["kind"] == "floor_slab_breach" for s in d7_plan["structural_changes"])
    u_rm = next(r for r in d7_spec.structure.rooms if r.room_id == f1_ward)
    assert any(fc["kind"] == "breach_hole" for fc in u_rm.attributes.get("floor_cutouts", []))

    # D8: vertical core blockage blocks F0 stairwell & jams elevator half-open -> offline connectivity degrades
    stair_f0 = next(r.room_id for r in intact.structure.rooms if r.room_type == "stairwell" and r.floor_index == 0)
    d8_spec, d8_plan = plan_causal_disaster(
        intact,
        [DisasterEventSpec(event_id="ev_d8", kind="vertical_core_blocked", target_room_id=stair_f0, intensity=0.9, seed=2)],
    )
    assert d8_spec.structure.elevators[0].fault_mode == "jammed_half_open"
    # Lower D8 stairwell rubble to floor elevation for offline 3D occupancy check
    for p in d8_spec.props:
        if p.prop_id.startswith("d8_stair_rubble") and p.pose_xyz_yaw is not None:
            p.pose_xyz_yaw = (p.pose_xyz_yaw[0], p.pose_xyz_yaw[1], 0.0, p.pose_xyz_yaw[3])

    intact_dir = tmp_path / "intact"
    d8_dir = tmp_path / "d8"
    _mock_compile(intact, intact_dir)
    _mock_compile(d8_spec, d8_dir)
    diff = diff_worlds(intact_dir, d8_dir)
    assert diff["multifloor_connectivity_before"]["connectivity_status"] == "full"
    assert diff["multifloor_connectivity_after"]["connectivity_status"] == "isolated_upper_floors"

    html_out = generate_m6_filterable_gallery(
        tmp_path / "m6_gallery.html",
        title="M6 Test Gallery",
        summary_badges=[("36/36", True)],
        cards=[{"title": "w1", "kind": "matrix", "theme": "hospital_clinic", "topology": "T_junction"}],
    )
    assert html_out.exists() and "data-theme='hospital_clinic'" in html_out.read_text()
