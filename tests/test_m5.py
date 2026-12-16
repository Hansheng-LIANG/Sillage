"""Unit tests for M5 P0-P4: core asset profiles, modular multi-floor buildings, routines, causal disasters, and 3D queries."""

from __future__ import annotations

from sillage.assets.profiles import (
    CATEGORY_PROFILES,
    build_core_profile_catalog,
    resolve_asset_profile,
)
from sillage.specs.structure import contains
from sillage.worldgen.compiler.geometry import outline, wall_segments
from sillage.worldgen.modular import (
    assemble_building,
    build_modular_world,
    diversity_metrics,
)
from sillage.worldgen.templates.residence import (
    apply_furnishing_delta,
    furnishing_delta,
)


def test_p0_core_asset_profiles():
    assert len(CATEGORY_PROFILES) >= 85
    shelf = resolve_asset_profile("bookshelf", (0.4, 1.3, 1.9))
    assert shelf.physics_role == "topple_prone"
    assert shelf.topple_susceptibility((0.4, 1.3, 1.9)) > 4.0
    glass_panel = resolve_asset_profile("panel", (1.2, 0.02, 1.0), {"material_hint": "glass"})
    assert glass_panel.material_class == "glass"
    assert glass_panel.breakable is True
    cat = build_core_profile_catalog(None)
    assert cat["category_count"] == len(CATEGORY_PROFILES)


def test_p0_geometry_multi_wall_gaps_and_seam_snapping():
    g = assemble_building("office_lab", num_floors=1, seed=101, topology="double_loaded")
    spec, _ = build_modular_world(g, state="normal")
    r0 = spec.structure.rooms[0]
    (x0, y0), (x1, y1) = r0.bounds_xy
    # Inject two wall gaps on the same room's south wall
    r0.attributes["damage"] = {
        "wall_gaps": [
            [0, y0, x0 + 0.4, x0 + 1.1, 0.2, 1.6],
            [0, y0, x0 + 1.8, x0 + 2.5, 0.2, 1.6],
        ]
    }
    segs = list(wall_segments(spec.structure))
    assert len(segs) > 0
    # Verify neither gap range is covered by a full-height wall segment on y=y0
    for owner, k, f, a, b, z, h in segs:
        if k == 0 and abs(f - y0) < 0.005 and z <= 0.3 and h >= 1.5:
            assert not (a <= x0 + 0.5 and b >= x0 + 1.0)
            assert not (a <= x0 + 1.9 and b >= x0 + 2.4)


def test_p1_multifloor_office_and_dorm_assembly_and_invariants():
    graphs = []
    for theme in ("office_lab", "dorm_apartment"):
        # 1x 3-floor flagship + 1x 2-floor flagship + 4x diverse single/multi-floor variants
        configs = [
            (3, 100, "double_loaded"),
            (2, 101, "L_corridor"),
            (1, 102, "double_loaded"),
            (1, 103, "L_corridor"),
            (1, 104, "single_loaded"),
            (2, 105, "single_loaded"),
        ]
        for nfloors, seed, topo in configs:
            g = assemble_building(theme, num_floors=nfloors, seed=seed, topology=topo)
            graphs.append(g)
            spec_n, meta_n = build_modular_world(g, state="normal")
            spec_c, meta_c = build_modular_world(g, state="cluttered")

            assert spec_n.meta.num_floors == nfloors
            assert len(spec_n.structure.floors) == nfloors
            assert meta_n["anchor_count"] >= nfloors * 4
            assert meta_n["views"] and meta_n["walk"]

            # Vertical stairwell alignment across all floors
            if nfloors >= 2:
                assert len(spec_n.structure.elevation_transitions) == nfloors - 1
                stair_rooms = [r for r in spec_n.structure.rooms if r.room_type == "stairwell"]
                assert len(stair_rooms) == nfloors
                assert len({r.bounds_xy for r in stair_rooms}) == 1

            # Non-overlapping rooms per floor
            for fl in range(nfloors):
                fl_rooms = [r for r in spec_n.structure.rooms if r.floor_index == fl]
                for i in range(len(fl_rooms)):
                    for j in range(i + 1, len(fl_rooms)):
                        a0, a1 = fl_rooms[i].bounds_xy
                        b0, b1 = fl_rooms[j].bounds_xy
                        # Skip L-polygon bbox vs tucked room; check only rectangular rooms
                        if fl_rooms[i].polygon or fl_rooms[j].polygon:
                            continue
                        ox = min(a1[0], b1[0]) - max(a0[0], b0[0])
                        oy = min(a1[1], b1[1]) - max(a0[1], b0[1])
                        assert not (ox > 0.02 and oy > 0.02), (
                            f"Overlap {fl_rooms[i].room_id} vs {fl_rooms[j].room_id}"
                        )

            # Every prop center stays inside its assigned room polygon
            rooms_by_id = {r.room_id: r for r in spec_c.structure.rooms}
            for p in spec_c.props:
                rm = rooms_by_id[p.room_id]
                px, py, pz, _ = p.pose_xyz_yaw
                assert contains(outline(rm), px, py), (
                    f"{p.prop_id} at ({px:.2f},{py:.2f}) outside {rm.room_id} {rm.bounds_xy}"
                )
                assert rm.elevation_z - 0.02 <= pz <= rm.elevation_z + rm.ceiling_height

            # Normal -> cluttered delta exact round-trip
            delta = furnishing_delta(spec_n, spec_c)
            assert len(delta["added"]) > 0
            rebuilt = apply_furnishing_delta(spec_n, delta)
            assert rebuilt.model_dump(mode="json") == spec_c.model_dump(mode="json")

    div = diversity_metrics(graphs)
    assert div["count"] == 12
    assert div["unique_fingerprints"] == 12
    assert div["mean_pairwise_dissimilarity"] > 0.65


def test_p2_routine_actors_multifloor_and_spatial_disturbances():
    from sillage.runtime.actors.routines import populate_routine_actors
    from sillage.runtime.disturbances.spatial import (
        DEFAULT_SPATIAL_DISTURBANCE_RECIPE,
        apply_spatial_disturbances,
    )

    g_office = assemble_building("office_lab", num_floors=3, seed=501, topology="double_loaded")
    spec_o, _ = build_modular_world(g_office, state="cluttered")
    spec_live, rsum = populate_routine_actors(spec_o, count=6, seed=7)
    assert rsum["actor_count"] == 6
    assert rsum["multifloor_actors"] >= 2
    assert len(spec_live.actors) == 6
    for actor in spec_live.actors:
        assert actor.role
        assert len(actor.routine) >= 3
        assert len(actor.waypoints_xyz) >= 4
        assert len(actor.waypoints_xy) == len(actor.waypoints_xyz)
        assert len(actor.dwell_by_wp) >= 2

    # Same spatial disturbance recipe applies cleanly to TWO completely different topologies
    g_dorm = assemble_building("dorm_apartment", num_floors=2, seed=602, topology="L_corridor")
    spec_d, _ = build_modular_world(g_dorm, state="cluttered")
    spec_o_dist, rep_o = apply_spatial_disturbances(spec_live, DEFAULT_SPATIAL_DISTURBANCE_RECIPE)
    spec_d_dist, rep_d = apply_spatial_disturbances(spec_d, DEFAULT_SPATIAL_DISTURBANCE_RECIPE)
    assert rep_o["rules_resolved"] == len(DEFAULT_SPATIAL_DISTURBANCE_RECIPE)
    assert rep_d["rules_resolved"] == len(DEFAULT_SPATIAL_DISTURBANCE_RECIPE)
    assert len(spec_o_dist.disturbances.smoke_dust) >= 1
    assert len(spec_d_dist.disturbances.smoke_dust) >= 1
    assert len(spec_o_dist.disturbances.lighting.flicker_rooms) >= 1
    assert len(spec_d_dist.disturbances.physics_forces) >= 2


def test_p3_causal_disaster_planner_d1_to_d6():
    from sillage.worldgen.damage.causal_planner import (
        DisasterEventSpec,
        plan_causal_disaster,
    )

    g = assemble_building("office_lab", num_floors=2, seed=501, topology="double_loaded")
    intact, _ = build_modular_world(g, state="cluttered")
    target_room = next(
        r.room_id for r in intact.structure.rooms if r.attributes.get("role") == "open_office"
    )

    cases = [
        ("D1_topple", DisasterEventSpec(event_id="d1", kind="earthquake", target_room_id=target_room, intensity=0.85)),
        ("D2_ceiling", DisasterEventSpec(event_id="d2", kind="ceiling_collapse", target_room_id=target_room)),
        ("D3_wall", DisasterEventSpec(event_id="d3", kind="wall_breach", target_room_id=target_room)),
        ("D4_slab", DisasterEventSpec(event_id="d4", kind="slanted_slab", target_room_id=target_room)),
        ("D5_mixed", DisasterEventSpec(event_id="d5", kind="mixed_disaster", target_room_id=target_room, include_secondary_hazards=True)),
        ("D6_drop", DisasterEventSpec(event_id="d6", kind="secondary_drop", target_room_id=target_room, include_secondary_drop=True)),
    ]
    for label, ev in cases:
        pre_spec, plan = plan_causal_disaster(intact, [ev], branch_suffix=label)
        assert plan["source_world_id"] == intact.meta.world_id
        assert len(plan["provenance"]) > 0
        if label == "D1_topple":
            mechs = {v["mechanism"] for v in plan["provenance"].values()}
            assert "toppled_by_shock" in mechs
            assert "released_from_support" in mechs
        elif label == "D2_ceiling":
            assert any(sc["kind"] == "ceiling_hole" for sc in plan["structural_changes"])
            assert any(v["mechanism"] == "ceiling_collapse_debris" for v in plan["provenance"].values())
        elif label == "D3_wall":
            assert any(sc["kind"] == "wall_breach" for sc in plan["structural_changes"])
            assert any(v["mechanism"] == "wall_breach_debris" for v in plan["provenance"].values())
        elif label == "D4_slab":
            assert any(v["mechanism"] == "slanted_slab_collapse" for v in plan["provenance"].values())
        elif label == "D5_mixed":
            assert len(plan["secondary_hazards"]) >= 2
            assert len(pre_spec.disturbances.smoke_dust) >= 2
            assert len(pre_spec.disturbances.lighting.flicker_rooms) >= 2
        elif label == "D6_drop":
            assert len(plan["metastable_drops"]) == 2
            assert any(p.attributes.get("secondary_drop") for p in pre_spec.props)


def test_p4_3d_traversability_and_offline_before_after_diff(tmp_path):
    from sillage.queries.offline import OfflineWorldQuery, diff_worlds
    from sillage.specs.manifest import ObjectGroundTruth, RoomTopologyNode, WorldManifest
    from sillage.verification.scale_qa import generate_m5_html_report
    from sillage.worldgen.navigation.traversability3d import classify_point_3d

    g = assemble_building("office_lab", num_floors=1, seed=504, topology="double_loaded")
    intact, _ = build_modular_world(g, state="normal")

    def _mock_compile(spec, folder):
        folder.mkdir(parents=True, exist_ok=True)
        spec.to_yaml(folder / "source_spec.yaml")
        objs = []
        for p in spec.props:
            px, py, pz, _ = p.pose_xyz_yaw
            sx, sy, sz = p.attributes.get("size_xyz", [0.4, 0.4, 0.4])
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
                    aabb_min=(px - sx * 0.5, py - sy * 0.5, pz),
                    aabb_max=(px + sx * 0.5, py + sy * 0.5, pz + sz),
                    attributes=dict(p.attributes),
                )
            )
        manifest = WorldManifest(
            world_id=spec.meta.world_id,
            spec_sha256="test",
            compiled_at="2026-12-14",
            bounds_min=(0.0, 0.0, 0.0),
            bounds_max=(20.0, 15.0, 3.2),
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

    intact_dir = tmp_path / "intact"
    damaged_dir = tmp_path / "damaged"
    _mock_compile(intact, intact_dir)

    # Create a damaged branch with: (1) low step-over rubble, (2) overhead slanted slab bridge, (3) pushable crate
    damaged = intact.model_copy(deep=True)
    damaged.meta.world_id = intact.meta.world_id + "_d4"
    corr = next(r for r in damaged.structure.rooms if r.room_type == "corridor")
    (cx0, cy0), (cx1, cy1) = corr.bounds_xy
    cy_mid = 0.5 * (cy0 + cy1)
    from sillage.specs.world_spec import PropSpec

    damaged.props.extend(
        [
            PropSpec(
                prop_id="step_rubble",
                room_id=corr.room_id,
                category="rubble",
                placement="explicit",
                pose_xyz_yaw=(cx0 + 3.0, cy_mid, 0.0, 0.0),
                physics_mode="static",
                attributes={"size_xyz": [0.4, 0.4, 0.14], "provenance": {"mechanism": "wall_breach_debris"}},
            ),
            PropSpec(
                prop_id="bridge_slab",
                room_id=corr.room_id,
                category="slab_debris",
                placement="explicit",
                pose_xyz_yaw=(cx0 + 6.0, cy_mid, 0.95, 0.0),
                physics_mode="static",
                attributes={"size_xyz": [1.2, 1.0, 0.14], "provenance": {"mechanism": "slanted_slab_collapse"}},
            ),
            PropSpec(
                prop_id="push_crate",
                room_id=corr.room_id,
                category="box",
                placement="explicit",
                pose_xyz_yaw=(cx0 + 9.0, cy_mid, 0.0, 0.0),
                physics_mode="dynamic_pushable",
                mass_kg=5.0,
                attributes={"size_xyz": [0.5, 0.5, 0.65], "mass_kg": 5.0},
            ),
        ]
    )
    _mock_compile(damaged, damaged_dir)

    q = OfflineWorldQuery(damaged_dir)
    assert classify_point_3d(cx0 + 3.0, cy_mid, 0.0, q.manifest.objects)[0] == "step_over"
    assert classify_point_3d(cx0 + 6.0, cy_mid, 0.0, q.manifest.objects)[0] == "low_clearance"
    assert classify_point_3d(cx0 + 9.0, cy_mid, 0.0, q.manifest.objects)[0] == "pushable_block"

    p_res = q.path_3d((cx0 + 1.0, cy_mid), (cx1 - 1.0, cy_mid), floor_index=0)
    assert p_res["reachable_with_push_clear"] is True

    diff = diff_worlds(intact_dir, damaged_dir)
    assert diff["status_counts"]["spawned_debris"] == 2
    assert diff["status_counts"]["spawned_object"] == 1
    assert diff["traversability_3d_delta"]["floor_0"]["new_step_over_cells"] > 0
    assert diff["traversability_3d_delta"]["floor_0"]["new_low_clearance_cells"] > 0

    out_html = generate_m5_html_report(
        tmp_path / "report.html",
        title="M5 Test Report",
        sections=[{"heading": "Summary", "badges": [("All Pass", True)], "rows": [{"k": "v"}]}],
    )
    assert out_html.exists() and "M5 Test Report" in out_html.read_text()
