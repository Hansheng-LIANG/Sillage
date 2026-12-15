"""M8 unit tests verifying full 6-theme parity with the M7 hospital vertical-deepening standard."""

from __future__ import annotations

import math

import pytest

from sillage.runtime.actors.behavior_system import (
    BehaviorEngine,
    attach_simlife_behaviors,
    run_offline_simlife,
)
from sillage.specs.manifest import ObjectGroundTruth, WorldManifest
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    plan_causal_disaster,
)
from sillage.worldgen.damage.survivor_variants import (
    evaluate_continuous_l2_actors,
    generate_frozen_l4_variants,
)
from sillage.worldgen.modular.building_v2 import build_v2_building
from sillage.worldgen.modular.furniture_groups import (
    ALL_GROUP_RECIPES,
    ROLE_TO_RECIPE,
)
from sillage.worldgen.modular.program_planner import (
    ALL_BUILDING_THEMES,
    default_shell_for_theme,
    plan_building_program,
    score_empty_shell_themes,
)


@pytest.fixture(scope="module")
def all_six_v2_bundles() -> dict[str, tuple]:
    return {
        theme: build_v2_building(theme=theme, seed=8101, reverse_infer_from_shell=True)
        for theme in ALL_BUILDING_THEMES
    }


def _manifest_from_spec(spec) -> WorldManifest:
    objs: list[ObjectGroundTruth] = []
    for p in spec.props:
        if not p.pose_xyz_yaw:
            continue
        x, y, z, _ = p.pose_xyz_yaw
        sz = p.attributes.get("size_xyz", [0.5, 0.5, 0.8])
        hx, hy, hz = float(sz[0]) * 0.5, float(sz[1]) * 0.5, float(sz[2])
        objs.append(
            ObjectGroundTruth(
                object_id=p.prop_id,
                prim_path=f"/World/Props/{p.prop_id}",
                asset_id=p.asset_id or f"procedural/{p.category}",
                category=p.category,
                room_id=p.room_id,
                pose_xyz=(float(x), float(y), float(z)),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                canonical_front_w=(1.0, 0.0, 0.0),
                aabb_min=(float(x - hx), float(y - hy), float(z)),
                aabb_max=(float(x + hx), float(y + hy), float(z + hz)),
                physics_mode=p.physics_mode,
                attributes=dict(p.attributes),
            )
        )
    return WorldManifest(
        world_id=spec.meta.world_id,
        seed=spec.meta.seed,
        spec_sha256="test_sha",
        compiled_at="2026-01-01T00:00:00Z",
        world_usda="world.usda",
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(22.0, 15.0, 12.0),
        objects=objs,
        anchors=[],
        actors=[],
    )


def test_all_six_canonical_shells_reverse_infer_exact_theme() -> None:
    """Every canonical empty shell uniquely reverse-infers its exact theme with clear margin."""
    assert len(ALL_BUILDING_THEMES) == 6
    for theme in ALL_BUILDING_THEMES:
        shell = default_shell_for_theme(theme)
        scores = score_empty_shell_themes(shell)
        ranked = sorted(scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
        top_theme, top_meta = ranked[0]
        runner_up_theme, runner_meta = ranked[1]
        assert top_theme == theme, (
            f"Shell for {theme} inferred {top_theme} ({top_meta['score']}) "
            f"instead of {theme} ({scores[theme]['score']})"
        )
        assert top_meta["score"] - runner_meta["score"] >= 0.05, (
            f"Thin margin for {theme}: {top_meta['score']} vs {runner_up_theme}={runner_meta['score']}"
        )
        plan = plan_building_program(shell, theme=None, seed=8001)
        assert plan.mode == "reverse_inferred"
        assert plan.inferred_theme == theme
        assert len(plan.floors) == shell.num_floors


@pytest.mark.parametrize("theme", ALL_BUILDING_THEMES)
def test_build_v2_building_parity_across_all_six_themes(theme: str, all_six_v2_bundles) -> None:
    """All 6 themes produce irregular polygons, 3-layer topology, receptacles, and movable resources."""
    spec, meta = all_six_v2_bundles[theme]
    assert spec.meta.theme == theme
    assert meta["program_plan"]["mode"] == "reverse_inferred"
    assert meta["program_plan"]["inferred_theme"] == theme
    assert len(meta["irregular_room_ids"]) >= 1
    assert len(spec.props) >= 30

    for fl_key, fl_rep in meta["topology_reports"].items():
        assert fl_rep["south_wing"]["all_corridor_access_satisfied"], f"{theme} {fl_key} south"
        assert fl_rep["north_wing"]["all_corridor_access_satisfied"], f"{theme} {fl_key} north"

    supported = [p for p in spec.props if p.parent_prop_id is not None]
    floor_standing = [p for p in spec.props if p.parent_prop_id is None]
    assert len(supported) >= 6, f"{theme} should have receptacle-supported small objects"
    assert any(p.group_id is not None for p in floor_standing)

    movables = [r for r in meta["resources"] if r.get("movable_by_actor")]
    assert len(movables) >= 2, f"{theme} needs >= 2 movable resources, got {movables}"

    if theme == "retail_mall":
        assert meta["shell"]["has_atrium"] is True
        assert any(r.room_id.startswith("atrium_well_f") for r in spec.structure.rooms)
    elif theme == "dorm_apartment":
        assert meta["shell"]["has_elevator"] is False
        assert len(spec.structure.elevators) == 0
    elif theme == "warehouse_factory":
        assert meta["shell"]["ceiling_height_m"] >= 4.2
        assert spec.structure.elevators[0].kind == "freight"
    else:
        assert len(spec.structure.elevators) == 1


def test_all_36_room_roles_have_dedicated_recipes_and_distinct_fingerprints(all_six_v2_bundles) -> None:
    """All 36 room roles map to dedicated recipes and all 6 themes yield distinct layered hashes."""
    assert len(ROLE_TO_RECIPE) >= 36
    assert len(ALL_GROUP_RECIPES) >= 36

    fps = {theme: meta["layered_fingerprints"] for theme, (_, meta) in all_six_v2_bundles.items()}
    assert len({fp["program_hash"] for fp in fps.values()}) == 6
    assert len({fp["furniture_group_hash"] for fp in fps.values()}) == 6
    assert len({fp["style_hash"] for fp in fps.values()}) == 6


@pytest.mark.parametrize("theme", ALL_BUILDING_THEMES)
def test_simlife_l2_snapshot_and_causal_branch_all_six_themes(theme: str, all_six_v2_bundles) -> None:
    """Full offline L1 -> L2 (SimLife + 5 side effects + contention) -> L3 (0 relocation) -> L4 chain."""
    l1_spec = all_six_v2_bundles[theme][0].model_copy(deep=True)
    live_spec, attach_meta = attach_simlife_behaviors(l1_spec, theme=theme, num_actors=6, seed=8301)
    assert attach_meta["profiles_attached"] == 6
    assert attach_meta["contended_cart_id"] is not None

    res = run_offline_simlife(live_spec, duration_s=180.0, dt=0.5, snapshot_at_s=90.0)
    summary = res["summary"]
    assert summary["activities_logged"] >= 10, f"{theme}: too few activities {summary['activities_logged']}"
    assert summary["contentions"] >= 1, f"{theme}: expected resource contention"
    assert len(summary["moved_props"]) >= 1, f"{theme}: expected movable prop relocation"
    assert len(summary["light_overrides"]) >= 1, f"{theme}: expected lighting circuit changes"
    assert len(summary["dynamic_spills"]) >= 1, f"{theme}: expected dynamic spills"
    assert any(not s["active"] for s in summary["dynamic_spills"].values()), f"{theme}: expected spill cleanup"

    # Deterministic midpoint restore check
    mid_snap = res["midpoint_snapshot"]
    assert mid_snap is not None
    beh2 = BehaviorEngine(live_spec)
    beh2.restore(mid_snap["behavior"])
    assert beh2.snapshot() == mid_snap["behavior"]
    for st in res["actor_states"].values():
        assert math.isfinite(st["x"]) and math.isfinite(st["y"]) and math.isfinite(st["z"])

    # Export L2 snapshot -> plan L3 causal disaster (natural in-place, zero relocation) -> L4 variants
    l2_spec = res["l2_spec"]
    ledger = res["ledger"]
    assert len(ledger["actor_snapshots"]) == 6
    assert len(ledger["moved_props"]) >= 1

    target_f1 = next(r for r in l2_spec.structure.rooms if r.floor_index == 1 and r.room_id.startswith("f1_s"))
    ev = DisasterEventSpec(
        event_id=f"{theme}_d7_natural",
        kind="floor_slab_breach",
        target_room_id=target_f1.room_id,
        natural_in_place=True,
        select_loaded_slab_zone=True,
        batched_release=True,
        seed=8401,
    )
    l3_spec, plan_rep = plan_causal_disaster(l2_spec, [ev], branch_suffix="L3_natural_d7")
    sc = next(s for s in plan_rep["structural_changes"] if s["kind"] == "floor_slab_breach")
    assert sc["natural_in_place"] is True
    assert sc["relocated_props_count"] == 0, f"{theme}: D7 must not relocate props"
    assert sc["original_props_released"] >= 1
    assert sc["volume_accounting_m3"]["gross_slab_m3"] > 0.0
    batches_seen = {p.attributes.get("bake_batch") for p in l3_spec.props if "bake_batch" in p.attributes}
    assert 0 in batches_seen and (1 in batches_seen or 3 in batches_seen)

    manifest = _manifest_from_spec(l3_spec)
    cont_occ = evaluate_continuous_l2_actors(l3_spec, manifest, ledger["actor_snapshots"])
    assert len(cont_occ) == 6
    assert all(c["source"] == "continuous_from_L2" for c in cont_occ)

    variants = generate_frozen_l4_variants(
        l3_spec, manifest, num_variants=3, survivors_per_variant=5, base_seed=8501
    )
    assert len(variants) == 3
    for v in variants:
        assert v["all_clearances_verified"] is True
        assert v["survivor_count"] == 5
