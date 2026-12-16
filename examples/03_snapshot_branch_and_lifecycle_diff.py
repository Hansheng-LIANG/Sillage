"""Example 03: Branch a zero-relocation causal disaster (L3) from an L2 snapshot and run L1->L2->L3 lifecycle diff."""

from __future__ import annotations

import json
from pathlib import Path

from sillage.cli import _compile_or_write_spec
from sillage.queries.offline import diff_lifecycle
from sillage.runtime.actors.behavior_system import (
    attach_simlife_behaviors,
    run_offline_simlife,
)
from sillage.specs.manifest import WorldManifest
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    plan_causal_disaster,
)
from sillage.worldgen.damage.survivor_variants import (
    evaluate_continuous_l2_actors,
    generate_frozen_l4_variants,
)
from sillage.worldgen.modular import build_v2_building


def main(out_dir: Path = Path("outputs/example_03_causal_branch")) -> None:
    l1_dir = out_dir / "L1_intact"
    l2_dir = out_dir / "L2_snapshot"
    l3_dir = out_dir / "L3_natural_d7"

    # 1. L1 intact world (Hotel/Residence)
    l1_spec, _ = build_v2_building(theme="hotel_residence", seed=8301, reverse_infer_from_shell=True)
    _compile_or_write_spec(l1_spec, l1_dir, procedural_only=True, spec_only=True, overwrite=True)

    # 2. L2 evolved live snapshot
    live_spec, _ = attach_simlife_behaviors(l1_spec, theme="hotel_residence", num_actors=6, seed=8301)
    sim_res = run_offline_simlife(live_spec, duration_s=120.0, dt=0.5, snapshot_at_s=60.0)
    l2_spec = sim_res["l2_spec"]
    _compile_or_write_spec(l2_spec, l2_dir, procedural_only=True, spec_only=True, overwrite=True)

    # 3. L3 snapshot-branched natural-in-place D7 floor breach (0 relocation cheat) + corridor slanted slab
    upper_f1 = next(r for r in l2_spec.structure.rooms if r.floor_index == 1 and r.room_id.startswith("f1_s"))
    events = [
        DisasterEventSpec(
            event_id="hotel_natural_d7",
            kind="floor_slab_breach",
            target_room_id=upper_f1.room_id,
            natural_in_place=True,
            select_loaded_slab_zone=True,
            batched_release=True,
            seed=8401,
        ),
        DisasterEventSpec(
            event_id="hotel_corridor_slab",
            kind="slanted_slab",
            target_room_id="corridor_f0",
            batched_release=True,
            seed=8402,
        ),
    ]
    l3_spec, plan_rep = plan_causal_disaster(l2_spec, events, branch_suffix="L3_natural_d7")
    _compile_or_write_spec(l3_spec, l3_dir, procedural_only=True, spec_only=True, overwrite=True)
    sc = next(s for s in plan_rep["structural_changes"] if s["kind"] == "floor_slab_breach")
    print(
        f"[03] Branched L3 natural D7 on {sc['upper_room_id']} -> {sc['lower_room_id']}: "
        f"relocated={sc['relocated_props_count']} (strict 0), "
        f"released_original_props={sc['original_props_released']}"
    )

    # 4. Zero-simulator dual-stage lifecycle diff (L1 -> L2 -> L3) + L4 survivor variants
    lc = diff_lifecycle(l1_dir, l2_dir, l3_dir)
    print(
        f"     Lifecycle diff: L1->L2 changed={lc['L1_to_L2_changed_count']}, "
        f"L2->L3 changed={lc['L2_to_L3_changed_count']}"
    )

    manifest = WorldManifest.load(l3_dir / "world_manifest.json")
    cont_l2 = evaluate_continuous_l2_actors(l3_spec, manifest, sim_res["ledger"]["actor_snapshots"])
    l4_vars = generate_frozen_l4_variants(l3_spec, manifest, num_variants=3, survivors_per_variant=5, base_seed=8500)
    print(
        f"     Continuous L2 occupants={len(cont_l2)}, "
        f"Frozen L4 variants={len(l4_vars)} (all_verified={all(v['all_clearances_verified'] for v in l4_vars)})"
    )
    (l3_dir / "lifecycle_diff.json").write_text(json.dumps(lc, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
