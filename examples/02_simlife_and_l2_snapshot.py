"""Example 02: Run robot-free SimLife autonomous living behaviors and export an L2 snapshot."""

from __future__ import annotations

import json
from pathlib import Path

from sillage.runtime.actors.behavior_system import (
    BehaviorEngine,
    attach_simlife_behaviors,
    run_offline_simlife,
)
from sillage.worldgen.modular import build_v2_building


def main(out_dir: Path = Path("outputs/example_02_simlife")) -> None:
    l1_spec, _ = build_v2_building(theme="office_lab", seed=8201, reverse_infer_from_shell=True)
    live_spec, attach_meta = attach_simlife_behaviors(l1_spec, theme="office_lab", num_actors=6, seed=8201)
    print(f"[02] Attached {attach_meta['profiles_attached']} SimLife actors for theme={attach_meta['theme']}")
    print(f"     Contended primary resource: {attach_meta['contended_cart_id']} ({attach_meta['primary_resource_type']})")

    # Run 120s autonomous daily living (Tier 0 pure Python, zero GPU)
    res = run_offline_simlife(live_spec, duration_s=120.0, dt=0.5, snapshot_at_s=60.0)
    s = res["summary"]
    print(
        f"     Activities={s['activities_logged']}, Contentions={s['contentions']}, "
        f"MovedProps={len(s['moved_props'])}, SurfaceItems={len(s['spawned_surface_items'])}, "
        f"LightOverrides={len(s['light_overrides'])}, Spills={len(s['dynamic_spills'])}"
    )

    # Verify exact snapshot/restore round-trip at t=60s
    beh2 = BehaviorEngine(live_spec)
    beh2.restore(res["midpoint_snapshot"]["behavior"])
    assert beh2.snapshot() == res["midpoint_snapshot"]["behavior"]
    print("     Midpoint t=60s snapshot/restore exactness: PASS")

    # Save self-contained L2 WorldSpec + L1->L2 change ledger
    l2_dir = out_dir / "L2_snapshot"
    l2_dir.mkdir(parents=True, exist_ok=True)
    res["l2_spec"].to_yaml(l2_dir / "source_spec.yaml")
    (l2_dir / "l1_to_l2_ledger.json").write_text(
        json.dumps(res["ledger"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"     Exported L2 snapshot & ledger -> {l2_dir}")


if __name__ == "__main__":
    main()
