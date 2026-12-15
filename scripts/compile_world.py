#!/usr/bin/env python3
"""Compile one or a batch of WorldSpecs into 5-layer OpenUSD World Bundles (+ optional PhysX settle & previews).

Examples:
  # Single YAML spec
  $ISAAC_SIM_PATH/python.sh scripts/server/compile_world.py \
      --spec configs/default_indoor_demo.yaml --verify

  # Parametric batch across all 4 themes & topologies (single Isaac Sim session!)
  $ISAAC_SIM_PATH/python.sh scripts/server/compile_world.py \
      --generate 8 --verify
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from sillage.assets.registry import AssetRegistry
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.layout_generator import (
    DisturbancePreset,
    ThemeType,
    TopologyType,
    generate_indoor_world_spec,
)

THEMES: tuple[ThemeType, ...] = (
    "residential",
    "office_corridor",
    "warehouse",
    "commercial",
    "clinic",
)
TOPOLOGIES: tuple[TopologyType, ...] = (
    "apartment_suite",
    "office_floor",
    "warehouse_complex",
    "commercial_mall",
    "clinic_wing",
    "multi_story_building",
    "linear",
    "L_turn",
    "T_junction",
    "cross_hub",
)
PRESETS: tuple[DisturbancePreset, ...] = (
    "clean",
    "backlight",
    "smoke_haze",
    "physics_stress",
    "hard_mixed",
)


def main() -> None:
    root = Path(
        os.environ.get(
            "DATA_INFRA_ROOT",
            str(Path.home() / ".cache" / "sillage" / "assets"),
        )
    )
    p = argparse.ArgumentParser(
        description="Compile single or batch WorldSpecs into OpenUSD World Bundles."
    )
    p.add_argument(
        "--spec", type=Path, default=None, help="Path to a single WorldSpec YAML."
    )
    p.add_argument(
        "--specs-dir",
        type=Path,
        default=None,
        help="Directory of WorldSpec YAMLs to compile.",
    )
    p.add_argument(
        "--generate",
        type=int,
        default=0,
        help="Generate & compile N parametric diverse worlds.",
    )
    p.add_argument(
        "--seed-start", type=int, default=100, help="Starting seed for --generate."
    )
    p.add_argument(
        "--prefix",
        type=str,
        default="proc_indoor",
        help="World ID prefix for --generate.",
    )
    p.add_argument(
        "--theme", type=str, default="auto", help="Theme or 'auto' to cycle all themes."
    )
    p.add_argument(
        "--topology",
        type=str,
        default="auto",
        help="Topology/archetype or 'auto' to cycle.",
    )
    p.add_argument(
        "--num-floors", type=int, default=1, help="Number of stacked floors (1-3)."
    )
    p.add_argument(
        "--disturbance",
        type=str,
        default="auto",
        help="Preset or 'auto' to cycle presets.",
    )
    p.add_argument(
        "--num-props", type=int, default=14, help="Number of props per generated world."
    )
    p.add_argument(
        "--num-actors",
        type=int,
        default=2,
        help="Number of dynamic pedestrians per generated world.",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Run 1s PhysX settle check + render 4 preview PNGs.",
    )
    p.add_argument(
        "--registry",
        type=Path,
        default=root / "assets" / "registry" / "asset_index.json",
        help="Path to asset_index.json.",
    )
    p.add_argument(
        "--rebuild-registry",
        action="store_true",
        help="Force rescan of local asset libraries.",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=root / "worlds",
        help="Parent output directory.",
    )
    args = p.parse_args()

    if args.rebuild_registry or not args.registry.is_file():
        print(
            f"[INFO] Building AssetRegistry from {root} -> {args.registry}", flush=True
        )
        reg = AssetRegistry.build(data_infra_root=root, save_path=args.registry)
    else:
        print(f"[INFO] Loading AssetRegistry from {args.registry}", flush=True)
        reg = AssetRegistry.load(args.registry)

    specs: list[WorldSpec] = []
    if args.spec is not None:
        specs.append(WorldSpec.from_yaml(args.spec))
    if args.specs_dir is not None:
        for yp in sorted(args.specs_dir.glob("*.yaml")):
            specs.append(WorldSpec.from_yaml(yp))
    for i in range(args.generate):
        seed = args.seed_start + i
        theme = THEMES[i % len(THEMES)] if args.theme == "auto" else args.theme  # type: ignore[assignment]
        topo = (
            TOPOLOGIES[i % len(TOPOLOGIES)]
            if args.topology == "auto"
            else args.topology
        )  # type: ignore[assignment]
        preset = (
            PRESETS[i % len(PRESETS)]
            if args.disturbance == "auto"
            else args.disturbance
        )  # type: ignore[assignment]
        specs.append(
            generate_indoor_world_spec(
                world_id=f"{args.prefix}_{seed:04d}",
                seed=seed,
                theme=theme,
                topology=topo,
                include_stairs=(i % 2 == 0),
                num_floors=args.num_floors,
                num_props=args.num_props,
                num_actors=args.num_actors,
                disturbance_preset=preset,
            )
        )

    if not specs:
        raise SystemExit("[ERROR] Provide --spec, --specs-dir, or --generate N.")

    from isaacsim import SimulationApp

    sim_app = SimulationApp({"headless": True, "multi_gpu": False})
    failed = False
    results: list[dict] = []
    try:
        from sillage.worldgen.indoor_compiler import compile_indoor_world
        from sillage.worldgen.verifier import verify_and_preview_world

        for idx, spec in enumerate(specs, 1):
            world_dir = args.out_root / spec.meta.world_id
            print(
                f"[{idx}/{len(specs)}] Compiling '{spec.meta.world_id}' "
                f"(theme={spec.meta.theme}, tags={spec.meta.tags}) -> {world_dir}",
                flush=True,
            )
            if world_dir.exists():
                raise FileExistsError(world_dir)
            manifest = compile_indoor_world(spec, reg, world_dir)
            entry = {
                "world_id": manifest.world_id,
                "rooms": len(manifest.rooms),
                "objects": len(manifest.objects),
                "connectivity_ratio": manifest.verification.connectivity_ratio,
            }
            if args.verify:
                vrep = verify_and_preview_world(world_dir)
                entry.update(vrep)
                failed |= vrep["physx_settle_passed"] is False
                print(
                    f"    [VERIFY] settle={vrep['physx_settle_passed']} "
                    f"max_drift={vrep['max_object_drift_m']:.4f}m "
                    f"previews={len(vrep['preview_paths'])}",
                    flush=True,
                )
            results.append(entry)

        summary_path = args.out_root / "compile_batch_summary.json"
        summary_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[SUMMARY] Batch complete: {len(results)} worlds -> {summary_path}",
            flush=True,
        )
    except Exception:
        failed = True
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        sim_app.close()
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
