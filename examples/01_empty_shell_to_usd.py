"""Example 01: Reverse-infer a building program from an empty shell and compile to OpenUSD (Tier 0 / Tier 1)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from sillage.worldgen.modular import (
    ALL_BUILDING_THEMES,
    build_v2_building,
    default_shell_for_theme,
    plan_building_program,
)


def main(out_dir: Path = Path("outputs/example_01_hospital")) -> None:
    # 1. Start purely from an empty geometric building shell (no theme label given)
    shell = default_shell_for_theme("hospital_clinic")
    program = plan_building_program(shell, theme=None, seed=8101)
    print(f"[01] Empty shell ({shell.footprint_length_m}m x {shell.footprint_depth_m}m x {shell.num_floors}F)")
    print(f"     Reverse-inferred theme: {program.inferred_theme} (mode={program.mode}, style={program.style_id})")

    # 2. Build the complete 3-floor modular world (irregular wing partition + 36-role furniture groups)
    spec, meta = build_v2_building(theme="hospital_clinic", seed=8101, reverse_infer_from_shell=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec.to_yaml(out_dir / "source_spec.yaml")
    (out_dir / "modular_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"     Built {len(spec.structure.rooms)} rooms ({len(meta['irregular_room_ids'])} irregular polygons), "
        f"{len(spec.props)} props, {len(meta['secondary_groups_placed'])} large-room secondary groups."
    )
    print(f"     Layered fingerprints: {meta['layered_fingerprints']}")

    # 3. If OpenUSD (usd-core) is installed (Tier 1), compile the 5-layer OpenUSD bundle directly!
    if importlib.util.find_spec("pxr") is not None:
        import shutil

        from sillage.assets.registry import AssetRegistry
        from sillage.worldgen.indoor_compiler import compile_indoor_world

        usd_dir = out_dir / "usd_bundle"
        if usd_dir.exists():
            shutil.rmtree(usd_dir)
        manifest = compile_indoor_world(spec, AssetRegistry([]), usd_dir)
        print(f"     [Tier 1] Compiled 5-layer OpenUSD bundle -> {usd_dir / 'world.usda'} ({len(manifest.objects)} objects)")
    else:
        print("     [Tier 0] Saved YAML spec. Install `pip install -e '.[usd]'` to compile 5-layer OpenUSD.")

    print(f"     Supported themes ({len(ALL_BUILDING_THEMES)}): {', '.join(ALL_BUILDING_THEMES)}")


if __name__ == "__main__":
    main()
