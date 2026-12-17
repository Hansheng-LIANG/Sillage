"""Example 09: Build a 20-Story Mixed-Use Setback Skyscraper with OpenUSD Active-Floor Streaming."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from sillage.assets.registry import AssetRegistry
from sillage.worldgen.compiler.streaming import ActiveFloorStreamer, compile_streaming_tower
from sillage.worldgen.modular.skyscraper import build_skyscraper


def main() -> None:
    spec, meta = build_skyscraper(num_floors=20, seed=9200, dressing="rich")
    print(
        f"[Skyscraper] {spec.meta.world_id}: {meta['num_floors']}F, height={meta['total_height_m']}m, "
        f"rooms={meta['rooms_count']}, props={meta['props_count']}, "
        f"elevator_banks={len(meta['elevator_banks'])}, stair_cores={meta['stairwell_cores']}"
    )

    try:
        from pxr import Usd
    except ImportError:
        print("pxr not installed; skipping Tier 1 OpenUSD payload compilation.")
        return

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "skyscraper_20f"
        idx = compile_streaming_tower(spec, AssetRegistry([]), out_dir)
        stage = Usd.Stage.Open(idx["world_usd"], Usd.Stage.LoadNone)
        streamer = ActiveFloorStreamer(stage, num_floors=20, half_window=1)
        for target_fl in (0, 9, 19):
            res = streamer.update_focus_floor(target_fl)
            print(f"  focus floor={target_fl:2d} -> resident payloads={res['resident']} (<=3 of 20)")
        print(json.dumps({"world_usd": idx["world_usd"], "payload_floors": idx["num_floors"]}, indent=2))


if __name__ == "__main__":
    main()
