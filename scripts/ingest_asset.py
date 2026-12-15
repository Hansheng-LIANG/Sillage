#!/usr/bin/env python3
"""Ingest a 3D mesh (from local Hunyuan3D 2.0 server or local .glb/.obj/.usd) into AssetRegistry.

Examples:
  # Drop-in mesh
  python3 scripts/server/ingest_asset.py \
      --input /path/to/monitor.glb --category medical_monitor --height-m 1.45

  # Generate via local Hunyuan3D 2.0 API server (local GPU server)
  python3 scripts/server/ingest_asset.py \
      --provider hunyuan3d --prompt "modern hospital vital signs monitor on wheeled stand" \
      --category medical_monitor --height-m 1.45 --asset-name vital_monitor_01
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from sillage.assets.ingest import ingest_asset
from sillage.assets.providers import (
    DropInMeshProvider,
    Hunyuan3DProvider,
    RawAssetRequest,
)


def main():
    p = argparse.ArgumentParser(description="Ingest a 3D asset through physics QA into AssetRegistry.")
    p.add_argument("--provider", choices=["dropin", "hunyuan3d"], default="dropin")
    p.add_argument("--input", type=Path, help="Local .glb/.obj/.usd file (for dropin).")
    p.add_argument("--prompt", type=str, help="Text prompt (for hunyuan3d).")
    p.add_argument("--image", type=Path, help="Reference image (for hunyuan3d image-to-3D).")
    p.add_argument("--category", type=str, required=True)
    p.add_argument("--asset-name", type=str, default=None)
    p.add_argument("--height-m", type=float, default=None)
    p.add_argument("--size-xyz", type=float, nargs=3, default=None)
    p.add_argument("--front-axis", type=str, default="+Y")
    p.add_argument("--front-yaw-deg", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hunyuan3d-url", type=str, default=None)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--registry", type=Path, default=None)
    args = p.parse_args()

    data_root = Path(
        os.environ.get(
            "DATA_INFRA_ROOT",
            str(Path.home() / ".cache" / "sillage" / "assets"),
        )
    )
    out_root = args.out_root or (data_root / "assets" / "gen3d")
    registry_path = args.registry or (data_root / "assets" / "registry" / "asset_index.json")

    raw_dir = out_root / "_raw_staging"
    req = RawAssetRequest(
        category=args.category,
        asset_name=args.asset_name,
        prompt=args.prompt,
        image_path=args.image,
        target_height_m=args.height_m,
        target_size_xyz=tuple(args.size_xyz) if args.size_xyz else None,
        front_axis=args.front_axis,
        seed=args.seed,
        metadata={"input_path": str(args.input)} if args.input else {},
    )

    if args.provider == "hunyuan3d":
        provider = Hunyuan3DProvider(base_url=args.hunyuan3d_url)
    else:
        provider = DropInMeshProvider(source_name="gen3d")

    bundle = provider.fetch(req, raw_dir)
    entry = ingest_asset(
        bundle,
        out_root,
        registry_path=registry_path,
        front_yaw_deg=args.front_yaw_deg,
    )
    print(json.dumps({"asset_id": entry.asset_id, "usd_path": entry.usd_path, "extra": entry.extra}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
