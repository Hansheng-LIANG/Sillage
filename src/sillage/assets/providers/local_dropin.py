"""Drop-in provider for locally acquired .glb / .obj / .usd meshes."""

from __future__ import annotations

import shutil
from pathlib import Path

from .base import AssetProvider, RawAssetBundle, RawAssetRequest


class DropInMeshProvider(AssetProvider):
    """Wraps any local mesh file so it flows through the same physics QA ingest pipeline."""

    name = "gen3d"

    def __init__(self, source_name: str = "gen3d"):
        self.name = source_name

    def fetch(self, request: RawAssetRequest, out_dir: Path) -> RawAssetBundle:
        mesh_src = request.metadata.get("input_path")
        if not mesh_src:
            raise ValueError("DropInMeshProvider requires metadata['input_path']")
        src = Path(mesh_src).resolve()
        if not src.is_file():
            raise FileNotFoundError(src)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / src.name
        if dst.resolve() != src:
            shutil.copy2(src, dst)
        return RawAssetBundle(
            source=self.name,
            category=request.category,
            mesh_path=dst,
            asset_name=request.asset_name or src.stem,
            prompt=request.prompt,
            target_height_m=request.target_height_m,
            target_size_xyz=request.target_size_xyz,
            front_axis=request.front_axis,
            up_axis=request.metadata.get("up_axis"),
            metadata={**request.metadata, "original_path": str(src)},
        )
