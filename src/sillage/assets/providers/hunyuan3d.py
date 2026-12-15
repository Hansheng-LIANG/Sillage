"""Hunyuan3D 2.0 provider supporting a local HTTP API server.

Connects to a locally hosted Hunyuan3D 2.0 server (`scripts/server/serve_hunyuan3d.sh`)
for both image-to-3D and text-to-3D generation, producing GLB meshes ready for
the unified physics QA ingest pipeline (`sillage.assets.ingest`).
"""

from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from .base import AssetProvider, RawAssetBundle, RawAssetRequest


def _slug(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return clean[:48] or "asset"


class Hunyuan3DProvider(AssetProvider):
    """HTTP client for local Hunyuan3D 2.0 inference server."""

    name = "gen3d"

    def __init__(
        self,
        base_url: str | None = None,
        timeout_s: float = 300.0,
        texture: bool = True,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.5,
        octree_resolution: int = 256,
        face_count: int = 20000,
    ):
        self.base_url = (
            base_url or os.environ.get("HUNYUAN3D_URL", "http://127.0.0.1:8081")
        ).rstrip("/")
        self.timeout_s = float(timeout_s)
        self.texture = bool(texture)
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = float(guidance_scale)
        self.octree_resolution = int(octree_resolution)
        self.face_count = int(face_count)

    def health_check(self) -> dict[str, Any]:
        """Check whether the local Hunyuan3D 2.0 service is reachable."""
        for endpoint in ("/health", "/"):
            try:
                resp = requests.get(f"{self.base_url}{endpoint}", timeout=5.0)
                if resp.status_code < 500:
                    return {"ok": True, "url": self.base_url, "status_code": resp.status_code}
            except requests.RequestException as exc:
                last_err = str(exc)
        return {"ok": False, "url": self.base_url, "error": last_err}

    def fetch(self, request: RawAssetRequest, out_dir: Path) -> RawAssetBundle:
        if not request.prompt and not request.image_path:
            raise ValueError("Hunyuan3DProvider requires either `prompt` or `image_path`")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "seed": int(request.seed),
            "texture": bool(request.metadata.get("texture", self.texture)),
            "num_inference_steps": int(
                request.metadata.get("num_inference_steps", self.num_inference_steps)
            ),
            "guidance_scale": float(
                request.metadata.get("guidance_scale", self.guidance_scale)
            ),
            "octree_resolution": int(
                request.metadata.get("octree_resolution", self.octree_resolution)
            ),
            "face_count": int(request.metadata.get("face_count", self.face_count)),
            "type": "glb",
        }
        if request.prompt:
            payload["text"] = request.prompt
        if request.image_path:
            img_bytes = Path(request.image_path).read_bytes()
            payload["image"] = base64.b64encode(img_bytes).decode("ascii")

        t0 = time.monotonic()
        resp = requests.post(
            f"{self.base_url}/generate",
            json=payload,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        elapsed_s = time.monotonic() - t0

        stem = request.asset_name or _slug(
            request.prompt or (request.image_path.stem if request.image_path else request.category)
        )
        mesh_path = out_dir / f"{stem}.glb"
        mesh_path.write_bytes(resp.content)

        return RawAssetBundle(
            source="gen3d",
            category=request.category,
            mesh_path=mesh_path,
            asset_name=stem,
            prompt=request.prompt,
            target_height_m=request.target_height_m,
            target_size_xyz=request.target_size_xyz,
            front_axis=request.front_axis,
            up_axis="Y",
            metadata={
                **request.metadata,
                "generator": "hunyuan3d_2.0",
                "server_url": self.base_url,
                "seed": int(request.seed),
                "texture": payload["texture"],
                "generation_time_s": round(elapsed_s, 3),
            },
        )
