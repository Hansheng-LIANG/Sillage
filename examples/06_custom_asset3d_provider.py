#!/usr/bin/env python3
"""Example 06: Registering a custom `Asset3DProvider` plugin + strict Physics Ingest QA Gate."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from sillage.assets.providers.base import RawAssetBundle
from sillage.assets.registry import AssetRegistry
from sillage.authoring.importers.photo_reconstruct import reconstruct_world_from_photos
from sillage.providers import Asset3DProvider, LLMProvider, default_provider_registry
from sillage.worldgen.indoor_compiler import compile_indoor_world


class CustomProcedural3DProvider(Asset3DProvider):
    """Example custom Image-to-3D provider emitting a Y-up .obj mesh for the Physics Ingest QA Gate."""

    name = "custom_img2mesh"

    def health_check(self) -> dict[str, Any]:
        return {"ok": True, "provider": self.name}

    def generate(
        self,
        *,
        category: str,
        out_dir: Path,
        prompt: str | None = None,
        image_path: Path | None = None,
        asset_name: str | None = None,
        target_height_m: float | None = None,
        target_size_xyz: tuple[float, float, float] | None = None,
        seed: int = 42,
    ) -> RawAssetBundle:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = asset_name or category
        obj_path = out_dir / f"{stem}.obj"
        # Intentionally offset Y-up unit cube to prove the QA gate normalizes Y->Z & bottom-center=0
        obj_path.write_text(
            "\n".join(
                [
                    "v -0.5 1.0 -0.5", "v 0.5 1.0 -0.5", "v 0.5 1.0 0.5", "v -0.5 1.0 0.5",
                    "v -0.5 2.0 -0.5", "v 0.5 2.0 -0.5", "v 0.5 2.0 0.5", "v -0.5 2.0 0.5",
                    "f 1 3 2", "f 1 4 3", "f 5 6 7", "f 5 7 8",
                    "f 1 2 6", "f 1 6 5", "f 3 4 8", "f 3 8 7",
                    "f 1 5 8", "f 1 8 4", "f 2 3 7", "f 2 7 6",
                ]
            ),
            encoding="utf-8",
        )
        return RawAssetBundle(
            source="custom_3d",
            category=category,
            mesh_path=obj_path,
            asset_name=stem,
            prompt=prompt,
            target_height_m=target_height_m,
            target_size_xyz=target_size_xyz,
            up_axis="Y",
        )


class _StubVLM(LLMProvider):
    name = "stub_vlm"

    def health_check(self) -> dict[str, Any]:
        return {"ok": True}

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return json.dumps(
            {
                "room_name": "custom_photo_studio",
                "room_type": "office",
                "theme": "office_lab",
                "room_size_xyz": [5.2, 4.4, 3.0],
                "floor_material": "wood_floor",
                "wall_material": "painted_plaster_wall",
                "lighting_kelvin": 4200.0,
                "lighting_intensity": 7600.0,
                "clutter_level": "lived_in",
                "door_wall": "S",
                "window_wall": "N",
                "objects": [
                    {
                        "object_id": "hero_console_table",
                        "category": "table",
                        "description": "custom sculpted console table",
                        "size_xyz": [1.4, 0.7, 0.78],
                        "pose_xy_yaw": [2.6, 2.5, 0.0],
                        "is_signature_object": True,
                        "source_photo_index": 0,
                        "bbox_norm": [0.25, 0.35, 0.75, 0.85],
                    }
                ],
            }
        )


def main() -> None:
    reg = default_provider_registry()
    reg.register_asset3d("custom_img2mesh", CustomProcedural3DProvider)
    provider3d = reg.get_asset3d("custom_img2mesh")

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        photo = tdir / "room_photo.jpg"
        Image.new("RGB", (320, 240), (190, 175, 155)).save(photo)

        spec, rep = reconstruct_world_from_photos(
            [photo],
            _StubVLM(),
            asset3d_provider=provider3d,
            cache_dir=tdir / "cache",
            world_id="ex06_custom_r2s",
        )
        manifest = compile_indoor_world(spec, registry=AssetRegistry([]), output_dir=tdir / "world")
        ga = rep["stage23"]["generated_3d_assets"][0]
        assert ga["qa_passed"] and abs(ga["bottom_z_after_norm"]) <= 1e-4
        print(
            f"[Example 06 OK] ingested={ga['asset_id']} bottom_z={ga['bottom_z_after_norm']} "
            f"support_surfaces={len(ga['support_surfaces'])} compiled_objects={len(manifest.objects)}"
        )


if __name__ == "__main__":
    main()
