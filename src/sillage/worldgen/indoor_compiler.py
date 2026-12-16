"""OpenUSD 5-layer Indoor World Compiler (Code-as-World M1).

Compiles a typed `WorldSpec` into an OpenUSD World Bundle:
  worlds/<world_id>/
    ├── world.usda                     (non-destructive SubLayer root)
    ├── 01_architecture.usd            (floors, cutout walls, ajar/pushable doors, 20cm stairs, PBR)
    ├── 02_interactive_props.usd       (GRScenes/Isaac USD props w/ unit+upAxis+floor normalization)
    ├── 03_dynamic_actors.usd          (Isaac People USD characters w/ waypoint metadata)
    ├── 04_disturbance_env.usda        (HDRI DomeLight, low-angle backlight sun, ceiling lights, curtain, smoke)
    ├── 05_physics_overrides.usda      (low-friction wet patches + runtime force metadata)
    ├── world_spec.yaml
    └── world_manifest.json            (compile-time exact 3D GT + topology + verification hook)

Must be executed with an OpenUSD-enabled Python (e.g. Isaac Sim 5.1.0 `python.sh`).
"""

from __future__ import annotations

import hashlib
import os
import random
import time
from pathlib import Path

from pxr import Usd, UsdGeom

from sillage.assets.collision_builder import inspect_objects
from sillage.assets.registry import AssetRegistry
from sillage.specs.manifest import (
    VerificationReport,
    WorldManifest,
)
from sillage.specs.world_spec import (
    WorldSpec,
)

from .compiler.actors import _build_actors_layer
from .compiler.architecture import _build_architecture_layer
from .compiler.environment import _build_disturbance_env_layer
from .compiler.geometry import components
from .compiler.physics import _build_physics_overrides_layer
from .compiler.props import _build_props_layer


def register_grscenes_mdl_paths() -> None:
    """Register GRScenes KooPbr.mdl directories in Omniverse MDL search paths if running inside Kit."""
    from sillage.config import grscenes_dir

    raw = os.environ.get("GRSCENES_MDL_PATHS", "")
    if not raw:
        root = grscenes_dir()
        if root is None:
            return
        raw = f"{root}/commercial_scenes/Materials:{root}/home_scenes/Materials"
    paths = [p for p in raw.split(":") if p and Path(p).is_dir()]
    if not paths:
        return
    try:
        import carb.settings  # type: ignore[import-not-found]

        settings = carb.settings.get_settings()
        for key in (
            "/app/renderer/mdl/userSearchPaths",
            "/rtx/mdltranslator/userSearchPaths",
        ):
            existing = list(settings.get(key) or [])
            merged = list(dict.fromkeys(existing + paths))
            settings.set(key, merged)
    except Exception:
        pass


def compile_indoor_world(
    spec: WorldSpec,
    registry: AssetRegistry,
    output_dir: str | Path,
    *,
    parent: str | Path | None = None,
    scenario_seed: int | None = None,
) -> WorldManifest:
    """Compile a WorldSpec into a self-contained 5-layer OpenUSD World Bundle."""
    register_grscenes_mdl_paths()
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    spec.to_yaml(out / "source_spec.yaml")
    spec = spec.model_copy(deep=True)
    rng = random.Random(spec.meta.seed)

    layer_files = {
        "01": out / "01_architecture.usd",
        "02": out / "02_interactive_props.usd",
        "03": out / "03_dynamic_actors.usd",
        "04": out / "04_disturbance_env.usda",
        "05": out / "05_physics_overrides.usda",
    }

    if parent is None:
        rooms_topo, bmin, bmax = _build_architecture_layer(
            spec, registry, layer_files["01"]
        )
        gt_objects = _build_props_layer(spec, registry, layer_files["02"], rng)
    else:
        import shutil

        parent = Path(parent)
        original = WorldSpec.from_yaml(parent / "world_spec.yaml")
        if original.structure != spec.structure or original.props != spec.props:
            raise ValueError("Scenario cannot change the building or furniture")
        previous = WorldManifest.load(parent / "world_manifest.json")
        rooms_topo, bmin, bmax = (
            previous.rooms,
            previous.bounds_min,
            previous.bounds_max,
        )
        gt_objects = previous.objects
        for key in ("01", "02"):
            shutil.copyfile(parent / layer_files[key].name, layer_files[key])
        for prop in original.props:
            if "sign" in prop.attributes:
                texture = prop.prop_id + ".png"
                shutil.copyfile(parent / texture, out / texture)
    dynamic_seed = spec.meta.seed if scenario_seed is None else scenario_seed
    _build_actors_layer(
        spec, registry, layer_files["03"], random.Random(dynamic_seed + 30003)
    )
    _build_disturbance_env_layer(
        spec, registry, layer_files["04"], random.Random(dynamic_seed + 40004)
    )
    _build_physics_overrides_layer(spec, layer_files["05"], seed=dynamic_seed)

    # Compose non-destructive OpenUSD root layer (strongest opinion first)
    root_path = out / "world.usda"
    if root_path.exists():
        root_path.unlink()
    root_stage = Usd.Stage.CreateNew(str(root_path))
    UsdGeom.SetStageUpAxis(root_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(root_stage, 1.0)
    UsdGeom.Xform.Define(root_stage, "/World")
    root_stage.SetDefaultPrim(root_stage.GetPrimAtPath("/World"))
    root_stage.GetRootLayer().subLayerPaths = [
        "./05_physics_overrides.usda",
        "./04_disturbance_env.usda",
        "./03_dynamic_actors.usd",
        "./02_interactive_props.usd",
        "./01_architecture.usd",
    ]
    root_stage.GetRootLayer().Save()

    inspect_objects(root_stage, gt_objects, spec)
    if parent is None:
        from .compiler.placement import check_explicit_overlaps, separate

        if "auto_resolve" in spec.meta.tags:
            separate(root_stage, gt_objects, spec)
            inspect_objects(root_stage, gt_objects, spec)
        check_explicit_overlaps(gt_objects, spec)
    from .navigation.occupancy import resolve_paths

    resolve_paths(root_stage, spec, rooms_topo, out)
    for layer in root_stage.GetLayerStack():
        if layer.dirty and layer.identifier.endswith("03_dynamic_actors.usd"):
            layer.Save()
    spec_yaml_path = out / "world_spec.yaml"
    spec.to_yaml(spec_yaml_path)
    spec_sha = hashlib.sha256(spec_yaml_path.read_bytes()).hexdigest()

    from sillage.specs.manifest import infer_geometry_stage

    manifest = WorldManifest(
        world_id=spec.meta.world_id,
        schema_version=spec.meta.schema_version,
        spec_sha256=spec_sha,
        compiled_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        geometry_stage=infer_geometry_stage(spec, gt_objects),
        usd_root="world.usda",
        bounds_min=tuple(round(v, 3) for v in bmin),
        bounds_max=tuple(round(v, 3) for v in bmax),
        rooms=rooms_topo,
        components=components(rooms_topo),
        objects=gt_objects,
        verification=VerificationReport(
            physx_settle_passed=None,
            connectivity_ratio=max(map(len, components(rooms_topo))) / len(rooms_topo),
        ),
    )
    manifest.save(out / "world_manifest.json")
    return manifest
