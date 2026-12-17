"""Unified command-line interface for Sillage (Tier 0 pure Python, Tier 1 OpenUSD, Tier 2 Isaac Sim)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from sillage.config import default_assets_dir
from sillage.queries.offline import OfflineWorldQuery, diff_lifecycle
from sillage.runtime.actors.behavior_system import (
    attach_simlife_behaviors,
    run_offline_simlife,
)
from sillage.runtime.actors.living_entropy import apply_living_entropy
from sillage.specs.manifest import (
    ObjectGroundTruth,
    WorldManifest,
    infer_geometry_stage,
    rotation_from_row_matrix4d,
)
from sillage.specs.world_spec import (
    ActorSpec,
    DisturbanceSpec,
    SpatialFieldSpec,
    StructureSpec,
    WorldSpec,
)
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    plan_causal_disaster,
)
from sillage.worldgen.damage.hazard_dag import (
    apply_hazard_dag_to_spec,
    default_cascading_dag,
)
from sillage.worldgen.damage.survivor_variants import (
    evaluate_continuous_l2_actors,
    generate_frozen_l4_variants,
)
from sillage.worldgen.modular.building_v2 import build_v2_building
from sillage.worldgen.modular.hospital_flagship import (
    compute_world_layered_fingerprints,
)
from sillage.worldgen.modular.program_planner import (
    ALL_BUILDING_THEMES,
    EmptyShellSpec,
    default_shell_for_theme,
    plan_building_program,
)
from sillage.worldgen.modular.skyscraper import build_skyscraper
from sillage.worldgen.navigation.traversability3d import measure_void_pockets


def _has_pxr() -> bool:
    return importlib.util.find_spec("pxr") is not None


def _load_spec(path: str | Path) -> WorldSpec:
    p = Path(path)
    if p.is_dir():
        cand = p / "source_spec.yaml"
        p = cand if cand.is_file() else (p / "world_spec.yaml")
    return WorldSpec.from_yaml(p)


def _guard_output_dir(
    out_dir: Path,
    *,
    protected_inputs: Sequence[Path] = (),
    overwrite: bool = False,
) -> None:
    """Validate that `out_dir` is safe to write without destroying user or input files."""
    out_res = out_dir.resolve()
    if out_res == out_res.parent or out_res == Path.home().resolve():
        raise ValueError(f"Refusing to write build output to unsafe root directory: {out_dir}")

    for inp in protected_inputs:
        inp_res = inp.resolve()
        inp_dir = inp_res.parent if inp_res.is_file() else inp_res
        if out_res == inp_dir or out_res in inp_dir.parents or inp_dir in out_res.parents:
            raise ValueError(
                f"Refusing to write output directory {out_dir}: path overlaps input {inp}"
            )

    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {out_dir}. Pass --overwrite to replace managed artifacts."
            )


_MANAGED_BUNDLE_FILES: frozenset[str] = frozenset(
    {
        "world.usda",
        "01_architecture.usd",
        "02_interactive_props.usd",
        "03_dynamic_actors.usd",
        "04_disturbance_env.usda",
        "05_physics_overrides.usda",
        "00_tower_shell_proxy.usd",
        "00_tower_vertical_cores.usd",
        "floors",
        "tower_streaming_index.json",
        "world_spec.yaml",
        "source_spec.yaml",
        "world_manifest.json",
        "causal_damage_manifest.json",
        "disaster_plan.json",
        "lifecycle_diff.json",
        "l4_variants.json",
        "l1_to_l2_ledger.json",
        "simlife_summary.json",
        "modular_meta.json",
        "simlife_meta.json",
        "scenario.json",
        ".sillage_managed.json",
    }
)


def _merge_staged_dir(stage_dir: Path, out_dir: Path) -> None:
    """Atomically swap managed bundle artifacts from `stage_dir` into `out_dir`, removing stale managed files while preserving unrelated user files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Record exact set of managed files produced in this build
    new_managed = sorted(item.name for item in stage_dir.iterdir())
    (stage_dir / ".sillage_managed.json").write_text(
        json.dumps({"managed_files": new_managed}, indent=2), encoding="utf-8"
    )
    new_managed_set = set(new_managed) | {".sillage_managed.json"}

    # Determine previously managed files (union of known bundle files + prior manifest)
    stale_candidates = set(_MANAGED_BUNDLE_FILES)
    prev_manifest = out_dir / ".sillage_managed.json"
    if prev_manifest.is_file():
        try:
            prev_data = json.loads(prev_manifest.read_text(encoding="utf-8"))
            stale_candidates.update(prev_data.get("managed_files", []))
        except Exception:
            pass

    for stale_name in stale_candidates - new_managed_set:
        stale_path = out_dir / stale_name
        if stale_path.exists():
            if stale_path.is_dir() and not stale_path.is_symlink():
                shutil.rmtree(stale_path)
            else:
                stale_path.unlink()

    for item in stage_dir.iterdir():
        dst = out_dir / item.name
        if dst.exists():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.move(str(item), str(dst))


def _offline_manifest_from_spec(spec: WorldSpec) -> WorldManifest:
    objs: list[ObjectGroundTruth] = []
    for prop in spec.props:
        if not prop.pose_xyz_yaw:
            continue
        x, y, z, yaw_raw = prop.pose_xyz_yaw
        x, y, z, yaw = float(x), float(y), float(z), float(yaw_raw)
        sz = prop.attributes.get("size_xyz", [0.5, 0.5, 0.8])
        sx, sy, sz_h = float(sz[0]), float(sz[1]), float(sz[2])
        bmat = prop.attributes.get("baked_matrix")
        if bmat and len(bmat) == 16:
            quat, front = rotation_from_row_matrix4d(bmat)
            r0 = (float(bmat[0]), float(bmat[1]), float(bmat[2]))
            r1 = (float(bmat[4]), float(bmat[5]), float(bmat[6]))
            r2 = (float(bmat[8]), float(bmat[9]), float(bmat[10]))
            tx, ty, tz = float(bmat[12]), float(bmat[13]), float(bmat[14])
            pose_xyz = (round(tx, 4), round(ty, 4), round(tz, 4))
            is_proc = bool(prop.attributes.get("procedural"))
            z_lo, z_hi = (-sz_h * 0.5, sz_h * 0.5) if is_proc else (0.0, sz_h)
            xs_c, ys_c, zs_c = [], [], []
            for lx in (-sx * 0.5, sx * 0.5):
                for ly in (-sy * 0.5, sy * 0.5):
                    for lz in (z_lo, z_hi):
                        xs_c.append(lx * r0[0] + ly * r1[0] + lz * r2[0] + tx)
                        ys_c.append(lx * r0[1] + ly * r1[1] + lz * r2[1] + ty)
                        zs_c.append(lx * r0[2] + ly * r1[2] + lz * r2[2] + tz)
            aabb_min = (round(min(xs_c), 4), round(min(ys_c), 4), round(min(zs_c), 4))
            aabb_max = (round(max(xs_c), 4), round(max(ys_c), 4), round(max(zs_c), 4))
        else:
            c_abs, s_abs = abs(math.cos(yaw)), abs(math.sin(yaw))
            hx = 0.5 * (sx * c_abs + sy * s_abs)
            hy = 0.5 * (sx * s_abs + sy * c_abs)
            half_yaw = 0.5 * yaw
            quat = (round(math.cos(half_yaw), 5), 0.0, 0.0, round(math.sin(half_yaw), 5))
            front = (round(math.cos(yaw), 5), round(math.sin(yaw), 5), 0.0)
            pose_xyz = (round(x, 4), round(y, 4), round(z, 4))
            aabb_min = (round(x - hx, 4), round(y - hy, 4), round(z, 4))
            aabb_max = (round(x + hx, 4), round(y + hy, 4), round(z + sz_h, 4))
        objs.append(
            ObjectGroundTruth(
                object_id=prop.prop_id,
                prim_path=f"/World/Props/{prop.prop_id}",
                asset_id=prop.asset_id or f"procedural/{prop.category}",
                category=prop.category,
                room_id=prop.room_id,
                pose_xyz=pose_xyz,
                quat_wxyz=quat,
                canonical_front_w=front,
                aabb_min=aabb_min,
                aabb_max=aabb_max,
                physics_mode=prop.physics_mode,
                attributes=dict(prop.attributes),
            )
        )
    xs = [c[0] for r in spec.structure.rooms for c in r.bounds_xy] or [0.0, 20.0]
    ys = [c[1] for r in spec.structure.rooms for c in r.bounds_xy] or [0.0, 14.0]
    zs = [r.elevation_z + r.ceiling_height for r in spec.structure.rooms] or [3.2]
    return WorldManifest(
        world_id=spec.meta.world_id,
        seed=spec.meta.seed,
        spec_sha256="offline_tier0",
        compiled_at="offline",
        geometry_stage=infer_geometry_stage(spec, objs),
        usd_root="world.usda",
        bounds_min=(float(min(xs)), float(min(ys)), 0.0),
        bounds_max=(float(max(xs)), float(max(ys)), float(max(zs))),
        objects=objs,
    )


def _compile_or_write_spec(
    spec: WorldSpec,
    out_dir: Path,
    *,
    procedural_only: bool = False,
    spec_only: bool = False,
    asset_index: str | None = None,
    overwrite: bool = False,
    protected_inputs: Sequence[Path] = (),
) -> dict[str, Any]:
    _guard_output_dir(out_dir, protected_inputs=protected_inputs, overwrite=overwrite)
    if not spec_only and _has_pxr():
        from sillage.assets.registry import AssetRegistry
        from sillage.worldgen.indoor_compiler import compile_indoor_world

        if procedural_only:
            registry = AssetRegistry([])
        elif asset_index and Path(asset_index).is_file():
            registry = AssetRegistry.load(asset_index)
        else:
            cand = default_assets_dir() / "assets" / "registry" / "asset_index.json"
            registry = AssetRegistry.load(cand) if cand.is_file() else AssetRegistry([])
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".sillage_stage_", dir=str(out_dir.parent)) as tmp_dir:
            stage_dir = Path(tmp_dir) / "bundle"
            manifest = compile_indoor_world(spec, registry, stage_dir)
            _merge_staged_dir(stage_dir, out_dir)
        return {
            "tier": "tier1_usd",
            "world_usda": str(out_dir / "world.usda"),
            "objects": len(manifest.objects),
            "geometry_stage": manifest.geometry_stage,
        }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sillage_stage_", dir=str(out_dir.parent)) as tmp_dir:
        stage_dir = Path(tmp_dir) / "bundle"
        stage_dir.mkdir(parents=True, exist_ok=True)
        spec.to_yaml(stage_dir / "source_spec.yaml")
        manifest = _offline_manifest_from_spec(spec)
        manifest.save(stage_dir / "world_manifest.json")
        _merge_staged_dir(stage_dir, out_dir)
    return {
        "tier": "tier0_spec_only",
        "world_usda": None,
        "objects": len(manifest.objects),
        "geometry_stage": manifest.geometry_stage,
    }


def _cmd_themes(_args: argparse.Namespace) -> int:
    rows = []
    for theme in ALL_BUILDING_THEMES:
        sh = default_shell_for_theme(theme)
        plan = plan_building_program(sh, theme=None, seed=0)
        rows.append(
            {
                "theme": theme,
                "footprint_m": [sh.footprint_length_m, sh.footprint_depth_m],
                "num_floors": sh.num_floors,
                "ceiling_height_m": sh.ceiling_height_m,
                "corridor_width_m": sh.corridor_width_m,
                "has_elevator": sh.has_elevator,
                "has_atrium": sh.has_atrium,
                "default_style": plan.style_id,
                "reverse_inferred_theme": plan.inferred_theme,
            }
        )
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    if args.shell:
        raw = json.loads(Path(args.shell).read_text(encoding="utf-8"))
        if "daylight_sides" in raw:
            raw["daylight_sides"] = tuple(raw["daylight_sides"])
        shell = EmptyShellSpec(**raw)
    else:
        shell = default_shell_for_theme(args.theme)
    plan = plan_building_program(
        shell,
        theme=None if args.reverse_infer else args.theme,
        style_id=args.style,
        seed=args.seed,
    )
    payload = plan.to_dict()
    if args.out:
        out_p = Path(args.out)
        if out_p.suffix != ".json":
            out_p.mkdir(parents=True, exist_ok=True)
            out_p = out_p / "program_plan.json"
        else:
            out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "shell_id": plan.shell_id,
                "mode": plan.mode,
                "inferred_theme": plan.inferred_theme,
                "style_id": plan.style_id,
                "floors": len(plan.floors),
                "candidate_scores": plan.candidate_scores,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    _guard_output_dir(out_dir, overwrite=args.overwrite)
    if args.theme == "skyscraper_mixed":
        spec, meta = build_skyscraper(
            num_floors=args.floors,
            world_id=args.world_id,
            seed=args.seed,
            dressing=args.dressing,
        )
        if args.streaming and not args.spec_only and _has_pxr():
            from sillage.assets.registry import AssetRegistry
            from sillage.worldgen.compiler.streaming import compile_streaming_tower

            registry = (
                AssetRegistry([])
                if args.procedural_only
                else (
                    AssetRegistry.load(args.asset_index)
                    if args.asset_index and Path(args.asset_index).is_file()
                    else (
                        AssetRegistry.load(default_assets_dir() / "assets" / "registry" / "asset_index.json")
                        if (default_assets_dir() / "assets" / "registry" / "asset_index.json").is_file()
                        else AssetRegistry([])
                    )
                )
            )
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".sillage_stage_", dir=str(out_dir.parent)) as tmp_stage:
                stage_path = Path(tmp_stage)
                stream_idx = compile_streaming_tower(spec, registry, stage_path)
                # Rewrite index paths relative to final out_dir before atomic swap
                stream_idx["world_usd"] = str(out_dir / "world.usda")
                stream_idx["proxy_usd"] = str(out_dir / "00_tower_shell_proxy.usd")
                stream_idx["vertical_cores_usd"] = str(out_dir / "00_tower_vertical_cores.usd")
                (stage_path / "tower_streaming_index.json").write_text(
                    json.dumps(stream_idx, indent=2), encoding="utf-8"
                )
                _merge_staged_dir(stage_path, out_dir)
            comp = {
                "tier": "tier1_streaming_usd",
                "world_usda": str(out_dir / "world.usda"),
                "payload_floors": stream_idx["num_floors"],
                "transitions_compiled": stream_idx["transitions_compiled"],
                "elevators_compiled": stream_idx["elevators_compiled"],
            }
        else:
            comp = _compile_or_write_spec(
                spec,
                out_dir,
                procedural_only=args.procedural_only,
                spec_only=args.spec_only,
                asset_index=args.asset_index,
                overwrite=args.overwrite,
            )
        (out_dir / "modular_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "world_id": spec.meta.world_id,
                    "theme": spec.meta.theme,
                    "num_floors": spec.meta.num_floors,
                    "rooms": len(spec.structure.rooms),
                    "props": len(spec.props),
                    "total_height_m": meta["total_height_m"],
                    **comp,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    spec, meta = build_v2_building(
        theme=args.theme,
        world_id=args.world_id,
        style_id=args.style,
        seed=args.seed,
        state=args.state,
        reverse_infer_from_shell=not args.no_reverse_infer,
        dressing=args.dressing,
        time_of_day=args.time_of_day,
    )
    comp = _compile_or_write_spec(
        spec,
        out_dir,
        procedural_only=args.procedural_only,
        spec_only=args.spec_only,
        asset_index=args.asset_index,
        overwrite=args.overwrite,
    )
    (out_dir / "modular_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "world_id": spec.meta.world_id,
                "theme": spec.meta.theme,
                "rooms": len(spec.structure.rooms),
                "irregular_rooms": len(meta["irregular_room_ids"]),
                "props": len(spec.props),
                "secondary_groups": len(meta["secondary_groups_placed"]),
                "layered_fingerprints": meta["layered_fingerprints"],
                **comp,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec)
    out_dir = Path(args.out)
    l2_dir = out_dir / "L2_snapshot"
    _guard_output_dir(out_dir, protected_inputs=(spec_path,), overwrite=args.overwrite)
    _guard_output_dir(l2_dir, protected_inputs=(spec_path,), overwrite=args.overwrite)

    spec = _load_spec(spec_path)
    entropy_ledger = None
    if args.entropy:
        spec, entropy_ledger = apply_living_entropy(
            spec,
            time_of_day=args.entropy,
            aging_days=args.aging_days,
            entropy_level=args.entropy_level,
            seed=args.seed,
        )
    if "m7_simlife_behaviors" not in spec.meta.tags:
        spec, _ = attach_simlife_behaviors(
            spec,
            theme=spec.meta.theme if spec.meta.theme in ALL_BUILDING_THEMES else "office_lab",
            num_actors=args.actors,
            seed=args.seed,
        )
    res = run_offline_simlife(
        spec,
        duration_s=args.duration,
        dt=args.dt,
        snapshot_at_s=args.snapshot_at,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = _compile_or_write_spec(
        res["l2_spec"],
        l2_dir,
        procedural_only=args.procedural_only,
        spec_only=args.spec_only,
        overwrite=args.overwrite,
        protected_inputs=(spec_path,),
    )
    ledger_out = dict(res["ledger"])
    if entropy_ledger is not None:
        ledger_out["living_entropy"] = entropy_ledger
    (l2_dir / "l1_to_l2_ledger.json").write_text(
        json.dumps(ledger_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "simlife_summary.json").write_text(
        json.dumps(res["summary"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    s = res["summary"]
    snap_s = res.get("snapshot_summary", s)
    print(
        json.dumps(
            {
                "l2_dir": str(l2_dir),
                "duration_s": args.duration,
                "snapshot_time_s": res["ledger"]["snapshot_time_s"],
                "activities_logged": s["activities_logged"],
                "resource_contentions": s["contentions"],
                "moved_props": len(s["moved_props"]),
                "snapshot_moved_props": len(snap_s["moved_props"]),
                "spawned_surface_items": len(s["spawned_surface_items"]),
                "light_overrides": len(s["light_overrides"]),
                "spills_created": len(s["dynamic_spills"]),
                "spills_cleaned": sum(1 for v in s["dynamic_spills"].values() if not v.get("active")),
                **comp,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_branch(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    protected: list[Path] = []
    if args.l2:
        protected.append(Path(args.l2))
    if args.l1:
        protected.append(Path(args.l1))
    if args.from_baked:
        protected.append(Path(args.from_baked))
    _guard_output_dir(out_dir, protected_inputs=tuple(protected), overwrite=args.overwrite)

    if args.from_baked:
        baked_dir = Path(args.from_baked)
        l3_spec = _load_spec(baked_dir)
        manifest = WorldManifest.load(baked_dir / "world_manifest.json")
        geo_stage = manifest.geometry_stage or infer_geometry_stage(l3_spec, manifest.objects)
        actor_snaps: list[dict[str, Any]] = []
        if args.l2:
            l2_path = Path(args.l2)
            l2_dir = l2_path if l2_path.is_dir() else l2_path.parent
            ledger_path = l2_dir / "l1_to_l2_ledger.json"
            if ledger_path.is_file():
                actor_snaps = json.loads(ledger_path.read_text(encoding="utf-8")).get("actor_snapshots", [])
        elif (baked_dir / "l1_to_l2_ledger.json").is_file():
            actor_snaps = json.loads(
                (baked_dir / "l1_to_l2_ledger.json").read_text(encoding="utf-8")
            ).get("actor_snapshots", [])

        out_dir.mkdir(parents=True, exist_ok=True)
        cont_l2 = evaluate_continuous_l2_actors(l3_spec, manifest, actor_snaps) if actor_snaps else []
        l4_vars = generate_frozen_l4_variants(
            l3_spec, manifest, num_variants=args.variants, survivors_per_variant=5, base_seed=args.seed + 100
        )
        (out_dir / "l4_variants.json").write_text(
            json.dumps(
                {
                    "geometry_stage": geo_stage,
                    "physx_baked": geo_stage == "physx_baked",
                    "source_l3_dir": str(baked_dir),
                    "continuous_from_L2": cont_l2,
                    "variants": l4_vars,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        out_summary: dict[str, Any] = {
            "l3_dir": str(baked_dir),
            "out_dir": str(out_dir),
            "geometry_stage": geo_stage,
            "physx_baked": geo_stage == "physx_baked",
            "continuous_l2_occupants": len(cont_l2),
            "l4_variants": len(l4_vars),
            "all_l4_verified": bool(l4_vars) and all(v["all_clearances_verified"] for v in l4_vars),
        }
        if args.l1 and args.l2:
            l2_path = Path(args.l2)
            l2_dir = l2_path if l2_path.is_dir() else l2_path.parent
            lc = diff_lifecycle(args.l1, l2_dir, baked_dir)
            (out_dir / "lifecycle_diff.json").write_text(
                json.dumps(lc, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            out_summary["lifecycle_summary"] = {
                "L1_to_L2_changed_count": lc["L1_to_L2_changed_count"],
                "L2_to_L3_changed_count": lc["L2_to_L3_changed_count"],
                "daily_then_damaged_count": lc["daily_then_damaged_count"],
                "cross_floor_falls_count": lc["cross_floor_falls_count"],
            }
        print(json.dumps(out_summary, indent=2, ensure_ascii=False))
        return 0

    if not args.l2:
        raise SystemExit("Provide --l2 <dir> (or --from-baked <baked_l3_dir>)")

    l2_path = Path(args.l2)
    l2_spec = _load_spec(l2_path)
    l2_dir = l2_path if l2_path.is_dir() else l2_path.parent
    ledger_path = l2_dir / "l1_to_l2_ledger.json"
    actor_snaps = (
        json.loads(ledger_path.read_text(encoding="utf-8")).get("actor_snapshots", [])
        if ledger_path.is_file()
        else []
    )

    upper_rooms = [r for r in l2_spec.structure.rooms if r.floor_index >= 1 and r.room_type not in ("corridor", "stairwell")]
    target_upper = upper_rooms[0] if upper_rooms else l2_spec.structure.rooms[0]
    corr_f0 = next((r for r in l2_spec.structure.rooms if r.room_id == "corridor_f0"), l2_spec.structure.rooms[0])

    events: list[DisasterEventSpec] = []
    if args.kind in ("floor_slab_breach", "both"):
        events.append(
            DisasterEventSpec(
                event_id=f"{l2_spec.meta.theme}_natural_d7",
                kind="floor_slab_breach",
                target_room_id=target_upper.room_id,
                natural_in_place=True,
                select_loaded_slab_zone=True,
                batched_release=True,
                fracture_style=args.fracture,
                seed=args.seed,
            )
        )
    if args.kind in ("slanted_slab", "both"):
        events.append(
            DisasterEventSpec(
                event_id=f"{l2_spec.meta.theme}_slanted_slab",
                kind="slanted_slab",
                target_room_id=corr_f0.room_id,
                batched_release=True,
                fracture_style=args.fracture,
                seed=args.seed + 1,
            )
        )

    l3_spec, plan_rep = plan_causal_disaster(l2_spec, events, branch_suffix=args.branch_name)
    if args.hazards:
        hz = tuple(h.strip() for h in args.hazards.split(",") if h.strip())
        dag = default_cascading_dag(l3_spec, hazards=hz, seed=args.seed + 19)
        l3_spec, dag_meta = apply_hazard_dag_to_spec(l3_spec, dag)
        plan_rep["hazard_dag"] = dag_meta
    plan_rep["geometry_stage"] = "pre_bake_planned"
    plan_rep["physx_baked"] = False
    comp = _compile_or_write_spec(
        l3_spec,
        out_dir,
        procedural_only=args.procedural_only,
        spec_only=args.spec_only,
        overwrite=args.overwrite,
        protected_inputs=tuple(protected),
    )
    (out_dir / "disaster_plan.json").write_text(
        json.dumps(plan_rep, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = WorldManifest.load(out_dir / "world_manifest.json")
    geo_stage = manifest.geometry_stage or infer_geometry_stage(l3_spec, manifest.objects)
    cont_l2 = evaluate_continuous_l2_actors(l3_spec, manifest, actor_snaps) if actor_snaps else []
    l4_vars = generate_frozen_l4_variants(
        l3_spec, manifest, num_variants=args.variants, survivors_per_variant=5, base_seed=args.seed + 100
    )
    (out_dir / "l4_variants.json").write_text(
        json.dumps(
            {
                "geometry_stage": geo_stage,
                "physx_baked": geo_stage == "physx_baked",
                "continuous_from_L2": cont_l2,
                "variants": l4_vars,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_summary = {
        "l3_dir": str(out_dir),
        "geometry_stage": geo_stage,
        "physx_baked": geo_stage == "physx_baked",
        "events": [e.kind for e in events],
        "structural_changes": plan_rep["structural_changes"],
        "continuous_l2_occupants": len(cont_l2),
        "l4_variants": len(l4_vars),
        "all_l4_verified": bool(l4_vars) and all(v["all_clearances_verified"] for v in l4_vars),
        **comp,
    }
    if args.l1:
        lc = diff_lifecycle(args.l1, l2_dir, out_dir)
        (out_dir / "lifecycle_diff.json").write_text(
            json.dumps(lc, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        out_summary["lifecycle_summary"] = {
            "L1_to_L2_changed_count": lc["L1_to_L2_changed_count"],
            "L2_to_L3_changed_count": lc["L2_to_L3_changed_count"],
            "daily_then_damaged_count": lc["daily_then_damaged_count"],
            "cross_floor_falls_count": lc["cross_floor_falls_count"],
        }
    print(json.dumps(out_summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    if args.diff:
        l1_d, l2_d, l3_d = args.diff
        res = diff_lifecycle(l1_d, l2_d, l3_d)
        print(
            json.dumps(
                {
                    "L1_world_id": res["L1_world_id"],
                    "L2_world_id": res["L2_world_id"],
                    "L3_world_id": res["L3_world_id"],
                    "L1_to_L2_changed_count": res["L1_to_L2_changed_count"],
                    "L2_to_L3_changed_count": res["L2_to_L3_changed_count"],
                    "daily_then_damaged_count": res["daily_then_damaged_count"],
                    "cross_floor_falls_count": res["cross_floor_falls_count"],
                    "L1_to_L2_summary": res["L1_to_L2_summary"],
                    "L2_to_L3_summary": res["L2_to_L3_summary"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    if not args.world:
        raise SystemExit("Provide either --world <dir> or --diff <L1> <L2> <L3>")
    wdir = Path(args.world)
    q = OfflineWorldQuery(wdir)
    spec = q.spec
    voids = measure_void_pockets(spec, q.manifest, floor_index=args.floor, resolution_m=0.25)
    grid = q.floor_grid_3d(floor_index=args.floor, resolution_m=0.25)
    summary = {
        "world_id": spec.meta.world_id,
        "theme": spec.meta.theme,
        "num_floors": spec.meta.num_floors,
        "rooms": len(spec.structure.rooms),
        "objects": len(q.manifest.objects),
        "actors": len(spec.actors),
        "layered_fingerprints": compute_world_layered_fingerprints(spec),
        f"floor_{args.floor}_traversability": grid["tier_counts"],
        f"floor_{args.floor}_void_pockets": {
            "void_cells": voids["void_cells"],
            "recovered_from_aabb_blocked": voids["recovered_from_aabb_blocked"],
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = {
        "WorldSpec": WorldSpec,
        "WorldManifest": WorldManifest,
        "StructureSpec": StructureSpec,
        "DisturbanceSpec": DisturbanceSpec,
        "SpatialFieldSpec": SpatialFieldSpec,
        "ActorSpec": ActorSpec,
    }
    written = []
    for name, cls in models.items():
        target = out_dir / f"{name}.schema.json"
        schema = cls.model_json_schema()
        schema["$id"] = f"https://sillage.dev/schemas/v1.0/{name}.schema.json"
        target.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(str(target))
    print(json.dumps({"schema_version": "1.0", "exported": written}, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sillage",
        description="Sillage — Living Multi-Floor OpenUSD Worlds & Causal Pre/Post-Disaster Data Infrastructure.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp_themes = sub.add_parser("themes", help="List all 6 built-in building themes and canonical empty shells.")
    sp_themes.set_defaults(func=_cmd_themes)

    sp_plan = sub.add_parser("plan", help="Infer or constrain a multi-floor architectural program from an empty shell.")
    sp_plan.add_argument("--theme", default="hospital_clinic", choices=list(ALL_BUILDING_THEMES))
    sp_plan.add_argument("--shell", default=None, help="Optional JSON file describing a custom EmptyShellSpec.")
    sp_plan.add_argument("--style", default=None)
    sp_plan.add_argument("--seed", type=int, default=8001)
    sp_plan.add_argument("--reverse-infer", action="store_true", default=True)
    sp_plan.add_argument("--no-reverse-infer", dest="reverse_infer", action="store_false")
    sp_plan.add_argument("--out", default=None)
    sp_plan.set_defaults(func=_cmd_plan)

    sp_build = sub.add_parser("build", help="Generate L1 intact world (Tier 0 spec or Tier 1 5-layer OpenUSD).")
    sp_build.add_argument("--theme", default="hospital_clinic", choices=[*ALL_BUILDING_THEMES, "skyscraper_mixed"])
    sp_build.add_argument("--world-id", default=None)
    sp_build.add_argument("--style", default=None)
    sp_build.add_argument("--floors", type=int, default=20, help="Floor count when --theme skyscraper_mixed.")
    sp_build.add_argument("--streaming", action="store_true", help="Compile per-floor OpenUSD payloads for skyscrapers.")
    sp_build.add_argument("--dressing", default="standard", choices=["rich", "standard"], help="4-tier rich lived-in interior dressing.")
    sp_build.add_argument("--time-of-day", default=None, choices=["morning", "midday", "golden_hour", "night"])
    sp_build.add_argument("--seed", type=int, default=8101)
    sp_build.add_argument("--state", default="normal", choices=["normal", "cluttered"])
    sp_build.add_argument("--no-reverse-infer", action="store_true")
    sp_build.add_argument("--procedural-only", action="store_true", help="Compile without external asset packs.")
    sp_build.add_argument("--spec-only", action="store_true", help="Write Tier 0 YAML + manifest only (no pxr).")
    sp_build.add_argument("--asset-index", default=None)
    sp_build.add_argument("--overwrite", action="store_true", help="Replace managed artifacts in a non-empty output directory.")
    sp_build.add_argument("--out", required=True)
    sp_build.set_defaults(func=_cmd_build)

    sp_run = sub.add_parser("run", help="Run robot-free SimLife rollout & export L2 snapshot + L1->L2 ledger.")
    sp_run.add_argument("--spec", required=True, help="Path to L1 world directory or source_spec.yaml.")
    sp_run.add_argument("--duration", type=float, default=120.0)
    sp_run.add_argument("--dt", type=float, default=0.5)
    sp_run.add_argument("--snapshot-at", type=float, default=60.0)
    sp_run.add_argument("--actors", type=int, default=6)
    sp_run.add_argument("--entropy", default=None, choices=["morning_rush", "midday_busy", "afternoon_cluttered", "night_shift"])
    sp_run.add_argument("--aging-days", type=int, default=7)
    sp_run.add_argument("--entropy-level", type=float, default=0.65)
    sp_run.add_argument("--seed", type=int, default=8101)
    sp_run.add_argument("--procedural-only", action="store_true")
    sp_run.add_argument("--spec-only", action="store_true")
    sp_run.add_argument("--overwrite", action="store_true", help="Replace managed artifacts in a non-empty output directory.")
    sp_run.add_argument("--out", required=True)
    sp_run.set_defaults(func=_cmd_run)

    sp_branch = sub.add_parser("branch", help="Branch a natural-in-place causal disaster (L3) & L4 survivor variants from L2.")
    sp_branch.add_argument("--l2", default=None, help="Path to L2 snapshot directory or source_spec.yaml.")
    sp_branch.add_argument("--l1", default=None, help="Optional L1 directory to compute L1->L2->L3 lifecycle diff.")
    sp_branch.add_argument("--from-baked", default=None, help="Evaluate L4 variants directly on an already PhysX-baked L3 directory.")
    sp_branch.add_argument("--kind", default="both", choices=["floor_slab_breach", "slanted_slab", "both"])
    sp_branch.add_argument("--fracture", default="voronoi", choices=["voronoi", "box"])
    sp_branch.add_argument("--hazards", default=None, help="Comma-separated cascading hazards, e.g. earthquake,fire,flood")
    sp_branch.add_argument("--branch-name", default="L3_natural_d7")
    sp_branch.add_argument("--variants", type=int, default=3)
    sp_branch.add_argument("--seed", type=int, default=8401)
    sp_branch.add_argument("--procedural-only", action="store_true")
    sp_branch.add_argument("--spec-only", action="store_true")
    sp_branch.add_argument("--overwrite", action="store_true", help="Replace managed artifacts in a non-empty output directory.")
    sp_branch.add_argument("--out", required=True)
    sp_branch.set_defaults(func=_cmd_branch)

    sp_insp = sub.add_parser("inspect", help="Zero-simulator offline query (void pockets, fingerprints, L1->L2->L3 diff).")
    sp_insp.add_argument("--world", default=None, help="World directory containing source_spec.yaml & world_manifest.json.")
    sp_insp.add_argument("--floor", type=int, default=0)
    sp_insp.add_argument("--diff", nargs=3, metavar=("L1_DIR", "L2_DIR", "L3_DIR"), default=None)
    sp_insp.set_defaults(func=_cmd_inspect)

    sp_schema = sub.add_parser("schema", help="Export frozen v1.0 JSON Schemas.")
    sp_schema_sub = sp_schema.add_subparsers(dest="schema_cmd", required=True)
    sp_schema_exp = sp_schema_sub.add_parser("export", help="Write JSON Schema files to --out directory.")
    sp_schema_exp.add_argument("--out", default="schemas/v1.0")
    sp_schema_exp.set_defaults(func=_cmd_schema)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
