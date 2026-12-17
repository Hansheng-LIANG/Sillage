"""W2 · OpenUSD Per-Floor Payload Compiler & Active-Floor Streaming Controller.

Enables 20-40+ story skyscrapers to run comfortably on a single RTX 4090 GPU:
  - Compiles a lightweight always-loaded exterior proxy (`00_tower_shell_proxy.usd`) covering all
    floors' outer facades, floor slabs, elevator towers & rooftop crown;
  - Compiles each floor `k` into its own OpenUSD Payload (`floors/floor_XX.usd`) containing full
    interior walls, articulated doors, PhysX colliders, props & lights;
  - `ActiveFloorStreamer` keeps only `[active_floor - half_window .. active_floor + half_window]`
    loaded on the live `Usd.Stage`, dynamically calling `stage.Load` / `stage.Unload` as the
    agent travels across floors via elevator or stairs.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from sillage.assets.collision_builder import inspect_objects
from sillage.assets.registry import AssetRegistry
from sillage.specs.manifest import (
    RoomTopologyNode,
    VerificationReport,
    WorldManifest,
    infer_geometry_stage,
)
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.compiler.actors import _build_actors_layer
from sillage.worldgen.compiler.architecture import (
    _build_architecture_layer,
    _build_vertical_elevators_layer,
)
from sillage.worldgen.compiler.environment import _build_disturbance_env_layer
from sillage.worldgen.compiler.geometry import components
from sillage.worldgen.compiler.physics import _build_physics_overrides_layer
from sillage.worldgen.compiler.primitives import _create_box_mesh, _define_pbr_material, _new_stage
from sillage.worldgen.compiler.props import _build_props_layer
from sillage.worldgen.navigation.traversability3d import compute_safe_spawns_for_room


def _slice_spec_for_floor(spec: WorldSpec, floor_idx: int) -> WorldSpec:
    """Create a floor-local WorldSpec slice preserving outgoing cross-floor stairs, incoming slab cutouts & served elevators."""
    fl_rooms = [r.model_copy(deep=True) for r in spec.structure.rooms if r.floor_index == floor_idx]
    fl_rids = {r.room_id for r in fl_rooms}
    fl_rooms_by_id = {r.room_id: r for r in fl_rooms}
    fl_ops = [
        op.model_copy(deep=True)
        for op in spec.structure.openings
        if any(c in fl_rids for c in op.connects)
    ]
    # Keep every outgoing stair flight starting on this floor (`from_room in fl_rids`) so summing
    # across all floor slices preserves 100% of building transitions with zero duplication.
    fl_trans = [
        tr.model_copy(deep=True)
        for tr in spec.structure.elevation_transitions
        if tr.from_room in fl_rids
    ]
    # Preserve incoming stairwell floor cutouts from the floor below so upper floor slabs stay open!
    for tr in spec.structure.elevation_transitions:
        if tr.to_room in fl_rids and tr.from_room not in fl_rids and tr.floor_cutout_xy is not None:
            rm_to = fl_rooms_by_id[tr.to_room]
            cuts = list(rm_to.attributes.get("floor_cutouts", []))
            cuts.append({"bounds_xy": tr.floor_cutout_xy, "kind": "stairwell", "guardrail": False})
            rm_to.attributes["floor_cutouts"] = cuts

    # Keep elevators serving this floor so wall_segments cuts elevator hall doorways cleanly
    fl_elevs = [
        ev.model_copy(deep=True)
        for ev in getattr(spec.structure, "elevators", ())
        if floor_idx in ev.floor_indices
    ]
    fl_props = [p.model_copy(deep=True) for p in spec.props if p.room_id in fl_rids]
    rooms_all = {r.room_id: r for r in spec.structure.rooms}
    floor_elev_map: dict[int, float] = {}
    for r in spec.structure.rooms:
        floor_elev_map.setdefault(r.floor_index, float(r.elevation_z))

    def _canonical_actor_floor(act: Any) -> int:
        if not floor_elev_map:
            return 0
        if getattr(act, "waypoints_xyz", None):
            z_ref = float(act.waypoints_xyz[0][2])
            return min(floor_elev_map, key=lambda fl: abs(floor_elev_map[fl] - z_ref))
        ez_val = float(getattr(act, "elevation_z", 0.0))
        if abs(ez_val) > 1e-4:
            best_fl = min(floor_elev_map, key=lambda fl: abs(floor_elev_map[fl] - ez_val))
            if abs(floor_elev_map[best_fl] - ez_val) <= 0.65:
                return best_fl
        fl_attr = int(getattr(act, "floor_index", 0))
        if fl_attr != 0 and fl_attr in floor_elev_map:
            return fl_attr
        hrid = getattr(act, "home_room_id", None)
        if hrid and hrid in rooms_all:
            return rooms_all[hrid].floor_index
        return min(floor_elev_map, key=lambda fl: abs(floor_elev_map[fl] - ez_val))

    fl_actors = [
        a.model_copy(deep=True)
        for a in spec.actors
        if _canonical_actor_floor(a) == floor_idx
    ]
    sliced = spec.model_copy(deep=True)
    sliced.meta.world_id = f"{spec.meta.world_id}_floor_{floor_idx:02d}"
    sliced.structure.rooms = fl_rooms
    sliced.structure.openings = fl_ops
    sliced.structure.elevation_transitions = fl_trans
    sliced.structure.elevators = fl_elevs
    sliced.props = fl_props
    sliced.actors = fl_actors
    sliced.disturbances.physics_forces = [
        pf.model_copy(deep=True)
        for pf in spec.disturbances.physics_forces
        if (pf.floor_index is not None and int(pf.floor_index) == floor_idx)
        or (pf.room_id in fl_rids)
    ]
    # Filter spatial_fields & smoke_dust strictly to `floor_idx` so lower-floor puddles/smoke never duplicate into upper payloads (F06)
    sliced.disturbances.spatial_fields = [
        sf.model_copy(deep=True)
        for sf in spec.disturbances.spatial_fields
        if int(sf.floor_index) == floor_idx
    ]
    if fl_rooms:
        fl_z_lo = min(float(r.elevation_z) for r in fl_rooms) - 0.4
        fl_z_hi = max(float(r.elevation_z) + float(r.ceiling_height) for r in fl_rooms) + 0.4
        sliced.disturbances.smoke_dust = [
            sd.model_copy(deep=True)
            for sd in spec.disturbances.smoke_dust
            if fl_z_lo <= float(sd.center_xyz[2]) <= fl_z_hi
        ]
    return sliced


def _build_tower_shell_proxy(spec: WorldSpec, registry: AssetRegistry, out_path: Path) -> None:
    """Author an architectural exterior shell proxy spanning ALL floors of the setback tower.

    Includes podium stone colonnade, dark louvered refuge/mechanical floors, blue-tinted glass
    office curtain walls with vertical aluminum mullions, bronze-framed upper hotel crown,
    rooftop mechanical parapet, and continuous elevator core towers.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    stage = _new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/World/Disturbances")
    UsdGeom.Xform.Define(stage, "/World/Disturbances/Lights")
    # Single building-wide sky DomeLight + Directional Sun authored once at root proxy level
    # (prevents 3x-20x lighting blowout across loaded floor payloads and illuminates LoadNone proxy!)
    lit = spec.disturbances.lighting
    dome = UsdLux.DomeLight.Define(stage, "/World/Disturbances/Lights/EnvDome")
    dome.CreateIntensityAttr(450.0)
    hdri = registry.find_hdri(lit.hdri_asset, rng=random.Random(spec.meta.seed + 17))
    if hdri is not None:
        dome.CreateTextureFileAttr(Sdf.AssetPath(hdri.usd_path))
        dome.CreateTextureFormatAttr("latlong")
    sun = UsdLux.DistantLight.Define(stage, "/World/Disturbances/Lights/BacklightSun")
    sun.CreateIntensityAttr(float(lit.sun_intensity))
    sun.CreateAngleAttr(1.2)
    sun_xf = UsdGeom.Xformable(sun)
    sun_xf.AddRotateZOp().Set(float(lit.sun_azimuth_deg))
    sun_xf.AddRotateYOp().Set(float(90.0 - lit.sun_elevation_deg))

    UsdGeom.Xform.Define(stage, "/World/TowerProxy")
    UsdGeom.Xform.Define(stage, "/World/TowerProxy/FacadeSE")

    slab_mat = _define_pbr_material(
        stage,
        "/World/TowerProxy/SlabConcrete",
        (0.28, 0.30, 0.34),
        roughness=0.58,
        metallic=0.25,
        pbr_entry=registry.find_pbr("polyhaven/concrete"),
    )
    podium_mat = _define_pbr_material(
        stage,
        "/World/TowerProxy/PodiumStone",
        (0.76, 0.72, 0.65),
        roughness=0.55,
        pbr_entry=registry.find_pbr("polyhaven/marble_01"),
    )
    mullion_mat = _define_pbr_material(
        stage,
        "/World/TowerProxy/AluminumMullion",
        (0.18, 0.20, 0.24),
        roughness=0.35,
        metallic=0.72,
    )
    crown_mullion_mat = _define_pbr_material(
        stage,
        "/World/TowerProxy/BronzeMullion",
        (0.42, 0.34, 0.24),
        roughness=0.32,
        metallic=0.78,
    )
    glass_office = _define_pbr_material(
        stage,
        "/World/TowerProxy/CurtainGlassOffice",
        (0.32, 0.56, 0.72),
        roughness=0.06,
        metallic=0.35,
        opacity=0.42,
    )
    glass_podium = _define_pbr_material(
        stage,
        "/World/TowerProxy/CurtainGlassPodium",
        (0.86, 0.78, 0.64),
        roughness=0.08,
        metallic=0.18,
        opacity=0.34,
    )
    glass_hotel = _define_pbr_material(
        stage,
        "/World/TowerProxy/CurtainGlassHotel",
        (0.56, 0.68, 0.76),
        roughness=0.06,
        metallic=0.28,
        opacity=0.40,
    )
    refuge_mat = _define_pbr_material(
        stage,
        "/World/TowerProxy/RefugeLouvers",
        (0.16, 0.18, 0.21),
        roughness=0.65,
        metallic=0.45,
    )

    # Subtle warm interior glow cores inside unloaded proxy floors so exterior views look alive
    glow_warm = UsdShade.Material.Define(stage, "/World/TowerProxy/InteriorGlowWarm")
    g_sh = UsdShade.Shader.Define(stage, "/World/TowerProxy/InteriorGlowWarm/PreviewSurface")
    g_sh.CreateIdAttr("UsdPreviewSurface")
    g_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.95, 0.88, 0.72))
    g_sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.38, 0.32, 0.20))
    g_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    glow_warm.CreateSurfaceOutput().ConnectToSource(g_sh.ConnectableAPI(), "surface")

    glow_cool = UsdShade.Material.Define(stage, "/World/TowerProxy/InteriorGlowCool")
    gc_sh = UsdShade.Shader.Define(stage, "/World/TowerProxy/InteriorGlowCool/PreviewSurface")
    gc_sh.CreateIdAttr("UsdPreviewSurface")
    gc_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.84, 0.90, 0.96))
    gc_sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.24, 0.30, 0.38))
    gc_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    glow_cool.CreateSurfaceOutput().ConnectToSource(gc_sh.ConnectableAPI(), "surface")

    by_floor: dict[int, list[Any]] = {}
    for r in spec.structure.rooms:
        by_floor.setdefault(r.floor_index, []).append(r)

    num_fl = len(by_floor)
    top_bounds: tuple[float, float, float, float, float] | None = None
    for fl, rooms in sorted(by_floor.items()):
        x0 = min(r.bounds_xy[0][0] for r in rooms)
        y0 = min(r.bounds_xy[0][1] for r in rooms)
        x1 = max(r.bounds_xy[1][0] for r in rooms)
        y1 = max(r.bounds_xy[1][1] for r in rooms)
        z0 = min(r.elevation_z for r in rooms)
        h = max(r.ceiling_height for r in rooms)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        sx, sy = x1 - x0, y1 - y0
        top_bounds = (x0, y0, x1, y1, z0 + h)

        raw_zone = str(
            rooms[0].attributes.get("zone_name")
            or rooms[0].attributes.get("tower_zone")
            or "office"
        ).lower()
        has_explicit_zone = ("zone_name" in rooms[0].attributes) or ("tower_zone" in rooms[0].attributes)
        is_refuge = "refuge" in raw_zone
        is_podium = ("podium" in raw_zone) or (not has_explicit_zone and not is_refuge and fl < 3)
        is_hotel = (
            ("hotel" in raw_zone)
            or ("crown" in raw_zone)
            or (not has_explicit_zone and not is_refuge and not is_podium and fl >= round(num_fl * 0.68))
        )

        f_slab_mat = podium_mat if is_podium else slab_mat
        f_glass = refuge_mat if is_refuge else (glass_podium if is_podium else (glass_hotel if is_hotel else glass_office))
        f_mul = crown_mullion_mat if is_hotel else (podium_mat if is_podium else mullion_mat)

        # Structural spandrel slab band
        _create_box_mesh(
            stage,
            f"/World/TowerProxy/Slab_F{fl:02d}",
            center=(cx, cy, z0 - 0.12),
            size=(sx + 0.32, sy + 0.32, 0.24),
            visual_mat=f_slab_mat,
            collider=False,
        )

        # Subtle glowing inner ceiling core for UNLOADED floors only:
        # Authored invisible by default so default `LoadAll` indoor cameras are never occluded;
        # `ActiveFloorStreamer.update_focus_floor` toggles it visible strictly on unloaded floors.
        if not is_refuge:
            core_path = f"/World/TowerProxy/FacadeSE/InnerCore_F{fl:02d}"
            _create_box_mesh(
                stage,
                core_path,
                center=(cx, cy, z0 + h * 0.52),
                size=(max(1.0, sx - 1.2), max(1.0, sy - 1.2), max(0.4, h - 0.85)),
                visual_mat=glow_warm if (is_podium or is_hotel) else glow_cool,
                collider=False,
            )
            UsdGeom.Imageable(stage.GetPrimAtPath(core_path)).MakeInvisible()

        # All 4 exterior curtain walls (N/W always visible, S/E grouped under FacadeSE for easy cutaway toggle)
        for tag, parent, pos, sz in (
            ("N", "/World/TowerProxy", (cx, y1 + 0.06, z0 + h * 0.5), (sx, 0.05, h - 0.26)),
            ("W", "/World/TowerProxy", (x0 - 0.06, cy, z0 + h * 0.5), (0.05, sy, h - 0.26)),
            ("S", "/World/TowerProxy/FacadeSE", (cx, y0 - 0.06, z0 + h * 0.5), (sx, 0.05, h - 0.26)),
            ("E", "/World/TowerProxy/FacadeSE", (x1 + 0.06, cy, z0 + h * 0.5), (0.05, sy, h - 0.26)),
        ):
            _create_box_mesh(
                stage,
                f"{parent}/Curtain_{tag}_F{fl:02d}",
                center=pos,
                size=sz,
                visual_mat=f_glass,
                collider=False,
            )

        # Architectural vertical mullions / podium piers every ~3.2 m around the perimeter
        mullion_w = 0.28 if is_podium else 0.14
        nx_m = max(3, int(round(sx / 3.4)))
        for mi in range(nx_m + 1):
            mx = x0 + sx * (mi / nx_m)
            _create_box_mesh(
                stage,
                f"/World/TowerProxy/FacadeSE/MullionS_F{fl:02d}_{mi:02d}",
                center=(mx, y0 - 0.12, z0 + h * 0.5),
                size=(mullion_w, 0.16, h),
                visual_mat=f_mul,
                collider=False,
            )
            _create_box_mesh(
                stage,
                f"/World/TowerProxy/MullionN_F{fl:02d}_{mi:02d}",
                center=(mx, y1 + 0.12, z0 + h * 0.5),
                size=(mullion_w, 0.16, h),
                visual_mat=f_mul,
                collider=False,
            )
        ny_m = max(2, int(round(sy / 3.4)))
        for mi in range(1, ny_m):
            my = y0 + sy * (mi / ny_m)
            _create_box_mesh(
                stage,
                f"/World/TowerProxy/FacadeSE/MullionE_F{fl:02d}_{mi:02d}",
                center=(x1 + 0.12, my, z0 + h * 0.5),
                size=(0.16, mullion_w, h),
                visual_mat=f_mul,
                collider=False,
            )
            _create_box_mesh(
                stage,
                f"/World/TowerProxy/MullionW_F{fl:02d}_{mi:02d}",
                center=(x0 - 0.12, my, z0 + h * 0.5),
                size=(0.16, mullion_w, h),
                visual_mat=f_mul,
                collider=False,
            )

    # Rooftop architectural crown parapet + mechanical penthouse
    if top_bounds is not None:
        tx0, ty0, tx1, ty1, tz_top = top_bounds
        tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
        tsx, tsy = tx1 - tx0, ty1 - ty0
        _create_box_mesh(
            stage,
            "/World/TowerProxy/RoofSlab",
            center=(tcx, tcy, tz_top + 0.18),
            size=(tsx + 0.45, tsy + 0.45, 0.36),
            visual_mat=crown_mullion_mat,
            collider=False,
        )
        _create_box_mesh(
            stage,
            "/World/TowerProxy/CrownPenthouse",
            center=(tcx, tcy, tz_top + 1.85),
            size=(tsx * 0.52, tsy * 0.55, 3.0),
            visual_mat=refuge_mat,
            collider=False,
        )
        _create_box_mesh(
            stage,
            "/World/TowerProxy/CrownSpire",
            center=(tcx, tcy, tz_top + 5.6),
            size=(0.24, 0.24, 5.2),
            visual_mat=crown_mullion_mat,
            collider=False,
        )

    stage.GetRootLayer().Save()


def compile_streaming_tower(
    spec: WorldSpec,
    registry: AssetRegistry,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Compile a multi-floor tower into per-floor OpenUSD Payloads + always-resident vertical elevator cores + manifest."""
    from pxr import Sdf, Usd, UsdGeom

    out = Path(out_dir)
    floors_dir = out / "floors"
    floors_dir.mkdir(parents=True, exist_ok=True)
    # Write canonical `source_spec.yaml` (used by OfflineWorldQuery, WorldEnv & CLI) plus legacy `world_spec.yaml`
    spec.to_yaml(out / "source_spec.yaml")
    spec.to_yaml(out / "world_spec.yaml")

    proxy_path = out / "00_tower_shell_proxy.usd"
    _build_tower_shell_proxy(spec, registry, proxy_path)

    # Always-resident real movable elevator shafts, bi-parting hall doors & cabins across all floors
    vertical_cores_path = out / "00_tower_vertical_cores.usd"
    elevators_compiled = _build_vertical_elevators_layer(spec, vertical_cores_path)

    all_rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    all_transitions = list(spec.structure.elevation_transitions)
    floor_indices = sorted({r.floor_index for r in spec.structure.rooms})
    floor_records: list[dict[str, Any]] = []
    all_gt_objs = []
    bmins: list[tuple[float, float, float]] = []
    bmaxs: list[tuple[float, float, float]] = []
    total_transitions_compiled = 0

    for fl in floor_indices:
        fl_spec = _slice_spec_for_floor(spec, fl)
        fdir = floors_dir / f"floor_{fl:02d}"
        fdir.mkdir(parents=True, exist_ok=True)
        arch_p = fdir / "arch.usd"
        props_p = fdir / "props.usd"
        actors_p = fdir / "actors.usd"
        env_p = fdir / "env.usda"
        phys_p = fdir / "05_physics_overrides.usda"
        _topo_fl, fmin, fmax = _build_architecture_layer(
            fl_spec,
            registry,
            arch_p,
            extra_rooms_by_id=all_rooms_by_id,
            extra_transitions=all_transitions,
            skip_elevators=True,
        )
        bmins.append(fmin)
        bmaxs.append(fmax)
        gt_objs = _build_props_layer(fl_spec, registry, props_p, random.Random(spec.meta.seed + fl * 97))
        _build_actors_layer(fl_spec, registry, actors_p, random.Random(spec.meta.seed + fl * 30003))
        _build_disturbance_env_layer(
            fl_spec,
            registry,
            env_p,
            random.Random(spec.meta.seed + fl * 131),
            emit_sky_lights=False,
        )
        _build_physics_overrides_layer(fl_spec, phys_p, seed=spec.meta.seed + fl * 53)
        total_transitions_compiled += len(fl_spec.structure.elevation_transitions)

        # Per-floor payload entry point
        fl_root = fdir / f"floor_{fl:02d}.usda"
        fl_stage = Usd.Stage.CreateNew(str(fl_root))
        UsdGeom.SetStageUpAxis(fl_stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(fl_stage, 1.0)
        for sub_rel in ("./05_physics_overrides.usda", "./env.usda", "./actors.usd", "./props.usd", "./arch.usd"):
            fl_stage.GetRootLayer().subLayerPaths.append(sub_rel)
        fl_stage.SetDefaultPrim(fl_stage.DefinePrim("/World", "Xform"))
        fl_stage.GetRootLayer().Save()

        inspect_objects(fl_stage, gt_objs, fl_spec)
        for obj in gt_objs:
            if obj.prim_path.startswith("/World/"):
                obj.prim_path = f"/World/Floors/Floor_{fl:02d}{obj.prim_path[len('/World'):]}"
        all_gt_objs.extend(gt_objs)
        floor_records.append(
            {
                "floor_index": fl,
                "prim_path": f"/World/Floors/Floor_{fl:02d}",
                "payload_rel": f"./floors/floor_{fl:02d}/floor_{fl:02d}.usda",
                "rooms": len(fl_spec.structure.rooms),
                "props": len(gt_objs),
                "transitions": len(fl_spec.structure.elevation_transitions),
                "elevators_served": len(fl_spec.structure.elevators),
            }
        )

    # Compose root `world.usda` referencing always-on shell proxy + always-on vertical elevator cores + Floor payloads
    root_path = out / "world.usda"
    root_stage = Usd.Stage.CreateNew(str(root_path))
    UsdGeom.SetStageUpAxis(root_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(root_stage, 1.0)
    root_stage.GetRootLayer().subLayerPaths.append("./00_tower_shell_proxy.usd")
    root_stage.GetRootLayer().subLayerPaths.append("./00_tower_vertical_cores.usd")
    world_prim = UsdGeom.Xform.Define(root_stage, "/World").GetPrim()
    root_stage.SetDefaultPrim(world_prim)
    UsdGeom.Xform.Define(root_stage, "/World/Floors")

    for rec in floor_records:
        fp = root_stage.DefinePrim(rec["prim_path"], "Xform")
        fp.GetPayloads().AddPayload(Sdf.Payload(rec["payload_rel"], Sdf.Path("/World")))
        fp.SetCustomDataByKey("floor_index", int(rec["floor_index"]))

    root_stage.GetRootLayer().Save()

    # Build full building WorldManifest (so OfflineWorldQuery & WorldEnv work natively on streaming towers!)
    adjacency: dict[str, set[str]] = {r.room_id: set() for r in spec.structure.rooms}
    for op in spec.structure.openings:
        a, b = op.connects
        if a in adjacency and b in adjacency:
            adjacency[a].add(b)
            adjacency[b].add(a)
    for tr in spec.structure.elevation_transitions:
        if tr.from_room in adjacency and tr.to_room in adjacency:
            adjacency[tr.from_room].add(tr.to_room)
            adjacency[tr.to_room].add(tr.from_room)
    for ev in getattr(spec.structure, "elevators", ()):
        if ev.fault_mode == "normal":
            rlist = [rid for rid in ev.room_ids_by_floor.values() if rid in adjacency]
            for i in range(len(rlist)):
                for j in range(i + 1, len(rlist)):
                    adjacency[rlist[i]].add(rlist[j])
                    adjacency[rlist[j]].add(rlist[i])

    objs_by_floor: dict[int, list[Any]] = {}
    rooms_floor_map = {r.room_id: r.floor_index for r in spec.structure.rooms}
    for o in all_gt_objs:
        fl_o = rooms_floor_map.get(o.room_id)
        if fl_o is not None:
            objs_by_floor.setdefault(fl_o, []).append(o)

    topo_nodes = [
        RoomTopologyNode(
            room_id=r.room_id,
            room_type=r.room_type,
            neighbors=sorted(adjacency[r.room_id]),
            safe_spawn_xyz=compute_safe_spawns_for_room(
                spec,
                r,
                objs_by_floor.get(r.floor_index, []),
            ),
        )
        for r in spec.structure.rooms
    ]
    bmin = (
        min(b[0] for b in bmins) if bmins else 0.0,
        min(b[1] for b in bmins) if bmins else 0.0,
        min(b[2] for b in bmins) if bmins else 0.0,
    )
    bmax = (
        max(b[0] for b in bmaxs) if bmaxs else 10.0,
        max(b[1] for b in bmaxs) if bmaxs else 10.0,
        max(b[2] for b in bmaxs) if bmaxs else 10.0,
    )
    spec_sha = hashlib.sha256((out / "source_spec.yaml").read_bytes()).hexdigest()
    comps = components(topo_nodes) if topo_nodes else []
    conn_ratio = round(max((len(c) for c in comps), default=0) / max(1, len(topo_nodes)), 4) if topo_nodes else 1.0
    streaming_layers = [
        "00_tower_shell_proxy.usd",
        "00_tower_vertical_cores.usd",
        *(rec["payload_rel"].lstrip("./") for rec in floor_records),
    ]
    manifest = WorldManifest(
        world_id=spec.meta.world_id,
        spec_sha256=spec_sha,
        compiled_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        geometry_stage=infer_geometry_stage(spec, all_gt_objs),
        layers=streaming_layers,
        bounds_min=bmin,
        bounds_max=bmax,
        rooms=topo_nodes,
        components=comps,
        objects=all_gt_objs,
        verification=VerificationReport(
            physx_settle_passed=None,
            connectivity_ratio=conn_ratio,
        ),
    )
    manifest.save(out / "world_manifest.json")

    index = {
        "schema": "sillage.streaming_tower.v1",
        "world_id": spec.meta.world_id,
        "num_floors": len(floor_indices),
        "world_usd": str(root_path),
        "proxy_usd": str(proxy_path),
        "vertical_cores_usd": str(vertical_cores_path),
        "transitions_compiled": total_transitions_compiled,
        "elevators_compiled": elevators_compiled,
        "floors": floor_records,
    }
    (out / "tower_streaming_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


class ActiveFloorStreamer:
    """Sliding-window OpenUSD Payload loader keeping only `[k - half_window .. k + half_window]` resident."""

    def __init__(self, stage: Any, num_floors: int, *, half_window: int = 1) -> None:
        self.stage = stage
        self.num_floors = int(num_floors)
        self.half_window = max(0, int(half_window))
        self.active_floor: int = 0
        self._loaded: set[int] = set()

    def _prim_path(self, fl: int) -> str:
        return f"/World/Floors/Floor_{fl:02d}"

    def loaded_floors(self) -> list[int]:
        return sorted(self._loaded)

    def _sync_inner_core_visibility(self) -> None:
        from pxr import UsdGeom

        for fl in range(self.num_floors):
            ic = self.stage.GetPrimAtPath(f"/World/TowerProxy/FacadeSE/InnerCore_F{fl:02d}")
            if ic and ic.IsValid():
                if fl in self._loaded:
                    UsdGeom.Imageable(ic).MakeInvisible()
                else:
                    UsdGeom.Imageable(ic).MakeVisible()

    def update_focus_floor(self, floor_index: int) -> dict[str, list[int]]:
        """Load floors entering the active window, unload floors leaving it, and toggle proxy inner cores."""
        clamped = max(0, min(self.num_floors - 1, int(floor_index)))
        self.active_floor = clamped
        want = {
            fl
            for fl in range(
                max(0, clamped - self.half_window),
                min(self.num_floors, clamped + self.half_window + 1),
            )
        }
        to_unload = sorted(self._loaded - want)
        to_load = sorted(want - self._loaded)
        # Unload all floors outside `want` on initial pass too
        if not self._loaded:
            for fl in range(self.num_floors):
                if fl not in want:
                    try:
                        self.stage.Unload(self._prim_path(fl))
                    except Exception:
                        pass
        for fl in to_unload:
            try:
                self.stage.Unload(self._prim_path(fl))
            except Exception:
                pass
            self._loaded.discard(fl)
        for fl in to_load:
            try:
                self.stage.Load(self._prim_path(fl))
            except Exception:
                pass
            self._loaded.add(fl)
        self._sync_inner_core_visibility()
        return {"loaded": to_load, "unloaded": to_unload, "resident": sorted(self._loaded)}
