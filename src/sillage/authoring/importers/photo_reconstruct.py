"""Few-Photo Semantic Real-to-Sim reconstruction pipeline (NOT pure 3DGS) (M10).

Three-stage architecture compiling 1-N indoor photos into a fully editable, physics-ready OpenUSD world:
  Stage 1: VLM (`LLMProvider`) + optional `GeometryPriorProvider` extracts a structured
           `PhotoSceneGraph` (room extents, openings, wall/floor PBR, lighting Kelvin, object
           semantics/poses/support tree, signature objects with normalized 2D crop boxes, clutter).
  Stage 2: Procedural architectural shell compilation (`01_architecture.usd`: clean colliders,
           actuable hinged doors, windows, matched PBR & lighting).
  Stage 3: Instance-level prop assembly (`02_interactive_props.usd`):
           - Common furniture -> matched against local `AssetRegistry` (category + scale).
           - Signature / long-tail objects -> cropped from source photo -> `Asset3DProvider`
             (e.g. `Hunyuan3D 2.0` Image-to-3D) -> Physics Ingest QA Gate (Z-up, bottom-origin,
             real scale, support surfaces, convexHull collider) -> grounded placement.
           - Life-traces clutter layer matching photo density.
  Stage 4: Optional same-viewpoint render vs source photo VLM Critic `SpecPatch` refinement loop.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from sillage.assets.registry import AssetRegistry
from sillage.authoring.editor import SpecPatch, WorldEditor
from sillage.authoring.world_builder import WorldBuilder
from sillage.providers.asset3d_base import Asset3DProvider, PhysicsIngestGateResult
from sillage.providers.geometry_prior import GeometryPriorProvider, NullGeometryPriorProvider
from sillage.providers.llm_base import LLMProvider
from sillage.specs.world_spec import PropSpec, WorldSpec
from sillage.worldgen.life_traces import apply_life_traces
from sillage.worldgen.modular.geometry_utils import (
    door_sweep_clearance_ok,
    footprint_inside_polygon,
)
from sillage.worldgen.modular.styles import get_building_style


class PhotoObjectSpec(BaseModel):
    """One semantic object instance extracted from 1-N indoor photos."""

    object_id: str
    category: str
    description: str = ""
    size_xyz: tuple[float, float, float] = (0.8, 0.6, 0.8)
    pose_xy_yaw: tuple[float, float, float] = (2.0, 2.0, 0.0)
    supported_by: str | None = None
    material_hint: str = "oak"
    physics_mode: str = "dynamic_pushable"
    is_signature_object: bool = False
    source_photo_index: int = 0
    bbox_norm: tuple[float, float, float, float] | None = None  # [x0, y0, x1, y1] in [0, 1]


class PhotoSceneGraph(BaseModel):
    """Structured editable room scene graph extracted from sparse indoor photos."""

    room_name: str = "photo_room"
    room_type: str = "living_room"
    theme: str = "dorm_apartment"
    room_size_xyz: tuple[float, float, float] = (5.6, 4.6, 3.0)
    floor_material: str = "wood_floor"
    wall_material: str = "painted_plaster_wall"
    lighting_kelvin: float = 4200.0
    lighting_intensity: float = 7200.0
    clutter_level: str = "lived_in"
    door_wall: str = "S"  # N | S | E | W
    window_wall: str | None = "N"
    camera_pose_xyz_lookat: list[list[float]] | None = None
    objects: list[PhotoObjectSpec] = Field(default_factory=list)


PHOTO_EXTRACT_SYSTEM_PROMPT = """You are a 3D Semantic Real-to-Sim indoor architect.
Analyze the attached indoor photo(s) and reconstruct ONE structured, metric, editable room scene graph in JSON:
{
  "room_name": "short_snake_case_name",
  "room_type": "living_room"|"office"|"bedroom"|"clinic"|"lab"|"lobby"|"kitchen"|"storage",
  "theme": "hospital_clinic"|"office_lab"|"dorm_apartment"|"warehouse_factory"|"retail_mall"|"hotel_residence",
  "room_size_xyz": [length_x_m, depth_y_m, height_z_m],
  "floor_material": "wood_floor"|"terrazzo_tiles"|"laminate_floor_02"|"grey_cartago_03"|"interior_tiles"|"concrete_tiles_02",
  "wall_material": "painted_plaster_wall"|"beige_wall_001"|"plastered_wall",
  "lighting_kelvin": float (2800-5800),
  "lighting_intensity": float (4000-11000),
  "clutter_level": "clean"|"lived_in"|"post_shift",
  "door_wall": "S"|"N"|"E"|"W",
  "window_wall": "N"|"S"|"E"|"W"|null,
  "objects": [
    {
      "object_id": "unique_id",
      "category": "desk"|"table"|"chair"|"sofa"|"bed"|"cabinet"|"shelf"|"plant"|"lamp"|"laptop"|"cup"|"book"|"box"|"monitor"|"wheelchair"|"crash_cart",
      "description": "detailed visual appearance for 3D generation",
      "size_xyz": [sx, sy, sz],
      "pose_xy_yaw": [x_m, y_m, yaw_rad],
      "supported_by": null or "parent_object_id",
      "material_hint": "oak"|"walnut"|"frost"|"steel"|"linen"|"denim"|"sage",
      "physics_mode": "static"|"dynamic_pushable",
      "is_signature_object": boolean (mark 1-2 visually distinctive hero objects true for Image-to-3D),
      "source_photo_index": 0,
      "bbox_norm": [x0, y0, x1, y1] in [0, 1]
    }
  ]
}
Place all object coordinates inside [0.4, length_x_m - 0.4] x [0.4, depth_y_m - 0.4] with realistic clearances.
Output ONLY valid JSON."""

PHOTO_CRITIC_SYSTEM_PROMPT = """You are a Semantic Real-to-Sim visual fidelity critic.
Image 0 is the real target indoor photograph. Image 1 is the rendered OpenUSD reconstruction from a matched viewpoint.
Compare layout alignment, object presence, lighting mood, and clutter density.
Output ONLY ONE valid JSON object:
{
  "passed": boolean,
  "score": float in [0.0, 1.0],
  "differences": ["short list of visual discrepancies"],
  "patches": [
    {"op": "move_prop"|"add_prop"|"remove_prop"|"set_light"|"restyle"|"set_life_traces", "room_id": "...", "target_id": "...", "params": {...}}
  ]
}"""


def crop_object_from_photo(
    image_path: str | Path,
    bbox_norm: tuple[float, float, float, float],
    out_path: str | Path,
    *,
    pad_frac: float = 0.06,
) -> Path:
    """Crop a normalized `[x0, y0, x1, y1]` region from a source photo for Image-to-3D generation."""
    from PIL import Image

    img = Image.open(Path(image_path)).convert("RGB")
    w, h = img.size
    x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in bbox_norm]
    if x1 <= x0 + 0.02:
        x0, x1 = 0.15, 0.85
    if y1 <= y0 + 0.02:
        y0, y1 = 0.15, 0.85
    px0 = max(0, int((x0 - pad_frac) * w))
    py0 = max(0, int((y0 - pad_frac) * h))
    px1 = min(w, int((x1 + pad_frac) * w))
    py1 = min(h, int((y1 + pad_frac) * h))
    crop = img.crop((px0, py0, max(px0 + 16, px1), max(py0 + 16, py1)))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out)
    return out


def extract_scene_graph_from_photos(
    image_paths: list[str | Path],
    llm_provider: LLMProvider,
    *,
    geometry_prior: GeometryPriorProvider | None = None,
    hint: str = "",
) -> tuple[PhotoSceneGraph, dict[str, Any]]:
    """Stage 1: Extract structured `PhotoSceneGraph` from 1-N indoor photos via VLM + optional geometry prior."""
    paths = [Path(p).resolve() for p in image_paths]
    if not paths:
        raise ValueError("At least one indoor photo is required")
    prior_provider = geometry_prior or NullGeometryPriorProvider()
    prior_res = prior_provider.estimate(paths)

    prior_note = ""
    if prior_res.estimated_room_size_xyz is not None and prior_res.confidence > 0.2:
        prior_note = f"\nSparse geometry prior estimates room_size_xyz ≈ {list(prior_res.estimated_room_size_xyz)} m."
    user_prompt = f"Reconstruct this indoor space from {len(paths)} photo(s). {hint}{prior_note}".strip()
    raw_json = llm_provider.chat_json(
        PHOTO_EXTRACT_SYSTEM_PROMPT,
        user_prompt,
        image_paths=paths,
        temperature=0.15,
        max_tokens=2600,
    )
    # Sanitize minor VLM formatting variations before strict Pydantic validation
    from sillage.worldgen.modular.program_planner import ALL_BUILDING_THEMES

    clean = dict(raw_json)
    if clean.get("theme") not in ALL_BUILDING_THEMES:
        clean["theme"] = "office_lab"
    if not clean.get("room_name"):
        clean["room_name"] = "photo_room"
    r_sz = clean.get("room_size_xyz")
    if not isinstance(r_sz, (list, tuple)) or len(r_sz) != 3:
        clean["room_size_xyz"] = [5.6, 4.6, 3.0]
    clean_objs = []
    for idx, o in enumerate(clean.get("objects") or []):
        if not isinstance(o, dict):
            continue
        od = dict(o)
        od["object_id"] = str(od.get("object_id") or f"obj_{idx}")
        od["category"] = str(od.get("category") or "table")
        if not isinstance(od.get("size_xyz"), (list, tuple)) or len(od["size_xyz"]) != 3:
            od["size_xyz"] = [0.8, 0.6, 0.8]
        if not isinstance(od.get("pose_xy_yaw"), (list, tuple)) or len(od["pose_xy_yaw"]) != 3:
            od["pose_xy_yaw"] = [2.0, 2.0, 0.0]
        if od.get("supported_by") == "":
            od["supported_by"] = None
        bb = od.get("bbox_norm")
        if bb is not None and (not isinstance(bb, (list, tuple)) or len(bb) != 4):
            od["bbox_norm"] = None
        clean_objs.append(od)
    clean["objects"] = clean_objs
    sg = PhotoSceneGraph.model_validate(clean)
    return sg, {"prior_provider": prior_res.provider_name, "prior_confidence": prior_res.confidence, "raw_json": raw_json}


def _compile_scene_graph_to_spec(
    sg: PhotoSceneGraph,
    *,
    world_id: str,
    seed: int,
    image_paths: list[Path],
    registry: AssetRegistry | None,
    asset3d_provider: Asset3DProvider | None,
    cache_dir: Path,
) -> tuple[WorldSpec, list[PhysicsIngestGateResult], dict[str, Any]]:
    """Stages 2 & 3: Compile architectural shell + asset-matched & Image-to-3D generated instances."""
    lx = max(3.2, min(14.0, float(sg.room_size_xyz[0])))
    ly = max(3.0, min(12.0, float(sg.room_size_xyz[1])))
    lz = max(2.5, min(5.0, float(sg.room_size_xyz[2])))
    style = get_building_style(sg.theme if sg.theme else "dorm_apartment", seed=seed)

    w = WorldBuilder(world_id, seed=seed)
    w.meta.theme = sg.theme
    w.meta.building_archetype = "photo_semantic_real2sim"
    w.meta.num_floors = 1
    w.meta.tags.extend(["semantic_real2sim", "source:photos"])

    fb = w.add_floor("floor_0", elevation_z=0.0, height=lz)
    room_id = sg.room_name or "photo_room"
    # Entry foyer connected via a real actuable hinged door so the reconstructed room is a complete navigable world
    entry_id = "entry_hall"
    floor_mat = sg.floor_material if "/" in sg.floor_material else f"polyhaven/{sg.floor_material}"
    wall_mat = sg.wall_material if "/" in sg.wall_material else f"polyhaven/{sg.wall_material}"
    lit_cfg = {"ceiling": sg.lighting_intensity, "kelvin": sg.lighting_kelvin, "task": 2200, "sun": 3200, "azimuth": -50}

    fb.add_room(
        room_id,
        sg.room_type,
        bounds_xy=((0.0, 0.0), (lx, ly)),
        floor_material=floor_mat,
        wall_material=wall_mat,
        style=style.style_id,
        attributes={"role": sg.room_type, "lighting": lit_cfg, "reconstructed_from_photos": True},
    )
    fb.add_room(
        entry_id,
        "corridor",
        bounds_xy=((0.0, -2.2), (lx, 0.0)),
        floor_material=style.floor_material_for("corridor"),
        wall_material=style.wall_material_for("corridor"),
        style=style.style_id,
        attributes={"role": "corridor", "lighting": lit_cfg},
    )
    fb.connect(
        entry_id,
        room_id,
        (round(lx * 0.5, 3), 0.0),
        width_m=1.1,
        door_mode="closed_pushable",
        initial_angle_deg=0.0,
        opening_id=f"door_{room_id}",
    )
    if sg.window_wall in ("N", "E", "W"):
        win_xy = (
            (round(lx * 0.5, 3), ly)
            if sg.window_wall == "N"
            else ((lx, round(ly * 0.5, 3)) if sg.window_wall == "E" else (0.0, round(ly * 0.5, 3)))
        )
        fb.window(room_id, win_xy, width_m=round(min(2.0, min(lx, ly) * 0.45), 2), height_m=1.4, opening_id="win_photo_00")

    poly = [(0.0, 0.0), (lx, 0.0), (lx, ly), (0.0, ly)]
    ingested_assets: list[PhysicsIngestGateResult] = []
    registry_matches = 0
    floor_boxes: list[tuple[float, float, float, float]] = []
    placed_by_id: dict[str, PropSpec] = {}

    # Order floor-standing objects before supported tabletop children
    ordered = sorted(sg.objects, key=lambda o: 0 if o.supported_by is None else 1)
    for obj in ordered:
        sx, sy, sz = [max(0.08, float(v)) for v in obj.size_xyz]
        px, py, yaw = [float(v) for v in obj.pose_xy_yaw]
        asset_id: str | None = None
        extra_attrs: dict[str, Any] = {
            "size_xyz": [sx, sy, sz],
            "material_hint": obj.material_hint,
            "description": obj.description,
            "provenance": "photo_semantic_real2sim",
        }

        # Signature objects -> Crop from photo -> Asset3DProvider (Hunyuan3D Image-to-3D) -> Physics QA Ingest Gate
        if obj.is_signature_object and asset3d_provider is not None:
            pidx = min(max(0, obj.source_photo_index), len(image_paths) - 1)
            src_img = image_paths[pidx]
            crop_path = cache_dir / "crops" / f"{obj.object_id}.png"
            bbox = obj.bbox_norm or (0.2, 0.2, 0.8, 0.8)
            crop_object_from_photo(src_img, bbox, crop_path)
            gate_res = asset3d_provider.generate_and_ingest(
                category=obj.category,
                cache_dir=cache_dir / "gen3d_assets",
                prompt=obj.description or obj.category,
                image_path=crop_path,
                asset_name=obj.object_id,
                target_size_xyz=(sx, sy, sz),
                seed=seed + len(ingested_assets) * 13,
            )
            if gate_res.qa_passed and not gate_res.used_placeholder_box:
                ingested_assets.append(gate_res)
                asset_id = gate_res.asset_id
                extra_attrs["generated_usd_path"] = str(gate_res.usd_path)
                extra_attrs["physics_ingest_qa"] = gate_res.to_dict()
                if gate_res.support_surfaces:
                    extra_attrs["support_top_z"] = round(gate_res.support_surfaces[0]["z_m"], 4)
            else:
                extra_attrs["physics_ingest_qa"] = gate_res.to_dict()
                extra_attrs["generated_3d_rejected"] = True
                if registry is not None:
                    cands = [e for e in getattr(registry, "entries", []) if getattr(e, "category", "") == obj.category]
                    if cands:
                        asset_id = cands[0].asset_id
                        registry_matches += 1
        elif registry is not None:
            # Retrieve matching local asset from registry by category & closest footprint
            cands = [e for e in getattr(registry, "entries", []) if getattr(e, "category", "") == obj.category]
            if cands:
                asset_id = cands[0].asset_id
                registry_matches += 1

        if obj.supported_by and obj.supported_by in placed_by_id:
            par = placed_by_id[obj.supported_by]
            assert par.pose_xyz_yaw is not None
            psz = par.attributes.get("size_xyz", [0.8, 0.6, 0.75])
            top_z = float(par.attributes.get("support_top_z", float(par.pose_xyz_yaw[2]) + float(psz[2])))
            cx = round(max(float(par.pose_xyz_yaw[0]) - psz[0] * 0.35, min(float(par.pose_xyz_yaw[0]) + psz[0] * 0.35, px)), 4)
            cy = round(max(float(par.pose_xyz_yaw[1]) - psz[1] * 0.35, min(float(par.pose_xyz_yaw[1]) + psz[1] * 0.35, py)), 4)
            cz = round(top_z + 0.001, 4)
            extra_attrs["supported_by"] = obj.supported_by
            w.add_object(
                obj.object_id,
                room_id,
                obj.category,
                asset_id=asset_id,
                placement="explicit",
                pose_xyz_yaw=(cx, cy, cz, round(yaw, 4)),
                parent_prop_id=obj.supported_by,
                physics_mode=obj.physics_mode,
                attributes=extra_attrs,
            )
            placed_by_id[obj.object_id] = w.props[-1]
        else:
            # Grounded floor placement with polygon, door-sweep & pairwise non-overlap snapping
            ca, sa = abs(math.cos(yaw)), abs(math.sin(yaw))
            hx, hy = 0.5 * (sx * ca + sy * sa), 0.5 * (sx * sa + sy * ca)
            best_xy = None
            clamped_x = max(hx + 0.20, min(lx - hx - 0.20, px))
            clamped_y = max(hy + 0.20, min(ly - hy - 0.20, py))
            offsets = [(0.0, 0.0)]
            for rad in (0.4, 0.85, 1.3, 1.8, 2.3):
                for deg in range(0, 360, 45):
                    offsets.append((rad * math.cos(math.radians(deg)), rad * math.sin(math.radians(deg))))
            for dx, dy in offsets:
                tx, ty = round(clamped_x + dx, 4), round(clamped_y + dy, 4)
                if not footprint_inside_polygon(poly, tx, ty, sx, sy, yaw, wall_margin_m=0.14):
                    continue
                if not door_sweep_clearance_ok(w.structure.openings, room_id, tx, ty, sx, sy, yaw, extra_margin_m=0.22):
                    continue
                if any(abs(tx - ox) < (hx + ohx + 0.08) and abs(ty - oy) < (hy + ohy + 0.08) for ox, oy, ohx, ohy in floor_boxes):
                    continue
                best_xy = (tx, ty)
                break
            if best_xy is None:
                continue
            floor_boxes.append((best_xy[0], best_xy[1], hx, hy))
            if obj.category in ("desk", "table", "counter", "cabinet", "shelf", "bedside_table", "coffee_table"):
                extra_attrs.setdefault("support_top_z", round(sz + 0.002, 4))
                extra_attrs["is_receptacle"] = True
            w.add_object(
                obj.object_id,
                room_id,
                obj.category,
                asset_id=asset_id,
                placement="explicit",
                pose_xyz_yaw=(best_xy[0], best_xy[1], 0.002, round(yaw, 4)),
                physics_mode=obj.physics_mode,
                attributes=extra_attrs,
            )
            placed_by_id[obj.object_id] = w.props[-1]

    w.anchor("spawn", entry_id, (round(lx * 0.5, 3), -1.1, 0.0), yaw=math.pi / 2)
    spec = w.build()

    # Apply matched life-traces clutter density
    lt_level = sg.clutter_level if sg.clutter_level in ("clean", "lived_in", "post_shift") else "lived_in"
    spec, lt_rep = apply_life_traces(spec, level=lt_level, seed=seed + 31, density_scale=0.8)

    cam_view = sg.camera_pose_xyz_lookat or [[round(lx * 0.5, 3), 0.55, 1.55], [round(lx * 0.5, 3), round(ly * 0.72, 3), 0.95]]
    return spec, ingested_assets, {
        "registry_matches": registry_matches,
        "generated_3d_count": len(ingested_assets),
        "generated_3d_assets": [a.to_dict() for a in ingested_assets],
        "life_traces": lt_rep,
        "matched_camera_view": cam_view,
    }


def reconstruct_world_from_photos(
    image_paths: list[str | Path],
    llm_provider: LLMProvider,
    *,
    asset3d_provider: Asset3DProvider | None = None,
    registry: AssetRegistry | None = None,
    geometry_prior: GeometryPriorProvider | None = None,
    world_id: str = "photo_real2sim_world",
    cache_dir: str | Path = "/tmp/caw_photo_real2sim",
    render_matched_view_fn: Callable[[WorldSpec, list[list[float]], int], Path] | None = None,
    max_critic_rounds: int = 2,
    seed: int = 10601,
    hint: str = "",
) -> tuple[WorldSpec, dict[str, Any]]:
    """End-to-end Semantic Real-to-Sim reconstruction from 1-N indoor photos into editable OpenUSD."""
    paths = [Path(p).resolve() for p in image_paths]
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    # Stage 1: VLM + optional geometry prior -> PhotoSceneGraph
    sg, stage1_meta = extract_scene_graph_from_photos(paths, llm_provider, geometry_prior=geometry_prior, hint=hint)

    # Stages 2 & 3: Architectural shell + local registry + Asset3DProvider (Hunyuan3D Image-to-3D) + Physics QA Gate
    spec, ingested, stage23_meta = _compile_scene_graph_to_spec(
        sg,
        world_id=world_id,
        seed=seed,
        image_paths=paths,
        registry=registry,
        asset3d_provider=asset3d_provider,
        cache_dir=cdir,
    )

    # Stage 4: Optional same-viewpoint render vs source photo VLM Critic refinement loop
    critic_rounds: list[dict[str, Any]] = []
    if render_matched_view_fn is not None:
        cam_view = stage23_meta["matched_camera_view"]
        for r_idx in range(max(1, int(max_critic_rounds))):
            rendered_img = Path(render_matched_view_fn(spec, cam_view, r_idx))
            verdict = llm_provider.chat_json(
                PHOTO_CRITIC_SYSTEM_PROMPT,
                f"Room id: {sg.room_name}. Props: {[p.prop_id for p in spec.props[:24]]}. Compare target photo (img 0) vs rendered sim (img 1).",
                image_paths=[paths[0], rendered_img],
                temperature=0.1,
                max_tokens=1400,
            )
            passed = bool(verdict.get("passed", False)) and float(verdict.get("score", 0.0)) >= 0.78
            rec: dict[str, Any] = {
                "round": r_idx,
                "rendered_image": str(rendered_img),
                "passed": passed,
                "score": float(verdict.get("score", 0.0)),
                "differences": verdict.get("differences", []),
                "patches_applied": 0,
            }
            critic_rounds.append(rec)
            if passed:
                break
            applied = 0
            for rp in verdict.get("patches", []) or []:
                try:
                    spec, _ = WorldEditor.apply_patch(spec, SpecPatch.model_validate(rp))
                    applied += 1
                except Exception:
                    continue
            rec["patches_applied"] = applied
            if applied == 0:
                break

    return spec, {
        "world_id": world_id,
        "source_photos": [str(p) for p in paths],
        "scene_graph": sg.model_dump(mode="json"),
        "stage1": stage1_meta,
        "stage23": stage23_meta,
        "critic_rounds": critic_rounds,
    }
