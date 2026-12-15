"""Unified 3D asset physics ingest & QA pipeline.

Takes raw meshes (.glb, .obj, .usd/.usda/.usdc) from any AssetProvider
(including Hunyuan3D 2.0, local drop-in, or procedural tools) and produces a
simulation-ready, Z-up, metric, grounded, collision-verified OpenUSD asset
with support surface annotations and registry metadata.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from .collision_builder import parts as compound_collider_parts
from .profiles import BOUNDS as CATEGORY_BOUNDS
from .providers.base import RawAssetBundle
from .registry import AssetEntry, AssetRegistry

# Default physical properties by semantic category: (mass_kg, static_friction, dynamic_friction)
CATEGORY_PHYSICS: dict[str, tuple[float, float, float]] = {
    "hospital_bed": (85.0, 0.75, 0.65),
    "medical_monitor": (18.0, 0.70, 0.60),
    "iv_stand": (8.0, 0.65, 0.55),
    "fume_hood": (160.0, 0.80, 0.70),
    "lab_bench": (90.0, 0.75, 0.65),
    "microscope": (6.5, 0.70, 0.60),
    "checkout_counter": (110.0, 0.80, 0.70),
    "display_fridge": (140.0, 0.80, 0.70),
    "rubble_pile": (35.0, 0.90, 0.80),
    "desk": (32.0, 0.75, 0.65),
    "chair": (9.0, 0.70, 0.60),
    "office_chair": (14.0, 0.60, 0.50),
    "bed": (65.0, 0.75, 0.65),
    "sofa": (55.0, 0.80, 0.70),
    "cabinet": (45.0, 0.75, 0.65),
    "bookshelf": (40.0, 0.75, 0.65),
    "cardboard_box": (4.0, 0.75, 0.65),
    "storage_box": (6.0, 0.70, 0.60),
    "wheelchair": (18.0, 0.45, 0.35),
    "crash_cart": (42.0, 0.50, 0.40),
    "pallet_jack": (68.0, 0.55, 0.45),
    "control_cabinet": (95.0, 0.80, 0.70),
    "safety_cone": (2.4, 0.70, 0.60),
    "pallet_stack": (135.0, 0.85, 0.75),
    "mannequin": (12.0, 0.70, 0.60),
    "vending_machine": (175.0, 0.80, 0.70),
    "luggage_cart": (34.0, 0.45, 0.35),
    "minibar_cabinet": (44.0, 0.75, 0.65),
    "luggage_rack": (6.5, 0.70, 0.60),
}

OPEN_FURNITURE_CATEGORIES = {
    "sofa",
    "desk",
    "table",
    "coffee_table",
    "dining_table",
    "conference_table",
    "chair",
    "office_chair",
    "armchair",
    "shelf",
    "bookshelf",
    "rack",
    "storage_rack",
    "industrial_rack",
    "lab_bench",
}


@dataclass
class MeshData:
    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (M, 3) int32
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None
    base_color_rgb: tuple[float, float, float] = (0.72, 0.72, 0.70)
    roughness: float = 0.6
    metallic: float = 0.05
    base_color_image_bytes: bytes | None = None
    base_color_image_ext: str = ".png"


def _load_obj(path: Path) -> MeshData:
    verts: list[tuple[float, float, float]] = []
    uvs_raw: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if tokens[0] == "v" and len(tokens) >= 4:
            verts.append((float(tokens[1]), float(tokens[2]), float(tokens[3])))
        elif tokens[0] == "vt" and len(tokens) >= 3:
            uvs_raw.append((float(tokens[1]), float(tokens[2])))
        elif tokens[0] == "f" and len(tokens) >= 4:
            idxs = []
            for tok in tokens[1:]:
                vi = int(tok.split("/")[0])
                idxs.append(vi - 1 if vi > 0 else len(verts) + vi)
            for k in range(1, len(idxs) - 1):
                faces.append((idxs[0], idxs[k], idxs[k + 1]))
    if not verts or not faces:
        raise ValueError(f"Empty OBJ mesh: {path}")
    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    uv_arr = (
        np.asarray(uvs_raw, dtype=np.float32)
        if len(uvs_raw) == len(verts)
        else None
    )
    return MeshData(vertices=v_arr, faces=f_arr, uvs=uv_arr)


_GLTF_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _read_gltf_accessor(gltf: dict, bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = _GLTF_COMPONENT_DTYPE[acc["componentType"]]
    ncomp = _GLTF_TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = bv.get("byteStride")
    item_size = np.dtype(dtype).itemsize * ncomp
    if not stride or stride == item_size:
        arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * ncomp, offset=offset)
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr
    out = np.empty((count, ncomp), dtype=dtype)
    for i in range(count):
        pos = offset + i * stride
        out[i] = np.frombuffer(bin_chunk, dtype=dtype, count=ncomp, offset=pos)
    return out if ncomp > 1 else out.reshape(-1)


def _load_glb(path: Path) -> MeshData:
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"Invalid GLB header: {path}")
    json_chunk = b""
    bin_chunk = b""
    offset = 12
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            json_chunk = chunk_data
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = chunk_data
    gltf = json.loads(json_chunk.decode("utf-8"))

    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    has_all_uvs = True
    vert_offset = 0

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _read_gltf_accessor(gltf, bin_chunk, attrs["POSITION"]).astype(np.float32)
            if "indices" in prim:
                idx = _read_gltf_accessor(gltf, bin_chunk, prim["indices"]).astype(np.int32).reshape(-1)
            else:
                idx = np.arange(len(pos), dtype=np.int32)
            tri = idx[: (len(idx) // 3) * 3].reshape(-1, 3) + vert_offset
            all_verts.append(pos)
            all_faces.append(tri)
            if "TEXCOORD_0" in attrs:
                all_uvs.append(
                    _read_gltf_accessor(gltf, bin_chunk, attrs["TEXCOORD_0"]).astype(np.float32)
                )
            else:
                has_all_uvs = False
            vert_offset += len(pos)

    if not all_verts or not all_faces:
        raise ValueError(f"GLB contains no triangle geometry: {path}")

    verts = np.concatenate(all_verts, axis=0)
    faces = np.concatenate(all_faces, axis=0)
    uvs = np.concatenate(all_uvs, axis=0) if (has_all_uvs and all_uvs) else None

    base_rgb = (0.72, 0.72, 0.70)
    roughness = 0.6
    metallic = 0.05
    img_bytes = None
    img_ext = ".png"

    materials = gltf.get("materials", [])
    if materials:
        pbr = materials[0].get("pbrMetallicRoughness", {})
        if "baseColorFactor" in pbr and len(pbr["baseColorFactor"]) >= 3:
            f = pbr["baseColorFactor"]
            base_rgb = (float(f[0]), float(f[1]), float(f[2]))
        roughness = float(pbr.get("roughnessFactor", roughness))
        metallic = float(pbr.get("metallicFactor", metallic))
        tex_info = pbr.get("baseColorTexture")
        if tex_info is not None and "textures" in gltf and "images" in gltf:
            tex = gltf["textures"][tex_info["index"]]
            if "source" in tex:
                img = gltf["images"][tex["source"]]
                if "bufferView" in img:
                    bv = gltf["bufferViews"][img["bufferView"]]
                    bo = int(bv.get("byteOffset", 0))
                    bl = int(bv["byteLength"])
                    img_bytes = bin_chunk[bo : bo + bl]
                    mime = img.get("mimeType", "image/png")
                    img_ext = ".jpg" if "jpeg" in mime or "jpg" in mime else ".png"

    return MeshData(
        vertices=verts,
        faces=faces,
        uvs=uvs,
        base_color_rgb=base_rgb,
        roughness=roughness,
        metallic=metallic,
        base_color_image_bytes=img_bytes,
        base_color_image_ext=img_ext,
    )


def _load_usd_meshes(path: Path) -> MeshData:
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise ValueError(f"Failed to open USD: {path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    v_off = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not indices:
            continue
        xf = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        v_local = np.asarray(pts, dtype=np.float64)
        v_hom = np.concatenate([v_local, np.ones((len(v_local), 1))], axis=1)
        v_world = (v_hom @ xf)[:, :3].astype(np.float32)
        tris = []
        cursor = 0
        for c in counts:
            c_int = int(c)
            poly = [int(indices[cursor + k]) + v_off for k in range(c_int)]
            cursor += c_int
            for k in range(1, c_int - 1):
                tris.append((poly[0], poly[k], poly[k + 1]))
        if tris:
            all_v.append(v_world)
            all_f.append(np.asarray(tris, dtype=np.int32))
            v_off += len(v_world)
    if not all_v:
        raise ValueError(f"No UsdGeom.Mesh prims found in {path}")
    return MeshData(
        vertices=np.concatenate(all_v, axis=0),
        faces=np.concatenate(all_f, axis=0),
    )


def _rotate_y_up_to_z_up(verts: np.ndarray) -> np.ndarray:
    """Convert right-handed Y-up (glTF/OBJ) to Z-up: (x, y, z) -> (x, -z, y)."""
    out = np.empty_like(verts)
    out[:, 0] = verts[:, 0]
    out[:, 1] = -verts[:, 2]
    out[:, 2] = verts[:, 1]
    return out


def _rotate_z(verts: np.ndarray, yaw_rad: float) -> np.ndarray:
    if abs(yaw_rad) < 1e-8:
        return verts
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    out = verts.copy()
    out[:, 0] = c * verts[:, 0] - s * verts[:, 1]
    out[:, 1] = s * verts[:, 0] + c * verts[:, 1]
    return out


def _front_axis_to_yaw(front_axis: str) -> float:
    mapping = {
        "+Y": 0.0,
        "-Y": math.pi,
        "+X": math.pi / 2.0,
        "-X": -math.pi / 2.0,
    }
    return mapping.get(front_axis.upper(), 0.0)


def _extract_support_surfaces(verts: np.ndarray, faces: np.ndarray) -> list[dict[str, Any]]:
    """Detect upward-facing horizontal planes suitable for placing tabletop props."""
    if len(faces) == 0:
        return []
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    valid = areas > 1e-6
    if not np.any(valid):
        return []
    normals = cross[valid] / (2.0 * areas[valid, None])
    up_mask = normals[:, 2] > 0.88
    if not np.any(up_mask):
        return []
    up_faces = faces[valid][up_mask]
    up_areas = areas[valid][up_mask]
    z_max = float(verts[:, 2].max())
    if z_max < 0.25:
        return []
    # Cluster upward triangles by height in 5 cm bins, ignoring the bottom base (< 25 cm)
    centers = verts[up_faces].mean(axis=1)
    bins: dict[int, list[int]] = {}
    for idx, c in enumerate(centers):
        if c[2] < 0.25:
            continue
        b = int(round(c[2] / 0.05))
        bins.setdefault(b, []).append(idx)

    surfaces: list[dict[str, Any]] = []
    for b, idxs in sorted(bins.items(), key=lambda kv: -kv[0]):
        area_sum = float(up_areas[idxs].sum())
        if area_sum < 0.06:
            continue
        pts = verts[up_faces[idxs]].reshape(-1, 3)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        z_level = float(np.median(pts[:, 2]))
        surfaces.append(
            {
                "z_m": round(z_level, 4),
                "bounds_xy": [[round(x0, 4), round(y0, 4)], [round(x1, 4), round(y1, 4)]],
                "area_m2": round(area_sum, 4),
            }
        )
        if len(surfaces) >= 4:
            break
    return surfaces


def _choose_scale_factors(
    size: np.ndarray,
    category: str,
    target_height_m: float | None,
    target_size_xyz: tuple[float, float, float] | None,
) -> np.ndarray:
    safe = np.maximum(size, 1e-5)
    if target_size_xyz is not None:
        return np.asarray(target_size_xyz, dtype=np.float32) / safe
    if target_height_m is not None and target_height_m > 0:
        s = float(target_height_m) / float(safe[2])
        return np.array([s, s, s], dtype=np.float32)
    bounds = CATEGORY_BOUNDS.get(category.lower())
    if bounds is not None:
        (_, _), (_, _), (z_lo, z_hi) = bounds
        mid_h = 0.5 * (z_lo + z_hi)
        s = mid_h / float(safe[2])
        return np.array([s, s, s], dtype=np.float32)
    # Default: if asset is clearly in cm (> 10 m tall) or mm (> 100 m), rescale to ~1 m
    if safe[2] > 20.0:
        s = 1.0 / float(safe[2])
        return np.array([s, s, s], dtype=np.float32)
    return np.ones(3, dtype=np.float32)


def qa_asset_usd(usd_path: Path) -> dict[str, Any]:
    """Run structural, grounding, and collider-alignment QA on an ingested USD asset."""
    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        return {"passed": False, "errors": ["failed_to_open_usd"]}

    errors: list[str] = []
    if UsdGeom.GetStageUpAxis(stage) != "Z":
        errors.append(f"up_axis_not_Z:{UsdGeom.GetStageUpAxis(stage)}")
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    if abs(mpu - 1.0) > 1e-4:
        errors.append(f"meters_per_unit_not_1:{mpu}")

    root = stage.GetDefaultPrim()
    if not root or not root.IsValid():
        return {"passed": False, "errors": [*errors, "missing_default_prim"]}

    vis_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    vis_box = vis_cache.ComputeWorldBound(root).ComputeAlignedRange()
    if vis_box.IsEmpty():
        return {"passed": False, "errors": [*errors, "empty_visual_bounds"]}

    vmin = [float(v) for v in vis_box.GetMin()]
    vmax = [float(v) for v in vis_box.GetMax()]
    size = [vmax[i] - vmin[i] for i in range(3)]
    if any(not math.isfinite(v) for v in vmin + vmax) or any(s <= 1e-4 for s in size):
        errors.append("degenerate_or_nonfinite_bounds")
    if abs(vmin[2]) > 0.005:
        errors.append(f"not_grounded_at_z0:{vmin[2]:.4f}")

    col_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide", "proxy"])
    collider_count = 0
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.Joint):
            errors.append(f"unexpected_joint:{prim.GetPath()}")
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            if enabled is False:
                continue
            collider_count += 1
            cb = col_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if cb.IsEmpty():
                errors.append(f"empty_collider:{prim.GetPath()}")
            else:
                for i in range(3):
                    if cb.GetMin()[i] < vmin[i] - 0.05 or cb.GetMax()[i] > vmax[i] + 0.05:
                        errors.append(f"collider_exceeds_visual:{prim.GetPath()}")
                        break
    if collider_count == 0:
        errors.append("missing_colliders")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "collider_count": collider_count,
        "aabb_min": [round(v, 4) for v in vmin],
        "aabb_max": [round(v, 4) for v in vmax],
        "size_xyz": [round(s, 4) for s in size],
    }


def ingest_asset(
    bundle: RawAssetBundle,
    output_dir: Path,
    *,
    registry_path: Path | None = None,
    front_yaw_deg: float | None = None,
    physics_qa_fn=None,
) -> AssetEntry:
    """Normalize, ground, build colliders, verify QA, and emit a simulation-ready USD asset."""
    mesh_path = Path(bundle.mesh_path).resolve()
    ext = mesh_path.suffix.lower()
    if ext == ".glb":
        mesh = _load_glb(mesh_path)
        src_up = bundle.up_axis or "Y"
    elif ext == ".obj":
        mesh = _load_obj(mesh_path)
        src_up = bundle.up_axis or "Y"
    elif ext in (".usd", ".usda", ".usdc"):
        mesh = _load_usd_meshes(mesh_path)
        src_up = bundle.up_axis or "Z"
    else:
        raise ValueError(f"Unsupported mesh extension for ingest: {ext}")

    verts = mesh.vertices.astype(np.float32)
    if not np.all(np.isfinite(verts)):
        raise ValueError("Input mesh contains non-finite vertex coordinates")

    if src_up.upper() == "Y":
        verts = _rotate_y_up_to_z_up(verts)

    yaw_rad = (
        math.radians(front_yaw_deg)
        if front_yaw_deg is not None
        else _front_axis_to_yaw(bundle.front_axis)
    )
    verts = _rotate_z(verts, yaw_rad)

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    raw_size = vmax - vmin
    scales = _choose_scale_factors(
        raw_size, bundle.category, bundle.target_height_m, bundle.target_size_xyz
    )
    verts = verts * scales[None, :]

    # Center XY on origin and ground bottom strictly at z = 0
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    cx = 0.5 * (vmin[0] + vmax[0])
    cy = 0.5 * (vmin[1] + vmax[1])
    z0 = vmin[2]
    verts[:, 0] -= cx
    verts[:, 1] -= cy
    verts[:, 2] -= z0

    final_size = tuple(float(v) for v in (verts.max(axis=0) - verts.min(axis=0)))
    support_surfaces = _extract_support_surfaces(verts, mesh.faces)

    cat = bundle.category.lower()
    asset_name = bundle.asset_name or mesh_path.stem
    asset_dir = Path(output_dir) / cat / asset_name
    asset_dir.mkdir(parents=True, exist_ok=True)
    usd_path = asset_dir / "instance.usd"

    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())

    # Write visual mesh
    vis_mesh = UsdGeom.Mesh.Define(stage, "/Asset/VisualMesh")
    vis_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in verts]))
    vis_mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
    vis_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(mesh.faces.reshape(-1).tolist()))
    vis_mesh.CreateSubdivisionSchemeAttr("none")
    extent_min = Gf.Vec3f(*map(float, verts.min(axis=0)))
    extent_max = Gf.Vec3f(*map(float, verts.max(axis=0)))
    vis_mesh.CreateExtentAttr(Vt.Vec3fArray([extent_min, extent_max]))
    if mesh.uvs is not None and len(mesh.uvs) == len(verts):
        pv = UsdGeom.PrimvarsAPI(vis_mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u[0]), float(u[1])) for u in mesh.uvs]))

    # Material binding (with embedded texture extraction if present)
    mat = UsdShade.Material.Define(stage, "/Asset/Material")
    shader = UsdShade.Shader.Define(stage, "/Asset/Material/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(mesh.roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(mesh.metallic))
    if mesh.base_color_image_bytes is not None and mesh.uvs is not None:
        tex_dir = asset_dir / "textures"
        tex_dir.mkdir(exist_ok=True)
        tex_file = tex_dir / f"albedo{mesh.base_color_image_ext}"
        tex_file.write_bytes(mesh.base_color_image_bytes)
        st_reader = UsdShade.Shader.Define(stage, "/Asset/Material/STReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex_shader = UsdShade.Shader.Define(stage, "/Asset/Material/AlbedoTex")
        tex_shader.CreateIdAttr("UsdUVTexture")
        tex_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./textures/{tex_file.name}")
        tex_shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        tex_rgb = tex_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_rgb)
    else:
        rgb_override = bundle.metadata.get("base_color_rgb") if isinstance(bundle.metadata, dict) else None
        rgb_val = tuple(float(v) for v in rgb_override) if (rgb_override and len(rgb_override) == 3) else mesh.base_color_rgb
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*rgb_val)
        )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(vis_mesh.GetPrim()).Bind(mat)

    # Physics material & colliders (compound guides for open furniture, convexDecomposition for general meshes)
    mass_kg, s_fric, d_fric = CATEGORY_PHYSICS.get(cat, (12.0, 0.75, 0.65))
    phys_mat = UsdShade.Material.Define(stage, "/Asset/PhysicsMaterial")
    p_api = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
    p_api.CreateStaticFrictionAttr(float(s_fric))
    p_api.CreateDynamicFrictionAttr(float(d_fric))
    p_api.CreateRestitutionAttr(0.05)

    if cat in OPEN_FURNITURE_CATEGORIES:
        for i, (center, scale) in enumerate(compound_collider_parts(cat, final_size)):
            c_prim = UsdGeom.Cube.Define(stage, f"/Asset/Collision_{i}")
            c_prim.CreateSizeAttr(1.0)
            c_prim.CreatePurposeAttr("guide")
            c_prim.AddTranslateOp().Set(Gf.Vec3d(*center))
            c_prim.AddScaleOp().Set(Gf.Vec3f(*scale))
            UsdPhysics.CollisionAPI.Apply(c_prim.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(c_prim.GetPrim()).Bind(
                phys_mat, materialPurpose="physics"
            )
        collider_mode = "compound_boxes"
    else:
        UsdPhysics.CollisionAPI.Apply(vis_mesh.GetPrim())
        m_col = UsdPhysics.MeshCollisionAPI.Apply(vis_mesh.GetPrim())
        m_col.CreateApproximationAttr("convexDecomposition")
        UsdShade.MaterialBindingAPI.Apply(vis_mesh.GetPrim()).Bind(
            phys_mat, materialPurpose="physics"
        )
        collider_mode = "convexDecomposition"

    root.GetPrim().SetCustomDataByKey("ingested_category", cat)
    root.GetPrim().SetCustomDataByKey("estimated_mass_kg", float(mass_kg))
    root.GetPrim().SetCustomDataByKey("collider_mode", collider_mode)
    stage.GetRootLayer().Save()

    qa = qa_asset_usd(usd_path)
    if physics_qa_fn is not None:
        qa["physics_drop"] = physics_qa_fn(usd_path, mass_kg)
        if not qa["physics_drop"].get("passed", True):
            qa["passed"] = False
            qa["errors"].append("physics_drop_failed")

    if not qa["passed"]:
        raise ValueError(f"Ingested asset failed QA ({usd_path}): {qa['errors']}")

    entry = AssetEntry(
        asset_id=f"{bundle.source}/{cat}/{asset_name}",
        source=bundle.source,
        category=cat,
        usd_path=str(usd_path.resolve()),
        articulated=False,
        extra={
            "prompt": bundle.prompt,
            "size_xyz_m": list(qa["size_xyz"]),
            "mass_kg": mass_kg,
            "friction": [s_fric, d_fric],
            "collider_mode": collider_mode,
            "support_surfaces": support_surfaces,
            "qa": qa,
            "provider_meta": bundle.metadata,
        },
    )

    meta_path = asset_dir / "asset_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "asset_id": entry.asset_id,
                "source": entry.source,
                "category": entry.category,
                "usd_path": entry.usd_path,
                "articulated": entry.articulated,
                "extra": entry.extra,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if registry_path is not None:
        reg_path = Path(registry_path)
        reg = AssetRegistry.load(reg_path) if reg_path.exists() else AssetRegistry([])
        reg.upsert(entry, save_path=reg_path)

    return entry
