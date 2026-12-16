"""Pluggable `Asset3DProvider` + strict Physics Ingest QA Gate (GLB/OBJ -> normalized OpenUSD).

Handles:
  1. Image-to-3D / Text-to-3D generation through `Asset3DProvider` (default `Hunyuan3DAssetProvider`).
  2. Strict Physics Ingest QA Gate (`ingest_generated_mesh`):
     - Loads raw `.glb` / `.obj` / `.ply` / `.usd` mesh (via `trimesh` when available or pure-USD box fallback)
     - Aligns Y-up -> Z-up orientation and shifts bottom-center strictly to `(0, 0, 0)`
     - Normalizes to real-world target height / `target_size_xyz`
     - Extracts flat top `support_surfaces` (for tabletop placement)
     - Builds simplified convex-hull / box physics collider + USD asset cached to local library with JSON manifest.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sillage.assets.providers.base import RawAssetBundle, RawAssetRequest
from sillage.assets.providers.hunyuan3d import Hunyuan3DProvider


@dataclass
class PhysicsIngestGateResult:
    """Verified physics-ready OpenUSD asset produced by the ingest QA gate."""

    asset_id: str
    category: str
    usd_path: Path
    source_mesh_path: Path
    size_xyz: tuple[float, float, float]
    bottom_z_after_norm: float
    support_surfaces: list[dict[str, Any]]
    collider_type: str
    vertex_count: int
    face_count: int
    cache_manifest_path: Path
    qa_passed: bool = True
    mesh_parsed: bool = True
    used_placeholder_box: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "category": self.category,
            "usd_path": str(self.usd_path),
            "source_mesh_path": str(self.source_mesh_path),
            "size_xyz": list(self.size_xyz),
            "bottom_z_after_norm": self.bottom_z_after_norm,
            "support_surfaces": self.support_surfaces,
            "collider_type": self.collider_type,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "cache_manifest_path": str(self.cache_manifest_path),
            "qa_passed": self.qa_passed,
            "mesh_parsed": self.mesh_parsed,
            "used_placeholder_box": self.used_placeholder_box,
            "warnings": self.warnings,
        }


class Asset3DProvider(ABC):
    """Abstract base class for pluggable Image-to-3D / Text-to-3D providers."""

    name: str = "asset3d"

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        ...

    @abstractmethod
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
        ...

    def generate_and_ingest(
        self,
        *,
        category: str,
        cache_dir: Path,
        prompt: str | None = None,
        image_path: Path | None = None,
        asset_name: str | None = None,
        target_height_m: float | None = None,
        target_size_xyz: tuple[float, float, float] | None = None,
        seed: int = 42,
    ) -> PhysicsIngestGateResult:
        raw_dir = Path(cache_dir) / "raw"
        bundle = self.generate(
            category=category,
            out_dir=raw_dir,
            prompt=prompt,
            image_path=image_path,
            asset_name=asset_name,
            target_height_m=target_height_m,
            target_size_xyz=target_size_xyz,
            seed=seed,
        )
        return ingest_generated_mesh(bundle, cache_dir=Path(cache_dir))


class Hunyuan3DAssetProvider(Asset3DProvider):
    """Reference `Asset3DProvider` backed by local Hunyuan3D 2.0 server."""

    name = "hunyuan3d"

    def __init__(self, base_url: str | None = None, **kwargs: Any) -> None:
        self._client = Hunyuan3DProvider(base_url=base_url, **kwargs)

    def health_check(self) -> dict[str, Any]:
        return self._client.health_check()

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
        req = RawAssetRequest(
            category=category,
            prompt=prompt,
            image_path=Path(image_path) if image_path else None,
            asset_name=asset_name,
            target_height_m=target_height_m,
            target_size_xyz=target_size_xyz,
            seed=seed,
        )
        return self._client.fetch(req, out_dir=Path(out_dir))


def _parse_glb_pure_python(glb_path: Path) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Zero-dependency binary glTF 2.0 (.glb) triangle mesh reader (extracts POSITION + indices)."""
    import struct

    data = glb_path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("Not a valid binary glTF 2.0 (.glb) file")
    pos = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk: bytes = b""
    while pos + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, pos)
        pos += 8
        chunk_data = data[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = chunk_data
    if not gltf_json or not bin_chunk:
        raise ValueError("Missing JSON or BIN chunk in .glb")

    accessors = gltf_json.get("accessors", [])
    bviews = gltf_json.get("bufferViews", [])

    def _read_accessor(acc_idx: int) -> list[Any]:
        acc = accessors[acc_idx]
        bv = bviews[acc["bufferView"]]
        offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        ctype = int(acc["componentType"])
        atype = str(acc["type"])
        fmt_map = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
        size_map = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
        comp_n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        stride = int(bv.get("byteStride") or (size_map[ctype] * comp_n))
        fmt = "<" + fmt_map[ctype] * comp_n
        out = []
        for i in range(count):
            vals = struct.unpack_from(fmt, bin_chunk, offset + i * stride)
            out.append(vals[0] if comp_n == 1 else vals)
        return out

    all_verts: list[tuple[float, float, float]] = []
    all_faces: list[tuple[int, int, int]] = []
    for mesh in gltf_json.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            v_off = len(all_verts)
            pts = _read_accessor(int(attrs["POSITION"]))
            all_verts.extend((float(p[0]), float(p[1]), float(p[2])) for p in pts)
            if "indices" in prim:
                idxs = [int(k) + v_off for k in _read_accessor(int(prim["indices"]))]
            else:
                idxs = [v_off + k for k in range(len(pts))]
            for k in range(0, len(idxs) - 2, 3):
                all_faces.append((idxs[k], idxs[k + 1], idxs[k + 2]))
    return all_verts, all_faces


def _load_mesh_verts_faces(mesh_path: Path, up_axis: str = "Y") -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[str]]:
    """Load vertices & triangles from `.glb`/`.obj`/`.ply` and convert to Z-up."""
    warnings: list[str] = []
    suffix = mesh_path.suffix.lower()
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    if suffix == ".obj":
        for line in mesh_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif parts[0] == "f" and len(parts) >= 4:
                idxs = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
                for k in range(1, len(idxs) - 1):
                    faces.append((idxs[0], idxs[k], idxs[k + 1]))
    elif suffix == ".glb":
        try:
            verts, faces = _parse_glb_pure_python(mesh_path)
        except Exception as exc:
            warnings.append(f"pure_glb_fallback:{exc}")
            try:
                import trimesh

                loaded = trimesh.load(str(mesh_path), force="mesh")
                if hasattr(loaded, "dump"):
                    loaded = loaded.dump(concatenate=True)
                verts = [(float(v[0]), float(v[1]), float(v[2])) for v in loaded.vertices]
                faces = [(int(f[0]), int(f[1]), int(f[2])) for f in loaded.faces]
            except Exception as exc2:
                warnings.append(f"trimesh_load_fallback:{exc2}")
    else:
        try:
            import trimesh

            loaded = trimesh.load(str(mesh_path), force="mesh")
            if hasattr(loaded, "dump"):
                loaded = loaded.dump(concatenate=True)
            verts = [(float(v[0]), float(v[1]), float(v[2])) for v in loaded.vertices]
            faces = [(int(f[0]), int(f[1]), int(f[2])) for f in loaded.faces]
        except Exception as exc:
            warnings.append(f"trimesh_load_fallback:{exc}")

    if (up_axis or "Y").upper() == "Y" and verts:
        # Rotate +90 deg around X: (x, y, z)_Y-up -> (x, -z, y)_Z-up
        verts = [(x, -z, y) for (x, y, z) in verts]
    return verts, faces, warnings


def _extract_support_surfaces(
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    size_xyz: tuple[float, float, float],
) -> list[dict[str, Any]]:
    """Detect upward-facing horizontal support planes suitable for placing tabletop objects."""
    sx, sy, sz = size_xyz
    if not verts or not faces:
        if sz >= 0.45 and sx >= 0.35 and sy >= 0.35:
            return [{"z_m": round(sz, 4), "bounds_xy": [[-round(sx * 0.42, 4), -round(sy * 0.42, 4)], [round(sx * 0.42, 4), round(sy * 0.42, 4)]], "area_m2": round(sx * sy * 0.70, 4)}]
        return []
    # Find triangles with upward normal nz > 0.90 in the upper half of the object
    up_pts: list[tuple[float, float, float]] = []
    for a, b, c in faces:
        if max(a, b, c) >= len(verts):
            continue
        ax, ay, az = verts[a]
        bx, by, bz = verts[b]
        cx, cy, cz = verts[c]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        mag = (nx * nx + ny * ny + nz * nz) ** 0.5
        if mag > 1e-8 and (nz / mag) > 0.90:
            zc = (az + bz + cz) / 3.0
            if zc >= sz * 0.45:
                up_pts.append(((ax + bx + cx) / 3.0, (ay + by + cy) / 3.0, zc))
    if not up_pts:
        return []
    # Cluster near highest horizontal band
    z_top = max(p[2] for p in up_pts)
    band = [p for p in up_pts if abs(p[2] - z_top) <= 0.05]
    if len(band) < 2:
        return []
    x0, x1 = min(p[0] for p in band), max(p[0] for p in band)
    y0, y1 = min(p[1] for p in band), max(p[1] for p in band)
    area = max(0.0, (x1 - x0) * (y1 - y0))
    if area < 0.04:
        return []
    return [{"z_m": round(z_top, 4), "bounds_xy": [[round(x0, 4), round(y0, 4)], [round(x1, 4), round(y1, 4)]], "area_m2": round(area, 4)}]


def ingest_generated_mesh(
    bundle: RawAssetBundle,
    *,
    cache_dir: Path,
) -> PhysicsIngestGateResult:
    """Physics Ingest QA Gate: normalize orientation/origin/scale, extract support surfaces, emit OpenUSD."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(bundle.mesh_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Generated mesh not found: {src_path}")

    digest = hashlib.sha256(src_path.read_bytes()).hexdigest()[:10]
    asset_id = f"{bundle.source}_{bundle.asset_name}_{digest}"
    asset_dir = cache_dir / asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)
    usd_path = asset_dir / f"{asset_id}.usd"

    verts, faces, warnings = _load_mesh_verts_faces(src_path, up_axis=bundle.up_axis)
    mesh_parsed = bool(verts and faces)
    used_placeholder_box = False

    if mesh_parsed:
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        zs = [v[2] for v in verts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)
        raw_dx = max(max_x - min_x, 1e-4)
        raw_dy = max(max_y - min_y, 1e-4)
        raw_dz = max(max_z - min_z, 1e-4)
        cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)

        if bundle.target_size_xyz is not None:
            tx, ty, tz = [float(v) for v in bundle.target_size_xyz]
            sx_f, sy_f, sz_f = tx / raw_dx, ty / raw_dy, tz / raw_dz
        elif bundle.target_height_m is not None:
            u = float(bundle.target_height_m) / raw_dz
            sx_f = sy_f = sz_f = u
        else:
            sx_f = sy_f = sz_f = 1.0

        # Shift bottom-center to (0, 0, 0) and apply real-world scale
        norm_verts = [
            ((x - cx) * sx_f, (y - cy) * sy_f, (z - min_z) * sz_f)
            for (x, y, z) in verts
        ]
        size_xyz = (
            round(raw_dx * sx_f, 4),
            round(raw_dy * sy_f, 4),
            round(raw_dz * sz_f, 4),
        )
        bottom_z = round(min(v[2] for v in norm_verts), 6)
    else:
        # Procedural box placeholder when mesh is empty or parser failed (explicitly fails QA!)
        used_placeholder_box = True
        warnings.append("empty_or_unparsed_mesh_placeholder_fallback")
        size_xyz = tuple(round(float(v), 4) for v in (bundle.target_size_xyz or (0.6, 0.6, bundle.target_height_m or 0.8)))
        hx, hy, hz = size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2]
        norm_verts = [
            (-hx, -hy, 0.0), (hx, -hy, 0.0), (hx, hy, 0.0), (-hx, hy, 0.0),
            (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
        ]
        faces = [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
            (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
        ]
        bottom_z = 0.0

    support_surfaces = _extract_support_surfaces(norm_verts, faces, size_xyz)

    # Write clean Z-up, meters-per-unit OpenUSD with visual mesh + convexHull collider
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("asset_id", asset_id)
    root.GetPrim().SetCustomDataByKey("category", bundle.category)
    root.GetPrim().SetCustomDataByKey("size_xyz", Gf.Vec3d(*size_xyz))
    root.GetPrim().SetCustomDataByKey("origin_convention", "bottom_center")

    mesh = UsdGeom.Mesh.Define(stage, "/Asset/VisualMesh")
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in norm_verts])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([idx for tri in faces for idx in tri])
    mesh.CreateExtentAttr([
        Gf.Vec3f(-size_xyz[0] * 0.5, -size_xyz[1] * 0.5, 0.0),
        Gf.Vec3f(size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2]),
    ])
    # Bind a clean neutral PBR UsdPreviewSurface so untextured Image-to-3D meshes shade realistically in RTX
    mat = UsdShade.Material.Define(stage, "/Asset/DefaultPBR")
    shader = UsdShade.Shader.Define(stage, "/Asset/DefaultPBR/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.68, 0.63, 0.56))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    # Simplified collision box proxy (always manifold & PhysX-safe)
    col = UsdGeom.Cube.Define(stage, "/Asset/ColliderProxy")
    col.CreateSizeAttr(1.0)
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    col_xf = UsdGeom.Xformable(col.GetPrim())
    col_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, size_xyz[2] * 0.5))
    col_xf.AddScaleOp().Set(Gf.Vec3f(*size_xyz))
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    mesh_col = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    mesh_col.CreateApproximationAttr("convexHull")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

    stage.GetRootLayer().Save()

    manifest_path = asset_dir / "asset_manifest.json"
    res = PhysicsIngestGateResult(
        asset_id=asset_id,
        category=bundle.category,
        usd_path=usd_path,
        source_mesh_path=src_path,
        size_xyz=size_xyz,
        bottom_z_after_norm=bottom_z,
        support_surfaces=support_surfaces,
        collider_type="convexHull+boxProxy",
        vertex_count=len(norm_verts),
        face_count=len(faces),
        cache_manifest_path=manifest_path,
        qa_passed=(mesh_parsed and not used_placeholder_box and abs(bottom_z) <= 1e-4 and all(s > 0.01 for s in size_xyz)),
        mesh_parsed=mesh_parsed,
        used_placeholder_box=used_placeholder_box,
        warnings=warnings,
    )
    manifest_path.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
    return res
