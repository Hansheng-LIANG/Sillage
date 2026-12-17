from __future__ import annotations

import functools
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from sillage.assets.registry import AssetEntry

WALL_THICKNESS = 0.14
FLOOR_THICKNESS = 0.16


def _new_stage(path: Path) -> Usd.Stage:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    return stage


def _define_physics_material(
    stage: Usd.Stage,
    path: str,
    static_friction: float,
    dynamic_friction: float,
    restitution: float = 0.0,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    phys = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys.CreateStaticFrictionAttr(static_friction)
    phys.CreateDynamicFrictionAttr(dynamic_friction)
    phys.CreateRestitutionAttr(restitution)
    return mat


def _bind_physics_material(prim: Usd.Prim, phys_mat: UsdShade.Material) -> None:
    binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
    binding_api.Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _define_pbr_material(
    stage: Usd.Stage,
    path: str,
    color_rgb: tuple[float, float, float] = (0.72, 0.72, 0.72),
    roughness: float = 0.65,
    metallic: float = 0.0,
    opacity: float = 1.0,
    pbr_entry: AssetEntry | None = None,
    uv_scale: tuple[float, float] = (1.0, 1.0),
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)

    if pbr_entry is not None and "diffuse" in pbr_entry.extra:
        st_reader = UsdShade.Shader.Define(stage, f"{path}/PrimvarSt")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

        uv_xform = UsdShade.Shader.Define(stage, f"{path}/UvTransform")
        uv_xform.CreateIdAttr("UsdTransform2d")
        uv_xform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(
            st_reader.ConnectableAPI(), "result"
        )
        uv_xform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(
            Gf.Vec2f(*uv_scale)
        )

        diff_tex = UsdShade.Shader.Define(stage, f"{path}/DiffuseTex")
        diff_tex.CreateIdAttr("UsdUVTexture")
        diff_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            pbr_entry.extra["diffuse"]
        )
        diff_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        diff_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        diff_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv_xform.ConnectableAPI(), "result"
        )
        diff_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            diff_tex.ConnectableAPI(), "rgb"
        )

        if "roughness" in pbr_entry.extra:
            r_tex = UsdShade.Shader.Define(stage, f"{path}/RoughTex")
            r_tex.CreateIdAttr("UsdUVTexture")
            r_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                pbr_entry.extra["roughness"]
            )
            r_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            r_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            r_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv_xform.ConnectableAPI(), "result"
            )
            r_tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
                r_tex.ConnectableAPI(), "r"
            )
        else:
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)

        if "normal" in pbr_entry.extra:
            n_tex = UsdShade.Shader.Define(stage, f"{path}/NormalTex")
            n_tex.CreateIdAttr("UsdUVTexture")
            n_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                pbr_entry.extra["normal"]
            )
            n_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            n_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(2.0, 2.0, 2.0, 1.0)
            )
            n_tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(-1.0, -1.0, -1.0, 0.0)
            )
            n_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            n_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            n_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv_xform.ConnectableAPI(), "result"
            )
            n_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                n_tex.ConnectableAPI(), "rgb"
            )
    else:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*color_rgb)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)

    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _define_emissive_material(
    stage: Usd.Stage,
    path: str,
    color_rgb: tuple[float, float, float] = (1.0, 0.98, 0.94),
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*color_rgb)
    )
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*color_rgb)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _emit_slab_with_cutouts(
    stage: Usd.Stage,
    base_path: str,
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    z_center: float,
    thickness: float,
    cutouts_xy: list[tuple[tuple[float, float], tuple[float, float]]],
    visual_mat: UsdShade.Material | None,
    phys_mat: UsdShade.Material | None,
    collider: bool,
    uv_tile_m: float = 2.0,
) -> None:
    """Emit a rectangular Floor/Ceiling slab minus zero or more rectangular cutouts."""
    from .geometry import subtract_cutouts_xy

    rects = subtract_cutouts_xy(bounds_xy, cutouts_xy) if cutouts_xy else [bounds_xy]
    if len(rects) == 1 and not cutouts_xy:
        (x0, y0), (x1, y1) = rects[0]
        _create_box_mesh(
            stage,
            base_path,
            center=((x0 + x1) * 0.5, (y0 + y1) * 0.5, z_center),
            size=(x1 - x0, y1 - y0, thickness),
            visual_mat=visual_mat,
            phys_mat=phys_mat,
            collider=collider,
            uv_tile_m=uv_tile_m,
        )
        return

    UsdGeom.Xform.Define(stage, base_path)
    for idx, ((sx0, sy0), (sx1, sy1)) in enumerate(rects):
        if (sx1 - sx0) < 0.04 or (sy1 - sy0) < 0.04:
            continue
        _create_box_mesh(
            stage,
            f"{base_path}/Strip_{idx:02d}",
            center=((sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5, z_center),
            size=(sx1 - sx0, sy1 - sy0, thickness),
            visual_mat=visual_mat,
            phys_mat=phys_mat,
            collider=collider,
            uv_tile_m=uv_tile_m,
        )


def _emit_slab_with_cutout(
    stage: Usd.Stage,
    base_path: str,
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    z_center: float,
    thickness: float,
    cutout_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    visual_mat: UsdShade.Material | None,
    phys_mat: UsdShade.Material | None,
    collider: bool,
    uv_tile_m: float = 2.0,
) -> None:
    """Emit a rectangular Floor/Ceiling slab, splitting cleanly around a single cutout."""
    _emit_slab_with_cutouts(
        stage,
        base_path,
        bounds_xy=bounds_xy,
        z_center=z_center,
        thickness=thickness,
        cutouts_xy=[cutout_xy] if cutout_xy is not None else [],
        visual_mat=visual_mat,
        phys_mat=phys_mat,
        collider=collider,
        uv_tile_m=uv_tile_m,
    )


def _create_box_mesh(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    yaw_rad: float = 0.0,
    visual_mat: UsdShade.Material | None = None,
    phys_mat: UsdShade.Material | None = None,
    collider: bool = True,
    dynamic_mass_kg: float | None = None,
    uv_tile_m: float = 1.5,
) -> UsdGeom.Mesh:
    """Create a UV-mapped box Mesh with optional PhysX collider and rigid body."""
    sx, sy, sz = size
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0

    # 24 vertices (4 per face) for crisp face normals & proper metric UVs
    points = [
        # +Z top
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
        # -Z bottom
        (-hx, hy, -hz),
        (hx, hy, -hz),
        (hx, -hy, -hz),
        (-hx, -hy, -hz),
        # +X
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (hx, hy, hz),
        (hx, -hy, hz),
        # -X
        (-hx, hy, -hz),
        (-hx, -hy, -hz),
        (-hx, -hy, hz),
        (-hx, hy, hz),
        # +Y
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, hy, hz),
        (hx, hy, hz),
        # -Y
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, -hy, hz),
        (-hx, -hy, hz),
    ]
    face_counts = [4] * 6
    face_indices = list(range(24))

    ux, uy, uz = sx / uv_tile_m, sy / uv_tile_m, sz / uv_tile_m
    uvs = [
        (0, 0),
        (ux, 0),
        (ux, uy),
        (0, uy),
        (0, 0),
        (ux, 0),
        (ux, uy),
        (0, uy),
        (0, 0),
        (uy, 0),
        (uy, uz),
        (0, uz),
        (0, 0),
        (uy, 0),
        (uy, uz),
        (0, uz),
        (0, 0),
        (ux, 0),
        (ux, uz),
        (0, uz),
        (0, 0),
        (ux, 0),
        (ux, uz),
        (0, uz),
    ]

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr(face_counts)
    mesh.CreateFaceVertexIndicesAttr(face_indices)
    mesh.CreateExtentAttr([Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, hy, hz)])

    primvars = UsdGeom.PrimvarsAPI(mesh)
    st = primvars.CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set([Gf.Vec2f(*uv) for uv in uvs])

    xform = UsdGeom.Xformable(mesh)
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    if abs(yaw_rad) > 1e-6:
        xform.AddRotateZOp().Set(math.degrees(yaw_rad))

    prim = mesh.GetPrim()
    if visual_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(visual_mat)
    if collider:
        UsdPhysics.CollisionAPI.Apply(prim)
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mesh_col.CreateApproximationAttr("boundingCube")
        if dynamic_mass_kg is not None:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass_api = UsdPhysics.MassAPI.Apply(prim)
            mass_api.CreateMassAttr(float(dynamic_mass_kg))
        if phys_mat is not None:
            _bind_physics_material(prim, phys_mat)
    return mesh


def _create_extruded_polygon_mesh(
    stage: Usd.Stage,
    path: str,
    poly_xy: list[tuple[float, float]],
    *,
    holes_xy: list[list[tuple[float, float]]] | None = None,
    z_bottom: float = -FLOOR_THICKNESS,
    z_top: float = 0.0,
    visual_mat: UsdShade.Material | None = None,
    phys_mat: UsdShade.Material | None = None,
    collider: bool = True,
    uv_tile_m: float = 2.0,
) -> UsdGeom.Mesh:
    """Create a closed extruded UsdGeom.Mesh from an arbitrary simple 2D polygon (+ optional holes)."""
    from sillage.specs.structure import (
        contains,
        ensure_ccw,
        polygon_area,
        polygon_signed_area,
        triangulate_polygon,
    )

    outer = ensure_ccw(poly_xy)
    valid_holes: list[list[tuple[float, float]]] = []
    for h in holes_xy or []:
        hp = [(float(p[0]), float(p[1])) for p in h]
        if len(hp) >= 3 and polygon_area(hp) >= 1e-5 and all(contains(outer, hx, hy) for hx, hy in hp):
            if polygon_signed_area(hp) > 0.0:
                hp.reverse()  # CW hole
            valid_holes.append(hp)

    verts2d, tris = triangulate_polygon(outer, holes=valid_holes or None)
    points: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    face_counts: list[int] = []
    face_indices: list[int] = []

    def _add_face(pts3: list[tuple[float, float, float]], uv2: list[tuple[float, float]]) -> None:
        base = len(points)
        points.extend(pts3)
        uvs.extend(uv2)
        face_counts.append(len(pts3))
        face_indices.extend(range(base, base + len(pts3)))

    inv_tile = 1.0 / max(1e-4, float(uv_tile_m))
    # Top face (+Z, CCW) & bottom face (-Z, CW)
    for i0, i1, i2 in tris:
        a, b, c = verts2d[i0], verts2d[i1], verts2d[i2]
        _add_face(
            [(a[0], a[1], z_top), (b[0], b[1], z_top), (c[0], c[1], z_top)],
            [(a[0] * inv_tile, a[1] * inv_tile), (b[0] * inv_tile, b[1] * inv_tile), (c[0] * inv_tile, c[1] * inv_tile)],
        )
        _add_face(
            [(a[0], a[1], z_bottom), (c[0], c[1], z_bottom), (b[0], b[1], z_bottom)],
            [(a[0] * inv_tile, a[1] * inv_tile), (c[0] * inv_tile, c[1] * inv_tile), (b[0] * inv_tile, b[1] * inv_tile)],
        )

    # Outer & hole side walls
    dz = max(1e-4, z_top - z_bottom)
    for ring in [outer, *valid_holes]:
        n = len(ring)
        for i in range(n):
            a = ring[i]
            b = ring[(i + 1) % n]
            elen = math.hypot(b[0] - a[0], b[1] - a[1])
            if elen < 1e-6:
                continue
            _add_face(
                [(a[0], a[1], z_bottom), (b[0], b[1], z_bottom), (b[0], b[1], z_top), (a[0], a[1], z_top)],
                [(0.0, 0.0), (elen * inv_tile, 0.0), (elen * inv_tile, dz * inv_tile), (0.0, dz * inv_tile)],
            )

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr(face_counts)
    mesh.CreateFaceVertexIndicesAttr(face_indices)
    if points:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        zs = [p[2] for p in points]
        mesh.CreateExtentAttr([Gf.Vec3f(min(xs), min(ys), min(zs)), Gf.Vec3f(max(xs), max(ys), max(zs))])

    primvars = UsdGeom.PrimvarsAPI(mesh)
    st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(*uv) for uv in uvs])

    prim = mesh.GetPrim()
    if visual_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(visual_mat)
    if collider:
        UsdPhysics.CollisionAPI.Apply(prim)
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mesh_col.CreateApproximationAttr("none")
        if phys_mat is not None:
            _bind_physics_material(prim, phys_mat)
    return mesh


@functools.lru_cache(maxsize=2048)
def _inspect_referenced_usd(
    usd_path: str,
    convert_y_up_to_z: bool = True,
) -> tuple[float, str, tuple[float, float, float], tuple[float, float, float]]:
    """Inspect a USD asset's units, up-axis, and axis-aligned bounding box in meters (Z-up)."""
    ref_stage = Usd.Stage.Open(usd_path)
    if ref_stage is None:
        return 1.0, "Z", (-0.3, -0.3, 0.0), (0.3, 0.3, 0.8)

    mpu = UsdGeom.GetStageMetersPerUnit(ref_stage) or 1.0
    up_axis = UsdGeom.GetStageUpAxis(ref_stage) or UsdGeom.Tokens.z
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    root_prim = ref_stage.GetDefaultPrim()
    if not root_prim or not root_prim.IsValid():
        root_prim = ref_stage.GetPseudoRoot()
    box = bbox_cache.ComputeWorldBound(root_prim).ComputeAlignedRange()
    if box.IsEmpty():
        return float(mpu), str(up_axis), (-0.3, -0.3, 0.0), (0.3, 0.3, 0.8)

    bmin = box.GetMin()
    bmax = box.GetMax()
    if convert_y_up_to_z and str(up_axis).upper() == "Y":
        # Rotate +90 deg about X maps (x, y, z) -> (x, -z, y)
        mn = (bmin[0] * mpu, -bmax[2] * mpu, bmin[1] * mpu)
        mx = (bmax[0] * mpu, -bmin[2] * mpu, bmax[1] * mpu)
    else:
        mn = (bmin[0] * mpu, bmin[1] * mpu, bmin[2] * mpu)
        mx = (bmax[0] * mpu, bmax[1] * mpu, bmax[2] * mpu)
    return float(mpu), str(up_axis), mn, mx
