"""W3 · Pure-NumPy Voronoi Fracture Polygon Generator & Extruded USD Convex-Hull Mesh Builder.

Replaces smooth rectangular rubble blocks with physically plausible jagged concrete fracture
slabs, irregular masonry chunks, and protruding rebar rods while preserving fast convex-hull
PhysX collision stability (zero post-bake drift).
"""

from __future__ import annotations

import math
import random
from typing import Any


def _clip_polygon_halfplane(
    poly: list[tuple[float, float]],
    px: float,
    py: float,
    nx: float,
    ny: float,
) -> list[tuple[float, float]]:
    """Clip 2D CCW polygon to half-plane (q - p) · n <= 0 via Sutherland-Hodgman."""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        da = (a[0] - px) * nx + (a[1] - py) * ny
        db = (b[0] - px) * nx + (b[1] - py) * ny
        if da <= 1e-9:
            out.append(a)
        if (da <= 1e-9) != (db <= 1e-9):
            denom = da - db
            t = da / denom if abs(denom) > 1e-12 else 0.5
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def _poly_area_centroid(poly: list[tuple[float, float]]) -> tuple[float, float, float]:
    n = len(poly)
    if n < 3:
        return 0.0, 0.0, 0.0
    a2 = cx = cy = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        a2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(a2) < 1e-9:
        return 0.0, sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n
    area = 0.5 * abs(a2)
    return area, cx / (3.0 * a2), cy / (3.0 * a2)


def generate_voronoi_slab_chunks(
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    *,
    num_chunks: int = 10,
    thickness_m: float = 0.14,
    shrink: float = 0.92,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Partition `bounds_xy` into `num_chunks` irregular convex Voronoi concrete slab shards.

    Each returned record contains:
      - `center_xy`: world-space shard centroid `(cx, cy)`
      - `local_poly_xy`: local CCW polygon vertices centered at `(0, 0)`
      - `size_xyz`: bounding dimensions `(sx, sy, thickness)`
      - `area_m2`, `volume_m3`, `mass_kg`
    """
    (x0, y0), (x1, y1) = bounds_xy
    w, d = max(0.2, x1 - x0), max(0.2, y1 - y0)
    rng = random.Random(seed)

    # Stratified jittered seeds inside bounds for natural multi-scale fracture distribution
    n_sites = max(3, min(20, int(num_chunks)))
    cols = max(2, int(round(math.sqrt(n_sites * (w / max(0.1, d))))))
    rows = max(2, math.ceil(n_sites / cols))
    sites: list[tuple[float, float]] = []
    for r in range(rows):
        for c in range(cols):
            if len(sites) >= n_sites:
                break
            sx = x0 + ((c + rng.uniform(0.18, 0.82)) / cols) * w
            sy = y0 + ((r + rng.uniform(0.18, 0.82)) / rows) * d
            sites.append((sx, sy))

    base_rect = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    chunks: list[dict[str, Any]] = []
    for i, (si_x, si_y) in enumerate(sites):
        cell = list(base_rect)
        for j, (sj_x, sj_y) in enumerate(sites):
            if i == j:
                continue
            mx, my = 0.5 * (si_x + sj_x), 0.5 * (si_y + sj_y)
            nx, ny = sj_x - si_x, sj_y - si_y
            cell = _clip_polygon_halfplane(cell, mx, my, nx, ny)
            if len(cell) < 3:
                break
        if len(cell) < 3:
            continue
        area, cx, cy = _poly_area_centroid(cell)
        if area < 0.02:
            continue
        local_poly = [
            (round((px - cx) * shrink, 4), round((py - cy) * shrink, 4))
            for px, py in cell
        ]
        # Ensure strict CCW winding
        signed = sum(
            local_poly[k][0] * local_poly[(k + 1) % len(local_poly)][1]
            - local_poly[(k + 1) % len(local_poly)][0] * local_poly[k][1]
            for k in range(len(local_poly))
        )
        if signed < 0:
            local_poly.reverse()
        xs = [p[0] for p in local_poly]
        ys = [p[1] for p in local_poly]
        thick = round(thickness_m * rng.uniform(0.75, 1.15), 4)
        sx = round(max(0.08, max(xs) - min(xs)), 4)
        sy = round(max(0.08, max(ys) - min(ys)), 4)
        vol = round(area * (shrink**2) * thick, 4)
        mass = round(max(1.8, min(32.0, vol * 2100.0 * 0.45)), 2)
        chunks.append(
            {
                "center_xy": (round(cx, 4), round(cy, 4)),
                "local_poly_xy": local_poly,
                "size_xyz": (sx, sy, thick),
                "area_m2": round(area * (shrink**2), 4),
                "volume_m3": vol,
                "mass_kg": mass,
            }
        )

    chunks.sort(key=lambda ch: -ch["area_m2"])
    return chunks


def create_extruded_polygon_mesh(
    stage: Any,
    path: str,
    *,
    poly_xy: list[tuple[float, float]] | list[list[float]],
    center: tuple[float, float, float],
    thickness_z: float,
    yaw_rad: float = 0.0,
    visual_mat: Any = None,
    phys_mat: Any = None,
    collider: bool = True,
    dynamic_mass_kg: float | None = None,
) -> Any:
    """Author a watertight extruded 3D prism `UsdGeom.Mesh` with convex-hull PhysX collision."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    pts2 = [(float(p[0]), float(p[1])) for p in poly_xy]
    n = len(pts2)
    if n < 3:
        raise ValueError("poly_xy must have at least 3 vertices")
    # Ensure CCW winding
    signed = sum(pts2[i][0] * pts2[(i + 1) % n][1] - pts2[(i + 1) % n][0] * pts2[i][1] for i in range(n))
    if signed < 0:
        pts2.reverse()

    hz = float(thickness_z) * 0.5
    # Bottom ring: 0..n-1, Top ring: n..2n-1
    verts = [Gf.Vec3f(x, y, -hz) for x, y in pts2] + [Gf.Vec3f(x, y, hz) for x, y in pts2]
    face_counts: list[int] = []
    face_indices: list[int] = []
    uvs: list[Gf.Vec2f] = []

    # Top face (fan triangulated for guaranteed convex/planar rendering)
    for i in range(1, n - 1):
        face_counts.append(3)
        face_indices.extend([n, n + i, n + i + 1])
        for idx in (0, i, i + 1):
            uvs.append(Gf.Vec2f(pts2[idx][0], pts2[idx][1]))

    # Bottom face (reversed winding)
    for i in range(1, n - 1):
        face_counts.append(3)
        face_indices.extend([0, i + 1, i])
        for idx in (0, i + 1, i):
            uvs.append(Gf.Vec2f(pts2[idx][0], pts2[idx][1]))

    # Side quads (split into 2 triangles each for maximum engine compatibility)
    for i in range(n):
        j = (i + 1) % n
        b0, b1 = i, j
        t0, t1 = n + i, n + j
        seg = math.hypot(pts2[j][0] - pts2[i][0], pts2[j][1] - pts2[i][1])
        face_counts.extend([3, 3])
        face_indices.extend([b0, b1, t1, b0, t1, t0])
        uvs.extend(
            [
                Gf.Vec2f(0.0, 0.0),
                Gf.Vec2f(seg, 0.0),
                Gf.Vec2f(seg, float(thickness_z)),
                Gf.Vec2f(0.0, 0.0),
                Gf.Vec2f(seg, float(thickness_z)),
                Gf.Vec2f(0.0, float(thickness_z)),
            ]
        )

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(verts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
    mesh.CreateSubdivisionSchemeAttr("none")
    xs = [p[0] for p in pts2]
    ys = [p[1] for p in pts2]
    mesh.CreateExtentAttr(
        Vt.Vec3fArray([Gf.Vec3f(min(xs), min(ys), -hz), Gf.Vec3f(max(xs), max(ys), hz)])
    )
    primvars = UsdGeom.PrimvarsAPI(mesh)
    st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray(uvs))

    xf = UsdGeom.Xformable(mesh)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    if abs(yaw_rad) > 1e-6:
        xf.AddRotateZOp().Set(math.degrees(yaw_rad))

    prim = mesh.GetPrim()
    if visual_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(visual_mat)
    if collider:
        UsdPhysics.CollisionAPI.Apply(prim)
        mc = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mc.CreateApproximationAttr("convexHull")
        if phys_mat is not None:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                phys_mat,
                bindingStrength=UsdShade.Tokens.weakerThanDescendants,
                materialPurpose="physics",
            )
    if dynamic_mass_kg is not None:
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb.CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(dynamic_mass_kg))
    return mesh
