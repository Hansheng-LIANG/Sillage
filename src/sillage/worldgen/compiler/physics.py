from __future__ import annotations

import json
import math
import random
from pathlib import Path

from pxr import UsdGeom

from sillage.specs.world_spec import (
    WorldSpec,
)

from .primitives import (
    _create_box_mesh,
    _define_pbr_material,
    _define_physics_material,
    _new_stage,
)


def _build_physics_overrides_layer(
    spec: WorldSpec, out_path: Path, seed: int | None = None
) -> None:
    stage = _new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/World/PhysicsOverrides")

    wet_visual = _define_pbr_material(
        stage,
        "/World/PhysicsOverrides/WetSheenMat",
        color_rgb=(0.30, 0.36, 0.42),
        roughness=0.06,
        metallic=0.12,
        opacity=1.0,
    )

    debris_mat = _define_pbr_material(
        stage,
        "/World/PhysicsOverrides/DebrisMat",
        color_rgb=(0.52, 0.44, 0.36),
        roughness=0.80,
    )
    debris_phys = _define_physics_material(
        stage,
        "/World/PhysicsOverrides/DebrisPhys",
        static_friction=0.6,
        dynamic_friction=0.5,
        restitution=0.15,
    )
    rng_phys = random.Random((spec.meta.seed if seed is None else seed) + 777)

    rooms = spec.structure.rooms
    rooms_by_id = {r.room_id: r for r in rooms}

    def _resolve_patch_z(bounds_xy, floor_index=None, room_id=None) -> float:
        if room_id and room_id in rooms_by_id:
            return float(rooms_by_id[room_id].elevation_z)
        (x0, y0), (x1, y1) = bounds_xy
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        for r in rooms:
            if floor_index is not None and r.floor_index != floor_index:
                continue
            (rx0, ry0), (rx1, ry1) = r.bounds_xy
            if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                return float(r.elevation_z)
        return float((floor_index or 0) * 3.36)

    from sillage.specs.structure import (
        is_axis_aligned,
        polygon_boolean_trapezoids,
        rect_to_polygon,
        trapezoids_boundary_edges,
        trapezoids_to_triangles,
    )
    from sillage.worldgen.compiler.geometry import outline as _room_outline
    from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

    for ev in spec.disturbances.physics_forces:
        if ev.kind == "friction_patch" and ev.bounds_xy is not None:
            (x0, y0), (x1, y1) = ev.bounds_xy
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            z_elev = _resolve_patch_z(ev.bounds_xy, ev.floor_index, ev.room_id)
            pmat = _define_physics_material(
                stage,
                f"/World/PhysicsOverrides/Mat_{ev.event_id}",
                static_friction=float(
                    ev.friction_static if ev.friction_static is not None else 0.35
                ),
                dynamic_friction=float(
                    ev.friction_dynamic if ev.friction_dynamic is not None else 0.25
                ),
                restitution=0.0,
            )
            rm_ev = rooms_by_id.get(str(ev.room_id or ""))
            if rm_ev is not None:
                rm_poly = _room_outline(rm_ev)
                cuts_ev = [rect_to_polygon(c) for c in room_floor_cutouts(spec, rm_ev)]
                if not is_axis_aligned(rm_poly) or len(rm_poly) > 4 or cuts_ev:
                    # Clip wet-slip collider strictly to `(room_poly ∩ bounds_xy) \ cutouts` so it NEVER bleeds across oblique walls (F03)!
                    patch_rect = rect_to_polygon(((min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))))
                    traps_fp = polygon_boolean_trapezoids([rm_poly, patch_rect], cuts_ev, require_all_include=True)
                    if traps_fp:
                        from pxr import Gf, Sdf, UsdPhysics, UsdShade

                        verts2d, tris = trapezoids_to_triangles(traps_fp)
                        b_edges = trapezoids_boundary_edges(traps_fp)
                        z_bot, z_top = z_elev, z_elev + 0.004
                        pts3: list[tuple[float, float, float]] = []
                        uvs: list[tuple[float, float]] = []
                        fvc: list[int] = []
                        fvi: list[int] = []

                        def _add_f(p_list, uv_list):
                            base = len(pts3)
                            pts3.extend(p_list)
                            uvs.extend(uv_list)
                            fvc.append(len(p_list))
                            fvi.extend(range(base, base + len(p_list)))

                        for i0, i1, i2 in tris:
                            a, b, c = verts2d[i0], verts2d[i1], verts2d[i2]
                            _add_f(
                                [(a[0], a[1], z_top), (b[0], b[1], z_top), (c[0], c[1], z_top)],
                                [(a[0] * 0.5, a[1] * 0.5), (b[0] * 0.5, b[1] * 0.5), (c[0] * 0.5, c[1] * 0.5)],
                            )
                            _add_f(
                                [(a[0], a[1], z_bot), (c[0], c[1], z_bot), (b[0], b[1], z_bot)],
                                [(a[0] * 0.5, a[1] * 0.5), (c[0] * 0.5, c[1] * 0.5), (b[0] * 0.5, b[1] * 0.5)],
                            )
                        for a, b in b_edges:
                            _add_f(
                                [(a[0], a[1], z_bot), (b[0], b[1], z_bot), (b[0], b[1], z_top), (a[0], a[1], z_top)],
                                [(0.0, 0.0), (1.0, 0.0), (1.0, 0.02), (0.0, 0.02)],
                            )
                        mesh = UsdGeom.Mesh.Define(stage, f"/World/PhysicsOverrides/{ev.event_id}")
                        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts3])
                        mesh.CreateFaceVertexCountsAttr(fvc)
                        mesh.CreateFaceVertexIndicesAttr(fvi)
                        if pts3:
                            mesh.CreateExtentAttr(
                                [
                                    Gf.Vec3f(min(p[0] for p in pts3), min(p[1] for p in pts3), z_bot),
                                    Gf.Vec3f(max(p[0] for p in pts3), max(p[1] for p in pts3), z_top),
                                ]
                            )
                        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                            [Gf.Vec2f(*uv) for uv in uvs]
                        )
                        prim = mesh.GetPrim()
                        UsdShade.MaterialBindingAPI.Apply(prim).Bind(wet_visual)
                        UsdPhysics.CollisionAPI.Apply(prim)
                        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
                        UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, materialPurpose="physics")
                    continue
            _create_box_mesh(
                stage,
                f"/World/PhysicsOverrides/{ev.event_id}",
                center=(cx, cy, z_elev + 0.002),
                size=(x1 - x0, y1 - y0, 0.004),
                visual_mat=wet_visual,
                phys_mat=pmat,
                collider=True,
            )
        elif ev.kind == "loose_debris" and ev.bounds_xy is not None:
            (x0, y0), (x1, y1) = ev.bounds_xy
            lo_x, hi_x = min(x0, x1), max(x0, x1)
            lo_y, hi_y = min(y0, y1), max(y0, y1)
            cx, cy = (lo_x + hi_x) / 2.0, (lo_y + hi_y) / 2.0
            z_elev = _resolve_patch_z(((lo_x, lo_y), (hi_x, hi_y)), ev.floor_index, ev.room_id)
            UsdGeom.Xform.Define(stage, f"/World/PhysicsOverrides/{ev.event_id}")
            placed_debris: list[tuple[float, float, float]] = []
            for di in range(8):
                sz = rng_phys.uniform(0.06, 0.11)
                sx = sz * rng_phys.uniform(1.0, 1.8)
                rad = math.hypot(sx, sz) * 0.5 + 0.04
                dx, dy = cx, cy
                for _ in range(30):
                    cand_x = rng_phys.uniform(lo_x, hi_x)
                    cand_y = rng_phys.uniform(lo_y, hi_y)
                    if all(
                        math.hypot(cand_x - px, cand_y - py) >= (rad + prad)
                        for px, py, prad in placed_debris
                    ):
                        dx, dy = cand_x, cand_y
                        break
                else:
                    continue
                placed_debris.append((dx, dy, rad))
                _create_box_mesh(
                    stage,
                    f"/World/PhysicsOverrides/{ev.event_id}/Debris_{di:02d}",
                    center=(dx, dy, z_elev + sz * 0.5 + 0.001),
                    size=(sx, sz, sz),
                    yaw_rad=rng_phys.uniform(-math.pi, math.pi),
                    visual_mat=debris_mat,
                    phys_mat=debris_phys,
                    collider=True,
                    dynamic_mass_kg=round(rng_phys.uniform(0.35, 1.1), 2),
                )

    # Persist all dynamic force schedules in root customData for Isaac Lab runtime Event hook
    root = stage.GetPrimAtPath("/World/PhysicsOverrides")
    root.SetCustomDataByKey(
        "force_events_json",
        json.dumps(
            [ev.model_dump(mode="json") for ev in spec.disturbances.physics_forces]
        ),
    )
    stage.GetRootLayer().Save()
