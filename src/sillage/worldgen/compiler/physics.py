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
