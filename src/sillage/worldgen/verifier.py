"""Automated World Verification Gatekeeper (M2-1): PhysX 1s settle + multi-view preview renders.

Checks that a compiled OpenUSD World Bundle is physically stable (no exploding/flying
props under 1.0 s of PhysX simulation), records max object drift into `world_manifest.json`,
and captures 4 preview PNGs (top-down layout + 3 room eye-level views) for human or
Qwen4-35B-A3B VLM inspection.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from sillage.runtime.disturbances.occlusion import OcclusionAndActorController
from sillage.specs.manifest import WorldManifest
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.indoor_compiler import register_grscenes_mdl_paths


def build_preview_camera_views(
    spec: WorldSpec,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float], int | None]]:
    """Compute floor top-down cutaway and interior eye-level preview viewpoints (supports oblique/concave rooms)."""
    from sillage.specs.structure import (
        contains as _poly_contains,
        is_axis_aligned,
        polygon_interior_point,
        polygon_safe_interior_point,
        rectangles,
    )
    from sillage.worldgen.compiler.geometry import outline

    cam_views: list[
        tuple[str, tuple[float, float, float], tuple[float, float, float], int | None]
    ] = []
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    distance = max((bounds_max[0] - bounds_min[0]) / 1.5, (bounds_max[1] - bounds_min[1]) / 0.84375) * 1.1
    floors = sorted({r.floor_index for r in spec.structure.rooms})
    for floor in floors:
        rooms = [r for r in spec.structure.rooms if r.floor_index == floor]
        z = max(r.elevation_z + r.ceiling_height for r in rooms)
        cam_views.append(
            (
                f"{floor:02d}_topdown_f{floor}",
                (cx, cy, z + distance),
                (cx, cy, z),
                floor,
            )
        )
    for room in spec.structure.rooms:
        poly_rm = outline(room)
        (rx0, ry0), (rx1, ry1) = room.bounds_xy
        use_oblique_view = bool(room.polygon and not is_axis_aligned(poly_rm))
        if room.polygon and not use_oblique_view:
            rects_rm = list(rectangles(room.polygon))
            if rects_rm:
                (rx0, ry0), (rx1, ry1) = max(
                    rects_rm,
                    key=lambda b: (b[1][0] - b[0][0]) * (b[1][1] - b[0][1]),
                )
            else:
                use_oblique_view = True
        if use_oblique_view:
            icx, icy = polygon_safe_interior_point(poly_rm) or polygon_interior_point(poly_rm)
            far_v = max(poly_rm, key=lambda v: math.hypot(v[0] - icx, v[1] - icy))
            ex, ey = icx, icy
            for frac in (0.55, 0.35, 0.20, 0.08):
                tx = icx + (far_v[0] - icx) * frac
                ty = icy + (far_v[1] - icy) * frac
                if _poly_contains(poly_rm, tx, ty):
                    ex, ey = tx, ty
                    break
            eye = (ex, ey, room.elevation_z + 1.55)
            target = (icx, icy, room.elevation_z + 0.80)
        else:
            rcx, rcy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5
            dx, dy = rx1 - rx0, ry1 - ry0
            if room.room_type == "corridor":
                if dx >= dy:
                    eye = (rx0 + min(0.60, dx * 0.12), rcy, room.elevation_z + 1.35)
                    target = (rx1 - min(0.50, dx * 0.10), rcy, room.elevation_z + 0.90)
                else:
                    eye = (rcx, ry0 + min(0.60, dy * 0.12), room.elevation_z + 1.35)
                    target = (rcx, ry1 - min(0.50, dy * 0.10), room.elevation_z + 0.90)
            elif "stair_hall" in room.room_id:
                eye = (rx0 + 0.55, ry0 + 0.65, room.elevation_z + 1.75)
                target = (rx1 - 0.90, ry1 - 1.10, room.elevation_z + 1.05)
            else:
                eye = (rx0 + dx * 0.18, ry0 + dy * 0.20, room.elevation_z + 1.55)
                target = (rx0 + dx * 0.78, ry0 + dy * 0.76, room.elevation_z + 0.80)
        cam_views.append((f"{len(cam_views):02d}_{room.room_id}", eye, target, None))
        cam_views.append(
            (
                f"{len(cam_views):02d}_{room.room_id}_reverse",
                (target[0], target[1], eye[2]),
                (eye[0], eye[1], target[2]),
                None,
            )
        )
    return cam_views


def verify_and_preview_world(
    world_dir: Path,
    max_allowed_drift_m: float = 0.02,
    settle_steps: int = 60,
) -> dict[str, Any]:
    """Run inside an active headless Isaac Sim 5.1.0 SimulationApp."""
    from isaacsim.core.api import SimulationContext
    from isaacsim.sensors.camera import Camera

    register_grscenes_mdl_paths()

    world_usda = world_dir / "world.usda"
    manifest_path = world_dir / "world_manifest.json"
    spec_path = world_dir / "world_spec.yaml"
    previews_dir = world_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    manifest = WorldManifest.load(manifest_path)
    spec = WorldSpec.from_yaml(spec_path)

    from sillage.runtime.stage import open_world

    stage = open_world(world_usda)

    # Ensure a PhysicsScene exists for standalone settle testing
    if not stage.GetPrimAtPath("/World/PhysicsScene").IsValid():
        ps = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        ps.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        ps.CreateGravityMagnitudeAttr(9.81)

    sim_ctx = SimulationContext(
        physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0, stage_units_in_meters=1.0
    )
    sim_ctx.initialize_physics()

    # Bind omni.anim.people AnimationGraph BEFORE play() so pedestrians walk naturally (zero T-pose!)
    actor_ctrl = OcclusionAndActorController(spec)
    actor_ctrl.attach_stage(stage)

    dynamic = {
        str(p.GetPath()): p
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
        and not UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get()
    }
    required = {
        o.prim_path
        for o in manifest.objects
        if o.physics_mode == "dynamic_pushable"
        and not o.attributes.get("suspended")
        and not o.attributes.get("kinematic")
    }
    if required - set(dynamic):
        raise ValueError(f"Missing rigid bodies: {required - set(dynamic)}")

    def positions():
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        return {
            key: cache.GetLocalToWorldTransform(p).ExtractTranslation()
            for key, p in dynamic.items()
        }

    initial = previous = positions()
    stats = {
        k: {"peak_m": 0.0, "end_speed": 0.0, "peak_angular_deg_s": 0.0} for k in dynamic
    }
    sim_ctx.play()
    sim_t = 0.0
    for i in range(settle_steps):
        actor_ctrl.step_actors(stage, sim_t)
        sim_ctx.step(render=i < 8)
        sim_t += 1 / 60
        current = positions()
        for k, pos in current.items():
            rec = stats[k]
            drift = math.dist(initial[k], pos)
            rec["peak_m"] = max(rec["peak_m"], drift if math.isfinite(drift) else 999.0)
            rec["end_speed"] = math.dist(previous[k], pos) * 60
            omega = UsdPhysics.RigidBodyAPI(dynamic[k]).GetAngularVelocityAttr().Get()
            if omega is not None:
                rec["peak_angular_deg_s"] = max(
                    rec["peak_angular_deg_s"], omega.GetLength()
                )
        previous = current
    max_drift = max((r["peak_m"] for r in stats.values()), default=0.0)
    manifest.verification.bodies = stats
    settle_passed = (
        all(
            r["peak_m"] <= max_allowed_drift_m and r["end_speed"] < 0.05
            for r in stats.values()
        )
        if stats
        else None
    )

    # Capture multi-view preview PNGs (floor cutaway top-down + interior eye-level views across distinct rooms)
    preview_paths: list[str] = []
    cam_views = build_preview_camera_views(spec, manifest.bounds_min, manifest.bounds_max)

    cam = Camera(prim_path="/World/VerifyCamera", resolution=(640, 360))
    cam.initialize()
    cam_prim = stage.GetPrimAtPath("/World/VerifyCamera")
    # Wide-angle lens (16 mm) so top-down & room interiors frame the full layout without wall clipping
    usd_cam = UsdGeom.Camera(cam_prim)
    usd_cam.CreateFocalLengthAttr(16.0)
    usd_cam.CreateHorizontalApertureAttr(24.0)
    usd_cam.CreateVerticalApertureAttr(13.5)

    # Collect room prims & ceiling prims grouped by floor_index for clean multi-story cutaways
    room_prims_by_floor: dict[int, list[Usd.Prim]] = {}
    ceiling_prims_by_floor: dict[int, list[Usd.Prim]] = {}
    for r in spec.structure.rooms:
        rp = stage.GetPrimAtPath(f"/World/Architecture/Room_{r.room_id}")
        cp = stage.GetPrimAtPath(f"/World/Architecture/Room_{r.room_id}/Ceiling")
        cf = stage.GetPrimAtPath(f"/World/Architecture/Room_{r.room_id}/CeilingFixture")
        if rp.IsValid():
            room_prims_by_floor.setdefault(r.floor_index, []).append(rp)
        for p_c in (cp, cf):
            if p_c.IsValid():
                ceiling_prims_by_floor.setdefault(r.floor_index, []).append(p_c)

    room_index = {r.room_id: r.floor_index for r in spec.structure.rooms}
    for obj in manifest.objects:
        room_prims_by_floor.setdefault(room_index[obj.room_id], []).append(
            stage.GetPrimAtPath(obj.prim_path)
        )
    for actor in spec.actors:
        room_prims_by_floor.setdefault(actor.floor_index, []).append(
            stage.GetPrimAtPath(f"/World/Actors/{actor.actor_id}")
        )
    for op in spec.structure.openings:
        door = stage.GetPrimAtPath(f"/World/Architecture/Door_{op.opening_id}")
        if door:
            room_prims_by_floor.setdefault(room_index[op.connects[0]], []).append(door)
    for tag, eye, target, hide_mode in cam_views:
        for fl, plist in room_prims_by_floor.items():
            for p in plist:
                if not p:
                    continue
                imageable = UsdGeom.Imageable(p)
                if hide_mode is not None and fl != hide_mode:
                    imageable.MakeInvisible()
                else:
                    imageable.MakeVisible()
        for fl, plist in ceiling_prims_by_floor.items():
            for p in plist:
                if hide_mode is not None:
                    UsdGeom.Imageable(p).MakeInvisible()
                else:
                    UsdGeom.Imageable(p).MakeVisible()

        # Aim camera using USD LookAt matrix
        eye_v = Gf.Vec3d(*eye)
        tgt_v = Gf.Vec3d(*target)
        up_v = (
            Gf.Vec3d(0.0, 1.0, 0.0)
            if hide_mode is not None
            else Gf.Vec3d(0.0, 0.0, 1.0)
        )
        mat = Gf.Matrix4d().SetLookAt(eye_v, tgt_v, up_v).GetInverse()
        xf = UsdGeom.Xformable(cam_prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(mat)

        for _ in range(14):
            sim_t += 1.0 / 60.0
            actor_ctrl.step_actors(stage, sim_t)
            sim_ctx.step(render=True)
        rgba = cam.get_rgba()
        if rgba is not None and rgba.size > 0:
            rgb = np.asarray(rgba, dtype=np.uint8)[..., :3]
            out_png = previews_dir / f"{tag}.png"
            imageio.imwrite(str(out_png), rgb)
            preview_paths.append(str(out_png))

    # Restore full visibility
    for plist in room_prims_by_floor.values():
        for p in plist:
            UsdGeom.Imageable(p).MakeVisible()
    for plist in ceiling_prims_by_floor.values():
        for p in plist:
            UsdGeom.Imageable(p).MakeVisible()

    sim_ctx.stop()
    sim_ctx.clear_instance()

    manifest.verification.physx_settle_passed = settle_passed
    manifest.verification.max_object_drift_m = round(float(max_drift), 4)
    manifest.save(manifest_path)

    return {
        "world_id": manifest.world_id,
        "physx_settle_passed": settle_passed,
        "max_object_drift_m": round(float(max_drift), 4),
        "connectivity_ratio": manifest.verification.connectivity_ratio,
        "preview_paths": preview_paths,
    }
