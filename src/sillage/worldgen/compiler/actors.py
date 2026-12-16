from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSkel

from sillage.assets.registry import AssetRegistry
from sillage.specs.world_spec import (
    WorldSpec,
)

from .primitives import (
    _inspect_referenced_usd,
    _new_stage,
)


def _build_actors_layer(
    spec: WorldSpec,
    registry: AssetRegistry,
    out_path: Path,
    rng: random.Random,
) -> None:
    stage = _new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/World/Actors")

    # Embed invisible Biped_Setup.usd once so omni.anim.people AnimationGraph (MotionMatching + Walk/Idle)
    # is natively available on stage for every pedestrian SkelRoot.
    anim_graph_target: Sdf.Path | None = None
    if spec.actors:
        from sillage.config import isaac_assets_dir

        isaac_assets = isaac_assets_dir()
        biped_usd = (
            isaac_assets / "Isaac" / "People" / "Characters" / "Biped_Setup.usd"
            if isaac_assets is not None
            else None
        )
        if biped_usd is not None and biped_usd.is_file():
            biped_xf = UsdGeom.Xform.Define(stage, "/World/Actors/Biped_Setup")
            biped_xf.GetPrim().GetReferences().AddReference(str(biped_usd))
            UsdGeom.Imageable(biped_xf.GetPrim()).MakeInvisible()
            for bp in Usd.PrimRange(biped_xf.GetPrim()):
                if bp.GetTypeName() == "AnimationGraph":
                    anim_graph_target = bp.GetPath()
                    break

    used_person_ids: set[str] = set()
    for actor in spec.actors:
        prefer_civ = spec.meta.theme != "warehouse"
        entry = registry.find_person(
            asset_id=actor.asset_id,
            rng=rng,
            exclude_ids=used_person_ids,
            prefer_civilian=prefer_civ,
        )
        if entry is not None:
            used_person_ids.add(entry.asset_id)
        prim_path = f"/World/Actors/{actor.actor_id}"
        x0, y0 = actor.waypoints_xy[0] if actor.waypoints_xy else (2.5, 2.5)
        if actor.initial_yaw_rad is not None:
            yaw = float(actor.initial_yaw_rad)
        elif len(actor.waypoints_xy) >= 2:
            yaw = math.atan2(
                actor.waypoints_xy[1][1] - y0, actor.waypoints_xy[1][0] - x0
            )
        else:
            yaw = 0.0

        xf = UsdGeom.Xform.Define(stage, prim_path)
        xf.AddTranslateOp().Set(Gf.Vec3d(x0, y0, float(actor.elevation_z)))
        from sillage.runtime.people_anim import character_yaw

        xf.AddRotateZOp().Set(math.degrees(character_yaw(yaw)))

        # Store runtime waypoint schedule & social-behavior metadata directly in USD customData
        xf.GetPrim().SetCustomDataByKey("behavior", actor.behavior)
        xf.GetPrim().SetCustomDataByKey("animation", actor.animation)
        xf.GetPrim().SetCustomDataByKey("floor_index", int(actor.floor_index))
        xf.GetPrim().SetCustomDataByKey("elevation_z", float(actor.elevation_z))
        xf.GetPrim().SetCustomDataByKey("initial_yaw_rad", float(yaw))
        if actor.transit_zone is not None:
            xf.GetPrim().SetCustomDataByKey("transit_zone", str(actor.transit_zone))
        if actor.transit_facility_id is not None:
            xf.GetPrim().SetCustomDataByKey("transit_facility_id", str(actor.transit_facility_id))
        if actor.transit_from_floor is not None:
            xf.GetPrim().SetCustomDataByKey("transit_from_floor", int(actor.transit_from_floor))
        if actor.transit_to_floor is not None:
            xf.GetPrim().SetCustomDataByKey("transit_to_floor", int(actor.transit_to_floor))
        xf.GetPrim().SetCustomDataByKey("avoid_robot", bool(actor.avoid_robot))
        xf.GetPrim().SetCustomDataByKey("speed_mps", float(actor.speed_mps))
        xf.GetPrim().SetCustomDataByKey(
            "waypoints_xy_json", json.dumps(actor.waypoints_xy)
        )

        # Kinematic capsule collider so robot LiDAR/depth/contact detects pedestrians cleanly
        col_cap = UsdGeom.Capsule.Define(stage, f"{prim_path}/ColliderProxy")
        col_cap.CreateRadiusAttr(0.24)
        col_cap.CreateHeightAttr(1.22)
        col_cap.CreateAxisAttr(UsdGeom.Tokens.z)
        col_cap.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
        UsdGeom.Xformable(col_cap).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.85))
        UsdPhysics.CollisionAPI.Apply(col_cap.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(True)

        if entry is not None:
            mpu, up_axis, bmin, _ = _inspect_referenced_usd(entry.usd_path)
            norm_xf = UsdGeom.Xform.Define(stage, f"{prim_path}/Normalize")
            # Isaac People characters are authored with feet at z=0; avoid lifting them due to sub-floor rig bounds
            z_lift = 0.0 if entry.source == "isaac_people" else -bmin[2]
            norm_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z_lift))
            # GRScenes assets are authored natively for Isaac Sim Z-up; only rotate non-GRScenes Y-up assets.
            needs_y_to_z = (str(up_axis).upper() == "Y") and (
                not entry.source.startswith("grscenes")
            )
            if needs_y_to_z:
                norm_xf.AddRotateXOp().Set(90.0)
            if abs(mpu - 1.0) > 1e-4:
                norm_xf.AddScaleOp().Set(Gf.Vec3f(mpu, mpu, mpu))
            ref_prim = stage.DefinePrim(f"{prim_path}/Normalize/Character")
            ref_prim.GetReferences().AddReference(entry.usd_path)
            # Bake AnimationGraphAPI onto the character's SkelRoot via pure OpenUSD (zero Kit threading issues)
            # so both standalone Isaac Sim and Isaac Lab ManagerBasedRLEnv animate natively!
            if anim_graph_target is not None:
                for cp in Usd.PrimRange(ref_prim):
                    if cp.IsA(UsdSkel.Root):
                        cp.AddAppliedSchema("AnimationGraphAPI")
                        cp.CreateRelationship("animationGraph").SetTargets(
                            [anim_graph_target]
                        )
                        break
        else:
            # Capsule fallback if Isaac People pack not present
            cap = UsdGeom.Capsule.Define(stage, f"{prim_path}/FallbackBody")
            cap.CreateRadiusAttr(0.22)
            cap.CreateHeightAttr(1.26)
            cap.CreateAxisAttr(UsdGeom.Tokens.z)
            UsdGeom.Xformable(cap).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.85))

    stage.GetRootLayer().Save()
