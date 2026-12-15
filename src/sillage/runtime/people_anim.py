"""omni.anim.people / AnimationGraph Skeletal Walking Animation Manager (Isaac Sim 5.1.0).

Attaches NVIDIA's official `Biped_Setup.usd` MotionMatching + StateMachine AnimationGraph
to every compiled `Isaac People` pedestrian `SkelRoot` on stage, enabling real walking stride,
arm swing, turning, and relaxed idle breathing — seamlessly synchronized with our A* +
local pedestrian avoidance controller.
"""

from __future__ import annotations

import math
from typing import Any

from pxr import Sdf, UsdSkel


def character_yaw(yaw):
    """The Isaac People rig faces local -Y, the planner measures heading from +X."""
    return yaw + math.pi * 0.5


def enable_people_anim_extensions() -> bool:
    """Enable omni.anim.graph + omni.anim.retarget + omni.anim.people inside active Kit app."""
    try:
        import omni.kit.app  # type: ignore[import-not-found]

        ext_mgr = omni.kit.app.get_app().get_extension_manager()
        for ext in (
            "omni.anim.graph.schema",
            "omni.anim.graph.core",
            "omni.anim.retarget.core",
            "omni.anim.people",
        ):
            if not ext_mgr.is_extension_enabled(ext):
                ext_mgr.set_extension_enabled_immediate(ext, True)
        return True
    except Exception as exc:
        print(f"[WARN] Could not enable omni.anim.people extensions: {exc}", flush=True)
        return False


class PeopleAnimationManager:
    """Binds Biped_Setup AnimationGraph to all pedestrian SkelRoots and drives Walk/Idle vars."""

    # Empirically matched to Biped_Setup.usd Walk=1.0 clip stride speed (~1.08-1.10 m/s).
    NOMINAL_WALK_MPS: float = 1.08

    def __init__(self) -> None:
        self._attached: bool = False
        self._enabled: bool = False
        self._skelroot_by_actor: dict[str, str] = {}
        self._walking: dict[str, bool] = {}
        self._ag_module: Any = None
        self._carb_module: Any = None

    @property
    def is_ready(self) -> bool:
        return self._attached and len(self._skelroot_by_actor) > 0

    def attach_to_stage(self, stage: Any) -> int:
        """Find Biped_Setup AnimationGraph & bind it to every pedestrian SkelRoot on `stage`.

        Must be called AFTER the world stage is opened and BEFORE `sim_ctx.play()`.
        Returns the number of pedestrians bound to the AnimationGraph.
        """
        if stage is None:
            return 0
        self._attached = False
        self.stage = stage
        self._skelroot_by_actor.clear()
        self._enabled = enable_people_anim_extensions()
        if not self._enabled:
            return 0

        try:
            import carb  # type: ignore[import-not-found]
            import omni.anim.graph.core as ag  # type: ignore[import-not-found]
            import omni.kit.commands  # type: ignore[import-not-found]

            self._ag_module = ag
            self._carb_module = carb
        except Exception as exc:
            print(f"[WARN] omni.anim.graph.core unavailable: {exc}", flush=True)
            return 0

        # 1. Locate the Biped_Setup AnimationGraph prim anywhere on the composed stage
        anim_graph_path: str | None = None
        for prim in stage.Traverse():
            if prim.GetTypeName() == "AnimationGraph":
                anim_graph_path = str(prim.GetPath())
                break
        if anim_graph_path is None:
            print(
                "[WARN] No AnimationGraph prim found on stage (Biped_Setup missing).",
                flush=True,
            )
            return 0

        # 2. Discover every pedestrian SkelRoot (skipping Biped_Setup itself)
        self.stage = stage
        self._skelroot_by_actor.clear()
        for prim in stage.Traverse():
            p_str = str(prim.GetPath())
            if "Biped_Setup" in p_str:
                continue
            if "/Actors/" not in p_str:
                continue
            if prim.IsA(UsdSkel.Root):
                # Extract actor_id right after "/Actors/"
                after = p_str.split("/Actors/", 1)[1]
                actor_id = after.split("/", 1)[0]
                if actor_id and actor_id not in self._skelroot_by_actor:
                    self._skelroot_by_actor[actor_id] = p_str

        if not self._skelroot_by_actor:
            return 0

        # Only apply AnimationGraphAPI to SkelRoots that do not already have it baked at compile time
        missing_paths: list[Sdf.Path] = []
        for p_str in self._skelroot_by_actor.values():
            p_obj = stage.GetPrimAtPath(p_str)
            if p_obj.IsValid() and "AnimationGraphAPI" not in p_obj.GetAppliedSchemas():
                missing_paths.append(Sdf.Path(p_str))

        if missing_paths:
            try:
                omni.kit.commands.execute(
                    "RemoveAnimationGraphAPICommand", paths=missing_paths
                )
                omni.kit.commands.execute(
                    "ApplyAnimationGraphAPICommand",
                    paths=missing_paths,
                    animation_graph_path=Sdf.Path(anim_graph_path),
                )
            except Exception as exc:
                print(f"[WARN] ApplyAnimationGraphAPICommand failed: {exc}", flush=True)

        self._skelroot_by_actor = {
            k: path
            for k, path in self._skelroot_by_actor.items()
            if "AnimationGraphAPI" in stage.GetPrimAtPath(path).GetAppliedSchemas()
            and Sdf.Path(anim_graph_path)
            in stage.GetPrimAtPath(path).GetRelationship("animationGraph").GetTargets()
        }
        self._attached = bool(self._skelroot_by_actor)
        return len(self._skelroot_by_actor)

    def drive_character(
        self,
        actor_id: str,
        x: float,
        y: float,
        z: float,
        yaw_rad: float,
        speed_mps: float,
        max_speed_mps: float = 1.1,
        lookahead_xy: tuple[float, float] | None = None,
    ) -> bool:
        """Drive live AnimationGraph Walk/Idle variables for `actor_id` during playback.

        Returns True if driven via AnimationGraph (so caller avoids conflicting gait bob),
        False if AnimationGraph character handle is not yet active.
        """
        if not self._attached or self._ag_module is None or self._carb_module is None:
            return False
        skel_path = self._skelroot_by_actor.get(actor_id)
        if not skel_path:
            return False

        char = self._ag_module.get_character(skel_path)
        if char is None:
            return False

        carb = self._carb_module
        char_yaw = character_yaw(yaw_rad)
        half = char_yaw * 0.5
        quat = carb.Float4(0.0, 0.0, math.sin(half), math.cos(half))
        pos = carb.Float3(float(x), float(y), float(z))

        # Hysteresis prevents rapid Walk/Idle flicker near slow-down/queuing speeds.
        was_walking = self._walking.get(actor_id, False)
        is_walking = speed_mps > (0.05 if was_walking else 0.10)
        self._walking[actor_id] = is_walking
        if is_walking:
            # Scale Walk parameter against Biped_Setup's nominal walk speed (~1.25 m/s)
            # rather than the actor's custom max_speed_mps to minimize foot-sliding.
            walk_val = max(0.10, min(1.0, speed_mps / self.NOMINAL_WALK_MPS))
            if lookahead_xy is not None:
                lx, ly = lookahead_xy
            else:
                lx = x + math.cos(yaw_rad) * 2.0
                ly = y + math.sin(yaw_rad) * 2.0
            char.set_variable("Action", "Walk")
            char.set_variable("Walk", float(walk_val))
            char.set_variable(
                "PathPoints",
                [
                    carb.Float3(float(x), float(y), float(z)),
                    carb.Float3(float(lx), float(ly), float(z)),
                ],
            )
        else:
            char.set_variable("Action", "None")
            char.set_variable("Walk", 0.0)

        # Keep world position & heading strictly locked to the pedestrian planner
        char.set_world_transform(pos, quat)
        return True
