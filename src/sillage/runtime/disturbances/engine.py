"""Unified four-class DisturbanceEngine orchestrating lighting, smoke, occlusion/actors, and forces."""

from __future__ import annotations

from typing import Any

import numpy as np

from sillage.runtime.disturbances.lighting import LightingDisturbanceController
from sillage.runtime.disturbances.occlusion import LensOcclusion
from sillage.runtime.actors.behavior_system import BehaviorEngine
from sillage.runtime.actors.manager import ActorManager
from sillage.runtime.disturbances.physics_force import PhysicsForceController
from sillage.runtime.disturbances.smoke_dust import SmokeDustController
from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine
from sillage.runtime.elevators.controller import ElevatorController
from sillage.specs.world_spec import WorldSpec


class DisturbanceEngine:
    """Single runtime entry point for all 4 programmable disturbance classes + SimLife behaviors + 3D spatial fields."""

    def __init__(self, spec: WorldSpec) -> None:
        self.lighting = LightingDisturbanceController(spec)
        self.smoke = SmokeDustController(spec, seed=spec.meta.seed)
        self.occlusion = LensOcclusion(spec)
        self.actors = ActorManager(spec)
        self.physics = PhysicsForceController(spec)
        self.elevators = ElevatorController(spec)
        self.spatial_fields = SpatialFieldEngine(spec)
        self.behaviors = BehaviorEngine(spec)

    def attach_stage(self, stage: Any) -> int:
        """Bind stage-level runtime extensions (e.g. omni.anim.people AnimationGraph)."""
        return self.actors.attach_stage(stage)

    def reset_stage(self, stage: Any, world_root: str = "/World") -> None:
        """Cleanly revert every runtime USD mutation (items, spills, moved props, doors, lights)."""
        self.behaviors.reset_stage(
            stage,
            lighting_ctrl=self.lighting,
            spatial_fields=self.spatial_fields,
            world_root=world_root,
        )
        if stage is not None:
            for path, value in self.lighting._base_intensity.items():
                prim = stage.GetPrimAtPath(path)
                if prim and prim.IsValid():
                    attr = prim.GetAttribute("inputs:intensity")
                    if attr and attr.IsValid():
                        attr.Set(value)

    def step_sim(
        self, stage: Any, robot: Any, sim_time_s: float, device: Any
    ) -> list[str]:
        events: list[str] = []
        events.extend(self.lighting.step_usd(stage, sim_time_s))
        events.extend(self.elevators.step(stage, sim_time_s))

        robot_xyz: tuple[float, float, float] | None = None
        robot_vxy: tuple[float, float] | None = None
        if robot is not None and hasattr(robot, "data"):
            pos = robot.data.root_pos_w[0].detach().cpu().tolist()
            vel = robot.data.root_lin_vel_w[0].detach().cpu().tolist()
            robot_xyz = (float(pos[0]), float(pos[1]), float(pos[2]))
            robot_vxy = (float(vel[0]), float(vel[1]))

        events.extend(
            self.actors.step_actors(
                stage,
                sim_time_s,
                robot_xyz=robot_xyz,
                robot_vel_xy=robot_vxy,
                elevators=self.elevators,
            )
        )
        world_root = (
            "/World/CompiledWorld"
            if stage is not None and stage.GetPrimAtPath("/World/CompiledWorld")
            else "/World"
        )
        if self.behaviors.enabled:
            events.extend(
                self.behaviors.step(
                    stage,
                    sim_time_s,
                    self.actors._states,
                    lighting_ctrl=self.lighting,
                    spatial_fields=self.spatial_fields,
                    world_root=world_root,
                )
            )
        events.extend(
            self.spatial_fields.step_environment_wind_on_stage(
                stage,
                sim_time_s,
                world_root=world_root,
            )
        )
        events.extend(
            self.spatial_fields.step_smoke_diffusion(
                sim_time_s,
                door_angles_deg=self.behaviors.door_angles_deg,
                smoke_ctrl=self.smoke,
            )
        )
        if robot is not None:
            events.extend(
                self.physics.step_wrench(robot, sim_time_s, device, robot_xyz=robot_xyz)
            )
        return events

    def process_fpv_sensors(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        robot_xyz: tuple[float, float, float],
        robot_yaw_rad: float,
        rays: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        events: list[str] = []
        rgb_out, depth_out, smoke_ev = self.smoke.apply_rgbd(
            rgb, depth, robot_xyz, rays
        )
        events.extend(smoke_ev)

        rgb_out, glare_on = self.lighting.apply_fpv_glare(
            rgb_out, robot_yaw_rad, camera_xyz=robot_xyz
        )
        if glare_on:
            events.append("lighting:backlight_glare")

        rgb_out, smudge_on = self.occlusion.apply_lens_smudge(rgb_out)
        if smudge_on:
            events.append("occlusion:lens_smudge")

        return rgb_out, depth_out, events
