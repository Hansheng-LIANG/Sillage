"""M12 Isaac Lab-ready task-agnostic world adapter wrapping `WorldEnv`.

Decouples downstream perception-locomotion RL/control policies from OpenUSD scene internals:
provides standardized `reset / step / get_observations / switch_branch / set_curriculum / close`
returning local elevation & clearance slices, surface friction & flood water depth, door/elevator
states, dual-channel RGB-D, and contact forces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sillage.runtime.world_env import WorldEnv


class IsaacLabWorldAdapter:
    """Thin, leak-free Isaac Lab environment wrapper exposing all M12 perception-locomotion APIs."""

    def __init__(
        self,
        world_dir: str | Path,
        *,
        embodiment: Any = None,
        scenario: Any = None,
        hz: float = 60.0,
        stage_only: bool = False,
        slice_radius_m: float = 1.5,
        slice_resolution_m: float = 0.25,
    ) -> None:
        self.env = WorldEnv(world_dir, adapter=embodiment, scenario=scenario, hz=hz)
        self._stage_only = bool(stage_only)
        self.slice_radius_m = float(slice_radius_m)
        self.slice_resolution_m = float(slice_resolution_m)
        self._loaded = False

    def load(self) -> "IsaacLabWorldAdapter":
        if not self._loaded:
            self.env.load(stage_only=self._stage_only)
            self._loaded = True
        return self

    def reset(self, *, spawn_yaw_rad: float | None = None) -> dict[str, Any]:
        if not self._loaded:
            self.load()
        self.env.reset(spawn_yaw_rad=spawn_yaw_rad)
        return self.get_observations()

    def step(
        self,
        action: Any = None,
        *,
        render: bool = False,
        rgb: Any = None,
        depth: Any = None,
        semantic_ids: Any = None,
        instance_ids: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self._loaded:
            self.load()
        step_res, events = self.env.step(action, render=render)
        obs = self.get_observations(
            rgb=rgb, depth=depth, semantic_ids=semantic_ids, instance_ids=instance_ids
        )
        info = {
            "tick": self.env.clock.tick,
            "sim_time_s": round(self.env.clock.seconds, 4),
            "events": events,
            "embodiment_result": step_res,
        }
        return obs, info

    def get_observations(
        self,
        *,
        query_xyz: tuple[float, float, float] | None = None,
        rgb: Any = None,
        depth: Any = None,
        semantic_ids: Any = None,
        instance_ids: Any = None,
    ) -> dict[str, Any]:
        xyz = query_xyz or self.env._primary_agent_xyz()
        if xyz is None:
            r0 = self.env.spec.structure.rooms[0]
            (x0, y0), (x1, y1) = r0.bounds_xy
            xyz = (0.5 * (x0 + x1), 0.5 * (y0 + y1), r0.elevation_z + 0.5)
        # Resolve floor index from room_at or closest elevation
        rid = self.env.query.room_at(*xyz) if self.env.query is not None else None
        rm = next((r for r in self.env.spec.structure.rooms if r.room_id == rid), self.env.spec.structure.rooms[0])
        fl = rm.floor_index

        obs: dict[str, Any] = {
            "world_id": self.env.spec.meta.world_id,
            "sim_time_s": round(self.env.clock.seconds, 4),
            "agent_xyz": [round(float(v), 4) for v in xyz],
            "room_id": rid,
            "floor_index": fl,
            "local_slice": self.env.query_local_elevation_and_clearance_slice(
                (xyz[0], xyz[1]),
                floor_index=fl,
                radius_m=self.slice_radius_m,
                resolution_m=self.slice_resolution_m,
            ),
            "surface_and_water": self.env.query_surface_friction_and_water(xyz, floor_index=fl),
            "doors_and_elevators": self.env.query_door_and_elevator_states(),
            "contact_forces": self.env.query_contact_forces(),
        }
        if rgb is not None and depth is not None:
            obs["rgbd_dual_channel"] = self.env.capture_dual_channel_rgbd(
                rgb,
                depth,
                cam_pose_xyz=xyz,
                semantic_ids=semantic_ids,
                instance_ids=instance_ids,
                seed=self.env.clock.tick,
            )
        return obs

    def switch_branch(self, branch_dir: str | Path, *, reset_after: bool = True) -> dict[str, Any]:
        if not self._loaded:
            self.load()
        return self.env.switch_branch(branch_dir, stage_only=self._stage_only, reset_after=reset_after)

    def set_curriculum(
        self,
        severity: float,
        *,
        disaster_preset: str | None = None,
        branch_manager: Any = None,
        target_room_id: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        return self.env.set_curriculum(
            severity,
            disaster_preset=disaster_preset,
            branch_manager=branch_manager,
            target_room_id=target_room_id,
            seed=seed,
        )

    def prim_count(self) -> int:
        return self.env.prim_count()

    def close(self) -> None:
        self.env.close()
        self._loaded = False
