"""Single owner of simulation time, stage, and world interventions.

WorldEnv is platform- and task-agnostic: robots, differential-drive bases, or
6-DoF virtual cameras mount into WorldEnv via `mount_agent()`. Legacy RL
wrappers that still construct an internal Isaac Lab ManagerBasedRLEnv declare
`owns_stage = True` and are supported transparently.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from sillage.specs.world_spec import WorldSpec


@dataclass
class SimulationClock:
    hz: float = 60.0
    tick: int = 0

    @property
    def seconds(self) -> float:
        return self.tick / self.hz


class WorldEnv:
    def __init__(self, directory, adapter=None, scenario=None, hz: float | None = None):
        self.directory = Path(directory).resolve()
        self.spec = WorldSpec.from_yaml(self.directory / "world_spec.yaml")
        from sillage.specs.scenario import ScenarioSpec

        scenario_file = self.directory / "scenario.json"
        if scenario is None and scenario_file.exists():
            scenario = ScenarioSpec.model_validate_json(scenario_file.read_text())
        self.scenario = scenario or ScenarioSpec(
            name="default", seed=self.spec.meta.seed
        )
        if self.scenario.apply(self.spec) != self.spec:
            raise ValueError(
                "Compile actor and disturbance overrides with ScenarioSpec.compile first"
            )
        self.agents: dict[str, Any] = {}
        self.adapter = None
        self._stage_owner = None
        self.cameras: dict[str, str] = {}
        self.world_root = "/World"
        self.sim = self.stage = None
        self.engine = None
        self.scheduler = None
        self.query = None
        self.rigid_views: dict[str, Any] = {}
        self.initial_bodies = None
        self._intervention_seq = 0

        if adapter is not None:
            self.mount_agent(adapter)
        default_hz = adapter.control_hz if adapter is not None else 60.0
        self.clock = SimulationClock(float(hz if hz is not None else default_hz))

    def mount_agent(self, agent, agent_id: str | None = None):
        """Mount a robot, mobile base, or virtual camera probe into this world."""
        key = agent_id or getattr(agent, "agent_id", None) or getattr(agent, "name", "agent")
        if key in self.agents:
            raise ValueError(f"Duplicate agent_id: {key}")
        owns_stage = bool(getattr(agent, "owns_stage", False))
        if owns_stage:
            if self._stage_owner is not None:
                raise ValueError("Only one stage-owning adapter can be mounted per WorldEnv")
            if self.stage is not None:
                raise RuntimeError("Stage-owning adapter must be mounted before load()")
            self._stage_owner = agent
        if hasattr(agent, "agent_id"):
            try:
                agent.agent_id = key
            except AttributeError:
                pass
        self.agents[key] = agent
        if self.adapter is None:
            self.adapter = agent
        if self.stage is not None and not owns_stage:
            agent.mount(self.stage, self.sim, self.world_root)
        return agent

    def load(self, *, stage_only: bool = False):
        """Load the composed OpenUSD world and mount all registered agents.

        Pass `stage_only=True` for pure-USD offline execution/testing without Kit.
        """
        if self.stage is not None:
            raise RuntimeError("Already loaded")
        if self._stage_owner is not None:
            self.stage = self._stage_owner.load(self.directory)
            self.world_root = "/World/CompiledWorld"
        elif stage_only:
            from pxr import Usd, UsdPhysics

            self.stage = Usd.Stage.Open(str(self.directory / "world.usda"))
            if not self.stage or not self.stage.GetPrimAtPath("/World"):
                raise ValueError("Missing /World")
            if not self.stage.GetPrimAtPath("/World/PhysicsScene"):
                UsdPhysics.Scene.Define(self.stage, "/World/PhysicsScene")
            self.world_root = "/World"
        else:
            from isaacsim.core.api import SimulationContext
            from pxr import UsdPhysics
            from sillage.worldgen.indoor_compiler import (
                register_grscenes_mdl_paths,
            )

            register_grscenes_mdl_paths()
            from .stage import open_world

            self.stage = open_world(self.directory / "world.usda")
            if not self.stage.GetPrimAtPath("/World"):
                raise ValueError("Missing /World")
            if not self.stage.GetPrimAtPath("/World/PhysicsScene"):
                UsdPhysics.Scene.Define(self.stage, "/World/PhysicsScene")
            dt = 1.0 / self.clock.hz
            self.sim = SimulationContext(
                physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1.0
            )
            self.sim.initialize_physics()
            self.world_root = "/World"

        for agent in self.agents.values():
            if agent is not self._stage_owner:
                agent.mount(self.stage, self.sim, self.world_root)

        from sillage.queries.world import WorldQueries

        self.rigid_views = {}
        self.initial_bodies = None
        self.query = WorldQueries(self)
        return self

    def attach_camera(
        self,
        camera_id: str,
        pos_xyz: tuple[float, float, float],
        *,
        lookat_xyz: tuple[float, float, float] | None = None,
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
        focal_length_mm: float = 18.0,
        horizontal_aperture_mm: float = 20.955,
        clipping_range: tuple[float, float] = (0.08, 30.0),
        parent_path: str | None = None,
    ) -> str:
        """Attach a world-owned USD camera prim at any static pose or under a parent prim."""
        if self.stage is None:
            raise RuntimeError("Call load() before attach_camera()")
        from pxr import Gf, UsdGeom
        from .embodiments.free_camera import _camera_matrix_from_pose

        root = (parent_path or f"{self.world_root}/Cameras").rstrip("/")
        if not self.stage.GetPrimAtPath(root):
            UsdGeom.Xform.Define(self.stage, root)
        cam_path = f"{root}/{camera_id}"
        cam = UsdGeom.Camera.Define(self.stage, cam_path)
        cam.CreateFocalLengthAttr(float(focal_length_mm))
        cam.CreateHorizontalApertureAttr(float(horizontal_aperture_mm))
        cam.CreateClippingRangeAttr(Gf.Vec2f(float(clipping_range[0]), float(clipping_range[1])))

        if lookat_xyz is not None:
            dx = lookat_xyz[0] - pos_xyz[0]
            dy = lookat_xyz[1] - pos_xyz[1]
            dz = lookat_xyz[2] - pos_xyz[2]
            horiz = math.hypot(dx, dy)
            yaw_rad = math.atan2(dy, dx) if horiz > 1e-6 else yaw_rad
            pitch_rad = -math.atan2(dz, max(horiz, 1e-6))
        mat = _camera_matrix_from_pose(tuple(float(v) for v in pos_xyz), yaw_rad, pitch_rad)
        UsdGeom.Xformable(cam.GetPrim()).MakeMatrixXform().Set(mat)
        self.cameras[camera_id] = cam_path
        return cam_path

    def reset(self, *, spawn_yaw_rad: float | None = None):
        from sillage.runtime.disturbances.engine import DisturbanceEngine
        from .world_state import capture_bodies, has_gpu_tensor_backend, write_bodies

        if self.clock.tick and self._stage_owner is not None:
            self.scheduler.clear_effects()
            if hasattr(self.engine.physics, "clear_all"):
                self.engine.physics.clear_all(
                    self._stage_owner.robot, self._stage_owner.device
                )
            for path, value in self.engine.lighting._base_intensity.items():
                self.stage.GetPrimAtPath(path).GetAttribute("inputs:intensity").Set(
                    value
                )
        elif self.clock.tick and self._stage_owner is None and self.sim is not None:
            self.scheduler.clear_effects()
            if self.initial_bodies is not None:
                write_bodies(self, self.initial_bodies)
            for path, value in self.engine.lighting._base_intensity.items():
                self.stage.GetPrimAtPath(path).GetAttribute("inputs:intensity").Set(
                    value
                )
        self.clock.tick = 0
        from .events.scheduler import Scheduler

        self.scheduler = Scheduler(self.scenario)
        self.engine = DisturbanceEngine(self.spec.model_copy(deep=True))
        self.bound = self.engine.attach_stage(self.stage)

        states = {}
        if self._stage_owner is not None:
            primary_state = (
                self._stage_owner.reset()
                if spawn_yaw_rad is None
                else self._stage_owner.reset(yaw_rad=spawn_yaw_rad)
            )
            states[self._stage_owner.agent_id] = primary_state
        elif self.sim is not None:
            self.sim.play()

        for key, agent in self.agents.items():
            if agent is not self._stage_owner:
                states[key] = agent.reset()

        if has_gpu_tensor_backend(self) or self.sim is not None:
            if self.initial_bodies is None:
                self.initial_bodies = capture_bodies(self)
            else:
                write_bodies(self, self.initial_bodies)

        if self.adapter is not None:
            return states[self.adapter.agent_id]
        return None

    def intervene(
        self,
        action: str,
        target: str,
        value: float | tuple[float, float, float],
        *,
        duration: float = 1.0,
        fade_seconds: float = 0.0,
        restore: bool = True,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Directly apply a world intervention (door, light, smoke, move, release, force, etc.)."""
        if self.scheduler is None:
            raise RuntimeError("Call reset() before intervene()")
        from sillage.specs.scenario import EventSpec

        self._intervention_seq += 1
        eid = event_id or f"intervention_{self._intervention_seq:04d}"
        spec = EventSpec(
            event_id=eid,
            trigger="external",
            action=action,
            target=target,
            value=value,
            duration=duration,
            fade_seconds=fade_seconds,
            restore=restore,
        )
        self.scheduler.events[eid] = spec
        self.scheduler.fire(eid)
        fired = self.scheduler.step(self.clock.seconds, {}, self.apply_event)
        return {"id": eid, "action": action, "target": target, "triggered": fired}

    def _primary_agent_xyz(self) -> tuple[float, float, float] | None:
        if self.adapter is None:
            return None
        robot = getattr(self.adapter, "robot", None)
        if robot is not None and hasattr(robot, "data"):
            x, y, z = robot.data.root_pos_w[0].cpu().tolist()
            return (float(x), float(y), float(z))
        return tuple(float(v) for v in self.adapter.telemetry().root_pos_w)

    def step(
        self,
        command=None,
        render: bool = False,
        signals: dict[str, Any] | None = None,
        agent_commands: dict[str, Any] | None = None,
    ):
        if not self.agents and command is not None:
            raise ValueError("No agent mounted")
        t = self.clock.seconds
        robot = getattr(self.adapter, "robot", None) if self.adapter else None
        state = dict(signals or {})
        xyz = self._primary_agent_xyz()
        if xyz is not None:
            x, y, z = xyz
            state["enter"] = [
                r.region_id
                for r in self.spec.structure.regions
                if r.bounds_xy[0][0] <= x <= r.bounds_xy[1][0]
                and r.bounds_xy[0][1] <= y <= r.bounds_xy[1][1]
                and r.z_range[0] <= z <= r.z_range[1]
            ]
        if self.adapter and self.scenario.events:
            if "contact" not in state and getattr(self.adapter, "contacts", None) is not None:
                state["contact"] = [
                    link
                    for link, f in self.query.contacts(peak=True).items()
                    if math.hypot(*f) > 1.0
                ]
            if "distance" not in state and xyz is not None:
                state["distance"] = {
                    a.anchor_id: math.dist(xyz, a.xyz)
                    for a in self.spec.structure.anchors
                }
        if self.scenario.events and "actor_enter" not in state:
            state["actor_enter"] = [
                r.region_id
                for r in self.spec.structure.regions
                if any(
                    r.bounds_xy[0][0] <= a.x <= r.bounds_xy[1][0]
                    and r.bounds_xy[0][1] <= a.y <= r.bounds_xy[1][1]
                    and r.z_range[0] <= a.z <= r.z_range[1]
                    for a in self.engine.actors._states.values()
                )
            ]
        scheduled = self.scheduler.step(t, state, self.apply_event)
        events = self.engine.step_sim(
            self.stage,
            robot,
            t,
            self.adapter.device if robot is not None else None,
        )

        cmd_map = dict(agent_commands or {})
        if self.adapter is not None and self.adapter.agent_id not in cmd_map:
            cmd_map[self.adapter.agent_id] = command

        results: dict[str, Any] = {}
        if self._stage_owner is not None:
            results[self._stage_owner.agent_id] = self._stage_owner.step(
                cmd_map.get(self._stage_owner.agent_id), num_policy_steps=1
            )
            for key, agent in self.agents.items():
                if agent is not self._stage_owner:
                    results[key] = agent.step(cmd_map.get(key), num_policy_steps=1)
        else:
            for key, agent in self.agents.items():
                results[key] = agent.step(cmd_map.get(key), num_policy_steps=1)
            if self.sim is not None:
                self.sim.step(render=render)

        self.clock.tick += 1
        if agent_commands is not None:
            return results, events + scheduled
        result = results.get(self.adapter.agent_id) if self.adapter is not None else None
        return result, events + scheduled

    def close(self):
        self.rigid_views = {}
        self.initial_bodies = None
        self.cameras = {}
        for agent in self.agents.values():
            if agent is not self._stage_owner:
                agent.close()
        if self.stage is None:
            return
        # Drop event closures, Xform caches and Python's stage handle before Kit closes.
        self.engine = self.query = self.scheduler = None
        self.stage = None
        if self._stage_owner is not None:
            self._stage_owner.close()
        elif self.sim is not None:
            import gc
            import omni.usd
            import omni.kit.app

            self.sim.stop()
            self.sim.clear_instance()
            self.sim = None
            gc.collect()
            ctx = omni.usd.get_context()
            ctx.close_stage()
            app = omni.kit.app.get_app()
            for _ in range(5):
                app.update()
            if ctx.get_stage() is not None:
                raise RuntimeError("Kit did not release the active stage")

    def apply_event(self, e, started_at=None):
        from .events.scheduler import Effect, usd_effect

        if e.action == "light" and not e.target.startswith("/"):
            ctrl = self.engine.lighting
            before = ctrl.overrides.get(e.target)

            def update(elapsed):
                alpha = min(1.0, elapsed / e.fade_seconds) if e.fade_seconds else 1.0
                ctrl.overrides[e.target] = 1 + (e.value - 1) * alpha
                return ctrl.set_room(self.stage, e.target, ctrl.overrides[e.target])

            def undo():
                ctrl.overrides.pop(e.target, None)
                if before is not None:
                    ctrl.overrides[e.target] = before
                ctrl.set_room(self.stage, e.target, 1.0 if before is None else before)

            return Effect(undo, update(0.0), update)
        if e.action == "force":
            robot = getattr(self.adapter, "robot", None) if self.adapter else None
            if robot is None:
                raise ValueError("Robot force requires an articulation embodiment")
            from sillage.specs.world_spec import PhysicsForceSpec

            body_name = None if e.target in (None, "", "base") else e.target
            if body_name is not None and body_name not in robot.body_names:
                raise KeyError(f"Unknown robot link for force event: {body_name}")
            ev = PhysicsForceSpec(
                event_id=e.event_id,
                kind="sustained_wind",
                body=body_name,
                trigger_time_s=self.clock.seconds if started_at is None else started_at,
                duration_s=e.duration,
                force_n=e.value,
            )
            self.engine.physics.events.append(ev)

            def undo_force():
                if ev in self.engine.physics.events:
                    self.engine.physics.events.remove(ev)
                body_idx = robot.body_names.index(body_name) if body_name else 0
                self.engine.physics.clear_all(
                    robot, self.adapter.device, body_ids=[body_idx]
                )

            return Effect(undo_force, list(ev.force_n))
        if e.action == "smoke":
            obj = next(z for z in self.engine.smoke.zones if z.zone_id == e.target)
            key = "density"
        elif e.action == "smudge":
            obj = next(
                z
                for z in self.engine.occlusion.lens_occlusions
                if z.occlusion_id == e.target
            )
            key = "coverage_ratio"
        else:
            if (
                self.world_root == "/World/CompiledWorld"
                and e.target.startswith("/World/")
                and not e.target.startswith("/World/CompiledWorld/")
            ):
                e = e.model_copy(
                    update=dict(
                        target=e.target.replace("/World/", "/World/CompiledWorld/", 1)
                    )
                )
            return usd_effect(self.stage, e)
        old = getattr(obj, key)

        def set_value(value):
            setattr(obj, key, value)
            if e.action == "smudge":
                self.engine.occlusion._smudge_mask = None

        set_value(e.value)
        return Effect(lambda: set_value(old), getattr(obj, key))

    def snapshot(self):
        from .world_state import WorldState

        return WorldState.capture(self)

    def restore(self, snapshot):
        snapshot.restore(self)
