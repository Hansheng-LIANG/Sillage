"""Single owner of simulation time, stage, and world interventions.

WorldEnv is platform- and task-agnostic: robots, differential-drive bases, or
6-DoF virtual cameras mount into WorldEnv via `mount_agent()`. Legacy RL
wrappers that still construct an internal Isaac Lab ManagerBasedRLEnv declare
`owns_stage = True` and are supported transparently.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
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
        self._stage_only = False
        self._curriculum_severity: float = 0.0
        self._offline_query = None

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
        self._stage_only = bool(stage_only)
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
        self._initial_prop_state: dict[str, dict[str, Any]] | None = None
        self._capture_initial_stage_props()
        self.query = WorldQueries(self)
        return self

    def _capture_initial_stage_props(self) -> None:
        if self.stage is None:
            return
        from pxr import UsdGeom

        from sillage.runtime.stage_paths import iter_loaded_prop_roots

        prop_roots = iter_loaded_prop_roots(self.stage, self.world_root)
        if not prop_roots:
            self._initial_prop_state = {}
            return
        snap: dict[str, dict[str, Any]] = {}
        for props_root in prop_roots:
            for prim in props_root.GetChildren():
                xf = UsdGeom.Xformable(prim)
                ops: list[tuple[str, Any]] = []
                for op in xf.GetOrderedXformOps():
                    ops.append((op.GetOpName(), op.Get()))
                vis_attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
                snap[str(prim.GetPath())] = {
                    "name": prim.GetName(),
                    "path": str(prim.GetPath()),
                    "active": bool(prim.IsActive()),
                    "visibility": vis_attr.Get() if vis_attr else None,
                    "ops": ops,
                }
        self._initial_prop_state = snap

    def _restore_initial_stage_props(self) -> None:
        if self.stage is None or self._initial_prop_state is None:
            return
        from pxr import Sdf, UsdGeom

        from sillage.runtime.stage_paths import iter_loaded_prop_roots

        # Clear any session-layer overrides under /Props and /Floors/Floor_XX/Props first
        session_layer = self.stage.GetSessionLayer()
        if session_layer is not None:
            for props_root in iter_loaded_prop_roots(self.stage, self.world_root):
                props_spec = session_layer.GetPrimAtPath(Sdf.Path(str(props_root.GetPath())))
                if props_spec is not None and props_spec.nameParent is not None:
                    del props_spec.nameParent.nameChildren[props_spec.name]

        for props_root in iter_loaded_prop_roots(self.stage, self.world_root):
            for prim in list(props_root.GetChildren()):
                p_str = str(prim.GetPath())
                if p_str not in self._initial_prop_state:
                    self.stage.RemovePrim(prim.GetPath())
                    continue
                saved = self._initial_prop_state[p_str]
                prim.SetActive(saved["active"])
                if saved["visibility"] is not None:
                    UsdGeom.Imageable(prim).GetVisibilityAttr().Set(saved["visibility"])
                for op_name, val in saved["ops"]:
                    attr = prim.GetAttribute(op_name)
                    if attr and val is not None:
                        attr.Set(val)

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

        if self.engine is not None:
            if self.scheduler is not None:
                self.scheduler.clear_effects()
            if self._stage_owner is not None and hasattr(self.engine.physics, "clear_all"):
                self.engine.physics.clear_all(
                    self._stage_owner.robot, self._stage_owner.device
                )
            self.engine.reset_stage(self.stage, world_root=self.world_root)
            if self._stage_owner is None and self.initial_bodies is not None:
                write_bodies(self, self.initial_bodies)
            if self._stage_owner is None:
                self._restore_initial_stage_props()
        self.clock.tick = 0
        self._intervention_seq = 0
        self._curriculum_severity = 0.0
        from .events.scheduler import Scheduler

        self.scheduler = Scheduler(self.scenario)
        self.engine = DisturbanceEngine(self.spec.model_copy(deep=True))
        self.engine._step_dt = 1.0 / self.clock.hz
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

    # ==========================================================================
    # M12 Downstream Perception-Locomotion Realtime APIs & Branch/Curriculum Ops
    # ==========================================================================

    def prim_count(self, *, world_only: bool = True) -> int:
        """Return prim count under `self.world_root` (or entire stage if `world_only=False`)."""
        if self.stage is None:
            return 0
        if world_only:
            from pxr import Usd

            root = self.stage.GetPrimAtPath(self.world_root)
            if root and root.IsValid():
                return sum(1 for _ in Usd.PrimRange(root))
        return sum(1 for _ in self.stage.Traverse())

    def switch_branch(
        self,
        branch_dir: str | Path,
        *,
        stage_only: bool | None = None,
        reset_after: bool = True,
    ) -> dict[str, Any]:
        """Cleanly tear down the current world and load a counterfactual branch with zero Prim/stage leaks."""
        import gc
        from sillage.specs.scenario import ScenarioSpec

        new_dir = Path(branch_dir).resolve()
        spec_path = new_dir / "world_spec.yaml"
        if not spec_path.is_file():
            spec_path = new_dir / "source_spec.yaml"
        if not spec_path.is_file():
            raise FileNotFoundError(f"No world_spec.yaml or source_spec.yaml in {new_dir}")

        use_stage_only = self._stage_only if stage_only is None else bool(stage_only)
        saved_agents = dict(self.agents)
        saved_primary = self.adapter
        saved_owner = self._stage_owner

        # Close active stage & drop caches cleanly
        if self.stage is not None:
            self.close()
        gc.collect()

        self.directory = new_dir
        self.spec = WorldSpec.from_yaml(spec_path)
        scenario_file = self.directory / "scenario.json"
        self.scenario = (
            ScenarioSpec.model_validate_json(scenario_file.read_text(encoding="utf-8"))
            if scenario_file.is_file()
            else ScenarioSpec(name="default", seed=self.spec.meta.seed)
        )
        self.agents = saved_agents
        self.adapter = saved_primary
        self._stage_owner = saved_owner
        self._offline_query = None
        self.load(stage_only=use_stage_only)
        if reset_after:
            self.reset()
        return {
            "world_id": self.spec.meta.world_id,
            "directory": str(self.directory),
            "prim_count": self.prim_count(),
        }

    def set_curriculum(
        self,
        severity: float,
        *,
        disaster_preset: str | None = None,
        branch_manager: Any = None,
        target_room_id: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Adjust difficulty curriculum continuously (`severity ∈ [0, 1]`), live or via branch switch."""
        sev = max(0.0, min(1.0, float(severity)))
        self._curriculum_severity = sev

        if branch_manager is not None and disaster_preset is not None:
            sig = hashlib.sha1(
                f"{disaster_preset}|{sev:.4f}|{target_room_id or ''}|{seed}".encode("utf-8")
            ).hexdigest()[:8]
            br_id = f"curr_{disaster_preset}_s{int(round(sev * 100))}_{sig}"
            _, rec = branch_manager.fork_branch(
                br_id,
                disaster=disaster_preset,
                severity=sev,
                target_room_id=target_room_id,
                seed=seed,
                compile_usd=True,
                overwrite=True,
            )
            info = self.switch_branch(rec.branch_dir, reset_after=True)
            return {"mode": "branch_fork", "severity": sev, "preset": disaster_preset, "branch_id": br_id, **info}

        # Live in-place disturbance scaling on the loaded stage/engine
        scaled_smoke = 0
        scaled_lights = 0
        if self.engine is not None:
            for z in self.engine.smoke.zones:
                base_d = float(getattr(z, "_base_density", z.density))
                setattr(z, "_base_density", base_d)
                z.density = round(max(0.0, base_d * (0.25 + 1.15 * sev)), 4)
                z.depth_beta = round(z.density * 0.65, 4)
                scaled_smoke += 1
            if self.stage is not None:
                light_factor = round(max(0.10, 1.0 - 0.78 * sev), 3)
                for rm in self.spec.structure.rooms:
                    if rm.attributes.get("power_outage_active") or sev >= 0.65:
                        try:
                            self.engine.lighting.overrides[rm.room_id] = light_factor
                            self.engine.lighting.set_room(self.stage, rm.room_id, light_factor)
                            scaled_lights += 1
                        except KeyError:
                            continue
        return {
            "mode": "live_in_place",
            "severity": sev,
            "scaled_smoke_zones": scaled_smoke,
            "scaled_lights": scaled_lights,
        }

    def _get_offline_query(self):
        if self._offline_query is None:
            from sillage.queries.offline import OfflineWorldQuery

            self._offline_query = OfflineWorldQuery(self.directory)
        return self._offline_query

    def _live_floor_objects(
        self,
        q: Any,
        fz: float,
        ceil_max: float,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Merge compile-time manifest objects with live USD stage transforms, visibility, and runtime spawns."""
        from sillage.specs.manifest import ObjectGroundTruth

        base_objs = list(q.manifest.objects)
        if self.stage is None:
            fl_objs = [o for o in base_objs if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_max]
            return fl_objs, {o.object_id: o for o in fl_objs}

        from pxr import Usd, UsdGeom

        from sillage.runtime.stage_paths import (
            has_streaming_floors,
            is_floor_loaded,
            iter_loaded_prop_roots,
        )

        prop_roots = iter_loaded_prop_roots(self.stage, self.world_root)
        is_streaming = has_streaming_floors(self.stage, self.world_root)
        if not prop_roots and not is_streaming:
            fl_objs = [o for o in base_objs if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_max]
            return fl_objs, {o.object_id: o for o in fl_objs}

        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.guide],
            useExtentsHint=True,
        )
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        stage_prims: dict[str, Any] = {}
        for p_root in prop_roots:
            for child in p_root.GetChildren():
                stage_prims[child.GetName()] = child
        room_floor_by_id = {r.room_id: r.floor_index for r in q.spec.structure.rooms}
        live_objs: list[ObjectGroundTruth] = []
        seen_ids: set[str] = set()

        for o in base_objs:
            oid = o.object_id
            seen_ids.add(oid)
            prim = stage_prims.get(oid)
            if prim is None or not prim.IsValid():
                # On streaming stages, if this object's floor payload is currently unloaded, keep static manifest GT!
                if is_streaming:
                    fl_obj = room_floor_by_id.get(o.room_id)
                    if fl_obj is not None and not is_floor_loaded(self.stage, fl_obj, self.world_root):
                        if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_max:
                            live_objs.append(o)
                        continue
                # Keep non-stage virtual objects only if they were never under /Props
                if "/Props/" in o.prim_path:
                    continue
                if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_max:
                    live_objs.append(o)
                continue
            if not prim.IsActive():
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue

            wb = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if wb.IsEmpty():
                if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_max:
                    live_objs.append(o)
                continue

            mn, mx = wb.GetMin(), wb.GetMax()
            new_min = (float(mn[0]), float(mn[1]), float(mn[2]))
            new_max = (float(mx[0]), float(mx[1]), float(mx[2]))
            if new_max[2] <= fz + 0.02 or new_min[2] >= ceil_max:
                continue

            mat = xform_cache.GetLocalToWorldTransform(prim)
            flat_mat = [round(float(mat[r][c]), 6) for r in range(4) for c in range(4)]
            cached_mat = o.attributes.get("baked_matrix") or o.attributes.get("compiled_matrix")
            mat_changed = (
                cached_mat is None
                or len(cached_mat) != 16
                or any(abs(flat_mat[k] - float(cached_mat[k])) > 1e-5 for k in range(16))
            )
            moved = (
                mat_changed
                or abs(new_min[0] - o.aabb_min[0]) > 1e-4
                or abs(new_min[1] - o.aabb_min[1]) > 1e-4
                or abs(new_min[2] - o.aabb_min[2]) > 1e-4
                or abs(new_max[0] - o.aabb_max[0]) > 1e-4
                or abs(new_max[1] - o.aabb_max[1]) > 1e-4
                or abs(new_max[2] - o.aabb_max[2]) > 1e-4
            )
            if not moved:
                live_objs.append(o)
                continue

            attrs = dict(o.attributes)
            attrs["compiled_matrix"] = flat_mat
            if "baked_matrix" in attrs:
                attrs["baked_matrix"] = flat_mat
            lb = bbox_cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
            if not lb.IsEmpty():
                lmn, lmx = lb.GetMin(), lb.GetMax()
                attrs["local_bounds"] = [
                    [round(float(lmn[0]), 5), round(float(lmn[1]), 5), round(float(lmn[2]), 5)],
                    [round(float(lmx[0]), 5), round(float(lmx[1]), 5), round(float(lmx[2]), 5)],
                ]
            # Derive live tilt from world up-axis alignment
            up_z = max(-1.0, min(1.0, float(mat[2][2]) / max(1e-6, math.sqrt(float(mat[2][0]) ** 2 + float(mat[2][1]) ** 2 + float(mat[2][2]) ** 2))))
            attrs["baked_tilt_deg"] = round(math.degrees(math.acos(abs(up_z))), 2)
            live_center = (
                round(0.5 * (new_min[0] + new_max[0]), 5),
                round(0.5 * (new_min[1] + new_max[1]), 5),
                round(float(new_min[2]), 5),
            )
            live_objs.append(
                o.model_copy(
                    update={
                        "pose_xyz": live_center,
                        "aabb_min": new_min,
                        "aabb_max": new_max,
                        "attributes": attrs,
                    }
                )
            )

        # Include dynamically spawned runtime props under /World/Props not present at compile time
        for pname, prim in stage_prims.items():
            if pname in seen_ids or not prim.IsActive():
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            wb = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if wb.IsEmpty():
                continue
            mn, mx = wb.GetMin(), wb.GetMax()
            new_min = (float(mn[0]), float(mn[1]), float(mn[2]))
            new_max = (float(mx[0]), float(mx[1]), float(mx[2]))
            if new_max[2] <= fz + 0.02 or new_min[2] >= ceil_max:
                continue
            mat = xform_cache.GetLocalToWorldTransform(prim)
            flat_mat = [round(float(mat[r][c]), 6) for r in range(4) for c in range(4)]
            attrs: dict[str, Any] = {"compiled_matrix": flat_mat, "runtime_spawned": True}
            lb = bbox_cache.ComputeLocalBound(prim).ComputeAlignedRange()
            if not lb.IsEmpty():
                lmn, lmx = lb.GetMin(), lb.GetMax()
                attrs["local_bounds"] = [
                    [round(float(lmn[0]), 5), round(float(lmn[1]), 5), round(float(lmn[2]), 5)],
                    [round(float(lmx[0]), 5), round(float(lmx[1]), 5), round(float(lmx[2]), 5)],
                ]
            live_objs.append(
                ObjectGroundTruth(
                    object_id=pname,
                    category=str(prim.GetCustomDataByKey("category") or "dynamic_prop"),
                    room_id=str(prim.GetCustomDataByKey("room_id") or ""),
                    prim_path=str(prim.GetPath()),
                    asset_id=str(prim.GetCustomDataByKey("asset_id") or f"runtime:{pname}"),
                    pose_xyz=(
                        round(0.5 * (new_min[0] + new_max[0]), 5),
                        round(0.5 * (new_min[1] + new_max[1]), 5),
                        round(float(new_min[2]), 5),
                    ),
                    quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                    canonical_front_w=(1.0, 0.0, 0.0),
                    aabb_min=new_min,
                    aabb_max=new_max,
                    physics_mode="dynamic_pushable",
                    attributes=attrs,
                )
            )

        return live_objs, {o.object_id: o for o in live_objs}

    def query_local_elevation_and_clearance_slice(
        self,
        xy: tuple[float, float],
        *,
        floor_index: int = 0,
        radius_m: float = 1.5,
        resolution_m: float = 0.25,
        robot_radius_m: float = 0.20,
    ) -> dict[str, Any]:
        """Sample a local 2D elevation, obstacle height, headroom, and traversability slice around `xy`."""
        from sillage.worldgen.navigation.traversability3d import classify_point_3d, point_in_floor_cutout
        from sillage.specs.structure import contains
        from sillage.worldgen.compiler.geometry import outline

        q = self._get_offline_query()
        fl_rooms = [r for r in self.spec.structure.rooms if r.floor_index == floor_index]
        if not fl_rooms:
            raise ValueError(f"Unknown floor_index={floor_index}")
        fz = float(fl_rooms[0].elevation_z)
        ceil_max = max(r.elevation_z + r.ceiling_height for r in fl_rooms)
        fl_objs, live_by_id = self._live_floor_objects(q, fz, ceil_max)

        cx, cy = float(xy[0]), float(xy[1])
        half_n = max(1, int(math.ceil(radius_m / resolution_m)))
        n = 2 * half_n + 1
        elev_grid: list[list[float]] = []
        headroom_grid: list[list[float]] = []
        tier_grid: list[list[str]] = []
        max_obs_h = 0.0
        max_slab_tilt_deg = 0.0
        low_clearance_cells = 0

        for iy in range(-half_n, half_n + 1):
            e_row: list[float] = []
            h_row: list[float] = []
            t_row: list[str] = []
            wy = cy + iy * resolution_m
            for ix in range(-half_n, half_n + 1):
                wx = cx + ix * resolution_m
                rm = next((r for r in fl_rooms if contains(outline(r), wx, wy)), None)
                if rm is None or point_in_floor_cutout(self.spec, rm, wx, wy, margin_m=0.0):
                    e_row.append(round(fz - 1.0, 3))
                    h_row.append(0.0)
                    t_row.append("blocked")
                    continue
                tier, hits, headroom = classify_point_3d(
                    wx, wy, fz, fl_objs, radius_m=robot_radius_m, use_obb_slices=True
                )
                obs_h = 0.0
                for hid in hits:
                    obj = live_by_id.get(hid) or q.objects_by_id.get(hid)
                    if obj is not None:
                        if obj.aabb_min[2] < fz + 0.45:
                            obs_h = max(obs_h, max(0.0, obj.aabb_max[2] - fz))
                        t_deg = float(
                            obj.attributes.get(
                                "baked_tilt_deg",
                                max((abs(float(v)) for v in obj.attributes.get("tilt_deg", [0.0])), default=0.0),
                            )
                        )
                        max_slab_tilt_deg = max(max_slab_tilt_deg, t_deg)
                max_obs_h = max(max_obs_h, obs_h)
                if tier == "low_clearance":
                    low_clearance_cells += 1
                e_row.append(round(fz + obs_h, 3))
                h_row.append(round(float(headroom), 3))
                t_row.append(tier)
            elev_grid.append(e_row)
            headroom_grid.append(h_row)
            tier_grid.append(t_row)

        return {
            "center_xy": [round(cx, 3), round(cy, 3)],
            "floor_index": floor_index,
            "floor_z_m": round(fz, 4),
            "resolution_m": resolution_m,
            "shape_yx": [n, n],
            "elevation_m": elev_grid,
            "free_headroom_m": headroom_grid,
            "traversability_tier": tier_grid,
            "max_obstacle_height_m": round(max_obs_h, 3),
            "max_slab_tilt_deg": round(max_slab_tilt_deg, 2),
            "low_clearance_cells": low_clearance_cells,
        }

    def query_surface_friction_and_water(
        self,
        xyz: tuple[float, float, float],
        *,
        floor_index: int | None = None,
    ) -> dict[str, Any]:
        """Query floor-isolated dynamic surface friction, flood water depth & hydrodynamic drag at `xyz`."""
        if self.engine is not None and hasattr(self.engine, "spatial_fields"):
            return self.engine.spatial_fields.sample_water_and_drag(xyz, floor_index=floor_index)
        from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine

        return SpatialFieldEngine(self.spec).sample_water_and_drag(xyz, floor_index=floor_index)

    def query_floor_surface_and_water(
        self,
        xyz: tuple[float, float, float],
        *,
        floor_index: int | None = None,
    ) -> dict[str, Any]:
        """Query standing floor water, friction & drag directly beneath `xyz` (consistent across camera heights).

        Also returns `camera_submerged: bool` indicating whether `xyz[2]` itself lies below the water surface.
        """
        rid = self.query.room_at(*xyz) if self.query is not None else self._get_offline_query().room_at(*xyz)
        rm = next((r for r in self.spec.structure.rooms if r.room_id == rid), None)
        if rm is None and floor_index is not None:
            rm = next((r for r in self.spec.structure.rooms if r.floor_index == floor_index), None)
        eff_fl = rm.floor_index if rm is not None else floor_index
        floor_z = float(rm.elevation_z) if rm is not None else 0.0
        floor_xyz = (float(xyz[0]), float(xyz[1]), floor_z + 0.02)
        info = dict(self.query_surface_friction_and_water(floor_xyz, floor_index=eff_fl))
        info["camera_submerged"] = bool(
            info.get("flooded", False) and float(xyz[2]) <= floor_z + float(info.get("water_depth_m", 0.0))
        )
        return info

    def query_door_and_elevator_states(self) -> dict[str, Any]:
        """Query live USD door angles & modes plus elevator operational/fault states."""
        doors: dict[str, dict[str, Any]] = {}
        for op in self.spec.structure.openings:
            if op.door_mode == "none" or "exterior" in op.connects:
                continue
            live_angle = float(op.initial_angle_deg)
            if self.query is not None and self.stage is not None:
                try:
                    live_angle = round(float(self.query.door_angle(op.opening_id)), 2)
                except Exception:
                    pass
            doors[op.opening_id] = {
                "door_mode": op.door_mode,
                "angle_deg": live_angle,
                "connects": list(op.connects),
                "center_xy": list(op.center_xy),
            }
        elevators: dict[str, dict[str, Any]] = {}
        for ev in getattr(self.spec.structure, "elevators", ()):
            elevators[ev.elevator_id] = {
                "fault_mode": ev.fault_mode,
                "fault_floor": ev.fault_floor,
                "floor_indices": list(ev.floor_indices),
                "operational": ev.fault_mode == "normal",
            }
        return {"doors": doors, "elevators": elevators}

    def capture_dual_channel_rgbd(
        self,
        rgb: Any,
        depth: Any,
        *,
        cam_pose_xyz: tuple[float, float, float] | None = None,
        semantic_ids: Any = None,
        instance_ids: Any = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Return synchronized clean ground-truth and disturbance-degraded RGB-D + segmentation bundle."""
        import numpy as np
        from sillage.worldgen.damage.operators.fire_smoke import apply_fire_sensor_degradation

        clean_rgb = np.asarray(rgb, dtype=np.uint8)[..., :3].copy()
        clean_depth = np.asarray(depth, dtype=np.float32).copy()

        xyz = cam_pose_xyz or self._primary_agent_xyz() or (0.0, 0.0, 1.4)
        rid = self.query.room_at(*xyz) if self.query is not None else self._get_offline_query().room_at(*xyz)
        rm = next((r for r in self.spec.structure.rooms if r.room_id == rid), None)

        smoke_d = 0.0
        if self.engine is not None and hasattr(self.engine, "spatial_fields") and rid:
            smoke_d = max(smoke_d, float(self.engine.spatial_fields.room_smoke_density.get(rid, 0.0)))
        if rm is not None:
            smoke_d = max(smoke_d, float(rm.attributes.get("smoke_density", 0.0)))
        light_f = 1.0
        if self.engine is not None and rid in self.engine.lighting.overrides:
            light_f = float(self.engine.lighting.overrides[rid])
        elif rm is not None:
            light_f = float(rm.attributes.get("l2_light_factor", 1.0))

        water_info = self.query_floor_surface_and_water(xyz, floor_index=rm.floor_index if rm else None)
        fire_glow = 0.35 if any(f.channel == "fire_glow" and f.host_unit_id == rid for f in self.spec.disturbances.spatial_fields) else 0.0
        if self.engine is not None and getattr(self.engine, "fire_thermal", None) is not None and rid:
            ft_st = self.engine.fire_thermal.states.get(rid)
            if ft_st is not None and ft_st.ignited and ft_st.hrr_kw > 10.0:
                fire_glow = max(
                    fire_glow,
                    round(min(0.6, 0.15 + 0.45 * (ft_st.hrr_kw / max(100.0, ft_st.peak_hrr_kw or 650.0))), 4),
                )

        deg_rgb, deg_depth, metrics = apply_fire_sensor_degradation(
            clean_rgb,
            clean_depth,
            smoke_density=smoke_d,
            light_factor=light_f,
            fire_glow=fire_glow,
            seed=seed,
        )
        # Specular standing-water depth reflection jitter on lower-half floor pixels when flooded
        if water_info["flooded"]:
            h = deg_depth.shape[0]
            water_band = deg_depth[int(h * 0.55) :, :]
            valid_w = np.isfinite(water_band) & (water_band > 0.1)
            rng_w = np.random.default_rng(int(seed) + 919)
            refl_mask = valid_w & (rng_w.random(size=water_band.shape) < min(0.35, water_info["water_depth_m"] * 1.6))
            water_band[refl_mask] *= 1.35
            metrics["water_reflection_ratio"] = round(float(np.sum(refl_mask)) / max(1, int(np.sum(valid_w))), 4)

        return {
            "clean_rgb": clean_rgb,
            "clean_depth": clean_depth,
            "degraded_rgb": deg_rgb,
            "degraded_depth": deg_depth,
            "semantic_ids": np.asarray(semantic_ids).copy() if semantic_ids is not None else None,
            "instance_ids": np.asarray(instance_ids).copy() if instance_ids is not None else None,
            "room_id": rid,
            "cam_pose_xyz": [round(float(v), 4) for v in xyz],
            "smoke_density": round(smoke_d, 4),
            "light_factor": round(light_f, 4),
            "water_depth_m": round(float(water_info["water_depth_m"]), 5),
            "degradation_metrics": metrics,
        }

    def query_contact_forces(self, *, peak: bool = False) -> dict[str, list[float]]:
        """Query per-link world contact forces (returns `{}` gracefully when no contact sensor is mounted)."""
        if self.query is None or self.adapter is None or getattr(self.adapter, "contacts", None) is None:
            return {}
        return self.query.contacts(peak=peak)
