"""Restore physical state through the owning backend and agent states through each mounted client."""

import json
from copy import deepcopy
from dataclasses import dataclass, asdict
from pathlib import Path
from pxr import Usd, UsdPhysics, UsdGeom, Gf

from sillage.runtime.stage_paths import has_streaming_floors


def has_gpu_tensor_backend(env) -> bool:
    adapter = getattr(env, "adapter", None)
    robot = getattr(adapter, "robot", None) if adapter is not None else None
    return robot is not None and hasattr(robot, "_physics_sim_view")


def world_root_path(env) -> str:
    return getattr(
        env, "world_root", "/World/CompiledWorld" if has_gpu_tensor_backend(env) else "/World"
    )


def tensor_view(env, path):
    if path not in env.rigid_views:
        view = env.adapter.robot._physics_sim_view.create_rigid_body_view(path)
        if view.count != 1:
            raise ValueError(f"Expected one GPU rigid body at {path}")
        env.rigid_views[path] = view
    return env.rigid_views[path]


def capture_bodies(env):
    poses = {}
    gpu = has_gpu_tensor_backend(env)
    root = world_root_path(env).rstrip("/") + "/"
    for p in env.stage.Traverse():
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        path = str(p.GetPath())
        if path.startswith(root + "Agents/"):
            continue
        body = UsdPhysics.RigidBodyAPI(p)
        if (
            body.GetKinematicEnabledAttr().Get()
            or not body.GetRigidBodyEnabledAttr().Get()
        ):
            continue
        if gpu:
            if not path.startswith("/World/CompiledWorld/"):
                continue
            v = tensor_view(env, path)
            poses[path] = dict(
                pose=v.get_transforms()[0].cpu().tolist(),
                velocity=v.get_velocities()[0].cpu().tolist(),
            )
        else:
            xf = UsdGeom.Xformable(p)
            world_mat = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            poses[path] = dict(
                matrix=[[float(world_mat[r][c]) for c in range(4)] for r in range(4)],
                velocity=list(body.GetVelocityAttr().Get() or (0.0, 0.0, 0.0)),
                angular=list(body.GetAngularVelocityAttr().Get() or (0.0, 0.0, 0.0)),
            )
    return poses


def write_bodies(env, transforms):
    gpu = has_gpu_tensor_backend(env)
    for path, state in transforms.items():
        if gpu:
            import torch

            view = tensor_view(env, path)
            ids = torch.zeros(1, dtype=torch.int32, device=env.adapter.device)

            def tensor(key):
                return torch.tensor(
                    [state[key]], dtype=torch.float32, device=ids.device
                )

            view.set_transforms(tensor("pose"), ids)
            view.set_velocities(tensor("velocity"), ids)
        else:
            p = env.stage.GetPrimAtPath(path)
            if not p or not p.IsValid():
                if has_streaming_floors(env.stage, world_root_path(env)) and "/Floors/Floor_" in path:
                    continue
                raise KeyError(path)
            UsdGeom.Xformable(p).MakeMatrixXform().Set(
                Gf.Matrix4d(*sum(state["matrix"], []))
            )
            body = UsdPhysics.RigidBodyAPI(p)
            body.GetVelocityAttr().Set(Gf.Vec3f(*state["velocity"]))
            body.GetAngularVelocityAttr().Set(Gf.Vec3f(*state["angular"]))


@dataclass
class WorldState:
    tick: int
    world_id: str
    transforms: dict
    actors: dict
    noise_state: dict
    robot: object
    events: dict
    hz: float
    scenario: str
    identity: dict | None = None
    agents: dict | None = None

    @staticmethod
    def identify(env):
        agents = getattr(env, "agents", None)
        agent_sig = (
            {
                k: {
                    "name": getattr(a, "name", None),
                    "checkpoint": str(getattr(a, "checkpoint", None)),
                }
                for k, a in sorted(agents.items())
            }
            if agents
            else None
        )
        return dict(
            build=str(env.directory.resolve()),
            spec=env.spec.model_dump(mode="json"),
            scenario=env.scenario.model_dump(mode="json"),
            checkpoint=str(getattr(env.adapter, "checkpoint", None)),
            agents=agent_sig,
            hz=env.clock.hz,
        )

    def check(self, env):
        if self.identity is None:
            raise ValueError("Legacy snapshot lacks build and configuration identity")
        expected = self.identify(env)
        # Allow reading pre-Stage-1 snapshots that did not record the `agents` key
        if "agents" not in self.identity:
            expected = {k: v for k, v in expected.items() if k != "agents"}
        if self.identity != expected:
            raise ValueError("Snapshot build or configuration mismatch")

    @classmethod
    def capture(cls, env):
        scenario_eids = {e.event_id for e in env.scenario.events}
        dynamic_events = {
            eid: ev.model_dump(mode="json")
            for eid, ev in env.scheduler.events.items()
            if eid not in scenario_eids
        }
        smoke_zones_snap = [
            {
                **z.model_dump(mode="json"),
                "_base_density": getattr(z, "_base_density", None),
            }
            for z in env.engine.smoke.zones
        ]
        lens_occ_snap = [
            z.model_dump(mode="json") for z in env.engine.occlusion.lens_occlusions
        ]
        events = dict(
            overrides=env.scheduler.overrides(),
            dynamic_events=dynamic_events,
            intervention_seq=int(getattr(env, "_intervention_seq", 0)),
            curriculum_severity=float(getattr(env, "_curriculum_severity", 0.0)),
            smoke_zones=smoke_zones_snap,
            lens_occlusions=lens_occ_snap,
            finished=sorted(env.scheduler.finished),
            pending=sorted(env.scheduler.pending),
            rng=env.scheduler.rng.getstate(),
            log=deepcopy(env.scheduler.log),
            actor_telemetry=deepcopy(env.engine.actors.telemetry),
            queues=deepcopy(env.engine.actors.portals.waiting),
            portal_cooldown=deepcopy(env.engine.actors.portals.cooldown),
            previous=sorted(env.engine.physics.previous),
            elevators=deepcopy(env.engine.elevators.snapshot()),
            behaviors=deepcopy(env.engine.behaviors.snapshot()),
            door_measured_angles_deg=deepcopy(
                env.engine.behaviors.measure_door_angles_usd(
                    env.stage, world_root=world_root_path(env), allow_drive_target_fallback=False
                )
            ),
            door_states=deepcopy(
                env.engine.behaviors.measure_door_states_usd(env.stage, world_root=world_root_path(env))
            ),
            spatial_fields=deepcopy(env.engine.spatial_fields.snapshot()),
            lighting_overrides=deepcopy(env.engine.lighting.overrides),
            fire_thermal=deepcopy(env.engine.fire_thermal.snapshot()) if getattr(env.engine, "fire_thermal", None) is not None else None,
            flood_hydro=deepcopy(env.engine.flood_hydro.snapshot()) if getattr(env.engine, "flood_hydro", None) is not None else None,
            fired_seismic_nodes=sorted(getattr(env.engine, "_fired_seismic_nodes", ())),
            seismic_execution_log=deepcopy(getattr(env.engine, "seismic_execution_log", [])),
            sprinkler_patch_ids=sorted(getattr(env.engine, "_sprinkler_patch_ids", ())),
        )
        mounted = getattr(env, "agents", None) or {}
        agent_snaps = {k: a.snapshot() for k, a in mounted.items()} if mounted else None
        primary_snap = (
            agent_snaps[env.adapter.agent_id]
            if (agent_snaps and env.adapter is not None and env.adapter.agent_id in agent_snaps)
            else (env.adapter.snapshot() if env.adapter else None)
        )
        return cls(
            env.clock.tick,
            env.spec.meta.world_id,
            capture_bodies(env),
            {name: asdict(st) for name, st in env.engine.actors._states.items()},
            deepcopy(env.engine.smoke._rng.bit_generator.state),
            primary_snap,
            events,
            env.clock.hz,
            env.scenario.name,
            cls.identify(env),
            agent_snaps,
        )

    def save(self, path):
        with Path(path).open("x") as f:
            json.dump(
                vars(self),
                f,
                default=lambda t: t.detach().cpu().tolist(),
                allow_nan=False,
            )

    @classmethod
    def load(cls, path, env):
        raw = json.loads(Path(path).read_text())
        snap = cls(**raw)
        snap.check(env)
        mounted = getattr(env, "agents", None) or {}
        if snap.agents:
            for key, state in list(snap.agents.items()):
                agent = mounted.get(key)
                if agent is not None and hasattr(agent, "deserialize_snapshot"):
                    snap.agents[key] = agent.deserialize_snapshot(state)
            if env.adapter is not None and env.adapter.agent_id in snap.agents:
                snap.robot = snap.agents[env.adapter.agent_id]
        elif snap.robot is not None and env.adapter is not None:
            if hasattr(env.adapter, "deserialize_snapshot"):
                snap.robot = env.adapter.deserialize_snapshot(snap.robot)
            else:
                import torch

                def convert(x):
                    return torch.as_tensor(
                        x, dtype=torch.float32, device=env.adapter.device
                    )

                tick, root, q, qd, history, action, cmd = snap.robot
                snap.robot = (
                    tick,
                    convert(root),
                    convert(q),
                    convert(qd),
                    list(map(convert, history)),
                    convert(action),
                    convert(cmd),
                )
        return snap

    def restore(self, env):
        self.check(env)
        from .people_anim import character_yaw

        if (
            env.spec.meta.world_id,
            env.clock.hz,
            env.scenario.name,
            bool(env.adapter),
        ) != (self.world_id, self.hz, self.scenario, self.robot is not None):
            raise ValueError("Snapshot/world mismatch")
        from .actors.manager import _ActorState

        if has_gpu_tensor_backend(env) and hasattr(env.engine.physics, "clear_all"):
            env.engine.physics.clear_all(env.adapter.robot, env.adapter.device)
        w_root = world_root_path(env)
        env.clock.tick = self.tick

        # 1. Undo any currently active post-snapshot effects and restore dynamic intervene() specs first
        env.scheduler.clear_effects()
        from sillage.specs.scenario import EventSpec
        from sillage.specs.world_spec import OcclusionSpec, SmokeDustZoneSpec

        env.scheduler.events = {e.event_id: e for e in env.scenario.events}
        for eid, edata in (self.events.get("dynamic_events") or {}).items():
            env.scheduler.events[eid] = EventSpec.model_validate(edata)
        if "intervention_seq" in self.events:
            env._intervention_seq = int(self.events["intervention_seq"])
        if "curriculum_severity" in self.events:
            env._curriculum_severity = float(self.events["curriculum_severity"])

        # Determine targets owned by active/retained scheduler callbacks so we don't clobber undo baselines
        saved_ov = self.events.get("overrides", {})
        sched_smoke_targets: set[str] = set()
        sched_smudge_targets: set[str] = set()
        for status_k in ("retained", "active"):
            for key, _end in saved_ov.get(status_k, ()):
                ev_obj = env.scheduler.events.get(key)
                if ev_obj is not None:
                    if ev_obj.action == "smoke":
                        sched_smoke_targets.add(ev_obj.target)
                    elif ev_obj.action == "smudge":
                        sched_smudge_targets.add(ev_obj.target)

        if "smoke_zones" in self.events and self.events["smoke_zones"] is not None:
            existing_by_id = {z.zone_id: z for z in env.engine.smoke.zones}
            restored_zones = []
            for zraw in self.events["smoke_zones"]:
                zcopy = dict(zraw)
                base_d = zcopy.pop("_base_density", None)
                zid = str(zcopy["zone_id"])
                if zid in sched_smoke_targets and zid in existing_by_id:
                    zobj = existing_by_id[zid]
                else:
                    zobj = SmokeDustZoneSpec.model_validate(zcopy)
                if base_d is not None:
                    setattr(zobj, "_base_density", float(base_d))
                restored_zones.append(zobj)
            env.engine.smoke.zones = restored_zones

        if "lens_occlusions" in self.events and self.events["lens_occlusions"] is not None:
            existing_occ = {z.occlusion_id: z for z in env.engine.occlusion.lens_occlusions}
            restored_occ = []
            for oraw in self.events["lens_occlusions"]:
                oid = str(oraw["occlusion_id"])
                if oid in sched_smudge_targets and oid in existing_occ:
                    restored_occ.append(existing_occ[oid])
                else:
                    restored_occ.append(OcclusionSpec.model_validate(oraw))
            env.engine.occlusion.lens_occlusions = restored_occ
            env.engine.occlusion._smudge_mask = None

        # 2. Restore engine subsystems BEFORE scheduler.resume() so active callbacks bind against restored state
        skip_keys = {
            "overrides",
            "dynamic_events",
            "intervention_seq",
            "curriculum_severity",
            "smoke_zones",
            "lens_occlusions",
            "actor_telemetry",
            "door_measured_angles_deg",
            "door_states",
        }
        for key, value in self.events.items():
            if key in skip_keys:
                continue
            if key == "rng":
                env.scheduler.rng.setstate((value[0], tuple(value[1]), value[2]))
            elif key == "queues":
                env.engine.actors.portals.waiting = deepcopy(value)
            elif key == "portal_cooldown":
                env.engine.actors.portals.cooldown = deepcopy(value)
            elif key == "previous":
                env.engine.physics.previous = set(value)
            elif key == "elevators":
                env.engine.elevators.restore(value, env.stage, world_root=w_root)
            elif key == "behaviors":
                env.engine.behaviors.restore(
                    value,
                    env.stage,
                    lighting_ctrl=env.engine.lighting,
                    spatial_fields=env.engine.spatial_fields,
                    world_root=w_root,
                )
            elif key == "spatial_fields":
                env.engine.spatial_fields.restore(value, env.stage, world_root=w_root)
            elif key == "sprinkler_patch_ids":
                env.engine._sprinkler_patch_ids = set(value or ())
            elif key == "fire_thermal":
                if value is not None and getattr(env.engine, "fire_thermal", None) is not None:
                    env.engine.fire_thermal.restore(value)
                    env.engine._sync_fire_to_smoke_and_fields(stage=env.stage, world_root=w_root)
                    if env.stage is not None:
                        env.engine.fire_thermal.sync_stage(
                            env.stage, float(value.get("last_t", 0.0)), world_root=w_root
                        )
            elif key == "flood_hydro":
                if value is not None and getattr(env.engine, "flood_hydro", None) is not None:
                    env.engine.flood_hydro.restore(value)
                    env.engine._sync_flood_to_spatial_fields()
                    if env.stage is not None:
                        env.engine.flood_hydro.sync_water_meshes(env.stage, world_root=w_root)
            elif key == "fired_seismic_nodes":
                env.engine._fired_seismic_nodes = set(value or ())
            elif key == "seismic_execution_log":
                env.engine.seismic_execution_log = deepcopy(value or [])
            elif key == "lighting_overrides":
                prev_light_keys = set(env.engine.lighting.overrides.keys())
                env.engine.lighting.overrides = deepcopy(value)
                for rid in prev_light_keys - set(env.engine.lighting.overrides.keys()):
                    try:
                        env.engine.lighting.set_room(env.stage, rid, 1.0)
                    except KeyError:
                        pass
                env.engine.lighting.step_usd(env.stage, max(0, self.tick - 1) / self.hz)
            elif key in ("last", "finished", "pending"):
                setattr(env.scheduler, key, set(value))
            else:
                setattr(env.scheduler, key, deepcopy(value))

        # 3. Resume active/retained scheduler effects (doors, lights, smoke, forces, smudges)
        env.scheduler.resume(
            saved_ov,
            env.apply_event,
            max(0, self.tick - 1) / self.hz,
        )
        env.engine.lighting.step_usd(env.stage, max(0, self.tick - 1) / self.hz)
        write_bodies(env, self.transforms)
        manager = env.engine.actors
        manager._states = {key: _ActorState(**row) for key, row in self.actors.items()}
        manager.telemetry = deepcopy(self.events.get("actor_telemetry", {}))
        import math

        from sillage.runtime.stage_paths import find_actor_prim

        root = world_root_path(env)
        floor_elev_map: dict[int, float] = {}
        for r in env.spec.structure.rooms:
            floor_elev_map.setdefault(r.floor_index, float(r.elevation_z))
        actor_floor = {
            a.actor_id: next(
                (r.floor_index for r in env.spec.structure.rooms if r.room_id == a.home_room_id),
                a.floor_index,
            )
            for a in env.spec.actors
        }
        for name, state in manager._states.items():
            fl_hint = actor_floor.get(name, 0)
            if floor_elev_map:
                nearest_fl = min(floor_elev_map, key=lambda fl: abs(floor_elev_map[fl] - float(state.z)))
                if abs(floor_elev_map[nearest_fl] - float(state.z)) <= 0.65:
                    fl_hint = nearest_fl
            prim = find_actor_prim(env.stage, name, root, floor_index=fl_hint)
            if prim and prim.IsValid():
                prim.GetAttribute("xformOp:translate").Set(
                    Gf.Vec3d(state.x, state.y, state.z)
                )
                prim.GetAttribute("xformOp:rotateZ").Set(
                    math.degrees(character_yaw(state.yaw_rad))
                )
            motion = state.motion_yaw_rad if state.motion_yaw_rad is not None else state.yaw_rad
            driven = manager.anim_manager.drive_character(
                name,
                state.x,
                state.y,
                state.z,
                state.yaw_rad,
                state.speed_mps,
                max_speed_mps=next(
                    a.speed_mps for a in manager.actors if a.actor_id == name
                ),
                lookahead_xy=(
                    state.x + 1.8 * math.cos(motion),
                    state.y + 1.8 * math.sin(motion),
                ),
            )
            if name in manager.telemetry:
                manager.telemetry[name]["animation_driven"] = driven
        env.engine.smoke._rng.bit_generator.state = deepcopy(self.noise_state)
        mounted = getattr(env, "agents", None) or {}
        if self.agents:
            for key, state in self.agents.items():
                if key in mounted:
                    mounted[key].restore(state)
        elif self.robot is not None and env.adapter is not None:
            env.adapter.restore(self.robot)
        env.clock.tick = self.tick


class BodyRecorder:
    """Sample the active PhysX rigid bodies, including kinematic-to-dynamic transitions."""

    def __init__(self, env, streams, group_key: str = "bodies"):
        self.env = env
        self.streams = streams
        self.group_key = group_key
        self.gpu = has_gpu_tensor_backend(env)
        self.views = {}
        self.prims = {}
        root = world_root_path(env).rstrip("/") + "/"
        for prim in env.stage.Traverse():
            path = str(prim.GetPath())
            if not path.startswith(root) or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            if not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
                continue
            if path.startswith(root + "Actors/") or path.startswith(root + "Agents/"):
                continue
            if self.gpu:
                self.views[path] = tensor_view(env, path)
            else:
                self.prims[path] = prim
        paths = list(self.views) if self.gpu else list(self.prims)
        streams.file.attrs["body_paths"] = json.dumps(paths)

    def sample(self, tick):
        if self.gpu:
            if not self.views:
                return
            import torch

            pose = torch.cat([v.get_transforms().clone() for v in self.views.values()])
            velocity = torch.cat([v.get_velocities().clone() for v in self.views.values()])
            self.streams.append(
                self.group_key,
                tick,
                pose_xyzw=pose.cpu().numpy(),
                velocity=velocity.cpu().numpy(),
            )
        else:
            if not self.prims:
                return
            import numpy as np

            poses = []
            vels = []
            for path_k, prim_ref in list(self.prims.items()):
                prim = self.env.stage.GetPrimAtPath(path_k) if self.env.stage is not None else prim_ref
                if not prim or not prim.IsValid():
                    poses.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
                    vels.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                    continue
                mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
                t = mat.ExtractTranslation()
                q = mat.ExtractRotationQuat()
                im = q.GetImaginary()
                poses.append([t[0], t[1], t[2], im[0], im[1], im[2], q.GetReal()])
                body = UsdPhysics.RigidBodyAPI(prim)
                lv = body.GetVelocityAttr().Get() or (0.0, 0.0, 0.0)
                av = body.GetAngularVelocityAttr().Get() or (0.0, 0.0, 0.0)
                vels.append([lv[0], lv[1], lv[2], av[0], av[1], av[2]])
            self.streams.append(
                self.group_key,
                tick,
                pose_xyzw=np.asarray(poses, dtype=np.float32),
                velocity=np.asarray(vels, dtype=np.float32),
            )
