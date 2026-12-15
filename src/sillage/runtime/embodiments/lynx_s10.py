from pathlib import Path
import math
import json
from .base import EmbodimentAdapter, EmbodimentTelemetry
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass

from rl_training.assets.deeprobotics import (
    DEEPROBOTICS_S10_V8_CFG,
    DEEPROBOTICS_S10_CFG,
)
from rl_training.policy import TermHistory, load_s10_actor
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.v7_env_cfg import (
    S10V7ActionsCfg,
    S10V7CommandsCfg,
    S10V7CurriculumCfg,
    S10V7EventCfg,
    S10V7ObservationsCfg,
    S10V7RewardsCfg,
    S10V7TerminationsCfg,
)


def build_s10_indoor_env_cfg(
    world_usda: Path,
    spawn_xyz: tuple[float, float, float],
    seed: int = 42,
    version="v8",
    sensors=(),
) -> ManagerBasedRLEnvCfg:
    model = DEEPROBOTICS_S10_V8_CFG if version == "v8" else DEEPROBOTICS_S10_CFG

    @configclass
    class S10IndoorSceneCfg(InteractiveSceneCfg):
        world_bundle: AssetBaseCfg = AssetBaseCfg(
            prim_path="/World/CompiledWorld",
            spawn=sim_utils.UsdFileCfg(usd_path=str(world_usda)),
        )
        robot: ArticulationCfg = model.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=model.init_state.replace(
                pos=(spawn_xyz[0], spawn_xyz[1], spawn_xyz[2] + 0.48),
            ),
        )
        contacts: ContactSensorCfg = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            update_period=0.0,
            history_length=4,
        )
        fpv_camera: CameraCfg = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link/front_rgbd",
            update_period=0.0,
            update_latest_camera_pose=True,
            height=360,
            width=640,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=18.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.10, 25.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.34, 0.0, 0.13),
                # World convention (+X forward, +Z up), pitched down ~6 deg
                rot=(0.99863, 0.0, 0.05234, 0.0),
                convention="world",
            ),
        )

    @configclass
    class S10IndoorEnvCfg(ManagerBasedRLEnvCfg):
        scene: S10IndoorSceneCfg = S10IndoorSceneCfg(num_envs=1, env_spacing=20.0)
        actions: S10V7ActionsCfg = S10V7ActionsCfg()
        observations: S10V7ObservationsCfg = S10V7ObservationsCfg()
        commands: S10V7CommandsCfg = S10V7CommandsCfg()
        rewards: S10V7RewardsCfg = S10V7RewardsCfg()
        terminations: S10V7TerminationsCfg = S10V7TerminationsCfg()
        events: S10V7EventCfg = S10V7EventCfg()
        curriculum: S10V7CurriculumCfg = S10V7CurriculumCfg()

        def __post_init__(self):
            self.seed = seed
            self.decimation = 4
            self.episode_length_s = 1.0e6
            self.sim.dt = 0.005
            self.sim.render_interval = self.decimation
            self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=2.0,
                dynamic_friction=2.0,
                restitution=0.0,
            )
            self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
            self.sim.physx.max_position_iteration_count = 4
            self.sim.physx.max_velocity_iteration_count = 1
            self.viewer.resolution = (960, 540)

    cfg = S10IndoorEnvCfg()
    if "physics" in sensors:
        from sillage.recorder.physics import PhysicsRecorderCfg

        cfg.recorders = PhysicsRecorderCfg()
    if "imu" in sensors:
        from isaaclab.sensors import ImuCfg

        cfg.scene.imu = ImuCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link", update_period=0.0
        )
    if "segmentation" in sensors:
        cfg.scene.fpv_camera.data_types = [
            *cfg.scene.fpv_camera.data_types,
            "instance_id_segmentation_fast",
        ]
        cfg.scene.fpv_camera.colorize_instance_id_segmentation = False
    if "lidar" in sensors:
        cfg.sim.enable_scene_query_support = True
    return cfg


def update_follow_camera(
    env: ManagerBasedRLEnv, offset: tuple[float, float, float] = (-1.45, -0.45, 0.90)
) -> None:
    robot = env.scene["robot"]
    pos = robot.data.root_pos_w[0]
    quat = robot.data.root_quat_w[0]
    cam_off = torch.tensor(offset, dtype=pos.dtype, device=pos.device)
    eye = math_utils.transform_points(
        cam_off.unsqueeze(0),
        pos=pos.unsqueeze(0),
        quat=math_utils.yaw_quat(quat.unsqueeze(0)),
    ).squeeze(0)
    look = pos.clone()
    look[2] += 0.10
    env.viewport_camera_controller.set_view_env_index(env_index=0)
    env.viewport_camera_controller.update_view_to_world()
    env.viewport_camera_controller.update_view_location(
        eye=eye.cpu().numpy(), lookat=look.cpu().numpy()
    )


class LynxS10(EmbodimentAdapter):
    """Single environment Isaac Lab adapter, using the training team's policy loader.

    S10 serves as the high-fidelity wheeled-legged physical validation probe for the world.
    """

    name = "lynx_s10"
    owns_stage = True

    def __init__(self, checkpoint, spawn, seed=42, sensors=()):
        self.sensors = sensors
        self.checkpoint = Path(checkpoint)
        self.metadata = json.loads(self.checkpoint.with_suffix(".json").read_text())
        self.version = self.metadata["actor_schema"].split("-")[1]
        self.spawn = spawn
        self.seed = seed
        if self.version not in ("v7", "v8") or tuple(
            self.metadata[k]
            for k in ("history", "frame_dim", "observation_dim", "action_dim", "dt")
        ) != (5, 53, 265, 16, 0.02):
            raise ValueError(self.metadata)

    def load(self, directory):
        cfg = build_s10_indoor_env_cfg(
            directory / "world.usda", self.spawn, self.seed, self.version, self.sensors
        )
        self.env = ManagerBasedRLEnv(cfg=cfg, render_mode="rgb_array")
        self.env.m3_substeps = []
        self.device = self.env.device
        self.actor = load_s10_actor(self.checkpoint, self.device)
        self.history = TermHistory(self.actor.history, self.device)
        self.cmd = self.env.command_manager.get_term("base_velocity")
        self.robot = self.env.scene["robot"]
        self.camera = self.env.scene["fpv_camera"]
        self.contacts = self.env.scene["contacts"]
        self.wheel_ids = [
            i for i, k in enumerate(self.robot.body_names) if k.endswith("_wheel")
        ]
        self.contact_ids = [
            self.contacts.body_names.index(self.robot.body_names[i])
            for i in self.wheel_ids
        ]
        if len(self.wheel_ids) != 4:
            raise ValueError(self.robot.body_names)
        return self.env.sim.stage

    def wheel_observations(self, spec):
        d = self.robot.data
        v = d.body_link_lin_vel_w[0, self.wheel_ids]
        omega = d.body_link_ang_vel_w[0, self.wheel_ids]
        # Flat floor only. Wheel collision radius from the S10 URDF.
        surface = torch.zeros_like(v)
        surface[:, 2] = -0.081
        tangent = (v + torch.linalg.cross(omega, surface))[:, :2]
        forces = self.contacts.data.net_forces_w[0, self.contact_ids]
        pos = d.body_link_pos_w[0, self.wheel_ids]
        patch = torch.zeros(4, dtype=torch.bool, device=self.device)
        for ev in spec.disturbances.physics_forces:
            if ev.kind == "friction_patch" and ev.bounds_xy:
                (a, b), (c, g) = ev.bounds_xy
                patch |= (
                    (pos[:, 0] >= a)
                    & (pos[:, 0] <= c)
                    & (pos[:, 1] >= b)
                    & (pos[:, 1] <= g)
                )
        return dict(
            wheel_bottom_vxy=tangent.cpu().numpy(),
            wheel_contact_n=forces.norm(dim=-1).cpu().numpy(),
            on_patch=patch.cpu().numpy(),
        )

    def telemetry(self):
        d = self.robot.data

        def vec(v):
            return tuple(v[0].detach().cpu().tolist())

        return EmbodimentTelemetry(
            self.tick * self.env.step_dt,
            vec(d.root_pos_w),
            vec(d.root_quat_w),
            vec(d.root_lin_vel_b),
            vec(d.root_ang_vel_b),
        )

    def reset(self, spawn_xyz=None, yaw_rad=0.0):
        self.env.reset()
        if spawn_xyz is not None or yaw_rad:
            state = self.robot.data.default_root_state.clone()
            if spawn_xyz is not None:
                state[0, :3] = torch.tensor(spawn_xyz, device=self.device)
            state[0, 3:7] = torch.tensor(
                [math.cos(yaw_rad / 2), 0, 0, math.sin(yaw_rad / 2)], device=self.device
            )
            self.robot.write_root_pose_to_sim(state[:, :7])
        self.cmd.vel_command_b[:] = 0.0
        self.tick = 0
        self.done = False
        self.reason = None
        return self.telemetry()

    @torch.inference_mode()
    def step(self, cmd, num_policy_steps=1):
        if cmd.mode not in ("walk", "stop"):
            raise ValueError(cmd.mode)
        for _ in range(num_policy_steps):
            if self.done:
                raise RuntimeError("Reset before stepping a terminated episode")
            values = (cmd.vx, cmd.vy, cmd.wz) if cmd.mode == "walk" else (0.0, 0.0, 0.0)
            self.cmd.vel_command_b[0] = torch.tensor(values, device=self.device)
            self.applied_command = self.cmd.vel_command_b.clone()
            frame = self.env.observation_manager.compute()["policy"]
            self.flat = (
                self.history.push(frame) if self.tick else self.history.reset(frame)
            )
            action = getattr(self, "override_action", None)
            self.action = (
                self.actor(self.flat)
                if action is None
                else torch.as_tensor(
                    action, dtype=torch.float32, device=self.device
                ).reshape(1, 16)
            )
            self.env.m3_substeps.clear()
            _, _, terminated, truncated, _ = self.env.step(self.action)
            self.tick += 1
            if bool((terminated | truncated).any()):
                self.done = True
                self.reason = "terminated" if bool(terminated.any()) else "truncated"
                break
        return self.telemetry()

    def close(self):
        self.env.close()

    def stream_metadata(self):
        return dict(
            embodiment=f"lynx_s10_{self.version}",
            obs_dim=int(self.metadata["observation_dim"]),
            action_dim=int(self.metadata["action_dim"]),
            dof_count=len(self.robot.joint_names),
            decimation=int(self.env.cfg.decimation),
            camera_offset=[0.34, 0.0, 0.13],
        )

    def snapshot(self):
        data = self.robot.data
        prev_action = getattr(self.env.action_manager, "_prev_action", None)
        return (
            self.tick,
            data.root_state_w.clone(),
            data.joint_pos.clone(),
            data.joint_vel.clone(),
            [v.clone() for v in self.history._frames],
            self.env.action_manager.action.clone(),
            self.cmd.vel_command_b.clone(),
            prev_action.clone() if prev_action is not None else None,
        )

    def deserialize_snapshot(self, raw):
        def convert(x):
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)

        if len(raw) == 7:
            tick, root, q, qd, history, action, cmd = raw
            prev_action = None
        else:
            tick, root, q, qd, history, action, cmd, prev_action = raw
        return (
            int(tick),
            convert(root),
            convert(q),
            convert(qd),
            list(map(convert, history)),
            convert(action),
            convert(cmd),
            convert(prev_action) if prev_action is not None else None,
        )

    @torch.inference_mode()
    def restore(self, saved):
        self.done = False
        self.reason = None
        if len(saved) == 7:
            self.tick, root, q, qd, frames, action, cmd = saved
            prev_action = None
        else:
            self.tick, root, q, qd, frames, action, cmd, prev_action = saved
        self.robot.write_root_state_to_sim(root)
        self.robot.write_joint_state_to_sim(q, qd)
        self.history._frames.clear()
        self.history._frames.extend(v.clone() for v in frames)
        self.env.action_manager.action.copy_(action)
        if prev_action is not None and hasattr(self.env.action_manager, "_prev_action"):
            self.env.action_manager._prev_action.copy_(prev_action)
        self.cmd.vel_command_b.copy_(cmd)
        self.env.sim.forward()
