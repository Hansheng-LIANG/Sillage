"""Checkpoint-free differential-drive wheeled base mounted directly into WorldEnv.

Serves as a lightweight second robot embodiment to validate platform-agnostic
WorldEnv stepping, pushing/collision, sensor mounting, and generalized HDF5 recording
without relying on external locomotion checkpoints.
"""

from __future__ import annotations

import math
from typing import Any

from pxr import Gf, UsdGeom, UsdPhysics

from .base import EmbodimentAdapter, EmbodimentTelemetry, HighLevelCommand


def _yaw_to_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))


class DiffDriveAgent(EmbodimentAdapter):
    """Lightweight kinematic differential-drive robot (`owns_stage = False`)."""

    name = "diff_drive"
    owns_stage = False

    def __init__(
        self,
        spawn: tuple[float, float, float] = (0.0, 0.0, 0.0),
        seed: int = 42,
        sensors: list[str] | tuple[str, ...] = ("rgb", "depth"),
        control_hz: float = 50.0,
        wheel_radius_m: float = 0.10,
        track_width_m: float = 0.46,
        chassis_size_m: tuple[float, float, float] = (0.56, 0.42, 0.24),
        max_vx_mps: float = 1.2,
        max_wz_rps: float = 2.0,
        agent_id: str | None = None,
    ):
        self.spawn = tuple(float(v) for v in spawn)
        self.seed = int(seed)
        self.sensors = list(sensors)
        self.control_hz = float(control_hz)
        self.wheel_radius_m = float(wheel_radius_m)
        self.track_width_m = float(track_width_m)
        self.chassis_size_m = tuple(float(v) for v in chassis_size_m)
        self.max_vx_mps = float(max_vx_mps)
        self.max_wz_rps = float(max_wz_rps)
        if agent_id:
            self.agent_id = agent_id

        self.stage = None
        self.sim = None
        self.world_root = "/World"
        self.prim_path: str | None = None
        self.camera_path: str | None = None
        self.base_z_offset = self.wheel_radius_m + self.chassis_size_m[2] * 0.5

        self.pos = [self.spawn[0], self.spawn[1], self.spawn[2] + self.base_z_offset]
        self.yaw_rad = 0.0
        self.wheel_angles = [0.0, 0.0]
        self.wheel_omegas = [0.0, 0.0]
        self.lin_vel_b = (0.0, 0.0, 0.0)
        self.ang_vel_b = (0.0, 0.0, 0.0)
        self.applied_command = (0.0, 0.0, 0.0)
        self.tick = 0
        self.done = False
        self.reason = None

    def close(self):
        self.stage = None
        self.sim = None

    def mount(self, stage, sim=None, world_root: str = "/World"):
        self.stage = stage
        self.sim = sim
        self.world_root = world_root.rstrip("/")
        agents_root = f"{self.world_root}/Agents"
        if not stage.GetPrimAtPath(agents_root):
            UsdGeom.Xform.Define(stage, agents_root)

        self.prim_path = f"{agents_root}/{self.agent_id}"
        root = UsdGeom.Xform.Define(stage, self.prim_path)
        body_api = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        body_api.CreateRigidBodyEnabledAttr(True)
        body_api.CreateKinematicEnabledAttr(True)

        # Chassis collider + visual
        chassis = UsdGeom.Cube.Define(stage, f"{self.prim_path}/Chassis")
        chassis.CreateSizeAttr(1.0)
        chassis.AddScaleOp().Set(Gf.Vec3f(*self.chassis_size_m))
        UsdPhysics.CollisionAPI.Apply(chassis.GetPrim())

        # Left and right wheels
        for side, sign in (("LeftWheel", 1.0), ("RightWheel", -1.0)):
            wheel = UsdGeom.Cylinder.Define(stage, f"{self.prim_path}/{side}")
            wheel.CreateAxisAttr("Y")
            wheel.CreateRadiusAttr(self.wheel_radius_m)
            wheel.CreateHeightAttr(0.06)
            wheel.AddTranslateOp().Set(
                Gf.Vec3d(0.0, sign * self.track_width_m * 0.5, -self.chassis_size_m[2] * 0.5)
            )
            wheel.AddRotateYOp().Set(0.0)
            UsdPhysics.CollisionAPI.Apply(wheel.GetPrim())

        # Front onboard camera
        self.camera_path = f"{self.prim_path}/front_rgbd"
        cam = UsdGeom.Camera.Define(stage, self.camera_path)
        cam.CreateFocalLengthAttr(18.0)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.10, 25.0))
        cam.AddTranslateOp().Set(Gf.Vec3d(self.chassis_size_m[0] * 0.48, 0.0, self.chassis_size_m[2] * 0.65))
        # Rotate camera from default (-Z fwd, +Y up) to body (+X fwd, +Z up)
        cam.AddRotateXYZOp().Set(Gf.Vec3f(90.0, 0.0, -90.0))

        self._sync_usd()
        return self

    def _sync_usd(self) -> None:
        if self.stage is None or self.prim_path is None:
            return
        prim = self.stage.GetPrimAtPath(self.prim_path)
        if not prim:
            return
        rot = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), math.degrees(self.yaw_rad))
        mat = Gf.Matrix4d(1.0)
        mat.SetRotateOnly(rot)
        mat.SetTranslateOnly(Gf.Vec3d(*self.pos))
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(mat)
        for name, angle in zip(("LeftWheel", "RightWheel"), self.wheel_angles):
            wp = self.stage.GetPrimAtPath(f"{self.prim_path}/{name}")
            if wp:
                attr = wp.GetAttribute("xformOp:rotateY")
                if attr:
                    attr.Set(math.degrees(angle))

    def reset(
        self, spawn_xyz: tuple[float, float, float] | None = None, yaw_rad: float = 0.0
    ) -> EmbodimentTelemetry:
        base = self.spawn if spawn_xyz is None else tuple(float(v) for v in spawn_xyz)
        self.pos = [base[0], base[1], base[2] + self.base_z_offset]
        self.yaw_rad = float(yaw_rad)
        self.wheel_angles = [0.0, 0.0]
        self.wheel_omegas = [0.0, 0.0]
        self.lin_vel_b = (0.0, 0.0, 0.0)
        self.ang_vel_b = (0.0, 0.0, 0.0)
        self.applied_command = (0.0, 0.0, 0.0)
        self.tick = 0
        self.done = False
        self.reason = None
        self._sync_usd()
        return self.telemetry()

    def step(
        self, cmd: HighLevelCommand | None = None, num_policy_steps: int = 1
    ) -> EmbodimentTelemetry:
        dt = 1.0 / self.control_hz
        for _ in range(max(1, int(num_policy_steps))):
            if cmd is None or cmd.mode == "stop":
                vx = wz = 0.0
            else:
                vx = max(-self.max_vx_mps, min(self.max_vx_mps, float(cmd.vx)))
                wz = max(-self.max_wz_rps, min(self.max_wz_rps, float(cmd.wz)))
            self.applied_command = (vx, 0.0, wz)
            omega_l = (vx - wz * self.track_width_m * 0.5) / self.wheel_radius_m
            omega_r = (vx + wz * self.track_width_m * 0.5) / self.wheel_radius_m
            self.wheel_omegas = [omega_l, omega_r]
            self.wheel_angles[0] += omega_l * dt
            self.wheel_angles[1] += omega_r * dt

            mid_yaw = self.yaw_rad + 0.5 * wz * dt
            self.pos[0] += vx * math.cos(mid_yaw) * dt
            self.pos[1] += vx * math.sin(mid_yaw) * dt
            self.yaw_rad += wz * dt
            self.lin_vel_b = (vx, 0.0, 0.0)
            self.ang_vel_b = (0.0, 0.0, wz)
            self.tick += 1
        self._sync_usd()
        return self.telemetry()

    def telemetry(self) -> EmbodimentTelemetry:
        return EmbodimentTelemetry(
            sim_time_s=self.tick / self.control_hz,
            root_pos_w=(self.pos[0], self.pos[1], self.pos[2]),
            root_quat_wxyz=_yaw_to_quat_wxyz(self.yaw_rad),
            root_lin_vel_b=self.lin_vel_b,
            root_ang_vel_b=self.ang_vel_b,
            sensors={
                "camera_path": self.camera_path,
                "wheel_angles_rad": list(self.wheel_angles),
                "wheel_omegas_rps": list(self.wheel_omegas),
            },
        )

    def stream_metadata(self) -> dict[str, Any]:
        return {
            "embodiment": self.name,
            "agent_id": self.agent_id,
            "control_hz": float(self.control_hz),
            "owns_stage": False,
            "obs_dim": 7,
            "action_dim": 2,
            "dof_count": 2,
            "wheel_radius_m": self.wheel_radius_m,
            "track_width_m": self.track_width_m,
            "camera_path": self.camera_path,
            "sensors": list(self.sensors),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "tick": int(self.tick),
            "pos": list(self.pos),
            "yaw_rad": float(self.yaw_rad),
            "wheel_angles": list(self.wheel_angles),
            "wheel_omegas": list(self.wheel_omegas),
            "lin_vel_b": list(self.lin_vel_b),
            "ang_vel_b": list(self.ang_vel_b),
            "done": bool(self.done),
            "reason": self.reason,
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.tick = int(state["tick"])
        self.pos = [float(v) for v in state["pos"]]
        self.yaw_rad = float(state["yaw_rad"])
        self.wheel_angles = [float(v) for v in state.get("wheel_angles", (0.0, 0.0))]
        self.wheel_omegas = [float(v) for v in state.get("wheel_omegas", (0.0, 0.0))]
        self.lin_vel_b = tuple(float(v) for v in state.get("lin_vel_b", (0.0, 0.0, 0.0)))
        self.ang_vel_b = tuple(float(v) for v in state.get("ang_vel_b", (0.0, 0.0, 0.0)))
        self.done = bool(state.get("done", False))
        self.reason = state.get("reason")
        self._sync_usd()
