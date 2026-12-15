"""Robot-free 6-DoF virtual camera probe mounted directly into a WorldEnv stage.

Designed for vision-only navigation, active EQA, world-model data collection,
and rapid scene inspection without requiring any locomotion checkpoint.
"""

from __future__ import annotations

import math
from typing import Any

from pxr import Gf, UsdGeom

from .base import CameraPoseCommand, EmbodimentAdapter, EmbodimentTelemetry, HighLevelCommand


def _yaw_pitch_to_quat_wxyz(yaw: float, pitch: float = 0.0) -> tuple[float, float, float, float]:
    """Convert Z-up world yaw (about +Z) and pitch (about +Y, positive = look down) to wxyz."""
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    return (cy * cp, -sy * sp, cy * sp, sy * cp)


def _camera_matrix_from_pose(
    pos_xyz: tuple[float, float, float], yaw_rad: float, pitch_rad: float
) -> Gf.Matrix4d:
    """Build USD camera local-to-world matrix (+X right, +Y up, -Z forward in Z-up world)."""
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    # Forward direction in world frame (+X at yaw=0, pitched down for positive pitch)
    fwd = Gf.Vec3d(cy * cp, sy * cp, -sp).GetNormalized()
    world_up = Gf.Vec3d(0.0, 0.0, 1.0)
    right = Gf.Cross(fwd, world_up)
    if right.GetLength() < 1e-6:
        right = Gf.Vec3d(-sy, cy, 0.0)
    right = right.GetNormalized()
    up = Gf.Cross(right, fwd).GetNormalized()
    back = -fwd
    # USD Gf.Matrix4d is row-vector convention: rows 0..2 are basis X, Y, Z; row 3 is translation.
    return Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        back[0], back[1], back[2], 0.0,
        pos_xyz[0], pos_xyz[1], pos_xyz[2], 1.0,
    )


class FreeCameraAgent(EmbodimentAdapter):
    """6-DoF camera agent owned by WorldEnv (`owns_stage = False`)."""

    name = "free_camera"
    owns_stage = False

    def __init__(
        self,
        spawn: tuple[float, float, float] = (0.0, 0.0, 0.0),
        seed: int = 42,
        sensors: list[str] | tuple[str, ...] = ("rgb", "depth"),
        control_hz: float = 30.0,
        eye_height_m: float = 1.50,
        focal_length_mm: float = 18.0,
        horizontal_aperture_mm: float = 20.955,
        clipping_range: tuple[float, float] = (0.08, 30.0),
        agent_id: str | None = None,
    ):
        self.spawn = tuple(float(v) for v in spawn)
        self.seed = int(seed)
        self.sensors = list(sensors)
        self.control_hz = float(control_hz)
        self.eye_height_m = float(eye_height_m)
        self.focal_length_mm = float(focal_length_mm)
        self.horizontal_aperture_mm = float(horizontal_aperture_mm)
        self.clipping_range = (float(clipping_range[0]), float(clipping_range[1]))
        if agent_id:
            self.agent_id = agent_id

        self.stage = None
        self.sim = None
        self.world_root = "/World"
        self.prim_path: str | None = None
        self.camera_path: str | None = None

        self.pos = [self.spawn[0], self.spawn[1], self.spawn[2] + self.eye_height_m]
        self.yaw_rad = 0.0
        self.pitch_rad = 0.0
        self.lin_vel_b = (0.0, 0.0, 0.0)
        self.ang_vel_b = (0.0, 0.0, 0.0)
        self.tick = 0
        self.done = False
        self.reason = None
        self.last_command: dict[str, Any] = {}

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
        UsdGeom.Xform.Define(stage, self.prim_path)
        self.camera_path = f"{self.prim_path}/Camera"
        cam = UsdGeom.Camera.Define(stage, self.camera_path)
        cam.CreateFocalLengthAttr(self.focal_length_mm)
        cam.CreateHorizontalApertureAttr(self.horizontal_aperture_mm)
        cam.CreateClippingRangeAttr(Gf.Vec2f(*self.clipping_range))
        self._sync_usd()
        return self

    def _sync_usd(self) -> None:
        if self.stage is None or self.camera_path is None:
            return
        prim = self.stage.GetPrimAtPath(self.camera_path)
        if not prim:
            return
        mat = _camera_matrix_from_pose(tuple(self.pos), self.yaw_rad, self.pitch_rad)
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(mat)

    def reset(
        self, spawn_xyz: tuple[float, float, float] | None = None, yaw_rad: float = 0.0
    ) -> EmbodimentTelemetry:
        base = self.spawn if spawn_xyz is None else tuple(float(v) for v in spawn_xyz)
        self.pos = [base[0], base[1], base[2] + self.eye_height_m]
        self.yaw_rad = float(yaw_rad)
        self.pitch_rad = 0.0
        self.lin_vel_b = (0.0, 0.0, 0.0)
        self.ang_vel_b = (0.0, 0.0, 0.0)
        self.tick = 0
        self.done = False
        self.reason = None
        self.last_command = {}
        self._sync_usd()
        return self.telemetry()

    def step(
        self,
        cmd: HighLevelCommand | CameraPoseCommand | None = None,
        num_policy_steps: int = 1,
    ) -> EmbodimentTelemetry:
        dt = 1.0 / self.control_hz
        for _ in range(max(1, int(num_policy_steps))):
            if cmd is None:
                self.lin_vel_b = (0.0, 0.0, 0.0)
                self.ang_vel_b = (0.0, 0.0, 0.0)
            elif isinstance(cmd, CameraPoseCommand):
                if cmd.mode == "pose":
                    if cmd.pos_xyz is not None:
                        self.pos = [float(v) for v in cmd.pos_xyz]
                    if cmd.lookat_xyz is not None:
                        dx = cmd.lookat_xyz[0] - self.pos[0]
                        dy = cmd.lookat_xyz[1] - self.pos[1]
                        dz = cmd.lookat_xyz[2] - self.pos[2]
                        horiz = math.hypot(dx, dy)
                        if horiz > 1e-6:
                            self.yaw_rad = math.atan2(dy, dx)
                        self.pitch_rad = -math.atan2(dz, max(horiz, 1e-6))
                    else:
                        if cmd.yaw_rad is not None:
                            self.yaw_rad = float(cmd.yaw_rad)
                        self.pitch_rad = float(cmd.pitch_rad)
                    self.lin_vel_b = (0.0, 0.0, 0.0)
                    self.ang_vel_b = (0.0, 0.0, 0.0)
                elif cmd.mode == "velocity":
                    self.yaw_rad += float(cmd.wz) * dt
                    self.pitch_rad = max(-1.35, min(1.35, float(cmd.pitch_rad)))
                    cy, sy = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
                    self.pos[0] += (cmd.vx * cy - cmd.vy * sy) * dt
                    self.pos[1] += (cmd.vx * sy + cmd.vy * cy) * dt
                    self.pos[2] += float(cmd.vz) * dt
                    self.lin_vel_b = (float(cmd.vx), float(cmd.vy), float(cmd.vz))
                    self.ang_vel_b = (0.0, 0.0, float(cmd.wz))
                else:
                    self.lin_vel_b = (0.0, 0.0, 0.0)
                    self.ang_vel_b = (0.0, 0.0, 0.0)
                self.last_command = dict(
                    mode=cmd.mode,
                    vx=float(cmd.vx),
                    vy=float(cmd.vy),
                    vz=float(cmd.vz),
                    wz=float(cmd.wz),
                )
            else:
                if cmd.mode == "stop":
                    vx = vy = wz = 0.0
                else:
                    vx, vy, wz = float(cmd.vx), float(cmd.vy), float(cmd.wz)
                self.yaw_rad += wz * dt
                cy, sy = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
                self.pos[0] += (vx * cy - vy * sy) * dt
                self.pos[1] += (vx * sy + vy * cy) * dt
                self.lin_vel_b = (vx, vy, 0.0)
                self.ang_vel_b = (0.0, 0.0, wz)
                self.last_command = dict(mode=cmd.mode, vx=vx, vy=vy, wz=wz)
            self.tick += 1
        self._sync_usd()
        return self.telemetry()

    def telemetry(self) -> EmbodimentTelemetry:
        return EmbodimentTelemetry(
            sim_time_s=self.tick / self.control_hz,
            root_pos_w=(self.pos[0], self.pos[1], self.pos[2]),
            root_quat_wxyz=_yaw_pitch_to_quat_wxyz(self.yaw_rad, self.pitch_rad),
            root_lin_vel_b=self.lin_vel_b,
            root_ang_vel_b=self.ang_vel_b,
            sensors={"camera_path": self.camera_path, "pitch_rad": self.pitch_rad},
        )

    def stream_metadata(self) -> dict[str, Any]:
        return {
            "embodiment": self.name,
            "agent_id": self.agent_id,
            "control_hz": float(self.control_hz),
            "owns_stage": False,
            "eye_height_m": self.eye_height_m,
            "camera_path": self.camera_path,
            "sensors": list(self.sensors),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "tick": int(self.tick),
            "pos": list(self.pos),
            "yaw_rad": float(self.yaw_rad),
            "pitch_rad": float(self.pitch_rad),
            "lin_vel_b": list(self.lin_vel_b),
            "ang_vel_b": list(self.ang_vel_b),
            "done": bool(self.done),
            "reason": self.reason,
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.tick = int(state["tick"])
        self.pos = [float(v) for v in state["pos"]]
        self.yaw_rad = float(state["yaw_rad"])
        self.pitch_rad = float(state.get("pitch_rad", 0.0))
        self.lin_vel_b = tuple(float(v) for v in state.get("lin_vel_b", (0.0, 0.0, 0.0)))
        self.ang_vel_b = tuple(float(v) for v in state.get("ang_vel_b", (0.0, 0.0, 0.0)))
        self.done = bool(state.get("done", False))
        self.reason = state.get("reason")
        self._sync_usd()
