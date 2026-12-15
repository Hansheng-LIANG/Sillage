"""Base embodiment / world-agent contract for plugging robots or virtual probes into worlds."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class HighLevelCommand:
    """Embodiment-agnostic base motion command emitted at 5–50 Hz."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    mode: Literal["walk", "stop", "crouch"] = "walk"


@dataclass(frozen=True)
class CameraPoseCommand:
    """6-DoF motion or teleport command for a robot-free virtual camera probe."""

    pos_xyz: tuple[float, float, float] | None = None
    yaw_rad: float | None = None
    pitch_rad: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    wz: float = 0.0
    lookat_xyz: tuple[float, float, float] | None = None
    mode: Literal["velocity", "pose", "stop"] = "velocity"


@dataclass
class EmbodimentTelemetry:
    """Standardized agent state and sensor readout."""

    sim_time_s: float
    root_pos_w: tuple[float, float, float]
    root_quat_wxyz: tuple[float, float, float, float]
    root_lin_vel_b: tuple[float, float, float]
    root_ang_vel_b: tuple[float, float, float]
    foot_contact_forces_n: list[float] = field(default_factory=list)
    sensors: dict[str, Any] = field(default_factory=dict)


class EmbodimentAdapter(ABC):
    """Wraps a mounted robot, base, or virtual probe inside a WorldEnv.

    Standard agents set `owns_stage = False` and implement `mount(stage, sim, world_root)`
    so WorldEnv remains the single owner of the USD stage and simulation clock.
    Legacy Isaac Lab RL wrappers (e.g. Lynx S10) may set `owns_stage = True` and
    implement `load(directory)` until migrated to pure stage mounting.
    """

    name: str
    control_hz: float = 50.0
    owns_stage: bool = False
    checkpoint: Any = None
    robot: Any = None
    device: Any = "cpu"
    done: bool = False
    reason: str | None = None

    @property
    def agent_id(self) -> str:
        return getattr(self, "_agent_id", self.name)

    @agent_id.setter
    def agent_id(self, value: str) -> None:
        self._agent_id = value

    def mount(self, stage, sim=None, world_root: str = "/World"):
        """Attach this agent into an already-loaded WorldEnv stage."""
        raise NotImplementedError(f"{self.name} does not implement mount()")

    def load(self, directory):
        raise NotImplementedError(f"{self.name} does not own a stage; use WorldEnv.mount_agent()")

    def close(self):
        return None

    def snapshot(self):
        raise NotImplementedError

    def restore(self, state):
        raise NotImplementedError

    def deserialize_snapshot(self, raw):
        return raw

    def stream_metadata(self) -> dict[str, Any]:
        return {
            "embodiment": self.name,
            "agent_id": self.agent_id,
            "control_hz": float(self.control_hz),
            "owns_stage": bool(self.owns_stage),
        }

    def telemetry(self) -> EmbodimentTelemetry:
        raise NotImplementedError

    @abstractmethod
    def reset(
        self, spawn_xyz: tuple[float, float, float] | None = None, yaw_rad: float = 0.0
    ) -> EmbodimentTelemetry:
        """Reset agent pose and internal state."""

    @abstractmethod
    def step(
        self, cmd: HighLevelCommand | CameraPoseCommand | None, num_policy_steps: int = 1
    ) -> EmbodimentTelemetry:
        """Advance agent state for `num_policy_steps` control steps under `cmd`."""
