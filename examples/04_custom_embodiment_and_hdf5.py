"""Example 04: Embodiment-agnostic custom robot adapter (`EmbodimentAdapter`) and HDF5 stream recording."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sillage.recorder.replay import validate
from sillage.recorder.stream_writer import Streams
from sillage.runtime.embodiments.base import (
    EmbodimentAdapter,
    EmbodimentTelemetry,
    HighLevelCommand,
)


class CustomQuadrupedAdapter(EmbodimentAdapter):
    """Minimal example showing how any custom robot embodiment plugs into Sillage's WorldEnv."""

    name = "custom_quadruped"
    control_hz = 20.0
    owns_stage = False

    def __init__(self) -> None:
        self._pos = np.array([2.0, 6.5, 0.42], dtype=np.float32)
        self._t = 0.0

    def reset(
        self, spawn_xyz: tuple[float, float, float] | None = None, yaw_rad: float = 0.0
    ) -> EmbodimentTelemetry:
        if spawn_xyz is not None:
            self._pos = np.array(spawn_xyz, dtype=np.float32)
        self._t = 0.0
        return self.telemetry()

    def step(
        self, cmd: HighLevelCommand | None, num_policy_steps: int = 1
    ) -> EmbodimentTelemetry:
        dt = float(num_policy_steps) / self.control_hz
        vx = float(cmd.vx) if cmd is not None else 0.0
        vy = float(cmd.vy) if cmd is not None else 0.0
        self._pos[0] += vx * dt
        self._pos[1] += vy * dt
        self._t += dt
        return self.telemetry()

    def telemetry(self) -> EmbodimentTelemetry:
        return EmbodimentTelemetry(
            sim_time_s=round(self._t, 4),
            root_pos_w=(float(self._pos[0]), float(self._pos[1]), float(self._pos[2])),
            root_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            root_lin_vel_b=(0.0, 0.0, 0.0),
            root_ang_vel_b=(0.0, 0.0, 0.0),
        )


def main(out_dir: Path = Path("outputs/example_04_episode")) -> None:
    if (out_dir / "streams.h5").is_file():
        (out_dir / "streams.h5").unlink()
    agent = CustomQuadrupedAdapter()
    agent.reset(spawn_xyz=(2.0, 6.5, 0.42), yaw_rad=0.0)

    streams = Streams(
        out_dir,
        {
            "world": "custom_embodiment_demo",
            "control_hz": agent.control_hz,
            "policy_dt": 1.0 / agent.control_hz,
            **agent.stream_metadata(),
        },
    )
    for tick in range(1, 21):
        cmd = HighLevelCommand(vx=0.6, vy=0.0, wz=0.0)
        tel = agent.step(cmd, num_policy_steps=1)
        streams.append(
            f"agents/{agent.agent_id}",
            tick,
            pose=np.asarray([*tel.root_pos_w, *tel.root_quat_wxyz], dtype=np.float32),
            command=np.asarray([cmd.vx, cmd.vy, cmd.wz], dtype=np.float32),
        )
    streams.close(complete=True)

    summary = validate(out_dir / "streams.h5")
    print(f"[04] Recorded & validated HDF5 episode for {agent.name}: {summary} -> {out_dir / 'streams.h5'}")


if __name__ == "__main__":
    main()
