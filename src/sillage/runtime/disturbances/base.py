"""Base interface for rule-based disturbance injectors in Isaac Sim / Isaac Lab."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DisturbanceEventLog:
    sim_time_s: float
    rule_id: str
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)


class DisturbanceRule(ABC):
    """Programmable visual, sensor, or physical disturbance applied to a WorldEnv."""

    rule_id: str
    kind: str

    @abstractmethod
    def apply_static_usd(self, stage: Any) -> None:
        """Author static USD overrides into 04_disturbance_env.usda or 05_physics_overrides.usda."""

    @abstractmethod
    def on_step(self, env: Any, sim_time_s: float) -> DisturbanceEventLog | None:
        """Optionally inject dynamic runtime effects (pushes, flicker, dynamic occluders)."""
