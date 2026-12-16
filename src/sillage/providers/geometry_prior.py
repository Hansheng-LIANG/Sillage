"""Optional sparse geometry prior plugin hook (e.g., VGGT / Depth-Anything) for multi-photo reconstruction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GeometryPriorResult:
    """Coarse metric room extents & 3D object anchors estimated from overlapping indoor photos."""

    estimated_room_size_xyz: tuple[float, float, float] | None = None
    object_anchors_xyz: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    camera_poses: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    provider_name: str = "null"


class GeometryPriorProvider(ABC):
    """Optional plugin estimating coarse room dimensions & 3D anchors from overlapping views."""

    name: str = "geometry_prior"

    @abstractmethod
    def estimate(self, image_paths: list[Path]) -> GeometryPriorResult:
        ...


class NullGeometryPriorProvider(GeometryPriorProvider):
    """Default no-op prior when only uncalibrated sparse photos + VLM reasoning are used."""

    name = "null"

    def estimate(self, image_paths: list[Path]) -> GeometryPriorResult:
        return GeometryPriorResult(confidence=0.0, provider_name=self.name)
