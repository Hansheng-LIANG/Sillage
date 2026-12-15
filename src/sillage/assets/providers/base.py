"""Base protocol for pluggable 3D asset sources feeding the physics ingest pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RawAssetRequest:
    """Declarative request for fetching or generating a 3D asset."""

    category: str
    asset_name: str | None = None
    prompt: str | None = None
    image_path: Path | None = None
    target_height_m: float | None = None
    target_size_xyz: tuple[float, float, float] | None = None
    front_axis: str = "+Y"
    seed: int = 42
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RawAssetBundle:
    """Unnormalized 3D geometry artifact returned by a provider prior to physics ingest."""

    source: str
    category: str
    mesh_path: Path
    asset_name: str | None = None
    texture_paths: list[Path] = field(default_factory=list)
    prompt: str | None = None
    target_height_m: float | None = None
    target_size_xyz: tuple[float, float, float] | None = None
    front_axis: str = "+Y"
    up_axis: str | None = None  # "Y" (glTF/OBJ default) or "Z" (USD/CAD); None = infer from extension
    metadata: dict[str, Any] = field(default_factory=dict)


class AssetProvider(ABC):
    """Abstract interface for external or local 3D asset generators/repositories."""

    name: str = "unknown"

    @abstractmethod
    def fetch(self, request: RawAssetRequest, out_dir: Path) -> RawAssetBundle:
        """Obtain or generate a raw 3D mesh into `out_dir`."""
