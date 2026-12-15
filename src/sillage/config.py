"""Unified runtime & asset path resolution for Sillage (zero hardcoded server paths)."""

from __future__ import annotations

import os
from pathlib import Path


def default_cache_dir() -> Path:
    """Return the root cache directory (`SILLAGE_CACHE_DIR` or `~/.cache/sillage`)."""
    raw = os.environ.get("SILLAGE_CACHE_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "sillage"


def default_assets_dir() -> Path:
    """Return the root external assets directory (`SILLAGE_ASSETS_DIR` / `DATA_INFRA_ROOT` / `~/.cache/sillage/assets`)."""
    for env_key in ("SILLAGE_ASSETS_DIR", "DATA_INFRA_ROOT"):
        val = os.environ.get(env_key)
        if val:
            return Path(val).expanduser()
    return default_cache_dir() / "assets"


def default_output_dir() -> Path:
    """Return the default output directory (`SILLAGE_OUTPUT_DIR` or `./outputs`)."""
    raw = os.environ.get("SILLAGE_OUTPUT_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path.cwd() / "outputs"


def grscenes_dir() -> Path | None:
    """Resolve optional GRScenes root directory if configured and present on disk."""
    for env_key in ("SILLAGE_GRSCENES_DIR", "GRSCENES_PATH"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val).expanduser()
            if p.is_dir():
                return p
    cand = default_assets_dir() / "assets" / "grscenes_100"
    if cand.is_dir():
        return cand
    cand2 = default_assets_dir() / "grscenes_100"
    return cand2 if cand2.is_dir() else None


def isaac_assets_dir() -> Path | None:
    """Resolve optional local NVIDIA Isaac Sim assets directory if configured and present."""
    for env_key in ("SILLAGE_ISAAC_ASSETS", "ISAAC_LOCAL_ASSETS"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val).expanduser()
            if p.is_dir():
                return p
    for cand in (
        default_assets_dir() / "assets" / "isaac_5.1.0" / "Assets" / "Isaac" / "5.1",
        default_assets_dir() / "isaac_5.1.0" / "Assets" / "Isaac" / "5.1",
    ):
        if cand.is_dir():
            return cand
    return None
