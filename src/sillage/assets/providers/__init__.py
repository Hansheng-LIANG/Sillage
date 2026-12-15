"""Pluggable asset providers (local USD, drop-in meshes, Hunyuan3D 2.0, procedural)."""

from .base import AssetProvider, RawAssetBundle, RawAssetRequest
from .hunyuan3d import Hunyuan3DProvider
from .local_dropin import DropInMeshProvider

__all__ = [
    "AssetProvider",
    "DropInMeshProvider",
    "Hunyuan3DProvider",
    "RawAssetBundle",
    "RawAssetRequest",
]
