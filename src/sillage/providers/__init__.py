"""Pluggable external model providers (`LLMProvider`, `Asset3DProvider`, `GeometryPriorProvider`)."""

from .asset3d_base import (
    Asset3DProvider,
    Hunyuan3DAssetProvider,
    PhysicsIngestGateResult,
    ingest_generated_mesh,
)
from .geometry_prior import GeometryPriorProvider, GeometryPriorResult, NullGeometryPriorProvider
from .llm_base import (
    LLMProvider,
    OpenAICompatLLMProvider,
    ProviderRegistry,
    Qwen4Provider,
    default_provider_registry,
)

__all__ = [
    "Asset3DProvider",
    "GeometryPriorProvider",
    "GeometryPriorResult",
    "Hunyuan3DAssetProvider",
    "LLMProvider",
    "NullGeometryPriorProvider",
    "OpenAICompatLLMProvider",
    "PhysicsIngestGateResult",
    "ProviderRegistry",
    "Qwen4Provider",
    "default_provider_registry",
    "ingest_generated_mesh",
]
