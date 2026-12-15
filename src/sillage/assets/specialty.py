"""Specialty asset gap resolver: 3-tier lookup (Audited Registry -> Hunyuan3D 2.0 Ingest -> Procedural Fallback).

Generates missing domain-specific objects once via the local Hunyuan3D 2.0 server,
normalizes & builds PhysX compound colliders via `ingest.py`, registers them in
`AssetRegistry`, and reuses them across the entire modular world matrix with zero
generation overhead at world-compile time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .profiles import resolve_asset_profile
from .registry import AssetEntry, AssetRegistry


@dataclass(frozen=True)
class SpecialtyAssetSpec:
    """Declarative specification for one domain-specific asset."""

    asset_id: str
    category: str
    theme: str
    prompt: str
    target_size_xyz: tuple[float, float, float]
    reference_image: str | None = None
    material_hint: str = "frost"
    mass_kg: float | None = None
    physics_mode: str = "static"
    procedural_fallback: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SpecialtyAssetSpec":
        sz = raw["target_size_xyz"]
        return cls(
            asset_id=str(raw["asset_id"]),
            category=str(raw["category"]),
            theme=str(raw["theme"]),
            prompt=str(raw["prompt"]),
            target_size_xyz=(float(sz[0]), float(sz[1]), float(sz[2])),
            reference_image=raw.get("reference_image"),
            material_hint=str(raw.get("material_hint", "frost")),
            mass_kg=float(raw["mass_kg"]) if raw.get("mass_kg") is not None else None,
            physics_mode=str(raw.get("physics_mode", "static")),
            procedural_fallback=dict(raw.get("procedural_fallback", {})),
        )


def load_specialty_catalog(path: str | Path) -> list[SpecialtyAssetSpec]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [SpecialtyAssetSpec.from_dict(item) for item in data.get("assets", [])]


@dataclass
class ResolvedSpecialtyAsset:
    """Resolution outcome for a requested specialty asset."""

    spec: SpecialtyAssetSpec
    tier: str  # "registry" | "hunyuan3d" | "procedural_fallback"
    asset_id: str | None
    usd_path: str | None
    profile: dict[str, Any]
    notes: str = ""


_SPECIALTY_COLORS: dict[str, tuple[float, float, float]] = {
    "wheelchair": (0.18, 0.28, 0.44),
    "crash_cart": (0.76, 0.16, 0.16),
    "medical_monitor": (0.86, 0.89, 0.92),
    "iv_stand": (0.76, 0.78, 0.80),
    "pallet_jack": (0.88, 0.68, 0.12),
    "control_cabinet": (0.58, 0.62, 0.66),
    "safety_cone": (0.92, 0.36, 0.08),
    "pallet_stack": (0.62, 0.48, 0.32),
    "checkout_counter": (0.82, 0.76, 0.68),
    "display_fridge": (0.20, 0.24, 0.28),
    "mannequin": (0.88, 0.88, 0.86),
    "vending_machine": (0.24, 0.28, 0.34),
    "luggage_cart": (0.74, 0.58, 0.22),
    "minibar_cabinet": (0.42, 0.28, 0.18),
    "luggage_rack": (0.45, 0.30, 0.18),
    "rubble_pile": (0.48, 0.46, 0.44),
}


class SpecialtyAssetResolver:
    """Three-tier specialty asset resolver that never blocks world compilation."""

    def __init__(
        self,
        registry: AssetRegistry | None = None,
        *,
        hunyuan_provider: Any | None = None,
        output_root: str | Path | None = None,
        registry_path: str | Path | None = None,
    ) -> None:
        self.registry = registry
        self.hunyuan_provider = hunyuan_provider
        self.output_root = Path(output_root) if output_root is not None else None
        self.registry_path = Path(registry_path) if registry_path is not None else None
        self._by_id: dict[str, AssetEntry] = {}
        if registry is not None:
            for e in registry.entries:
                self._by_id[e.asset_id] = e

    def _find_in_registry(self, spec: SpecialtyAssetSpec) -> AssetEntry | None:
        if self.registry is None:
            return None
        gen_id = f"gen3d/{spec.category.lower()}/{spec.asset_id}"
        for cid in (spec.asset_id, gen_id):
            if cid in self._by_id and Path(self._by_id[cid].usd_path).exists():
                return self._by_id[cid]
        # Check whether an ingested gen3d/hunyuan3d asset for this exact category already exists
        for e in self.registry.entries:
            if (
                e.category.lower() == spec.category.lower()
                and e.source in ("gen3d", "hunyuan3d", "generated_m6")
                and Path(e.usd_path).exists()
            ):
                return e
        return None

    def resolve(
        self,
        spec: SpecialtyAssetSpec,
        *,
        allow_generate: bool = False,
        reference_image_dir: Path | None = None,
    ) -> ResolvedSpecialtyAsset:
        prof = resolve_asset_profile(
            spec.category, spec.target_size_xyz, {"material_hint": spec.material_hint}
        ).to_dict()

        # Tier 1: Existing audited or previously ingested registry asset
        hit = self._find_in_registry(spec)
        if hit is not None:
            return ResolvedSpecialtyAsset(
                spec=spec,
                tier="registry",
                asset_id=hit.asset_id,
                usd_path=hit.usd_path,
                profile=prof,
                notes=f"reused {hit.source}:{hit.asset_id}",
            )

        # Tier 2: Generate on-demand via Hunyuan3D 2.0 + normalize/ingest into AssetRegistry
        if allow_generate and self.hunyuan_provider is not None and self.output_root is not None:
            try:
                health = self.hunyuan_provider.health_check()
                if health.get("ok"):
                    from .ingest import ingest_asset
                    from .providers.base import RawAssetRequest

                    img_path: Path | None = None
                    if spec.reference_image:
                        cand = Path(spec.reference_image)
                        if not cand.is_absolute() and reference_image_dir is not None:
                            cand = reference_image_dir / cand
                        if cand.exists():
                            img_path = cand
                    raw_dir = self.output_root / "_raw" / spec.asset_id
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    req = RawAssetRequest(
                        category=spec.category,
                        asset_name=spec.asset_id,
                        prompt=spec.prompt,
                        image_path=img_path,
                        target_size_xyz=spec.target_size_xyz,
                        metadata={
                            "base_color_rgb": list(_SPECIALTY_COLORS.get(spec.category.lower(), (0.70, 0.70, 0.68))),
                            "num_inference_steps": 16,
                            "octree_resolution": 192,
                        },
                    )
                    bundle = self.hunyuan_provider.fetch(req, raw_dir)
                    entry = ingest_asset(
                        bundle,
                        output_dir=self.output_root,
                        registry_path=self.registry_path,
                    )
                    if self.registry is not None:
                        self.registry.entries.append(entry)
                        self._by_id[entry.asset_id] = entry
                    return ResolvedSpecialtyAsset(
                        spec=spec,
                        tier="hunyuan3d",
                        asset_id=entry.asset_id,
                        usd_path=str(entry.usd_path),
                        profile=prof,
                        notes=f"generated+ingested ({entry.extra.get('collider_mode', 'ok')})",
                    )
            except Exception as exc:
                return ResolvedSpecialtyAsset(
                    spec=spec,
                    tier="procedural_fallback",
                    asset_id=None,
                    usd_path=None,
                    profile=prof,
                    notes=f"hunyuan3d fallback: {exc}",
                )

        # Tier 3: Clean deterministic procedural fallback (never blocks world compilation)
        return ResolvedSpecialtyAsset(
            spec=spec,
            tier="procedural_fallback",
            asset_id=None,
            usd_path=None,
            profile=prof,
            notes="offline/procedural fallback",
        )
