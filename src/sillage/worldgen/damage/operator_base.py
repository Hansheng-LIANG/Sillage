"""Composable DisasterOperator context and plugin registry (M9 foundation for M11 multi-disaster)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from sillage.specs.world_spec import PropSpec, RoomSpec, WorldSpec


@dataclass
class DisasterContext:
    """Shared mutable planning state passed to every DisasterOperator."""

    intact_spec: WorldSpec
    out: WorldSpec
    rooms_by_id: dict[str, RoomSpec]
    props_by_id: dict[str, PropSpec]
    support_children: dict[str, list[str]]
    open_adj: dict[str, list[tuple[str, Any]]]
    existing_ids: set[str]
    baked_body_ids: set[str] = field(default_factory=set)
    structural_changes: list[dict[str, Any]] = field(default_factory=list)
    secondary_hazards: list[dict[str, Any]] = field(default_factory=list)
    metastable_drops: list[dict[str, Any]] = field(default_factory=list)
    provenance_ledger: dict[str, dict[str, Any]] = field(default_factory=dict)
    custom_fields: dict[str, Any] = field(default_factory=dict)

    def unique_id(self, base: str) -> str:
        cand = base
        idx = 1
        while cand in self.existing_ids:
            cand = f"{base}_{idx}"
            idx += 1
        self.existing_ids.add(cand)
        return cand


DisasterOperatorFn = Callable[[DisasterContext, Any, RoomSpec, Any, tuple[float, float, float], tuple[float, float]], None]

_OPERATOR_REGISTRY: dict[str, DisasterOperatorFn] = {}


def register_disaster_operator(kind: str, fn: DisasterOperatorFn) -> DisasterOperatorFn:
    """Register a custom or built-in disaster operator by event `kind` name."""
    _OPERATOR_REGISTRY[str(kind)] = fn
    return fn


def get_disaster_operator(kind: str) -> DisasterOperatorFn | None:
    return _OPERATOR_REGISTRY.get(str(kind))


def list_disaster_operators() -> list[str]:
    return sorted(_OPERATOR_REGISTRY.keys())
