"""M11 Multi-Disaster Operator Package & Continuous-Severity Composite Disaster Planner.

Registers all M11 disaster operators:
  - `earthquake_irregular` (jagged polygonal fracture rims, exposed rebar, hanging panels/cables, recon voids)
  - `fire_smoke`           (door/breach/shaft-gated smoke diffusion, char/soot decals, warm fire glow)
  - `power_outage`         (circuit-isolated ceiling outage, emergency lights, coupled elevator stall)
  - `flood_water`          (elevation/threshold quasi-static water solver, specular water, drag/friction, buoyancy)

Also provides `plan_composite_disaster(l2_spec, preset_or_ops, severity=0.0..1.0, ...)` for
arbitrary multi-disaster stacking and continuous locomotion curriculum generation.
"""

from __future__ import annotations

from typing import Any

from sillage.specs.world_spec import WorldSpec

from .earthquake import (
    build_irregular_breach_rim,
    extract_locomotion_recon_voids,
    op_earthquake_irregular,
    verify_recon_voids_on_usd,
)
from .fire_smoke import (
    apply_fire_sensor_degradation,
    circuit_for_room,
    compute_room_smoke_propagation,
    op_fire_smoke,
    op_power_outage,
    partition_building_circuits,
)
from .flood_water import (
    op_flood_water,
    solve_flood_water_depths,
)

DISASTER_PRESETS: dict[str, list[str]] = {
    "normal": [],
    "earthquake": ["earthquake_irregular"],
    "fire_outage": ["fire_smoke", "power_outage"],
    "flood": ["flood_water"],
    "composite_quake_fire": ["earthquake_irregular", "fire_smoke", "power_outage"],
    "composite_quake_flood": ["earthquake_irregular", "flood_water"],
}


def _default_target_room(spec: WorldSpec, *, prefer_upper: bool = False) -> str:
    non_core = [
        r
        for r in spec.structure.rooms
        if r.room_type not in ("corridor", "stairwell")
        and r.attributes.get("role") not in ("concourse", "atrium_well")
    ]
    if not non_core:
        return spec.structure.rooms[0].room_id
    if prefer_upper:
        upper = [r for r in non_core if r.floor_index >= 1]
        if upper:
            return upper[0].room_id
    f0 = [r for r in non_core if r.floor_index == 0]
    return f0[0].room_id if f0 else non_core[0].room_id


def plan_composite_disaster(
    l2_spec: WorldSpec,
    preset_or_ops: str | list[str],
    *,
    severity: float = 0.65,
    target_room_id: str | None = None,
    seed: int = 42,
    branch_suffix: str | None = None,
    extra_params: dict[str, dict[str, Any]] | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Apply zero, one, or multiple stacked disasters to an L2 snapshot with continuous `severity ∈ [0, 1]`.

    - `severity == 0.0` or `preset_or_ops == "normal"` returns an untouched copy (clean control branch).
    - Otherwise scales intensity, debris density, smoke concentration, flood volume, and outage severity
      monotonically with `severity` for continuous locomotion/VLA curriculum generation.
    """
    from sillage.worldgen.damage.causal_planner import (
        DisasterEventSpec,
        plan_causal_disaster,
    )

    sev = max(0.0, min(1.0, float(severity)))
    if isinstance(preset_or_ops, str):
        if preset_or_ops in DISASTER_PRESETS:
            ops = list(DISASTER_PRESETS[preset_or_ops])
            suffix = branch_suffix or f"{preset_or_ops}_s{int(round(sev * 100))}"
        else:
            ops = [preset_or_ops]
            suffix = branch_suffix or f"{preset_or_ops}_s{int(round(sev * 100))}"
    else:
        ops = list(preset_or_ops)
        suffix = branch_suffix or ("_".join(ops[:2]) + f"_s{int(round(sev * 100))}")

    if not ops or sev <= 1e-4:
        out = l2_spec.model_copy(deep=True)
        out.meta.world_id = f"{l2_spec.meta.world_id}_{suffix}"
        out.meta.tags.extend([f"derived_from:{l2_spec.meta.world_id}", f"branch:{suffix}", "severity:0.0"])
        return out, {
            "source_world_id": l2_spec.meta.world_id,
            "target_world_id": out.meta.world_id,
            "preset_or_ops": ops,
            "severity": 0.0,
            "events": [],
            "baked_body_ids": [],
            "structural_changes": [],
            "secondary_hazards": [],
            "metastable_drops": [],
            "provenance": {},
            "custom_fields": {},
        }

    eff_intensity = round(max(0.12, min(1.0, sev)), 3)
    params_by_op = extra_params or {}
    events: list[DisasterEventSpec] = []

    for idx, kind in enumerate(ops):
        # For earthquake on multi-floor buildings when no explicit room is given, pick an F0 room (or upper for slab breach)
        rid = target_room_id or _default_target_room(
            l2_spec,
            prefer_upper=(kind == "floor_slab_breach"),
        )
        ev_params = dict(params_by_op.get(kind, {}))
        events.append(
            DisasterEventSpec(
                event_id=f"ev_{idx}_{kind}",
                kind=kind,
                target_room_id=rid,
                intensity=eff_intensity,
                radius_m=round(3.2 + 4.0 * eff_intensity, 2),
                include_secondary_drop=(kind == "earthquake_irregular" and eff_intensity >= 0.55),
                seed=int(seed) + idx * 101,
                params=ev_params,
            )
        )

    out, plan = plan_causal_disaster(l2_spec, events, branch_suffix=suffix)
    out.meta.tags.append(f"severity:{sev:.2f}")
    plan["preset_or_ops"] = ops
    plan["severity"] = sev
    return out, plan


__all__ = [
    "DISASTER_PRESETS",
    "apply_fire_sensor_degradation",
    "build_irregular_breach_rim",
    "circuit_for_room",
    "compute_room_smoke_propagation",
    "extract_locomotion_recon_voids",
    "op_earthquake_irregular",
    "op_fire_smoke",
    "op_flood_water",
    "op_power_outage",
    "partition_building_circuits",
    "plan_composite_disaster",
    "solve_flood_water_depths",
    "verify_recon_voids_on_usd",
]
