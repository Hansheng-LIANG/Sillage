"""M11 Strict Single-Variable Counterfactual Branching Engine (`BranchManager`).

Forks parallel counterfactual timelines copy-on-write from the EXACT same L2 disk snapshot,
sharing deterministic entity-level RNG streams (`worldgen/rng.py`) so unperturbed entities
and exogenous noise stay bit-for-bit identical.

Supports all 5 single-variable interventions:
  1. `door_angle`            — open/close angle & mode of a single opening (gating smoke & flood)
  2. `power_elevator_outage` — trip or keep powered a single local electrical circuit + elevator
  3. `l2_prop_move`          — relocate or insert a blocking prop in a single L2 room
  4. `disaster_kind_severity`— switch disaster kind/preset or continuous severity ∈ [0, 1]
  5. `trigger_time`          — vary disaster trigger timestamp (or L2 timepoint `T0`/`T1`/`T2`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from sillage.assets.registry import AssetRegistry
from sillage.authoring.editor import SpecPatch, WorldEditor
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.damage.operators import (
    extract_locomotion_recon_voids,
    plan_composite_disaster,
)

InterventionKind = Literal[
    "door_angle",
    "power_elevator_outage",
    "l2_prop_move",
    "disaster_kind_severity",
    "trigger_time",
]


class InterventionSpec(BaseModel):
    """Declarative single-variable counterfactual intervention applied at branch fork time."""

    intervention_id: str = "iv_0"
    kind: InterventionKind
    target_id: str | None = None
    room_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class BranchRecord(BaseModel):
    """Metadata ledger for one forked counterfactual world branch."""

    branch_id: str
    parent_l2_world_id: str
    parent_l2_dir: str
    branch_dir: str
    seed: int
    disaster_preset_or_ops: str | list[str] = "normal"
    severity: float = 0.0
    target_room_id: str | None = None
    trigger_time_s: float = 60.0
    interventions: list[dict[str, Any]] = Field(default_factory=list)
    causal_summary: dict[str, Any] = Field(default_factory=dict)


class BranchManager:
    """Copy-on-write counterfactual branch manager rooted at one immutable L2 world snapshot."""

    def __init__(
        self,
        l2_source: str | Path | WorldSpec,
        branches_root: str | Path,
        *,
        registry: AssetRegistry | None = None,
    ) -> None:
        self.branches_root = Path(branches_root)
        self.branches_root.mkdir(parents=True, exist_ok=True)
        self.registry = registry or AssetRegistry([])
        if isinstance(l2_source, WorldSpec):
            self.l2_dir: Path | None = None
            self.base_spec = l2_source.model_copy(deep=True)
        else:
            self.l2_dir = Path(l2_source).resolve()
            sp_path = self.l2_dir / "source_spec.yaml"
            if not sp_path.exists():
                sp_path = self.l2_dir / "world_spec.yaml"
            self.base_spec = WorldSpec.from_yaml(sp_path)
        self.branches: dict[str, BranchRecord] = {}

    def _apply_pre_disaster_interventions(
        self,
        spec: WorldSpec,
        interventions: list[InterventionSpec],
    ) -> tuple[WorldSpec, dict[str, Any]]:
        """Apply single-variable interventions on the forked L2 copy before disaster execution."""
        cur = spec.model_copy(deep=True)
        overrides: dict[str, Any] = {
            "disaster_preset_or_ops": None,
            "severity": None,
            "target_room_id": None,
            "trigger_time_s": 60.0,
            "extra_ops": [],
            "extra_params": {},
            "door_angle_overrides": {},
            "applied_interventions": [],
        }

        for iv in interventions:
            p = iv.params
            if iv.kind == "door_angle":
                oid = str(iv.target_id or p.get("opening_id"))
                angle = float(p.get("initial_angle_deg", p.get("angle_deg", 80.0)))
                mode = str(p.get("door_mode", "open" if angle >= 75.0 else "closed_pushable"))
                cur, _ = WorldEditor.apply_patch(
                    cur,
                    SpecPatch(
                        op="set_door",
                        target_id=oid,
                        params={"initial_angle_deg": angle, "door_mode": mode},
                    ),
                    validate=False,
                )
                overrides["door_angle_overrides"][oid] = angle
                overrides["applied_interventions"].append(
                    {"intervention_id": iv.intervention_id, "kind": iv.kind, "opening_id": oid, "angle_deg": angle, "door_mode": mode}
                )

            elif iv.kind == "l2_prop_move":
                pid = iv.target_id or p.get("prop_id")
                if p.get("insert_new", False):
                    rid = str(iv.room_id or p.get("room_id"))
                    cur, rep = WorldEditor.apply_patch(
                        cur,
                        SpecPatch(
                            op="add_prop",
                            room_id=rid,
                            target_id=pid,
                            params={
                                "category": p.get("category", "cardboard_box"),
                                "size_xyz": p.get("size_xyz", [0.85, 0.65, 0.95]),
                                "x": p["x"] if "x" in p else None,
                                "y": p["y"] if "y" in p else None,
                                "auto_snap": bool(p.get("auto_snap", True)),
                                "physics_mode": p.get("physics_mode", "static"),
                            }
                            if ("x" in p and "y" in p)
                            else {
                                "category": p.get("category", "cardboard_box"),
                                "size_xyz": p.get("size_xyz", [0.85, 0.65, 0.95]),
                                "physics_mode": p.get("physics_mode", "static"),
                            },
                        ),
                        validate=False,
                    )
                    overrides["applied_interventions"].append(
                        {"intervention_id": iv.intervention_id, "kind": iv.kind, "action": "insert", "room_id": rid, "log": rep["log"]}
                    )
                else:
                    move_params = {k: v for k, v in p.items() if k in ("x", "y", "z", "dx", "dy", "yaw_rad", "delta_yaw_rad", "auto_snap")}
                    cur, rep = WorldEditor.apply_patch(
                        cur,
                        SpecPatch(op="move_prop", target_id=str(pid), room_id=iv.room_id, params=move_params),
                        validate=False,
                    )
                    overrides["applied_interventions"].append(
                        {"intervention_id": iv.intervention_id, "kind": iv.kind, "action": "move", "prop_id": str(pid), "log": rep["log"]}
                    )

            elif iv.kind == "power_elevator_outage":
                enabled = bool(p.get("outage_enabled", True))
                if enabled:
                    overrides["extra_ops"].append("power_outage")
                    po_params: dict[str, Any] = {
                        "stall_coupled_elevators": bool(p.get("stall_coupled_elevators", True)),
                    }
                    if "circuit_rooms" in p:
                        po_params["circuit_rooms"] = list(p["circuit_rooms"])
                    if iv.room_id:
                        overrides["target_room_id"] = overrides["target_room_id"] or iv.room_id
                    overrides["extra_params"]["power_outage"] = po_params
                overrides["applied_interventions"].append(
                    {"intervention_id": iv.intervention_id, "kind": iv.kind, "outage_enabled": enabled, "room_id": iv.room_id}
                )

            elif iv.kind == "disaster_kind_severity":
                if "preset_or_ops" in p:
                    overrides["disaster_preset_or_ops"] = p["preset_or_ops"]
                if "severity" in p:
                    overrides["severity"] = float(p["severity"])
                if "target_room_id" in p or iv.room_id:
                    overrides["target_room_id"] = str(p.get("target_room_id") or iv.room_id)
                overrides["applied_interventions"].append(
                    {"intervention_id": iv.intervention_id, "kind": iv.kind, "preset_or_ops": overrides["disaster_preset_or_ops"], "severity": overrides["severity"], "target_room_id": overrides["target_room_id"]}
                )

            elif iv.kind == "trigger_time":
                t_s = float(p.get("trigger_time_s", 60.0))
                overrides["trigger_time_s"] = t_s
                # Propagate trigger_time_s into smoke diffusion duration / timepoint tagging
                base_dur = max(10.0, float(p.get("horizon_s", 90.0)) - t_s)
                overrides["extra_params"].setdefault("fire_smoke", {})["diffusion_duration_s"] = round(base_dur, 2)
                if "timepoint_level" in p:
                    from sillage.worldgen.life_traces import apply_life_traces

                    cur, _ = apply_life_traces(cur, level=str(p["timepoint_level"]), seed=cur.meta.seed + 55)
                cur.meta.tags.append(f"trigger_time_s:{t_s:.1f}")
                overrides["applied_interventions"].append(
                    {"intervention_id": iv.intervention_id, "kind": iv.kind, "trigger_time_s": t_s, "effective_duration_s": round(base_dur, 2)}
                )

        return cur, overrides

    def fork_branch(
        self,
        branch_id: str,
        *,
        disaster: str | list[str] = "normal",
        severity: float = 0.0,
        target_room_id: str | None = None,
        interventions: list[InterventionSpec | dict[str, Any]] | None = None,
        seed: int | None = None,
        compile_usd: bool = True,
        extra_params: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[WorldSpec, BranchRecord]:
        """Fork one counterfactual branch from the immutable L2 snapshot."""
        iv_list = [
            iv if isinstance(iv, InterventionSpec) else InterventionSpec.model_validate(iv)
            for iv in (interventions or [])
        ]
        branch_seed = int(seed if seed is not None else self.base_spec.meta.seed)

        # 1. Copy-on-write fork from L2 base + apply single-variable pre-disaster interventions
        fork_spec, ov = self._apply_pre_disaster_interventions(self.base_spec, iv_list)

        eff_disaster = ov["disaster_preset_or_ops"] if ov["disaster_preset_or_ops"] is not None else disaster
        eff_severity = ov["severity"] if ov["severity"] is not None else float(severity)
        eff_target_room = ov["target_room_id"] or target_room_id

        # Merge extra ops (e.g. from power_elevator_outage intervention)
        if ov["extra_ops"]:
            from sillage.worldgen.damage.operators import DISASTER_PRESETS

            base_ops = list(DISASTER_PRESETS.get(eff_disaster, [eff_disaster])) if isinstance(eff_disaster, str) else list(eff_disaster)
            for eo in ov["extra_ops"]:
                if eo not in base_ops:
                    base_ops.append(eo)
            eff_disaster = base_ops
            if eff_severity <= 1e-4:
                eff_severity = 0.70

        merged_params: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (extra_params or {}).items()}
        for k, v in ov["extra_params"].items():
            merged_params.setdefault(k, {}).update(v)
        if ov["door_angle_overrides"]:
            merged_params.setdefault("fire_smoke", {})["door_angle_overrides"] = dict(ov["door_angle_overrides"])
            merged_params.setdefault("flood_water", {})["door_angle_overrides"] = dict(ov["door_angle_overrides"])

        # 2. Apply composite disaster operators with deterministic shared entity-level RNG
        out_spec, causal_plan = plan_composite_disaster(
            fork_spec,
            eff_disaster,
            severity=eff_severity,
            target_room_id=eff_target_room,
            seed=branch_seed,
            branch_suffix=branch_id,
            extra_params=merged_params,
        )
        out_spec.meta.tags.append(f"counterfactual_branch:{branch_id}")

        b_dir = self.branches_root / branch_id
        if compile_usd:
            import shutil
            from sillage.worldgen.indoor_compiler import compile_indoor_world

            if b_dir.exists():
                shutil.rmtree(b_dir)
            manifest = compile_indoor_world(out_spec, registry=self.registry, output_dir=b_dir)
            (b_dir / "causal_damage_manifest.json").write_text(json.dumps(causal_plan, indent=2), encoding="utf-8")
            voids = extract_locomotion_recon_voids(out_spec, manifest)
            (b_dir / "recon_voids.json").write_text(json.dumps(voids, indent=2), encoding="utf-8")
        else:
            b_dir.mkdir(parents=True, exist_ok=True)
            out_spec.to_yaml(b_dir / "source_spec.yaml")
            (b_dir / "causal_damage_manifest.json").write_text(json.dumps(causal_plan, indent=2), encoding="utf-8")

        rec = BranchRecord(
            branch_id=branch_id,
            parent_l2_world_id=self.base_spec.meta.world_id,
            parent_l2_dir=str(self.l2_dir or ""),
            branch_dir=str(b_dir),
            seed=branch_seed,
            disaster_preset_or_ops=eff_disaster,
            severity=round(float(eff_severity), 4),
            target_room_id=eff_target_room,
            trigger_time_s=float(ov["trigger_time_s"]),
            interventions=ov["applied_interventions"],
            causal_summary={
                "events_count": len(causal_plan.get("events", [])),
                "structural_changes_count": len(causal_plan.get("structural_changes", [])),
                "secondary_hazards_count": len(causal_plan.get("secondary_hazards", [])),
                "baked_bodies_count": len(causal_plan.get("baked_body_ids", [])),
            },
        )
        (b_dir / "branch_meta.json").write_text(rec.model_dump_json(indent=2), encoding="utf-8")
        self.branches[branch_id] = rec
        return out_spec, rec


def verify_counterfactual_isolation(
    branch_a_dir: str | Path,
    branch_b_dir: str | Path,
    *,
    expected_affected_rooms: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Verify strict counterfactual isolation: unaffected rooms MUST have 0 discrete state diffs."""
    from sillage.queries.offline import diff_branches

    diff = diff_branches(branch_a_dir, branch_b_dir)
    expected = set(expected_affected_rooms or [])
    changed_rooms = set(diff["affected_rooms"])
    unexpected_leak_rooms = sorted(changed_rooms - expected) if expected_affected_rooms is not None else []
    unaffected_rooms = diff["unaffected_rooms"]

    return {
        "branch_a": diff["branch_a_world_id"],
        "branch_b": diff["branch_b_world_id"],
        "affected_rooms": sorted(changed_rooms),
        "unaffected_rooms_count": len(unaffected_rooms),
        "unaffected_rooms_discrete_diff_count": diff["unaffected_rooms_discrete_diff_count"],
        "unexpected_leak_rooms": unexpected_leak_rooms,
        "isolation_passed": (
            diff["unaffected_rooms_discrete_diff_count"] == 0 and len(unexpected_leak_rooms) == 0
        ),
        "diff": diff,
    }
