#!/usr/bin/env python3
"""Example 07: Registering a custom `DisasterOperator` plugin and branching counterfactually."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from sillage.assets.registry import AssetRegistry
from sillage.queries.offline import diff_branches
from sillage.runtime.branching import BranchManager
from sillage.specs.world_spec import PropSpec, RoomSpec, SpatialFieldSpec
from sillage.worldgen.damage.operator_base import DisasterContext, register_disaster_operator
from sillage.worldgen.modular.building_v2 import build_v2_building


def op_chemical_foam_spill(
    ctx: DisasterContext,
    ev: Any,
    room: RoomSpec,
    rng: Any,
    epicenter: tuple[float, float, float],
    shock_dir: tuple[float, float],
) -> None:
    """Custom disaster operator: localized low-friction chemical foam slick + containment canister."""
    (x0, y0), (x1, y1) = room.bounds_xy
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ctx.out.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id=f"chem_foam_{ev.event_id}",
            channel="surface_friction",
            floor_index=room.floor_index,
            host_unit_id=room.room_id,
            bounds_xyz=((x0 + 0.2, y0 + 0.2, room.elevation_z - 0.05), (x1 - 0.2, y1 - 0.2, room.elevation_z + 0.12)),
            params={"friction_static": 0.14, "friction_dynamic": 0.10, "agent": "chemical_foam"},
        )
    )
    cid = ctx.unique_id(f"foam_canister_{ev.event_id}")
    ctx.out.props.append(
        PropSpec(
            prop_id=cid,
            room_id=room.room_id,
            category="bottle",
            placement="explicit",
            pose_xyz_yaw=(round(cx, 3), round(cy, 3), round(room.elevation_z + 0.002, 3), 0.4),
            physics_mode="dynamic_pushable",
            mass_kg=2.2,
            attributes={
                "procedural": True,
                "material_hint": "steel",
                "size_xyz": [0.22, 0.22, 0.46],
                "allow_overlap": True,
                "provenance": {"event_id": ev.event_id, "mechanism": "chemical_foam_spill"},
            },
        )
    )
    ctx.secondary_hazards.append({"event_id": ev.event_id, "kind": "chemical_foam_spill", "room_id": room.room_id})


def main() -> None:
    register_disaster_operator("chemical_foam_spill", op_chemical_foam_spill)

    base, _ = build_v2_building(theme="office_lab", num_floors=1, seed=7001, reverse_infer_from_shell=False)
    target_rm = next(r.room_id for r in base.structure.rooms if r.room_type not in ("corridor", "stairwell"))

    with tempfile.TemporaryDirectory() as td:
        bm = BranchManager(base, Path(td) / "branches", registry=AssetRegistry([]))
        _, b_ctrl = bm.fork_branch("control", disaster="normal", severity=0.0, seed=7001)
        _, b_chem = bm.fork_branch(
            "chem_and_power",
            disaster=["chemical_foam_spill", "power_outage"],
            severity=0.75,
            target_room_id=target_rm,
            seed=7001,
        )
        diff = diff_branches(b_ctrl.branch_dir, b_chem.branch_dir)
        assert target_rm in diff["field_deltas_by_room"]
        assert diff["unaffected_rooms_discrete_diff_count"] == 0
        print(
            f"[Example 07 OK] custom operator stacked with power_outage: "
            f"affected_rooms={len(diff['affected_rooms'])} causal_edges={len(diff['causal_attribution_edges'])}"
        )


if __name__ == "__main__":
    main()
