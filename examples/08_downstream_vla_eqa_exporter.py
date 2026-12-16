#!/usr/bin/env python3
"""Example 08: Downstream Perception-Locomotion Adapter + Synchronized HDF5 & 5-Task EQA JSONL Exporter."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from sillage.assets.registry import AssetRegistry
from sillage.exporters import (
    export_eqa_jsonl_dataset,
    export_trajectory_hdf5,
    verify_eqa_evidence_traceability,
)
from sillage.runtime.branching import BranchManager, InterventionSpec
from sillage.runtime.isaac_adapter import IsaacLabWorldAdapter
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.life_traces import apply_life_traces
from sillage.worldgen.modular.building_v2 import build_v2_building


def main() -> None:
    base, _ = build_v2_building(theme="hospital_clinic", num_floors=2, seed=8001, reverse_infer_from_shell=False)
    l2_spec, _ = apply_life_traces(base, level="lived_in", seed=8002, density_scale=0.75)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        l1_dir = root / "L1"
        l2_dir = root / "L2"
        compile_indoor_world(base, registry=AssetRegistry([]), output_dir=l1_dir)
        compile_indoor_world(l2_spec, registry=AssetRegistry([]), output_dir=l2_dir)

        door = next(
            o
            for o in l2_spec.structure.openings
            if "corridor_f0" in o.connects and "exterior" not in o.connects and o.door_mode == "closed_pushable"
        )
        src_rm = door.connects[0] if door.connects[1] == "corridor_f0" else door.connects[1]

        bm = BranchManager(l2_dir, root / "branches", registry=AssetRegistry([]))
        _, b_norm = bm.fork_branch("normal", disaster="normal", severity=0.0, seed=8010)
        _, b_comp = bm.fork_branch(
            "quake_fire",
            disaster="composite_quake_fire",
            severity=0.80,
            target_room_id=src_rm,
            interventions=[InterventionSpec(kind="door_angle", target_id=door.opening_id, params={"initial_angle_deg": 80.0, "door_mode": "open"})],
            seed=8010,
        )

        # 1. Step downstream IsaacLabWorldAdapter and collect dual-channel RGB-D + field frames
        adapter = IsaacLabWorldAdapter(b_comp.branch_dir, stage_only=True)
        adapter.reset()
        frames = []
        for idx in range(5):
            rgb = np.full((48, 48, 3), 160, dtype=np.uint8)
            depth = np.full((48, 48), 3.0 + idx * 0.2, dtype=np.float32)
            sem = np.ones((48, 48), dtype=np.int32)
            inst = np.full((48, 48), idx + 1, dtype=np.int32)
            obs, info = adapter.step(rgb=rgb, depth=depth, semantic_ids=sem, instance_ids=inst)
            dual = obs["rgbd_dual_channel"]
            frames.append(
                {
                    "timestamp_s": info["sim_time_s"],
                    "world_id": adapter.env.spec.meta.world_id,
                    "branch_id": "composite_quake_fire",
                    "cam_pose_xyz": obs["agent_xyz"],
                    "lookat_xyz": [obs["agent_xyz"][0] + 2.0, obs["agent_xyz"][1], 0.9],
                    "clean_rgb": dual["clean_rgb"],
                    "degraded_rgb": dual["degraded_rgb"],
                    "clean_depth": dual["clean_depth"],
                    "degraded_depth": dual["degraded_depth"],
                    "semantic_ids": dual["semantic_ids"],
                    "instance_ids": dual["instance_ids"],
                    "room_id": obs["room_id"],
                    "field_sample": obs["surface_and_water"],
                    "door_states": obs["doors_and_elevators"]["doors"],
                    "events": info["events"],
                }
            )
        adapter.close()

        # 2. Export synchronized HDF5 trajectory + 5-task EQA JSONL + strict traceability audit
        h5_path = root / "exports/episode.h5"
        h5_rep = export_trajectory_hdf5(frames, h5_path, metadata={"theme": "hospital_clinic"})
        eqa_rep = export_eqa_jsonl_dataset(
            l1_dir=l1_dir,
            l2_dir=l2_dir,
            branch_a_dir=b_norm.branch_dir,
            branch_b_dir=b_comp.branch_dir,
            out_jsonl=root / "exports/eqa.jsonl",
            hdf5_path=h5_path,
        )
        trace = verify_eqa_evidence_traceability(
            root / "exports/eqa.jsonl",
            [l1_dir, l2_dir, b_norm.branch_dir, b_comp.branch_dir],
            hdf5_path=h5_path,
        )
        assert trace["passed"] and trace["traceability_rate"] == 1.0 and trace["frame_grounding_rate"] == 1.0
        print(
            f"[Example 08 OK] hdf5={h5_rep['num_frames']} frames ({h5_rep['file_size_bytes']} B) "
            f"eqa={eqa_rep['sample_count']} tasks traceability={trace['traceability_rate']:.0%}"
        )


if __name__ == "__main__":
    main()
