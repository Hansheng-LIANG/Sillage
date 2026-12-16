"""M12 Reference Multimodal Trajectory (HDF5) & Evidence-Grounded 5-Task EQA (JSONL) Exporters.

Provides task-agnostic reference exporters downstream VLA/EQA teams can use directly or subclass:
  1. `export_trajectory_hdf5`: writes synchronized dual-channel RGB-D (`clean_rgb`, `degraded_rgb`,
     `clean_depth`, `degraded_depth`), `semantic_ids`, `instance_ids`, `camera_poses`, `timestamps_s`,
     and serialized door/field/event JSON streams to standard HDF5 (`h5py`).
  2. `export_eqa_jsonl_dataset`: generates all 5 evidence-grounded standard EQA task families:
       - `spatial_topology_reachability`
       - `cross_timepoint_object_change`
       - `occlusion_object_permanence`
       - `causal_attribution`
       - `counterfactual_comparison`
     Every sample carries verifiable `evidence_ids`, `frame_indices`, `world_ids`, and `ground_truth`.
  3. `verify_eqa_evidence_traceability`: independent validator asserting 100% evidence traceability
     against compiled disk world bundles (`world_manifest.json`, `source_spec.yaml`, `causal_damage_manifest.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from sillage.queries.offline import (
    OfflineWorldQuery,
    diff_branches,
    diff_worlds,
)
from sillage.worldgen.damage.operators import extract_locomotion_recon_voids

EQA_TASK_TYPES: tuple[str, ...] = (
    "spatial_topology_reachability",
    "cross_timepoint_object_change",
    "occlusion_object_permanence",
    "causal_attribution",
    "counterfactual_comparison",
)


def export_trajectory_hdf5(
    frames: list[dict[str, Any]],
    out_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export synchronized multi-sensor dual-channel RGB-D & state trajectories to HDF5."""
    if not frames:
        raise ValueError("Cannot export empty trajectory frames list")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(frames)

    timestamps = np.asarray([float(f.get("timestamp_s", i / 30.0)) for i, f in enumerate(frames)], dtype=np.float64)
    poses = np.asarray([f.get("cam_pose_xyz", [0.0, 0.0, 1.4]) for f in frames], dtype=np.float32)
    clean_rgb = np.stack([np.asarray(f["clean_rgb"], dtype=np.uint8)[..., :3] for f in frames], axis=0)
    clean_depth = np.stack([np.asarray(f["clean_depth"], dtype=np.float32) for f in frames], axis=0)
    deg_rgb = np.stack(
        [np.asarray(f.get("degraded_rgb", f["clean_rgb"]), dtype=np.uint8)[..., :3] for f in frames], axis=0
    )
    deg_depth = np.stack(
        [np.asarray(f.get("degraded_depth", f["clean_depth"]), dtype=np.float32) for f in frames], axis=0
    )

    has_sem = all(f.get("semantic_ids") is not None for f in frames)
    has_inst = all(f.get("instance_ids") is not None for f in frames)

    with h5py.File(out, "w") as hf:
        hf.attrs["schema_version"] = "m12.trajectory.v1"
        hf.attrs["num_frames"] = n
        if metadata:
            hf.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)

        hf.create_dataset("timestamps_s", data=timestamps)
        hf.create_dataset("camera_poses_xyz", data=poses)
        obs_g = hf.create_group("observations")
        obs_g.create_dataset("clean_rgb", data=clean_rgb, compression="gzip", compression_opts=4)
        obs_g.create_dataset("degraded_rgb", data=deg_rgb, compression="gzip", compression_opts=4)
        obs_g.create_dataset("clean_depth", data=clean_depth, compression="gzip", compression_opts=4)
        obs_g.create_dataset("degraded_depth", data=deg_depth, compression="gzip", compression_opts=4)
        if has_sem:
            sem = np.stack([np.asarray(f["semantic_ids"], dtype=np.int32) for f in frames], axis=0)
            obs_g.create_dataset("semantic_ids", data=sem, compression="gzip", compression_opts=4)
        if has_inst:
            inst = np.stack([np.asarray(f["instance_ids"], dtype=np.int32) for f in frames], axis=0)
            obs_g.create_dataset("instance_ids", data=inst, compression="gzip", compression_opts=4)

        str_dt = h5py.string_dtype(encoding="utf-8")
        states_g = hf.create_group("world_states")
        states_g.create_dataset(
            "room_ids",
            data=np.asarray([str(f.get("room_id") or "") for f in frames], dtype=object),
            dtype=str_dt,
        )
        states_g.create_dataset(
            "field_samples_json",
            data=np.asarray([json.dumps(f.get("field_sample", {}), sort_keys=True) for f in frames], dtype=object),
            dtype=str_dt,
        )
        states_g.create_dataset(
            "door_states_json",
            data=np.asarray([json.dumps(f.get("door_states", {}), sort_keys=True) for f in frames], dtype=object),
            dtype=str_dt,
        )
        states_g.create_dataset(
            "events_json",
            data=np.asarray([json.dumps(f.get("events", []), sort_keys=True) for f in frames], dtype=object),
            dtype=str_dt,
        )

    return {
        "hdf5_path": str(out),
        "num_frames": n,
        "rgb_shape": list(clean_rgb.shape),
        "depth_shape": list(clean_depth.shape),
        "has_semantic": has_sem,
        "has_instance": has_inst,
        "file_size_bytes": out.stat().st_size,
    }


def export_eqa_jsonl_dataset(
    *,
    l1_dir: str | Path,
    l2_dir: str | Path,
    branch_a_dir: str | Path,
    branch_b_dir: str | Path,
    out_jsonl: str | Path,
    num_frames: int = 10,
) -> dict[str, Any]:
    """Generate all 5 evidence-grounded EQA task types from compiled world bundles into JSONL."""
    q_l1 = OfflineWorldQuery(l1_dir)
    q_l2 = OfflineWorldQuery(l2_dir)
    q_a = OfflineWorldQuery(branch_a_dir)
    q_b = OfflineWorldQuery(branch_b_dir)

    d_12 = diff_worlds(l1_dir, l2_dir)
    d_ab = diff_branches(branch_a_dir, branch_b_dir)

    samples: list[dict[str, Any]] = []
    f_last = max(0, int(num_frames) - 1)
    f_mid = f_last // 2

    # ------------------------------------------------------------------
    # 1. Spatial Topology & Posture-Dependent Reachability
    # ------------------------------------------------------------------
    f0_rooms = [r for r in q_a.spec.structure.rooms if r.floor_index == 0]
    r_start = f0_rooms[0]
    r_goal = f0_rooms[-1] if len(f0_rooms) > 1 else f0_rooms[0]
    s_xy = (0.5 * (r_start.bounds_xy[0][0] + r_start.bounds_xy[1][0]), 0.5 * (r_start.bounds_xy[0][1] + r_start.bounds_xy[1][1]))
    g_xy = (0.5 * (r_goal.bounds_xy[0][0] + r_goal.bounds_xy[1][0]), 0.5 * (r_goal.bounds_xy[0][1] + r_goal.bounds_xy[1][1]))
    reach_stand = q_a.query_reachability(s_xy, g_xy, posture="standing", floor_index=0)
    reach_prone = q_a.query_reachability(s_xy, g_xy, posture="prone", floor_index=0)
    samples.append(
        {
            "sample_id": "eqa_01_spatial_reachability",
            "task_type": "spatial_topology_reachability",
            "question": f"In world {q_a.spec.meta.world_id}, is {r_goal.room_id} reachable from {r_start.room_id} in standing vs prone posture?",
            "ground_truth_answer": {
                "standing_reachable": reach_stand["reachable"],
                "prone_reachable": reach_prone["reachable"],
                "required_tier": reach_stand["required_tier"],
            },
            "evidence_ids": [r_start.room_id, r_goal.room_id] + list(reach_stand.get("blocking_objects", [])[:4]),
            "frame_indices": [0, f_mid],
            "world_ids": [q_a.spec.meta.world_id],
            "ground_truth_payload": {"standing": reach_stand, "prone": reach_prone},
        }
    )

    # ------------------------------------------------------------------
    # 2. Cross-Timepoint Object Change (L1 -> L2)
    # ------------------------------------------------------------------
    changed_objs = d_12.get("objects", [])
    ev_ids_2 = [o["object_id"] for o in changed_objs[:6]]
    if not ev_ids_2 and q_l2.manifest.objects:
        ev_ids_2 = [q_l2.manifest.objects[0].object_id]
    samples.append(
        {
            "sample_id": "eqa_02_cross_timepoint_change",
            "task_type": "cross_timepoint_object_change",
            "question": f"How many objects changed between {q_l1.spec.meta.world_id} and {q_l2.spec.meta.world_id}, and which object IDs changed?",
            "ground_truth_answer": {
                "changed_object_count": d_12["changed_object_count"],
                "status_counts": d_12["status_counts"],
                "sample_object_ids": ev_ids_2,
            },
            "evidence_ids": ev_ids_2,
            "frame_indices": [0, f_last],
            "world_ids": [q_l1.spec.meta.world_id, q_l2.spec.meta.world_id],
            "ground_truth_payload": {"changed_object_count": d_12["changed_object_count"], "status_counts": d_12["status_counts"]},
        }
    )

    # ------------------------------------------------------------------
    # 3. Occlusion & Object Permanence (Low-Clearance Voids / Visibility)
    # ------------------------------------------------------------------
    voids_b = extract_locomotion_recon_voids(q_b.spec, q_b.manifest)
    vis_room = f0_rooms[0]
    (vx0, vy0), (vx1, vy1) = vis_room.bounds_xy
    vis_q = q_b.query_visibility(
        (vx0 + 0.5, vy0 + 0.5, vis_room.elevation_z + 1.45),
        (0.5 * (vx0 + vx1), 0.5 * (vy0 + vy1), vis_room.elevation_z + 0.75),
    )
    void_targets = [tid for v in voids_b.get("voids", []) for tid in v.get("visible_targets_inside_void", [])]
    ev_ids_3 = list(dict.fromkeys([vis_room.room_id] + vis_q["visible_object_ids"][:4] + vis_q["occluded_object_ids"][:4] + void_targets[:4]))
    samples.append(
        {
            "sample_id": "eqa_03_occlusion_permanence",
            "task_type": "occlusion_object_permanence",
            "question": f"From the entry viewpoint of {vis_room.room_id} in {q_b.spec.meta.world_id}, which objects remain directly visible vs occluded, and how many low-clearance recon voids exist?",
            "ground_truth_answer": {
                "visible_count": len(vis_q["visible_object_ids"]),
                "occluded_count": len(vis_q["occluded_object_ids"]),
                "recon_void_count": voids_b["void_count"],
                "visible_object_ids": vis_q["visible_object_ids"][:8],
                "occluded_object_ids": vis_q["occluded_object_ids"][:8],
            },
            "evidence_ids": ev_ids_3,
            "frame_indices": [f_mid, f_last],
            "world_ids": [q_b.spec.meta.world_id],
            "ground_truth_payload": {"visibility": vis_q, "void_count": voids_b["void_count"]},
        }
    )

    # ------------------------------------------------------------------
    # 4. Causal Attribution (Upstream Event -> Downstream Physical Effect)
    # ------------------------------------------------------------------
    causal_events = (q_b.causal_manifest or {}).get("events", [])
    causal_edges = d_ab.get("causal_attribution_edges", [])
    ev_ids_4 = [e["event_id"] for e in causal_events if "event_id" in e]
    ev_ids_4.extend(sorted(d_ab.get("field_deltas_by_room", {}).keys())[:4])
    ev_ids_4.extend(o["object_id"] for o in d_ab.get("objects", [])[:4])
    if not ev_ids_4:
        ev_ids_4 = [q_b.spec.structure.rooms[0].room_id]
    samples.append(
        {
            "sample_id": "eqa_04_causal_attribution",
            "task_type": "causal_attribution",
            "question": f"Which upstream disaster/intervention events caused the physical state changes in {q_b.spec.meta.world_id}?",
            "ground_truth_answer": {
                "upstream_events": [{"event_id": e.get("event_id"), "kind": e.get("kind"), "target_room_id": e.get("target_room_id")} for e in causal_events],
                "affected_rooms": d_ab["affected_rooms"],
                "causal_edges_count": len(causal_edges),
            },
            "evidence_ids": list(dict.fromkeys(ev_ids_4)),
            "frame_indices": [0, f_mid, f_last],
            "world_ids": [q_a.spec.meta.world_id, q_b.spec.meta.world_id],
            "ground_truth_payload": {"causal_edges_sample": causal_edges[:12]},
        }
    )

    # ------------------------------------------------------------------
    # 5. Counterfactual Comparison (Branch A vs Branch B)
    # ------------------------------------------------------------------
    ev_ids_5 = list(dict.fromkeys(d_ab["affected_rooms"][:6] + [dd["opening_id"] for dd in d_ab.get("door_deltas", [])]))
    if not ev_ids_5:
        ev_ids_5 = [q_a.spec.structure.rooms[0].room_id]
    samples.append(
        {
            "sample_id": "eqa_05_counterfactual_comparison",
            "task_type": "counterfactual_comparison",
            "question": f"Compare counterfactual branches {q_a.spec.meta.world_id} and {q_b.spec.meta.world_id}: what changed in room fields, doors, objects, and which rooms stayed unaffected?",
            "ground_truth_answer": {
                "affected_rooms": d_ab["affected_rooms"],
                "unaffected_rooms_count": len(d_ab["unaffected_rooms"]),
                "unaffected_rooms_discrete_diff_count": d_ab["unaffected_rooms_discrete_diff_count"],
                "changed_object_count": d_ab["changed_object_count"],
                "field_deltas_by_room": d_ab["field_deltas_by_room"],
                "door_deltas": d_ab["door_deltas"],
            },
            "evidence_ids": ev_ids_5,
            "frame_indices": [0, f_last],
            "world_ids": [q_a.spec.meta.world_id, q_b.spec.meta.world_id],
            "ground_truth_payload": {
                "void_deltas_by_floor": d_ab["void_deltas_by_floor"],
                "elevator_deltas": d_ab["elevator_deltas"],
            },
        }
    )

    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in samples:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "jsonl_path": str(out),
        "sample_count": len(samples),
        "task_types": [s["task_type"] for s in samples],
    }


def verify_eqa_evidence_traceability(
    jsonl_path: str | Path,
    world_dirs: list[str | Path],
    *,
    num_frames: int | None = None,
) -> dict[str, Any]:
    """Independently verify 100% evidence ID, world ID, and frame index traceability on disk."""
    known_world_ids: set[str] = set()
    known_entity_ids: set[str] = set()

    for wd in world_dirs:
        q = OfflineWorldQuery(wd)
        known_world_ids.add(q.spec.meta.world_id)
        for r in q.spec.structure.rooms:
            known_entity_ids.add(r.room_id)
        for o in q.spec.structure.openings:
            known_entity_ids.add(o.opening_id)
        for e in getattr(q.spec.structure, "elevators", ()):
            known_entity_ids.add(e.elevator_id)
        for obj in q.manifest.objects:
            known_entity_ids.add(obj.object_id)
        if q.causal_manifest:
            for ev in q.causal_manifest.get("events", []):
                if "event_id" in ev:
                    known_entity_ids.add(str(ev["event_id"]))
            for sc in q.causal_manifest.get("structural_changes", []):
                if "event_id" in sc:
                    known_entity_ids.add(str(sc["event_id"]))
        # Also allow synthetic cutout identifiers from traversability blockers
        for r in q.spec.structure.rooms:
            known_entity_ids.add(f"floor_cutout:{r.room_id}")

    rows = [
        json.loads(line)
        for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    missing_refs: list[dict[str, Any]] = []
    seen_task_types: set[str] = set()

    for row in rows:
        sid = row.get("sample_id")
        tt = row.get("task_type")
        seen_task_types.add(str(tt))
        ev_ids = row.get("evidence_ids") or []
        if not ev_ids:
            missing_refs.append({"sample_id": sid, "error": "empty_evidence_ids"})
        for eid in ev_ids:
            if str(eid) not in known_entity_ids:
                missing_refs.append({"sample_id": sid, "unknown_evidence_id": eid})
        for wid in row.get("world_ids") or []:
            if str(wid) not in known_world_ids:
                missing_refs.append({"sample_id": sid, "unknown_world_id": wid})
        fidxs = row.get("frame_indices") or []
        if not fidxs:
            missing_refs.append({"sample_id": sid, "error": "empty_frame_indices"})
        if num_frames is not None:
            for fi in fidxs:
                if not (0 <= int(fi) < int(num_frames)):
                    missing_refs.append({"sample_id": sid, "invalid_frame_index": fi})

    missing_task_types = sorted(set(EQA_TASK_TYPES) - seen_task_types)
    traceable_count = len(rows) - len({m["sample_id"] for m in missing_refs})
    traceability_rate = round(traceable_count / max(1, len(rows)), 4)

    return {
        "jsonl_path": str(jsonl_path),
        "sample_count": len(rows),
        "task_types_covered": sorted(seen_task_types),
        "missing_task_types": missing_task_types,
        "traceability_rate": traceability_rate,
        "missing_refs": missing_refs,
        "passed": len(missing_refs) == 0 and len(missing_task_types) == 0 and len(rows) >= 5,
    }
