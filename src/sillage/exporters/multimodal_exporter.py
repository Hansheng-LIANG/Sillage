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
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from sillage.queries.offline import (
    OfflineWorldQuery,
    diff_branches,
    diff_worlds,
)
from sillage.specs.structure import rectangles
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.damage.operators import extract_locomotion_recon_voids

EQA_TASK_TYPES: tuple[str, ...] = (
    "spatial_topology_reachability",
    "cross_timepoint_object_change",
    "occlusion_object_permanence",
    "causal_attribution",
    "counterfactual_comparison",
)
VALID_EVIDENCE_MODES: frozenset[str] = frozenset(
    {
        "trajectory_grounded",
        "hybrid_trajectory_and_snapshot",
        "snapshot_grounded",
    }
)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _room_interior_xy(room: Any) -> tuple[float, float]:
    from sillage.specs.structure import (
        is_axis_aligned,
        polygon_interior_point,
        polygon_safe_interior_point,
    )

    poly = outline(room)
    if is_axis_aligned(poly):
        rects = list(rectangles(poly))
        if rects:
            (x0, y0), (x1, y1) = max(rects, key=lambda rc: (rc[1][0] - rc[0][0]) * (rc[1][1] - rc[0][1]))
            return (round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3))
    pt = polygon_safe_interior_point(poly, min_margin=0.15) or polygon_interior_point(poly)
    return (round(float(pt[0]), 3), round(float(pt[1]), 3))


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
    lookats = np.asarray(
        [f.get("lookat_xyz", [float(f.get("cam_pose_xyz", [0.0, 0.0, 1.4])[0]) + 1.0, float(f.get("cam_pose_xyz", [0.0, 0.0, 1.4])[1]), float(f.get("cam_pose_xyz", [0.0, 0.0, 1.4])[2])]) for f in frames],
        dtype=np.float32,
    )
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
        hf.create_dataset("camera_lookat_xyz", data=lookats)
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
            "world_ids",
            data=np.asarray([str(f.get("world_id") or "") for f in frames], dtype=object),
            dtype=str_dt,
        )
        states_g.create_dataset(
            "branch_ids",
            data=np.asarray([str(f.get("branch_id") or "") for f in frames], dtype=object),
            dtype=str_dt,
        )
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


def _load_frame_records(
    *,
    frames: list[dict[str, Any]] | None = None,
    hdf5_path: str | Path | None = None,
    validate_schema: bool = False,
    require_dual_channel: bool = False,
) -> list[dict[str, Any]]:
    """Extract lightweight per-frame world/branch/room/camera metadata from memory or HDF5."""
    if frames is not None:
        if not isinstance(frames, list) or (validate_schema and len(frames) < 1):
            raise ValueError("Trajectory frames list is empty or not a list")
        out: list[dict[str, Any]] = []
        for idx, f in enumerate(frames):
            if not isinstance(f, dict):
                raise ValueError(f"Trajectory frame {idx} must be a dict, got {type(f).__name__}")
            raw_ts = f.get("timestamp_s", idx / 30.0)
            if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)):
                raise ValueError(f"Trajectory frame {idx} has non-numeric timestamp_s: {raw_ts!r}")
            ts_val = float(raw_ts)
            if validate_schema and not math.isfinite(ts_val):
                raise ValueError(f"Trajectory frame {idx} has non-finite timestamp_s: {ts_val}")
            raw_pose = f.get("cam_pose_xyz", [0.0, 0.0, 1.4])
            if (
                not isinstance(raw_pose, (list, tuple))
                or len(raw_pose) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_pose)
            ):
                raise ValueError(f"Trajectory frame {idx} has invalid cam_pose_xyz: {raw_pose!r}")
            pose_xyz = [float(v) for v in raw_pose]
            raw_look = f.get("lookat_xyz")
            if raw_look is None:
                look_xyz = None
            else:
                if (
                    not isinstance(raw_look, (list, tuple))
                    or len(raw_look) != 3
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_look)
                ):
                    raise ValueError(f"Trajectory frame {idx} has invalid lookat_xyz: {raw_look!r}")
                look_xyz = [float(v) for v in raw_look]
            out.append(
                {
                    "index": idx,
                    "world_id": str(f.get("world_id") or ""),
                    "branch_id": str(f.get("branch_id") or ""),
                    "room_id": str(f.get("room_id") or ""),
                    "cam_pose_xyz": pose_xyz,
                    "lookat_xyz": look_xyz,
                    "timestamp_s": ts_val,
                }
            )
        return out
    if hdf5_path is not None:
        h5p = Path(hdf5_path)
        if not h5p.is_file():
            raise FileNotFoundError(f"Trajectory HDF5 not found: {h5p}")
        with h5py.File(h5p, "r") as hf:
            if "timestamps_s" not in hf or "camera_poses_xyz" not in hf or "world_states" not in hf:
                raise ValueError(f"Trajectory HDF5 missing core datasets/groups: {h5p}")
            n = int(hf.attrs.get("num_frames", len(hf["timestamps_s"])))
            if n < 1:
                raise ValueError(f"Trajectory HDF5 must contain at least 1 frame: {h5p}")
            poses = hf["camera_poses_xyz"][:]
            ts = hf["timestamps_s"][:]
            if poses.dtype.kind not in ("f", "i", "u") or ts.dtype.kind not in ("f", "i", "u"):
                raise ValueError(f"Trajectory HDF5 poses/timestamps must have numeric dtype: {h5p}")
            if poses.ndim != 2 or poses.shape != (n, 3) or len(ts) != n:
                raise ValueError(
                    f"Trajectory HDF5 pose/timestamp shape mismatch: num_frames={n}, poses={poses.shape}, ts={ts.shape}"
                )
            if validate_schema:
                if not np.all(np.isfinite(ts.astype(np.float64))):
                    raise ValueError(f"Trajectory HDF5 timestamps_s contains non-finite values: {h5p}")
                if "observations" not in hf:
                    raise ValueError(f"Trajectory HDF5 missing 'observations' group: {h5p}")
                obs_g = hf["observations"]
                rgb_keys = ("clean_rgb", "degraded_rgb") if require_dual_channel else ("clean_rgb",)
                depth_keys = ("clean_depth", "degraded_depth") if require_dual_channel else ("clean_depth",)
                hw_ref: tuple[int, int] | None = None
                for rk in rgb_keys:
                    if rk not in obs_g:
                        raise ValueError(f"Trajectory HDF5 missing 'observations/{rk}': {h5p}")
                    ds_rgb = obs_g[rk]
                    if ds_rgb.dtype != np.uint8:
                        raise ValueError(
                            f"invalid_{rk}_dtype: Trajectory HDF5 'observations/{rk}' invalid dtype {ds_rgb.dtype}, expected uint8"
                        )
                    sh = tuple(int(d) for d in ds_rgb.shape)
                    if len(sh) != 4 or sh[0] != n or sh[1] < 2 or sh[2] < 2 or sh[3] != 3:
                        raise ValueError(
                            f"Trajectory HDF5 'observations/{rk}' invalid RGB tensor shape {sh}, expected ({n}, H>=2, W>=2, 3)"
                        )
                    if hw_ref is None:
                        hw_ref = (sh[1], sh[2])
                    elif (sh[1], sh[2]) != hw_ref:
                        raise ValueError(f"Trajectory HDF5 'observations/{rk}' spatial shape {(sh[1], sh[2])} != {hw_ref}")
                for dk in depth_keys:
                    if dk not in obs_g:
                        raise ValueError(f"Trajectory HDF5 missing 'observations/{dk}': {h5p}")
                    ds_dep = obs_g[dk]
                    if ds_dep.dtype.kind != "f":
                        raise ValueError(
                            f"Trajectory HDF5 'observations/{dk}' invalid dtype {ds_dep.dtype}, expected floating-point"
                        )
                    sh = tuple(int(d) for d in ds_dep.shape)
                    if len(sh) != 3 or sh[0] != n or sh[1] < 2 or sh[2] < 2:
                        raise ValueError(
                            f"Trajectory HDF5 'observations/{dk}' invalid depth tensor shape {sh}, expected ({n}, H>=2, W>=2)"
                        )
                    if hw_ref is not None and (sh[1], sh[2]) != hw_ref:
                        raise ValueError(f"Trajectory HDF5 'observations/{dk}' spatial shape {(sh[1], sh[2])} != {hw_ref}")
            lookats = hf["camera_lookat_xyz"][:] if "camera_lookat_xyz" in hf else None
            if lookats is not None:
                if lookats.dtype.kind not in ("f", "i", "u"):
                    raise ValueError(f"Trajectory HDF5 camera_lookat_xyz has non-numeric dtype {lookats.dtype}")
                if lookats.ndim != 2 or lookats.shape != (n, 3):
                    raise ValueError(f"Trajectory HDF5 camera_lookat_xyz shape {lookats.shape} != ({n}, 3)")
            ws = hf["world_states"]
            wids = ws["world_ids"].asstr()[:] if "world_ids" in ws else [""] * n
            bids = ws["branch_ids"].asstr()[:] if "branch_ids" in ws else [""] * n
            rids = ws["room_ids"].asstr()[:] if "room_ids" in ws else [""] * n
            if len(wids) != n or len(bids) != n or len(rids) != n:
                raise ValueError(f"Trajectory HDF5 world_states length mismatch vs num_frames={n}")
            return [
                {
                    "index": idx,
                    "world_id": str(wids[idx]),
                    "branch_id": str(bids[idx]),
                    "room_id": str(rids[idx]),
                    "cam_pose_xyz": [float(v) for v in poses[idx]],
                    "lookat_xyz": [float(v) for v in lookats[idx]] if lookats is not None else None,
                    "timestamp_s": float(ts[idx]),
                }
                for idx in range(n)
            ]
    return []


def export_eqa_jsonl_dataset(
    *,
    l1_dir: str | Path,
    l2_dir: str | Path,
    branch_a_dir: str | Path,
    branch_b_dir: str | Path,
    out_jsonl: str | Path,
    num_frames: int = 10,
    frames: list[dict[str, Any]] | None = None,
    hdf5_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate all 5 evidence-grounded EQA task types from compiled world bundles into JSONL.

    When `frames` or `hdf5_path` is provided, visual/viewpoint questions bind strictly to recorded
    frames from the matching world and camera pose; snapshot-only questions cite only frames actually
    recorded in their `world_ids` (or remain explicitly `snapshot_grounded` with `frame_indices=[]`).
    """
    q_l1 = OfflineWorldQuery(l1_dir)
    q_l2 = OfflineWorldQuery(l2_dir)
    q_a = OfflineWorldQuery(branch_a_dir)
    q_b = OfflineWorldQuery(branch_b_dir)

    d_12 = diff_worlds(l1_dir, l2_dir)
    d_ab = diff_branches(branch_a_dir, branch_b_dir)
    frame_records = _load_frame_records(frames=frames, hdf5_path=hdf5_path)

    def _view_angle_deg(
        pose_a: list[float] | tuple[float, ...],
        lookat_a: list[float] | tuple[float, ...],
        pose_b: list[float] | tuple[float, ...],
        lookat_b: list[float] | tuple[float, ...],
    ) -> float:
        va = [float(lookat_a[i]) - float(pose_a[i]) for i in range(3)]
        vb = [float(lookat_b[i]) - float(pose_b[i]) for i in range(3)]
        na = math.sqrt(sum(c * c for c in va))
        nb = math.sqrt(sum(c * c for c in vb))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        cos_t = max(-1.0, min(1.0, sum((va[i] / na) * (vb[i] / nb) for i in range(3))))
        return round(math.degrees(math.acos(cos_t)), 2)

    def _frames_and_sources_for_worlds(
        world_ids: list[str], *, room_id: str | None = None
    ) -> tuple[list[int], dict[str, dict[str, Any]], str]:
        sources: dict[str, dict[str, Any]] = {}
        all_fidxs: list[int] = []
        covered_worlds = 0
        for wid in world_ids:
            matches = [
                fr["index"]
                for fr in frame_records
                if fr["world_id"] == wid and (room_id is None or not fr["room_id"] or fr["room_id"] == room_id)
            ]
            if len(matches) > 3:
                matches = sorted(set([matches[0], matches[len(matches) // 2], matches[-1]]))
            if matches:
                covered_worlds += 1
                sources[wid] = {"mode": "trajectory_frames", "frame_indices": matches}
                all_fidxs.extend(matches)
            else:
                sources[wid] = {"mode": "world_snapshot", "frame_indices": []}
        all_fidxs = sorted(set(all_fidxs))
        if covered_worlds == len(world_ids) and all_fidxs:
            mode = "trajectory_grounded"
        elif covered_worlds > 0:
            mode = "hybrid_trajectory_and_snapshot"
        else:
            mode = "snapshot_grounded"
        return all_fidxs, sources, mode

    samples: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Spatial Topology & Posture-Dependent Reachability
    # ------------------------------------------------------------------
    f0_rooms = [r for r in q_a.spec.structure.rooms if r.floor_index == 0]
    r_start = next((r for r in f0_rooms if r.room_type == "corridor"), f0_rooms[0])
    r_goal = next((r for r in f0_rooms if r.room_id != r_start.room_id and r.room_type != "stairwell"), f0_rooms[-1])
    s_xy = _room_interior_xy(r_start)
    g_xy = _room_interior_xy(r_goal)
    reach_stand = q_a.query_reachability(s_xy, g_xy, posture="standing", floor_index=0)
    reach_prone = q_a.query_reachability(s_xy, g_xy, posture="prone", floor_index=0)
    wids_1 = [q_a.spec.meta.world_id]
    fidxs_1, src_1, mode_1 = _frames_and_sources_for_worlds(wids_1)
    samples.append(
        {
            "sample_id": "eqa_01_spatial_reachability",
            "task_type": "spatial_topology_reachability",
            "evidence_mode": mode_1,
            "evidence_sources_by_world": src_1,
            "question": f"In world {q_a.spec.meta.world_id}, is {r_goal.room_id} reachable from {r_start.room_id} in standing vs prone posture?",
            "ground_truth_answer": {
                "standing_reachable": reach_stand["reachable"],
                "prone_reachable": reach_prone["reachable"],
                "required_tier": reach_stand["required_tier"],
                "path_length_m": reach_stand["path_length_m"],
            },
            "evidence_ids": [r_start.room_id, r_goal.room_id] + list(reach_stand.get("blocking_objects", [])[:4]),
            "frame_indices": fidxs_1,
            "world_ids": wids_1,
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
    wids_2 = [q_l1.spec.meta.world_id, q_l2.spec.meta.world_id]
    fidxs_2, src_2, mode_2 = _frames_and_sources_for_worlds(wids_2)
    samples.append(
        {
            "sample_id": "eqa_02_cross_timepoint_change",
            "task_type": "cross_timepoint_object_change",
            "evidence_mode": mode_2,
            "evidence_sources_by_world": src_2,
            "question": f"How many objects changed between {q_l1.spec.meta.world_id} and {q_l2.spec.meta.world_id}, and which object IDs changed?",
            "ground_truth_answer": {
                "changed_object_count": d_12["changed_object_count"],
                "status_counts": d_12["status_counts"],
                "sample_object_ids": ev_ids_2,
            },
            "evidence_ids": ev_ids_2,
            "frame_indices": fidxs_2,
            "world_ids": wids_2,
            "ground_truth_payload": {"changed_object_count": d_12["changed_object_count"], "status_counts": d_12["status_counts"]},
        }
    )

    # ------------------------------------------------------------------
    # 3. Occlusion & Object Permanence (Viewpoint-Grounded Visibility + Voids)
    # ------------------------------------------------------------------
    voids_b = extract_locomotion_recon_voids(q_b.spec, q_b.manifest)
    wids_3 = [q_b.spec.meta.world_id]
    b_frames = [fr for fr in frame_records if fr["world_id"] == q_b.spec.meta.world_id]
    if b_frames:
        chosen_fr = b_frames[len(b_frames) // 2]
        cam_pose = tuple(chosen_fr["cam_pose_xyz"])
        if chosen_fr["lookat_xyz"] is not None:
            lookat = tuple(chosen_fr["lookat_xyz"])
        else:
            rm_fr = q_b.rooms_by_id.get(chosen_fr["room_id"]) or f0_rooms[0]
            ix, iy = _room_interior_xy(rm_fr)
            lookat = (ix, iy, rm_fr.elevation_z + 0.75)
        vis_room_id = chosen_fr["room_id"] or q_b.room_at(*cam_pose) or f0_rooms[0].room_id
        fidxs_3 = [
            fr["index"]
            for fr in b_frames
            if math.dist(fr["cam_pose_xyz"], cam_pose) <= 0.10
            and (fr["lookat_xyz"] is None or _view_angle_deg(fr["cam_pose_xyz"], fr["lookat_xyz"], cam_pose, lookat) <= 15.0)
        ]
        ev_mode_3 = "trajectory_grounded"
        src_3 = {q_b.spec.meta.world_id: {"mode": "trajectory_frames", "frame_indices": fidxs_3}}
    else:
        from sillage.specs.structure import (
            contains as _poly_contains,
            is_axis_aligned,
            polygon_interior_point,
            polygon_safe_interior_point,
        )

        vis_room = f0_rooms[0]
        poly_vis = outline(vis_room)
        if is_axis_aligned(poly_vis):
            rects_vis = list(rectangles(poly_vis))
            (vx0, vy0), (vx1, vy1) = (
                max(rects_vis, key=lambda rc: (rc[1][0] - rc[0][0]) * (rc[1][1] - rc[0][1]))
                if rects_vis
                else vis_room.bounds_xy
            )
            cam_pose = (
                round(vx0 + min(0.5, 0.25 * (vx1 - vx0)), 3),
                round(vy0 + min(0.5, 0.25 * (vy1 - vy0)), 3),
                vis_room.elevation_z + 1.45,
            )
            lookat = (round(0.5 * (vx0 + vx1), 3), round(0.5 * (vy0 + vy1), 3), vis_room.elevation_z + 0.75)
        else:
            icx, icy = polygon_safe_interior_point(poly_vis, min_margin=0.20) or polygon_interior_point(poly_vis)
            far_v = max(poly_vis, key=lambda v: math.hypot(v[0] - icx, v[1] - icy))
            ex, ey = icx, icy
            for frac in (0.45, 0.30, 0.15):
                tx = icx + (far_v[0] - icx) * frac
                ty = icy + (far_v[1] - icy) * frac
                if _poly_contains(poly_vis, tx, ty):
                    ex, ey = tx, ty
                    break
            if math.hypot(ex - icx, ey - icy) < 0.05:
                lookat = (round(icx + 0.5, 3), round(icy, 3), vis_room.elevation_z + 0.75)
            else:
                lookat = (round(icx, 3), round(icy, 3), vis_room.elevation_z + 0.75)
            cam_pose = (round(ex, 3), round(ey, 3), vis_room.elevation_z + 1.45)
        vis_room_id = vis_room.room_id
        fidxs_3 = []
        ev_mode_3 = "snapshot_grounded"
        src_3 = {q_b.spec.meta.world_id: {"mode": "world_snapshot", "frame_indices": []}}

    vis_q = q_b.query_visibility(cam_pose, lookat)
    void_targets = [tid for v in voids_b.get("voids", []) for tid in v.get("visible_targets_inside_void", [])]
    ev_ids_3 = list(dict.fromkeys([vis_room_id] + vis_q["visible_object_ids"][:4] + vis_q["occluded_object_ids"][:4] + void_targets[:4]))
    samples.append(
        {
            "sample_id": "eqa_03_occlusion_permanence",
            "task_type": "occlusion_object_permanence",
            "evidence_mode": ev_mode_3,
            "evidence_sources_by_world": src_3,
            "question": f"From viewpoint {vis_q['cam_pose_xyz']} in {vis_room_id} ({q_b.spec.meta.world_id}), which objects remain directly visible vs occluded, and how many low-clearance recon voids exist?",
            "ground_truth_answer": {
                "visible_count": len(vis_q["visible_object_ids"]),
                "occluded_count": len(vis_q["occluded_object_ids"]),
                "recon_void_count": voids_b["void_count"],
                "visible_object_ids": vis_q["visible_object_ids"][:8],
                "occluded_object_ids": vis_q["occluded_object_ids"][:8],
            },
            "evidence_ids": ev_ids_3,
            "frame_indices": fidxs_3,
            "world_ids": wids_3,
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
    wids_4 = [q_a.spec.meta.world_id, q_b.spec.meta.world_id]
    fidxs_4, src_4, mode_4 = _frames_and_sources_for_worlds(wids_4)
    samples.append(
        {
            "sample_id": "eqa_04_causal_attribution",
            "task_type": "causal_attribution",
            "evidence_mode": mode_4,
            "evidence_sources_by_world": src_4,
            "question": f"Which upstream disaster/intervention events caused the physical state changes in {q_b.spec.meta.world_id}?",
            "ground_truth_answer": {
                "upstream_events": [{"event_id": e.get("event_id"), "kind": e.get("kind"), "target_room_id": e.get("target_room_id")} for e in causal_events],
                "affected_rooms": d_ab["affected_rooms"],
                "causal_edges_count": len(causal_edges),
            },
            "evidence_ids": list(dict.fromkeys(ev_ids_4)),
            "frame_indices": fidxs_4,
            "world_ids": wids_4,
            "ground_truth_payload": {"causal_edges_sample": causal_edges[:12]},
        }
    )

    # ------------------------------------------------------------------
    # 5. Counterfactual Comparison (Branch A vs Branch B)
    # ------------------------------------------------------------------
    ev_ids_5 = list(dict.fromkeys(d_ab["affected_rooms"][:6] + [dd["opening_id"] for dd in d_ab.get("door_deltas", [])]))
    if not ev_ids_5:
        ev_ids_5 = [q_a.spec.structure.rooms[0].room_id]
    wids_5 = [q_a.spec.meta.world_id, q_b.spec.meta.world_id]
    fidxs_5, src_5, mode_5 = _frames_and_sources_for_worlds(wids_5)
    samples.append(
        {
            "sample_id": "eqa_05_counterfactual_comparison",
            "task_type": "counterfactual_comparison",
            "evidence_mode": mode_5,
            "evidence_sources_by_world": src_5,
            "question": f"Compare counterfactual branches {q_a.spec.meta.world_id} and {q_b.spec.meta.world_id}: what changed in room fields, doors, objects, and which rooms stayed unaffected?",
            "ground_truth_answer": {
                "affected_rooms": d_ab["affected_rooms"],
                "unaffected_rooms_count": len(d_ab["unaffected_rooms"]),
                "changed_object_count": d_ab["changed_object_count"],
                "field_deltas_by_room": d_ab["field_deltas_by_room"],
                "door_deltas": d_ab["door_deltas"],
                "elevator_deltas": d_ab["elevator_deltas"],
            },
            "evidence_ids": ev_ids_5,
            "frame_indices": fidxs_5,
            "world_ids": wids_5,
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
    frames: list[dict[str, Any]] | None = None,
    hdf5_path: str | Path | None = None,
    viewpoint_tol_m: float = 0.15,
    view_angle_tol_deg: float = 15.0,
    require_dual_channel: bool = True,
) -> dict[str, Any]:
    """Independently verify per-world entity traceability and trajectory frame/branch/viewpoint grounding."""
    entities_by_world: dict[str, set[str]] = {}
    branch_by_world: dict[str, str] = {}
    queries_by_world: dict[str, OfflineWorldQuery] = {}

    for wd in world_dirs:
        wd_p = Path(wd)
        q = OfflineWorldQuery(wd_p)
        wid = q.spec.meta.world_id
        queries_by_world[wid] = q
        bm_path = wd_p / "branch_meta.json"
        if bm_path.is_file():
            try:
                bm_meta = json.loads(bm_path.read_text(encoding="utf-8"))
                if bm_meta.get("branch_id"):
                    branch_by_world[wid] = str(bm_meta["branch_id"])
            except Exception:
                pass
        ents = entities_by_world.setdefault(wid, set())
        for r in q.spec.structure.rooms:
            ents.add(r.room_id)
            ents.add(f"floor_cutout:{r.room_id}")
        for o in q.spec.structure.openings:
            ents.add(o.opening_id)
        for e in getattr(q.spec.structure, "elevators", ()):
            ents.add(e.elevator_id)
        for obj in q.manifest.objects:
            ents.add(obj.object_id)
        if q.causal_manifest:
            for ev in q.causal_manifest.get("events", []):
                if "event_id" in ev:
                    ents.add(str(ev["event_id"]))
            for sc in q.causal_manifest.get("structural_changes", []):
                if "event_id" in sc:
                    ents.add(str(sc["event_id"]))

    frame_mismatches: list[dict[str, Any]] = []
    frame_records: list[dict[str, Any]] = []
    trajectory_load_failed = False
    if frames is not None or hdf5_path is not None:
        try:
            frame_records = _load_frame_records(
                frames=frames,
                hdf5_path=hdf5_path,
                validate_schema=True,
                require_dual_channel=require_dual_channel,
            )
        except (FileNotFoundError, ValueError, TypeError, KeyError, OSError) as exc:
            trajectory_load_failed = True
            frame_mismatches.append({"sample_id": "__trajectory__", "error": str(exc)})
    has_trajectory_input = (frames is not None or hdf5_path is not None) and not trajectory_load_failed
    effective_num_frames = len(frame_records) if has_trajectory_input else num_frames

    def _is_finite_vec3(v: Any) -> bool:
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            return False
        try:
            return all(math.isfinite(float(c)) for c in v)
        except (TypeError, ValueError):
            return False

    def _view_angle_deg(
        pose_a: list[float],
        lookat_a: list[float],
        pose_b: list[float],
        lookat_b: list[float],
    ) -> float | None:
        va = [float(lookat_a[i]) - float(pose_a[i]) for i in range(3)]
        vb = [float(lookat_b[i]) - float(pose_b[i]) for i in range(3)]
        na = math.sqrt(sum(c * c for c in va))
        nb = math.sqrt(sum(c * c for c in vb))
        if na < 1e-6 or nb < 1e-6:
            return None
        cos_t = max(-1.0, min(1.0, sum((va[i] / na) * (vb[i] / nb) for i in range(3))))
        return round(math.degrees(math.acos(cos_t)), 2)

    rows = [
        json.loads(line)
        for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    missing_refs: list[dict[str, Any]] = []
    seen_task_types: set[str] = set()
    seen_sample_ids: set[str] = set()
    bad_entity_rows: set[int] = set()
    bad_frame_rows: set[int] = set()
    frame_citing_samples = 0
    frame_matched_samples = 0
    has_raw_trajectory_arg = (frames is not None) or (hdf5_path is not None)

    for row_idx, row in enumerate(rows):
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            missing_refs.append({"sample_id": sid, "row_index": row_idx, "error": "invalid_sample_id"})
            bad_entity_rows.add(row_idx)
        elif sid in seen_sample_ids:
            missing_refs.append({"sample_id": sid, "row_index": row_idx, "error": "duplicate_sample_id"})
            bad_entity_rows.add(row_idx)
        else:
            seen_sample_ids.add(sid)

        tt = row.get("task_type")
        seen_task_types.add(str(tt))
        row_wids_raw = row.get("world_ids")
        row_wids = [str(w) for w in row_wids_raw] if isinstance(row_wids_raw, list) else []
        if not row_wids or any(not w.strip() for w in row_wids):
            missing_refs.append({"sample_id": sid, "error": "empty_world_ids"})
            bad_entity_rows.add(row_idx)
        allowed_entities: set[str] = set()
        for wid in row_wids:
            if wid not in entities_by_world:
                missing_refs.append({"sample_id": sid, "unknown_world_id": wid})
                bad_entity_rows.add(row_idx)
            else:
                allowed_entities |= entities_by_world[wid]

        ev_ids = row.get("evidence_ids") if isinstance(row.get("evidence_ids"), list) else []
        if not ev_ids:
            missing_refs.append({"sample_id": sid, "error": "empty_evidence_ids"})
            bad_entity_rows.add(row_idx)
        for eid in ev_ids:
            if str(eid) not in allowed_entities:
                missing_refs.append({"sample_id": sid, "unknown_evidence_id_for_world_ids": eid, "world_ids": row_wids})
                bad_entity_rows.add(row_idx)

        ev_mode = row.get("evidence_mode")
        if ev_mode not in VALID_EVIDENCE_MODES:
            frame_mismatches.append({"sample_id": sid, "error": "invalid_evidence_mode", "evidence_mode": ev_mode})
            bad_frame_rows.add(row_idx)

        raw_fidxs = row.get("frame_indices")
        if raw_fidxs is None and "frame_indices" not in row:
            fidxs: list[Any] = []
        elif not isinstance(raw_fidxs, list):
            frame_mismatches.append({"sample_id": sid, "error": "invalid_frame_indices_type", "frame_indices": raw_fidxs})
            bad_frame_rows.add(row_idx)
            fidxs = []
        else:
            fidxs = raw_fidxs

        gt_payload = row.get("ground_truth_payload")
        vis_payload = gt_payload.get("visibility") if isinstance(gt_payload, dict) else None
        vis_cam = vis_payload.get("cam_pose_xyz") if isinstance(vis_payload, dict) else None
        vis_lookat = vis_payload.get("lookat_xyz") if isinstance(vis_payload, dict) else None
        if tt == "occlusion_object_permanence":
            if (
                not isinstance(vis_payload, dict)
                or not _is_finite_vec3(vis_cam)
                or not _is_finite_vec3(vis_lookat)
                or _view_angle_deg(
                    [float(c) for c in vis_cam],
                    [float(c) for c in vis_lookat],
                    [float(c) for c in vis_cam],
                    [float(c) for c in vis_lookat],
                )
                is None
            ):
                frame_mismatches.append({"sample_id": sid, "error": "missing_visibility_ground_truth_viewpoint"})
                bad_frame_rows.add(row_idx)
            else:
                # Verify camera viewpoint actually lies inside a valid room of the cited world and matches claimed room (N06)
                vis_wid = row_wids[0] if row_wids else None
                q_vis = queries_by_world.get(vis_wid) if vis_wid else None
                if q_vis is not None:
                    actual_cam_room = q_vis.room_at(float(vis_cam[0]), float(vis_cam[1]), float(vis_cam[2]))
                    claimed_room = vis_payload.get("room_id")
                    q_text = str(row.get("question", ""))
                    if actual_cam_room is None:
                        frame_mismatches.append(
                            {
                                "sample_id": sid,
                                "error": "visibility_camera_outside_building",
                                "cam_pose_xyz": vis_cam,
                                "claimed_room_id": claimed_room,
                            }
                        )
                        bad_frame_rows.add(row_idx)
                        bad_entity_rows.add(row_idx)
                    elif claimed_room and str(claimed_room) != str(actual_cam_room):
                        frame_mismatches.append(
                            {
                                "sample_id": sid,
                                "error": "visibility_camera_room_mismatch",
                                "actual_room_id": actual_cam_room,
                                "claimed_room_id": claimed_room,
                            }
                        )
                        bad_frame_rows.add(row_idx)
                        bad_entity_rows.add(row_idx)
                    else:
                        # Also check if question text explicitly names a different room ("in <room_id> (")
                        for cand_rid in q_vis.rooms_by_id:
                            if f" in {cand_rid} (" in q_text and cand_rid != actual_cam_room:
                                frame_mismatches.append(
                                    {
                                        "sample_id": sid,
                                        "error": "visibility_question_room_mismatch",
                                        "question_room_id": cand_rid,
                                        "actual_room_id": actual_cam_room,
                                    }
                                )
                                bad_frame_rows.add(row_idx)
                                bad_entity_rows.add(row_idx)
                                break

        requires_frames = ev_mode in ("trajectory_grounded", "hybrid_trajectory_and_snapshot")
        if ev_mode == "trajectory_grounded" and not fidxs:
            frame_mismatches.append({"sample_id": sid, "error": "trajectory_grounded_without_frames"})
            bad_frame_rows.add(row_idx)
        elif ev_mode == "hybrid_trajectory_and_snapshot" and not fidxs:
            frame_mismatches.append({"sample_id": sid, "error": "hybrid_mode_without_frames"})
            bad_frame_rows.add(row_idx)
        elif ev_mode == "snapshot_grounded" and fidxs:
            frame_mismatches.append({"sample_id": sid, "error": "snapshot_grounded_with_frames", "frame_indices": fidxs})
            bad_frame_rows.add(row_idx)

        if requires_frames or bool(fidxs):
            frame_citing_samples += 1
            sample_frame_ok = (not trajectory_load_failed) and (row_idx not in bad_frame_rows)
            covered_frame_worlds: set[str] = set()
            valid_top_ints: set[int] = set()

            for fi in fidxs:
                if not _is_strict_int(fi):
                    frame_mismatches.append({"sample_id": sid, "error": "non_integer_frame_index", "frame_index": fi})
                    sample_frame_ok = False
                    bad_frame_rows.add(row_idx)
                    continue
                fi_i = int(fi)
                valid_top_ints.add(fi_i)
                if effective_num_frames is not None and not (0 <= fi_i < int(effective_num_frames)):
                    frame_mismatches.append({"sample_id": sid, "invalid_frame_index": fi_i})
                    sample_frame_ok = False
                    bad_frame_rows.add(row_idx)
                    continue
                if frame_records and 0 <= fi_i < len(frame_records):
                    fr = frame_records[fi_i]
                    ts_fr = fr.get("timestamp_s")
                    if not isinstance(ts_fr, (int, float)) or not math.isfinite(float(ts_fr)):
                        frame_mismatches.append(
                            {"sample_id": sid, "frame_index": fi_i, "error": "non_finite_frame_timestamp", "timestamp_s": ts_fr}
                        )
                        sample_frame_ok = False
                        bad_frame_rows.add(row_idx)

                    fwid = fr["world_id"]
                    if not fwid:
                        frame_mismatches.append(
                            {"sample_id": sid, "frame_index": fi_i, "error": "missing_frame_world_id"}
                        )
                        sample_frame_ok = False
                        bad_frame_rows.add(row_idx)
                    else:
                        covered_frame_worlds.add(fwid)
                        if fwid not in row_wids:
                            frame_mismatches.append(
                                {"sample_id": sid, "frame_index": fi_i, "frame_world_id": fwid, "expected_world_ids": row_wids}
                            )
                            sample_frame_ok = False
                            bad_frame_rows.add(row_idx)
                        exp_bid = branch_by_world.get(fwid)
                        if exp_bid:
                            if not fr["branch_id"]:
                                frame_mismatches.append(
                                    {"sample_id": sid, "frame_index": fi_i, "error": "missing_frame_branch_id", "expected_branch_id": exp_bid}
                                )
                                sample_frame_ok = False
                                bad_frame_rows.add(row_idx)
                            elif fr["branch_id"] != exp_bid:
                                frame_mismatches.append(
                                    {"sample_id": sid, "frame_index": fi_i, "frame_branch_id": fr["branch_id"], "expected_branch_id": exp_bid}
                                )
                                sample_frame_ok = False
                                bad_frame_rows.add(row_idx)

                    pose_ok = _is_finite_vec3(fr["cam_pose_xyz"])
                    if not pose_ok:
                        frame_mismatches.append(
                            {"sample_id": sid, "frame_index": fi_i, "error": "non_finite_frame_cam_pose", "frame_pose": fr["cam_pose_xyz"]}
                        )
                        sample_frame_ok = False
                        bad_frame_rows.add(row_idx)

                    if fr["lookat_xyz"] is None:
                        if vis_lookat is not None or hdf5_path is not None:
                            frame_mismatches.append(
                                {"sample_id": sid, "frame_index": fi_i, "error": "missing_frame_lookat_xyz"}
                            )
                            sample_frame_ok = False
                            bad_frame_rows.add(row_idx)
                    else:
                        if not _is_finite_vec3(fr["lookat_xyz"]):
                            frame_mismatches.append(
                                {"sample_id": sid, "frame_index": fi_i, "error": "non_finite_frame_lookat", "frame_lookat": fr["lookat_xyz"]}
                            )
                            sample_frame_ok = False
                            bad_frame_rows.add(row_idx)
                        elif pose_ok:
                            self_ang = _view_angle_deg(
                                fr["cam_pose_xyz"],
                                fr["lookat_xyz"],
                                fr["cam_pose_xyz"],
                                fr["lookat_xyz"],
                            )
                            if self_ang is None:
                                frame_mismatches.append(
                                    {
                                        "sample_id": sid,
                                        "frame_index": fi_i,
                                        "error": "degenerate_zero_view_direction",
                                        "frame_pose": fr["cam_pose_xyz"],
                                        "frame_lookat": fr["lookat_xyz"],
                                    }
                                )
                                sample_frame_ok = False
                                bad_frame_rows.add(row_idx)

                    if vis_cam is not None:
                        if not _is_finite_vec3(vis_cam):
                            frame_mismatches.append(
                                {"sample_id": sid, "frame_index": fi_i, "error": "non_finite_question_cam_pose", "question_pose": vis_cam}
                            )
                            sample_frame_ok = False
                            bad_frame_rows.add(row_idx)
                        elif pose_ok:
                            d_cam = math.dist(fr["cam_pose_xyz"], [float(v) for v in vis_cam])
                            if not math.isfinite(d_cam) or d_cam > viewpoint_tol_m:
                                frame_mismatches.append(
                                    {"sample_id": sid, "frame_index": fi_i, "viewpoint_error_m": round(d_cam, 4) if math.isfinite(d_cam) else None, "frame_pose": fr["cam_pose_xyz"], "question_pose": vis_cam}
                                )
                                sample_frame_ok = False
                                bad_frame_rows.add(row_idx)
                        if vis_lookat is not None:
                            if not _is_finite_vec3(vis_lookat):
                                frame_mismatches.append(
                                    {"sample_id": sid, "frame_index": fi_i, "error": "non_finite_question_lookat", "question_lookat": vis_lookat}
                                )
                                sample_frame_ok = False
                                bad_frame_rows.add(row_idx)
                            elif fr["lookat_xyz"] is not None and pose_ok and _is_finite_vec3(fr["lookat_xyz"]) and _is_finite_vec3(vis_cam):
                                ang_deg = _view_angle_deg(
                                    fr["cam_pose_xyz"],
                                    fr["lookat_xyz"],
                                    [float(v) for v in vis_cam],
                                    [float(v) for v in vis_lookat],
                                )
                                if ang_deg is not None and ang_deg > view_angle_tol_deg:
                                    frame_mismatches.append(
                                        {"sample_id": sid, "frame_index": fi_i, "view_angle_error_deg": ang_deg, "frame_lookat": fr["lookat_xyz"], "question_lookat": vis_lookat}
                                    )
                                    sample_frame_ok = False
                                    bad_frame_rows.add(row_idx)

            ev_sources = row.get("evidence_sources_by_world")
            if ev_mode == "hybrid_trajectory_and_snapshot" and ev_sources is None:
                frame_mismatches.append({"sample_id": sid, "error": "hybrid_mode_missing_evidence_sources_by_world"})
                sample_frame_ok = False
                bad_frame_rows.add(row_idx)
            elif ev_sources is not None:
                if not isinstance(ev_sources, dict):
                    frame_mismatches.append({"sample_id": sid, "error": "invalid_evidence_sources_by_world"})
                    sample_frame_ok = False
                    bad_frame_rows.add(row_idx)
                else:
                    missing_ev_worlds = [w for w in row_wids if w not in ev_sources]
                    if missing_ev_worlds:
                        frame_mismatches.append(
                            {
                                "sample_id": sid,
                                "error": "evidence_sources_missing_world_ids",
                                "missing_world_ids": missing_ev_worlds,
                            }
                        )
                        sample_frame_ok = False
                        bad_frame_rows.add(row_idx)
                    declared_union: set[int] = set()
                    seen_modes: set[str] = set()
                    for swid, sinfo in ev_sources.items():
                        if str(swid) not in row_wids:
                            frame_mismatches.append(
                                {"sample_id": sid, "error": "evidence_source_unknown_world_id", "world_id": swid}
                            )
                            sample_frame_ok = False
                            bad_frame_rows.add(row_idx)
                            continue
                        if not isinstance(sinfo, dict):
                            frame_mismatches.append(
                                {"sample_id": sid, "error": "invalid_evidence_source_entry", "world_id": swid}
                            )
                            sample_frame_ok = False
                            bad_frame_rows.add(row_idx)
                            continue
                        smode = sinfo.get("mode")
                        sub_fidxs = sinfo.get("frame_indices")
                        if not isinstance(sub_fidxs, list):
                            frame_mismatches.append(
                                {"sample_id": sid, "error": "invalid_evidence_source_frame_indices", "world_id": swid}
                            )
                            sample_frame_ok = False
                            bad_frame_rows.add(row_idx)
                            continue
                        if smode == "trajectory_frames":
                            seen_modes.add("trajectory_frames")
                            if not sub_fidxs:
                                frame_mismatches.append(
                                    {"sample_id": sid, "error": "declared_trajectory_world_empty_frames", "world_id": swid}
                                )
                                sample_frame_ok = False
                                bad_frame_rows.add(row_idx)
                            for sfi_raw in sub_fidxs:
                                if not _is_strict_int(sfi_raw):
                                    frame_mismatches.append(
                                        {"sample_id": sid, "error": "non_integer_frame_index", "world_id": swid, "frame_index": sfi_raw}
                                    )
                                    sample_frame_ok = False
                                    bad_frame_rows.add(row_idx)
                                    continue
                                sfi = int(sfi_raw)
                                declared_union.add(sfi)
                                if has_trajectory_input:
                                    if not (0 <= sfi < len(frame_records)):
                                        frame_mismatches.append(
                                            {"sample_id": sid, "error": "evidence_source_invalid_frame_index", "world_id": swid, "frame_index": sfi}
                                        )
                                        sample_frame_ok = False
                                        bad_frame_rows.add(row_idx)
                                        continue
                                    sfr = frame_records[sfi]
                                    if sfr["world_id"] != str(swid):
                                        frame_mismatches.append(
                                            {
                                                "sample_id": sid,
                                                "error": "evidence_source_world_frame_mismatch",
                                                "declared_world_id": swid,
                                                "frame_index": sfi,
                                                "actual_frame_world_id": sfr["world_id"],
                                            }
                                        )
                                        sample_frame_ok = False
                                        bad_frame_rows.add(row_idx)
                                    exp_sbid = branch_by_world.get(str(swid))
                                    if exp_sbid and sfr["branch_id"] != exp_sbid:
                                        frame_mismatches.append(
                                            {
                                                "sample_id": sid,
                                                "error": "evidence_source_branch_mismatch",
                                                "declared_world_id": swid,
                                                "frame_index": sfi,
                                                "frame_branch_id": sfr["branch_id"],
                                                "expected_branch_id": exp_sbid,
                                            }
                                        )
                                        sample_frame_ok = False
                                        bad_frame_rows.add(row_idx)
                        elif smode == "world_snapshot":
                            seen_modes.add("world_snapshot")
                            if sub_fidxs:
                                frame_mismatches.append(
                                    {"sample_id": sid, "error": "world_snapshot_has_frame_indices", "world_id": swid, "frame_indices": sub_fidxs}
                                )
                                sample_frame_ok = False
                                bad_frame_rows.add(row_idx)
                        else:
                            frame_mismatches.append(
                                {"sample_id": sid, "error": "unknown_evidence_source_mode", "world_id": swid, "mode": smode}
                            )
                            sample_frame_ok = False
                            bad_frame_rows.add(row_idx)
                    if declared_union != valid_top_ints:
                        frame_mismatches.append(
                            {
                                "sample_id": sid,
                                "error": "evidence_source_frame_union_mismatch",
                                "declared_union": sorted(declared_union),
                                "top_level_frame_indices": sorted(valid_top_ints),
                            }
                        )
                        sample_frame_ok = False
                        bad_frame_rows.add(row_idx)
                    if ev_mode == "hybrid_trajectory_and_snapshot" and seen_modes != {"trajectory_frames", "world_snapshot"}:
                        frame_mismatches.append(
                            {
                                "sample_id": sid,
                                "error": "hybrid_mode_missing_trajectory_or_snapshot_source",
                                "seen_modes": sorted(seen_modes),
                            }
                        )
                        sample_frame_ok = False
                        bad_frame_rows.add(row_idx)
                    elif ev_mode == "trajectory_grounded" and seen_modes and seen_modes != {"trajectory_frames"}:
                        frame_mismatches.append(
                            {
                                "sample_id": sid,
                                "error": "trajectory_grounded_non_trajectory_source",
                                "seen_modes": sorted(seen_modes),
                            }
                        )
                        sample_frame_ok = False
                        bad_frame_rows.add(row_idx)
                    elif ev_mode == "snapshot_grounded" and seen_modes and seen_modes != {"world_snapshot"}:
                        frame_mismatches.append(
                            {
                                "sample_id": sid,
                                "error": "snapshot_grounded_non_snapshot_source",
                                "seen_modes": sorted(seen_modes),
                            }
                        )
                        sample_frame_ok = False
                        bad_frame_rows.add(row_idx)

            if has_trajectory_input and ev_mode == "trajectory_grounded" and len(row_wids) > 1:
                uncovered = [w for w in row_wids if w not in covered_frame_worlds]
                if uncovered:
                    frame_mismatches.append(
                        {"sample_id": sid, "error": "trajectory_grounded_missing_world_frames", "uncovered_world_ids": uncovered}
                    )
                    sample_frame_ok = False
                    bad_frame_rows.add(row_idx)

            if sample_frame_ok:
                frame_matched_samples += 1
        else:
            ev_sources = row.get("evidence_sources_by_world")
            if isinstance(ev_sources, dict):
                for swid, sinfo in ev_sources.items():
                    if isinstance(sinfo, dict) and (sinfo.get("mode") != "world_snapshot" or sinfo.get("frame_indices")):
                        frame_mismatches.append(
                            {
                                "sample_id": sid,
                                "error": "snapshot_row_has_nonempty_evidence_source_frames",
                                "world_id": swid,
                                "entry": sinfo,
                            }
                        )
                        bad_frame_rows.add(row_idx)

    if has_raw_trajectory_arg and not trajectory_load_failed and frame_citing_samples == 0:
        frame_mismatches.append({"sample_id": "__trajectory__", "error": "trajectory_provided_but_zero_frames_cited"})

    missing_task_types = sorted(set(EQA_TASK_TYPES) - seen_task_types)
    entity_rate = round((len(rows) - len(bad_entity_rows)) / max(1, len(rows)), 4)
    if trajectory_load_failed or (has_raw_trajectory_arg and frame_citing_samples == 0):
        frame_rate: float | None = 0.0
        frame_checked = True
    elif has_trajectory_input and frame_citing_samples > 0:
        frame_rate = round(frame_matched_samples / frame_citing_samples, 4)
        frame_checked = True
    elif frame_citing_samples > 0 and bad_frame_rows:
        frame_rate = round(frame_matched_samples / frame_citing_samples, 4)
        frame_checked = True
    else:
        frame_rate = None
        frame_checked = False

    combined_bad = bad_entity_rows | bad_frame_rows
    if trajectory_load_failed or (has_raw_trajectory_arg and frame_citing_samples == 0):
        traceability_rate = 0.0
    else:
        traceability_rate = round((len(rows) - len(combined_bad)) / max(1, len(rows)), 4)

    return {
        "jsonl_path": str(jsonl_path),
        "sample_count": len(rows),
        "task_types_covered": sorted(seen_task_types),
        "missing_task_types": missing_task_types,
        "entity_traceability_rate": entity_rate,
        "frame_grounding_checked": frame_checked,
        "frame_grounding_rate": frame_rate,
        "frame_citing_samples": frame_citing_samples,
        "traceability_rate": traceability_rate,
        "missing_refs": missing_refs,
        "frame_mismatches": frame_mismatches,
        "passed": (
            not trajectory_load_failed
            and len(missing_refs) == 0
            and len(frame_mismatches) == 0
            and len(missing_task_types) == 0
            and len(rows) >= 5
        ),
    }
