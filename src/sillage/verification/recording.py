"""Physical timestamps, pose restoration, sensor calibration and data quality."""

import json
import math
import numpy as np
from sillage.runtime.sensors import world_rays


def check_queries(env):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    root = "/World/CompiledWorld" if env.adapter else "/World"
    check = UsdGeom.XformCache(Usd.TimeCode.Default())
    errors = {}
    rot_errors_deg = {}
    scale_errors = {}
    dynamic = {}
    for item in env.query.objects():
        prim = env.stage.GetPrimAtPath(item.prim_path.replace("/World/", root + "/", 1))
        authored = check.GetLocalToWorldTransform(prim)
        q_mat = env.query.pose(item.object_id)
        p = authored.ExtractTranslation()
        q = q_mat.ExtractTranslation()
        expected_rot = authored.ExtractRotationQuat().GetNormalized()
        expected_scale = tuple(authored.GetRow3(i).GetLength() for i in range(3))
        is_live_rigid = bool(
            env.adapter
            and prim.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
            is not False
        )
        if is_live_rigid:
            # Fabric/PhysX may hold newer transforms than the USD stage. Report that lag separately
            # and validate position, orientation, and scale preservation against a direct PhysX read.
            from sillage.runtime.world_state import tensor_view

            dynamic[item.object_id] = math.dist(p, q)
            raw = tensor_view(env, str(prim.GetPath())).get_transforms()[0].cpu().tolist()
            p = raw[:3]
            expected_rot = Gf.Quatd(raw[6], Gf.Vec3d(*raw[3:6])).GetNormalized()
        errors[item.object_id] = math.dist(p, q)
        q_rot = q_mat.ExtractRotationQuat().GetNormalized()
        dot = abs(
            expected_rot.GetReal() * q_rot.GetReal()
            + Gf.Dot(expected_rot.GetImaginary(), q_rot.GetImaginary())
        )
        rot_errors_deg[item.object_id] = math.degrees(
            2.0 * math.acos(min(1.0, max(0.0, dot)))
        )
        q_scale = tuple(q_mat.GetRow3(i).GetLength() for i in range(3))
        scale_errors[item.object_id] = max(
            abs(a - b) for a, b in zip(expected_scale, q_scale)
        )
    return dict(
        objects=len(errors),
        max_error_m=max(errors.values(), default=0.0),
        max_rot_error_deg=max(rot_errors_deg.values(), default=0.0),
        max_scale_error=max(scale_errors.values(), default=0.0),
        dynamic=len(dynamic),
        max_stage_lag_m=max(dynamic.values(), default=0.0),
    )


def restore_check(env, snapshot, expected):
    env.restore(snapshot)
    from sillage.runtime.world_state import capture_bodies

    current = env.adapter.telemetry()
    bodies = capture_bodies(env)
    if bodies.keys() != snapshot.transforms.keys():
        raise ValueError("Body set changed")

    def maximum(key, n):
        return max(
            (
                math.dist(row[key][:n], snapshot.transforms[path][key][:n])
                for path, row in bodies.items()
            ),
            default=0.0,
        )

    return dict(
        tick=env.clock.tick,
        dynamic_bodies=len(bodies),
        body_error_m=maximum("pose", 3),
        velocity_error=maximum("velocity", 6),
        robot_error_m=math.dist(current.root_pos_w, expected.root_pos_w),
        clock_error_s=abs(env.clock.seconds - current.sim_time_s),
        query=check_queries(env),
    )


def audit_streams(directory):
    import h5py

    path = directory / "streams.h5"
    with h5py.File(path, "r") as f:
        metadata = json.loads(f.attrs["metadata"])
        p, c = f["policy"], f["camera"]
        n = len(p["tick"])
        step = metadata["policy_dt"]
        obs_dim = int(metadata.get("obs_dim", metadata.get("schema", {}).get("observation_dim", 265)))
        act_dim = int(metadata.get("action_dim", metadata.get("schema", {}).get("action_dim", 16)))
        stride = int(metadata.get("record_stride", 2))
        decimation = int(metadata.get("decimation", 4))
        cam_offset = tuple(metadata.get("camera_offset", (0.34, 0.0, 0.13)))
        assert_shape = (n, obs_dim), (n, act_dim)
        if (p["observation"].shape, p["action"].shape) != assert_shape:
            raise ValueError(f"Policy dimensions mismatch: expected {assert_shape}")
        if not np.array_equal(p["tick"][:], np.arange(1, n + 1)):
            raise ValueError("Policy drop")
        if not np.array_equal(c["tick"][:], np.arange(stride, n + 1, stride)):
            raise ValueError("RGB-D drop")
        for k, ds in p.items():
            if not np.isfinite(ds[:]).all():
                raise ValueError(f"Nonfinite policy field {k}")
        poses = p["pose"][:][c["tick"][:] - 1]
        offset = calibration_error(poses, c["position"][:], offset=cam_offset)
        if offset > 0.01:
            raise ValueError(f"RGB-D camera extrinsic error {offset:.3f} m")
        colors = []
        missing = []
        distances = []
        for i in range(0, len(c["tick"]), 25):
            depth = c["depth"][i]
            valid = c["valid"][i]
            if not np.array_equal(valid, np.isfinite(depth) & (depth > 0)):
                raise ValueError("Depth mask")
            k = c["intrinsics"][i]
            xyz = (
                c["position"][i]
                + world_rays(depth.shape, k, c["quat_ros"][i])[valid]
                * depth[valid, None]
            )
            if not len(xyz) or not np.all(np.isfinite(xyz)):
                raise ValueError("Invalid backprojection")
            distances.append(
                float(np.median(np.linalg.norm(xyz - c["position"][i], axis=-1)))
            )
            missing.append(float(1 - valid.mean()))
            colors.append(float(c["rgb"][i].mean()))
        result = dict(
            max_camera_error_m=offset,
            seconds=n * step,
            bytes=path.stat().st_size,
            samples=len(colors),
            mean_rgb=float(np.mean(colors)),
            mean_missing=float(np.mean(missing)),
            median_range_m=float(np.median(distances)),
            final_position=p["pose"][-1, :3].tolist(),
            command_rmse=np.sqrt(
                np.mean((p["command"][:, :2] - p["linear"][:, :2]) ** 2, axis=0)
            ).tolist(),
        )
        if "physics" in f:
            sub = f["physics"]
            if not np.array_equal(sub["tick"][:], np.arange(1, decimation * n + 1)):
                raise ValueError("Substep gap")
            pe = np.linalg.norm(
                sub["pose_xyzw"][decimation - 1 :: decimation, :3] - p["pose"][:, :3],
                axis=1,
            )
            sub_q = sub["pose_xyzw"][decimation - 1 :: decimation, 3:]
            # Convert physics xyzw to policy wxyz for orientation consistency check
            sub_wxyz = np.concatenate([sub_q[:, 3:4], sub_q[:, :3]], axis=1)
            pol_wxyz = p["pose"][:, 3:]
            q_dot = np.clip(np.abs(np.sum(sub_wxyz * pol_wxyz, axis=1)), 0.0, 1.0)
            q_deg = np.rad2deg(2.0 * np.arccos(q_dot))
            qe = np.max(np.abs(sub["joint_pos"][decimation - 1 :: decimation] - p["joint_pos"][:]))
            if (
                not np.isfinite(pe).all()
                or not np.isfinite(q_deg).all()
                or not np.isfinite(qe)
                or pe.max() > 0.001
                or q_deg.max() > 0.5
                or qe > 0.001
            ):
                raise ValueError(
                    f"Physics/policy timing mismatch: pos={pe.max()}, rot_deg={q_deg.max()}, joint={qe}"
                )
            result.update(
                substeps=decimation * n,
                substep_position_error_m=float(pe.max()),
                substep_rot_error_deg=float(q_deg.max()),
                substep_joint_error=float(qe),
            )
        if "bodies" in f:
            group = f["bodies"]
            if not np.array_equal(group["tick"][:], np.arange(0, n + 1, stride)):
                raise ValueError("Body stream misaligned")
            poses = group["pose_xyzw"][:]
            if (
                not np.isfinite(poses).all()
                or not np.isfinite(group["velocity"][:]).all()
            ):
                raise ValueError("Invalid body state")
            result["body_motion"] = {}
            for j, name in enumerate(json.loads(f.attrs["body_paths"])):
                positions = poses[:, j, :3]
                quats = poses[:, j, 3:].astype(float)
                quats /= np.linalg.norm(quats, axis=1, keepdims=True)
                angles = 2 * np.arccos(np.clip(abs(quats @ quats[0]), 0, 1))
                result["body_motion"][name] = dict(
                    peak_m=float(
                        np.linalg.norm(positions - positions[0], axis=-1).max()
                    ),
                    peak_deg=float(np.rad2deg(angles.max())),
                )
        if "contact_history" in p:
            result.update(
                contact_samples=n * 4,
                peak_contact_n=float(
                    np.max(np.linalg.norm(p["contact_history"][:], axis=-1))
                ),
            )
        return result


def interventions(directory):
    """Compare the raw RTX image and perturbed sensor readout on identical frames."""
    import h5py

    with h5py.File(directory / "streams.h5", "r") as f:
        p, c = f["policy"], f["camera"]
        stats = []
        for i in range(len(c["tick"])):
            raw = c["raw_rgb"][i].astype(np.float32)
            rgb = c["rgb"][i].astype(np.float32)
            d = c["depth"][i]
            src = c["raw_depth"][i]
            finite = np.isfinite(src) & (src > 0)
            valid = finite & c["valid"][i]
            delta = np.abs(rgb - raw)
            stats.append(
                (
                    raw.mean(),
                    rgb.mean(),
                    rgb.std(),
                    delta.mean(),
                    (delta.max(-1) > 2).mean(),
                    float(np.mean(np.abs(d[valid] - src[valid]))) if valid.any() else 0,
                    (finite & ~valid).sum() / max(1, finite.sum()),
                )
            )
        names = [
            "raw_rgb",
            "rgb",
            "contrast",
            "rgb_mae",
            "changed_fraction",
            "depth_mae",
            "dropped_fraction",
        ]
        result = dict(zip(names, map(float, np.mean(stats, axis=0))))
        result["peak_lateral_mps"] = float(np.max(np.abs(p["linear"][:, 1])))
        if "wheel_bottom_vxy" in p:
            speed = np.linalg.norm(p["wheel_bottom_vxy"][:], axis=-1)
            contact = p["wheel_contact_n"][:] > 1
            mask = contact & p["on_patch"][:]
            result["wheel_contacts_on_patch"] = int(mask.sum())
            result["mean_contact_slip_mps"] = (
                float(np.mean(speed[contact])) if contact.any() else None
            )
            result["patch_slip_mps"] = (
                float(np.mean(speed[mask])) if mask.any() else None
            )
    return result


def calibration_error(poses, positions, offset=(0.34, 0.0, 0.13)):
    """Compare every RGB-D origin with the independently logged S10 pose and rigid mount."""
    q = poses[:, 3:]
    t = 2 * np.cross(q[:, 1:], offset)
    expected = poses[:, :3] + offset + q[:, 0:1] * t + np.cross(q[:, 1:], t)
    error = np.linalg.norm(positions - expected, axis=-1)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite calibration")
    return float(error.max())
