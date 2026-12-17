"""Restore the recorded midpoint before every intervention."""

import json
import math
import numpy as np
from sillage.specs.scenario import EventSpec
from sillage.specs.world_spec import SmokeDustZoneSpec
from sillage.runtime.embodiments.base import HighLevelCommand
from sillage.runtime.sensors import world_rays


def branches(env, mid, streams_or_path, out):
    import h5py
    from pathlib import Path

    robot = env.adapter

    def cpu(t):
        return t[0].detach().cpu().numpy()

    own_file = None
    if isinstance(streams_or_path, (str, Path)):
        own_file = h5py.File(streams_or_path, "r")
        h5 = own_file
    else:
        h5 = streams_or_path.file
    try:
        p = h5["policy"]
        p_ticks = p["tick"][:]
        p_pose = p["pose"][:]
        p_action = p["action"][:]
        p_command = p["command"][:]
    finally:
        if own_file is not None:
            own_file.close()

    xyz = p_pose[mid.tick - 1, :3]
    room = env.query.room_at(float(xyz[0]), float(xyz[1]), float(xyz[2]))
    if room is None:
        room = min(
            env.spec.structure.rooms,
            key=lambda r: abs(r.elevation_z - float(xyz[2]))
            + math.hypot(
                (r.bounds_xy[0][0] + r.bounds_xy[1][0]) * 0.5 - float(xyz[0]),
                (r.bounds_xy[0][1] + r.bounds_xy[1][1]) * 0.5 - float(xyz[1]),
            ),
        ).room_id
    report = {}
    for key in ("control", "light", "smoke", "force", "force_closed"):
        env.restore(mid)
        effect = zone = None
        cfg = {
            "branch": key,
            "from_tick": mid.tick,
            "fixed_action": key != "force_closed",
        }
        if key == "light":
            e = EventSpec(
                event_id=key, action="light", target=room, value=0.1, duration=30
            )
            cfg["event"] = e.model_dump()
            effect = env.apply_event(e)
            cfg["readback"] = effect.observed
        elif key == "smoke":
            zone = SmokeDustZoneSpec(
                zone_id="fork",
                center_xyz=tuple(float(v) for v in xyz),
                scale_xyz=(10, 10, 4),
                density=0.85,
            )
            cfg["zone"] = zone.model_dump()
            env.engine.smoke.zones.append(zone)
        elif key.startswith("force"):
            e = EventSpec(
                event_id=key,
                action="force",
                target="base",
                value=(0.0, 35.0, 0.0),
                duration=0.3,
            )
            cfg["event"] = e.model_dump()
            effect = env.apply_event(e)
        errors = []
        rgb_means = []
        valids = []
        sensor_event_ticks = 0
        wrench_ticks = 0
        try:
            with (out / (key + ".jsonl")).open("x") as f:
                f.write(json.dumps(cfg) + "\n")
                for i in range(mid.tick, len(p_ticks)):
                    robot.override_action = (
                        p_action[i] if cfg["fixed_action"] else None
                    )
                    state, _ = env.step(HighLevelCommand(*p_command[i]))
                    if robot.done:
                        cfg["terminated"] = i + 1
                        break
                    delta = math.dist(state.root_pos_w, p_pose[i, :3])
                    errors.append(delta)
                    if env.engine.physics.writes:
                        wrench_ticks += 1
                    row = dict(
                        tick=i + 1,
                        xyz=state.root_pos_w,
                        error_m=delta,
                        wrenches=env.engine.physics.writes,
                    )
                    need_cam = (i + 1) % 10 == 0 or (i + 1) in (
                        mid.tick + 10,
                        len(p_ticks),
                    )
                    if need_cam:
                        cam = robot.camera.data
                        raw = cpu(cam.output["rgb"])[..., :3]
                        dep = cpu(cam.output["distance_to_image_plane"]).squeeze(-1)
                        rays = world_rays(
                            dep.shape, cpu(cam.intrinsic_matrices), cpu(cam.quat_w_ros)
                        )
                        axis = rays[dep.shape[0] // 2, dep.shape[1] // 2]
                        rgb, depth, events = env.engine.process_fpv_sensors(
                            raw, dep, cpu(cam.pos_w), math.atan2(axis[1], axis[0]), rays
                        )
                        rgb_m = float(np.mean(rgb))
                        val_m = float(np.mean(np.isfinite(depth) & (depth > 0)))
                        rgb_means.append(rgb_m)
                        valids.append(val_m)
                        if events:
                            sensor_event_ticks += 1
                        row.update(
                            rgb_mean=rgb_m,
                            valid=val_m,
                            sensor_events=events,
                        )
                        if i + 1 in (mid.tick + 10, len(p_ticks)):
                            np.savez_compressed(
                                out / f"{key}_{i + 1}.npz", rgb=rgb, depth=depth
                            )
                    f.write(json.dumps(row) + "\n")
        finally:
            robot.override_action = None
            if effect:
                effect.undo()
            if zone and zone in env.engine.smoke.zones:
                env.engine.smoke.zones.remove(zone)
        report[key] = dict(
            **cfg,
            steps=len(errors),
            peak_m=max(errors, default=None),
            mean_rgb=float(np.mean(rgb_means)) if rgb_means else None,
            mean_valid=float(np.mean(valids)) if valids else None,
            sensor_event_ticks=sensor_event_ticks,
            wrench_ticks=wrench_ticks,
            errors_m={
                s: errors[s * 50 - 1] for s in [1, 5, 15, 30] if len(errors) >= s * 50
            },
        )
        (out / "branches.json").write_text(json.dumps(report, indent=2))
    return report
