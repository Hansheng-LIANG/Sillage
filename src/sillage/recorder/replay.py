"""Read aligned samples; supports both legacy S10 streams and generalized multi-agent streams."""

import h5py
import json


def _iter_leaf_streams(group, prefix=""):
    """Yield (stream_name, h5py.Group) for every recorded stream group containing a `tick` dataset."""
    for name, item in group.items():
        if not isinstance(item, h5py.Group):
            continue
        full = f"{prefix}/{name}" if prefix else name
        if "tick" in item:
            yield full, item
        else:
            yield from _iter_leaf_streams(item, full)


def _resolve_agent_group(f, agent_id=None):
    if agent_id is not None and f"agents/{agent_id}" in f:
        return f[f"agents/{agent_id}"]
    if "policy" in f:
        return f["policy"]
    if "agents" in f:
        names = sorted(f["agents"].keys())
        if names:
            return f["agents"][names[0]]
    raise KeyError("No policy or agents/<id> stream found")


def _resolve_camera_group(f, camera_id=None):
    if camera_id is not None and f"cameras/{camera_id}" in f:
        return f[f"cameras/{camera_id}"]
    if "camera" in f:
        return f["camera"]
    if "cameras" in f:
        names = sorted(f["cameras"].keys())
        if names:
            return f["cameras"][names[0]]
    raise KeyError("No camera or cameras/<id> stream found")


def frames(path, agent_id=None, camera_id=None):
    with h5py.File(path, "r") as f:
        agent = _resolve_agent_group(f, agent_id=agent_id)
        by_tick = {
            int(t): i for i, t in enumerate(agent["tick"][: agent.attrs["count"]])
        }
        camera = _resolve_camera_group(f, camera_id=camera_id)
        for i, t in enumerate(camera["tick"][: camera.attrs["count"]]):
            yield (
                {k: v[by_tick[int(t)]] for k, v in agent.items()},
                {k: v[i] for k, v in camera.items()},
            )


def validate(path):
    import numpy as np

    with h5py.File(path, "r") as f:
        if not f.attrs["closed_cleanly"]:
            raise ValueError("Interrupted run")
        result = {"metadata": json.loads(f.attrs["metadata"])}
        decimation = int(result["metadata"].get("decimation", 4))
        leaf_streams = dict(_iter_leaf_streams(f))
        for name, group in leaf_streams.items():
            ticks = group["tick"][:]
            if (
                group.attrs["count"] != len(ticks)
                or not len(ticks)
                or any(len(v) != len(ticks) for v in group.values())
            ):
                raise ValueError(name)
            if np.any(np.diff(ticks) <= 0) or len(set(np.diff(ticks))) > 1:
                raise ValueError("Irregular tick spacing")
            result[name] = len(ticks)
        primary_ticks = None
        if "policy" in leaf_streams:
            pticks = leaf_streams["policy"]["tick"][:]
            if int(pticks[0]) != 1 or (len(pticks) > 1 and int(pticks[1] - pticks[0]) != 1):
                raise ValueError("Policy clock mismatch")
            primary_ticks = pticks
        else:
            agent_keys = [k for k in leaf_streams if k.startswith("agents/")]
            if agent_keys:
                aticks = leaf_streams[agent_keys[0]]["tick"][:]
                if int(aticks[0]) != 1 or (len(aticks) > 1 and int(aticks[1] - aticks[0]) != 1):
                    raise ValueError("Agent clock mismatch")
                primary_ticks = aticks
        if "physics" in leaf_streams and "policy" in leaf_streams:
            if (
                result["physics"] != decimation * result["policy"]
                or leaf_streams["physics"]["tick"][0] != 1
                or leaf_streams["physics"]["tick"][-1] != result["physics"]
            ):
                raise ValueError("Physics clock mismatch")
        for cam_key in [k for k in leaf_streams if k == "camera" or k.startswith("cameras/")]:
            if primary_ticks is not None and not np.isin(leaf_streams[cam_key]["tick"][:], primary_ticks).all():
                raise ValueError("Unmatched camera tick")
        return result


def physical_replay(env, path, from_tick=0, to_tick=None):
    """Re-execute recorded actions through the physics engine, reporting measured divergence."""
    import numpy as np

    if env.clock.tick != from_tick:
        raise ValueError("Reset or load the matching snapshot first")
    robot = env.adapter
    if not robot:
        raise ValueError("Requires an embodiment")
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["metadata"])
        from pathlib import Path

        if (
            not meta.get("world_path")
            or Path(meta["world_path"]).resolve() != env.directory.resolve()
        ):
            raise ValueError("World build mismatch")
        if meta["world"] != env.spec.meta.world_id or meta.get("checkpoint") != str(
            robot.checkpoint
        ):
            raise ValueError("Recording belongs to a different world or adapter")
        p = _resolve_agent_group(f, agent_id=robot.agent_id)
        end_tick = len(p["tick"]) if to_tick is None else min(len(p["tick"]), to_tick)
        for i in range(from_tick, end_tick):
            if int(p["tick"][i]) != env.clock.tick + 1:
                raise ValueError("Unexpected replay tick")
            from sillage.runtime.embodiments.base import HighLevelCommand

            if "action" in p:
                robot.override_action = p["action"][i]
            try:
                state, _ = env.step(HighLevelCommand(*p["command"][i]))
            finally:
                robot.override_action = None
            if robot.done:
                raise RuntimeError(f"Terminated at tick {env.clock.tick}")
            yield dict(
                tick=env.clock.tick,
                position_error_m=float(
                    np.linalg.norm(np.asarray(state.root_pos_w) - p["pose"][i, :3])
                ),
            )
