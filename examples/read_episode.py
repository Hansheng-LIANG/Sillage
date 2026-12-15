"""Read any completed WorldEnv episode (S10, diff_drive, free_camera, or world-only) without Kit."""

import argparse
import json
from pathlib import Path

import h5py
import yaml


def rows(path):
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _agent_group(f, agent_id=None):
    if agent_id and f"agents/{agent_id}" in f:
        return f"agents/{agent_id}", f[f"agents/{agent_id}"]
    if "policy" in f:
        return "policy", f["policy"]
    if "agents" in f:
        keys = sorted(f["agents"].keys())
        if keys:
            return f"agents/{keys[0]}", f["agents"][keys[0]]
    return None, None


def _camera_group(f, camera_id=None):
    if camera_id and f"cameras/{camera_id}" in f:
        return f"cameras/{camera_id}", f[f"cameras/{camera_id}"]
    if "camera" in f:
        return "camera", f["camera"]
    if "cameras" in f:
        keys = sorted(f["cameras"].keys())
        if keys:
            return f"cameras/{keys[0]}", f["cameras"][keys[0]]
    return None, None


def read(directory, seconds, world=None, agent_id=None, camera_id=None):
    directory = Path(directory)
    with h5py.File(directory / "streams.h5", "r") as f:
        if not f.attrs["closed_cleanly"]:
            raise ValueError("Interrupted episode")
        meta = json.loads(f.attrs["metadata"])
        root = Path(world) if world else Path(meta["world_path"])
        manifest = json.loads((root / "world_manifest.json").read_text())
        if (
            root.name != Path(meta["world_path"]).name
            or manifest["world_id"] != meta["world"]
        ):
            raise ValueError("Incorrect world")

        dt = float(meta.get("policy_dt") or (1.0 / meta.get("control_hz", 50.0)))
        agent_key, ag = _agent_group(f, agent_id=agent_id)
        if ag is None:
            raise ValueError("No policy or agents/<id> stream found")
        tick = int(seconds / dt + 1e-7)
        if tick < 1 or seconds > len(ag["tick"]) * dt + 1e-7:
            raise ValueError("Outside agent stream")

        def sample(group):
            if len(group["tick"]) != group.attrs["count"]:
                raise ValueError("Corrupted stream length")
            return int(group["tick"][:].searchsorted(tick, side="right")) - 1

        i = sample(ag)
        cam_key, cg = _camera_group(f, camera_id=camera_id)
        exposure = int(cg["tick"][sample(cg)]) if cg is not None and sample(cg) >= 0 else None
        xyz = ag["pose"][i, :3].tolist()

        rooms = yaml.safe_load((root / "world_spec.yaml").read_text())["structure"]["rooms"]

        def room(pos):
            x, y, z = pos
            for r in rooms:
                (a, b), (c, d) = r["bounds_xy"]
                if a <= x <= c and b <= y <= d and 0 <= z - r.get("elevation_z", 0) < 3.5:
                    return r["room_id"]
            return None

        live = {}
        body_group = f["world/bodies"] if "world/bodies" in f else (f.get("bodies", None))
        if body_group is not None:
            idx = sample(body_group)
            if idx >= 0:
                for path, pose in zip(
                    json.loads(f.attrs["body_paths"]), body_group["pose_xyzw"][idx]
                ):
                    live[path.replace("/World/CompiledWorld/", "/World/")] = pose[:3].tolist()

        objects = {}
        for o in manifest["objects"]:
            pos = live.get(o["prim_path"], o["pose_xyz"])
            objects[o["object_id"]] = {
                "xyz": pos,
                "room": room(pos),
                "authored_support": o["attributes"].get("supported_by"),
            }

        visible = None
        events = []
        for row in rows(directory / "events.jsonl"):
            if row.get("tick") == exposure and "visible" in row:
                visible = row["visible"]
            if row.get("tick") == tick and "instances" not in row:
                events.append(row)

        return {
            "world": meta["world"],
            "agent_stream": agent_key,
            "camera_stream": cam_key,
            "policy_tick": tick,
            "robot_xyz": xyz,
            "room": room(xyz),
            "objects": objects,
            "camera_tick": exposure,
            "visible_pixels": visible,
            "occlusion": None,
            "events": events,
            "contacts": [
                r
                for r in rows(directory / "contacts.jsonl")
                if r.get("policy_tick") == tick or r.get("tick") == tick
            ],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument("seconds", type=float, nargs="?")
    p.add_argument("--world", type=Path)
    p.add_argument("--agent", type=str, default=None)
    p.add_argument("--camera", type=str, default=None)
    p.add_argument("--query-3d", type=Path, default=None, help="Offline 3D traversability summary of a world dir")
    p.add_argument("--diff-worlds", type=Path, nargs=2, metavar=("INTACT", "DAMAGED"), default=None, help="Offline before/after causal diff")
    args = p.parse_args()
    if args.diff_worlds is not None:
        from sillage.queries.offline import diff_worlds

        print(json.dumps(diff_worlds(args.diff_worlds[0], args.diff_worlds[1]), indent=2, ensure_ascii=False))
    elif args.query_3d is not None:
        from sillage.queries.offline import OfflineWorldQuery

        print(json.dumps(OfflineWorldQuery(args.query_3d).summary_3d(), indent=2, ensure_ascii=False))
    else:
        if args.directory is None or args.seconds is None:
            p.error("Provide `directory seconds`, `--query-3d WORLD`, or `--diff-worlds INTACT DAMAGED`")
        print(
            json.dumps(
                read(args.directory, args.seconds, args.world, args.agent, args.camera),
                indent=2,
            )
        )
