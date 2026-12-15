"""Small, fixed coverage sets. Never replace the source world on disk."""

import json
from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.world_spec import WorldSpec


def buildings(paths):
    for n in range(1, 7):
        b = WorldBuilder(f"W{n:02d}")
        f = b.add_floor("lower")
        if n == 1:
            f.add_room("room", bounds_xy=((0, 0), (6, 5)))
        elif n == 2:
            f.add_room(
                "elbow", polygon=[(0, 0), (8, 0), (8, 4), (5, 4), (5, 7), (0, 7)]
            )
        elif n in (3, 4):
            for i, (x, y) in enumerate([(0, 0), (5, 0), (5, 5), (0, 5)]):
                f.add_room(
                    f"node_{i}",
                    room_type="corridor" if n == 3 else "office",
                    bounds_xy=((x, y), (x + 5, y + 5)),
                )
            for i, pos in enumerate([(5, 2.5), (7.5, 5), (5, 7.5), (2.5, 5)]):
                f.connect(
                    f"node_{i}",
                    f"node_{(i + 1) % 4}",
                    pos,
                    door_mode="open" if n == 3 else "closed_pushable",
                )
            if n == 4:
                f.connect("node_0", "node_1", (5, 4.1), width_m=1.2)
        elif n == 5:
            spec = WorldSpec.from_yaml(
                next(p for p in paths if "twostory" in p.name) / "world_spec.yaml"
            )
            spec.meta.world_id = b.meta.world_id
            for room in spec.structure.rooms:
                if room.room_id.startswith("stair_hall"):
                    (x, y), hi = room.bounds_xy
                    room.bounds_xy = ((x, y - 1.7), hi)
            spec.props = []
            spec.actors = []
            yield spec
            continue
        else:
            f.add_room("low", bounds_xy=((0, 0), (6, 6)))
            f.add_room("high", bounds_xy=((6, 0), (11, 6)), elevation_z=0.4)
            for kind, y in [("stairs", 2), ("ramp", 4)]:
                b.transition(
                    transition_id=kind,
                    kind=kind,
                    from_room="low",
                    to_room="high",
                    start_xy=(3, y),
                    end_xy=(6, y),
                    width_m=1.2,
                )
        yield b.build()


def run(args, root, paths):
    from sillage.assets.registry import AssetRegistry
    from sillage.worldgen.indoor_compiler import compile_indoor_world
    from sillage.verification.audit import audit

    registry = AssetRegistry.load(root / "assets/registry/asset_index.json")
    if (
        args.stage == "m32"
        and args.case
        and all(c.startswith("bedroom_") for c in args.case)
    ):
        from .dorm import bedrooms

        specs = list(bedrooms())
    elif args.stage == "m31":
        specs = buildings(paths)
    elif args.stage == "m33" and args.case == ["language_office"]:
        from pathlib import Path
        import os

        specs = [WorldSpec.from_yaml(Path(os.environ["M3_LANGUAGE_SPEC"]))]
    elif args.stage == "m33":
        from sillage.worldgen.archetypes import indoor_set

        specs = indoor_set()
    elif (
        args.stage == "m32" and args.case and all(c.startswith("R0") for c in args.case)
    ):
        from .cases import robot_courses

        specs = robot_courses()
    elif args.stage == "m32":
        from .physical_cases import fixture

        specs = [WorldSpec.from_yaml(p / "world_spec.yaml") for p in paths] + [
            fixture()
        ]
    elif args.stage == "m34" and args.case in (["P06"], ["P07"]):
        from .automatic import world

        specs = [world(args.case[0])]
    elif args.stage == "m34":
        from .cases import pedestrians

        specs = pedestrians()
    elif args.stage == "m35" and args.case == ["volume_lab"]:
        lab = WorldBuilder("volume_lab")
        lab.add_floor("level").add_room("room", bounds_xy=((0, 0), (6, 6)))
        specs = [lab.build()]
    elif args.stage == "m35":
        from .cases import conditions

        specs = conditions(
            WorldSpec.from_yaml(
                next(p for p in paths if "office" in p.name) / "world_spec.yaml"
            )
        )
    elif args.stage == "m38":
        from .cases import branches

        specs = list(branches())
        source = specs[0].model_copy(deep=True)
        source.meta.world_id = "affected_office"
    else:
        raise ValueError(args.stage)
    rows = []
    for spec in specs:
        if args.case and spec.meta.world_id not in args.case:
            continue
        directory = root / "worlds/m3" / spec.meta.world_id / args.out.name
        compile_indoor_world(spec, registry, directory)
        if args.stage == "m38":
            from sillage.worldgen.damage.builder import damage_manifest
            from sillage.specs.scenario import ScenarioSpec

            (directory / "changes.json").write_text(
                json.dumps(damage_manifest(source, spec), indent=2)
            )
            if spec.meta.world_id.endswith("heavy"):
                scenario = ScenarioSpec(
                    name="fall",
                    events=[
                        dict(
                            event_id="drop",
                            action="release",
                            target="/World/Props/ceiling_panel",
                            at=1,
                            value=0,
                            duration=0.1,
                            restore=False,
                        )
                    ],
                )
                (directory / "scenario.json").write_text(
                    scenario.model_dump_json(indent=2)
                )
        if spec.meta.world_id in ("P06", "P07"):
            from .automatic import scenario

            (directory / "scenario.json").write_text(
                scenario(spec.meta.world_id).model_dump_json(indent=2)
            )
        row = audit(directory)
        if args.stage == "m33":
            from .audit import furnishing

            row.update(furnishing(directory))
            row["passed"] &= not row["missing_groups"]
        row["directory"] = str(directory)
        if args.mode == "simulation" and spec.meta.world_id == "volume_lab":
            from .volume import render_pair

            row.update(render_pair(directory))
            row["passed"] &= row["rendered"]
        elif args.mode == "simulation" and spec.meta.world_id in ("P06", "P07"):
            from .automatic import exercise

            row.update(exercise(directory))
            row["passed"] &= row["interaction_ok"]
        elif args.mode == "simulation" and args.stage == "m34":
            from .dynamics import validate_interactions

            row.update(validate_interactions(directory))
            row["passed"] &= row["animation_ok"]
        elif args.mode == "simulation" and spec.meta.world_id == "physics_lab":
            from .physical_cases import exercise

            row.update(exercise(directory))
            row["passed"] &= row["physics_ok"]
        elif args.mode == "simulation":
            from sillage.worldgen.verifier import verify_and_preview_world

            row.update(
                verify_and_preview_world(
                    directory, max_allowed_drift_m=0.02, settle_steps=1800
                )
            )
            row["passed"] &= (
                bool(row["preview_paths"]) and row["physx_settle_passed"] is not False
            )
        if args.stage == "m38" and args.mode == "simulation":
            from sillage.runtime.world_env import WorldEnv
            from .recording import check_queries
            from sillage.worldgen.navigation.occupancy import Grid

            env = WorldEnv(directory)
            try:
                env.load()
                env.reset()
                row["queries"] = check_queries(env)
                row["passed"] &= row["queries"]["max_error_m"] < 1e-4
                row["passage_open"] = bool(Grid(env.stage, 0).path((2, 2), (9, 2)))
                row["legged_passage_open"] = bool(
                    Grid(env.stage, 0, step_height_m=0.14).path((2, 2), (9, 2))
                )
                if spec.meta.world_id.endswith("heavy"):

                    def height():
                        return float(
                            env.query.pose("ceiling_panel").ExtractTranslation()[2]
                        )

                    initial = height()
                    for i in range(240):
                        env.step(render=i % 6 == 0)
                    final_h = height()
                    row.update(
                        drop_m=initial - final_h,
                        final_panel_z=final_h,
                        events=env.scheduler.log,
                    )
                    drop_fired = any(
                        e.get("id") == "drop" and e.get("phase") == "applied"
                        for e in env.scheduler.log
                    )
                    row["passed"] &= (
                        2.0 < row["drop_m"] < 3.4
                        and -0.05 <= final_h <= 0.35
                        and drop_fired
                        and not row["passage_open"]
                    )
                if spec.meta.world_id.endswith("intact"):
                    row["passed"] &= row["passage_open"]
            finally:
                env.close()
        rows.append(row)
        (args.out / f"{spec.meta.world_id}.json").write_text(json.dumps(row, indent=2))
    if args.case and set(args.case) != {r["world_id"] for r in rows}:
        raise ValueError("Unknown test case")
    return rows
