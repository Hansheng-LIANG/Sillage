"""Pedestrian-triggered hinge and temporary obstruction, verified against live USD."""

import json

from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.world_spec import ActorSpec
from sillage.specs.scenario import ScenarioSpec


def world(case="P06"):
    b = WorldBuilder(case, 301)
    f = b.add_floor("main")
    f.add_room("west", bounds_xy=((0, 0), (6, 6)))
    f.add_room("east", bounds_xy=((6, 0), (12, 6)))
    f.connect(
        "west",
        "east",
        (6, 3),
        width_m=1.8,
        door_mode="closed_pushable",
        automatic=True,
        opening_id="passage",
        damping=11.0,
    )
    b.region("approach", ((2.5, 2.0), (8.0, 4.0)), (-0.1, 2.0))
    b.add_object(
        "barrier",
        "east",
        "cardboard_box",
        placement="explicit",
        pose_xyz_yaw=(7.8 if case == "P07" else 10.0, 1.0, 0.0, 0.0),
        physics_mode="dynamic_pushable",
        mass_kg=2.0,
        attributes=dict(procedural=True, kinematic=True, size_xyz=(0.5, 0.8, 0.8)),
    )
    spec = b.build()
    spec.actors.append(
        ActorSpec(actor_id="visitor", waypoints_xy=[(1, 3), (9, 3)], speed_mps=1.0)
    )
    return spec


def scenario(case="P06"):
    return ScenarioSpec(
        name="arrival",
        events=[
            dict(
                event_id="open",
                trigger="actor_enter",
                condition="approach",
                action="door",
                target="/World/Architecture/Door_passage_hinge",
                value=-92.0,
                duration=9.0,
            ),
            dict(
                event_id="block",
                trigger="time" if case == "P07" else "after",
                at=3 if case == "P07" else 0,
                condition="open",
                action="move",
                target="/World/Props/barrier",
                value=(7.8 if case == "P07" else 10.0, 3.0, 0.402),
                duration=6.0 if case == "P07" else 2.0,
                fade_seconds=1.0,
            ),
        ],
    )


def exercise(directory):
    from sillage.runtime.world_env import WorldEnv
    from .motion import MotionMetrics

    env = WorldEnv(directory)
    try:
        env.load()
        env.reset()
        metrics = MotionMetrics(env.engine.actors)
        angles = []
        positions = []
        path = []
        with (directory / "arrival.jsonl").open("x") as f:
            for i in range(60 * 60):
                env.step(render=True)
                if i > 30:
                    metrics.sample(i % 6 == 0)
                angle = env.query.door_angle("passage")
                y = env.query.pose("barrier").ExtractTranslation()[1]
                angles.append(angle)
                positions.append(y)
                path.append(
                    env.engine.actors.telemetry.get("visitor", {"xyz": [1, 3]})["xyz"][
                        :2
                    ]
                )
                f.write(
                    json.dumps(
                        dict(
                            t=env.clock.seconds,
                            door=angle,
                            barrier_y=y,
                            actors=env.engine.actors.telemetry,
                        )
                    )
                    + "\n"
                )
        log = env.scheduler.log
        result = metrics.results()
        result.update(
            peak_deg=max(map(abs, angles)),
            max_y=max(positions),
            last_y=positions[-1],
            events=log,
        )
        result["interaction_ok"] = bool(
            result["animation_ok"]
            and 75 < result["peak_deg"] < 107
            and result["max_y"] > 2.99
            and abs(positions[-1] - 1.0) < 0.01
            and sorted((r["phase"] for r in log)) == ["applied"] * 2 + ["ended"] * 2
        )
        if directory.parent.name == "P07":
            import math

            gap = min(
                math.hypot(max(abs(x - 7.8) - 0.25, 0), max(abs(y - by) - 0.4, 0))
                for (x, y), by in zip(path, positions)
            )
            arrival = next(
                (
                    i / 60
                    for i, (x, y) in enumerate(path)
                    if math.hypot(x - 9, y - 3) < 0.25
                ),
                None,
            )
            result.update(
                min_box_gap_m=gap,
                arrival_s=arrival,
                detour_m=max(abs(y - 3) for x, y in path if abs(x - 7.8) < 0.25),
            )
            result["interaction_ok"] &= gap >= 0.2 and arrival is not None
        return result
    finally:
        env.close()
