"""Run a compiled world without a robot. Launch with Isaac Sim python.sh."""

import argparse
import json
import traceback
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--world-dir", type=Path, required=True)
parser.add_argument("--out-dir", type=Path, required=True)
parser.add_argument("--scenario", type=Path)
parser.add_argument("--seconds", type=float, default=60)
args = parser.parse_args()
args.out_dir.mkdir(parents=True, exist_ok=False)
app = SimulationApp(
    dict(
        headless=True,
        multi_gpu=False,
        extra_args=[
            "--enable",
            "omni.anim.graph.schema",
            "--enable",
            "omni.anim.graph.core",
            "--enable",
            "omni.anim.retarget.core",
            "--enable",
            "omni.anim.people",
        ],
    )
)
try:
    import yaml
    from sillage.runtime.world_env import WorldEnv
    from sillage.specs.scenario import ScenarioSpec

    scenario = (
        ScenarioSpec.model_validate(yaml.safe_load(args.scenario.read_text()))
        if args.scenario
        else None
    )
    if scenario and (scenario.actors is not None or scenario.disturbances is not None):
        import os
        from sillage.assets.registry import AssetRegistry

        registry = AssetRegistry.load(
            Path(os.environ.get("SILLAGE_ASSETS_DIR", os.environ.get("DATA_INFRA_ROOT", str(Path.home() / ".cache" / "sillage" / "assets")))) / "assets/registry/asset_index.json"
        )
        scenario.compile(args.world_dir, registry, args.out_dir / "world")
        args.world_dir = args.out_dir / "world"
        scenario = None
    env = WorldEnv(args.world_dir, scenario=scenario).load()
    try:
        env.reset()
        with (args.out_dir / "timeline.jsonl").open("x") as output:
            for _ in range(round(env.clock.hz * args.seconds)):
                _, events = env.step(render=True)
                output.write(
                    json.dumps(
                        dict(
                            t=env.clock.seconds,
                            actors=env.engine.actors.telemetry,
                            events=events,
                        )
                    )
                    + "\n"
                )
        (args.out_dir / "events.json").write_text(
            json.dumps(env.scheduler.log, indent=2)
        )
    finally:
        env.close()
except BaseException:
    traceback.print_exc()
    raise
finally:
    app.close()
