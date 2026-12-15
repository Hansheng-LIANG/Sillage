"""Experiment conditions are independent of the compiled architecture."""

from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator
from .world_spec import WorldSpec, ActorSpec, DisturbanceSpec


class EventSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: str
    trigger: Literal[
        "time",
        "enter",
        "actor_enter",
        "distance",
        "contact",
        "state",
        "random",
        "after",
        "external",
    ] = "time"
    action: Literal[
        "light", "smoke", "smudge", "force", "door", "drawer", "move", "release"
    ]
    target: str
    value: float | tuple[float, float, float]
    at: float = Field(default=0, ge=0)
    duration: float = Field(gt=0)
    condition: str = ""
    threshold: float = 0
    restore: bool = True
    limit: int = Field(default=1, ge=1)
    fade_seconds: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_values(self):
        if (
            self.trigger
            in ("after", "distance", "contact", "enter", "actor_enter", "state")
            and not self.condition
        ):
            raise ValueError("Missing trigger condition")
        if self.trigger == "random" and not 0 <= self.threshold <= 1:
            raise ValueError("Invalid probability")
        if (self.action in ("move", "force")) != isinstance(self.value, tuple):
            raise ValueError("Action value shape")
        if self.action == "smudge" and not 0 <= self.value <= 1:
            raise ValueError("Invalid coverage")
        if self.action in ("light", "smoke") and self.value < 0:
            raise ValueError("Negative intensity")
        if self.fade_seconds and (
            self.fade_seconds > self.duration
            or not (
                self.action == "move"
                or self.action == "light"
                and not self.target.startswith("/")
            )
        ):
            raise ValueError(
                "A ramp is supported on moves and room lights up to the event duration"
            )
        return self


class ScenarioSpec(BaseModel):
    name: str
    seed: int = 0
    actors: list[ActorSpec] | None = None
    disturbances: DisturbanceSpec | None = None
    events: list[EventSpec] = Field(default_factory=list)

    def compile(self, directory, registry, destination):
        from pathlib import Path
        from sillage.worldgen.indoor_compiler import compile_indoor_world

        parent = WorldSpec.from_yaml(Path(directory) / "world_spec.yaml")
        result = compile_indoor_world(
            self.apply(parent),
            registry,
            destination,
            parent=directory,
            scenario_seed=self.seed,
        )
        # Resolved actor paths are stored in world_spec and must not be replaced by inputs.
        Path(destination, "scenario.json").write_text(
            self.model_copy(
                update=dict(actors=None, disturbances=None)
            ).model_dump_json(indent=2)
        )
        Path(destination, "scenario_source.json").write_text(
            self.model_dump_json(indent=2)
        )
        return result

    def apply(self, world: WorldSpec):
        spec = world.model_copy(deep=True)
        for key in ("actors", "disturbances"):
            if getattr(self, key) is not None:
                setattr(spec, key, getattr(self, key))
        return WorldSpec.model_validate(spec.model_dump())


class EmbodimentSpec(BaseModel):
    name: str
    checkpoint: str | None = None
    sensors: list[str] = Field(default_factory=lambda: ["rgb", "depth"])
    control_hz: int = Field(default=50, gt=0)
    params: dict = Field(default_factory=dict)


class RunConfig(BaseModel):
    seconds: float = Field(default=60, gt=0)
    camera_hz: int = Field(default=25, gt=0)
    recording: Literal["debug", "standard", "full"] = "standard"
