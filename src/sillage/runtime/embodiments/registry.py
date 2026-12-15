"""Factories are lazy so importing the registry does not require a live Kit app."""

from .base import EmbodimentAdapter
from sillage.specs.scenario import EmbodimentSpec

_factories = {}


def register(name, factory):
    if name in _factories:
        raise ValueError(f"Duplicate embodiment {name}")
    _factories[name] = factory


def create(spec: EmbodimentSpec, spawn, seed=42) -> EmbodimentAdapter:
    if spec.name not in _factories:
        raise KeyError(f"Unregistered embodiment {spec.name}")
    instance = _factories[spec.name](spec, spawn, seed)
    if instance.control_hz != spec.control_hz:
        raise ValueError("Policy frequency mismatch")
    return instance


def _s10(spec, spawn, seed):
    from .lynx_s10 import LynxS10

    if not spec.checkpoint:
        raise ValueError("Lynx S10 requires a checkpoint path")
    robot = LynxS10(spec.checkpoint, spawn, seed, spec.sensors)
    if spec.name != "lynx_s10_" + robot.version:
        raise ValueError("Checkpoint and embodiment disagree")
    return robot


def _free_camera(spec, spawn, seed):
    from .free_camera import FreeCameraAgent

    return FreeCameraAgent(
        spawn=spawn,
        seed=seed,
        sensors=spec.sensors,
        control_hz=spec.control_hz,
        **spec.params,
    )


def _diff_drive(spec, spawn, seed):
    from .diff_drive import DiffDriveAgent

    return DiffDriveAgent(
        spawn=spawn,
        seed=seed,
        sensors=spec.sensors,
        control_hz=spec.control_hz,
        **spec.params,
    )


for key in ("lynx_s10_v7", "lynx_s10_v8"):
    register(key, _s10)
register("free_camera", _free_camera)
register("diff_drive", _diff_drive)
