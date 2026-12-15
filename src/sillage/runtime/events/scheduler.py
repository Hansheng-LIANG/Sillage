"""Edge-triggered scenario events. Handlers return an undo operation."""

import random
from dataclasses import dataclass


@dataclass
class Effect:
    undo: object
    observed: object
    update: object = None


class Scheduler:
    def __init__(self, scenario):
        self.events = {e.event_id: e for e in scenario.events}
        if len(self.events) != len(scenario.events):
            raise ValueError("Duplicate event id")
        for event in scenario.events:
            if event.trigger == "after" and event.condition not in self.events:
                raise KeyError(event.condition)
        self.rng = random.Random(scenario.seed)
        self.counts = {}
        self.active = {}
        self.last = set()
        self.log = []
        self.finished = set()
        self.pending = set()
        self.retained = []

    def clear_effects(self):
        for _, effect in reversed(list(self.active.values())):
            effect.undo()
        for _, _, effect in reversed(self.retained):
            effect.undo()
        self.active.clear()
        self.retained.clear()

    def overrides(self):
        return dict(
            counts=self.counts.copy(),
            last=sorted(self.last),
            retained=[(key, end) for key, end, _ in self.retained],
            active=[(key, end) for key, (end, _) in self.active.items()],
        )

    def resume(self, saved, apply, last_time):
        """Recreate callbacks on the target stage instead of serializing closures."""
        self.clear_effects()
        self.counts = dict(saved.get("counts", {}))
        self.last = set(saved.get("last", ()))
        for status in ("retained", "active"):
            for key, end in saved.get(status, ()):
                event = self.events[key]
                start = end - event.duration
                effect = apply(event, start)
                if effect.update:
                    effect.observed = effect.update(
                        min(event.duration, max(0.0, last_time - start))
                    )
                if status == "retained":
                    self.retained.append((key, end, effect))
                else:
                    self.active[key] = (end, effect)

    def fire(self, key):
        if key not in self.events:
            raise KeyError(key)
        self.pending.add(key)

    def _trigger(self, e, t, state):
        if t < e.at:
            return False
        if e.trigger == "time":
            return True
        if e.trigger == "random":
            return self.rng.random() < e.threshold
        if e.trigger == "external":
            return e.event_id in self.pending
        if e.trigger == "after":
            return e.condition in self.finished
        if e.trigger == "distance":
            return (
                state.get("distance", {}).get(e.condition, float("inf")) <= e.threshold
            )
        return e.condition in state.get(e.trigger, ())

    def step(self, t, state, apply):
        for key, (until, effect) in list(self.active.items()):
            if t + 1e-9 >= until:
                if self.events[key].restore:
                    effect.undo()
                else:
                    if effect.update:
                        effect.update(self.events[key].duration)
                    self.retained.append((key, until, effect))
                self.log.append(
                    dict(id=key, t=t, phase="ended", restored=self.events[key].restore)
                )
                del self.active[key]
                self.finished.add(key)
            elif effect.update:
                effect.observed = effect.update(self.events[key].duration - (until - t))
        for e in self.events.values():
            k = e.event_id
            if not self._trigger(e, t, state):
                self.last.discard(k)
                continue
            if k in self.active or k in self.last or self.counts.get(k, 0) >= e.limit:
                continue
            if any(
                self.events[i].target == e.target and self.events[i].action == e.action
                for i in self.active
            ):
                continue
            try:
                effect = apply(e)
            except Exception as exc:
                self.log.append(dict(id=k, t=t, phase="failed", error=str(exc)))
                raise
            self.active[k] = (t + e.duration, effect)
            self.pending.discard(k)
            if e.trigger != "external":
                self.last.add(k)
            self.counts[k] = self.counts.get(k, 0) + 1
            self.log.append(dict(id=k, t=t, phase="applied", observed=effect.observed))
        return list(self.active)


def usd_effect(stage, event):
    from pxr import Gf, UsdPhysics

    p = stage.GetPrimAtPath(event.target)
    if not p:
        raise KeyError(event.target)
    name = {
        "light": "inputs:intensity",
        "move": "xformOp:translate",
        "release": "physics:kinematicEnabled",
        "door": "drive:angular:physics:targetPosition",
        "drawer": "drive:linear:physics:targetPosition",
    }[event.action]
    if event.action in ("door", "drawer"):
        drive = UsdPhysics.DriveAPI.Get(
            p, "angular" if event.action == "door" else "linear"
        )
        if not drive:
            raise ValueError(
                f"Missing {'angular' if event.action == 'door' else 'linear'} drive"
            )
        if not drive.GetTargetPositionAttr().HasAuthoredValue():
            drive.CreateTargetPositionAttr(0.0)
        stiffness = drive.GetStiffnessAttr()
        old_stiffness = stiffness.Get()
        stiffness.Set(100.0)
    attr = p.GetAttribute(name)
    if not attr:
        raise ValueError(f"{p.GetPath()} missing {name}")
    before = attr.Get()
    value = event.value
    if event.action == "move":
        value = Gf.Vec3d(*value)
        if event.fade_seconds:

            def update(elapsed):
                scale = min(1.0, elapsed / event.fade_seconds)
                attr.Set(before * (1.0 - scale) + value * scale)
                return list(attr.Get())

            return Effect(lambda: attr.Set(before), update(0.0), update)
    if event.action in ("door", "drawer") and event.fade_seconds and event.restore:
        # Smoothly hold open, then drive closed during the last `fade_seconds` before releasing stiffness.
        close_window = min(event.fade_seconds, event.duration * 0.45)

        def update_joint(elapsed):
            remaining = event.duration - elapsed
            if remaining <= close_window and close_window > 1e-6:
                alpha = max(0.0, remaining / close_window)
                attr.Set(float(before + (value - before) * alpha))
            else:
                attr.Set(float(value))
            return float(attr.Get())

        def undo_joint():
            attr.Set(before)
            stiffness.Set(old_stiffness)

        return Effect(undo_joint, update_joint(0.0), update_joint)
    if event.action == "release":
        value = False
    if event.action == "light":
        value = before * value
    attr.Set(value)

    def undo():
        attr.Set(before)
        if event.action in ("door", "drawer"):
            stiffness.Set(old_stiffness)

    return Effect(undo, str(attr.Get()))
