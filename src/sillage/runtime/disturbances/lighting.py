"""Lighting & glare runtime disturbance controller (flicker, low-light, backlight bloom)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sillage.specs.world_spec import WorldSpec


class LightingDisturbanceController:
    """Drives dynamic ceiling-light flicker and optical backlight glare on FPV RGB."""

    def __init__(self, spec: WorldSpec) -> None:
        self.cfg = spec.disturbances.lighting
        self._room_floor_by_id: dict[str, int] = {
            r.room_id: int(r.floor_index) for r in spec.structure.rooms
        }
        self.flicker_rooms = list(self.cfg.flicker_rooms)
        self._flicker_start_s: dict[str, float] = {}
        dag = getattr(spec.disturbances, "hazard_dag", None)
        if isinstance(dag, dict):
            for node in dag.get("schedule", []) or []:
                if isinstance(node, dict) and node.get("kind") == "power_outage":
                    rid = str(node.get("target_room_id") or "")
                    t0 = float(node.get("effective_time_s", 0.0))
                    target_rids: list[str] = []
                    if rid:
                        target_rids.append(rid)
                    fl_list = (node.get("params") or {}).get("flicker_floors")
                    if isinstance(fl_list, list):
                        fl_set = {int(f) for f in fl_list}
                        for r in spec.structure.rooms:
                            if r.floor_index in fl_set and r.room_id not in target_rids:
                                target_rids.append(r.room_id)
                    for trid in target_rids:
                        if trid not in self.flicker_rooms:
                            self.flicker_rooms.append(trid)
                        prev = self._flicker_start_s.get(trid)
                        self._flicker_start_s[trid] = t0 if prev is None else min(prev, t0)
        self._base_intensity: dict[str, float] = {}
        self.overrides: dict[str, float] = {
            r.room_id: float(r.attributes["l2_light_factor"])
            for r in spec.structure.rooms
            if "l2_light_factor" in r.attributes
        }
        self._sun_az_rad = math.radians(self.cfg.sun_azimuth_deg)
        self._sun_el_deg = float(self.cfg.sun_elevation_deg)
        self._exterior_openings = [
            op.center_xy
            for op in spec.structure.openings
            if "exterior" in op.connects or "window" in op.opening_id.lower()
        ]

    def step_usd(self, stage: Any, sim_time_s: float) -> list[str]:
        active: list[str] = []
        if stage is None:
            return active
        rooms = set(self.flicker_rooms) | set(self.overrides)
        if not rooms:
            return active
        for room_id in sorted(rooms):
            factor = self.overrides.get(room_id)
            if factor is None:
                start_t = self._flicker_start_s.get(room_id, 0.0)
                if sim_time_s < start_t:
                    factor = 1.0
                else:
                    wave = math.sin(sim_time_s * 23) * math.sin(sim_time_s * 7.3)
                    factor = 0.08 if wave > 0.35 else 1.0
                    if factor < 0.5:
                        active.append(f"flicker:{room_id}")
            self.set_room(stage, room_id, factor)
        return active

    def set_room(self, stage, room_id, factor):
        if stage is None:
            return []
        from sillage.runtime.stage_paths import (
            floor_stage_prefix,
            has_streaming_floors,
            is_floor_loaded,
            normalize_world_root,
        )

        prefix = normalize_world_root(stage)
        if has_streaming_floors(stage, prefix):
            fl = self._room_floor_by_id.get(room_id)
            if fl is None:
                raise KeyError(room_id)
            if not is_floor_loaded(stage, fl, prefix):
                return []
            root = stage.GetPrimAtPath(f"{floor_stage_prefix(stage, fl, prefix)}/Disturbances/Lights")
        else:
            root = stage.GetPrimAtPath(prefix + "/Disturbances/Lights")
        if not root or not root.IsValid():
            raise KeyError(room_id)
        key = "RoomLight_" + room_id
        lights = [
            p
            for p in root.GetChildren()
            if p.GetName() == key or p.GetName().startswith(key + "_panel_")
        ]
        if not lights:
            raise KeyError(room_id)
        result = []
        for light in lights:
            attr = light.GetAttribute("inputs:intensity")
            base_cd = light.GetCustomDataByKey("base_intensity")
            default_base = float(base_cd) if base_cd is not None else float(attr.Get())
            original = self._base_intensity.setdefault(str(light.GetPath()), default_base)
            attr.Set(float(original * factor))
            if not math.isclose(attr.Get(), original * factor, rel_tol=1e-5):
                raise RuntimeError(f"Light write failed {room_id}")
            result.append(attr.Get())
        return result

    def apply_fpv_glare(
        self,
        rgb: np.ndarray,
        robot_yaw_rad: float,
        camera_xyz: tuple[float, float, float] | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Inject physical-style lens flare / veiling glare when facing a low-angle sun."""
        if self._sun_el_deg > 22.0 or self.cfg.sun_intensity < 2500.0:
            return rgb, False
        # Environment DistantLight applies RotateZ(az) * RotateY(90 - el) to local -Z,
        # so light travels FROM azimuth `az` toward `az + pi`. Facing `az` looks into the sun.
        sun_src_yaw = self._sun_az_rad % (2.0 * math.pi)
        diff = abs(
            ((robot_yaw_rad - sun_src_yaw + math.pi) % (2.0 * math.pi)) - math.pi
        )
        if diff > math.radians(35.0):
            return rgb, False
        # Require at least one exterior window roughly in front of the camera when position is known.
        if camera_xyz is not None and self._exterior_openings:
            cx, cy = float(camera_xyz[0]), float(camera_xyz[1])
            window_visible = False
            for wx, wy in self._exterior_openings:
                dist_w = math.hypot(wx - cx, wy - cy)
                if dist_w > 16.0:
                    continue
                ang = math.atan2(wy - cy, wx - cx)
                wdiff = abs(((robot_yaw_rad - ang + math.pi) % (2.0 * math.pi)) - math.pi)
                if wdiff < math.radians(60.0):
                    window_visible = True
                    break
            if not window_visible:
                return rgb, False

        strength = (1.0 - diff / math.radians(35.0)) * min(
            1.0, (22.0 - self._sun_el_deg) / 14.0
        )
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = w * (0.5 + 0.35 * math.sin(robot_yaw_rad - sun_src_yaw))
        cy = h * 0.28
        r2 = ((xx - cx) / (w * 0.42)) ** 2 + ((yy - cy) / (h * 0.42)) ** 2
        glare = (0.55 * strength) * np.exp(-r2 * 1.8)[..., None]
        out = rgb[..., :3].astype(np.float32) + glare * np.array(
            [255.0, 238.0, 200.0], dtype=np.float32
        )
        return np.clip(out, 0, 255).astype(np.uint8), True
