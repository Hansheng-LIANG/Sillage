"""W4 · Two-Zone Room Fire, Thermal-Smoke Coupling, Causal Soot Charring & Thermal IR Sensor.

Couples directly to hinged-door conductance (`door_conductance`):
  - Closed doors (`0 deg`) strongly contain upper-layer heat & toxic smoke;
  - Open doors (`75 deg`) propagate hot gases & ignite adjacent rooms;
  - Overhead sprinklers activate automatically at `T_upper >= 68 C`, damping HRR and emitting
    floor-bound wet friction/puddle side effects;
  - Cumulative thermal exposure permanently chars nearby walls/props (`soot_exposure`);
  - Native Thermal IR camera channel renders physical °C maps & Ironbow false-color frames
    that see human survivors (`36.8 C`) and fire cores (`700-900 C`) straight through dense smoke.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from sillage.runtime.disturbances.spatial_fields import door_conductance
from sillage.specs.world_spec import WorldSpec


AMBIENT_C = 22.0


@dataclass
class RoomThermalState:
    room_id: str
    floor_index: int
    area_m2: float
    ceiling_h: float
    is_source: bool = False
    peak_hrr_kw: float = 0.0
    start_time_s: float = 0.0
    sprinkler_enabled: bool = True
    hrr_kw: float = 0.0
    temp_upper_c: float = AMBIENT_C
    temp_floor_c: float = AMBIENT_C
    smoke_density: float = 0.0
    soot_exposure: float = 0.0  # 0.0 (clean) .. 1.0 (heavily charred)
    sprinkler_active: bool = False
    ignited: bool = False
    ignited_at_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "room_id": self.room_id,
            "floor_index": self.floor_index,
            "hrr_kw": round(self.hrr_kw, 2),
            "temp_upper_c": round(self.temp_upper_c, 2),
            "temp_floor_c": round(self.temp_floor_c, 2),
            "smoke_density": round(self.smoke_density, 4),
            "soot_exposure": round(self.soot_exposure, 4),
            "sprinkler_active": self.sprinkler_active,
            "ignited": self.ignited,
            "ignited_at_s": self.ignited_at_s,
        }


class FireThermalEngine:
    """Two-zone room fire, door-gated thermal/smoke spread, sprinkler coupling & Thermal IR."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
        self.states: dict[str, RoomThermalState] = {}
        for r in spec.structure.rooms:
            (x0, y0), (x1, y1) = r.bounds_xy
            area = max(4.0, (x1 - x0) * (y1 - y0))
            self.states[r.room_id] = RoomThermalState(
                room_id=r.room_id,
                floor_index=r.floor_index,
                area_m2=area,
                ceiling_h=r.ceiling_height,
            )

        # Adjacency edges: (room_a, room_b, opening_id, default_mode, default_angle)
        self._edges: list[tuple[str, str, str, str, float]] = []
        for op in spec.structure.openings:
            a, b = op.connects
            if a in self.states and b in self.states:
                self._edges.append((a, b, op.opening_id, op.door_mode, float(op.initial_angle_deg)))

        # Register any `thermal_fire` spatial fields authored in spec
        for sf in spec.disturbances.spatial_fields:
            if sf.channel == "thermal_fire" and sf.host_unit_id in self.states:
                st = self.states[sf.host_unit_id]
                st.is_source = True
                st.peak_hrr_kw = float(sf.params.get("peak_hrr_kw", 850.0))
                st.start_time_s = float(sf.active_window_s[0]) if sf.active_window_s else 0.0
                st.sprinkler_enabled = bool(sf.params.get("sprinkler_enabled", True))

        self.last_t: float = 0.0
        self.sprinkler_events: list[dict[str, Any]] = []

    def ignite_room(
        self,
        room_id: str,
        *,
        peak_hrr_kw: float = 850.0,
        start_time_s: float = 0.0,
        sprinkler_enabled: bool = True,
    ) -> None:
        st = self.states[room_id]
        st.is_source = True
        st.peak_hrr_kw = float(peak_hrr_kw)
        st.start_time_s = float(start_time_s)
        st.sprinkler_enabled = bool(sprinkler_enabled)

    def step(
        self,
        t_s: float,
        *,
        door_angles_deg: dict[str, float] | None = None,
        dt: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Advance two-zone room thermal, HRR, smoke, soot char & sprinkler dynamics."""
        step_dt = max(0.05, min(2.0, (t_s - self.last_t) if dt is None else float(dt)))
        self.last_t = float(t_s)
        angles = door_angles_deg or {}

        # 1. Local combustion HRR & sprinkler actuation
        for st in self.states.values():
            if st.is_source and t_s >= st.start_time_s and not st.ignited:
                st.ignited = True
                st.ignited_at_s = round(t_s, 3)

            if st.ignited:
                age = max(0.0, t_s - (st.ignited_at_s or 0.0))
                # Classic NFPA t-squared fast fire growth curve (alpha = 0.047 kW/s^2)
                raw_hrr = min(st.peak_hrr_kw or 650.0, 25.0 + 0.047 * (age * 3.0) ** 2 + 12.0 * age)
                if st.sprinkler_enabled and st.temp_upper_c >= 68.0 and not st.sprinkler_active:
                    st.sprinkler_active = True
                    self.sprinkler_events.append(
                        {"room_id": st.room_id, "floor_index": st.floor_index, "time_s": round(t_s, 3)}
                    )
                st.hrr_kw = raw_hrr * (0.42 if st.sprinkler_active else 1.0)
            else:
                st.hrr_kw = 0.0

            # Upper hot-gas layer temperature ODE (McCaffrey-Quintiere-Harkleroad inspired)
            heat_gain = (st.hrr_kw / max(12.0, st.area_m2 * 1.4)) * 18.0
            cooling = (st.temp_upper_c - AMBIENT_C) * (0.045 if not st.sprinkler_active else 0.14)
            st.temp_upper_c = max(AMBIENT_C, min(880.0, st.temp_upper_c + (heat_gain - cooling) * step_dt))
            st.temp_floor_c = AMBIENT_C + (st.temp_upper_c - AMBIENT_C) * 0.24

            if st.hrr_kw > 1.0:
                st.smoke_density = min(1.0, st.smoke_density + 0.032 * (st.hrr_kw / 400.0) * step_dt)
            else:
                st.smoke_density = max(0.0, st.smoke_density * math.exp(-0.015 * step_dt))

            # Cumulative soot/char exposure integral (permanent causal darkening!)
            if st.temp_upper_c > 85.0:
                st.soot_exposure = min(1.0, st.soot_exposure + ((st.temp_upper_c - 85.0) / 1400.0) * step_dt)

        # 2. Door-angle-gated room-to-room thermal & smoke advection + secondary flashover spread
        delta_t: dict[str, float] = {rid: 0.0 for rid in self.states}
        delta_s: dict[str, float] = {rid: 0.0 for rid in self.states}
        for a, b, oid, mode, init_deg in self._edges:
            ang = angles.get(oid, init_deg)
            eff_mode = "ajar" if oid in angles else mode
            cond = door_conductance(ang, eff_mode)
            sa, sb = self.states[a], self.states[b]
            flux_t = cond * 0.12 * (sa.temp_upper_c - sb.temp_upper_c) * step_dt
            flux_s = cond * 0.18 * (sa.smoke_density - sb.smoke_density) * step_dt
            delta_t[a] -= flux_t * 0.35
            delta_t[b] += flux_t
            delta_s[a] -= flux_s * 0.25
            delta_s[b] += flux_s

        for rid, st in self.states.items():
            st.temp_upper_c = max(AMBIENT_C, min(880.0, st.temp_upper_c + delta_t[rid]))
            st.temp_floor_c = AMBIENT_C + (st.temp_upper_c - AMBIENT_C) * 0.24
            st.smoke_density = max(0.0, min(1.0, st.smoke_density + delta_s[rid]))
            # Secondary ignition if adjacent room hot layer crosses pilot ignition threshold
            if not st.ignited and st.temp_upper_c >= 240.0:
                st.ignited = True
                st.ignited_at_s = round(t_s, 3)
                st.peak_hrr_kw = 550.0

        return {rid: st.to_dict() for rid, st in self.states.items()}

    def sample_temperature_c(self, x: float, y: float, z: float) -> float:
        """Query local 3D ambient gas temperature (°C) at world point `(x, y, z)`."""
        for r in self.spec.structure.rooms:
            (x0, y0), (x1, y1) = r.bounds_xy
            if x0 <= x <= x1 and y0 <= y <= y1 and (r.elevation_z - 0.1) <= z <= (r.elevation_z + r.ceiling_height + 0.1):
                st = self.states[r.room_id]
                h_frac = max(0.0, min(1.0, (z - r.elevation_z) / max(0.5, r.ceiling_height)))
                # Two-zone smooth stratification (hotter near ceiling)
                w_upper = 1.0 / (1.0 + math.exp(-8.0 * (h_frac - 0.52)))
                return round(st.temp_floor_c * (1.0 - w_upper) + st.temp_upper_c * w_upper, 2)
        return AMBIENT_C

    def sync_stage(self, stage: Any, t_s: float) -> dict[str, int]:
        """Update USD fire glow lights & causal soot-charred wall shaders on a live stage."""
        from pxr import Gf, UsdGeom, UsdLux

        fire_lights = 0
        charred_mats = 0
        flicker = 0.82 + 0.28 * math.sin(t_s * 17.3) * math.cos(t_s * 7.1)

        for rid, st in self.states.items():
            rm = self.rooms_by_id[rid]
            (x0, y0), (x1, y1) = rm.bounds_xy
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

            # Dynamic flickering fire glow light + emissive ember core in ignited rooms
            if st.ignited and st.hrr_kw > 20.0:
                lp = f"/World/Disturbances/Lights/FireGlow_{rid}"
                prim = stage.GetPrimAtPath(lp)
                if not prim or not prim.IsValid():
                    sl = UsdLux.SphereLight.Define(stage, lp)
                    sl.CreateRadiusAttr(0.45)
                    sl.CreateColorAttr(Gf.Vec3f(1.0, 0.36, 0.06))
                    UsdGeom.Xformable(sl.GetPrim()).AddTranslateOp().Set(
                        Gf.Vec3d(cx, cy, rm.elevation_z + 1.05)
                    )
                    prim = sl.GetPrim()
                intensity = max(1200.0, st.hrr_kw * 42.0 * flicker)
                attr = prim.GetAttribute("inputs:intensity")
                if attr:
                    attr.Set(float(intensity))
                fire_lights += 1

                # Subtle glowing ember bed + diffuse smoke haze alongside OpenVDB volumes (no glossy/conical proxies)
                fl_root = f"/World/Disturbances/FireFX_{rid}"
                if not stage.GetPrimAtPath(fl_root).IsValid():
                    from pxr import Sdf, UsdShade

                    UsdGeom.Xform.Define(stage, fl_root)
                    e_mat = UsdShade.Material.Define(stage, f"/World/Materials/FireEmbers_{rid}")
                    e_sh = UsdShade.Shader.Define(stage, f"/World/Materials/FireEmbers_{rid}/PreviewSurface")
                    e_sh.CreateIdAttr("UsdPreviewSurface")
                    e_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.04, 0.01))
                    e_sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(2.8, 0.65, 0.06))
                    e_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
                    e_mat.CreateSurfaceOutput().ConnectToSource(e_sh.ConnectableAPI(), "surface")

                    for ei, (ox, oy, rad_e) in enumerate(
                        [
                            (0.0, 0.0, 0.24),
                            (-0.22, 0.14, 0.16),
                            (0.19, -0.15, 0.18),
                            (-0.12, -0.18, 0.14),
                            (0.15, 0.18, 0.13),
                        ]
                    ):
                        eb = UsdGeom.Cube.Define(stage, f"{fl_root}/Ember_{ei}")
                        eb.CreateSizeAttr(1.0)
                        xf_e = UsdGeom.Xformable(eb.GetPrim())
                        xf_e.AddTranslateOp().Set(Gf.Vec3d(cx + ox, cy + oy, rm.elevation_z + 0.06))
                        xf_e.AddRotateZOp().Set(float(ei * 37.0))
                        xf_e.AddScaleOp().Set(Gf.Vec3f(rad_e * 1.4, rad_e * 0.9, 0.09))
                        UsdShade.MaterialBindingAPI(eb.GetPrim()).Bind(e_mat)

            # Causal soot/char darkening on room wall material (handles both textured PBR & solid preview shaders)
            if st.soot_exposure > 0.08:
                dark = max(0.09, 1.0 - 0.84 * st.soot_exposure)
                tex_sh = stage.GetPrimAtPath(f"/World/Materials/Wall_{rid}/DiffuseTexture")
                if tex_sh and tex_sh.IsValid():
                    sc_attr = tex_sh.GetAttribute("inputs:scale")
                    if not sc_attr or not sc_attr.IsValid():
                        from pxr import Sdf

                        sc_attr = tex_sh.CreateAttribute("inputs:scale", Sdf.ValueTypeNames.Float4)
                    sc_attr.Set(Gf.Vec4f(dark, dark * 0.93, dark * 0.86, 1.0))
                    charred_mats += 1
                wall_sh = stage.GetPrimAtPath(f"/World/Materials/Wall_{rid}/PreviewSurface")
                if wall_sh and wall_sh.IsValid():
                    c_attr = wall_sh.GetAttribute("inputs:diffuseColor")
                    r_attr = wall_sh.GetAttribute("inputs:roughness")
                    if c_attr and not c_attr.HasAuthoredConnections():
                        c_attr.Set(Gf.Vec3f(0.84 * dark, 0.78 * dark, 0.72 * dark))
                    if r_attr and not r_attr.HasAuthoredConnections():
                        r_attr.Set(min(0.98, 0.80 + 0.18 * st.soot_exposure))
                    if not (tex_sh and tex_sh.IsValid()):
                        charred_mats += 1

        return {"fire_lights": fire_lights, "charred_materials": charred_mats}

    def render_thermal_ir_frame(
        self,
        eye_xyz: tuple[float, float, float],
        look_xyz: tuple[float, float, float],
        *,
        width: int = 320,
        height: int = 180,
        fov_deg: float = 65.0,
        actor_positions: list[tuple[float, float, float]] | None = None,
        reference_rgb: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Synthesize a physical Thermal IR temperature map (°C) + Ironbow false-color RGB uint8.

        Penetrates optical smoke haze to expose human body heat (`36.8 C`), heated rooms,
        and active fire cores (`650-880 C`) cleanly for multimodal SAR datasets.
        """
        eye = np.asarray(eye_xyz, dtype=np.float64)
        look = np.asarray(look_xyz, dtype=np.float64)
        fwd = look - eye
        fwd = fwd / max(1e-8, float(np.linalg.norm(fwd)))
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right = right / np.linalg.norm(right)
        up = np.cross(right, fwd)

        # Base room thermal gradient (kept crisp so walls/architecture stay distinguishable at 20-34 C)
        cam_temp_floor = min(30.0, self.sample_temperature_c(eye[0], eye[1], eye[2] - 0.8))
        cam_temp_ceil = min(46.0, self.sample_temperature_c(eye[0], eye[1], eye[2] + 1.0))
        y_grid = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
        temp_c = np.broadcast_to(cam_temp_floor + (cam_temp_ceil - cam_temp_floor) * y_grid, (height, width)).copy()

        tan_hfov = math.tan(math.radians(fov_deg * 0.5))
        aspect = width / max(1, height)

        # Optional subtle architectural surface emissivity from aligned camera frame (simulates LWIR wall/furniture contrast)
        if reference_rgb is not None and reference_rgb.ndim == 3:
            from PIL import Image

            gray = np.asarray(
                Image.fromarray(reference_rgb[..., :3].astype(np.uint8)).resize((width, height)).convert("L"),
                dtype=np.float32,
            ) / 255.0
            # Edge & material luminance shading in 18-30 C band so furniture/windows remain recognizable in LWIR
            temp_c = np.clip(temp_c + (gray - 0.45) * 14.0, 18.0, 48.0)

        def _project_blob(
            world_pt: tuple[float, float, float],
            rad_m: float,
            peak_c: float,
            height_scale: float = 1.0,
            sharpness: float = 2.6,
        ) -> None:
            v = np.asarray(world_pt, dtype=np.float64) - eye
            z_d = float(np.dot(v, fwd))
            if z_d <= 0.35 or z_d > 28.0:
                return
            x_c = float(np.dot(v, right))
            y_c = float(np.dot(v, up))
            u_norm = x_c / (z_d * tan_hfov)
            v_norm = y_c / (z_d * tan_hfov / aspect)
            px = (u_norm * 0.5 + 0.5) * width
            py = (0.5 - v_norm * 0.5) * height
            rx = max(2.0, (rad_m / (z_d * tan_hfov)) * (width * 0.5))
            ry = max(2.0, rx * height_scale)
            x0_i, x1_i = max(0, int(px - rx * 1.5)), min(width, int(px + rx * 1.5) + 1)
            y0_i, y1_i = max(0, int(py - ry * 1.5)), min(height, int(py + ry * 1.5) + 1)
            if x0_i >= x1_i or y0_i >= y1_i:
                return
            yy, xx = np.mgrid[y0_i:y1_i, x0_i:x1_i]
            dist2 = ((xx - px) / rx) ** 2 + ((yy - py) / ry) ** 2
            mask = np.exp(-sharpness * dist2).astype(np.float32)
            blob_t = AMBIENT_C + (peak_c - AMBIENT_C) * mask
            temp_c[y0_i:y1_i, x0_i:x1_i] = np.maximum(temp_c[y0_i:y1_i, x0_i:x1_i], blob_t)

        # Project localized active fire cores & hot ceiling plume
        for rid, st in self.states.items():
            if not st.ignited or st.hrr_kw <= 10.0:
                continue
            rm = self.rooms_by_id[rid]
            (x0, y0), (x1, y1) = rm.bounds_xy
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            _project_blob((cx, cy, rm.elevation_z + 0.45), 0.42, min(880.0, 260.0 + st.hrr_kw * 0.65), height_scale=1.25, sharpness=3.2)
            _project_blob((cx, cy, rm.elevation_z + rm.ceiling_height - 0.35), 0.95, min(220.0, st.temp_upper_c * 0.45), height_scale=0.45, sharpness=2.8)

        # Project living humans / survivors (crisp 36.8 C head + torso + legs silhouette penetrating smoke!)
        for ax, ay, az in actor_positions or []:
            _project_blob((ax, ay, az + 1.58), 0.13, 37.4, height_scale=1.15, sharpness=3.8)
            _project_blob((ax, ay, az + 1.08), 0.21, 36.8, height_scale=1.85, sharpness=3.4)
            _project_blob((ax - 0.08, ay, az + 0.45), 0.11, 35.4, height_scale=2.6, sharpness=3.6)
            _project_blob((ax + 0.08, ay, az + 0.45), 0.11, 35.4, height_scale=2.6, sharpness=3.6)

        # Piecewise log-compressed Ironbow colormap (18..42 C expands human body contrast; 42..600 C maps fire to bright gold-white!)
        low_t = np.clip((temp_c - 18.0) / 26.0, 0.0, 1.0) * 0.68
        high_t = np.clip(np.log1p(np.maximum(0.0, temp_c - 44.0)) / math.log1p(650.0), 0.0, 1.0) * 0.32
        norm = np.clip(low_t + high_t, 0.0, 1.0)
        r_ch = np.clip(norm * 2.1 - 0.18, 0.0, 1.0)
        g_ch = np.clip(norm * 2.2 - 0.92, 0.0, 1.0)
        b_ch = np.clip(np.sin(norm * math.pi * 1.15) * 0.82 + np.clip((norm - 0.84) * 5.8, 0.0, 1.0), 0.0, 1.0)
        rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)
        return temp_c.astype(np.float32), np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    def snapshot(self) -> dict[str, Any]:
        return {
            "last_t": self.last_t,
            "states": {rid: st.to_dict() for rid, st in self.states.items()},
            "sprinkler_events": list(self.sprinkler_events),
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.last_t = float(data.get("last_t", 0.0))
        self.sprinkler_events = list(data.get("sprinkler_events", []))
        for rid, sdict in data.get("states", {}).items():
            if rid in self.states:
                st = self.states[rid]
                st.hrr_kw = float(sdict["hrr_kw"])
                st.temp_upper_c = float(sdict["temp_upper_c"])
                st.temp_floor_c = float(sdict["temp_floor_c"])
                st.smoke_density = float(sdict["smoke_density"])
                st.soot_exposure = float(sdict["soot_exposure"])
                st.sprinkler_active = bool(sdict["sprinkler_active"])
                st.ignited = bool(sdict["ignited"])
                st.ignited_at_s = sdict.get("ignited_at_s")
