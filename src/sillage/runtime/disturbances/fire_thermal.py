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
from sillage.runtime.stage_paths import (
    floor_stage_prefix,
    has_streaming_floors,
    is_floor_loaded,
    normalize_world_root,
)
from sillage.specs.structure import contains, is_axis_aligned, polygon_interior_point, rectangles
from sillage.specs.world_spec import RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.damage.operators.flood_water import _room_area_m2


AMBIENT_C = 22.0
_MAX_SUBSTEP_S = 0.25


def _room_interior_xy(room: RoomSpec) -> tuple[float, float]:
    poly = outline(room)
    if is_axis_aligned(poly):
        rects = list(rectangles(poly))
        if rects:
            (x0, y0), (x1, y1) = max(rects, key=lambda rc: (rc[1][0] - rc[0][0]) * (rc[1][1] - rc[0][1]))
            return (0.5 * (x0 + x1), 0.5 * (y0 + y1))
    return polygon_interior_point(poly)


def _point_in_poly_tol(poly: list[tuple[float, float]], x: float, y: float, eps: float = 1e-4) -> bool:
    if contains(poly, x, y):
        return True
    for dx, dy in ((eps, eps), (-eps, -eps), (eps, -eps), (-eps, eps)):
        if contains(poly, x + dx, y + dy):
            return True
    return False


@dataclass
class RoomThermalState:
    room_id: str
    floor_index: int
    area_m2: float
    ceiling_h: float
    is_source: bool = False
    peak_hrr_kw: float = 0.0
    start_time_s: float = 0.0
    end_time_s: float = float("inf")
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
            "ignited_at_s": round(self.ignited_at_s, 3) if self.ignited_at_s is not None else None,
        }


class FireThermalEngine:
    """Two-zone room fire, door-gated thermal/smoke spread, sprinkler coupling & Thermal IR."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
        self._room_polygons = {r.room_id: outline(r) for r in spec.structure.rooms}
        self.states: dict[str, RoomThermalState] = {}
        for r in spec.structure.rooms:
            area = _room_area_m2(r, spec)
            self.states[r.room_id] = RoomThermalState(
                room_id=r.room_id,
                floor_index=r.floor_index,
                area_m2=area,
                ceiling_h=r.ceiling_height,
            )

        # Adjacency edges: (room_a, room_b, opening_id, default_mode, default_angle)
        self._edges: list[tuple[str, str, str, str, float]] = []
        seen_edge_keys: set[tuple[str, str, str]] = set()
        for op in spec.structure.openings:
            a, b = op.connects
            if a in self.states and b in self.states:
                self._edges.append((a, b, op.opening_id, op.door_mode, float(op.initial_angle_deg)))
                seen_edge_keys.add((min(a, b), max(a, b), op.opening_id))
        for r in spec.structure.rooms:
            for bc in r.attributes.get("breach_couplings", []) or []:
                nb = str(bc.get("to_room", ""))
                if nb not in self.states or nb == r.room_id:
                    continue
                bid = str(bc.get("breach_id") or f"breach_{min(r.room_id, nb)}_{max(r.room_id, nb)}")
                ek = (min(r.room_id, nb), max(r.room_id, nb), bid)
                if ek in seen_edge_keys:
                    continue
                seen_edge_keys.add(ek)
                self._edges.append((r.room_id, nb, bid, "none", 90.0))

        # Register any `thermal_fire` spatial fields authored in spec
        for sf in spec.disturbances.spatial_fields:
            if sf.channel == "thermal_fire" and sf.host_unit_id in self.states:
                st = self.states[sf.host_unit_id]
                st.is_source = True
                st.peak_hrr_kw = float(sf.params.get("peak_hrr_kw", 850.0))
                st.start_time_s = float(sf.active_window_s[0]) if sf.active_window_s else 0.0
                st.end_time_s = (
                    float(sf.active_window_s[1])
                    if (sf.active_window_s and len(sf.active_window_s) > 1)
                    else float("inf")
                )
                st.sprinkler_enabled = bool(sf.params.get("sprinkler_enabled", True))

        self._initial_sources: dict[str, tuple[bool, float, float, float, bool]] = {
            rid: (st.is_source, st.peak_hrr_kw, st.start_time_s, st.end_time_s, st.sprinkler_enabled)
            for rid, st in self.states.items()
        }
        self.last_t: float = 0.0
        self.sprinkler_events: list[dict[str, Any]] = []
        self._orig_wall_shaders: dict[str, dict[str, Any]] = {}

    def ignite_room(
        self,
        room_id: str,
        *,
        peak_hrr_kw: float = 850.0,
        start_time_s: float = 0.0,
        end_time_s: float = float("inf"),
        sprinkler_enabled: bool = True,
    ) -> None:
        st = self.states[room_id]
        st.is_source = True
        st.peak_hrr_kw = float(peak_hrr_kw)
        st.start_time_s = float(start_time_s)
        st.end_time_s = float(end_time_s)
        st.sprinkler_enabled = bool(sprinkler_enabled)
        self._initial_sources[room_id] = (
            st.is_source,
            st.peak_hrr_kw,
            st.start_time_s,
            st.end_time_s,
            st.sprinkler_enabled,
        )

    def reset(self) -> None:
        """Reset thermal/smoke/sprinkler dynamics back to t=0 ambient conditions."""
        for rid, st in self.states.items():
            is_src, peak_hrr, t0, t1, spr = self._initial_sources[rid]
            st.is_source = is_src
            st.peak_hrr_kw = peak_hrr
            st.start_time_s = t0
            st.end_time_s = t1
            st.sprinkler_enabled = spr
            st.hrr_kw = 0.0
            st.temp_upper_c = AMBIENT_C
            st.temp_floor_c = AMBIENT_C
            st.smoke_density = 0.0
            st.soot_exposure = 0.0
            st.sprinkler_active = False
            st.ignited = False
            st.ignited_at_s = None
        self.last_t = 0.0
        self.sprinkler_events = []

    def step(
        self,
        t_s: float,
        *,
        door_angles_deg: dict[str, float] | None = None,
        dt: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Advance two-zone room thermal, HRR, smoke, soot char & sprinkler dynamics.

        Uses exact elapsed-time substepping (zero time dilation at 60 Hz or large steps) and
        treats non-advancing or overlapping intervals as a no-op.
        """
        t_end = float(t_s)
        if t_end <= self.last_t + 1e-12:
            return {rid: st.to_dict() for rid, st in self.states.items()}

        if dt is None:
            t_prev = self.last_t
        else:
            dt_f = float(dt)
            if dt_f <= 1e-12:
                self.last_t = t_end
                return {rid: st.to_dict() for rid, st in self.states.items()}
            t_prev = max(self.last_t, t_end - dt_f)

        raw_dt = t_end - t_prev
        if raw_dt <= 1e-12:
            self.last_t = max(self.last_t, t_end)
            return {rid: st.to_dict() for rid, st in self.states.items()}

        angles = door_angles_deg or {}
        n_sub = max(1, int(math.ceil(raw_dt / _MAX_SUBSTEP_S)))
        sub_dt = raw_dt / n_sub

        for k in range(n_sub):
            sub_t0 = t_prev + k * sub_dt
            sub_t1 = t_end if k == n_sub - 1 else (t_prev + (k + 1) * sub_dt)

            # 1. Local combustion HRR & sprinkler actuation
            for st in self.states.values():
                if st.is_source and sub_t1 >= st.start_time_s and not st.ignited:
                    st.ignited = True
                    st.ignited_at_s = max(sub_t0, st.start_time_s)

                if st.ignited:
                    burn_t0 = max(sub_t0, st.ignited_at_s if st.ignited_at_s is not None else sub_t0)
                    burn_t1 = min(sub_t1, st.end_time_s)
                    eff_dt = max(0.0, burn_t1 - burn_t0)
                    if eff_dt > 0.0:
                        age = max(0.0, 0.5 * (burn_t0 + burn_t1) - (st.ignited_at_s or 0.0))
                        # Classic NFPA t-squared fast fire growth curve (alpha = 0.047 kW/s^2)
                        raw_hrr = min(st.peak_hrr_kw or 650.0, 25.0 + 0.047 * (age * 3.0) ** 2 + 12.0 * age)
                        if st.sprinkler_enabled and st.temp_upper_c >= 68.0 and not st.sprinkler_active:
                            st.sprinkler_active = True
                            self.sprinkler_events.append(
                                {"room_id": st.room_id, "floor_index": st.floor_index, "time_s": round(sub_t1, 3)}
                            )
                        st.hrr_kw = raw_hrr * (0.42 if st.sprinkler_active else 1.0)
                    else:
                        st.hrr_kw = 0.0
                else:
                    eff_dt = 0.0
                    st.hrr_kw = 0.0

                # Upper hot-gas layer temperature ODE (McCaffrey-Quintiere-Harkleroad inspired)
                heat_gain = (st.hrr_kw / max(12.0, st.area_m2 * 1.4)) * 18.0
                cooling = (st.temp_upper_c - AMBIENT_C) * (0.045 if not st.sprinkler_active else 0.14)
                st.temp_upper_c = max(AMBIENT_C, min(880.0, st.temp_upper_c + heat_gain * eff_dt - cooling * sub_dt))
                st.temp_floor_c = AMBIENT_C + (st.temp_upper_c - AMBIENT_C) * 0.24

                if st.hrr_kw > 1.0 and eff_dt > 0.0:
                    st.smoke_density = min(1.0, st.smoke_density + 0.032 * (st.hrr_kw / 400.0) * eff_dt)
                else:
                    st.smoke_density = max(0.0, st.smoke_density * math.exp(-0.015 * sub_dt))

                # Cumulative soot/char exposure integral (permanent causal darkening!)
                if st.temp_upper_c > 85.0:
                    st.soot_exposure = min(1.0, st.soot_exposure + ((st.temp_upper_c - 85.0) / 1400.0) * sub_dt)

            # 2. Door-angle-gated room-to-room thermal & smoke advection + secondary flashover spread
            delta_t: dict[str, float] = {rid: 0.0 for rid in self.states}
            delta_s: dict[str, float] = {rid: 0.0 for rid in self.states}
            for a, b, oid, mode, init_deg in self._edges:
                ang = angles.get(oid, init_deg)
                eff_mode = "ajar" if oid in angles else mode
                cond = door_conductance(ang, eff_mode)
                sa, sb = self.states[a], self.states[b]
                diff_t = sa.temp_upper_c - sb.temp_upper_c
                if diff_t >= 0.0:
                    flux_t = cond * 0.12 * diff_t * sub_dt
                    delta_t[a] -= flux_t * 0.35
                    delta_t[b] += flux_t
                else:
                    flux_t = cond * 0.12 * (-diff_t) * sub_dt
                    delta_t[b] -= flux_t * 0.35
                    delta_t[a] += flux_t

                diff_s = sa.smoke_density - sb.smoke_density
                if diff_s >= 0.0:
                    flux_s = cond * 0.18 * diff_s * sub_dt
                    delta_s[a] -= flux_s * 0.25
                    delta_s[b] += flux_s
                else:
                    flux_s = cond * 0.18 * (-diff_s) * sub_dt
                    delta_s[b] -= flux_s * 0.25
                    delta_s[a] += flux_s

            for rid, st in self.states.items():
                st.temp_upper_c = max(AMBIENT_C, min(880.0, st.temp_upper_c + delta_t[rid]))
                st.temp_floor_c = AMBIENT_C + (st.temp_upper_c - AMBIENT_C) * 0.24
                st.smoke_density = max(0.0, min(1.0, st.smoke_density + delta_s[rid]))
                # Secondary ignition if adjacent room hot layer crosses pilot ignition threshold
                if not st.ignited and st.temp_upper_c >= 240.0:
                    st.ignited = True
                    st.ignited_at_s = sub_t1
                    st.peak_hrr_kw = 550.0

        self.last_t = t_end
        return {rid: st.to_dict() for rid, st in self.states.items()}

    def sample_temperature_c(self, x: float, y: float, z: float) -> float:
        """Query local 3D ambient gas temperature (°C) at world point `(x, y, z)` using true room polygons."""
        fx, fy, fz = float(x), float(y), float(z)
        matched = None
        for r in self.spec.structure.rooms:
            if (r.elevation_z - 0.1) <= fz <= (r.elevation_z + r.ceiling_height + 0.1):
                if contains(self._room_polygons[r.room_id], fx, fy):
                    matched = r
                    break
        if matched is None:
            for r in self.spec.structure.rooms:
                if (r.elevation_z - 0.1) <= fz <= (r.elevation_z + r.ceiling_height + 0.1):
                    if _point_in_poly_tol(self._room_polygons[r.room_id], fx, fy):
                        matched = r
                        break
        if matched is not None:
            st = self.states[matched.room_id]
            h_frac = max(0.0, min(1.0, (fz - matched.elevation_z) / max(0.5, matched.ceiling_height)))
            # Two-zone smooth stratification (hotter near ceiling)
            w_upper = 1.0 / (1.0 + math.exp(-8.0 * (h_frac - 0.52)))
            return round(st.temp_floor_c * (1.0 - w_upper) + st.temp_upper_c * w_upper, 2)
        return AMBIENT_C

    def sync_stage(
        self,
        stage: Any,
        t_s: float,
        *,
        world_root: str = "/World",
        cleanup: bool = False,
    ) -> dict[str, int]:
        """Update USD fire glow lights & causal soot-charred wall shaders on a live stage."""
        if stage is None:
            return {"fire_lights": 0, "charred_materials": 0}
        from pxr import Gf, UsdGeom, UsdLux

        root = normalize_world_root(world_root)
        if cleanup:
            for shader_path, orig in list(self._orig_wall_shaders.items()):
                sh = stage.GetPrimAtPath(shader_path)
                if not sh or not sh.IsValid():
                    continue
                if "scale" in orig:
                    sc_attr = sh.GetAttribute("inputs:scale")
                    if sc_attr and sc_attr.IsValid():
                        sc_attr.Set(orig["scale"])
                else:
                    c_attr = sh.GetAttribute("inputs:diffuseColor")
                    r_attr = sh.GetAttribute("inputs:roughness")
                    if c_attr and orig.get("diffuseColor") is not None and not c_attr.HasAuthoredConnections():
                        c_attr.Set(orig["diffuseColor"])
                    if r_attr and orig.get("roughness") is not None and not r_attr.HasAuthoredConnections():
                        r_attr.Set(orig["roughness"])
            self._orig_wall_shaders.clear()
            for rid in self.states:
                for p in (
                    f"{root}/Disturbances/Lights/FireGlow_{rid}",
                    f"{root}/Disturbances/FireFX_{rid}",
                    f"{root}/Materials/FireEmbers_{rid}",
                ):
                    if stage.GetPrimAtPath(p).IsValid():
                        stage.RemovePrim(p)
            lights_dir = stage.GetPrimAtPath(f"{root}/Disturbances/Lights")
            if lights_dir and lights_dir.IsValid() and not list(lights_dir.GetChildren()):
                stage.RemovePrim(f"{root}/Disturbances/Lights")
            if has_streaming_floors(stage, root):
                for top_c in (f"{root}/Disturbances", f"{root}/Materials"):
                    c_prim = stage.GetPrimAtPath(top_c)
                    if c_prim and c_prim.IsValid() and not list(c_prim.GetChildren()):
                        stage.RemovePrim(top_c)
            return {"fire_lights": 0, "charred_materials": 0}

        is_streaming = has_streaming_floors(stage, root)
        fire_lights = 0
        charred_mats = 0
        flicker = 0.82 + 0.28 * math.sin(t_s * 17.3) * math.cos(t_s * 7.1)

        for rid, st in self.states.items():
            rm = self.rooms_by_id[rid]
            lp = f"{root}/Disturbances/Lights/FireGlow_{rid}"
            fl_root = f"{root}/Disturbances/FireFX_{rid}"
            if is_streaming and not is_floor_loaded(stage, rm.floor_index, root):
                lprim = stage.GetPrimAtPath(lp)
                if lprim and lprim.IsValid():
                    attr = lprim.GetAttribute("inputs:intensity")
                    if attr:
                        attr.Set(0.0)
                fprim = stage.GetPrimAtPath(fl_root)
                if fprim and fprim.IsValid():
                    UsdGeom.Imageable(fprim).MakeInvisible()
                continue

            cx, cy = _room_interior_xy(rm)

            # Dynamic flickering fire glow light + emissive ember core in ignited rooms
            if st.ignited and st.hrr_kw > 20.0:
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
                if not stage.GetPrimAtPath(fl_root).IsValid():
                    from pxr import Sdf, UsdShade

                    UsdGeom.Xform.Define(stage, fl_root)
                    ember_mat_path = f"{root}/Materials/FireEmbers_{rid}"
                    e_mat = UsdShade.Material.Define(stage, ember_mat_path)
                    e_sh = UsdShade.Shader.Define(stage, f"{ember_mat_path}/PreviewSurface")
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
                else:
                    UsdGeom.Imageable(stage.GetPrimAtPath(fl_root)).MakeVisible()
            else:
                lprim = stage.GetPrimAtPath(lp)
                if lprim and lprim.IsValid():
                    attr = lprim.GetAttribute("inputs:intensity")
                    if attr:
                        attr.Set(0.0)
                fprim = stage.GetPrimAtPath(fl_root)
                if fprim and fprim.IsValid():
                    UsdGeom.Imageable(fprim).MakeInvisible()

            # Causal soot/char darkening on room wall material (handles both monolithic & streaming floor subtrees)
            fl_prefix = floor_stage_prefix(stage, rm.floor_index, root)
            tex_path = f"{fl_prefix}/Materials/Wall_{rid}/DiffuseTex"
            if not stage.GetPrimAtPath(tex_path).IsValid():
                tex_path = f"{fl_prefix}/Materials/Wall_{rid}/DiffuseTexture"
            if not stage.GetPrimAtPath(tex_path).IsValid():
                tex_path = f"{root}/Materials/Wall_{rid}/DiffuseTex"
            wall_path = f"{fl_prefix}/Materials/Wall_{rid}/PreviewSurface"
            if not stage.GetPrimAtPath(wall_path).IsValid():
                wall_path = f"{root}/Materials/Wall_{rid}/PreviewSurface"
            if st.soot_exposure > 0.08:
                dark = max(0.09, 1.0 - 0.84 * st.soot_exposure)
                tex_sh = stage.GetPrimAtPath(tex_path)
                if tex_sh and tex_sh.IsValid():
                    sc_attr = tex_sh.GetAttribute("inputs:scale")
                    if not sc_attr or not sc_attr.IsValid():
                        from pxr import Sdf

                        sc_attr = tex_sh.CreateAttribute("inputs:scale", Sdf.ValueTypeNames.Float4)
                    if tex_path not in self._orig_wall_shaders:
                        cur_sc = sc_attr.Get()
                        self._orig_wall_shaders[tex_path] = {"scale": cur_sc if cur_sc is not None else Gf.Vec4f(1.0, 1.0, 1.0, 1.0)}
                    sc_attr.Set(Gf.Vec4f(dark, dark * 0.93, dark * 0.86, 1.0))
                    charred_mats += 1
                wall_sh = stage.GetPrimAtPath(wall_path)
                if wall_sh and wall_sh.IsValid():
                    c_attr = wall_sh.GetAttribute("inputs:diffuseColor")
                    r_attr = wall_sh.GetAttribute("inputs:roughness")
                    if wall_path not in self._orig_wall_shaders:
                        self._orig_wall_shaders[wall_path] = {
                            "diffuseColor": c_attr.Get() if (c_attr and not c_attr.HasAuthoredConnections()) else None,
                            "roughness": r_attr.Get() if (r_attr and not r_attr.HasAuthoredConnections()) else None,
                        }
                    if c_attr and not c_attr.HasAuthoredConnections():
                        c_attr.Set(Gf.Vec3f(0.84 * dark, 0.78 * dark, 0.72 * dark))
                    if r_attr and not r_attr.HasAuthoredConnections():
                        r_attr.Set(min(0.98, 0.80 + 0.18 * st.soot_exposure))
                    if not (tex_sh and tex_sh.IsValid()):
                        charred_mats += 1
            else:
                if tex_path in self._orig_wall_shaders:
                    tex_sh = stage.GetPrimAtPath(tex_path)
                    if tex_sh and tex_sh.IsValid():
                        sc_attr = tex_sh.GetAttribute("inputs:scale")
                        if sc_attr and sc_attr.IsValid():
                            sc_attr.Set(self._orig_wall_shaders[tex_path]["scale"])
                if wall_path in self._orig_wall_shaders:
                    wall_sh = stage.GetPrimAtPath(wall_path)
                    if wall_sh and wall_sh.IsValid():
                        orig = self._orig_wall_shaders[wall_path]
                        c_attr = wall_sh.GetAttribute("inputs:diffuseColor")
                        r_attr = wall_sh.GetAttribute("inputs:roughness")
                        if c_attr and orig.get("diffuseColor") is not None and not c_attr.HasAuthoredConnections():
                            c_attr.Set(orig["diffuseColor"])
                        if r_attr and orig.get("roughness") is not None and not r_attr.HasAuthoredConnections():
                            r_attr.Set(orig["roughness"])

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
            cx, cy = _room_interior_xy(rm)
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
        """Serialize full double-precision thermal/smoke state (JSON-safe without precision rounding)."""
        return {
            "last_t": float(self.last_t),
            "states": {
                rid: {
                    "is_source": bool(st.is_source),
                    "peak_hrr_kw": float(st.peak_hrr_kw),
                    "start_time_s": float(st.start_time_s),
                    "end_time_s": float(st.end_time_s) if math.isfinite(st.end_time_s) else None,
                    "sprinkler_enabled": bool(st.sprinkler_enabled),
                    "hrr_kw": float(st.hrr_kw),
                    "temp_upper_c": float(st.temp_upper_c),
                    "temp_floor_c": float(st.temp_floor_c),
                    "smoke_density": float(st.smoke_density),
                    "soot_exposure": float(st.soot_exposure),
                    "sprinkler_active": bool(st.sprinkler_active),
                    "ignited": bool(st.ignited),
                    "ignited_at_s": float(st.ignited_at_s) if st.ignited_at_s is not None else None,
                }
                for rid, st in self.states.items()
            },
            "sprinkler_events": list(self.sprinkler_events),
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.last_t = float(data.get("last_t", 0.0))
        self.sprinkler_events = list(data.get("sprinkler_events", []))
        for rid, sdict in data.get("states", {}).items():
            if rid in self.states:
                st = self.states[rid]
                if "is_source" in sdict:
                    st.is_source = bool(sdict["is_source"])
                if "peak_hrr_kw" in sdict:
                    st.peak_hrr_kw = float(sdict["peak_hrr_kw"])
                if "start_time_s" in sdict:
                    st.start_time_s = float(sdict["start_time_s"])
                if "end_time_s" in sdict:
                    raw_end = sdict["end_time_s"]
                    st.end_time_s = float("inf") if raw_end is None else float(raw_end)
                if "sprinkler_enabled" in sdict:
                    st.sprinkler_enabled = bool(sdict["sprinkler_enabled"])
                st.hrr_kw = float(sdict["hrr_kw"])
                st.temp_upper_c = float(sdict["temp_upper_c"])
                st.temp_floor_c = float(sdict["temp_floor_c"])
                st.smoke_density = float(sdict["smoke_density"])
                st.soot_exposure = float(sdict["soot_exposure"])
                st.sprinkler_active = bool(sdict["sprinkler_active"])
                st.ignited = bool(sdict["ignited"])
                raw_ig = sdict.get("ignited_at_s")
                st.ignited_at_s = float(raw_ig) if raw_ig is not None else None
