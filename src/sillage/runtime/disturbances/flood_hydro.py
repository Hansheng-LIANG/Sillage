"""W4 · 2.5D Room-Graph Shallow-Water Flood Solver, Cross-Floor Drainage & PhysX Buoyancy.

Models indoor inundation causally:
  - Volume-conserving shallow-water propagation across room openings gated by door angles & sills;
  - Vertical waterfall drainage through floor breach holes (`D7`) & stairwells to lower floors;
  - Real Archimedes buoyancy (`F_b = rho_w * g * V_submerged`) + flow drag on lightweight dynamic
    props (`chair`, `box`, `trashcan`, `cart`, `pallet_stack`) so furniture floats & jams doors;
  - Floor-isolated wading friction & drag queries (`sample_wading_state`) + translucent OpenUSD
    water surface meshes updated dynamically on stage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from sillage.runtime.disturbances.spatial_fields import door_conductance
from sillage.specs.world_spec import WorldSpec


WATER_DENSITY_KG_M3 = 1000.0
GRAVITY_MPS2 = 9.81


@dataclass
class RoomWaterState:
    room_id: str
    floor_index: int
    elevation_z: float
    area_m2: float
    depth_m: float = 0.0
    inflow_m3_per_s: float = 0.0
    start_time_s: float = 0.0
    max_depth_m: float = 0.85
    flow_vel_xy: tuple[float, float] = (0.0, 0.0)

    @property
    def volume_m3(self) -> float:
        return self.depth_m * self.area_m2

    def to_dict(self) -> dict[str, Any]:
        return {
            "room_id": self.room_id,
            "floor_index": self.floor_index,
            "depth_m": round(self.depth_m, 4),
            "volume_m3": round(self.volume_m3, 4),
            "flow_vel_xy": [round(self.flow_vel_xy[0], 3), round(self.flow_vel_xy[1], 3)],
        }


class FloodHydroEngine:
    """Volume-conserving room-graph flood inundation, cross-floor drainage & PhysX buoyancy."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
        self.states: dict[str, RoomWaterState] = {}
        for r in spec.structure.rooms:
            (x0, y0), (x1, y1) = r.bounds_xy
            area = max(4.0, (x1 - x0) * (y1 - y0))
            self.states[r.room_id] = RoomWaterState(
                room_id=r.room_id,
                floor_index=r.floor_index,
                elevation_z=float(r.elevation_z),
                area_m2=area,
            )

        # Horizontal doorway edges: (room_a, room_b, opening_id, width_m, mode, init_deg, dir_xy)
        self._edges: list[tuple[str, str, str, float, str, float, tuple[float, float]]] = []
        for op in spec.structure.openings:
            a, b = op.connects
            if a in self.states and b in self.states:
                ra, rb = self.rooms_by_id[a], self.rooms_by_id[b]
                if ra.floor_index != rb.floor_index:
                    continue
                ca = (0.5 * (ra.bounds_xy[0][0] + ra.bounds_xy[1][0]), 0.5 * (ra.bounds_xy[0][1] + ra.bounds_xy[1][1]))
                cb = (0.5 * (rb.bounds_xy[0][0] + rb.bounds_xy[1][0]), 0.5 * (rb.bounds_xy[0][1] + rb.bounds_xy[1][1]))
                dx, dy = cb[0] - ca[0], cb[1] - ca[1]
                dn = max(1e-6, math.hypot(dx, dy))
                self._edges.append((a, b, op.opening_id, float(op.width_m), op.door_mode, float(op.initial_angle_deg), (dx / dn, dy / dn)))

        # Vertical breach/cutout drainage edges: (upper_room_id, lower_room_id, cutout_area_m2)
        self._vertical_drains: list[tuple[str, str, float]] = []
        for r in spec.structure.rooms:
            if r.floor_index <= 0:
                continue
            cuts = list(r.attributes.get("floor_cutouts", []))
            for c in cuts:
                b = c["bounds_xy"] if isinstance(c, dict) else c
                (qx0, qy0), (qx1, qy1) = b
                c_area = max(0.1, (qx1 - qx0) * (qy1 - qy0))
                # Find overlapping room directly below
                best_low = None
                best_ov = 0.0
                for cand in spec.structure.rooms:
                    if cand.floor_index != r.floor_index - 1:
                        continue
                    (lx0, ly0), (lx1, ly1) = cand.bounds_xy
                    ov = max(0.0, min(qx1, lx1) - max(qx0, lx0)) * max(0.0, min(qy1, ly1) - max(qy0, ly0))
                    if ov > best_ov:
                        best_ov = ov
                        best_low = cand.room_id
                if best_low is not None:
                    self._vertical_drains.append((r.room_id, best_low, c_area))

        # Register any `flood_water` spatial fields authored in spec
        for sf in spec.disturbances.spatial_fields:
            if sf.channel == "flood_water" and sf.host_unit_id in self.states:
                st = self.states[sf.host_unit_id]
                st.inflow_m3_per_s = float(sf.params.get("inflow_m3_per_s", 0.45))
                st.max_depth_m = float(sf.params.get("max_depth_m", 0.65))
                st.start_time_s = float(sf.active_window_s[0]) if sf.active_window_s else 0.0

        self.last_t: float = 0.0
        self.total_injected_m3: float = 0.0

    def add_water_source(
        self,
        room_id: str,
        *,
        inflow_m3_per_s: float = 0.45,
        start_time_s: float = 0.0,
        max_depth_m: float = 0.65,
    ) -> None:
        st = self.states[room_id]
        st.inflow_m3_per_s = float(inflow_m3_per_s)
        st.start_time_s = float(start_time_s)
        st.max_depth_m = float(max_depth_m)

    def step(
        self,
        t_s: float,
        *,
        door_angles_deg: dict[str, float] | None = None,
        dt: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Advance volume-conserving 2.5D shallow-water inundation & cross-floor breach drainage."""
        step_dt = max(0.05, min(2.0, (t_s - self.last_t) if dt is None else float(dt)))
        self.last_t = float(t_s)
        angles = door_angles_deg or {}

        # 1. Source inflow (clamped at max_depth_m)
        for st in self.states.values():
            if st.inflow_m3_per_s > 0.0 and t_s >= st.start_time_s and st.depth_m < st.max_depth_m:
                add_v = min(st.inflow_m3_per_s * step_dt, (st.max_depth_m - st.depth_m) * st.area_m2)
                st.depth_m += add_v / st.area_m2
                self.total_injected_m3 += add_v
            st.flow_vel_xy = (0.0, 0.0)

        # 2. Horizontal doorway exchange (strict volume conservation!)
        dvol: dict[str, float] = {rid: 0.0 for rid in self.states}
        vel_acc: dict[str, list[float]] = {rid: [0.0, 0.0] for rid in self.states}
        sill_m = 0.02
        for a, b, oid, width_m, mode, init_deg, (ux, uy) in self._edges:
            sa, sb = self.states[a], self.states[b]
            dh = sa.depth_m - sb.depth_m
            if abs(dh) < 1e-4:
                continue
            hi = sa if dh > 0 else sb
            if hi.depth_m <= sill_m:
                continue
            ang = angles.get(oid, init_deg)
            eff_mode = "ajar" if oid in angles else mode
            # Even closed doors leak slightly underneath (min 0.08 gap factor)
            gap = max(0.08, door_conductance(ang, eff_mode))
            h_eff = max(0.0, hi.depth_m - sill_m)
            # Weir / orifice discharge capped at 40% of head difference to keep explicit step stable
            q_m3s = 0.55 * width_m * gap * h_eff * math.sqrt(2.0 * GRAVITY_MPS2 * abs(dh))
            max_eq_v = 0.42 * abs(dh) / (1.0 / sa.area_m2 + 1.0 / sb.area_m2)
            dv = min(q_m3s * step_dt, max_eq_v)
            if dh > 0:
                dvol[a] -= dv
                dvol[b] += dv
                spd = min(1.8, dv / max(0.05, width_m * h_eff * step_dt))
                vel_acc[a][0] += ux * spd
                vel_acc[a][1] += uy * spd
                vel_acc[b][0] += ux * spd
                vel_acc[b][1] += uy * spd
            else:
                dvol[b] -= dv
                dvol[a] += dv
                spd = min(1.8, dv / max(0.05, width_m * h_eff * step_dt))
                vel_acc[a][0] -= ux * spd
                vel_acc[a][1] -= uy * spd
                vel_acc[b][0] -= ux * spd
                vel_acc[b][1] -= uy * spd

        # 3. Cross-floor waterfall drainage through floor breach cutouts!
        for up_id, low_id, c_area in self._vertical_drains:
            su = self.states[up_id]
            if su.depth_m > 0.03:
                q_drop = 0.65 * math.sqrt(c_area) * su.depth_m * math.sqrt(2.0 * GRAVITY_MPS2 * su.depth_m)
                dv = min(q_drop * step_dt, (su.depth_m - 0.02) * su.area_m2 * 0.6)
                dvol[up_id] -= dv
                dvol[low_id] += dv

        for rid, st in self.states.items():
            new_v = max(0.0, st.volume_m3 + dvol[rid])
            st.depth_m = new_v / st.area_m2
            st.flow_vel_xy = (vel_acc[rid][0], vel_acc[rid][1])

        return {rid: st.to_dict() for rid, st in self.states.items()}

    def total_water_volume_m3(self) -> float:
        return round(sum(st.volume_m3 for st in self.states.values()), 5)

    def sample_wading_state(self, x: float, y: float, z: float) -> dict[str, Any]:
        """Return floor-isolated `(water_depth_m, friction_mu, drag_coeff, flow_vel_xy)`."""
        for r in self.spec.structure.rooms:
            (x0, y0), (x1, y1) = r.bounds_xy
            if x0 <= x <= x1 and y0 <= y <= y1 and abs(z - r.elevation_z) <= 0.85:
                st = self.states[r.room_id]
                d = st.depth_m
                # Shallow water drops floor friction sharply; deeper water adds wading drag
                mu = 2.0 if d < 0.01 else max(0.22, 1.4 - 2.4 * min(0.5, d))
                drag = 0.0 if d < 0.01 else round(18.0 * d, 3)
                return {
                    "room_id": r.room_id,
                    "floor_index": r.floor_index,
                    "water_depth_m": round(d, 4),
                    "friction_mu": round(mu, 3),
                    "drag_coeff": drag,
                    "flow_vel_xy": list(st.flow_vel_xy),
                }
        return {"room_id": None, "floor_index": None, "water_depth_m": 0.0, "friction_mu": 2.0, "drag_coeff": 0.0, "flow_vel_xy": [0.0, 0.0]}

    def compute_buoyancy_and_drag(
        self,
        *,
        room_id: str,
        prop_mass_kg: float,
        prop_size_xyz: tuple[float, float, float],
        prop_bottom_z: float,
        prop_vel_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, Any]:
        """Compute Archimedes upward buoyancy & hydrodynamic drift force on a dynamic prop."""
        st = self.states.get(room_id)
        if st is None or st.depth_m <= 0.01:
            return {"submerged_ratio": 0.0, "buoyancy_z_n": 0.0, "net_z_n": -prop_mass_kg * GRAVITY_MPS2, "floating": False, "drag_force_n": [0.0, 0.0, 0.0]}

        water_top_z = st.elevation_z + st.depth_m
        sx, sy, sz = [max(0.05, float(v)) for v in prop_size_xyz]
        sub_h = max(0.0, min(sz, water_top_z - prop_bottom_z))
        sub_ratio = sub_h / sz
        if sub_ratio <= 0.0:
            return {"submerged_ratio": 0.0, "buoyancy_z_n": 0.0, "net_z_n": -prop_mass_kg * GRAVITY_MPS2, "floating": False, "drag_force_n": [0.0, 0.0, 0.0]}

        # Effective displaced volume (furniture isn't a solid block; 0.32 fill factor for chairs/boxes/carts)
        displaced_vol = sx * sy * sub_h * 0.32
        f_buoy = WATER_DENSITY_KG_M3 * GRAVITY_MPS2 * displaced_vol
        weight = prop_mass_kg * GRAVITY_MPS2
        # Horizontal current drag pushing floating items toward doorways
        rel_vx = st.flow_vel_xy[0] - prop_vel_xyz[0]
        rel_vy = st.flow_vel_xy[1] - prop_vel_xyz[1]
        rel_vz = -prop_vel_xyz[2]
        area_xy = max(0.05, max(sx, sy) * sub_h)
        fx = 0.5 * WATER_DENSITY_KG_M3 * 0.85 * area_xy * rel_vx * abs(rel_vx) * 0.25
        fy = 0.5 * WATER_DENSITY_KG_M3 * 0.85 * area_xy * rel_vy * abs(rel_vy) * 0.25
        fz_damp = 45.0 * sub_ratio * rel_vz
        return {
            "submerged_ratio": round(sub_ratio, 4),
            "buoyancy_z_n": round(f_buoy, 3),
            "net_z_n": round(f_buoy - weight, 3),
            "floating": f_buoy > weight,
            "drag_force_n": [round(fx, 3), round(fy, 3), round(fz_damp, 3)],
        }

    def sync_water_meshes(self, stage: Any) -> int:
        """Create or update translucent OpenUSD water surface meshes for all flooded rooms."""
        from pxr import Gf, UsdGeom

        from sillage.worldgen.compiler.primitives import _create_box_mesh, _define_pbr_material

        water_root = "/World/Disturbances/FloodWater"
        if not stage.GetPrimAtPath(water_root).IsValid():
            UsdGeom.Xform.Define(stage, water_root)
        mat_path = "/World/Materials/DynamicFloodWater"
        if not stage.GetPrimAtPath(mat_path).IsValid():
            w_mat = _define_pbr_material(
                stage,
                mat_path,
                color_rgb=(0.10, 0.34, 0.42),
                roughness=0.05,
                metallic=0.14,
                opacity=0.64,
            )
        else:
            from pxr import UsdShade

            w_mat = UsdShade.Material.Get(stage, mat_path)

        active = 0
        for rid, st in self.states.items():
            p_path = f"{water_root}/Water_{rid}"
            if st.depth_m < 0.015:
                prim = stage.GetPrimAtPath(p_path)
                if prim and prim.IsValid():
                    UsdGeom.Imageable(prim).MakeInvisible()
                continue
            rm = self.rooms_by_id[rid]
            (x0, y0), (x1, y1) = rm.bounds_xy
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            sx, sy = max(0.2, x1 - x0 - 0.14), max(0.2, y1 - y0 - 0.14)
            z_top = rm.elevation_z + st.depth_m
            z_mid = rm.elevation_z + 0.5 * st.depth_m
            h_vol = max(0.02, st.depth_m)
            prim = stage.GetPrimAtPath(p_path)
            if not prim or not prim.IsValid():
                _create_box_mesh(
                    stage,
                    p_path,
                    center=(cx, cy, z_mid),
                    size=(sx, sy, h_vol),
                    visual_mat=w_mat,
                    collider=False,
                )
            else:
                UsdGeom.Imageable(prim).MakeVisible()
                xf = UsdGeom.Xformable(prim)
                ops = xf.GetOrderedXformOps()
                if ops:
                    ops[0].Set(Gf.Vec3d(cx, cy, z_top - 0.01))
            active += 1
        return active

    def step_physx_buoyancy(self, stage: Any, dt: float) -> int:
        """Apply Archimedes buoyancy & flow-current drift to submerged dynamic props on stage."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        props_root = stage.GetPrimAtPath("/World/Props")
        if not props_root or not props_root.IsValid():
            return 0
        prop_meta = {p.prop_id: p for p in self.spec.props}
        floated = 0
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        for prim in props_root.GetChildren():
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            rb = UsdPhysics.RigidBodyAPI(prim)
            if rb.GetKinematicEnabledAttr().Get() or not rb.GetRigidBodyEnabledAttr().Get():
                continue
            pid = prim.GetName()
            pspec = prop_meta.get(pid)
            if pspec is None:
                continue
            rng_b = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if rng_b.IsEmpty():
                pos = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
                bottom_z = float(pos[2])
            else:
                bmin, bmax = rng_b.GetMin(), rng_b.GetMax()
                pos = (0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), float(bmin[2]))
                bottom_z = float(bmin[2])
            wading = self.sample_wading_state(float(pos[0]), float(pos[1]), bottom_z)
            rid_live = wading["room_id"] or pspec.room_id
            st = self.states.get(rid_live)
            if st is None or st.depth_m <= 0.03:
                continue
            sz = tuple(float(v) for v in pspec.attributes.get("size_xyz", (0.45, 0.45, 0.45)))
            mass = float(pspec.mass_kg or 4.0)
            vel_attr = rb.GetVelocityAttr()
            v_cur = tuple(float(x) for x in (vel_attr.Get() or (0.0, 0.0, 0.0)))
            res = self.compute_buoyancy_and_drag(
                room_id=rid_live,
                prop_mass_kg=mass,
                prop_size_xyz=sz,  # type: ignore[arg-type]
                prop_bottom_z=bottom_z,
                prop_vel_xyz=v_cur,  # type: ignore[arg-type]
            )
            if res["submerged_ratio"] > 0.05:
                fx, fy, fz_d = res["drag_force_n"]
                az = (res["buoyancy_z_n"] + fz_d) / max(0.5, mass)
                nv = Gf.Vec3f(
                    float(max(-1.5, min(1.5, v_cur[0] + (fx / max(0.5, mass)) * dt))),
                    float(max(-1.5, min(1.5, v_cur[1] + (fy / max(0.5, mass)) * dt))),
                    float(max(-1.2, min(1.2, v_cur[2] + az * dt))),
                )
                vel_attr.Set(nv)
                if res["floating"]:
                    floated += 1
        return floated

    def snapshot(self) -> dict[str, Any]:
        return {
            "last_t": self.last_t,
            "total_injected_m3": self.total_injected_m3,
            "states": {rid: st.to_dict() for rid, st in self.states.items()},
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.last_t = float(data.get("last_t", 0.0))
        self.total_injected_m3 = float(data.get("total_injected_m3", 0.0))
        for rid, sdict in data.get("states", {}).items():
            if rid in self.states:
                st = self.states[rid]
                st.depth_m = float(sdict["depth_m"])
                fv = sdict.get("flow_vel_xy", [0.0, 0.0])
                st.flow_vel_xy = (float(fv[0]), float(fv[1]))
