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
from sillage.runtime.stage_paths import (
    has_streaming_floors,
    is_floor_loaded,
    iter_loaded_prop_roots,
    normalize_world_root,
)
from sillage.specs.structure import (
    contains,
    is_axis_aligned,
    polygon_interior_point,
    rect_polygon_overlap_area,
    rectangles,
)
from sillage.specs.world_spec import RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.damage.operators.flood_water import (
    _room_area_m2,
    decompose_room_floor_rects,
)
from sillage.worldgen.navigation.traversability3d import room_floor_cutouts


WATER_DENSITY_KG_M3 = 1000.0
GRAVITY_MPS2 = 9.81
_MAX_SUBSTEP_S = 0.25


def _rect_poly_overlap_area(
    rect_xy: tuple[tuple[float, float], tuple[float, float]],
    poly: list[tuple[float, float]],
) -> float:
    """Exact 2D overlap area between an axis-aligned rectangle and any simple polygon."""
    return rect_polygon_overlap_area(rect_xy, poly)


def _room_interior_xy(room: RoomSpec) -> tuple[float, float]:
    """Return a point guaranteed strictly inside a (possibly concave or oblique) room polygon."""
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
class RoomWaterState:
    room_id: str
    floor_index: int
    elevation_z: float
    area_m2: float
    depth_m: float = 0.0
    inflow_m3_per_s: float = 0.0
    start_time_s: float = 0.0
    end_time_s: float = float("inf")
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
        self._room_polygons = {r.room_id: outline(r) for r in spec.structure.rooms}
        self.states: dict[str, RoomWaterState] = {}
        for r in spec.structure.rooms:
            area = _room_area_m2(r, spec)
            self.states[r.room_id] = RoomWaterState(
                room_id=r.room_id,
                floor_index=r.floor_index,
                elevation_z=float(r.elevation_z),
                area_m2=area,
            )

        # Horizontal doorway & breach edges: (room_a, room_b, opening_id, width_m, mode, init_deg, dir_xy, sill_m)
        from sillage.worldgen.compiler.geometry import effective_door_angle_deg

        self._edges: list[tuple[str, str, str, float, str, float, tuple[float, float], float]] = []
        seen_edge_keys: set[tuple[Any, ...]] = set()
        for op in spec.structure.openings:
            a, b = op.connects
            if a in self.states and b in self.states:
                ra, rb = self.rooms_by_id[a], self.rooms_by_id[b]
                if ra.floor_index != rb.floor_index:
                    continue
                ca, cb = _room_interior_xy(ra), _room_interior_xy(rb)
                dx, dy = cb[0] - ca[0], cb[1] - ca[1]
                dn = max(1e-6, math.hypot(dx, dy))
                self._edges.append(
                    (a, b, op.opening_id, float(op.width_m), op.door_mode, effective_door_angle_deg(op), (dx / dn, dy / dn), 0.02)
                )
                seen_edge_keys.add((min(a, b), max(a, b), op.opening_id))
        for r in spec.structure.rooms:
            for bi_idx, bc in enumerate(r.attributes.get("breach_couplings", []) or []):
                nb = str(bc.get("to_room", ""))
                if nb not in self.states or nb == r.room_id:
                    continue
                rb = self.rooms_by_id[nb]
                if rb.floor_index != r.floor_index:
                    continue
                pair = (min(r.room_id, nb), max(r.room_id, nb))
                if bc.get("p0") and bc.get("p1"):
                    p0_t = (round(float(bc["p0"][0]), 3), round(float(bc["p0"][1]), 3))
                    p1_t = (round(float(bc["p1"][0]), 3), round(float(bc["p1"][1]), 3))
                    ek: tuple[Any, ...] = (pair, "seg", min(p0_t, p1_t), max(p0_t, p1_t))
                else:
                    bid = str(bc.get("breach_id") or bc.get("event_id") or f"breach_{r.room_id}_{nb}_{bi_idx}")
                    ek = (pair, "id", bid)
                if ek in seen_edge_keys:
                    continue
                seen_edge_keys.add(ek)
                ca, cb = _room_interior_xy(r), _room_interior_xy(rb)
                dx, dy = cb[0] - ca[0], cb[1] - ca[1]
                dn = max(1e-6, math.hypot(dx, dy))
                w_m = max(0.5, float(bc.get("width_m", 1.2)))
                # Use true breach sill height relative to floor (F05, e.g. 0.15 m instead of 0.02 m doorway)
                if "sill_z" in bc:
                    breach_sill = max(0.0, float(bc["sill_z"]) - float(r.elevation_z))
                else:
                    # Fallback: inspect room's wall_gaps for matching gap z0
                    dmg = r.attributes.get("damage", {}) or {}
                    raw_gaps = list(dmg.get("wall_gaps", []) or [])
                    if dmg.get("wall_gap"):
                        raw_gaps.append(dmg["wall_gap"])
                    sills = []
                    for g in raw_gaps:
                        if isinstance(g, dict) and "z0" in g:
                            sills.append(max(0.0, float(g["z0"]) - float(r.elevation_z)))
                        elif isinstance(g, (list, tuple)) and len(g) == 6:
                            sills.append(max(0.0, float(g[4]) - float(r.elevation_z)))
                    breach_sill = min(sills) if sills else 0.15
                bid_tag = str(bc.get("breach_id") or f"breach_{pair[0]}_{pair[1]}_{bi_idx}")
                self._edges.append((r.room_id, nb, bid_tag, w_m, "none", 90.0, (dx / dn, dy / dn), breach_sill))

        # Vertical breach/cutout/stairwell drainage edges: (upper_room_id, lower_room_id, overlap_area_m2)
        self._vertical_drains: list[tuple[str, str, float]] = []
        seen_drains: set[tuple[str, str, tuple[float, float, float, float]]] = set()
        for r in spec.structure.rooms:
            if r.floor_index <= 0:
                continue
            for (qx0, qy0), (qx1, qy1) in room_floor_cutouts(spec, r):
                rect_xy = ((float(qx0), float(qy0)), (float(qx1), float(qy1)))
                rkey = (round(rect_xy[0][0], 4), round(rect_xy[0][1], 4), round(rect_xy[1][0], 4), round(rect_xy[1][1], 4))
                # Match against true room polygons directly below (never bounding boxes)
                overlaps: list[tuple[str, float]] = []
                for cand in spec.structure.rooms:
                    if cand.floor_index != r.floor_index - 1:
                        continue
                    ov = _rect_poly_overlap_area(rect_xy, self._room_polygons[cand.room_id])
                    if ov > 0.05:
                        overlaps.append((cand.room_id, ov))
                for low_id, ov_area in overlaps:
                    dkey = (r.room_id, low_id, rkey)
                    if dkey not in seen_drains:
                        seen_drains.add(dkey)
                        self._vertical_drains.append((r.room_id, low_id, ov_area))

        # Register any `flood_water` spatial fields authored in spec:
        #   - Preserve pre-existing static `water_depth_m` snapshots (e.g. M11 static floods).
        #   - Only register active inflow sources when `inflow_m3_per_s` is explicitly declared (> 0).
        self._initial_depths: dict[str, float] = {rid: 0.0 for rid in self.states}
        for sf in spec.disturbances.spatial_fields:
            if (
                sf.channel == "flood_water"
                and sf.host_unit_id in self.states
                and not (sf.polygon_xy or sf.params.get("freeform_puddle"))
            ):
                st = self.states[sf.host_unit_id]
                raw_depth = sf.params.get("water_depth_m")
                if raw_depth is not None and float(raw_depth) > 0.0:
                    d0 = float(raw_depth)
                    st.depth_m = max(st.depth_m, d0)
                    self._initial_depths[sf.host_unit_id] = st.depth_m
                raw_inflow = sf.params.get("inflow_m3_per_s")
                if raw_inflow is not None and float(raw_inflow) > 0.0:
                    st.inflow_m3_per_s = float(raw_inflow)
                    st.max_depth_m = float(sf.params.get("max_depth_m", 0.65))
                    st.start_time_s = float(sf.active_window_s[0]) if sf.active_window_s else 0.0
                    st.end_time_s = (
                        float(sf.active_window_s[1])
                        if (sf.active_window_s and len(sf.active_window_s) > 1)
                        else float("inf")
                    )

        self._initial_sources: dict[str, tuple[float, float, float, float]] = {
            rid: (st.inflow_m3_per_s, st.start_time_s, st.end_time_s, st.max_depth_m)
            for rid, st in self.states.items()
        }
        self.initial_volume_m3: float = sum(st.volume_m3 for st in self.states.values())
        self.last_t: float = 0.0
        self.total_injected_m3: float = 0.0

    def add_water_source(
        self,
        room_id: str,
        *,
        inflow_m3_per_s: float = 0.45,
        start_time_s: float = 0.0,
        end_time_s: float = float("inf"),
        max_depth_m: float = 0.65,
    ) -> None:
        st = self.states[room_id]
        st.inflow_m3_per_s = float(inflow_m3_per_s)
        st.start_time_s = float(start_time_s)
        st.end_time_s = float(end_time_s)
        st.max_depth_m = float(max_depth_m)
        self._initial_sources[room_id] = (
            st.inflow_m3_per_s,
            st.start_time_s,
            st.end_time_s,
            st.max_depth_m,
        )

    def reset(self) -> None:
        """Reset dynamic flood state to t=0 while retaining configured inflow sources and static initial depths."""
        for rid, st in self.states.items():
            inflow, t0, t1, max_d = self._initial_sources[rid]
            st.inflow_m3_per_s = inflow
            st.start_time_s = t0
            st.end_time_s = t1
            st.max_depth_m = max_d
            st.depth_m = self._initial_depths.get(rid, 0.0)
            st.flow_vel_xy = (0.0, 0.0)
        self.initial_volume_m3 = sum(st.volume_m3 for st in self.states.values())
        self.last_t = 0.0
        self.total_injected_m3 = 0.0

    def step(
        self,
        t_s: float,
        *,
        door_angles_deg: dict[str, float] | None = None,
        dt: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Advance volume-conserving 2.5D shallow-water inundation & cross-floor breach drainage.

        Exact elapsed time is preserved via substepping (zero distortion at 1 Hz, 20 Hz, 60 Hz,
        or coarse jumps), duplicate/non-advancing/overlapping intervals perform zero integration,
        and inflow is integrated strictly over the overlap with `[start_time_s, end_time_s]`.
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

            # 1. Source inflow strictly over active-window overlap (clamped at max_depth_m)
            for st in self.states.values():
                if st.inflow_m3_per_s > 0.0 and st.depth_m < st.max_depth_m:
                    eff_dt = max(0.0, min(sub_t1, st.end_time_s) - max(sub_t0, st.start_time_s))
                    if eff_dt > 0.0:
                        add_v = min(st.inflow_m3_per_s * eff_dt, (st.max_depth_m - st.depth_m) * st.area_m2)
                        st.depth_m += add_v / st.area_m2
                        self.total_injected_m3 += add_v
                st.flow_vel_xy = (0.0, 0.0)

            # 2. Horizontal doorway exchange & vertical breach drainage (strict mass conservation!)
            transfers: list[tuple[str, str, float]] = []
            vel_acc: dict[str, list[float]] = {rid: [0.0, 0.0] for rid in self.states}
            for a, b, oid, width_m, mode, init_deg, (ux, uy), edge_sill_m in self._edges:
                sa, sb = self.states[a], self.states[b]
                dh = sa.depth_m - sb.depth_m
                if abs(dh) < 1e-5:
                    continue
                hi = sa if dh > 0 else sb
                if hi.depth_m <= edge_sill_m:
                    continue
                ang = angles.get(oid, init_deg)
                eff_mode = "ajar" if oid in angles else mode
                gap = max(0.08, door_conductance(ang, eff_mode))
                h_eff = max(0.0, hi.depth_m - edge_sill_m)
                q_m3s = 0.55 * width_m * gap * h_eff * math.sqrt(2.0 * GRAVITY_MPS2 * abs(dh))
                max_eq_v = 0.42 * abs(dh) / (1.0 / sa.area_m2 + 1.0 / sb.area_m2)
                dv = min(q_m3s * sub_dt, max_eq_v)
                if dv <= 0.0:
                    continue
                if dh > 0:
                    transfers.append((a, b, dv))
                    spd = min(1.8, dv / max(1e-4, width_m * h_eff * sub_dt))
                    vel_acc[a][0] += ux * spd
                    vel_acc[a][1] += uy * spd
                    vel_acc[b][0] += ux * spd
                    vel_acc[b][1] += uy * spd
                else:
                    transfers.append((b, a, dv))
                    spd = min(1.8, dv / max(1e-4, width_m * h_eff * sub_dt))
                    vel_acc[a][0] -= ux * spd
                    vel_acc[a][1] -= uy * spd
                    vel_acc[b][0] -= ux * spd
                    vel_acc[b][1] -= uy * spd

            # 3. Cross-floor waterfall drainage through floor breach cutouts
            for up_id, low_id, c_area in self._vertical_drains:
                su = self.states[up_id]
                if su.depth_m > 0.03:
                    q_drop = 0.65 * math.sqrt(c_area) * su.depth_m * math.sqrt(2.0 * GRAVITY_MPS2 * su.depth_m)
                    dv = min(q_drop * sub_dt, (su.depth_m - 0.02) * su.area_m2 * 0.6)
                    if dv > 0.0:
                        transfers.append((up_id, low_id, dv))

            # Proportionally cap outgoing transfers per room so volume never underflows or creates mass
            out_by_src: dict[str, float] = {}
            for src, _dst, dv in transfers:
                out_by_src[src] = out_by_src.get(src, 0.0) + dv
            scale_by_src = {
                src: (self.states[src].volume_m3 / tot if tot > self.states[src].volume_m3 and tot > 1e-12 else 1.0)
                for src, tot in out_by_src.items()
            }
            dvol: dict[str, float] = {rid: 0.0 for rid in self.states}
            for src, dst, dv in transfers:
                eff_dv = dv * scale_by_src[src]
                dvol[src] -= eff_dv
                dvol[dst] += eff_dv

            for rid, st in self.states.items():
                new_v = max(0.0, st.volume_m3 + dvol[rid])
                st.depth_m = new_v / st.area_m2
                st.flow_vel_xy = (vel_acc[rid][0], vel_acc[rid][1])

        self.last_t = t_end
        return {rid: st.to_dict() for rid, st in self.states.items()}

    def total_water_volume_m3(self) -> float:
        return round(sum(st.volume_m3 for st in self.states.values()), 5)

    def sample_wading_state(self, x: float, y: float, z: float) -> dict[str, Any]:
        """Return floor-isolated `(water_depth_m, friction_mu, drag_coeff, flow_vel_xy)` using true room polygons."""
        fx, fy, fz = float(x), float(y), float(z)
        matched = None
        best_dz = float("inf")
        # First pass: strict polygon interior match
        for r in self.spec.structure.rooms:
            dz = abs(fz - r.elevation_z)
            if dz > 0.85:
                continue
            if contains(self._room_polygons[r.room_id], fx, fy) and dz < best_dz:
                best_dz = dz
                matched = r
        # Fallback: tiny boundary epsilon for points directly on a polygon edge
        if matched is None:
            for r in self.spec.structure.rooms:
                dz = abs(fz - r.elevation_z)
                if dz > 0.85:
                    continue
                if _point_in_poly_tol(self._room_polygons[r.room_id], fx, fy) and dz < best_dz:
                    best_dz = dz
                    matched = r
        if matched is not None:
            from sillage.worldgen.navigation.traversability3d import point_in_floor_cutout

            if point_in_floor_cutout(self.spec, matched, fx, fy, margin_m=0.0):
                return {
                    "room_id": matched.room_id,
                    "floor_index": matched.floor_index,
                    "water_depth_m": 0.0,
                    "friction_mu": 0.72,
                    "drag_coeff": 0.0,
                    "flow_vel_xy": [0.0, 0.0],
                    "flooded": False,
                }
            st = self.states[matched.room_id]
            d = st.depth_m
            # Shallow water drops floor friction sharply; deeper water adds wading drag
            mu = 2.0 if d < 0.01 else max(0.22, 1.4 - 2.4 * min(0.5, d))
            drag = 0.0 if d < 0.01 else round(18.0 * d, 3)
            return {
                "room_id": matched.room_id,
                "floor_index": matched.floor_index,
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

    def sync_water_meshes(
        self,
        stage: Any,
        *,
        world_root: str = "/World",
        cleanup: bool = False,
    ) -> int:
        """Create or update translucent OpenUSD water surface meshes for all flooded rooms."""
        if stage is None:
            return 0
        from pxr import Gf, UsdGeom

        from sillage.worldgen.compiler.primitives import (
            _create_box_mesh,
            _create_extruded_polygon_mesh,
            _define_pbr_material,
        )

        root = normalize_world_root(world_root)
        water_root = f"{root}/Disturbances/FloodWater"
        mat_path = f"{root}/Materials/DynamicFloodWater"
        if cleanup:
            if stage.GetPrimAtPath(water_root).IsValid():
                stage.RemovePrim(water_root)
            if stage.GetPrimAtPath(mat_path).IsValid():
                stage.RemovePrim(mat_path)
            if has_streaming_floors(stage, root):
                for top_c in (f"{root}/Disturbances", f"{root}/Materials"):
                    c_prim = stage.GetPrimAtPath(top_c)
                    if c_prim and c_prim.IsValid() and not list(c_prim.GetChildren()):
                        stage.RemovePrim(top_c)
            return 0

        if not stage.GetPrimAtPath(water_root).IsValid():
            UsdGeom.Xform.Define(stage, water_root)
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

        def _upsert_water_box(
            path: str,
            cx_v: float,
            cy_v: float,
            z_base: float,
            sx_v: float,
            sy_v: float,
            depth_v: float,
        ) -> None:
            z_mid_v = z_base + 0.5 * depth_v
            prim_v = stage.GetPrimAtPath(path)
            if not prim_v or not prim_v.IsValid():
                mesh = _create_box_mesh(
                    stage,
                    path,
                    center=(cx_v, cy_v, z_mid_v),
                    size=(1.0, 1.0, 1.0),
                    visual_mat=w_mat,
                    collider=False,
                )
                UsdGeom.Xformable(mesh.GetPrim()).AddScaleOp().Set(
                    Gf.Vec3f(float(sx_v), float(sy_v), float(depth_v))
                )
            else:
                UsdGeom.Imageable(prim_v).MakeVisible()
                xf = UsdGeom.Xformable(prim_v)
                has_scale = False
                for op in xf.GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                        op.Set(Gf.Vec3d(float(cx_v), float(cy_v), float(z_mid_v)))
                    elif op.GetOpType() == UsdGeom.XformOp.TypeScale:
                        op.Set(Gf.Vec3f(float(sx_v), float(sy_v), float(depth_v)))
                        has_scale = True
                if not has_scale:
                    xf.AddScaleOp().Set(Gf.Vec3f(float(sx_v), float(sy_v), float(depth_v)))

        is_streaming = has_streaming_floors(stage, root)
        active = 0
        for rid, st in self.states.items():
            rm = self.rooms_by_id[rid]
            p_path = f"{water_root}/Water_{rid}"
            if is_streaming and not is_floor_loaded(stage, rm.floor_index, root):
                prim = stage.GetPrimAtPath(p_path)
                if prim and prim.IsValid():
                    UsdGeom.Imageable(prim).MakeInvisible()
                continue
            if st.depth_m < 0.015:
                prim = stage.GetPrimAtPath(p_path)
                if prim and prim.IsValid():
                    UsdGeom.Imageable(prim).MakeInvisible()
                continue
            poly_rm = self._room_polygons.get(rid) or outline(rm)
            if not is_axis_aligned(poly_rm):
                cuts_rm = [
                    [(c[0][0], c[0][1]), (c[1][0], c[0][1]), (c[1][0], c[1][1]), (c[0][0], c[1][1])]
                    for c in room_floor_cutouts(self.spec, rm)
                ]
                prim_old = stage.GetPrimAtPath(p_path)
                if prim_old and prim_old.IsValid():
                    stage.RemovePrim(p_path)
                _create_extruded_polygon_mesh(
                    stage,
                    p_path,
                    poly_xy=poly_rm,
                    holes_xy=cuts_rm or None,
                    z_bottom=float(rm.elevation_z),
                    z_top=float(rm.elevation_z) + float(st.depth_m),
                    visual_mat=w_mat,
                    collider=False,
                )
            else:
                rects = decompose_room_floor_rects(self.spec, rm, min_span=0.12) or [rm.bounds_xy]
                if len(rects) == 1:
                    (x0, y0), (x1, y1) = rects[0]
                    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    sx, sy = max(0.2, x1 - x0 - 0.14), max(0.2, y1 - y0 - 0.14)
                    _upsert_water_box(p_path, cx, cy, rm.elevation_z, sx, sy, st.depth_m)
                else:
                    grp = stage.GetPrimAtPath(p_path)
                    if not grp or not grp.IsValid():
                        UsdGeom.Xform.Define(stage, p_path)
                    else:
                        UsdGeom.Imageable(grp).MakeVisible()
                    for ti, ((x0, y0), (x1, y1)) in enumerate(rects):
                        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                        sx, sy = max(0.12, x1 - x0 - 0.04), max(0.12, y1 - y0 - 0.04)
                        tp = f"{p_path}/Tile_{ti}"
                        _upsert_water_box(tp, cx, cy, rm.elevation_z, sx, sy, st.depth_m)
            active += 1
        return active

    def step_physx_buoyancy(
        self,
        stage: Any,
        dt: float,
        *,
        world_root: str = "/World",
    ) -> int:
        """Apply Archimedes buoyancy & flow-current drift to submerged dynamic props on stage."""
        if stage is None:
            return 0
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        prop_roots = iter_loaded_prop_roots(stage, world_root)
        if not prop_roots:
            return 0
        prop_meta = {p.prop_id: p for p in self.spec.props}
        floated = 0
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        for props_root in prop_roots:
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
                rid_live = wading.get("room_id")
                live_depth = float(wading.get("water_depth_m", 0.0))
                if not rid_live or live_depth <= 0.03:
                    continue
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
        """Serialize full double-precision solver state (JSON-safe without precision rounding)."""
        return {
            "last_t": float(self.last_t),
            "total_injected_m3": float(self.total_injected_m3),
            "initial_volume_m3": float(self.initial_volume_m3),
            "states": {
                rid: {
                    "depth_m": float(st.depth_m),
                    "inflow_m3_per_s": float(st.inflow_m3_per_s),
                    "start_time_s": float(st.start_time_s),
                    "end_time_s": float(st.end_time_s) if math.isfinite(st.end_time_s) else None,
                    "max_depth_m": float(st.max_depth_m),
                    "flow_vel_xy": [float(st.flow_vel_xy[0]), float(st.flow_vel_xy[1])],
                }
                for rid, st in self.states.items()
            },
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.last_t = float(data.get("last_t", 0.0))
        self.total_injected_m3 = float(data.get("total_injected_m3", 0.0))
        if "initial_volume_m3" in data:
            self.initial_volume_m3 = float(data["initial_volume_m3"])
        for rid, sdict in data.get("states", {}).items():
            if rid in self.states:
                st = self.states[rid]
                st.depth_m = float(sdict["depth_m"])
                if "inflow_m3_per_s" in sdict:
                    st.inflow_m3_per_s = float(sdict["inflow_m3_per_s"])
                if "start_time_s" in sdict:
                    st.start_time_s = float(sdict["start_time_s"])
                if "end_time_s" in sdict:
                    raw_end = sdict["end_time_s"]
                    st.end_time_s = float("inf") if raw_end is None else float(raw_end)
                if "max_depth_m" in sdict:
                    st.max_depth_m = float(sdict["max_depth_m"])
                fv = sdict.get("flow_vel_xy", [0.0, 0.0])
                st.flow_vel_xy = (float(fv[0]), float(fv[1]))
