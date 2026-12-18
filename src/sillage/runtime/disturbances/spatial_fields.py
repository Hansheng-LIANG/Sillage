"""Unified environment-intrinsic 3D spatial disturbance field engine.

Makes wind/force fields, floor-bound surface friction patches, door-gated dynamic
smoke diffusion, and true-exterior-normal window glare first-class properties of
the environment itself — independent of whether any robot is mounted.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from sillage.runtime.stage_paths import (
    has_streaming_floors,
    iter_loaded_physics_override_roots,
    iter_loaded_prop_roots,
    normalize_world_root,
)
from sillage.specs.structure import contains
from sillage.specs.world_spec import (
    OpeningSpec,
    RoomSpec,
    SmokeDustZoneSpec,
    SpatialFieldSpec,
    WorldSpec,
)
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.modular.geometry_utils import (
    exterior_wall_outward_normal,
    normal_to_cardinal,
    normal_to_sun_azimuth_deg,
)


def _point_in_bounds_xyz(
    xyz: tuple[float, float, float],
    bounds_xyz: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> bool:
    (x0, y0, z0), (x1, y1, z1) = bounds_xyz
    x, y, z = xyz
    return x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1


def _point_in_room_zone(
    xyz: tuple[float, float, float],
    zone: dict[str, Any],
    rooms_by_id: dict[str, RoomSpec],
    *,
    z_pad_lo: float = 0.10,
    z_pad_hi: float = 0.50,
) -> bool:
    """Test 3D membership against exact room polygon & cutouts (falling back to bbox only if no room polygon)."""
    b0, b1 = zone["bounds_xyz"]
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    if not (float(b0[2]) - z_pad_lo <= z <= float(b1[2]) + z_pad_hi):
        return False
    if not (float(b0[0]) <= x <= float(b1[0]) and float(b0[1]) <= y <= float(b1[1])):
        return False
    poly = zone.get("polygon_xy")
    if poly is None:
        rm = rooms_by_id.get(str(zone.get("room_id") or ""))
        if rm is not None:
            poly = outline(rm)
    if poly:
        pts = [(float(p[0]), float(p[1])) for p in poly]
        if not contains(pts, x, y):
            return False
    for cut in zone.get("floor_cutouts") or ():
        (cx0, cy0), (cx1, cy1) = cut
        if float(cx0) <= x <= float(cx1) and float(cy0) <= y <= float(cy1):
            return False
    return True


def door_conductance(angle_deg: float, door_mode: str = "closed_pushable") -> float:
    """Map an opening's live door angle / mode to an airflow & smoke conductance in [0.02, 1.0]."""
    if door_mode == "none" or door_mode == "open":
        return 1.0
    ang = abs(float(angle_deg))
    if ang <= 3.0:
        return 0.03  # tiny under-door gap when closed
    return round(min(1.0, 0.03 + 0.97 * (ang / 80.0)), 4)


class SpatialFieldEngine:
    """Evaluates and updates all environment-intrinsic 3D spatial fields."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.rooms_by_id: dict[str, RoomSpec] = {r.room_id: r for r in spec.structure.rooms}
        self.openings_by_id: dict[str, OpeningSpec] = {o.opening_id: o for o in spec.structure.openings}
        self.fields: list[SpatialFieldSpec] = list(spec.disturbances.spatial_fields)

        # Build room-to-room diffusion graph from interior openings + shafts
        self.room_edges: list[dict[str, Any]] = []
        for op in spec.structure.openings:
            if "exterior" in op.connects:
                continue
            a, b = op.connects
            if a in self.rooms_by_id and b in self.rooms_by_id:
                from sillage.worldgen.compiler.geometry import effective_door_angle_deg

                self.room_edges.append(
                    {
                        "a": a,
                        "b": b,
                        "opening_id": op.opening_id,
                        "door_mode": op.door_mode,
                        "default_angle_deg": effective_door_angle_deg(op),
                        "area_scale": round(max(0.5, op.width_m / 1.2), 3),
                    }
                )
        for tr in spec.structure.elevation_transitions:
            if tr.from_room in self.rooms_by_id and tr.to_room in self.rooms_by_id:
                self.room_edges.append(
                    {
                        "a": tr.from_room,
                        "b": tr.to_room,
                        "opening_id": None,
                        "door_mode": "open",
                        "default_angle_deg": 90.0,
                        "area_scale": 0.65,  # chimney / stairwell vertical coupling
                    }
                )
        # Floor slab breach / wall breach vertical & horizontal couplings (preserve distinct multi-breaches, dedupe reverse duplicates, D06)
        seen_breach_sigs: set[tuple[Any, ...]] = set()
        for r in spec.structure.rooms:
            for bi_idx, bc in enumerate(r.attributes.get("breach_couplings", []) or []):
                nb = str(bc.get("to_room", ""))
                if nb in self.rooms_by_id and nb != r.room_id:
                    pair = (min(r.room_id, nb), max(r.room_id, nb))
                    if bc.get("p0") and bc.get("p1"):
                        p0_t = (round(float(bc["p0"][0]), 3), round(float(bc["p0"][1]), 3))
                        p1_t = (round(float(bc["p1"][0]), 3), round(float(bc["p1"][1]), 3))
                        sig: tuple[Any, ...] = (pair, "seg", min(p0_t, p1_t), max(p0_t, p1_t))
                    else:
                        sig = (pair, "id", str(bc.get("breach_id") or bc.get("event_id") or f"{r.room_id}_{bi_idx}"))
                    if sig in seen_breach_sigs:
                        continue
                    seen_breach_sigs.add(sig)
                    self.room_edges.append(
                        {
                            "a": r.room_id,
                            "b": nb,
                            "opening_id": None,
                            "breach_id": bc.get("breach_id"),
                            "event_id": bc.get("event_id"),
                            "door_mode": "open",
                            "default_angle_deg": 90.0,
                            "area_m2": float(bc.get("area_m2", 2.2)),
                            "area_scale": float(bc.get("area_scale", 1.15)),
                        }
                    )

        from sillage.specs.structure import polygons_overlap
        from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

        # Floor-isolated quasi-static flood water zones (field_id -> water dict)
        self.water_zones: dict[str, dict[str, Any]] = {}
        for f in self.fields:
            if f.channel == "flood_water":
                rm_host = self.rooms_by_id.get(f.host_unit_id)
                raw_poly = f.polygon_xy or f.params.get("polygon_xy")
                poly_xy = (
                    [[float(px), float(py)] for px, py in raw_poly]
                    if raw_poly
                    else ([[float(px), float(py)] for px, py in outline(rm_host)] if rm_host is not None else None)
                )
                depth_v = float(f.params.get("water_depth_m", 0.0))
                base_elev = float(rm_host.elevation_z) if rm_host is not None else float(f.bounds_xyz[0][2])
                raw_surf = f.params.get("water_surface_z_m")
                surf_z = float(raw_surf) if raw_surf is not None else (base_elev + depth_v)
                # Collect cutouts from explicit params PLUS all overlapping rooms on the same floor (F04)
                cut_list = list(f.params.get("floor_cutouts") or [])
                if poly_xy and len(poly_xy) >= 3:
                    pts_p = [(float(px), float(py)) for px, py in poly_xy]
                    for r_fl in spec.structure.rooms:
                        if r_fl.floor_index != f.floor_index:
                            continue
                        if polygons_overlap(pts_p, outline(r_fl), eps=1e-4):
                            for (cx0, cy0), (cx1, cy1) in room_floor_cutouts(spec, r_fl):
                                cut_list.append([[round(cx0, 4), round(cy0, 4)], [round(cx1, 4), round(cy1, 4)]])
                elif rm_host is not None:
                    for (cx0, cy0), (cx1, cy1) in room_floor_cutouts(spec, rm_host):
                        cut_list.append([[round(cx0, 4), round(cy0, 4)], [round(cx1, 4), round(cy1, 4)]])
                self.water_zones[f.field_id] = {
                    "field_id": f.field_id,
                    "floor_index": f.floor_index,
                    "room_id": f.host_unit_id,
                    "bounds_xyz": [list(f.bounds_xyz[0]), list(f.bounds_xyz[1])],
                    "polygon_xy": poly_xy,
                    "freeform_puddle": bool(f.polygon_xy or f.params.get("freeform_puddle")),
                    "floor_cutouts": cut_list,
                    "water_depth_m": depth_v,
                    "water_surface_z_m": surf_z,
                    "drag_coeff": float(f.params.get("drag_coeff", 0.0)),
                    "friction_static": float(f.params.get("friction_static", 0.24)),
                    "friction_dynamic": float(f.params.get("friction_dynamic", 0.18)),
                }

        # Dynamic floor-bound friction patches (static spec + live spills)
        self.friction_patches: dict[str, dict[str, Any]] = {}
        for f in self.fields:
            if f.channel == "surface_friction":
                rm_host = self.rooms_by_id.get(f.host_unit_id)
                raw_poly = f.polygon_xy or f.params.get("polygon_xy")
                poly_xy = (
                    [[float(px), float(py)] for px, py in raw_poly]
                    if raw_poly
                    else ([[float(px), float(py)] for px, py in outline(rm_host)] if rm_host is not None else None)
                )
                cut_list = list(f.params.get("floor_cutouts") or [])
                if rm_host is not None:
                    for (cx0, cy0), (cx1, cy1) in room_floor_cutouts(spec, rm_host):
                        cut_list.append([[round(cx0, 4), round(cy0, 4)], [round(cx1, 4), round(cy1, 4)]])
                self.friction_patches[f.field_id] = {
                    "field_id": f.field_id,
                    "floor_index": f.floor_index,
                    "room_id": f.host_unit_id,
                    "bounds_xyz": [list(f.bounds_xyz[0]), list(f.bounds_xyz[1])],
                    "polygon_xy": poly_xy,
                    "floor_cutouts": cut_list,
                    "friction_static": float(f.params.get("friction_static", 0.25)),
                    "friction_dynamic": float(f.params.get("friction_dynamic", 0.20)),
                    "active": True,
                }
        for ev in spec.disturbances.physics_forces:
            if ev.kind == "friction_patch" and ev.bounds_xy is not None:
                fl, rid, z_surf = self._resolve_friction_floor(ev)
                (x0, y0), (x1, y1) = ev.bounds_xy
                rm_ev = self.rooms_by_id.get(str(rid or ""))
                ev_poly = [[float(px), float(py)] for px, py in outline(rm_ev)] if rm_ev is not None else None
                ev_cuts = (
                    [[[round(a, 4), round(b, 4)], [round(c, 4), round(d, 4)]] for (a, b), (c, d) in room_floor_cutouts(spec, rm_ev)]
                    if rm_ev is not None
                    else []
                )
                self.friction_patches.setdefault(
                    ev.event_id,
                    {
                        "field_id": ev.event_id,
                        "floor_index": fl,
                        "room_id": rid,
                        "bounds_xyz": [[x0, y0, z_surf - 0.08], [x1, y1, z_surf + 0.15]],
                        "polygon_xy": ev_poly,
                        "floor_cutouts": ev_cuts,
                        "friction_static": float(ev.friction_static if ev.friction_static is not None else 0.30),
                        "friction_dynamic": float(ev.friction_dynamic if ev.friction_dynamic is not None else 0.22),
                        "active": True,
                        "has_runtime_collider": True,
                    },
                )

        # Dynamic smoke concentration per room (room_id -> density in [0, 1.5])
        self.room_smoke_density: dict[str, float] = {r.room_id: 0.0 for r in spec.structure.rooms}
        self._smoke_sources: dict[str, float] = {}
        self._last_diffusion_t: float = 0.0
        for f in self.fields:
            if f.channel == "smoke_diffusion":
                src_room = f.host_unit_id
                if src_room in self.room_smoke_density:
                    init_d = float(f.params.get("source_density", 0.85))
                    self._smoke_sources[src_room] = init_d
                    self.room_smoke_density[src_room] = max(self.room_smoke_density[src_room], init_d)

        # Track which dynamic props received wind forces on the previous step so leaving clears cleanly
        self._active_wind_bodies: set[str] = set()
        self.wind_sample_log: list[dict[str, Any]] = []

    def _resolve_friction_floor(self, ev: Any) -> tuple[int, str, float]:
        if ev.room_id and ev.room_id in self.rooms_by_id:
            rm = self.rooms_by_id[ev.room_id]
            return rm.floor_index, rm.room_id, float(rm.elevation_z)
        (x0, y0), (x1, y1) = ev.bounds_xy
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        for r in self.spec.structure.rooms:
            if ev.floor_index is not None and r.floor_index != ev.floor_index:
                continue
            (rx0, ry0), (rx1, ry1) = r.bounds_xy
            if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                return r.floor_index, r.room_id, float(r.elevation_z)
        return int(ev.floor_index or 0), "", float((ev.floor_index or 0) * 3.36)

    def register_dynamic_friction_patch(
        self,
        spill_rec: dict[str, Any],
        *,
        stage: Any = None,
        world_root: str = "/World",
    ) -> None:
        sid = str(spill_rec["spill_id"])
        fl = int(spill_rec["floor_index"])
        z_surf = float(spill_rec["elevation_z"])
        (x0, y0), (x1, y1) = spill_rec["bounds_xy"]
        self.friction_patches[sid] = {
            "field_id": sid,
            "floor_index": fl,
            "room_id": str(spill_rec["room_id"]),
            "bounds_xyz": [[x0, y0, z_surf - 0.08], [x1, y1, z_surf + 0.15]],
            "friction_static": float(spill_rec.get("friction_static", 0.22)),
            "friction_dynamic": float(spill_rec.get("friction_dynamic", 0.18)),
            "active": True,
            "has_runtime_collider": False,
        }
        if "polygon_xy" in spill_rec and spill_rec["polygon_xy"]:
            self.friction_patches[sid]["polygon_xy"] = deepcopy(spill_rec["polygon_xy"])
        if stage is not None:
            try:
                from pxr import Gf, UsdGeom

                root = normalize_world_root(world_root)
                path = f"{root}/PhysicsOverrides/{sid}"
                prim = stage.GetPrimAtPath(path)
                if not prim or not prim.IsValid():
                    cube = UsdGeom.Cube.Define(stage, path)
                    cube.CreateSizeAttr(1.0)
                    xf = UsdGeom.Xformable(cube.GetPrim())
                    xf.AddTranslateOp().Set(Gf.Vec3d(0.5 * (x0 + x1), 0.5 * (y0 + y1), z_surf + 0.002))
                    xf.AddScaleOp().Set(Gf.Vec3f(max(0.1, x1 - x0), max(0.1, y1 - y0), 0.004))
                else:
                    UsdGeom.Imageable(prim).MakeVisible()
                    xf = UsdGeom.Xformable(prim)
                    for op in xf.GetOrderedXformOps():
                        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                            op.Set(Gf.Vec3d(0.5 * (x0 + x1), 0.5 * (y0 + y1), z_surf + 0.002))
                        elif op.GetOpType() == UsdGeom.XformOp.TypeScale:
                            op.Set(Gf.Vec3f(max(0.1, x1 - x0), max(0.1, y1 - y0), 0.004))
            except Exception:
                pass

    def clear_dynamic_friction_patch(
        self,
        spill_id: str,
        *,
        stage: Any = None,
        world_root: str = "/World",
        remove: bool = False,
    ) -> None:
        if spill_id in self.friction_patches:
            if remove:
                self.friction_patches.pop(spill_id, None)
            else:
                self.friction_patches[spill_id]["active"] = False
        if stage is not None:
            try:
                from pxr import UsdGeom

                root = normalize_world_root(stage, world_root)
                prim = stage.GetPrimAtPath(f"{root}/PhysicsOverrides/{spill_id}")
                if prim and prim.IsValid():
                    if remove:
                        stage.RemovePrim(prim.GetPath())
                    else:
                        UsdGeom.Imageable(prim).MakeInvisible()
                if remove and has_streaming_floors(stage, root):
                    phys_dir = stage.GetPrimAtPath(f"{root}/PhysicsOverrides")
                    if phys_dir and phys_dir.IsValid() and not list(phys_dir.GetChildren()):
                        stage.RemovePrim(f"{root}/PhysicsOverrides")
            except Exception:
                pass

    def sample_surface_friction(
        self,
        xyz: tuple[float, float, float],
        *,
        floor_index: int | None = None,
    ) -> dict[str, Any]:
        """Query the exact floor-bound surface friction at 3D point `xyz` (never leaks across floors)."""
        default_s = float(self.spec.structure.default_floor_friction_static)
        default_d = float(self.spec.structure.default_floor_friction_dynamic)
        for patch in self.friction_patches.values():
            if not patch.get("active", True):
                continue
            if floor_index is not None and int(patch["floor_index"]) != int(floor_index):
                continue
            if patch.get("polygon_xy"):
                hit = _point_in_room_zone(xyz, patch, self.rooms_by_id, z_pad_lo=0.0, z_pad_hi=0.0)
            else:
                b0, b1 = patch["bounds_xyz"]
                bounds = ((float(b0[0]), float(b0[1]), float(b0[2])), (float(b1[0]), float(b1[1]), float(b1[2])))
                hit = _point_in_bounds_xyz(xyz, bounds)
            if hit:
                return {
                    "friction_static": float(patch["friction_static"]),
                    "friction_dynamic": float(patch["friction_dynamic"]),
                    "matched_field_id": patch["field_id"],
                    "floor_index": patch["floor_index"],
                    "room_id": patch["room_id"],
                }
        return {
            "friction_static": default_s,
            "friction_dynamic": default_d,
            "matched_field_id": None,
            "floor_index": floor_index,
            "room_id": None,
        }

    def sample_water_and_drag(
        self,
        xyz: tuple[float, float, float],
        *,
        floor_index: int | None = None,
    ) -> dict[str, Any]:
        """Query floor-isolated flood water depth, surface Z, drag, and wet friction (order-independent merge, F01/F02/F04)."""
        from sillage.worldgen.navigation.traversability3d import point_in_floor_cutout

        fric = self.sample_surface_friction(xyz, floor_index=floor_index)
        px, py, pz = float(xyz[0]), float(xyz[1]), float(xyz[2])

        # Resolve true containing room at (px, py, pz) separately from field host_unit_id (F02)
        actual_room: RoomSpec | None = None
        best_dz = float("inf")
        for r in self.spec.structure.rooms:
            if floor_index is not None and int(r.floor_index) != int(floor_index):
                continue
            dz = abs(pz - float(r.elevation_z))
            if dz > 0.85 and floor_index is None:
                continue
            if contains(outline(r), px, py) and dz < best_dz:
                best_dz = dz
                actual_room = r

        # Inside any floor cutout of the containing room -> strictly dry/no standing water (F04)
        if actual_room is not None and point_in_floor_cutout(self.spec, actual_room, px, py, margin_m=0.0):
            return {
                "flooded": False,
                "water_depth_m": 0.0,
                "water_surface_z_m": pz,
                "drag_coeff": 0.0,
                "friction_static": fric["friction_static"],
                "friction_dynamic": fric["friction_dynamic"],
                "floor_index": actual_room.floor_index,
                "room_id": actual_room.room_id,
                "source_room_id": None,
                "matched_field_id": fric.get("matched_field_id"),
            }

        # Evaluate ALL matching water zones on this floor and merge by maximum physical water surface (F01)
        matched_zones: list[dict[str, Any]] = []
        for wz in self.water_zones.values():
            if floor_index is not None and int(wz["floor_index"]) != int(floor_index):
                continue
            if _point_in_room_zone(xyz, wz, self.rooms_by_id, z_pad_lo=0.10, z_pad_hi=0.50):
                matched_zones.append(wz)

        if matched_zones:
            best_wz = max(
                matched_zones,
                key=lambda w: (float(w["water_depth_m"]), float(w["water_surface_z_m"]), str(w["field_id"])),
            )
            depth = float(best_wz["water_depth_m"])
            flooded = depth > 0.004
            base_elev = float(actual_room.elevation_z) if actual_room is not None else float(best_wz["bounds_xyz"][0][2])
            surf_z = float(best_wz["water_surface_z_m"])
            if flooded and surf_z <= base_elev + 1e-4:
                surf_z = base_elev + depth
            eff_fric_s = fric["friction_static"]
            eff_fric_d = fric["friction_dynamic"]
            eff_drag = 0.0
            if flooded:
                for w in matched_zones:
                    if float(w["water_depth_m"]) > 0.004:
                        eff_fric_s = min(eff_fric_s, float(w["friction_static"]))
                        eff_fric_d = min(eff_fric_d, float(w["friction_dynamic"]))
                        eff_drag = max(eff_drag, float(w["drag_coeff"]))
            return {
                "flooded": flooded,
                "water_depth_m": depth,
                "water_surface_z_m": surf_z if flooded else pz,
                "drag_coeff": eff_drag,
                "friction_static": eff_fric_s,
                "friction_dynamic": eff_fric_d,
                "floor_index": int(best_wz["floor_index"]),
                "room_id": actual_room.room_id if actual_room is not None else str(best_wz["room_id"]),
                "source_room_id": str(best_wz["room_id"]),
                "matched_field_id": str(best_wz["field_id"]) if flooded else fric.get("matched_field_id"),
            }
        return {
            "flooded": False,
            "water_depth_m": 0.0,
            "water_surface_z_m": pz,
            "drag_coeff": 0.0,
            "friction_static": fric["friction_static"],
            "friction_dynamic": fric["friction_dynamic"],
            "floor_index": actual_room.floor_index if actual_room is not None else floor_index,
            "room_id": actual_room.room_id if actual_room is not None else fric.get("room_id"),
            "source_room_id": None,
            "matched_field_id": fric.get("matched_field_id"),
        }

    def sample_wind_force(
        self,
        xyz: tuple[float, float, float],
        sim_time_s: float,
    ) -> tuple[tuple[float, float, float], list[str]]:
        """Sample total world-frame wind/draft force (N) at 3D coordinate `xyz` at time `sim_time_s`."""
        fx = fy = fz = 0.0
        matched: list[str] = []
        for f in self.fields:
            if f.channel != "wind_force":
                continue
            if f.active_window_s is not None:
                t0, t1 = f.active_window_s
                if not (t0 <= sim_time_s <= t1):
                    continue
            if not _point_in_bounds_xyz(xyz, f.bounds_xyz):
                continue
            vec = f.params.get("force_n", [0.0, 0.0, 0.0])
            fx += float(vec[0])
            fy += float(vec[1])
            fz += float(vec[2])
            matched.append(f.field_id)
        return (round(fx, 4), round(fy, 4), round(fz, 4)), matched

    def step_environment_wind_on_stage(
        self,
        stage: Any,
        sim_time_s: float,
        *,
        dt: float = 1.0 / 60.0,
        world_root: str = "/World",
    ) -> list[str]:
        """Apply 3D wind fields directly to any dynamic PhysX prop inside the field (no robot required)."""
        if stage is None or not any(f.channel == "wind_force" for f in self.fields):
            return []
        events: list[str] = []
        try:
            import omni.usd
            from omni.physx import get_physx_simulation_interface
            from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics

            stage_id = omni.usd.get_context().get_stage_id()
            iface = get_physx_simulation_interface()
            prop_roots = iter_loaded_prop_roots(stage, world_root)
            if not prop_roots:
                return []

            now_active: set[str] = set()
            for props_root in prop_roots:
                for prim in props_root.GetChildren():
                    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        continue
                    rb = UsdPhysics.RigidBodyAPI(prim)
                    if rb.GetKinematicEnabledAttr().Get() or not rb.GetRigidBodyEnabledAttr().Get():
                        continue
                    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    t = mat.ExtractTranslation()
                    xyz = (float(t[0]), float(t[1]), float(t[2]))
                    force_n, matched = self.sample_wind_force(xyz, sim_time_s)
                    if matched and (abs(force_n[0]) + abs(force_n[1]) + abs(force_n[2])) > 1e-4:
                        pid = prim.GetName()
                        now_active.add(pid)
                        imp = Gf.Vec3f(force_n[0] * dt, force_n[1] * dt, force_n[2] * dt)
                        handle = PhysicsSchemaTools.sdfPathToInt(prim.GetPath())
                        iface.apply_force_at_pos(stage_id, handle, imp, Gf.Vec3f(*xyz), "Impulse")
                        events.append(f"wind_field:{matched[0]}:{pid}")
            # Leaving the wind volume immediately stops force injection (impulse is per-step; zeroing is implicit)
            self._active_wind_bodies = now_active
        except Exception:
            pass
        return events

    def step_smoke_diffusion(
        self,
        sim_time_s: float,
        *,
        door_angles_deg: dict[str, float] | None = None,
        smoke_ctrl: Any = None,
    ) -> list[str]:
        """Advance door-gated room-to-room smoke concentration and sync to `SmokeDustController` zones."""
        if not self._smoke_sources:
            return []
        dt = max(0.0, min(0.25, sim_time_s - self._last_diffusion_t))
        self._last_diffusion_t = sim_time_s
        if dt <= 1e-6:
            return []

        angles = door_angles_deg or {}
        deltas: dict[str, float] = {rid: 0.0 for rid in self.room_smoke_density}
        diff_rate = 0.28  # exchange rate per second at full open conductance

        for edge in self.room_edges:
            ra, rb = edge["a"], edge["b"]
            oid = edge["opening_id"]
            ang = angles.get(oid, edge["default_angle_deg"]) if oid is not None else 90.0
            cond = door_conductance(ang, edge["door_mode"]) * float(edge["area_scale"])
            ca = self.room_smoke_density.get(ra, 0.0)
            cb = self.room_smoke_density.get(rb, 0.0)
            flux = diff_rate * cond * (ca - cb) * dt
            deltas[ra] -= flux
            deltas[rb] += flux

        for rid, dval in deltas.items():
            # Gentle passive dissipation + source clamping
            new_c = max(0.0, min(1.5, (self.room_smoke_density[rid] + dval) * (1.0 - 0.015 * dt)))
            if rid in self._smoke_sources:
                new_c = max(new_c, self._smoke_sources[rid])
            self.room_smoke_density[rid] = round(new_c, 5)

        # Sync live room concentrations into SmokeDustController zones
        events: list[str] = []
        if smoke_ctrl is not None:
            zones_by_id = {z.zone_id: z for z in smoke_ctrl.zones}
            for rid, dens in self.room_smoke_density.items():
                zid = f"diffused_smoke_{rid}"
                if dens > 0.015:
                    if zid not in zones_by_id:
                        rm = self.rooms_by_id[rid]
                        (x0, y0), (x1, y1) = rm.bounds_xy
                        sz = min(2.4, rm.ceiling_height * 0.8)
                        z = SmokeDustZoneSpec(
                            zone_id=zid,
                            center_xyz=(round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3), round(rm.elevation_z + sz * 0.5, 3)),
                            scale_xyz=(round((x1 - x0) * 0.88, 3), round((y1 - y0) * 0.88, 3), round(sz, 3)),
                            density=round(dens, 4),
                            depth_beta=round(dens * 0.60, 4),
                        )
                        smoke_ctrl.zones.append(z)
                        zones_by_id[zid] = z
                    else:
                        zones_by_id[zid].density = round(dens, 4)
                        zones_by_id[zid].depth_beta = round(dens * 0.60, 4)
                    events.append(f"smoke_field:{rid}:{dens:.3f}")
                elif zid in zones_by_id:
                    zones_by_id[zid].density = 0.0
                    zones_by_id[zid].depth_beta = 0.0
        return events

    def snapshot(self) -> dict[str, Any]:
        return {
            "friction_patches": deepcopy(self.friction_patches),
            "water_zones": deepcopy(self.water_zones),
            "room_smoke_density": deepcopy(self.room_smoke_density),
            "last_diffusion_t": self._last_diffusion_t,
            "active_wind_bodies": sorted(self._active_wind_bodies),
        }

    def restore(self, data: dict[str, Any], stage: Any = None, world_root: str = "/World") -> None:
        if not data:
            return
        prev_patches = dict(self.friction_patches)
        self.friction_patches = deepcopy(data.get("friction_patches", {}))
        if "water_zones" in data:
            self.water_zones = deepcopy(data["water_zones"])
        self.room_smoke_density = deepcopy(data.get("room_smoke_density", self.room_smoke_density))
        self._last_diffusion_t = float(data.get("last_diffusion_t", 0.0))
        self._active_wind_bodies = set(data.get("active_wind_bodies", []))
        if stage is not None:
            # Hide any dynamic spills created after the snapshot (removed completely on reset_stage)
            for sid in set(prev_patches) - set(self.friction_patches):
                self.clear_dynamic_friction_patch(sid, stage=stage, world_root=world_root, remove=False)
            try:
                from pxr import UsdGeom

                for phys_root in iter_loaded_physics_override_roots(stage, world_root):
                    for prim in list(phys_root.GetChildren()):
                        name = prim.GetName()
                        if name.startswith("live_spill_"):
                            p_rec = self.friction_patches.get(name)
                            if p_rec is None or not p_rec.get("active", True):
                                UsdGeom.Imageable(prim).MakeInvisible()
                            else:
                                UsdGeom.Imageable(prim).MakeVisible()
            except Exception:
                pass
            root = normalize_world_root(world_root)
            for sid, patch in self.friction_patches.items():
                if not patch.get("active", True):
                    self.clear_dynamic_friction_patch(sid, stage=stage, world_root=root)
                else:
                    try:
                        from pxr import UsdGeom

                        prim = stage.GetPrimAtPath(f"{root}/PhysicsOverrides/{sid}")
                        if prim and prim.IsValid():
                            UsdGeom.Imageable(prim).MakeVisible()
                    except Exception:
                        pass


def evaluate_wheel_friction_patches(
    wheel_pos_xyz: Any,
    spec: WorldSpec,
    *,
    spatial_fields: SpatialFieldEngine | None = None,
    wheel_radius_m: float = 0.081,
) -> tuple[Any, Any]:
    """Evaluate per-wheel floor-isolated static contact patches vs dynamic query friction patches.

    Returns `(on_compiled_patch, on_query_friction_patch)` as boolean numpy arrays of shape `(N,)`.
    """
    import numpy as np

    pos_np = np.asarray(wheel_pos_xyz, dtype=np.float64)
    n_wheels = pos_np.shape[0]
    wheel_bottom_z = pos_np[:, 2] - float(wheel_radius_m)
    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}

    def _patch_z(ev: Any) -> float:
        if ev.room_id and ev.room_id in rooms_by_id:
            return float(rooms_by_id[ev.room_id].elevation_z)
        if ev.bounds_xy:
            (x0, y0), (x1, y1) = ev.bounds_xy
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            for r in spec.structure.rooms:
                if ev.floor_index is not None and r.floor_index != ev.floor_index:
                    continue
                (rx0, ry0), (rx1, ry1) = r.bounds_xy
                if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                    return float(r.elevation_z)
        return float((ev.floor_index or 0) * 3.36)

    from sillage.worldgen.navigation.traversability3d import point_in_floor_cutout

    patch = np.zeros(n_wheels, dtype=bool)
    for ev in spec.disturbances.physics_forces:
        if ev.kind == "friction_patch" and ev.bounds_xy:
            (a, b), (c, g) = ev.bounds_xy
            z_surf = _patch_z(ev)
            rm_ev = rooms_by_id.get(str(ev.room_id or ""))
            rm_poly = outline(rm_ev) if rm_ev is not None else None
            box_mask = (
                (pos_np[:, 0] >= a)
                & (pos_np[:, 0] <= c)
                & (pos_np[:, 1] >= b)
                & (pos_np[:, 1] <= g)
                & (wheel_bottom_z >= z_surf - 0.15)
                & (wheel_bottom_z <= z_surf + 0.25)
            )
            if rm_ev is not None and rm_poly is not None:
                for wi in np.flatnonzero(box_mask):
                    wx, wy = float(pos_np[wi, 0]), float(pos_np[wi, 1])
                    if contains(rm_poly, wx, wy) and not point_in_floor_cutout(spec, rm_ev, wx, wy, margin_m=0.0):
                        patch[wi] = True
            else:
                patch |= box_mask

    query_patch = patch.copy()
    if spatial_fields is not None:
        for sp in getattr(spatial_fields, "friction_patches", {}).values():
            if not sp.get("active", True):
                continue
            b0, b1 = sp["bounds_xyz"]
            box_mask = (
                (pos_np[:, 0] >= float(b0[0]))
                & (pos_np[:, 0] <= float(b1[0]))
                & (pos_np[:, 1] >= float(b0[1]))
                & (pos_np[:, 1] <= float(b1[1]))
                & (wheel_bottom_z >= float(b0[2]) - 0.10)
                & (wheel_bottom_z <= float(b1[2]) + 0.10)
            )
            sp_poly = sp.get("polygon_xy")
            sp_cuts = sp.get("floor_cutouts") or []
            rm_sp = rooms_by_id.get(str(sp.get("room_id") or ""))
            for wi in np.flatnonzero(box_mask):
                wx, wy = float(pos_np[wi, 0]), float(pos_np[wi, 1])
                if sp_poly and len(sp_poly) >= 3 and not contains([(float(p[0]), float(p[1])) for p in sp_poly], wx, wy):
                    continue
                if any(
                    float(cu[0][0]) <= wx <= float(cu[1][0]) and float(cu[0][1]) <= wy <= float(cu[1][1])
                    for cu in sp_cuts
                ):
                    continue
                if rm_sp is not None and point_in_floor_cutout(spec, rm_sp, wx, wy, margin_m=0.0):
                    continue
                query_patch[wi] = True
    return patch, query_patch


def resolve_window_glare_field(
    spec: WorldSpec,
    *,
    opening_id: str | None = None,
    floor_index: int | None = None,
    sun_elevation_deg: float = 14.0,
    sun_intensity: float = 6500.0,
) -> tuple[SpatialFieldSpec, dict[str, Any]]:
    """Resolve an exterior window glare field using the TRUE polygon edge outward normal."""
    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    target = None
    for op in spec.structure.openings:
        if "exterior" not in op.connects:
            continue
        if opening_id is not None and op.opening_id != opening_id:
            continue
        rid = op.connects[0] if op.connects[1] == "exterior" else op.connects[1]
        rm = rooms_by_id.get(rid)
        if rm is None:
            continue
        if floor_index is not None and rm.floor_index != floor_index:
            continue
        target = (op, rm)
        break
    if target is None:
        raise ValueError("No matching exterior window found")

    op, rm = target
    normal = exterior_wall_outward_normal(rm, op.center_xy) or (0.0, -1.0)
    az = normal_to_sun_azimuth_deg(*normal)
    side = normal_to_cardinal(*normal)
    (x0, y0), (x1, y1) = rm.bounds_xy
    field = SpatialFieldSpec(
        field_id=f"glare_{op.opening_id}",
        channel="window_glare",
        floor_index=rm.floor_index,
        host_unit_id=op.opening_id,
        bounds_xyz=((x0, y0, rm.elevation_z), (x1, y1, rm.elevation_z + rm.ceiling_height)),
        gate_opening_ids=[op.opening_id],
        params={
            "room_id": rm.room_id,
            "outward_normal_xy": list(normal),
            "window_facing": side,
            "sun_azimuth_deg": az,
            "sun_elevation_deg": sun_elevation_deg,
            "sun_intensity": sun_intensity,
        },
    )
    return field, {
        "opening_id": op.opening_id,
        "room_id": rm.room_id,
        "floor_index": rm.floor_index,
        "outward_normal_xy": list(normal),
        "window_facing": side,
        "sun_azimuth_deg": az,
    }
