"""Unified four-class DisturbanceEngine orchestrating lighting, smoke, occlusion/actors, and forces."""

from __future__ import annotations

from typing import Any

import numpy as np

from sillage.runtime.actors.behavior_system import BehaviorEngine
from sillage.runtime.actors.manager import ActorManager
from sillage.runtime.disturbances.fire_thermal import FireThermalEngine
from sillage.runtime.disturbances.flood_hydro import FloodHydroEngine
from sillage.runtime.disturbances.lighting import LightingDisturbanceController
from sillage.runtime.disturbances.occlusion import LensOcclusion
from sillage.runtime.disturbances.physics_force import PhysicsForceController
from sillage.runtime.disturbances.smoke_dust import SmokeDustController
from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine
from sillage.runtime.elevators.controller import ElevatorController
from sillage.runtime.stage_paths import iter_loaded_prop_roots
from sillage.specs.structure import contains
from sillage.specs.world_spec import SmokeDustZoneSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline


class DisturbanceEngine:
    """Single runtime entry point for all 4 programmable disturbance classes + SimLife behaviors + 3D spatial fields."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.lighting = LightingDisturbanceController(spec)
        self.smoke = SmokeDustController(spec, seed=spec.meta.seed)
        self.occlusion = LensOcclusion(spec)
        self.actors = ActorManager(spec)
        self.physics = PhysicsForceController(spec)
        self.elevators = ElevatorController(spec)
        self.spatial_fields = SpatialFieldEngine(spec)
        self.behaviors = BehaviorEngine(spec)
        self._step_dt: float = 0.0
        self._sprinkler_patch_ids: set[str] = set()

        # Dynamic hazard-DAG fire/thermal and shallow-water flood solvers (single source of truth)
        self._has_dynamic_fire = any(
            f.channel == "thermal_fire" for f in spec.disturbances.spatial_fields
        )
        self.fire_thermal: FireThermalEngine | None = (
            FireThermalEngine(spec) if self._has_dynamic_fire else None
        )
        self._fire_zone_bindings: list[tuple[str, str]] = []
        if self.fire_thermal is not None:
            rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
            zone_ids_present = {z.zone_id for z in self.smoke.zones}
            seen_zids: set[str] = set()
            for f in spec.disturbances.spatial_fields:
                if f.channel != "thermal_fire":
                    continue
                rid = f.host_unit_id
                for key in ("fire_zone_id", "smoke_zone_id"):
                    zid = f.params.get(key)
                    if zid and zid in zone_ids_present and zid not in seen_zids:
                        self._fire_zone_bindings.append((rid, str(zid)))
                        seen_zids.add(str(zid))
            # Fallback for legacy DAG specs without explicit zone IDs in spatial_field params
            for z in self.smoke.zones:
                if z.zone_id in seen_zids:
                    continue
                if z.zone_id.startswith("vdb_fire_") or z.zone_id.startswith("vdb_smoke_"):
                    cx, cy, cz = z.center_xyz
                    for rid, rm in rooms_by_id.items():
                        if (
                            rm.elevation_z - 0.15 <= cz <= rm.elevation_z + rm.ceiling_height + 0.15
                            and contains(outline(rm), cx, cy)
                        ):
                            self._fire_zone_bindings.append((rid, z.zone_id))
                            seen_zids.add(z.zone_id)
                            break
            self._sync_fire_to_smoke_and_fields()

        self._has_dynamic_flood = any(
            f.channel == "flood_water" and float(f.params.get("inflow_m3_per_s", 0.0) or 0.0) > 0.0
            for f in spec.disturbances.spatial_fields
        )
        self.flood_hydro: FloodHydroEngine | None = (
            FloodHydroEngine(spec) if self._has_dynamic_flood else None
        )
        self._flood_field_by_room: dict[str, str] = {}
        if self.flood_hydro is not None:
            for fid, wz in self.spatial_fields.water_zones.items():
                if wz.get("freeform_puddle"):
                    continue
                rid = str(wz.get("room_id") or "")
                if rid and rid not in self._flood_field_by_room:
                    self._flood_field_by_room[rid] = fid
            self._sync_flood_to_spatial_fields()

        # Scheduled seismic mainshock & aftershock nodes from CascadingHazardDAG / seismic spatial fields
        self._seismic_schedule: list[dict[str, Any]] = []
        seen_seismic_ids: set[str] = set()
        dag_dict = spec.disturbances.hazard_dag or {}
        for node in dag_dict.get("schedule", []) or []:
            kind = str(node.get("kind", ""))
            if kind not in ("earthquake", "aftershock"):
                continue
            nid = str(node.get("node_id") or kind)
            if nid in seen_seismic_ids:
                continue
            seen_seismic_ids.add(nid)
            params = dict(node.get("params") or {})
            t0 = float(node.get("effective_time_s", 0.0))
            dur = float(params.get("duration_s", 3.0 if kind == "earthquake" else 2.0))
            imp = float(params.get("impulse_scale", 1.0 if kind == "earthquake" else 0.45))
            intens = float(node.get("intensity", 0.75))
            self._seismic_schedule.append(
                {
                    "node_id": nid,
                    "kind": kind,
                    "target_room_id": str(node.get("target_room_id", "")),
                    "trigger_time_s": t0,
                    "duration_s": dur,
                    "intensity": intens,
                    "impulse_scale": imp,
                }
            )
        for sf in spec.disturbances.spatial_fields:
            sk = sf.params.get("seismic_kind")
            if sk not in ("earthquake", "aftershock"):
                continue
            nid = str(sf.params.get("node_id") or sf.field_id)
            if nid in seen_seismic_ids:
                continue
            seen_seismic_ids.add(nid)
            t0 = float(sf.active_window_s[0]) if sf.active_window_s else 0.0
            t1 = float(sf.active_window_s[1]) if (sf.active_window_s and len(sf.active_window_s) > 1) else (t0 + 2.0)
            self._seismic_schedule.append(
                {
                    "node_id": nid,
                    "kind": str(sk),
                    "target_room_id": sf.host_unit_id,
                    "trigger_time_s": t0,
                    "duration_s": max(0.25, t1 - t0),
                    "intensity": float(sf.params.get("intensity", 0.75)),
                    "impulse_scale": float(sf.params.get("impulse_scale", 1.0 if sk == "earthquake" else 0.45)),
                }
            )
        self._fired_seismic_nodes: set[str] = set()
        self.seismic_execution_log: list[dict[str, Any]] = []
        self._seismic_touched_bodies: set[str] = set()

    def _step_seismic_schedule(
        self,
        stage: Any,
        t_start: float,
        t_end: float,
        *,
        world_root: str = "/World",
    ) -> list[str]:
        if not self._seismic_schedule:
            return []
        events: list[str] = []
        for srec in self._seismic_schedule:
            nid = srec["node_id"]
            kind = srec["kind"]
            rid = srec["target_room_id"]
            t0 = float(srec["trigger_time_s"])
            t1 = t0 + float(srec["duration_s"])
            imp = float(srec["impulse_scale"])
            intens = float(srec["intensity"])
            if t_start + 1e-9 < t0 or t_start - 1e-9 > t1:
                continue
            if nid not in self._fired_seismic_nodes:
                self._fired_seismic_nodes.add(nid)
                affected = 0
                if stage is not None:
                    try:
                        from pxr import Gf, UsdPhysics

                        vx = round(0.85 * intens * imp, 4)
                        vy = round(-0.55 * intens * imp, 4)
                        for proot in iter_loaded_prop_roots(stage, world_root):
                            for prim in proot.GetChildren():
                                if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                                    continue
                                rb = UsdPhysics.RigidBodyAPI(prim)
                                if rb.GetKinematicEnabledAttr().Get() or not rb.GetRigidBodyEnabledAttr().Get():
                                    continue
                                vel_attr = rb.GetVelocityAttr()
                                if vel_attr:
                                    vel_attr.Set(Gf.Vec3f(vx, vy, 0.0))
                                    self._seismic_touched_bodies.add(str(prim.GetPath()))
                                    affected += 1
                    except Exception:
                        pass
                self.seismic_execution_log.append(
                    {
                        "node_id": nid,
                        "kind": kind,
                        "target_room_id": rid,
                        "trigger_time_s": t0,
                        "triggered_at_s": round(max(t_start, t0), 3),
                        "impulse_scale": imp,
                        "intensity": intens,
                        "affected_dynamic_bodies": affected,
                    }
                )
                events.append(f"seismic_trigger:{kind}:{nid}:room={rid}:scale={imp:.2f}:bodies={affected}")
            events.append(f"seismic:{kind}:{nid}:scale={imp:.2f}")
        return events

    def _sync_fire_to_smoke_and_fields(
        self,
        *,
        stage: Any = None,
        world_root: str = "/World",
    ) -> list[str]:
        """Synchronize live FireThermalEngine state into SmokeDustController zones & SpatialFieldEngine."""
        if self.fire_thermal is None:
            return []
        events: list[str] = []
        zones_by_id = {z.zone_id: z for z in self.smoke.zones}
        bound_rooms: set[str] = set()
        for rid, zid in self._fire_zone_bindings:
            bound_rooms.add(rid)
            st = self.fire_thermal.states.get(rid)
            zone = zones_by_id.get(zid)
            if st is not None and zone is not None:
                zone.density = round(float(st.smoke_density), 4)

        for rid, st in self.fire_thermal.states.items():
            dens = round(float(st.smoke_density), 5)
            if self.spatial_fields._smoke_sources:
                self.spatial_fields.room_smoke_density[rid] = max(
                    self.spatial_fields.room_smoke_density.get(rid, 0.0), dens
                )
            else:
                self.spatial_fields.room_smoke_density[rid] = dens
            if st.ignited or dens > 0.001:
                events.append(f"fire_thermal:{rid}:{dens:.4f}")
            if st.sprinkler_active:
                sp_id = f"live_spill_sprinkler_{rid}"
                if sp_id not in self.spatial_fields.friction_patches:
                    rm_sp = self.spatial_fields.rooms_by_id[rid]
                    poly_pts = [[round(float(px), 4), round(float(py), 4)] for px, py in outline(rm_sp)]
                    self.spatial_fields.register_dynamic_friction_patch(
                        {
                            "spill_id": sp_id,
                            "floor_index": rm_sp.floor_index,
                            "room_id": rid,
                            "elevation_z": rm_sp.elevation_z,
                            "bounds_xy": rm_sp.bounds_xy,
                            "polygon_xy": poly_pts,
                            "friction_static": 0.22,
                            "friction_dynamic": 0.17,
                        },
                        stage=stage,
                        world_root=world_root,
                    )
                    self._sprinkler_patch_ids.add(sp_id)
                    events.append(f"fire_sprinkler_wet_floor:{rid}")
            if rid not in bound_rooms:
                zid = f"diffused_smoke_{rid}"
                if dens > 0.001:
                    if zid not in zones_by_id:
                        rm = self.spatial_fields.rooms_by_id[rid]
                        (x0, y0), (x1, y1) = rm.bounds_xy
                        sz = min(2.4, rm.ceiling_height * 0.8)
                        z = SmokeDustZoneSpec(
                            zone_id=zid,
                            center_xyz=(
                                round(0.5 * (x0 + x1), 3),
                                round(0.5 * (y0 + y1), 3),
                                round(rm.elevation_z + sz * 0.5, 3),
                            ),
                            scale_xyz=(round((x1 - x0) * 0.88, 3), round((y1 - y0) * 0.88, 3), round(sz, 3)),
                            density=round(dens, 4),
                            depth_beta=round(dens * 0.60, 4),
                        )
                        self.smoke.zones.append(z)
                        zones_by_id[zid] = z
                    else:
                        zones_by_id[zid].density = round(dens, 4)
                        zones_by_id[zid].depth_beta = round(dens * 0.60, 4)
                elif zid in zones_by_id:
                    zones_by_id[zid].density = 0.0
                    zones_by_id[zid].depth_beta = 0.0
        return events

    def _sync_flood_to_spatial_fields(self) -> list[str]:
        """Synchronize live FloodHydroEngine depths into SpatialFieldEngine water zones."""
        if self.flood_hydro is None:
            return []
        from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

        events: list[str] = []
        default_s = float(self.spec.structure.default_floor_friction_static)
        default_d = float(self.spec.structure.default_floor_friction_dynamic)

        for rid, st in self.flood_hydro.states.items():
            d = round(float(st.depth_m), 5)
            fid = self._flood_field_by_room.get(rid)
            if d <= 0.0005 and fid is None:
                continue
            rm = self.spatial_fields.rooms_by_id[rid]
            if fid is None:
                fid = f"dynamic_flood_{rid}"
                self._flood_field_by_room[rid] = fid
            (x0, y0), (x1, y1) = rm.bounds_xy
            surf_z = float(rm.elevation_z) + d
            if d > 0.004:
                drag_coeff = round(min(1.8, 0.35 + 4.2 * d), 4)
                fric_s = round(max(0.12, 0.36 - 0.65 * d), 4)
                fric_d = round(max(0.09, 0.28 - 0.55 * d), 4)
                events.append(f"flood_hydro:{rid}:{d:.4f}")
            else:
                drag_coeff = 0.0
                fric_s = default_s
                fric_d = default_d

            existing = self.spatial_fields.water_zones.get(fid)
            if existing is None:
                poly_pts = [[round(float(px), 4), round(float(py), 4)] for px, py in outline(rm)]
                cutout_list = [
                    [[round(a, 4), round(b, 4)], [round(c, 4), round(d_y, 4)]]
                    for (a, b), (c, d_y) in room_floor_cutouts(self.spec, rm)
                ]
                self.spatial_fields.water_zones[fid] = {
                    "field_id": fid,
                    "floor_index": rm.floor_index,
                    "room_id": rid,
                    "bounds_xyz": [[x0, y0, rm.elevation_z], [x1, y1, max(rm.elevation_z + 0.05, surf_z)]],
                    "polygon_xy": poly_pts,
                    "floor_cutouts": cutout_list,
                    "water_depth_m": d,
                    "water_surface_z_m": surf_z,
                    "drag_coeff": drag_coeff,
                    "friction_static": fric_s,
                    "friction_dynamic": fric_d,
                }
            else:
                existing["bounds_xyz"][1][2] = max(float(rm.elevation_z) + 0.05, surf_z)
                existing["water_depth_m"] = d
                existing["water_surface_z_m"] = surf_z
                existing["drag_coeff"] = drag_coeff
                existing["friction_static"] = fric_s
                existing["friction_dynamic"] = fric_d
        return events

    def attach_stage(self, stage: Any) -> int:
        """Bind stage-level runtime extensions (e.g. omni.anim.people AnimationGraph)."""
        return self.actors.attach_stage(stage)

    def reset_stage(self, stage: Any, world_root: str = "/World") -> None:
        """Cleanly revert every runtime USD mutation (items, spills, moved props, doors, lights, fire/flood)."""
        self.behaviors.reset_stage(
            stage,
            lighting_ctrl=self.lighting,
            spatial_fields=self.spatial_fields,
            world_root=world_root,
        )
        for sp_id in list(self._sprinkler_patch_ids):
            self.spatial_fields.clear_dynamic_friction_patch(
                sp_id,
                stage=stage,
                world_root=world_root,
                remove=True,
            )
        self._sprinkler_patch_ids.clear()
        if self.fire_thermal is not None:
            self.fire_thermal.reset()
            self._sync_fire_to_smoke_and_fields(stage=stage, world_root=world_root)
            if stage is not None:
                self.fire_thermal.sync_stage(stage, 0.0, world_root=world_root, cleanup=True)
        if self.flood_hydro is not None:
            self.flood_hydro.reset()
            self._sync_flood_to_spatial_fields()
            if stage is not None:
                self.flood_hydro.sync_water_meshes(stage, world_root=world_root, cleanup=True)
        if stage is not None and self._seismic_touched_bodies:
            try:
                from pxr import Gf, UsdPhysics

                for bpath in list(self._seismic_touched_bodies):
                    bprim = stage.GetPrimAtPath(bpath)
                    if bprim and bprim.IsValid() and bprim.HasAPI(UsdPhysics.RigidBodyAPI):
                        vattr = UsdPhysics.RigidBodyAPI(bprim).GetVelocityAttr()
                        if vattr:
                            vattr.Set(Gf.Vec3f(0.0, 0.0, 0.0))
            except Exception:
                pass
        self._seismic_touched_bodies.clear()
        self._fired_seismic_nodes.clear()
        self.seismic_execution_log.clear()
        if stage is not None:
            for path, value in self.lighting._base_intensity.items():
                prim = stage.GetPrimAtPath(path)
                if prim and prim.IsValid():
                    attr = prim.GetAttribute("inputs:intensity")
                    if attr and attr.IsValid():
                        attr.Set(value)

    def step_sim(
        self, stage: Any, robot: Any, sim_time_s: float, device: Any
    ) -> list[str]:
        events: list[str] = []
        dt_step = float(self._step_dt) if self._step_dt > 0.0 else (1.0 / 60.0)
        t_end = float(sim_time_s) + float(self._step_dt) if self._step_dt > 0.0 else float(sim_time_s)
        world_root = (
            "/World/CompiledWorld"
            if stage is not None and stage.GetPrimAtPath("/World/CompiledWorld")
            else "/World"
        )
        events.extend(self.lighting.step_usd(stage, sim_time_s))
        events.extend(self.elevators.step(stage, sim_time_s, world_root=world_root))
        events.extend(
            self._step_seismic_schedule(stage, float(sim_time_s), t_end, world_root=world_root)
        )

        robot_xyz: tuple[float, float, float] | None = None
        robot_vxy: tuple[float, float] | None = None
        if robot is not None and hasattr(robot, "data"):
            pos = robot.data.root_pos_w[0].detach().cpu().tolist()
            vel = robot.data.root_lin_vel_w[0].detach().cpu().tolist()
            robot_xyz = (float(pos[0]), float(pos[1]), float(pos[2]))
            robot_vxy = (float(vel[0]), float(vel[1]))

        events.extend(
            self.actors.step_actors(
                stage,
                sim_time_s,
                robot_xyz=robot_xyz,
                robot_vel_xy=robot_vxy,
                elevators=self.elevators,
            )
        )
        world_root = (
            "/World/CompiledWorld"
            if stage is not None and stage.GetPrimAtPath("/World/CompiledWorld")
            else "/World"
        )
        if self.behaviors.enabled:
            events.extend(
                self.behaviors.step(
                    stage,
                    sim_time_s,
                    self.actors._states,
                    lighting_ctrl=self.lighting,
                    spatial_fields=self.spatial_fields,
                    world_root=world_root,
                )
            )
        events.extend(
            self.spatial_fields.step_environment_wind_on_stage(
                stage,
                sim_time_s,
                dt=dt_step,
                world_root=world_root,
            )
        )
        events.extend(
            self.spatial_fields.step_smoke_diffusion(
                sim_time_s,
                door_angles_deg=self.behaviors.door_angles_deg,
                smoke_ctrl=self.smoke,
            )
        )
        if self.fire_thermal is not None:
            self.fire_thermal.step(t_end, door_angles_deg=self.behaviors.door_angles_deg)
            events.extend(self._sync_fire_to_smoke_and_fields(stage=stage, world_root=world_root))
            if stage is not None:
                self.fire_thermal.sync_stage(stage, t_end, world_root=world_root)
        if self.flood_hydro is not None:
            self.flood_hydro.step(t_end, door_angles_deg=self.behaviors.door_angles_deg)
            events.extend(self._sync_flood_to_spatial_fields())
            if stage is not None:
                self.flood_hydro.sync_water_meshes(stage, world_root=world_root)
                self.flood_hydro.step_physx_buoyancy(stage, dt_step, world_root=world_root)
        if robot is not None:
            events.extend(
                self.physics.step_wrench(robot, sim_time_s, device, robot_xyz=robot_xyz)
            )
        return events

    def process_fpv_sensors(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        robot_xyz: tuple[float, float, float],
        robot_yaw_rad: float,
        rays: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        events: list[str] = []
        rgb_out, depth_out, smoke_ev = self.smoke.apply_rgbd(
            rgb, depth, robot_xyz, rays
        )
        events.extend(smoke_ev)

        rgb_out, glare_on = self.lighting.apply_fpv_glare(
            rgb_out, robot_yaw_rad, camera_xyz=robot_xyz
        )
        if glare_on:
            events.append("lighting:backlight_glare")

        rgb_out, smudge_on = self.occlusion.apply_lens_smudge(rgb_out)
        if smudge_on:
            events.append("occlusion:lens_smudge")

        return rgb_out, depth_out, events
