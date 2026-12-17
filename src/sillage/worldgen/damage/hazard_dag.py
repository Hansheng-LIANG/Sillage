"""W4 · Cascading Multi-Hazard Causal Event Graph (Hazard DAG).

Models real-world compound disasters where a primary event triggers coupled secondary hazards
along a deterministic timeline:
  Earthquake (t=0s) -> Power Outage (t=2s) + Pipe-Burst Flood (t=5s) + Electrical Fire (t=10s) -> Aftershock (t=90s)
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sillage.specs.structure import (
    is_axis_aligned,
    polygon_interior_point,
    polygon_safe_interior_point,
    rectangles,
)
from sillage.specs.world_spec import (
    PhysicsForceSpec,
    RoomSpec,
    SmokeDustZoneSpec,
    SpatialFieldSpec,
    WorldSpec,
)
from sillage.worldgen.compiler.geometry import outline


def _room_interior_xy(room: RoomSpec) -> tuple[float, float]:
    poly = outline(room)
    if is_axis_aligned(poly):
        rects = list(rectangles(poly))
        if rects:
            (x0, y0), (x1, y1) = max(rects, key=lambda rc: (rc[1][0] - rc[0][0]) * (rc[1][1] - rc[0][1]))
            return (0.5 * (x0 + x1), 0.5 * (y0 + y1))
    pt = polygon_safe_interior_point(poly, min_margin=0.15) or polygon_interior_point(poly)
    return (float(pt[0]), float(pt[1]))


HazardKind = Literal["earthquake", "fire", "flood", "power_outage", "aftershock"]


class HazardNodeSpec(BaseModel):
    """Single node in a cascading multi-hazard causal graph."""

    node_id: str
    kind: HazardKind
    target_room_id: str
    trigger_time_s: float = Field(default=0.0, ge=0.0)
    parent_node_id: str | None = None
    delay_s: float = Field(default=0.0, ge=0.0)
    intensity: float = Field(default=0.75, ge=0.1, le=1.0)
    params: dict[str, Any] = Field(default_factory=dict)


class CascadingHazardDAG(BaseModel):
    """Acyclic causal graph of coupled multi-hazard events."""

    dag_id: str
    seed: int = 42
    nodes: list[HazardNodeSpec] = Field(default_factory=list)

    def resolve_schedule(self) -> list[dict[str, Any]]:
        """Topologically sort nodes and resolve absolute activation timestamps."""
        by_id = {n.node_id: n for n in self.nodes}
        resolved_t: dict[str, float] = {}
        visiting: set[str] = set()

        def _time_of(nid: str) -> float:
            if nid in resolved_t:
                return resolved_t[nid]
            if nid in visiting:
                raise ValueError(f"Cycle detected in CascadingHazardDAG at node {nid!r}")
            visiting.add(nid)
            node = by_id[nid]
            if node.parent_node_id is not None:
                if node.parent_node_id not in by_id:
                    raise ValueError(f"Unknown parent_node_id {node.parent_node_id!r} for {nid!r}")
                t = _time_of(node.parent_node_id) + float(node.delay_s)
            else:
                t = float(node.trigger_time_s)
            visiting.remove(nid)
            resolved_t[nid] = round(t, 3)
            return resolved_t[nid]

        schedule = []
        for n in self.nodes:
            t_act = _time_of(n.node_id)
            schedule.append(
                {
                    "node_id": n.node_id,
                    "kind": n.kind,
                    "target_room_id": n.target_room_id,
                    "parent_node_id": n.parent_node_id,
                    "effective_time_s": t_act,
                    "intensity": n.intensity,
                    "params": dict(n.params),
                }
            )
        schedule.sort(key=lambda r: (r["effective_time_s"], r["node_id"]))
        return schedule


def default_cascading_dag(
    spec: WorldSpec,
    *,
    hazards: tuple[str, ...] = ("earthquake", "fire", "flood"),
    seed: int = 42,
) -> CascadingHazardDAG:
    """Build a domain-grounded cascading hazard DAG targeting real rooms in `spec`."""
    rooms = spec.structure.rooms
    f0_rooms = [r for r in rooms if r.floor_index == 0 and r.room_type not in ("corridor", "stairwell")]
    f1_rooms = [r for r in rooms if r.floor_index == 1 and r.room_type not in ("corridor", "stairwell")]
    f0_corr = next((r for r in rooms if r.floor_index == 0 and r.room_type == "corridor"), rooms[0])

    breach_room = f1_rooms[0] if f1_rooms else (f0_rooms[0] if f0_rooms else rooms[0])
    fire_room = f0_rooms[-1] if len(f0_rooms) >= 2 else (f0_rooms[0] if f0_rooms else f0_corr)
    flood_room = f0_rooms[0] if f0_rooms else f0_corr

    nodes: list[HazardNodeSpec] = []
    root_id: str | None = None
    if "earthquake" in hazards:
        root_id = "eq_mainshock"
        nodes.append(
            HazardNodeSpec(
                node_id=root_id,
                kind="earthquake",
                target_room_id=breach_room.room_id,
                trigger_time_s=0.0,
                intensity=0.85,
                params={"fracture_style": "voronoi", "natural_in_place": True},
            )
        )
        nodes.append(
            HazardNodeSpec(
                node_id="power_flicker",
                kind="power_outage",
                target_room_id=f0_corr.room_id,
                parent_node_id=root_id,
                delay_s=2.0,
                intensity=0.80,
                params={"flicker_floors": [0, 1]},
            )
        )

    if "flood" in hazards:
        nodes.append(
            HazardNodeSpec(
                node_id="flood_pipe_surge",
                kind="flood",
                target_room_id=flood_room.room_id,
                parent_node_id=root_id,
                trigger_time_s=0.0 if root_id is None else 0.0,
                delay_s=5.0 if root_id is not None else 0.0,
                intensity=0.80,
                params={"inflow_m3_per_s": 0.45, "max_depth_m": 0.65, "source": "pipe_burst_and_surge"},
            )
        )

    if "fire" in hazards:
        nodes.append(
            HazardNodeSpec(
                node_id="fire_electrical",
                kind="fire",
                target_room_id=fire_room.room_id,
                parent_node_id=root_id,
                trigger_time_s=0.0 if root_id is None else 0.0,
                delay_s=10.0 if root_id is not None else 0.0,
                intensity=0.85,
                params={"peak_hrr_kw": 850.0, "sprinkler_enabled": True},
            )
        )

    if "earthquake" in hazards:
        nodes.append(
            HazardNodeSpec(
                node_id="eq_aftershock",
                kind="aftershock",
                target_room_id=breach_room.room_id,
                parent_node_id=root_id,
                delay_s=90.0,
                intensity=0.55,
                params={"impulse_scale": 0.45},
            )
        )

    return CascadingHazardDAG(dag_id=f"{spec.meta.world_id}_dag", seed=seed, nodes=nodes)


def apply_hazard_dag_to_spec(
    spec: WorldSpec,
    dag: CascadingHazardDAG,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Attach a validated CascadingHazardDAG, OpenVDB fire/smoke zones & spatial fields to `spec`."""
    schedule = dag.resolve_schedule()
    out = spec.model_copy(deep=True)
    rooms_by_id = {r.room_id: r for r in out.structure.rooms}
    out.disturbances.hazard_dag = {
        "dag_id": dag.dag_id,
        "seed": dag.seed,
        "schedule": schedule,
    }

    from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

    for node in schedule:
        rid = node["target_room_id"]
        rm = rooms_by_id.get(rid)
        if rm is None:
            raise ValueError(
                f"Unknown target_room_id {rid!r} in CascadingHazardDAG node {node['node_id']!r}"
            )
        (x0, y0), (x1, y1) = rm.bounds_xy
        cx, cy = _room_interior_xy(rm)
        z0, z1 = rm.elevation_z, rm.elevation_z + rm.ceiling_height
        kind = node["kind"]
        t0 = float(node["effective_time_s"])
        poly_pts = [[round(float(px), 4), round(float(py), 4)] for px, py in outline(rm)]
        cutout_list = [
            [[round(a, 4), round(b, 4)], [round(c, 4), round(d, 4)]]
            for (a, b), (c, d) in room_floor_cutouts(out, rm)
        ]

        if kind in ("earthquake", "aftershock"):
            if "hazard:earthquake" not in out.meta.tags:
                out.meta.tags.append("hazard:earthquake")
            if kind == "aftershock" and "hazard:aftershock" not in out.meta.tags:
                out.meta.tags.append("hazard:aftershock")
            imp = float(node["params"].get("impulse_scale", 1.0 if kind == "earthquake" else 0.45))
            dur = float(node["params"].get("duration_s", 3.0 if kind == "earthquake" else 2.0))
            intens = float(node["intensity"])
            b_x0 = min(r.bounds_xy[0][0] for r in out.structure.rooms)
            b_y0 = min(r.bounds_xy[0][1] for r in out.structure.rooms)
            b_x1 = max(r.bounds_xy[1][0] for r in out.structure.rooms)
            b_y1 = max(r.bounds_xy[1][1] for r in out.structure.rooms)
            b_z1 = max(r.elevation_z + r.ceiling_height for r in out.structure.rooms)
            out.disturbances.physics_forces.append(
                PhysicsForceSpec(
                    event_id=f"seismic_{node['node_id']}",
                    kind="base_impulse",
                    trigger_time_s=t0,
                    duration_s=dur,
                    frame="world",
                    profile="sine",
                    force_n=(
                        round(35.0 * intens * imp, 3),
                        round(-22.0 * intens * imp, 3),
                        0.0,
                    ),
                    floor_index=rm.floor_index,
                    room_id=rid,
                )
            )
            out.disturbances.spatial_fields.append(
                SpatialFieldSpec(
                    field_id=f"field_seismic_{node['node_id']}",
                    channel="wind_force",
                    floor_index=rm.floor_index,
                    host_unit_id=rid,
                    bounds_xyz=((b_x0, b_y0, 0.0), (b_x1, b_y1, b_z1)),
                    active_window_s=(t0, round(t0 + dur, 3)),
                    params={
                        "force_n": [
                            round(18.0 * intens * imp, 3),
                            round(-12.0 * intens * imp, 3),
                            0.0,
                        ],
                        "seismic_kind": kind,
                        "node_id": node["node_id"],
                        "impulse_scale": imp,
                        "intensity": intens,
                    },
                )
            )
        elif kind == "fire":
            if "hazard:fire" not in out.meta.tags:
                out.meta.tags.append("hazard:fire")
            fire_zid = f"vdb_fire_{node['node_id']}"
            smoke_zid = f"vdb_smoke_{node['node_id']}"
            # Dynamic fire/smoke zones begin at density 0.0 before ignition and are driven
            # by FireThermalEngine once sim_time_s reaches effective_time_s.
            out.disturbances.smoke_dust.append(
                SmokeDustZoneSpec(
                    zone_id=fire_zid,
                    vdb_asset="openvdb/fire.vdb",
                    center_xyz=(round(cx, 3), round(cy, 3), round(z0 + 0.65, 3)),
                    scale_xyz=(1.6, 1.6, 2.0),
                    density=0.0,
                    depth_beta=0.45,
                )
            )
            out.disturbances.smoke_dust.append(
                SmokeDustZoneSpec(
                    zone_id=smoke_zid,
                    vdb_asset="openvdb/smoke2.vdb",
                    center_xyz=(round(cx, 3), round(cy, 3), round(z0 + rm.ceiling_height * 0.68, 3)),
                    scale_xyz=(round((x1 - x0) * 0.55, 2), round((y1 - y0) * 0.55, 2), 1.4),
                    density=0.0,
                    depth_beta=0.55,
                )
            )
            out.disturbances.spatial_fields.append(
                SpatialFieldSpec(
                    field_id=f"field_fire_{node['node_id']}",
                    channel="thermal_fire",
                    floor_index=rm.floor_index,
                    host_unit_id=rid,
                    bounds_xyz=((x0, y0, z0), (x1, y1, z1)),
                    active_window_s=(t0, 3600.0),
                    params={
                        "peak_hrr_kw": float(node["params"].get("peak_hrr_kw", 850.0)),
                        "sprinkler_enabled": bool(node["params"].get("sprinkler_enabled", True)),
                        "intensity": float(node["intensity"]),
                        "fire_zone_id": fire_zid,
                        "smoke_zone_id": smoke_zid,
                        "peak_fire_density": round(0.85 * float(node["intensity"]), 3),
                        "peak_smoke_density": round(0.75 * float(node["intensity"]), 3),
                    },
                )
            )
        elif kind == "flood":
            if "hazard:flood" not in out.meta.tags:
                out.meta.tags.append("hazard:flood")
            out.disturbances.spatial_fields.append(
                SpatialFieldSpec(
                    field_id=f"field_flood_{node['node_id']}",
                    channel="flood_water",
                    floor_index=rm.floor_index,
                    host_unit_id=rid,
                    bounds_xyz=((x0, y0, z0), (x1, y1, z0 + float(node["params"].get("max_depth_m", 0.65)))),
                    active_window_s=(t0, 3600.0),
                    params={
                        "water_depth_m": 0.0,
                        "water_surface_z_m": float(z0),
                        "inflow_m3_per_s": float(node["params"].get("inflow_m3_per_s", 0.45)),
                        "max_depth_m": float(node["params"].get("max_depth_m", 0.65)),
                        "intensity": float(node["intensity"]),
                        "polygon_xy": poly_pts,
                        "floor_cutouts": cutout_list,
                    },
                )
            )
        elif kind == "power_outage":
            if rid not in out.disturbances.lighting.flicker_rooms:
                out.disturbances.lighting.flicker_rooms.append(rid)
            raw_floors = node["params"].get("flicker_floors")
            if isinstance(raw_floors, (list, tuple, set)):
                fl_set = {int(fl) for fl in raw_floors}
                for cand_r in out.structure.rooms:
                    if (
                        cand_r.floor_index in fl_set
                        and cand_r.room_id not in out.disturbances.lighting.flicker_rooms
                    ):
                        out.disturbances.lighting.flicker_rooms.append(cand_r.room_id)

    return out, {"dag_id": dag.dag_id, "scheduled_nodes": len(schedule), "schedule": schedule}
