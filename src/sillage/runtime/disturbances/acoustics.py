"""W5 · Topology-Aware 3D Spatial Acoustic Propagation Engine (Audio-Visual SAR).

Computes realistic sound pressure levels (SPL in dB) and arrival bearings across multi-floor
buildings for survivor distress calls (`82 dB`), active fires (`74 dB`), flood currents (`68 dB`),
and emergency alarms (`90 dB`):
  - Inverse-square geometric spreading loss;
  - Hinged-door-angle aperture attenuation (`Door 0 deg`: -18 dB vs `Door 75 deg`: -2 dB);
  - Wall transmission loss (`-24 dB/wall`) and floor-slab attenuation (`-28 dB/floor`, reduced to
    `-4 dB` when a `D7` structural floor breach connects the floors!).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

from sillage.runtime.disturbances.spatial_fields import door_conductance
from sillage.specs.structure import contains, rectangles
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.navigation.traversability3d import room_floor_cutouts


def _rect_poly_overlap_area(
    rect_xy: tuple[tuple[float, float], tuple[float, float]],
    poly: list[tuple[float, float]],
) -> float:
    (qx0, qy0), (qx1, qy1) = rect_xy
    total = 0.0
    for (rx0, ry0), (rx1, ry1) in rectangles(poly):
        ox = max(0.0, min(qx1, rx1) - max(qx0, rx0))
        oy = max(0.0, min(qy1, ry1) - max(qy0, ry0))
        total += ox * oy
    return total


@dataclass
class AcousticEmitter:
    source_id: str
    kind: str  # survivor_call | fire_crackle | flood_rush | alarm_bell
    room_id: str
    pos_xyz: tuple[float, float, float]
    spl_1m_db: float = 82.0


class AcousticPropagationEngine:
    """Topology- and door-angle-aware 3D acoustic propagation engine."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
        self._room_polygons = {r.room_id: outline(r) for r in spec.structure.rooms}
        self.emitters: dict[str, AcousticEmitter] = {}
        # Room adjacency: room_a -> [(room_b, opening_id, door_mode, init_angle)]
        self._edges: dict[str, list[tuple[str, str, str, float]]] = {r.room_id: [] for r in spec.structure.rooms}
        seen_edge_keys: set[tuple[str, str, str]] = set()
        for op in spec.structure.openings:
            a, b = op.connects
            if a in self._edges and b in self._edges:
                self._edges[a].append((b, op.opening_id, op.door_mode, float(op.initial_angle_deg)))
                self._edges[b].append((a, op.opening_id, op.door_mode, float(op.initial_angle_deg)))
                seen_edge_keys.add((min(a, b), max(a, b), op.opening_id))
        for r in spec.structure.rooms:
            for bc in r.attributes.get("breach_couplings", []) or []:
                nb = str(bc.get("to_room", ""))
                if nb not in self._edges or nb == r.room_id:
                    continue
                bid = str(bc.get("breach_id") or f"breach_{min(r.room_id, nb)}_{max(r.room_id, nb)}")
                ek = (min(r.room_id, nb), max(r.room_id, nb), bid)
                if ek in seen_edge_keys:
                    continue
                seen_edge_keys.add(ek)
                self._edges[r.room_id].append((nb, bid, "none", 90.0))
                self._edges[nb].append((r.room_id, bid, "none", 90.0))

        # Open vertical shafts / stairwells / D7 breaches transmit sound almost unobstructed between floors!
        self._vertical_open: dict[str, list[str]] = {r.room_id: [] for r in spec.structure.rooms}
        for tr in spec.structure.elevation_transitions:
            if tr.from_room in self._vertical_open and tr.to_room in self._vertical_open:
                if tr.to_room not in self._vertical_open[tr.from_room]:
                    self._vertical_open[tr.from_room].append(tr.to_room)
                if tr.from_room not in self._vertical_open[tr.to_room]:
                    self._vertical_open[tr.to_room].append(tr.from_room)
        for r in spec.structure.rooms:
            if r.floor_index <= 0:
                continue
            for (qx0, qy0), (qx1, qy1) in room_floor_cutouts(spec, r):
                rect_xy = ((float(qx0), float(qy0)), (float(qx1), float(qy1)))
                for cand in spec.structure.rooms:
                    if cand.floor_index != r.floor_index - 1:
                        continue
                    if _rect_poly_overlap_area(rect_xy, self._room_polygons[cand.room_id]) > 0.2:
                        if cand.room_id not in self._vertical_open[r.room_id]:
                            self._vertical_open[r.room_id].append(cand.room_id)
                        if r.room_id not in self._vertical_open[cand.room_id]:
                            self._vertical_open[cand.room_id].append(r.room_id)

    def add_emitter(
        self,
        source_id: str,
        *,
        kind: str,
        room_id: str,
        pos_xyz: tuple[float, float, float],
        spl_1m_db: float = 82.0,
    ) -> None:
        self.emitters[source_id] = AcousticEmitter(
            source_id=source_id,
            kind=kind,
            room_id=room_id,
            pos_xyz=(float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])),
            spl_1m_db=float(spl_1m_db),
        )

    def _room_at(self, x: float, y: float, z: float) -> str | None:
        fx, fy, fz = float(x), float(y), float(z)
        for r in self.spec.structure.rooms:
            if (r.elevation_z - 0.2) <= fz <= (r.elevation_z + r.ceiling_height + 0.2):
                if contains(self._room_polygons[r.room_id], fx, fy):
                    return r.room_id
        for r in self.spec.structure.rooms:
            if (r.elevation_z - 0.2) <= fz <= (r.elevation_z + r.ceiling_height + 0.2):
                for dx, dy in ((1e-4, 1e-4), (-1e-4, -1e-4), (1e-4, -1e-4), (-1e-4, 1e-4)):
                    if contains(self._room_polygons[r.room_id], fx + dx, fy + dy):
                        return r.room_id
        return None

    def _min_topology_loss_db(
        self,
        src_room: str,
        dst_room: str,
        door_angles_deg: dict[str, float],
    ) -> float:
        """Compute minimum barrier attenuation (dB) between two rooms across doors/breaches."""
        if src_room == dst_room:
            return 0.0
        pq: list[tuple[float, str]] = [(0.0, src_room)]
        best: dict[str, float] = {src_room: 0.0}
        while pq:
            loss_u, u = heapq.heappop(pq)
            if loss_u > best.get(u, float("inf")):
                continue
            if u == dst_room:
                return loss_u
            for v, oid, mode, init_deg in self._edges.get(u, []):
                ang = door_angles_deg.get(oid, init_deg)
                eff_mode = "ajar" if oid in door_angles_deg else mode
                cond = door_conductance(ang, eff_mode)
                # Closed door (cond ~0.04) -> ~18 dB loss; wide-open door (cond ~0.95) -> ~2.2 dB loss
                door_loss = 2.0 + 16.5 * (1.0 - max(0.0, min(1.0, cond)))
                nl = loss_u + door_loss
                if nl < best.get(v, float("inf")):
                    best[v] = nl
                    heapq.heappush(pq, (nl, v))
            for v in self._vertical_open.get(u, []):
                nl = loss_u + 4.0  # Open stairwell or D7 floor breach
                if nl < best.get(v, float("inf")):
                    best[v] = nl
                    heapq.heappush(pq, (nl, v))

        # Direct structural transmission fallback if topology disconnected
        r_src = self.rooms_by_id.get(src_room)
        r_dst = self.rooms_by_id.get(dst_room)
        floor_diff = abs((r_src.floor_index if r_src else 0) - (r_dst.floor_index if r_dst else 0))
        return 24.0 + 28.0 * floor_diff

    def query_sound_field(
        self,
        listener_xyz: tuple[float, float, float],
        *,
        door_angles_deg: dict[str, float] | None = None,
        noise_floor_db: float = 25.0,
    ) -> dict[str, Any]:
        """Return received SPL (dB), audibility, and 3D unit arrival bearings for all active emitters."""
        lx, ly, lz = [float(v) for v in listener_xyz]
        dst_room = self._room_at(lx, ly, lz)
        angles = door_angles_deg or {}

        received: list[dict[str, Any]] = []
        energy_sum = 10.0 ** (noise_floor_db / 10.0)
        for em in self.emitters.values():
            dx, dy, dz = em.pos_xyz[0] - lx, em.pos_xyz[1] - ly, em.pos_xyz[2] - lz
            dist = max(0.5, math.sqrt(dx * dx + dy * dy + dz * dz))
            spread_loss = 20.0 * math.log10(dist)
            topo_loss = (
                self._min_topology_loss_db(em.room_id, dst_room, angles)
                if dst_room is not None
                else 24.0
            )
            spl = round(max(0.0, em.spl_1m_db - spread_loss - topo_loss), 2)
            audible = spl > noise_floor_db
            if audible:
                energy_sum += 10.0 ** (spl / 10.0)
            received.append(
                {
                    "source_id": em.source_id,
                    "kind": em.kind,
                    "source_room_id": em.room_id,
                    "distance_m": round(dist, 3),
                    "topology_loss_db": round(topo_loss, 2),
                    "spl_db": spl,
                    "audible": audible,
                    "bearing_xyz": [round(dx / dist, 4), round(dy / dist, 4), round(dz / dist, 4)],
                }
            )
        received.sort(key=lambda r: -r["spl_db"])
        return {
            "listener_room_id": dst_room,
            "total_spl_db": round(10.0 * math.log10(max(1.0, energy_sum)), 2),
            "audible_count": sum(1 for r in received if r["audible"]),
            "sources": received,
        }
