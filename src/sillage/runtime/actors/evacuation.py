"""W5 · Disaster-Onset Emergency Crowd Evacuation & Shelter-in-Place State Machine.

When a hazard triggers during `L2 -> L3`, live `SimLife` occupants transition seamlessly from
daily routines into hazard-aware emergency egress:
  - Builds a hazard-weighted multi-floor room graph avoiding active fires, dense smoke, deep
    floodwater, and rubble-blocked stairwells;
  - Evacuating actors dynamically reroute around hazards toward the nearest ground exit / refuge;
  - Stranded actors whose exit paths are severed transition to `sheltering_trapped` in the safest
    reachable room and emit periodic 3D acoustic distress calls (`82 dB`).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

from sillage.specs.structure import rectangles
from sillage.specs.world_spec import RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.navigation.traversability3d import compute_safe_spawns_for_room


_EXIT_ROLES = frozenset(
    {
        "triage_lobby",
        "lobby",
        "dorm_lobby",
        "atrium_plaza",
        "hotel_lobby",
        "loading_bay",
        "refuge_deck",
    }
)


@dataclass
class EvacueeState:
    actor_id: str
    role: str
    current_room_id: str
    floor_index: int
    pos_xyz: tuple[float, float, float]
    status: str = "routine"  # routine | evacuating | evacuated | sheltering_trapped
    route_room_ids: list[str] = field(default_factory=list)
    route_step: int = 0
    distress_active: bool = False
    reroutes_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "role": self.role,
            "current_room_id": self.current_room_id,
            "floor_index": self.floor_index,
            "pos_xyz": [round(v, 3) for v in self.pos_xyz],
            "status": self.status,
            "route_room_ids": list(self.route_room_ids),
            "distress_active": self.distress_active,
            "reroutes_count": self.reroutes_count,
        }


class EvacuationEngine:
    """Hazard-weighted multi-floor emergency evacuation & trapped-survivor state machine."""

    def __init__(
        self,
        spec: WorldSpec,
        *,
        allow_breach_pass: bool = True,
        min_breach_width_m: float = 0.80,
        max_breach_sill_m: float = 0.35,
        min_breach_clear_height_m: float = 0.90,
    ) -> None:
        self.spec = spec
        self.allow_breach_pass = bool(allow_breach_pass)
        self.min_breach_width_m = float(min_breach_width_m)
        self.max_breach_sill_m = float(max_breach_sill_m)
        self.min_breach_clear_height_m = float(min_breach_clear_height_m)
        self.blocked_breach_reasons: dict[str, str] = {}
        self.rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
        self._adj: dict[str, list[tuple[str, float]]] = {r.room_id: [] for r in spec.structure.rooms}

        self._safe_room_points: dict[str, tuple[float, float, float]] = {}

        def _safe_room_xyz(r: RoomSpec) -> tuple[float, float, float]:
            from sillage.specs.structure import (
                is_axis_aligned,
                polygon_interior_point,
                polygon_safe_interior_point,
                rect_to_polygon,
            )
            from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

            spawns = compute_safe_spawns_for_room(spec, r, max_spawns=1)
            if spawns:
                sx, sy, sz = spawns[0]
                return (float(sx), float(sy), float(sz))
            poly_r = outline(r)
            cuts = [rect_to_polygon(c) for c in room_floor_cutouts(spec, r)]
            safe_p = polygon_safe_interior_point(poly_r, holes=cuts, min_margin=0.22) or polygon_safe_interior_point(poly_r, holes=cuts)
            if safe_p is not None:
                return (float(safe_p[0]), float(safe_p[1]), float(r.elevation_z))
            if is_axis_aligned(poly_r):
                rects = list(rectangles(poly_r))
                if rects:
                    (x0, y0), (x1, y1) = max(
                        rects, key=lambda rc: (rc[1][0] - rc[0][0]) * (rc[1][1] - rc[0][1])
                    )
                    return (0.5 * (x0 + x1), 0.5 * (y0 + y1), float(r.elevation_z))
            ix, iy = polygon_interior_point(poly_r)
            return (float(ix), float(iy), float(r.elevation_z))

        for r in spec.structure.rooms:
            self._safe_room_points[r.room_id] = _safe_room_xyz(r)

        def _center(rid: str) -> tuple[float, float, float]:
            return self._safe_room_points[rid]

        # Horizontal doorways
        for op in spec.structure.openings:
            a, b = op.connects
            if a in self._adj and b in self._adj:
                ca, cb = _center(a), _center(b)
                d = max(1.0, math.dist(ca, cb))
                self._adj[a].append((b, d))
                self._adj[b].append((a, d))

        # Horizontal causal wall breaches: continuous 2D C-space reachability across breach
        # combining real compiled wall segments, blocking props & agent radius (N07)
        from collections import deque as _deque

        from sillage.specs.structure import contains
        from sillage.worldgen.compiler.geometry import WALL_THICKNESS, oriented_wall_segments

        half_wt = WALL_THICKNESS * 0.5
        torso_walls_by_floor: dict[int, list[tuple[float, float, float, float, float, float, float, float, float, float]]] = {}
        for rid_w, p0_w, p1_w, wyaw_w, za_w, zb_w in oriented_wall_segments(spec.structure):
            rm_w = self.rooms_by_id.get(rid_w)
            fl_w = int(rm_w.floor_index) if rm_w is not None else 0
            fz_w = float(rm_w.elevation_z) if rm_w is not None else 0.0
            if not (float(za_w) < fz_w + 1.45 and float(zb_w) > fz_w + 0.45):
                continue
            slen_w = math.hypot(p1_w[0] - p0_w[0], p1_w[1] - p0_w[1])
            if slen_w < 1e-6:
                continue
            mx_w, my_w = 0.5 * (p0_w[0] + p1_w[0]), 0.5 * (p0_w[1] + p1_w[1])
            ct_w, st_w = math.cos(wyaw_w), math.sin(wyaw_w)
            hx_w = slen_w * 0.5
            ex_w = abs(ct_w) * hx_w + abs(st_w) * half_wt
            ey_w = abs(st_w) * hx_w + abs(ct_w) * half_wt
            torso_walls_by_floor.setdefault(fl_w, []).append(
                (mx_w, my_w, ct_w, st_w, hx_w, half_wt, mx_w - ex_w, my_w - ey_w, mx_w + ex_w, my_w + ey_w)
            )

        def _breach_blocking_props(
            p0_xy: tuple[float, float],
            p1_xy: tuple[float, float],
            floor_idx: int,
            z_lo: float,
            z_hi: float,
            room_a: RoomSpec,
            room_b: RoomSpec,
            agent_radius_m: float = 0.22,
        ) -> list[str]:
            dx_b, dy_b = p1_xy[0] - p0_xy[0], p1_xy[1] - p0_xy[1]
            blen = math.hypot(dx_b, dy_b)
            if blen < 1e-4:
                return []
            tx_b, ty_b = dx_b / blen, dy_b / blen
            nx_b, ny_b = -ty_b, tx_b
            bmx = 0.5 * (p0_xy[0] + p1_xy[0])
            bmy = 0.5 * (p0_xy[1] + p1_xy[1])

            # Collect solid non-visual props on this floor whose Z spans inside the breach opening
            cand_props: list[tuple[str, float, float, float, float, float, float]] = []
            min_ps, max_ps = 0.0, blen
            max_abs_pn = 0.0
            for pr in spec.props:
                if pr.pose_xyz_yaw is None or pr.attributes.get("visual_only"):
                    continue
                rm_p = self.rooms_by_id.get(pr.room_id)
                if rm_p is not None and rm_p.floor_index != floor_idx:
                    continue
                px_p, py_p, pz_p, yaw_p = [float(v) for v in pr.pose_xyz_yaw]
                sz_p = pr.attributes.get("size_xyz")
                if not sz_p or len(sz_p) != 3:
                    continue
                sx_p, sy_p, sz_h = float(sz_p[0]), float(sz_p[1]), float(sz_p[2])
                # Small pushable/step-overable rubble chunks do not seal a wide breach for evacuees
                if pr.physics_mode == "dynamic_pushable" and sz_h < 0.45 and max(sx_p, sy_p) < 0.65:
                    continue
                p_z0 = pz_p - sz_h * 0.5 if pr.attributes.get("exact_center_z") else pz_p
                p_z1 = p_z0 + sz_h
                if p_z1 <= z_lo + 0.35 or p_z0 >= z_hi - 0.15:
                    continue
                prad = 0.5 * math.hypot(sx_p, sy_p)
                if math.hypot(px_p - bmx, py_p - bmy) > blen * 0.5 + prad + 2.5:
                    continue
                cand_props.append((pr.prop_id, px_p, py_p, math.cos(yaw_p), math.sin(yaw_p), sx_p * 0.5, sy_p * 0.5))
                # Project prop OBB corners into breach (s, n) coordinates to size local C-space window
                cy_p, sy_p_ = math.cos(yaw_p), math.sin(yaw_p)
                hx_p, hy_p = sx_p * 0.5, sy_p * 0.5
                for lx, ly in ((-hx_p, -hy_p), (hx_p, -hy_p), (hx_p, hy_p), (-hx_p, hy_p)):
                    cx_w = px_p + lx * cy_p - ly * sy_p_
                    cy_w = py_p + lx * sy_p_ + ly * cy_p
                    s_c = (cx_w - p0_xy[0]) * tx_b + (cy_w - p0_xy[1]) * ty_b
                    n_c = (cx_w - p0_xy[0]) * nx_b + (cy_w - p0_xy[1]) * ny_b
                    min_ps = min(min_ps, s_c)
                    max_ps = max(max_ps, s_c)
                    max_abs_pn = max(max_abs_pn, abs(n_c))
            if not cand_props:
                return []

            poly_a = outline(room_a)
            poly_b = outline(room_b)
            # Determine which room sits on the +n side vs -n side
            if contains(poly_a, bmx + nx_b * 0.25, bmy + ny_b * 0.25):
                pos_poly, neg_poly = poly_a, poly_b
            else:
                pos_poly, neg_poly = poly_b, poly_a

            s_lo = max(-3.8, min(-0.85, min_ps - agent_radius_m - 0.55))
            s_hi = min(blen + 3.8, max(blen + 0.85, max_ps + agent_radius_m + 0.55))
            n_ext = min(2.4, max(0.95, max_abs_pn + agent_radius_m + 0.45))
            step = 0.06
            ns = max(5, int(math.ceil((s_hi - s_lo) / step)) + 1)
            nn = max(5, int(math.ceil((2.0 * n_ext) / step)) + 1)
            r_lim = max(0.0, agent_radius_m - 1e-4)
            r_lim2 = r_lim * r_lim
            fl_walls = torso_walls_by_floor.get(floor_idx, [])

            # Filter floor walls once to the local C-space bounding box
            grid_corners = [
                (p0_xy[0] + s_v * tx_b + n_v * nx_b, p0_xy[1] + s_v * ty_b + n_v * ny_b)
                for s_v in (s_lo, s_hi)
                for n_v in (-n_ext, n_ext)
            ]
            gx_lo = min(c[0] for c in grid_corners) - agent_radius_m - 0.2
            gx_hi = max(c[0] for c in grid_corners) + agent_radius_m + 0.2
            gy_lo = min(c[1] for c in grid_corners) - agent_radius_m - 0.2
            gy_hi = max(c[1] for c in grid_corners) + agent_radius_m + 0.2
            local_walls = [
                w for w in fl_walls if w[8] >= gx_lo and w[6] <= gx_hi and w[9] >= gy_lo and w[7] <= gy_hi
            ]

            free: list[list[bool]] = [[False] * nn for _ in range(ns)]
            hit_ids: set[str] = set()
            starts: list[tuple[int, int]] = []
            goals: set[tuple[int, int]] = set()
            n_goal_thresh = max(0.55, n_ext - 0.25)

            for i_s in range(ns):
                s_val = s_lo + i_s * step
                bx_s = p0_xy[0] + tx_b * s_val
                by_s = p0_xy[1] + ty_b * s_val
                for i_n in range(nn):
                    n_val = -n_ext + i_n * step
                    wx = bx_s + nx_b * n_val
                    wy = by_s + ny_b * n_val
                    # Keep BFS strictly inside the two rooms (or directly across the breach centerline)
                    in_rooms = (
                        (n_val >= 0.0 and contains(pos_poly, wx, wy))
                        or (n_val <= 0.0 and contains(neg_poly, wx, wy))
                        or (abs(n_val) <= 0.08 and 0.0 <= s_val <= blen)
                    )
                    if not in_rooms:
                        continue
                    # 1. Wall C-space check (wall thickness + agent radius)
                    wall_hit = False
                    for mx_w, my_w, ct_w, st_w, hx_w, hy_w, wx0, wy0, wx1, wy1 in local_walls:
                        if wx < wx0 - r_lim or wx > wx1 + r_lim or wy < wy0 - r_lim or wy > wy1 + r_lim:
                            continue
                        dx_w, dy_w = wx - mx_w, wy - my_w
                        u_w = dx_w * ct_w + dy_w * st_w
                        v_w = -dx_w * st_w + dy_w * ct_w
                        du_w = max(0.0, abs(u_w) - hx_w)
                        dv_w = max(0.0, abs(v_w) - hy_w)
                        if du_w * du_w + dv_w * dv_w < r_lim2:
                            wall_hit = True
                            break
                    if wall_hit:
                        continue
                    # 2. Prop OBB C-space check (exact 2D box distance < agent_radius_m)
                    prop_hit = False
                    for pid_p, px_p, py_p, cy_p, sy_p, hx_p, hy_p in cand_props:
                        rx_l = (wx - px_p) * cy_p + (wy - py_p) * sy_p
                        ry_l = -(wx - px_p) * sy_p + (wy - py_p) * cy_p
                        du_p = max(0.0, abs(rx_l) - hx_p)
                        dv_p = max(0.0, abs(ry_l) - hy_p)
                        if du_p * du_p + dv_p * dv_p < r_lim2:
                            prop_hit = True
                            if -0.4 <= s_val <= blen + 0.4 and abs(n_val) <= n_ext:
                                hit_ids.add(pid_p)
                    if prop_hit:
                        continue
                    free[i_s][i_n] = True
                    if n_val <= -n_goal_thresh:
                        starts.append((i_s, i_n))
                    elif n_val >= n_goal_thresh:
                        goals.add((i_s, i_n))

            if not starts or not goals:
                # Fallback if room is narrower than n_goal_thresh on one side: use deepest free rows
                if not starts:
                    for i_s in range(ns):
                        for i_n in range(nn):
                            if free[i_s][i_n] and (-n_ext + i_n * step) <= -(half_wt + agent_radius_m + 0.05):
                                starts.append((i_s, i_n))
                                break
                if not goals:
                    for i_s in range(ns):
                        for i_n in range(nn - 1, -1, -1):
                            if free[i_s][i_n] and (-n_ext + i_n * step) >= (half_wt + agent_radius_m + 0.05):
                                goals.add((i_s, i_n))
                                break
            if not starts or not goals:
                return sorted(hit_ids) if hit_ids else [p[0] for p in cand_props]

            vis: set[tuple[int, int]] = set(starts)
            q_bfs = _deque(starts)
            while q_bfs:
                cs, cn = q_bfs.popleft()
                if (cs, cn) in goals:
                    return []
                for ds_i, dn_i in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ns_i, nn_i = cs + ds_i, cn + dn_i
                    if 0 <= ns_i < ns and 0 <= nn_i < nn and free[ns_i][nn_i] and (ns_i, nn_i) not in vis:
                        vis.add((ns_i, nn_i))
                        q_bfs.append((ns_i, nn_i))
            return sorted(hit_ids) if hit_ids else [p[0] for p in cand_props]

        seen_breach_pairs: set[tuple[str, str]] = set()
        for r in spec.structure.rooms:
            for bi_idx, bc in enumerate(r.attributes.get("breach_couplings", []) or []):
                nb = str(bc.get("to_room", ""))
                if nb not in self._adj or nb == r.room_id:
                    continue
                rb = self.rooms_by_id[nb]
                if rb.floor_index != r.floor_index:
                    continue
                bid = str(bc.get("breach_id") or f"breach_{r.room_id}_{nb}_{bi_idx}")
                if not self.allow_breach_pass:
                    self.blocked_breach_reasons[bid] = "breach_pass_disabled_by_policy"
                    continue
                bw = float(bc.get("width_m", 1.2))
                sill_z = float(bc.get("sill_z", r.elevation_z + 0.15))
                top_z = float(bc.get("top_z", r.elevation_z + 2.0))
                sill_rel = sill_z - float(r.elevation_z)
                clear_h = top_z - max(float(r.elevation_z), sill_z)
                if bw < self.min_breach_width_m:
                    self.blocked_breach_reasons[bid] = f"breach_too_narrow:{bw:.2f}m"
                    continue
                if sill_rel > self.max_breach_sill_m:
                    self.blocked_breach_reasons[bid] = f"breach_sill_too_high:{sill_rel:.2f}m"
                    continue
                if clear_h < self.min_breach_clear_height_m:
                    self.blocked_breach_reasons[bid] = f"breach_clear_height_too_low:{clear_h:.2f}m"
                    continue
                p0_raw, p1_raw = bc.get("p0"), bc.get("p1")
                if p0_raw and p1_raw:
                    blockers_b = _breach_blocking_props(
                        (float(p0_raw[0]), float(p0_raw[1])),
                        (float(p1_raw[0]), float(p1_raw[1])),
                        r.floor_index,
                        max(float(r.elevation_z), sill_z),
                        top_z,
                        r,
                        rb,
                    )
                    if blockers_b:
                        self.blocked_breach_reasons[bid] = f"breach_blocked_by_props:{','.join(blockers_b)}"
                        continue
                pair = (min(r.room_id, nb), max(r.room_id, nb))
                if pair not in seen_breach_pairs:
                    seen_breach_pairs.add(pair)
                    ca, cb = _center(r.room_id), _center(nb)
                    d = max(1.2, math.dist(ca, cb) * 1.15)
                    self._adj[r.room_id].append((nb, d))
                    self._adj[nb].append((r.room_id, d))

        # Vertical stairwells
        for tr in spec.structure.elevation_transitions:
            if tr.from_room in self._adj and tr.to_room in self._adj:
                ca, cb = _center(tr.from_room), _center(tr.to_room)
                d = max(3.5, math.dist(ca, cb) * 1.35)
                self._adj[tr.from_room].append((tr.to_room, d))
                self._adj[tr.to_room].append((tr.from_room, d))

        # Ground-floor exits & refuge floors
        self.exit_rooms: set[str] = set()
        for r in spec.structure.rooms:
            role = str(r.attributes.get("role") or r.room_type)
            zname = str(r.attributes.get("zone_name") or r.attributes.get("tower_zone") or "").lower()
            is_refuge = role == "refuge_deck" or ("refuge" in zname and r.room_type != "stairwell")
            if (r.floor_index == 0 and role in _EXIT_ROLES) or is_refuge:
                self.exit_rooms.add(r.room_id)
        if not self.exit_rooms:
            f0 = [r.room_id for r in spec.structure.rooms if r.floor_index == 0 and r.room_type != "stairwell"]
            if not f0:
                f0 = [r.room_id for r in spec.structure.rooms if r.floor_index == 0]
            if f0:
                self.exit_rooms.add(f0[0])

        # Initialize evacuee states from spec.actors (or synthetic occupants if none authored)
        self.evacuees: dict[str, EvacueeState] = {}
        for idx, act in enumerate(spec.actors):
            rid = act.home_room_id if act.home_room_id in self.rooms_by_id else spec.structure.rooms[idx % len(spec.structure.rooms)].room_id
            rm = self.rooms_by_id[rid]
            p0 = act.waypoints_xyz[0] if act.waypoints_xyz else _center(rid)
            self.evacuees[act.actor_id] = EvacueeState(
                actor_id=act.actor_id,
                role=act.role or "occupant",
                current_room_id=rid,
                floor_index=rm.floor_index,
                pos_xyz=(float(p0[0]), float(p0[1]), float(p0[2])),
            )

    def register_occupant(self, actor_id: str, room_id: str, role: str = "occupant") -> None:
        rm = self.rooms_by_id[room_id]
        px, py, pz = self._safe_room_points[room_id]
        self.evacuees[actor_id] = EvacueeState(
            actor_id=actor_id,
            role=role,
            current_room_id=room_id,
            floor_index=rm.floor_index,
            pos_xyz=(px, py, pz),
        )

    def _room_hazard_cost(
        self,
        room_id: str,
        *,
        fire_engine: Any = None,
        flood_engine: Any = None,
        blocked_rooms: set[str] | None = None,
    ) -> float:
        if blocked_rooms and room_id in blocked_rooms:
            return 1e6
        cost = 0.0
        if fire_engine is not None and room_id in fire_engine.states:
            fs = fire_engine.states[room_id]
            if fs.ignited or fs.temp_upper_c >= 120.0:
                return 1e6
            if fs.smoke_density > 0.35:
                cost += 120.0 * fs.smoke_density
            if fs.temp_upper_c > 55.0:
                cost += (fs.temp_upper_c - 55.0) * 3.0
        if flood_engine is not None and room_id in flood_engine.states:
            ws = flood_engine.states[room_id]
            if ws.depth_m >= 0.55:
                return 1e6
            if ws.depth_m > 0.15:
                cost += 80.0 * ws.depth_m
        return cost

    def plan_safe_route(
        self,
        start_room_id: str,
        *,
        fire_engine: Any = None,
        flood_engine: Any = None,
        blocked_rooms: set[str] | None = None,
    ) -> tuple[list[str], float]:
        """Dijkstra shortest hazard-weighted route from `start_room_id` to nearest safe exit."""
        pq: list[tuple[float, str]] = [(0.0, start_room_id)]
        dist: dict[str, float] = {start_room_id: 0.0}
        prev: dict[str, str | None] = {start_room_id: None}
        best_exit: str | None = None
        best_cost = float("inf")

        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist.get(u, float("inf")):
                continue
            if u in self.exit_rooms and d_u < best_cost:
                # Ensure the exit itself is not engulfed in fire/blocked
                ex_pen = self._room_hazard_cost(u, fire_engine=fire_engine, flood_engine=flood_engine, blocked_rooms=blocked_rooms)
                if ex_pen < 5e5:
                    best_cost = d_u
                    best_exit = u
                    break
            for v, edge_w in self._adj.get(u, []):
                pen = self._room_hazard_cost(v, fire_engine=fire_engine, flood_engine=flood_engine, blocked_rooms=blocked_rooms)
                nd = d_u + edge_w + pen
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))

        if best_exit is None or best_cost >= 5e5:
            return [], float("inf")
        path: list[str] = []
        cur: str | None = best_exit
        while cur is not None:
            path.append(cur)
            cur = prev.get(cur)
        path.reverse()
        return path, round(best_cost, 3)

    def trigger_and_step(
        self,
        *,
        fire_engine: Any = None,
        flood_engine: Any = None,
        blocked_rooms: set[str] | None = None,
        advance_hops: int = 1,
    ) -> dict[str, Any]:
        """Plan/replan hazard-aware evacuation for all occupants and advance `advance_hops`."""
        blocked = blocked_rooms or set()
        evacuating = evacuated = trapped = 0
        distress_emitters: list[dict[str, Any]] = []

        for st in self.evacuees.values():
            if st.status == "evacuated":
                evacuated += 1
                continue
            new_route, cost = self.plan_safe_route(
                st.current_room_id,
                fire_engine=fire_engine,
                flood_engine=flood_engine,
                blocked_rooms=blocked,
            )
            if not new_route or cost >= 5e5:
                st.status = "sheltering_trapped"
                st.route_room_ids = []
                st.distress_active = True
                trapped += 1
                distress_emitters.append(
                    {
                        "source_id": f"distress_{st.actor_id}",
                        "kind": "survivor_call",
                        "room_id": st.current_room_id,
                        "pos_xyz": list(st.pos_xyz),
                        "spl_1m_db": 82.0,
                    }
                )
            else:
                if st.route_room_ids:
                    if st.current_room_id in st.route_room_ids:
                        expected_remaining = st.route_room_ids[st.route_room_ids.index(st.current_room_id) :]
                    else:
                        expected_remaining = st.route_room_ids
                    if new_route != expected_remaining:
                        st.reroutes_count += 1
                st.route_room_ids = new_route
                st.distress_active = False
                # Advance along safe path
                next_idx = min(len(new_route) - 1, max(0, int(advance_hops)))
                st.current_room_id = new_route[next_idx]
                rm = self.rooms_by_id[st.current_room_id]
                st.floor_index = rm.floor_index
                st.pos_xyz = self._safe_room_points[st.current_room_id]
                if st.current_room_id in self.exit_rooms:
                    st.status = "evacuated"
                    evacuated += 1
                else:
                    st.status = "evacuating"
                    evacuating += 1

        return {
            "evacuating_count": evacuating,
            "evacuated_count": evacuated,
            "trapped_count": trapped,
            "distress_emitters": distress_emitters,
            "evacuees": {aid: s.to_dict() for aid, s in self.evacuees.items()},
        }
