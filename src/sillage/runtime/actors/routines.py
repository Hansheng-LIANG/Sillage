"""Semantic-anchor-driven multi-floor daily routine synthesizer for autonomous pedestrians.

Generates heterogeneous, task-agnostic long-term routines directly from a
compiled or authored WorldSpec (rooms, openings, elevation transitions, and
semantic anchors) without any manual waypoint authoring.
"""

from __future__ import annotations

from collections import deque
import math
import random
from typing import Any

from sillage.specs.world_spec import ActorSpec, ElevationTransitionSpec, RoomSpec, WorldSpec

_OFFICE_PERSONAS = [
    ("engineer", 1.06, ("open_office", "break_lounge", "meeting_room", "open_office")),
    ("researcher", 1.02, ("wet_lab", "open_office", "break_lounge", "wet_lab")),
    ("lead", 1.12, ("exec_office", "meeting_room", "lobby", "open_office")),
    ("visitor", 0.96, ("lobby", "meeting_room", "break_lounge", "lobby")),
    ("lab_tech", 1.08, ("wet_lab", "lobby", "wet_lab", "break_lounge")),
    ("coordinator", 1.04, ("open_office", "lobby", "exec_office", "meeting_room")),
    ("intern", 1.14, ("open_office", "break_lounge", "wet_lab", "open_office")),
    ("facilities", 0.98, ("lobby", "break_lounge", "open_office", "wet_lab")),
]

_DORM_PERSONAS = [
    ("student_a", 1.08, ("dorm_quad", "study_lounge", "washroom", "dorm_quad")),
    ("student_b", 1.04, ("dorm_quad", "apt_living", "dorm_lobby", "dorm_quad")),
    ("grad_a", 1.02, ("dorm_double", "study_lounge", "dorm_lobby", "dorm_double")),
    ("warden", 0.96, ("dorm_lobby", "washroom", "study_lounge", "dorm_lobby")),
    ("resident_a", 1.10, ("apt_living", "washroom", "dorm_lobby", "apt_living")),
    ("student_c", 1.06, ("dorm_quad", "dorm_lobby", "apt_living", "study_lounge")),
    ("grad_b", 1.00, ("dorm_double", "apt_living", "washroom", "dorm_double")),
    ("student_d", 1.12, ("dorm_quad", "washroom", "study_lounge", "dorm_quad")),
]

_HOSPITAL_PERSONAS = [
    ("doctor", 1.08, ("clinic_exam", "inpatient_ward", "nurse_station", "clinic_exam")),
    ("nurse", 1.12, ("nurse_station", "inpatient_ward", "pharmacy_lab", "emergency_bay")),
    ("patient", 0.92, ("triage_lobby", "clinic_exam", "pharmacy_lab", "triage_lobby")),
    ("orderly", 1.04, ("emergency_bay", "pharmacy_lab", "inpatient_ward", "triage_lobby")),
    ("pharmacist", 1.00, ("pharmacy_lab", "nurse_station", "triage_lobby", "pharmacy_lab")),
    ("visitor", 0.95, ("triage_lobby", "inpatient_ward", "nurse_station", "triage_lobby")),
]

_WAREHOUSE_PERSONAS = [
    ("picker", 1.10, ("high_rack_storage", "packing_floor", "loading_bay", "high_rack_storage")),
    ("assembler", 1.04, ("assembly_line", "tool_locker", "high_rack_storage", "assembly_line")),
    ("qc_inspector", 1.02, ("qc_office", "assembly_line", "packing_floor", "qc_office")),
    ("dispatcher", 1.08, ("loading_bay", "qc_office", "packing_floor", "loading_bay")),
    ("tech", 1.06, ("tool_locker", "assembly_line", "qc_office", "high_rack_storage")),
    ("handler", 1.12, ("loading_bay", "high_rack_storage", "packing_floor", "loading_bay")),
]

_MALL_PERSONAS = [
    ("shopper_a", 1.02, ("atrium_plaza", "fashion_boutique", "cafe_bistro", "book_showroom")),
    ("shopper_b", 0.98, ("convenience_mart", "food_court", "fashion_boutique", "atrium_plaza")),
    ("barista", 1.06, ("cafe_bistro", "convenience_mart", "food_court", "cafe_bistro")),
    ("security", 1.10, ("atrium_plaza", "fashion_boutique", "food_court", "convenience_mart")),
    ("clerk", 1.04, ("book_showroom", "cafe_bistro", "atrium_plaza", "book_showroom")),
    ("browser", 0.96, ("atrium_plaza", "book_showroom", "food_court", "fashion_boutique")),
]

_HOTEL_PERSONAS = [
    ("guest_a", 1.02, ("hotel_lobby", "guest_king", "all_day_dining", "fitness_lounge")),
    ("guest_b", 0.98, ("exec_suite", "all_day_dining", "hotel_lobby", "exec_suite")),
    ("housekeeper", 1.08, ("linen_service", "guest_king", "exec_suite", "linen_service")),
    ("concierge", 1.06, ("hotel_lobby", "all_day_dining", "fitness_lounge", "hotel_lobby")),
    ("traveler", 1.04, ("hotel_lobby", "exec_suite", "guest_king", "all_day_dining")),
    ("attendant", 1.00, ("fitness_lounge", "linen_service", "hotel_lobby", "guest_king")),
]

_ROLE_ACTIVITIES = {
    "open_office": "work_at_desk",
    "wet_lab": "inspect_bench",
    "meeting_room": "attend_meeting",
    "exec_office": "review_plan",
    "break_lounge": "get_coffee",
    "lobby": "check_reception",
    "dorm_lobby": "pick_parcel",
    "dorm_quad": "rest_at_dorm",
    "dorm_double": "study_in_room",
    "apt_living": "chat_in_lounge",
    "study_lounge": "read_in_study",
    "washroom": "wash_up",
    "triage_lobby": "check_in_triage",
    "emergency_bay": "treat_patient",
    "clinic_exam": "consult_doctor",
    "pharmacy_lab": "dispense_medicine",
    "inpatient_ward": "ward_round",
    "nurse_station": "update_chart",
    "loading_bay": "check_manifest",
    "high_rack_storage": "pick_inventory",
    "packing_floor": "pack_shipment",
    "assembly_line": "assemble_unit",
    "qc_office": "review_qc",
    "tool_locker": "grab_tools",
    "atrium_plaza": "browse_directory",
    "fashion_boutique": "browse_apparel",
    "convenience_mart": "grab_drinks",
    "cafe_bistro": "order_coffee",
    "food_court": "eat_meal",
    "book_showroom": "browse_books",
    "hotel_lobby": "check_in_desk",
    "guest_king": "rest_in_room",
    "exec_suite": "host_meeting",
    "all_day_dining": "have_breakfast",
    "linen_service": "collect_linens",
    "fitness_lounge": "stretch_relax",
    "corridor": "transit",
    "stairwell": "climb_stairs",
}


def _room_center_xy(room: RoomSpec) -> tuple[float, float]:
    (x0, y0), (x1, y1) = room.bounds_xy
    return ((x0 + x1) * 0.5, (y0 + y1) * 0.5)


def _stair_flight_waypoints(
    tr: ElevationTransitionSpec,
    from_room: RoomSpec,
    to_room: RoomSpec,
    ascending: bool,
) -> list[tuple[float, float, float]]:
    """Build smooth 3D centerline waypoints across a U_landing or straight staircase."""
    z_low = min(from_room.elevation_z, to_room.elevation_z)
    z_high = max(from_room.elevation_z, to_room.elevation_z)
    z_mid = 0.5 * (z_low + z_high)
    if tr.stair_shape == "U_landing" and tr.floor_cutout_xy is not None:
        (cx0, cy0), (cx1, cy1) = tr.floor_cutout_xy
        cw = cx1 - cx0
        ch = cy1 - cy0
        flight_w = max(1.05, min(tr.width_m, (cw - 0.16) * 0.5))
        landing_d = min(1.30, ch * 0.30)
        x_f1 = cx0 + flight_w * 0.5 + 0.04
        x_f2 = cx1 - flight_w * 0.5 - 0.04
        y_entry = cy0 - 0.45
        y_mid = cy1 - landing_d * 0.5
        up_pts = [
            (round(x_f1, 3), round(y_entry, 3), z_low),
            (round(x_f1, 3), round(cy0 + 0.15, 3), z_low),
            (round(x_f1, 3), round(y_mid, 3), z_mid),
            (round(x_f2, 3), round(y_mid, 3), z_mid),
            (round(x_f2, 3), round(cy0 + 0.15, 3), z_high),
            (round(x_f2, 3), round(y_entry, 3), z_high),
        ]
        return up_pts if ascending else list(reversed(up_pts))

    sx0, sy0 = tr.start_xy
    sx1, sy1 = tr.end_xy
    pts = [(sx0, sy0, z_low), (sx1, sy1, z_high)]
    return pts if ascending else list(reversed(pts))


def _elevator_ride_waypoints(
    ev: Any,
    from_room: RoomSpec,
    to_room: RoomSpec,
) -> list[tuple[float, float, float]]:
    """Wait in front of hall door -> step into car -> vertical lift -> step out on dest floor."""
    (ex0, ey0), (ex1, ey1) = ev.shaft_bounds_xy
    ecx, ecy = round(0.5 * (ex0 + ex1), 3), round(0.5 * (ey0 + ey1), 3)
    wx, wy = (
        (ecx, round(ey0 - 0.85, 3))
        if ev.door_side == "S"
        else (ecx, round(ey1 + 0.85, 3))
        if ev.door_side == "N"
        else (round(ex0 - 0.85, 3), ecy)
        if ev.door_side == "W"
        else (round(ex1 + 0.85, 3), ecy)
    )
    zf = float(from_room.elevation_z)
    zt = float(to_room.elevation_z)
    return [
        (wx, wy, zf),
        (ecx, ecy, zf),
        (ecx, ecy, zt),
        (wx, wy, zt),
    ]


def _build_room_graph(
    spec: WorldSpec, *, include_elevators: bool = True, include_stairs: bool = True
) -> dict[str, list[tuple[str, str, Any]]]:
    """Graph mapping room_id -> list of (neighbor_room_id, edge_kind, edge_obj)."""
    adj: dict[str, list[tuple[str, str, Any]]] = {r.room_id: [] for r in spec.structure.rooms}
    for op in spec.structure.openings:
        a, b = op.connects
        if a in adj and b in adj:
            adj[a].append((b, "opening", op))
            adj[b].append((a, "opening", op))
    if include_stairs:
        for tr in spec.structure.elevation_transitions:
            if tr.from_room in adj and tr.to_room in adj:
                adj[tr.from_room].append((tr.to_room, "stair_up", tr))
                adj[tr.to_room].append((tr.from_room, "stair_down", tr))
    if include_elevators:
        for ev in getattr(spec.structure, "elevators", ()):
            if ev.fault_mode != "normal":
                continue
            r_items = [(fl, rid) for fl, rid in ev.room_ids_by_floor.items() if rid in adj]
            for i in range(len(r_items)):
                for j in range(len(r_items)):
                    if i == j:
                        continue
                    adj[r_items[i][1]].append((r_items[j][1], "elevator", ev))
    return adj


def _shortest_room_path(
    adj: dict[str, list[tuple[str, str, Any]]], start_room: str, goal_room: str
) -> list[tuple[str, str, Any]] | None:
    if start_room == goal_room:
        return []
    q: deque[tuple[str, list[tuple[str, str, Any]]]] = deque([(start_room, [])])
    seen = {start_room}
    while q:
        cur, path = q.popleft()
        for nxt, kind, obj in adj.get(cur, []):
            if nxt in seen:
                continue
            npath = path + [(nxt, kind, obj)]
            if nxt == goal_room:
                return npath
            seen.add(nxt)
            q.append((nxt, npath))
    return None


def _corridor_transit_point(
    corridor: RoomSpec, p_from: tuple[float, float], p_to: tuple[float, float]
) -> list[tuple[float, float, float]]:
    """Stay on the navigable corridor centerline (supports straight, L, T, U, and atrium rings)."""
    z = corridor.elevation_z
    (x0, y0), (x1, y1) = corridor.bounds_xy

    # Atrium loop: route along south/north/west/east perimeter galleries, never across void
    void = corridor.attributes.get("atrium_void_xy")
    if void:
        (vx0, vy0), (vx1, vy1) = void
        y_s = round(0.5 * (y0 + vy0), 3)
        y_n = round(0.5 * (vy1 + y1), 3)
        x_w = round(0.5 * (x0 + vx0), 3)
        x_e = round(0.5 * (vx1 + x1), 3)
        from_north = p_from[1] >= 0.5 * (vy0 + vy1)
        to_north = p_to[1] >= 0.5 * (vy0 + vy1)
        pts: list[tuple[float, float, float]] = []
        y_a = y_n if from_north else y_s
        y_b = y_n if to_north else y_s
        pts.append((round(p_from[0], 3), y_a, z))
        if from_north != to_north:
            # Cross via nearer side gallery (west or east)
            use_w = (abs(p_from[0] - x_w) + abs(p_to[0] - x_w)) <= (abs(p_from[0] - x_e) + abs(p_to[0] - x_e))
            x_bridge = x_w if use_w else x_e
            pts.append((x_bridge, y_a, z))
            pts.append((x_bridge, y_b, z))
        pts.append((round(p_to[0], 3), y_b, z))
        return pts

    if corridor.polygon:
        ys = sorted({round(p[1], 3) for p in corridor.polygon})
        xs = sorted({round(p[0], 3) for p in corridor.polygon})
        y_mid = 0.5 * (ys[0] + ys[1]) if len(ys) >= 2 else 0.5 * (y0 + y1)
        # Identify vertical branch centerlines (L has 1 east branch, T has 1 middle branch, U has 2 branches)
        if len(xs) >= 4:
            # Determine if U-corridor (two outer legs) vs T-junction (one inner leg)
            top_pts = sorted({round(p[0], 3) for p in corridor.polygon if abs(p[1] - ys[-1]) < 0.02})
            if len(top_pts) >= 4:
                # U-corridor: west leg [xs[0], xs[1]], east leg [xs[-2], xs[-1]]
                x_legs = [0.5 * (xs[0] + xs[1]), 0.5 * (xs[-2] + xs[-1])]
            else:
                # T-junction: single vertical stem [top_pts[0], top_pts[1]]
                x_legs = [0.5 * (top_pts[0] + top_pts[-1])]
        else:
            # L-corridor: single east leg [xs[-2], xs[-1]]
            x_legs = [0.5 * (xs[-2] + xs[-1])] if len(xs) >= 2 else [0.5 * (x0 + x1)]

        def _nearest_leg(px: float) -> float:
            return min(x_legs, key=lambda lx: abs(lx - px))

        pts = []
        if p_from[1] > ys[1] + 0.05:
            lx = round(_nearest_leg(p_from[0]), 3)
            pts.append((lx, round(p_from[1], 3), z))
            pts.append((lx, round(y_mid, 3), z))
        else:
            pts.append((round(p_from[0], 3), round(y_mid, 3), z))
        if p_to[1] > ys[1] + 0.05:
            lx = round(_nearest_leg(p_to[0]), 3)
            pts.append((lx, round(y_mid, 3), z))
            pts.append((lx, round(p_to[1], 3), z))
        else:
            pts.append((round(p_to[0], 3), round(y_mid, 3), z))
        return pts

    y_mid = 0.5 * (y0 + y1)
    return [
        (round(p_from[0], 3), round(y_mid, 3), z),
        (round(p_to[0], 3), round(y_mid, 3), z),
    ]


def _append_pt(pts: list[tuple[float, float, float]], pt: tuple[float, float, float]) -> None:
    if not pts or math.dist(pts[-1], pt) > 0.08:
        pts.append(pt)


def _route_between_stops(
    spec: WorldSpec,
    adj: dict[str, list[tuple[str, str, Any]]],
    rooms_by_id: dict[str, RoomSpec],
    start_room: str,
    start_xyz: tuple[float, float, float],
    goal_room: str,
    goal_xyz: tuple[float, float, float],
) -> list[tuple[float, float, float]]:
    """Build collision-free 3D waypoints from one semantic anchor to another across rooms/floors."""
    path = _shortest_room_path(adj, start_room, goal_room)
    if path is None:
        return []
    pts: list[tuple[float, float, float]] = [start_xyz]
    cur_room = start_room
    for i, (nxt_room, kind, obj) in enumerate(path):
        r_cur = rooms_by_id[cur_room]
        r_nxt = rooms_by_id[nxt_room]
        if kind == "opening":
            ox, oy = obj.center_xy
            z = r_cur.elevation_z
            if r_cur.room_type == "corridor":
                for cp in _corridor_transit_point(r_cur, (pts[-1][0], pts[-1][1]), (ox, oy)):
                    _append_pt(pts, cp)
            _append_pt(pts, (round(ox, 3), round(oy, 3), z))
            # Step 0.45 m inside destination room when entering a non-corridor room
            if r_nxt.room_type != "corridor" and i == len(path) - 1:
                cx, cy = _room_center_xy(r_nxt)
                vx, vy = cx - ox, cy - oy
                d = max(math.hypot(vx, vy), 1e-4)
                _append_pt(pts, (round(ox + vx / d * 0.45, 3), round(oy + vy / d * 0.45, 3), z))
        elif kind in ("stair_up", "stair_down"):
            for sp in _stair_flight_waypoints(obj, r_cur, r_nxt, ascending=(kind == "stair_up")):
                _append_pt(pts, sp)
        elif kind == "elevator":
            ev_pts = _elevator_ride_waypoints(obj, r_cur, r_nxt)
            if r_cur.room_type == "corridor":
                for cp in _corridor_transit_point(r_cur, (pts[-1][0], pts[-1][1]), (ev_pts[0][0], ev_pts[0][1])):
                    _append_pt(pts, cp)
            for ep in ev_pts:
                _append_pt(pts, ep)
        cur_room = nxt_room
    _append_pt(pts, goal_xyz)
    return pts


def populate_routine_actors(
    spec: WorldSpec,
    *,
    count: int = 6,
    seed: int = 0,
    allow_multifloor: bool = True,
    forced_stops_by_idx: dict[int, list[str]] | None = None,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Populate a WorldSpec with heterogeneous, long-term daily-routine pedestrians.

    Uses only semantic anchors & structural connectivity from `spec` (zero manual waypoints).
    """
    out = spec.model_copy(deep=True)
    rng = random.Random(f"m5_routines:{spec.meta.world_id}:{seed}")
    rooms_by_id = {r.room_id: r for r in out.structure.rooms}
    adj = _build_room_graph(out)

    # Collect navigable semantic anchors (prefer room POIs over raw corridor transit anchors)
    room_anchors: dict[str, list[Any]] = {}
    for anc in out.structure.anchors:
        if anc.anchor_id == "spawn":
            continue
        rm = rooms_by_id.get(anc.room_id)
        if rm is None:
            continue
        if rm.room_type in ("corridor", "stairwell"):
            continue
        room_anchors.setdefault(anc.room_id, []).append(anc)

    # Fallback: synthesize room-center anchors for non-corridor rooms without explicit anchors
    for rm in out.structure.rooms:
        if rm.room_type not in ("corridor", "stairwell") and rm.room_id not in room_anchors:
            cx, cy = _room_center_xy(rm)
            room_anchors[rm.room_id] = [
                type("Anc", (), {"anchor_id": f"auto_{rm.room_id}", "room_id": rm.room_id, "xyz": (cx, cy, rm.elevation_z)})()
            ]

    all_room_ids = sorted(room_anchors.keys())
    if not all_room_ids:
        raise ValueError("No navigable rooms available for routine actors")

    # Group rooms by role for persona matching
    rooms_by_role: dict[str, list[str]] = {}
    for rid in all_room_ids:
        rm = rooms_by_id[rid]
        role = str(rm.attributes.get("role") or rm.room_type)
        rooms_by_role.setdefault(role, []).append(rid)

    arch = out.meta.building_archetype.lower()
    if "hospital" in arch or "clinic" in arch:
        personas = _HOSPITAL_PERSONAS
    elif "warehouse" in arch or "factory" in arch:
        personas = _WAREHOUSE_PERSONAS
    elif "retail" in arch or "mall" in arch:
        personas = _MALL_PERSONAS
    elif "hotel" in arch:
        personas = _HOTEL_PERSONAS
    elif "dorm" in arch or "apt" in arch:
        personas = _DORM_PERSONAS
    else:
        personas = _OFFICE_PERSONAS

    has_working_elev = any(
        ev.fault_mode == "normal" for ev in getattr(out.structure, "elevators", ())
    )
    adj_stairs_only = _build_room_graph(out, include_elevators=False, include_stairs=True)
    adj_elev_pref = _build_room_graph(out, include_elevators=True, include_stairs=False) if has_working_elev else adj

    # Open interior doors along actor routes? Keep open/ajar doors preferred; pushable doors stay traversable for actors
    actors: list[ActorSpec] = []
    manifest_actors: list[dict[str, Any]] = []
    used_starts: list[tuple[float, float, float]] = []

    for idx in range(count):
        role_name, base_spd, preferred_roles = personas[idx % len(personas)]
        # Pick 4-5 distinct stops across floors (forcing cross-floor legs when num_floors >= 2)
        forced_for_idx = (
            [r for r in forced_stops_by_idx.get(idx, []) if r in room_anchors]
            if forced_stops_by_idx
            else []
        )
        if len(forced_for_idx) >= 2:
            stop_rooms = list(forced_for_idx)
        else:
            stop_rooms = list(forced_for_idx)
            for pref in preferred_roles:
                if len(stop_rooms) >= 4:
                    break
                cands = list(rooms_by_role.get(pref, []))
                if not cands:
                    cands = list(all_room_ids)
                if not allow_multifloor:
                    cands = [r for r in cands if rooms_by_id[r].floor_index == 0] or cands
                rng.shuffle(cands)
                chosen = None
                for cand in cands:
                    if cand not in stop_rooms:
                        chosen = cand
                        break
                if chosen is None:
                    chosen = cands[0]
                stop_rooms.append(chosen)

            # Ensure at least half the actors traverse multiple floors when building has >= 2 floors
            if allow_multifloor and out.meta.num_floors >= 2 and idx % 2 == 0:
                floors_visited = {rooms_by_id[r].floor_index for r in stop_rooms}
                if len(floors_visited) < 2:
                    other_floor_rooms = [
                        r for r in all_room_ids if rooms_by_id[r].floor_index not in floors_visited
                    ]
                    if other_floor_rooms and len(stop_rooms) > 1:
                        stop_rooms[-1] = rng.choice(other_floor_rooms)

        # Pick a start stop that doesn't collide with previously placed actor starts
        stops = []
        for s_i, rid in enumerate(stop_rooms):
            anc = rng.choice(room_anchors[rid])
            xyz = tuple(float(v) for v in anc.xyz)
            if s_i == 0 and any(math.dist(xyz, u) < 0.85 for u in used_starts):
                if forced_for_idx:
                    # Stay in the forced room with a small safe offset rather than jumping rooms
                    rm_f = rooms_by_id[rid]
                    (rx0, ry0), (rx1, ry1) = rm_f.bounds_xy
                    ox = min(rx1 - 0.5, max(rx0 + 0.5, xyz[0] + 0.45 * ((idx % 3) - 1)))
                    oy = min(ry1 - 0.5, max(ry0 + 0.5, xyz[1] + 0.45 * (1 if idx % 2 else -1)))
                    xyz = (ox, oy, xyz[2])
                else:
                    alt_rooms = [r for r in all_room_ids if r not in stop_rooms]
                    if alt_rooms:
                        rid = rng.choice(alt_rooms)
                        anc = rng.choice(room_anchors[rid])
                        xyz = tuple(float(v) for v in anc.xyz)
            rm = rooms_by_id[rid]
            role_key = str(rm.attributes.get("role") or rm.room_type)
            stops.append(
                {
                    "anchor_id": anc.anchor_id,
                    "room_id": rid,
                    "floor_index": rm.floor_index,
                    "xyz": [round(xyz[0], 3), round(xyz[1], 3), round(xyz[2], 4)],
                    "dwell_s": round(rng.uniform(2.0, 4.5), 2),
                    "activity": _ROLE_ACTIVITIES.get(role_key, "visit"),
                }
            )
        used_starts.append(tuple(stops[0]["xyz"]))

        # Split multi-floor actors between elevator riders and stair climbers when elevator exists
        actor_uses_elev = has_working_elev and (idx % 2 == 0)
        actor_adj = adj_elev_pref if actor_uses_elev else adj_stairs_only

        # Assemble cyclic 3D polyline connecting stop[0] -> stop[1] -> ... -> stop[0]
        full_pts: list[tuple[float, float, float]] = []
        dwell_by_wp: dict[int, float] = {}
        activity_by_wp: dict[int, str] = {}
        for s_i in range(len(stops)):
            cur = stops[s_i]
            nxt = stops[(s_i + 1) % len(stops)]
            leg = _route_between_stops(
                out,
                actor_adj,
                rooms_by_id,
                cur["room_id"],
                tuple(cur["xyz"]),
                nxt["room_id"],
                tuple(nxt["xyz"]),
            )
            if not leg:
                leg = _route_between_stops(
                    out,
                    adj,
                    rooms_by_id,
                    cur["room_id"],
                    tuple(cur["xyz"]),
                    nxt["room_id"],
                    tuple(nxt["xyz"]),
                )
            if not leg:
                continue
            if not full_pts:
                full_pts.extend(leg)
                dwell_by_wp[0] = cur["dwell_s"]
                activity_by_wp[0] = cur["activity"]
            else:
                for p in leg[1:]:
                    _append_pt(full_pts, p)
            end_idx = len(full_pts) - 1
            dwell_by_wp[end_idx] = nxt["dwell_s"]
            activity_by_wp[end_idx] = nxt["activity"]

        if len(full_pts) < 2:
            continue

        aid = f"routine_{idx:02d}_{role_name}"
        spd = round(max(0.85, min(1.22, base_spd + rng.uniform(-0.06, 0.06))), 3)
        start_floor = stops[0]["floor_index"]
        start_z = rooms_by_id[stops[0]["room_id"]].elevation_z
        actor = ActorSpec(
            actor_id=aid,
            source="isaac_people",
            behavior="social_orca",
            animation="walk",
            floor_index=start_floor,
            elevation_z=start_z,
            home_room_id=stops[0]["room_id"],
            avoid_robot=True,
            speed_mps=spd,
            waypoints_xy=[(p[0], p[1]) for p in full_pts],
            waypoints_xyz=full_pts,
            role=role_name,
            routine=stops,
            dwell_by_wp=dwell_by_wp,
            activity_by_wp=activity_by_wp,
        )
        actors.append(actor)
        manifest_actors.append(
            {
                "actor_id": aid,
                "role": role_name,
                "speed_mps": spd,
                "floors_visited": sorted({s["floor_index"] for s in stops}),
                "stops": stops,
                "waypoint_count": len(full_pts),
            }
        )

    out.actors = actors
    summary = {
        "world_id": out.meta.world_id,
        "actor_count": len(actors),
        "multifloor_actors": sum(1 for a in manifest_actors if len(a["floors_visited"]) >= 2),
        "actors": manifest_actors,
    }
    return out, summary
