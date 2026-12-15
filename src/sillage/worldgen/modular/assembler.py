"""Bottom-up port-constrained modular building assembly + top-down style & program synthesis.

Supports 6 building themes, 6 floorplan/volumetric topologies (including multi-floor
open atria, T-junctions, and U-courtyards), and dual vertical cores (U-landing stairs
plus optional multi-floor passenger/freight/hospital elevators).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import random
from typing import Any, Callable

from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.structure import edges as poly_edges
from sillage.specs.world_spec import ElevatorCoreSpec, WorldSpec

from .kits import furnish_module
from .modules import MODULE_LIBRARY, RoomModuleSpec
from .styles import BuildingStyleSpec, get_building_style

TOPOLOGIES = (
    "double_loaded",
    "L_corridor",
    "single_loaded",
    "atrium_loop",
    "T_junction",
    "courtyard_u",
)

VERTICAL_CORES = ("stairs_only", "stairs_and_elevator")


@dataclass
class PlacedModule:
    """One instantiated room module on a specific floor of a BuildingGraph."""

    room_id: str
    floor_index: int
    module_id: str
    role: str
    room_type: str
    bounds_xy: tuple[tuple[float, float], tuple[float, float]]
    door_side: str  # side connecting to corridor: "N" | "S" | "E" | "W"
    door_xy: tuple[float, float]
    door_width_m: float
    door_mode: str
    zone_kit: str
    sign_label: str
    exterior_sides: set[str] = field(default_factory=set)
    window_sides: set[str] = field(default_factory=set)
    polygon: list[tuple[float, float]] | None = None


@dataclass
class BuildingGraph:
    """Structured architectural blueprint produced by bottom-up modular assembly."""

    building_id: str
    building_theme: str
    style: BuildingStyleSpec
    topology: str
    num_floors: int
    seed: int
    corridor_width_m: float
    south_depth_m: float
    north_depth_m: float
    corridor_length_m: float
    stair_bounds_xy: tuple[tuple[float, float], tuple[float, float]] | None
    stair_cutout_xy: tuple[tuple[float, float], tuple[float, float]] | None
    floors: list[list[PlacedModule]]
    corridors: list[PlacedModule]
    stairwells: list[PlacedModule]
    vertical_core: str = "stairs_only"
    elevator_bounds_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    elevator_door_side: str = "S"
    atrium_void_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    corridor_spine_x_range: tuple[float, float] | None = None
    corridor_walk_y: float | None = None

    def fingerprint(self) -> str:
        payload = {
            "theme": self.building_theme,
            "style": self.style.style_id,
            "topology": self.topology,
            "vertical_core": self.vertical_core,
            "num_floors": self.num_floors,
            "dims": [
                self.corridor_width_m,
                self.south_depth_m,
                self.north_depth_m,
                self.corridor_length_m,
            ],
            "floors": [
                [(m.role, m.bounds_xy, m.door_side) for m in fl] for fl in self.floors
            ],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def layered_fingerprints(self) -> dict[str, str]:
        """Return 4 independent hashes separating topology, program, furniture groups, and style."""
        # 1. Topology graph hash: anonymous connectivity (floor count, room count, vertical cores, door-side distribution)
        topo_floors = []
        for fl in self.floors:
            sides = sorted(m.door_side for m in fl)
            poly_kinds = sorted("poly" if m.polygon and len(m.polygon) > 4 else "rect" for m in fl)
            topo_floors.append({"n": len(fl), "sides": sides, "shapes": poly_kinds})
        topo_payload = {
            "topology": self.topology,
            "num_floors": self.num_floors,
            "vertical_core": self.vertical_core,
            "has_atrium": self.atrium_void_xy is not None,
            "floors": topo_floors,
        }
        # 2. Functional program hash: theme + per-floor role composition & quantized relative area shares
        prog_floors = []
        for fl in self.floors:
            areas = [
                max(0.1, (m.bounds_xy[1][0] - m.bounds_xy[0][0]) * (m.bounds_xy[1][1] - m.bounds_xy[0][1]))
                for m in fl
            ]
            tot = max(sum(areas), 1e-6)
            prog_floors.append(
                sorted((m.role, round(a / tot, 2)) for m, a in zip(fl, areas))
            )
        prog_payload = {"theme": self.building_theme, "num_floors": self.num_floors, "floors": prog_floors}
        # 3. Furniture group hash: per-floor zone kit assignments
        furn_payload = [[(m.role, m.zone_kit, m.door_side) for m in fl] for fl in self.floors]
        # 4. Style hash: palette / materials / lighting
        style_payload = {"style_id": self.style.style_id, "theme": self.building_theme}

        def _h(obj: Any) -> str:
            return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]

        return {
            "topology_graph_hash": _h(topo_payload),
            "program_hash": _h(prog_payload),
            "furniture_group_hash": _h(furn_payload),
            "style_hash": _h(style_payload),
        }

    def summary(self) -> dict[str, Any]:
        layered = self.layered_fingerprints()
        return {
            "building_id": self.building_id,
            "theme": self.building_theme,
            "style_id": self.style.style_id,
            "topology": self.topology,
            "vertical_core": self.vertical_core,
            "has_elevator": self.elevator_bounds_xy is not None,
            "has_atrium": self.atrium_void_xy is not None,
            "num_floors": self.num_floors,
            "seed": self.seed,
            "fingerprint": self.fingerprint(),
            "layered_fingerprints": layered,
            "room_count": sum(len(fl) for fl in self.floors)
            + len(self.corridors)
            + len(self.stairwells),
            "roles_by_floor": [[m.role for m in fl] for fl in self.floors],
            "footprint_xy_m": [
                round(self.corridor_length_m, 2),
                round(self.south_depth_m + self.corridor_width_m + self.north_depth_m, 2),
            ],
        }


def _round2(v: float) -> float:
    return round(float(v), 2)


def _select_floor_roles(
    theme: str,
    floor_index: int,
    slot_count: int,
    rng: random.Random,
) -> list[RoomModuleSpec]:
    """Top-down FloorProgram: assign complementary room modules for one floor."""
    lib = {m.role: m for m in MODULE_LIBRARY[theme]}
    chosen: list[RoomModuleSpec] = []
    counts: dict[str, int] = {}

    def _add(role: str) -> None:
        m = lib[role]
        chosen.append(m)
        counts[role] = counts.get(role, 0) + 1

    if theme == "office_lab":
        if floor_index == 0:
            required = ["lobby", "open_office", "wet_lab", "meeting_room", "break_lounge"]
            pool = ["open_office", "wet_lab", "meeting_room", "break_lounge"]
        else:
            required = ["open_office", "meeting_room", "exec_office", "wet_lab", "break_lounge"]
            pool = ["open_office", "exec_office", "meeting_room", "wet_lab", "break_lounge"]
    elif theme == "dorm_apartment":
        if floor_index == 0:
            required = ["dorm_lobby", "dorm_quad", "study_lounge", "washroom", "apt_living"]
            pool = ["dorm_quad", "dorm_double", "apt_living", "study_lounge", "washroom"]
        else:
            required = ["dorm_quad", "dorm_double", "apt_living", "washroom", "study_lounge"]
            pool = ["dorm_quad", "dorm_double", "apt_living", "study_lounge", "washroom"]
    elif theme == "hospital_clinic":
        if floor_index == 0:
            required = ["triage_lobby", "emergency_bay", "pharmacy_lab", "clinic_exam", "nurse_station"]
            pool = ["emergency_bay", "clinic_exam", "pharmacy_lab", "inpatient_ward", "nurse_station"]
        elif floor_index == 1:
            required = ["clinic_exam", "pharmacy_lab", "nurse_station", "inpatient_ward", "clinic_exam"]
            pool = ["clinic_exam", "pharmacy_lab", "inpatient_ward", "nurse_station"]
        else:
            required = ["inpatient_ward", "nurse_station", "inpatient_ward", "clinic_exam", "pharmacy_lab"]
            pool = ["inpatient_ward", "clinic_exam", "nurse_station", "pharmacy_lab"]
    elif theme == "warehouse_factory":
        if floor_index == 0:
            required = ["loading_bay", "high_rack_storage", "packing_floor", "assembly_line", "tool_locker"]
            pool = ["high_rack_storage", "packing_floor", "assembly_line", "qc_office", "tool_locker"]
        else:
            required = ["assembly_line", "qc_office", "high_rack_storage", "packing_floor", "tool_locker"]
            pool = ["high_rack_storage", "packing_floor", "assembly_line", "qc_office", "tool_locker"]
    elif theme == "retail_mall":
        if floor_index == 0:
            required = ["atrium_plaza", "fashion_boutique", "convenience_mart", "cafe_bistro", "book_showroom"]
            pool = ["fashion_boutique", "convenience_mart", "cafe_bistro", "food_court", "book_showroom"]
        else:
            required = ["fashion_boutique", "food_court", "cafe_bistro", "book_showroom", "convenience_mart"]
            pool = ["fashion_boutique", "food_court", "cafe_bistro", "book_showroom", "convenience_mart"]
    elif theme == "hotel_residence":
        if floor_index == 0:
            required = ["hotel_lobby", "all_day_dining", "guest_king", "fitness_lounge", "linen_service"]
            pool = ["guest_king", "exec_suite", "fitness_lounge", "linen_service"]
        else:
            required = ["guest_king", "exec_suite", "guest_king", "linen_service", "fitness_lounge"]
            pool = ["guest_king", "exec_suite", "linen_service", "fitness_lounge"]
    else:
        raise ValueError(f"Unsupported theme {theme!r}")

    head = required[:1] if floor_index == 0 else []
    tail = list(required[1:] if floor_index == 0 else required)
    rng.shuffle(tail)
    for role in head + tail:
        if len(chosen) >= slot_count:
            break
        _add(role)

    while len(chosen) < slot_count:
        avail = [r for r in pool if counts.get(r, 0) < lib[r].max_per_floor]
        if not avail:
            avail = pool
        _add(rng.choice(avail))

    return chosen[:slot_count]


def _partition_span(
    x_start: float,
    x_end: float,
    modules: list[RoomModuleSpec],
    rng: random.Random,
) -> list[tuple[float, float]]:
    """Split `[x_start, x_end]` into contiguous non-overlapping widths matching each module."""
    total = x_end - x_start
    n = len(modules)
    if n == 0:
        return []
    raw = [rng.uniform(m.width_range_m[0], m.width_range_m[1]) for m in modules]
    scale = total / sum(raw)
    widths = [max(3.6, _round2(w * scale)) for w in raw]
    spans: list[tuple[float, float]] = []
    cur = _round2(x_start)
    for i in range(n):
        nxt = _round2(x_end) if i == n - 1 else _round2(cur + widths[i])
        if nxt <= cur + 0.5:
            nxt = _round2(cur + (x_end - cur) / (n - i))
        spans.append((cur, nxt))
        cur = nxt
    return spans


def _room_edge_tuples(room: PlacedModule) -> list[tuple[int, float, float, float]]:
    if room.polygon:
        out = []
        for a, b in poly_edges(room.polygon):
            k = int(abs(a[0] - b[0]) < 1e-5)
            out.append((k, a[1 - k], min(a[k], b[k]), max(a[k], b[k])))
        return out
    (x0, y0), (x1, y1) = room.bounds_xy
    return [
        (0, y0, x0, x1),
        (0, y1, x0, x1),
        (1, x0, y0, y1),
        (1, x1, y0, y1),
    ]


def _compute_exterior_sides(
    rooms: list[PlacedModule],
    extra_obstacles: list[tuple[tuple[float, float], tuple[float, float]]] = (),
) -> None:
    """Detect true exterior edges for each room so windows never open into another room or shaft."""
    tol = 0.02
    extra_edges: list[tuple[int, float, float, float]] = []
    for (ox0, oy0), (ox1, oy1) in extra_obstacles:
        extra_edges.extend(
            [(0, oy0, ox0, ox1), (0, oy1, ox0, ox1), (1, ox0, oy0, oy1), (1, ox1, oy0, oy1)]
        )

    for room in rooms:
        (x0, y0), (x1, y1) = room.bounds_xy
        sides: set[str] = set()
        for side, fixed_k, f_val, a, b in (
            ("S", 0, y0, x0, x1),
            ("N", 0, y1, x0, x1),
            ("W", 1, x0, y0, y1),
            ("E", 1, x1, y0, y1),
        ):
            shared = 0.0
            for other in rooms:
                if other.room_id == room.room_id:
                    continue
                for ok, of, oa, ob in _room_edge_tuples(other):
                    if ok == fixed_k and abs(of - f_val) < tol:
                        ov = min(b, ob) - max(a, oa)
                        if ov > 0.05:
                            shared += ov
            for ok, of, oa, ob in extra_edges:
                if ok == fixed_k and abs(of - f_val) < tol:
                    ov = min(b, ob) - max(a, oa)
                    if ov > 0.05:
                        shared += ov
            if shared < 0.25:
                sides.add(side)
        room.exterior_sides = sides


def _elevator_kind_for_theme(theme: str) -> str:
    if theme == "warehouse_factory":
        return "freight"
    if theme == "hospital_clinic":
        return "hospital"
    return "passenger"


def assemble_building(
    building_theme: str,
    *,
    num_floors: int = 2,
    seed: int = 100,
    style_id: str | None = None,
    topology: str | None = None,
    building_id: str | None = None,
    vertical_core: str = "stairs_only",
) -> BuildingGraph:
    """Assemble a port-constrained multi-floor BuildingGraph with aligned vertical core(s)."""
    if building_theme not in MODULE_LIBRARY:
        raise ValueError(f"Unsupported theme {building_theme!r}. Choose from {sorted(MODULE_LIBRARY)}")
    if not (1 <= num_floors <= 5):
        raise ValueError("num_floors must be in 1..5")
    if vertical_core not in VERTICAL_CORES:
        raise ValueError(f"Unknown vertical_core {vertical_core!r}. Choose from {VERTICAL_CORES}")

    rng = random.Random(f"m5_mod:{building_theme}:{num_floors}:{seed}")
    style = get_building_style(building_theme, style_id=style_id, seed=seed)
    topo = topology or TOPOLOGIES[seed % len(TOPOLOGIES)]
    if topo not in TOPOLOGIES:
        raise ValueError(f"Unknown topology {topo!r}")

    has_stairs = num_floors >= 2
    has_elev = has_stairs and vertical_core == "stairs_and_elevator"
    stair_w = 4.2 if has_stairs else 0.0
    elev_w = 2.4 if has_elev else 0.0
    elev_d = 2.4 if has_elev else 0.0
    core_w = _round2(stair_w + elev_w)

    wide_theme = building_theme in ("dorm_apartment", "hospital_clinic", "warehouse_factory")
    base_corr_w = _round2(rng.uniform(2.2, 2.5) if building_theme in ("hospital_clinic", "warehouse_factory", "retail_mall") else rng.uniform(2.1, 2.4))
    north_d = _round2(rng.uniform(5.2, 5.7) if wide_theme else rng.uniform(4.8, 5.4))
    south_d = 0.0 if topo == "single_loaded" else _round2(
        rng.uniform(5.2, 5.6) if wide_theme else rng.uniform(4.8, 5.3)
    )

    atrium_void_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    elev_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None
    corridor_spine_x: tuple[float, float] | None = None
    corridor_walk_y: float | None = None

    # --- Geometry sizing per topology ---
    if topo == "atrium_loop":
        gallery_w = 2.2
        void_d = 3.2
        corridor_w = _round2(2.0 * gallery_w + void_d)  # 7.6 m full atrium bay
        north_slots = 2
        south_slots = 3
        corridor_len = _round2(max(16.6, core_w + north_slots * rng.uniform(4.9, 5.6), south_slots * 4.8))
        y_corr0 = south_d
        y_corr1 = _round2(south_d + corridor_w)
        y_north1 = _round2(y_corr1 + north_d)
        if num_floors >= 2:
            atrium_void_xy = (
                (3.0, _round2(y_corr0 + gallery_w)),
                (_round2(corridor_len - 3.0), _round2(y_corr1 - gallery_w)),
            )
        stair_bounds = ((0.0, y_corr1), (stair_w, y_north1)) if has_stairs else None
        if has_elev:
            elev_bounds = ((stair_w, y_corr1), (_round2(stair_w + elev_w), _round2(y_corr1 + elev_d)))
        corridor_spine_x = (0.0, corridor_len)
        corridor_walk_y = _round2(y_corr0 + gallery_w * 0.5)
    elif topo == "T_junction":
        corridor_w = base_corr_w
        nw_slots = 1
        ne_slots = 2
        south_slots = 3
        nw_w = _round2(rng.uniform(4.8, 5.4))
        tx0 = _round2(core_w + nw_w)
        tx1 = _round2(tx0 + corridor_w)
        ne_w = _round2(ne_slots * rng.uniform(4.7, 5.2))
        corridor_len = _round2(max(tx1 + ne_w, south_slots * 4.8))
        y_corr0 = south_d
        y_corr1 = _round2(south_d + corridor_w)
        y_north1 = _round2(y_corr1 + north_d)
        stair_bounds = ((0.0, y_corr1), (stair_w, y_north1)) if has_stairs else None
        if has_elev:
            elev_bounds = ((stair_w, y_corr1), (_round2(stair_w + elev_w), _round2(y_corr1 + elev_d)))
        corridor_spine_x = (0.0, corridor_len)
        corridor_walk_y = _round2(y_corr0 + corridor_w * 0.5)
    elif topo == "courtyard_u":
        corridor_w = base_corr_w
        wing_d = _round2(rng.uniform(4.7, 5.2))
        court_w = _round2(max(7.2 if has_elev else 5.4, rng.uniform(6.4, 7.6)))
        x_wleg0 = wing_d
        x_wleg1 = _round2(x_wleg0 + corridor_w)
        x_eleg0 = _round2(x_wleg1 + court_w)
        x_eleg1 = _round2(x_eleg0 + corridor_w)
        corridor_len = _round2(x_eleg1 + wing_d)  # total X footprint
        wing_len = _round2(rng.uniform(9.6, 10.6))
        y_corr0 = south_d
        y_corr1 = _round2(south_d + corridor_w)
        y_north1 = _round2(y_corr1 + wing_len)
        north_d = wing_len
        stair_bounds = (
            ((x_wleg1, y_corr1), (_round2(x_wleg1 + stair_w), _round2(y_corr1 + 4.8)))
            if has_stairs
            else None
        )
        if has_elev:
            elev_bounds = (
                (_round2(x_wleg1 + stair_w), y_corr1),
                (_round2(x_wleg1 + stair_w + elev_w), _round2(y_corr1 + elev_d)),
            )
        corridor_spine_x = (x_wleg0, x_eleg1)
        corridor_walk_y = _round2(y_corr0 + corridor_w * 0.5)
    elif topo == "double_loaded":
        corridor_w = base_corr_w
        north_slots = rng.choice([2, 3])
        south_slots = rng.choice([2, 3])
        corridor_len = _round2(
            max(14.8, core_w + north_slots * 4.6, south_slots * 4.6, core_w + north_slots * rng.uniform(4.7, 5.4))
        )
        y_corr0 = south_d
        y_corr1 = _round2(south_d + corridor_w)
        y_north1 = _round2(y_corr1 + north_d)
        stair_bounds = ((0.0, y_corr1), (stair_w, y_north1)) if has_stairs else None
        if has_elev:
            elev_bounds = ((stair_w, y_corr1), (_round2(stair_w + elev_w), _round2(y_corr1 + elev_d)))
        corridor_spine_x = (0.0, corridor_len)
        corridor_walk_y = _round2(y_corr0 + corridor_w * 0.5)
    elif topo == "L_corridor":
        corridor_w = base_corr_w
        north_slots = 2
        south_slots = 3
        corridor_len = _round2(
            max(15.8, core_w + north_slots * rng.uniform(4.8, 5.5) + corridor_w, south_slots * 4.6)
        )
        y_corr0 = south_d
        y_corr1 = _round2(south_d + corridor_w)
        y_north1 = _round2(y_corr1 + north_d)
        stair_bounds = ((0.0, y_corr1), (stair_w, y_north1)) if has_stairs else None
        if has_elev:
            elev_bounds = ((stair_w, y_corr1), (_round2(stair_w + elev_w), _round2(y_corr1 + elev_d)))
        corridor_spine_x = (0.0, corridor_len)
        corridor_walk_y = _round2(y_corr0 + corridor_w * 0.5)
    else:  # single_loaded
        corridor_w = base_corr_w
        north_slots = rng.choice([3, 4])
        south_slots = 0
        corridor_len = _round2(max(17.5, core_w + north_slots * rng.uniform(4.6, 5.3)))
        y_corr0 = south_d
        y_corr1 = _round2(south_d + corridor_w)
        y_north1 = _round2(y_corr1 + north_d)
        stair_bounds = ((0.0, y_corr1), (stair_w, y_north1)) if has_stairs else None
        if has_elev:
            elev_bounds = ((stair_w, y_corr1), (_round2(stair_w + elev_w), _round2(y_corr1 + elev_d)))
        corridor_spine_x = (0.0, corridor_len)
        corridor_walk_y = _round2(y_corr0 + corridor_w * 0.5)

    stair_cutout = (
        (
            (_round2(stair_bounds[0][0] + 0.5), _round2(stair_bounds[0][1] + 1.45)),
            (_round2(stair_bounds[1][0] - 0.5), _round2(stair_bounds[1][1] - 0.35)),
        )
        if stair_bounds is not None
        else None
    )

    floors_rooms: list[list[PlacedModule]] = []
    corridors: list[PlacedModule] = []
    stairwells: list[PlacedModule] = []

    for fl in range(num_floors):
        fl_rng = random.Random(f"m5_floor:{building_theme}:{seed}:{fl}")
        placed: list[PlacedModule] = []

        # 1. Corridor spine
        if topo == "L_corridor":
            east_branch_x0 = _round2(corridor_len - corridor_w)
            corr_poly = [
                (0.0, y_corr0),
                (corridor_len, y_corr0),
                (corridor_len, y_north1),
                (east_branch_x0, y_north1),
                (east_branch_x0, y_corr1),
                (0.0, y_corr1),
            ]
            corr_bounds = ((0.0, y_corr0), (corridor_len, y_north1))
            north_x_end = east_branch_x0
        elif topo == "T_junction":
            corr_poly = [
                (0.0, y_corr0),
                (corridor_len, y_corr0),
                (corridor_len, y_corr1),
                (tx1, y_corr1),
                (tx1, y_north1),
                (tx0, y_north1),
                (tx0, y_corr1),
                (0.0, y_corr1),
            ]
            corr_bounds = ((0.0, y_corr0), (corridor_len, y_north1))
            north_x_end = corridor_len
        elif topo == "courtyard_u":
            corr_poly = [
                (x_wleg0, y_corr0),
                (x_eleg1, y_corr0),
                (x_eleg1, y_north1),
                (x_eleg0, y_north1),
                (x_eleg0, y_corr1),
                (x_wleg1, y_corr1),
                (x_wleg1, y_north1),
                (x_wleg0, y_north1),
            ]
            corr_bounds = ((x_wleg0, y_corr0), (x_eleg1, y_north1))
            north_x_end = x_eleg1
        else:
            corr_poly = None
            corr_bounds = ((0.0, y_corr0), (corridor_len, y_corr1))
            north_x_end = corridor_len

        corr_mod = PlacedModule(
            room_id=f"corridor_f{fl}",
            floor_index=fl,
            module_id="corridor",
            role="corridor",
            room_type="corridor",
            bounds_xy=corr_bounds,
            door_side="W",
            door_xy=(corr_bounds[0][0], corridor_walk_y or _round2((y_corr0 + y_corr1) * 0.5)),
            door_width_m=1.6,
            door_mode="none",
            zone_kit="corridor_kit",
            sign_label=f"{fl + 1}F {'中庭回廊' if topo == 'atrium_loop' else '主走廊'}",
            polygon=corr_poly,
        )
        corridors.append(corr_mod)

        # 2. Vertical Stairwell Core
        if has_stairs and stair_bounds is not None:
            stair_mod = PlacedModule(
                room_id=f"stair_f{fl}",
                floor_index=fl,
                module_id="stairwell",
                role="stairwell",
                room_type="stairwell",
                bounds_xy=stair_bounds,
                door_side="S",
                door_xy=(_round2(0.5 * (stair_bounds[0][0] + stair_bounds[1][0])), stair_bounds[0][1]),
                door_width_m=1.6,
                door_mode="open",
                zone_kit="stairwell_kit",
                sign_label=f"{fl + 1}F 楼梯间",
            )
            stairwells.append(stair_mod)

        # 3. Assign room modules per topology
        if topo == "T_junction":
            tip_slots = 1
            total_slots = south_slots + nw_slots + ne_slots + tip_slots
            role_specs = _select_floor_roles(building_theme, fl, total_slots, fl_rng)
            idx = 0
            # South spine rooms
            s_specs = role_specs[idx : idx + south_slots]
            idx += south_slots
            for si, ((rx0, rx1), mspec) in enumerate(zip(_partition_span(0.0, corridor_len, s_specs, fl_rng), s_specs)):
                placed.append(
                    PlacedModule(
                        room_id=f"f{fl}_s{si}_{mspec.role}",
                        floor_index=fl,
                        module_id=mspec.module_id,
                        role=mspec.role,
                        room_type=mspec.room_type,
                        bounds_xy=((rx0, 0.0), (rx1, y_corr0)),
                        door_side="N",
                        door_xy=(_round2(0.5 * (rx0 + rx1)), y_corr0),
                        door_width_m=min(mspec.corridor_port.width_m, _round2((rx1 - rx0) * 0.45)),
                        door_mode=mspec.corridor_port.door_mode,
                        zone_kit=mspec.zone_kit,
                        sign_label=f"{fl + 1}0{si + 1} {mspec.sign_label}",
                    )
                )
            # North-West wing (between vertical core and T-branch)
            nw_specs = role_specs[idx : idx + nw_slots]
            idx += nw_slots
            for ni, ((rx0, rx1), mspec) in enumerate(zip(_partition_span(core_w, tx0, nw_specs, fl_rng), nw_specs)):
                placed.append(
                    PlacedModule(
                        room_id=f"f{fl}_nw{ni}_{mspec.role}",
                        floor_index=fl,
                        module_id=mspec.module_id,
                        role=mspec.role,
                        room_type=mspec.room_type,
                        bounds_xy=((rx0, y_corr1), (rx1, y_north1)),
                        door_side="S",
                        door_xy=(_round2(0.5 * (rx0 + rx1)), y_corr1),
                        door_width_m=min(mspec.corridor_port.width_m, _round2((rx1 - rx0) * 0.45)),
                        door_mode=mspec.corridor_port.door_mode,
                        zone_kit=mspec.zone_kit,
                        sign_label=f"{fl + 1}1{ni + 1} {mspec.sign_label}",
                    )
                )
            # North-East wing (east of T-branch)
            ne_specs = role_specs[idx : idx + ne_slots]
            idx += ne_slots
            for ni, ((rx0, rx1), mspec) in enumerate(zip(_partition_span(tx1, corridor_len, ne_specs, fl_rng), ne_specs)):
                placed.append(
                    PlacedModule(
                        room_id=f"f{fl}_ne{ni}_{mspec.role}",
                        floor_index=fl,
                        module_id=mspec.module_id,
                        role=mspec.role,
                        room_type=mspec.room_type,
                        bounds_xy=((rx0, y_corr1), (rx1, y_north1)),
                        door_side="S",
                        door_xy=(_round2(0.5 * (rx0 + rx1)), y_corr1),
                        door_width_m=min(mspec.corridor_port.width_m, _round2((rx1 - rx0) * 0.45)),
                        door_mode=mspec.corridor_port.door_mode,
                        zone_kit=mspec.zone_kit,
                        sign_label=f"{fl + 1}2{ni + 1} {mspec.sign_label}",
                    )
                )
            # Crowning T-tip room at north end of T-branch
            t_spec = role_specs[idx]
            tip_w = _round2(max(4.8, corridor_w + 2.6))
            tip_d = _round2(fl_rng.uniform(4.6, 5.2))
            tcx = _round2(0.5 * (tx0 + tx1))
            placed.append(
                PlacedModule(
                    room_id=f"f{fl}_t0_{t_spec.role}",
                    floor_index=fl,
                    module_id=t_spec.module_id,
                    role=t_spec.role,
                    room_type=t_spec.room_type,
                    bounds_xy=((_round2(tcx - tip_w * 0.5), y_north1), (_round2(tcx + tip_w * 0.5), _round2(y_north1 + tip_d))),
                    door_side="S",
                    door_xy=(tcx, y_north1),
                    door_width_m=min(t_spec.corridor_port.width_m, _round2(corridor_w - 0.35)),
                    door_mode=t_spec.corridor_port.door_mode,
                    zone_kit=t_spec.zone_kit,
                    sign_label=f"{fl + 1}30 {t_spec.sign_label}",
                )
            )
        elif topo == "courtyard_u":
            s_slots, w_slots, e_slots = 2, 2, 2
            role_specs = _select_floor_roles(building_theme, fl, s_slots + w_slots + e_slots, fl_rng)
            idx = 0
            # South spine rooms
            s_specs = role_specs[idx : idx + s_slots]
            idx += s_slots
            for si, ((rx0, rx1), mspec) in enumerate(zip(_partition_span(x_wleg0, x_eleg1, s_specs, fl_rng), s_specs)):
                placed.append(
                    PlacedModule(
                        room_id=f"f{fl}_s{si}_{mspec.role}",
                        floor_index=fl,
                        module_id=mspec.module_id,
                        role=mspec.role,
                        room_type=mspec.room_type,
                        bounds_xy=((rx0, 0.0), (rx1, y_corr0)),
                        door_side="N",
                        door_xy=(_round2(0.5 * (rx0 + rx1)), y_corr0),
                        door_width_m=min(mspec.corridor_port.width_m, _round2((rx1 - rx0) * 0.45)),
                        door_mode=mspec.corridor_port.door_mode,
                        zone_kit=mspec.zone_kit,
                        sign_label=f"{fl + 1}0{si + 1} {mspec.sign_label}",
                    )
                )
            # West outer wing rooms (doors on East face -> west U-corridor leg)
            w_specs = role_specs[idx : idx + w_slots]
            idx += w_slots
            for wi, ((ry0, ry1), mspec) in enumerate(zip(_partition_span(y_corr1, y_north1, w_specs, fl_rng), w_specs)):
                placed.append(
                    PlacedModule(
                        room_id=f"f{fl}_w{wi}_{mspec.role}",
                        floor_index=fl,
                        module_id=mspec.module_id,
                        role=mspec.role,
                        room_type=mspec.room_type,
                        bounds_xy=((0.0, ry0), (x_wleg0, ry1)),
                        door_side="E",
                        door_xy=(x_wleg0, _round2(0.5 * (ry0 + ry1))),
                        door_width_m=min(mspec.corridor_port.width_m, _round2((ry1 - ry0) * 0.45)),
                        door_mode=mspec.corridor_port.door_mode,
                        zone_kit=mspec.zone_kit,
                        sign_label=f"{fl + 1}1{wi + 1} {mspec.sign_label}",
                    )
                )
            # East outer wing rooms (doors on West face -> east U-corridor leg)
            e_specs = role_specs[idx : idx + e_slots]
            for ei, ((ry0, ry1), mspec) in enumerate(zip(_partition_span(y_corr1, y_north1, e_specs, fl_rng), e_specs)):
                placed.append(
                    PlacedModule(
                        room_id=f"f{fl}_e{ei}_{mspec.role}",
                        floor_index=fl,
                        module_id=mspec.module_id,
                        role=mspec.role,
                        room_type=mspec.room_type,
                        bounds_xy=((x_eleg1, ry0), (corridor_len, ry1)),
                        door_side="W",
                        door_xy=(x_eleg1, _round2(0.5 * (ry0 + ry1))),
                        door_width_m=min(mspec.corridor_port.width_m, _round2((ry1 - ry0) * 0.45)),
                        door_mode=mspec.corridor_port.door_mode,
                        zone_kit=mspec.zone_kit,
                        sign_label=f"{fl + 1}2{ei + 1} {mspec.sign_label}",
                    )
                )
        else:
            east_slots = 1 if topo == "L_corridor" else 0
            total_slots = south_slots + north_slots + east_slots
            role_specs = _select_floor_roles(building_theme, fl, total_slots, fl_rng)
            idx = 0
            if south_slots > 0:
                s_specs = role_specs[idx : idx + south_slots]
                idx += south_slots
                for si, ((rx0, rx1), mspec) in enumerate(
                    zip(_partition_span(0.0, corridor_len, s_specs, fl_rng), s_specs)
                ):
                    placed.append(
                        PlacedModule(
                            room_id=f"f{fl}_s{si}_{mspec.role}",
                            floor_index=fl,
                            module_id=mspec.module_id,
                            role=mspec.role,
                            room_type=mspec.room_type,
                            bounds_xy=((rx0, 0.0), (rx1, y_corr0)),
                            door_side="N",
                            door_xy=(_round2((rx0 + rx1) * 0.5), y_corr0),
                            door_width_m=min(mspec.corridor_port.width_m, _round2((rx1 - rx0) * 0.45)),
                            door_mode=mspec.corridor_port.door_mode,
                            zone_kit=mspec.zone_kit,
                            sign_label=f"{fl + 1}0{si + 1} {mspec.sign_label}",
                        )
                    )
            n_specs = role_specs[idx : idx + north_slots]
            idx += north_slots
            for ni, ((rx0, rx1), mspec) in enumerate(
                zip(_partition_span(core_w, north_x_end, n_specs, fl_rng), n_specs)
            ):
                placed.append(
                    PlacedModule(
                        room_id=f"f{fl}_n{ni}_{mspec.role}",
                        floor_index=fl,
                        module_id=mspec.module_id,
                        role=mspec.role,
                        room_type=mspec.room_type,
                        bounds_xy=((rx0, y_corr1), (rx1, y_north1)),
                        door_side="S",
                        door_xy=(_round2((rx0 + rx1) * 0.5), y_corr1),
                        door_width_m=min(mspec.corridor_port.width_m, _round2((rx1 - rx0) * 0.45)),
                        door_mode=mspec.corridor_port.door_mode,
                        zone_kit=mspec.zone_kit,
                        sign_label=f"{fl + 1}1{ni + 1} {mspec.sign_label}",
                    )
                )
            if east_slots > 0:
                mspec = role_specs[idx]
                east_w = _round2(fl_rng.uniform(4.6, 5.2))
                placed.append(
                    PlacedModule(
                        room_id=f"f{fl}_e0_{mspec.role}",
                        floor_index=fl,
                        module_id=mspec.module_id,
                        role=mspec.role,
                        room_type=mspec.room_type,
                        bounds_xy=((corridor_len, y_corr1), (_round2(corridor_len + east_w), y_north1)),
                        door_side="W",
                        door_xy=(corridor_len, _round2((y_corr1 + y_north1) * 0.5)),
                        door_width_m=min(mspec.corridor_port.width_m, 1.4),
                        door_mode=mspec.corridor_port.door_mode,
                        zone_kit=mspec.zone_kit,
                        sign_label=f"{fl + 1}20 {mspec.sign_label}",
                    )
                )

        floor_all = [corr_mod] + ([stairwells[-1]] if has_stairs else []) + placed
        extra_obs = [elev_bounds] if elev_bounds is not None else []
        _compute_exterior_sides(floor_all, extra_obstacles=extra_obs)

        for rm in placed:
            (rx0, ry0), (rx1, ry1) = rm.bounds_xy
            for side in sorted(rm.exterior_sides):
                if side == rm.door_side:
                    continue
                span = (rx1 - rx0) if side in ("N", "S") else (ry1 - ry0)
                if span >= 2.8:
                    rm.window_sides.add(side)
                    if len(rm.window_sides) >= 2:
                        break
        if topo == "single_loaded" and "S" in corr_mod.exterior_sides:
            corr_mod.window_sides.add("S")

        floors_rooms.append(placed)

    bid = building_id or f"mod_{building_theme}_{topo}_f{num_floors}_s{seed}"
    return BuildingGraph(
        building_id=bid,
        building_theme=building_theme,
        style=style,
        topology=topo,
        num_floors=num_floors,
        seed=seed,
        corridor_width_m=corridor_w,
        south_depth_m=south_d,
        north_depth_m=north_d,
        corridor_length_m=corridor_len,
        stair_bounds_xy=stair_bounds,
        stair_cutout_xy=stair_cutout,
        floors=floors_rooms,
        corridors=corridors,
        stairwells=stairwells,
        vertical_core=vertical_core,
        elevator_bounds_xy=elev_bounds,
        elevator_door_side="S",
        atrium_void_xy=atrium_void_xy,
        corridor_spine_x_range=corridor_spine_x,
        corridor_walk_y=corridor_walk_y,
    )


def _window_center(
    bounds_xy: tuple[tuple[float, float], tuple[float, float]], side: str
) -> tuple[tuple[float, float], float]:
    (x0, y0), (x1, y1) = bounds_xy
    if side == "S":
        return (_round2((x0 + x1) * 0.5), y0), _round2(min(2.4, (x1 - x0) * 0.48))
    if side == "N":
        return (_round2((x0 + x1) * 0.5), y1), _round2(min(2.4, (x1 - x0) * 0.48))
    if side == "W":
        return (x0, _round2((y0 + y1) * 0.5)), _round2(min(2.2, (y1 - y0) * 0.45))
    return (x1, _round2((y0 + y1) * 0.5)), _round2(min(2.2, (y1 - y0) * 0.45))


def build_modular_world(
    graph: BuildingGraph,
    choose: Callable | None = None,
    *,
    state: str = "normal",
) -> tuple[WorldSpec, dict[str, Any]]:
    """Compile a BuildingGraph into a furnished WorldSpec + pure-env inspection metadata."""
    if state not in ("normal", "cluttered"):
        raise ValueError(state)

    style = graph.style
    w = WorldBuilder(f"{graph.building_id}_{state}", seed=graph.seed)
    w.meta.building_archetype = graph.building_theme
    w.meta.theme = style.style_id
    w.meta.tags.extend(
        [
            "modular_m6",
            f"theme:{graph.building_theme}",
            f"style:{style.style_id}",
            f"topology:{graph.topology}",
            f"vertical_core:{graph.vertical_core}",
            f"floors:{graph.num_floors}",
            f"fp:{graph.fingerprint()}",
        ]
    )

    all_impulses: dict[str, list[float]] = {}
    views: dict[str, list[list[float]]] = {}
    walk_points: list[list[float]] = []

    sx_min, sx_max = graph.corridor_spine_x_range or (0.0, graph.corridor_length_m)
    cy_mid = graph.corridor_walk_y if graph.corridor_walk_y is not None else _round2(
        graph.south_depth_m + graph.corridor_width_m * 0.5
    )

    for fl in range(graph.num_floors):
        fb = w.add_floor(f"floor_{fl}", height=style.ceiling_height_m)
        z_fl = w.structure.floors[fl].elevation_z

        # 1. Corridor / Atrium room
        corr = graph.corridors[fl]
        corr_attrs: dict[str, Any] = {"lighting": style.lighting, "role": "corridor"}
        if graph.atrium_void_xy is not None:
            corr_attrs["has_atrium"] = True
            corr_attrs["atrium_void_xy"] = [list(graph.atrium_void_xy[0]), list(graph.atrium_void_xy[1])]
            if fl > 0:
                corr_attrs["floor_cutouts"] = [
                    {
                        "bounds_xy": [list(graph.atrium_void_xy[0]), list(graph.atrium_void_xy[1])],
                        "kind": "atrium_void",
                        "guardrail": True,
                    }
                ]
            if fl < graph.num_floors - 1:
                corr_attrs["ceiling_cutouts"] = [
                    {
                        "bounds_xy": [list(graph.atrium_void_xy[0]), list(graph.atrium_void_xy[1])],
                        "kind": "atrium_void",
                    }
                ]
        corr_kw = dict(
            density=state,
            floor_material=style.floor_material_for("corridor"),
            wall_material=style.wall_material_for("corridor"),
            attributes=corr_attrs,
        )
        if corr.polygon:
            fb.add_room(corr.room_id, corr.room_type, polygon=corr.polygon, **corr_kw)
        else:
            fb.add_room(corr.room_id, corr.room_type, bounds_xy=corr.bounds_xy, **corr_kw)

        if "S" in corr.window_sides:
            (cx0, cy0), (cx1, _) = corr.bounds_xy
            n_win = max(2, int((cx1 - cx0) // 4.5))
            step = (cx1 - cx0) / n_win
            for wi in range(n_win):
                fb.window(corr.room_id, (_round2(cx0 + (wi + 0.5) * step), cy0), width_m=2.2, height_m=1.75)

        # Corridor semantic waypoints (strictly inside navigable corridor / south gallery)
        w.anchor(f"poi_corr_f{fl}_west", corr.room_id, (_round2(sx_min + 1.4), cy_mid, z_fl), yaw=0.0)
        w.anchor(
            f"poi_corr_f{fl}_mid",
            corr.room_id,
            (_round2(0.5 * (sx_min + sx_max)), cy_mid, z_fl),
            yaw=0.0,
        )
        w.anchor(
            f"poi_corr_f{fl}_east",
            corr.room_id,
            (_round2(sx_max - 1.4), cy_mid, z_fl),
            yaw=math.pi,
        )
        if graph.atrium_void_xy is not None:
            # North gallery waypoint overlooking the atrium void
            y_north_gal = _round2(graph.south_depth_m + graph.corridor_width_m - 1.1)
            w.anchor(
                f"poi_atrium_f{fl}_north",
                corr.room_id,
                (_round2(0.5 * (sx_min + sx_max)), y_north_gal, z_fl),
                yaw=-math.pi / 2,
            )

        # Elevator waiting anchor right in front of the shaft hall door
        if graph.elevator_bounds_xy is not None:
            (ex0, ey0), (ex1, _) = graph.elevator_bounds_xy
            w.anchor(
                f"poi_elev_f{fl}_wait",
                corr.room_id,
                (_round2(0.5 * (ex0 + ex1)), _round2(ey0 - 0.85), z_fl),
                yaw=math.pi / 2,
            )

        # 2. Vertical Stairwell room
        if graph.num_floors >= 2:
            st = graph.stairwells[fl]
            fb.add_room(
                st.room_id,
                st.room_type,
                bounds_xy=st.bounds_xy,
                density=state,
                floor_material=style.floor_material_for("stairwell"),
                wall_material=style.wall_material_for("stairwell"),
                attributes={"lighting": style.lighting, "role": "stairwell"},
            )
            fb.connect(
                corr.room_id,
                st.room_id,
                st.door_xy,
                width_m=st.door_width_m,
                opening_id=f"d_corr_stair_f{fl}",
                door_mode="open",
            )
            sx0, sy0 = st.bounds_xy[0]
            sx1, _ = st.bounds_xy[1]
            w.anchor(
                f"poi_stair_f{fl}_landing",
                st.room_id,
                (_round2((sx0 + sx1) * 0.5), _round2(sy0 + 0.72), z_fl),
                yaw=math.pi / 2,
            )

        # 3. Functional room modules + doors + windows + RoomZoneKit furnishing
        for rm in graph.floors[fl]:
            fb.add_room(
                rm.room_id,
                rm.room_type,
                bounds_xy=rm.bounds_xy,
                density=state,
                floor_material=style.floor_material_for(rm.role),
                wall_material=style.wall_material_for(rm.role),
                attributes={
                    "lighting": style.lighting,
                    "role": rm.role,
                    "module_id": rm.module_id,
                    "sign_label": rm.sign_label,
                },
            )
            fb.connect(
                corr.room_id,
                rm.room_id,
                rm.door_xy,
                width_m=rm.door_width_m,
                opening_id=f"d_{rm.room_id}",
                door_mode=rm.door_mode,
            )
            for wside in sorted(rm.window_sides):
                wxy, ww = _window_center(rm.bounds_xy, wside)
                fb.window(rm.room_id, wxy, width_m=ww, height_m=1.75)

            room_impulses = furnish_module(
                w,
                choose,
                room_id=rm.room_id,
                kit=rm.zone_kit,
                bounds_xy=rm.bounds_xy,
                elevation_z=z_fl,
                door_side=rm.door_side,
                window_sides=rm.window_sides,
                style=style,
                state=state,
                seed=graph.seed + fl * 97,
                floor_index=fl,
                room_label=rm.sign_label,
            )
            all_impulses.update(room_impulses)

        # Floor-level camera views
        eye_z = round(z_fl + 1.54, 3)
        look_z = round(z_fl + 1.18, 3)
        views[f"f{fl}_corridor"] = [
            [_round2(sx_min + 1.1), cy_mid, eye_z],
            [_round2(sx_max - 1.5), cy_mid, look_z],
        ]
        if graph.atrium_void_xy is not None:
            (vx0, vy0), (vx1, vy1) = graph.atrium_void_xy
            vcx, vcy = _round2(0.5 * (vx0 + vx1)), _round2(0.5 * (vy0 + vy1))
            if fl == 0:
                views["f0_atrium"] = [[_round2(vx0 - 1.5), _round2(vy0 - 0.8), eye_z], [vcx, vcy, round(z_fl + style.ceiling_height_m + 1.2, 3)]]
            else:
                views[f"f{fl}_atrium"] = [[_round2(vx0 - 1.2), _round2(vy0 - 0.8), eye_z], [vcx, vcy, round(max(0.5, z_fl - 1.8), 3)]]
        if graph.elevator_bounds_xy is not None:
            (ex0, ey0), (ex1, _) = graph.elevator_bounds_xy
            ecx = _round2(0.5 * (ex0 + ex1))
            views[f"f{fl}_elevator"] = [[ecx, _round2(ey0 - 1.9), eye_z], [ecx, ey0, round(z_fl + 1.2, 3)]]

        seen_roles: set[str] = set()
        for rm in graph.floors[fl]:
            if rm.role in seen_roles and len(seen_roles) >= 2:
                continue
            seen_roles.add(rm.role)
            (rx0, ry0), (rx1, ry1) = rm.bounds_xy
            rcx, rcy = _round2((rx0 + rx1) * 0.5), _round2((ry0 + ry1) * 0.5)
            dx, dy = rm.door_xy
            cam_x = _round2(dx + (rcx - dx) * 0.25)
            cam_y = _round2(dy + (rcy - dy) * 0.25)
            views[f"f{fl}_{rm.role}"] = [[cam_x, cam_y, eye_z], [rcx, rcy, round(z_fl + 1.05, 3)]]
            if len(seen_roles) >= 3:
                break
        if graph.num_floors >= 2 and graph.stair_bounds_xy is not None:
            st0, st1 = graph.stair_bounds_xy
            views[f"f{fl}_stair"] = [
                [_round2(0.5 * (st0[0] + st1[0])), _round2(st0[1] + 0.45), eye_z],
                [_round2(0.5 * (st0[0] + st1[0])), _round2(st1[1] - 0.6), round(z_fl + 1.6, 3)],
            ]
        if fl == graph.num_floors - 1:
            tot_x = graph.corridor_length_m + (4.8 if graph.topology == "L_corridor" else 0.0)
            tot_y = graph.south_depth_m + graph.corridor_width_m + graph.north_depth_m
            views["overhead"] = [
                [_round2(tot_x * 0.5), _round2(tot_y * 0.5), round(z_fl + max(tot_x, tot_y) * 1.15, 2)],
                [_round2(tot_x * 0.5), _round2(tot_y * 0.5 + 0.01), round(z_fl, 2)],
            ]

        if fl == 0:
            walk_points = [
                [_round2(sx_min + 1.0), cy_mid, 0],
                [_round2(sx_min + (sx_max - sx_min) * 0.35), cy_mid, 5],
                [_round2(sx_min + (sx_max - sx_min) * 0.70), cy_mid, -5],
                [_round2(sx_max - 1.5), cy_mid, 175],
                [_round2(sx_min + (sx_max - sx_min) * 0.40), cy_mid, 180],
            ]

    # 4. Vertical U-landing Stairwell Transitions
    if graph.num_floors >= 2 and graph.stair_cutout_xy is not None:
        (cx0, cy0), (cx1, cy1) = graph.stair_cutout_xy
        rise_m = style.ceiling_height_m + 0.16
        n_steps = max(14, int(math.ceil(rise_m / 0.21)))
        step_h = round(rise_m / n_steps, 4)
        for fl in range(graph.num_floors - 1):
            w.transition(
                transition_id=f"stair_f{fl}_to_f{fl + 1}",
                kind="stairs",
                from_room=f"stair_f{fl}",
                to_room=f"stair_f{fl + 1}",
                start_xy=(_round2(cx0 + 0.65), cy0),
                end_xy=(_round2(cx1 - 0.65), cy0),
                width_m=1.25,
                step_height_m=step_h,
                num_steps=n_steps,
                stair_shape="U_landing",
                floor_cutout_xy=graph.stair_cutout_xy,
                include_guardrails=True,
            )

    # 5. Optional Multi-Floor Elevator Core
    if graph.num_floors >= 2 and graph.elevator_bounds_xy is not None:
        ev_kind = _elevator_kind_for_theme(graph.building_theme)
        w.structure.elevators.append(
            ElevatorCoreSpec(
                elevator_id="elev_main",
                kind=ev_kind,
                shaft_bounds_xy=graph.elevator_bounds_xy,
                door_side=graph.elevator_door_side,
                door_width_m=1.35 if ev_kind in ("freight", "hospital") else 1.15,
                door_height_m=2.20 if ev_kind == "freight" else 2.15,
                floor_indices=list(range(graph.num_floors)),
                room_ids_by_floor={fl: f"corridor_f{fl}" for fl in range(graph.num_floors)},
                initial_floor=0,
                speed_mps=1.2 if ev_kind == "freight" else 1.5,
            )
        )

    w.anchor("spawn", "corridor_f0", (_round2(sx_min + 1.6), cy_mid, 0.0), yaw=0.0)

    spec = w.build()
    lit = spec.disturbances.lighting
    lit.hdri_asset = style.hdri_asset
    lit.sun_intensity = float(style.lighting.get("sun", 3500))
    lit.sun_azimuth_deg = float(style.lighting.get("azimuth", -55))
    lit.sun_elevation_deg = 26.0

    probe_door = next(
        (op.opening_id for op in spec.structure.openings if op.door_mode == "closed_pushable"),
        None,
    )
    meta = {
        "building_summary": graph.summary(),
        "views": views,
        "walk": walk_points,
        "probe_door": probe_door,
        "chair_impulses_Ns": all_impulses,
        "anchor_count": len(spec.structure.anchors),
    }
    return spec, meta


def diversity_metrics(graphs: list[BuildingGraph]) -> dict[str, Any]:
    """Quantify non-repetition across a batch of modularly generated buildings."""
    if not graphs:
        return {"count": 0, "unique_fingerprints": 0, "mean_pairwise_dissimilarity": 0.0}
    fps = [g.fingerprint() for g in graphs]
    feature_sets = []
    for g in graphs:
        feats = {
            f"theme:{g.building_theme}",
            f"topo:{g.topology}",
            f"vcore:{g.vertical_core}",
            f"style:{g.style.style_id}",
            f"floors:{g.num_floors}",
            f"len:{round(g.corridor_length_m)}",
        }
        for fl_i, fl in enumerate(g.floors):
            for idx, rm in enumerate(fl):
                (x0, y0), (x1, y1) = rm.bounds_xy
                feats.add(f"f{fl_i}:{idx}:{rm.role}:{round(x1 - x0, 1)}")
        feature_sets.append(feats)
    dists = []
    for i in range(len(feature_sets)):
        for j in range(i + 1, len(feature_sets)):
            u = feature_sets[i] | feature_sets[j]
            inter = feature_sets[i] & feature_sets[j]
            dists.append(1.0 - len(inter) / max(len(u), 1))
    layered_list = [g.layered_fingerprints() for g in graphs]
    return {
        "count": len(graphs),
        "unique_fingerprints": len(set(fps)),
        "unique_ratio": round(len(set(fps)) / len(graphs), 4),
        "unique_topology_graphs": len({d["topology_graph_hash"] for d in layered_list}),
        "unique_programs": len({d["program_hash"] for d in layered_list}),
        "unique_furniture_groups": len({d["furniture_group_hash"] for d in layered_list}),
        "unique_styles": len({d["style_hash"] for d in layered_list}),
        "themes": sorted({g.building_theme for g in graphs}),
        "topologies": sorted({g.topology for g in graphs}),
        "vertical_cores": sorted({g.vertical_core for g in graphs}),
        "styles": sorted({g.style.style_id for g in graphs}),
        "mean_pairwise_dissimilarity": round(sum(dists) / len(dists), 4) if dists else 0.0,
    }
