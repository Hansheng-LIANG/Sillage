"""MANSION-inspired building program planner supporting both top-down theme planning and empty-shell reverse inference.

Given an empty building shell (footprint dimensions, floor count, daylight exterior sides,
vertical cores, ceiling height), infers the most geometrically feasible building purpose
and synthesizes floor-by-floor room allocations, area ratios, and adjacency constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sillage.worldgen.rng import entity_rng


ALL_SKELETON_TYPES: tuple[str, ...] = (
    "single_corridor",
    "l_wing",
    "u_courtyard",
    "loop_ring",
    "atrium_gallery",
    "dual_core_split",
)


@dataclass(frozen=True)
class EmptyShellSpec:
    """Geometric description of an empty multi-floor building shell before functional assignment."""

    shell_id: str
    footprint_length_m: float
    footprint_depth_m: float
    num_floors: int = 3
    ceiling_height_m: float = 3.2
    has_stairs: bool = True
    has_elevator: bool = True
    has_atrium: bool = False
    daylight_sides: tuple[str, ...] = ("N", "S", "E", "W")
    entry_side: str = "S"
    corridor_width_m: float = 2.6
    skeleton_type: str = "single_corridor"

    @property
    def floor_area_m2(self) -> float:
        return round(self.footprint_length_m * self.footprint_depth_m, 2)

    @property
    def total_area_m2(self) -> float:
        return round(self.floor_area_m2 * self.num_floors, 2)

    @property
    def daylight_perimeter_ratio(self) -> float:
        perim = 2.0 * (self.footprint_length_m + self.footprint_depth_m)
        lit = 0.0
        if "N" in self.daylight_sides:
            lit += self.footprint_length_m
        if "S" in self.daylight_sides:
            lit += self.footprint_length_m
        if "E" in self.daylight_sides:
            lit += self.footprint_depth_m
        if "W" in self.daylight_sides:
            lit += self.footprint_depth_m
        return round(lit / max(perim, 1e-6), 3)


@dataclass(frozen=True)
class RoomProgramSlot:
    """One planned functional room inside a floor program."""

    role: str
    room_type: str
    area_ratio: float
    min_width_m: float
    door_width_m: float
    zone: str  # "public" | "clinical" | "work" | "private" | "logistics"
    daylight_preferred: bool = True
    wing: str = "any"  # "south" | "north" | "any"


@dataclass
class FloorProgramSpec:
    """Functional program for a single building floor."""

    floor_index: int
    label: str
    slots: list[RoomProgramSlot]
    required_adjacencies: list[tuple[str, str]] = field(default_factory=list)
    restricted_transitions: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class BuildingProgramPlan:
    """Complete building-level functional plan produced by reverse inference or explicit theme."""

    shell_id: str
    inferred_theme: str
    style_id: str
    mode: str  # "reverse_inferred" | "theme_guided"
    candidate_scores: dict[str, dict[str, Any]]
    floors: list[FloorProgramSpec]
    design_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shell_id": self.shell_id,
            "inferred_theme": self.inferred_theme,
            "style_id": self.style_id,
            "mode": self.mode,
            "candidate_scores": self.candidate_scores,
            "design_notes": self.design_notes,
            "floors": [
                {
                    "floor_index": fl.floor_index,
                    "label": fl.label,
                    "slots": [
                        {
                            "role": s.role,
                            "room_type": s.room_type,
                            "area_ratio": s.area_ratio,
                            "min_width_m": s.min_width_m,
                            "door_width_m": s.door_width_m,
                            "zone": s.zone,
                            "wing": s.wing,
                        }
                        for s in fl.slots
                    ],
                    "required_adjacencies": [list(p) for p in fl.required_adjacencies],
                    "restricted_transitions": [list(p) for p in fl.restricted_transitions],
                }
                for fl in self.floors
            ],
        }


_DEFAULT_STYLES = {
    "hospital_clinic": "hospital_clinical_white",
    "office_lab": "tech_office_bright",
    "dorm_apartment": "campus_dorm_modern",
    "warehouse_factory": "industrial_steel_grey",
    "retail_mall": "mall_modern_bright",
    "hotel_residence": "hotel_luxury_warm",
}

ALL_BUILDING_THEMES: tuple[str, ...] = (
    "hospital_clinic",
    "office_lab",
    "dorm_apartment",
    "warehouse_factory",
    "retail_mall",
    "hotel_residence",
)


def default_shell_for_theme(
    theme: str,
    *,
    shell_id: str | None = None,
    skeleton_type: str | None = None,
    num_floors: int | None = None,
) -> EmptyShellSpec:
    """Return a geometrically canonical empty building shell that naturally represents `theme`.

    Each of the 6 themes defaults to a distinct non-isomorphic architectural skeleton:
      - `dorm_apartment`    -> `single_corridor`
      - `office_lab`        -> `l_wing`
      - `warehouse_factory` -> `u_courtyard`
      - `hotel_residence`   -> `loop_ring`
      - `retail_mall`       -> `atrium_gallery`
      - `hospital_clinic`   -> `dual_core_split`
    """
    sid = shell_id or f"{theme}_shell"
    presets = {
        "hospital_clinic": EmptyShellSpec(
            shell_id=sid,
            footprint_length_m=24.0,
            footprint_depth_m=14.4,
            num_floors=num_floors or 3,
            ceiling_height_m=3.2,
            has_stairs=True,
            has_elevator=True,
            has_atrium=False,
            daylight_sides=("N", "S", "E", "W"),
            entry_side="S",
            corridor_width_m=2.8,
            skeleton_type=skeleton_type or "dual_core_split",
        ),
        "office_lab": EmptyShellSpec(
            shell_id=sid,
            footprint_length_m=22.0,
            footprint_depth_m=15.6,
            num_floors=num_floors or 3,
            ceiling_height_m=3.2,
            has_stairs=True,
            has_elevator=True,
            has_atrium=False,
            daylight_sides=("N", "S"),
            entry_side="S",
            corridor_width_m=2.4,
            skeleton_type=skeleton_type or "l_wing",
        ),
        "dorm_apartment": EmptyShellSpec(
            shell_id=sid,
            footprint_length_m=18.0,
            footprint_depth_m=11.8,
            num_floors=num_floors or 3,
            ceiling_height_m=3.0,
            has_stairs=True,
            has_elevator=False,
            has_atrium=False,
            daylight_sides=("N", "S", "E", "W"),
            entry_side="S",
            corridor_width_m=2.0,
            skeleton_type=skeleton_type or "single_corridor",
        ),
        "warehouse_factory": EmptyShellSpec(
            shell_id=sid,
            footprint_length_m=24.0,
            footprint_depth_m=15.6,
            num_floors=num_floors or 2,
            ceiling_height_m=4.2,
            has_stairs=True,
            has_elevator=True,
            has_atrium=False,
            daylight_sides=("N", "S"),
            entry_side="S",
            corridor_width_m=2.6,
            skeleton_type=skeleton_type or "u_courtyard",
        ),
        "retail_mall": EmptyShellSpec(
            shell_id=sid,
            footprint_length_m=24.0,
            footprint_depth_m=16.8,
            num_floors=num_floors or 3,
            ceiling_height_m=3.5,
            has_stairs=True,
            has_elevator=True,
            has_atrium=True,
            daylight_sides=("N", "S", "E", "W"),
            entry_side="S",
            corridor_width_m=2.6,
            skeleton_type=skeleton_type or "atrium_gallery",
        ),
        "hotel_residence": EmptyShellSpec(
            shell_id=sid,
            footprint_length_m=22.0,
            footprint_depth_m=16.8,
            num_floors=num_floors or 3,
            ceiling_height_m=3.15,
            has_stairs=True,
            has_elevator=True,
            has_atrium=False,
            daylight_sides=("N", "S", "E", "W"),
            entry_side="S",
            corridor_width_m=2.2,
            skeleton_type=skeleton_type or "loop_ring",
        ),
    }
    if theme not in presets:
        raise ValueError(f"Unknown building theme: {theme!r}. Expected one of {ALL_BUILDING_THEMES}")
    return presets[theme]


def score_empty_shell_themes(shell: EmptyShellSpec) -> dict[str, dict[str, Any]]:
    """Score geometric feasibility of all 6 building themes from an empty shell alone."""
    area = shell.floor_area_m2
    daylight = shell.daylight_perimeter_ratio
    scores: dict[str, dict[str, Any]] = {}

    # Hospital: multi-floor >=2, stretcher-wide corridor (>=2.6m), dual vertical core, high daylight
    hosp = 0.40
    if shell.num_floors >= 2:
        hosp += 0.16
    if shell.has_elevator and shell.has_stairs:
        hosp += 0.22
    if shell.corridor_width_m >= 2.6:
        hosp += 0.16
    elif shell.corridor_width_m < 2.3:
        hosp -= 0.06
    if 180.0 <= area <= 520.0:
        hosp += 0.12
    if daylight >= 0.65:
        hosp += 0.08
    if shell.ceiling_height_m >= 4.0:
        hosp -= 0.20
    if shell.has_atrium:
        hosp -= 0.26
    scores["hospital_clinic"] = {
        "score": round(hosp, 4),
        "reasons": [
            f"corridor_width={shell.corridor_width_m}m",
            f"dual_vertical_core={shell.has_elevator and shell.has_stairs}",
            f"floor_area={area}m2",
        ],
    }

    # Office/Lab: double-loaded standard corridor (2.3-2.55m), versatile medium floorplate, good daylight
    off = 0.45
    if 160.0 <= area <= 480.0:
        off += 0.15
    if shell.num_floors >= 2:
        off += 0.12
    if daylight >= 0.50:
        off += 0.10
    if shell.has_elevator:
        off += 0.08
    if 2.3 <= shell.corridor_width_m <= 2.55:
        off += 0.14
    elif shell.corridor_width_m >= 2.6:
        off -= 0.08
    if shell.ceiling_height_m >= 4.0:
        off -= 0.14
    scores["office_lab"] = {
        "score": round(off, 4),
        "reasons": [f"floor_area={area}m2", f"corridor_width={shell.corridor_width_m}m", f"daylight={daylight}"],
    }

    # Warehouse/Factory: strongly favors tall ceilings (>=4.0m), 1-2 floors, large industrial bay
    wh = 0.28
    if shell.ceiling_height_m >= 4.0:
        wh += 0.48
    if shell.num_floors <= 2:
        wh += 0.16
    if area >= 220.0:
        wh += 0.12
    if shell.has_atrium:
        wh -= 0.15
    scores["warehouse_factory"] = {
        "score": round(wh, 4),
        "reasons": [f"ceiling_height={shell.ceiling_height_m}m", f"floors={shell.num_floors}", f"floor_area={area}m2"],
    }

    # Retail Mall: strongly favors open atrium + wide public concourse + multi-floor
    mall = 0.30
    if shell.has_atrium:
        mall += 0.45
    if shell.corridor_width_m >= 2.5:
        mall += 0.14
    if shell.has_elevator:
        mall += 0.10
    if area >= 240.0:
        mall += 0.10
    scores["retail_mall"] = {
        "score": round(mall, 4),
        "reasons": [f"has_atrium={shell.has_atrium}", f"corridor_width={shell.corridor_width_m}m"],
    }

    # Hotel/Residence: multi-floor >=3, elevator, full perimeter daylight, residential corridor (1.8-2.25m)
    hotel = 0.36
    if shell.num_floors >= 3:
        hotel += 0.18
    if shell.has_elevator:
        hotel += 0.14
    else:
        hotel -= 0.16
    if daylight >= 0.70:
        hotel += 0.14
    if 1.8 <= shell.corridor_width_m <= 2.25:
        hotel += 0.18
    if shell.ceiling_height_m <= 3.2:
        hotel += 0.08
    if shell.has_atrium:
        hotel -= 0.14
    scores["hotel_residence"] = {
        "score": round(hotel, 4),
        "reasons": [f"floors={shell.num_floors}", f"corridor_width={shell.corridor_width_m}m", f"daylight={daylight}"],
    }

    # Dorm/Apartment: compact floorplate (<=220m2), narrow corridor (<=2.2m), stairs-only walk-up
    dorm = 0.34
    if area <= 220.0:
        dorm += 0.20
    if not shell.has_elevator:
        dorm += 0.22
    if shell.corridor_width_m <= 2.2:
        dorm += 0.16
    if daylight >= 0.65:
        dorm += 0.08
    if shell.ceiling_height_m >= 3.8:
        dorm -= 0.16
    scores["dorm_apartment"] = {
        "score": round(dorm, 4),
        "reasons": [f"floor_area={area}m2", f"elevator={shell.has_elevator}", f"corridor_width={shell.corridor_width_m}m"],
    }

    return scores


def _hospital_floor_programs(num_floors: int) -> list[FloorProgramSpec]:
    floors: list[FloorProgramSpec] = []
    for fl in range(num_floors):
        if fl == 0:
            floors.append(
                FloorProgramSpec(
                    floor_index=0,
                    label="1F Outpatient & Emergency",
                    slots=[
                        RoomProgramSlot("triage_lobby", "lobby", 0.34, 4.0, 1.35, "public", True, "south"),
                        RoomProgramSlot("emergency_bay", "clinic", 0.34, 4.0, 1.35, "clinical", True, "south"),
                        RoomProgramSlot("pharmacy_lab", "lab", 0.32, 3.8, 1.20, "logistics", False, "south"),
                        RoomProgramSlot("nurse_station", "office", 0.50, 4.0, 1.25, "clinical", True, "north"),
                        RoomProgramSlot("clinic_exam", "clinic", 0.50, 4.0, 1.20, "clinical", True, "north"),
                    ],
                    required_adjacencies=[
                        ("triage_lobby", "emergency_bay"),
                        ("nurse_station", "clinic_exam"),
                        ("emergency_bay", "pharmacy_lab"),
                    ],
                    restricted_transitions=[
                        ("triage_lobby", "pharmacy_lab"),
                    ],
                )
            )
        elif fl == 1:
            floors.append(
                FloorProgramSpec(
                    floor_index=1,
                    label="2F Outpatient Clinics & Inpatient Care",
                    slots=[
                        RoomProgramSlot("clinic_exam", "clinic", 0.34, 4.0, 1.20, "clinical", True, "south"),
                        RoomProgramSlot("inpatient_ward", "ward", 0.34, 4.2, 1.30, "clinical", True, "south"),
                        RoomProgramSlot("pharmacy_lab", "lab", 0.32, 3.8, 1.15, "logistics", False, "south"),
                        RoomProgramSlot("nurse_station", "office", 0.48, 3.8, 1.25, "clinical", True, "north"),
                        RoomProgramSlot("inpatient_ward", "ward", 0.52, 4.2, 1.30, "clinical", True, "north"),
                    ],
                    required_adjacencies=[
                        ("nurse_station", "inpatient_ward"),
                        ("clinic_exam", "inpatient_ward"),
                    ],
                    restricted_transitions=[],
                )
            )
        else:
            floors.append(
                FloorProgramSpec(
                    floor_index=fl,
                    label=f"{fl + 1}F Inpatient Ward Suite",
                    slots=[
                        RoomProgramSlot("inpatient_ward", "ward", 0.36, 4.2, 1.30, "clinical", True, "south"),
                        RoomProgramSlot("nurse_station", "office", 0.30, 3.8, 1.25, "clinical", True, "south"),
                        RoomProgramSlot("inpatient_ward", "ward", 0.34, 4.2, 1.30, "clinical", True, "south"),
                        RoomProgramSlot("clinic_exam", "clinic", 0.48, 4.0, 1.20, "clinical", True, "north"),
                        RoomProgramSlot("pharmacy_lab", "lab", 0.52, 3.8, 1.15, "logistics", False, "north"),
                    ],
                    required_adjacencies=[
                        ("nurse_station", "inpatient_ward"),
                    ],
                    restricted_transitions=[],
                )
            )
    return floors


def _generic_floor_programs(theme: str, num_floors: int) -> list[FloorProgramSpec]:
    if theme == "hospital_clinic":
        return _hospital_floor_programs(num_floors)

    theme_configs: dict[str, dict[str, Any]] = {
        "office_lab": {
            "labels": ["1F Reception & R&D Lab", "2F Open Engineering & Meeting", "3F Executive & Wet Lab"],
            "floors": [
                [
                    ("lobby", "lobby", 0.32, 3.8, 1.35, "public", "south"),
                    ("open_office", "office", 0.36, 4.0, 1.25, "work", "south"),
                    ("wet_lab", "lab", 0.32, 3.8, 1.20, "work", "south"),
                    ("meeting_room", "conference", 0.50, 3.8, 1.20, "public", "north"),
                    ("break_lounge", "lounge", 0.50, 3.8, 1.20, "public", "north"),
                ],
                [
                    ("open_office", "office", 0.36, 4.0, 1.25, "work", "south"),
                    ("meeting_room", "conference", 0.32, 3.8, 1.20, "work", "south"),
                    ("exec_office", "office", 0.32, 3.8, 1.15, "private", "south"),
                    ("wet_lab", "lab", 0.52, 3.8, 1.20, "work", "north"),
                    ("break_lounge", "lounge", 0.48, 3.8, 1.20, "public", "north"),
                ],
            ],
            "adj": [
                [("lobby", "open_office"), ("open_office", "wet_lab"), ("meeting_room", "break_lounge")],
                [("open_office", "meeting_room"), ("wet_lab", "break_lounge")],
            ],
            "restricted": [[("lobby", "wet_lab")], []],
        },
        "dorm_apartment": {
            "labels": ["1F Dorm Lobby & Common Study", "2F Student Suites", "3F Upper Residence Wing"],
            "floors": [
                [
                    ("dorm_lobby", "lobby", 0.32, 3.4, 1.30, "public", "south"),
                    ("dorm_quad", "dormitory", 0.36, 3.6, 1.10, "private", "south"),
                    ("study_lounge", "lounge", 0.32, 3.4, 1.15, "public", "south"),
                    ("washroom", "bathroom", 0.46, 3.2, 1.05, "logistics", "north"),
                    ("apt_living", "living_room", 0.54, 3.6, 1.15, "private", "north"),
                ],
                [
                    ("dorm_quad", "dormitory", 0.36, 3.6, 1.10, "private", "south"),
                    ("dorm_double", "dormitory", 0.32, 3.4, 1.10, "private", "south"),
                    ("apt_living", "living_room", 0.32, 3.5, 1.15, "private", "south"),
                    ("washroom", "bathroom", 0.46, 3.2, 1.05, "logistics", "north"),
                    ("study_lounge", "lounge", 0.54, 3.6, 1.15, "public", "north"),
                ],
            ],
            "adj": [
                [("dorm_lobby", "dorm_quad"), ("washroom", "apt_living")],
                [("dorm_quad", "dorm_double"), ("washroom", "study_lounge")],
            ],
            "restricted": [[("dorm_lobby", "washroom")], []],
        },
        "warehouse_factory": {
            "labels": ["1F Loading & High-Rack Logistics", "2F Assembly & QC Mezzanine"],
            "floors": [
                [
                    ("loading_bay", "warehouse", 0.34, 4.2, 1.50, "logistics", "south"),
                    ("high_rack_storage", "warehouse", 0.36, 4.2, 1.45, "logistics", "south"),
                    ("packing_floor", "warehouse", 0.30, 4.0, 1.35, "work", "south"),
                    ("assembly_line", "workshop", 0.54, 4.2, 1.35, "work", "north"),
                    ("tool_locker", "storage", 0.46, 3.6, 1.20, "logistics", "north"),
                ],
                [
                    ("assembly_line", "workshop", 0.36, 4.2, 1.35, "work", "south"),
                    ("qc_office", "office", 0.30, 3.8, 1.20, "work", "south"),
                    ("high_rack_storage", "warehouse", 0.34, 4.0, 1.40, "logistics", "south"),
                    ("packing_floor", "warehouse", 0.52, 4.0, 1.35, "work", "north"),
                    ("tool_locker", "storage", 0.48, 3.6, 1.20, "logistics", "north"),
                ],
            ],
            "adj": [
                [("loading_bay", "high_rack_storage"), ("high_rack_storage", "packing_floor"), ("assembly_line", "tool_locker")],
                [("assembly_line", "qc_office"), ("packing_floor", "tool_locker")],
            ],
            "restricted": [[], [("qc_office", "loading_bay")]],
        },
        "retail_mall": {
            "labels": ["1F Atrium Concourse & Flagship Retail", "2F Lifestyle & Dining Gallery", "3F Bookstore & Cafe Terrace"],
            "floors": [
                [
                    ("atrium_plaza", "lobby", 0.34, 4.2, 1.50, "public", "south"),
                    ("fashion_boutique", "retail", 0.34, 4.0, 1.35, "public", "south"),
                    ("convenience_mart", "retail", 0.32, 4.0, 1.35, "public", "south"),
                    ("cafe_bistro", "cafe", 0.50, 4.0, 1.35, "public", "north"),
                    ("book_showroom", "retail", 0.50, 4.0, 1.30, "public", "north"),
                ],
                [
                    ("fashion_boutique", "retail", 0.34, 4.0, 1.35, "public", "south"),
                    ("food_court", "cafe", 0.34, 4.2, 1.45, "public", "south"),
                    ("book_showroom", "retail", 0.32, 4.0, 1.30, "public", "south"),
                    ("cafe_bistro", "cafe", 0.50, 4.0, 1.35, "public", "north"),
                    ("convenience_mart", "retail", 0.50, 4.0, 1.35, "public", "north"),
                ],
            ],
            "adj": [
                [("atrium_plaza", "fashion_boutique"), ("fashion_boutique", "convenience_mart"), ("cafe_bistro", "book_showroom")],
                [("fashion_boutique", "food_court"), ("cafe_bistro", "convenience_mart")],
            ],
            "restricted": [[], []],
        },
        "hotel_residence": {
            "labels": ["1F Grand Lobby & All-Day Dining", "2F King Guestrooms & Linen Core", "3F Executive Suites"],
            "floors": [
                [
                    ("hotel_lobby", "lobby", 0.34, 4.0, 1.40, "public", "south"),
                    ("all_day_dining", "cafe", 0.34, 4.0, 1.35, "public", "south"),
                    ("fitness_lounge", "lounge", 0.32, 3.8, 1.25, "public", "south"),
                    ("guest_king", "bedroom", 0.54, 4.0, 1.15, "private", "north"),
                    ("linen_service", "storage", 0.46, 3.4, 1.20, "logistics", "north"),
                ],
                [
                    ("guest_king", "bedroom", 0.34, 4.0, 1.15, "private", "south"),
                    ("exec_suite", "living_room", 0.34, 4.0, 1.20, "private", "south"),
                    ("guest_king", "bedroom", 0.32, 4.0, 1.15, "private", "south"),
                    ("linen_service", "storage", 0.46, 3.4, 1.20, "logistics", "north"),
                    ("guest_king", "bedroom", 0.54, 4.0, 1.15, "private", "north"),
                ],
            ],
            "adj": [
                [("hotel_lobby", "all_day_dining"), ("guest_king", "linen_service")],
                [("guest_king", "exec_suite"), ("linen_service", "guest_king")],
            ],
            "restricted": [[("hotel_lobby", "linen_service")], []],
        },
    }

    cfg = theme_configs.get(theme, theme_configs["office_lab"])
    floors: list[FloorProgramSpec] = []
    for fl in range(num_floors):
        idx = 0 if fl == 0 else 1
        rows = cfg["floors"][idx]
        lbl = cfg["labels"][min(fl, len(cfg["labels"]) - 1)]
        if fl >= len(cfg["labels"]):
            lbl = f"{fl + 1}F {theme}"
        slots = [
            RoomProgramSlot(
                role=r,
                room_type=rt,
                area_ratio=ar,
                min_width_m=mw,
                door_width_m=dw,
                zone=z,
                daylight_preferred=(z != "logistics"),
                wing=wg,
            )
            for (r, rt, ar, mw, dw, z, wg) in rows
        ]
        floors.append(
            FloorProgramSpec(
                floor_index=fl,
                label=lbl,
                slots=slots,
                required_adjacencies=list(cfg["adj"][idx]),
                restricted_transitions=list(cfg["restricted"][idx]),
            )
        )
    return floors


def plan_building_program(
    shell: EmptyShellSpec,
    *,
    theme: str | None = None,
    style_id: str | None = None,
    seed: int = 0,
) -> BuildingProgramPlan:
    """Infer or constrain a multi-floor architectural program from an `EmptyShellSpec`."""
    _ = entity_rng(seed, "program_planner", shell.shell_id)
    scores = score_empty_shell_themes(shell)
    if theme is None:
        chosen_theme = max(scores.items(), key=lambda kv: (kv[1]["score"], kv[0]))[0]
        mode = "reverse_inferred"
    else:
        chosen_theme = theme
        mode = "theme_guided"

    chosen_style = style_id or _DEFAULT_STYLES.get(chosen_theme, "hospital_clean_white")
    floors = _generic_floor_programs(chosen_theme, shell.num_floors)
    notes = [
        f"Mode={mode}, shell_area={shell.floor_area_m2}m2/floor x {shell.num_floors}F, daylight={shell.daylight_perimeter_ratio}",
        f"Selected theme={chosen_theme} (score={scores.get(chosen_theme, {}).get('score', 0.0)})",
    ]
    return BuildingProgramPlan(
        shell_id=shell.shell_id,
        inferred_theme=chosen_theme,
        style_id=chosen_style,
        mode=mode,
        candidate_scores=scores,
        floors=floors,
        design_notes=notes,
    )
