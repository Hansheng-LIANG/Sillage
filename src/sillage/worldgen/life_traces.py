"""Toggleable, provenance-tagged life-traces layer and multi-timepoint evolution (M10).

Provides:
  - `apply_life_traces(spec, level="clean"|"lived_in"|"post_shift", seed=..., density_scale=1.0)`
    Populates grounded tabletop clutter, floor micro-traces, subtle chair-angle variations, and
    time-of-day room lighting across all 36 room roles while strictly enforcing polygon containment,
    door-sweep clearance, support-surface grounding, and zero pairwise overlap.
  - `generate_multi_timepoint_snapshots(spec, seed=...)`
    Exports three coherent temporal snapshots (`T0_morning`, `T1_midday`, `T2_evening`) plus
    object-level diff ledgers (`T0->T1`, `T1->T2`, `T0->T2`) directly supporting EQA temporal memory.
  - `audit_life_traces_geometry(spec)`
    Independent geometric audit verifying 0 floating, 0 clipping, and 0 out-of-bounds items.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from sillage.specs.structure import contains
from sillage.specs.world_spec import PropSpec, RoomSpec, WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.modular.geometry_utils import (
    door_sweep_clearance_ok,
    footprint_inside_polygon,
)
from sillage.worldgen.rng import entity_rng

LifeTraceLevel = Literal["clean", "lived_in", "post_shift"]

_SUPPORT_CATEGORIES = frozenset(
    {
        "desk",
        "table",
        "counter",
        "cabinet",
        "shelf",
        "crash_cart",
        "bedside_table",
        "bench",
        "reception_desk",
        "workbench",
        "dining_table",
        "coffee_table",
        "side_table",
        "ward_table",
        "lab_bench",
        "checkout_counter",
        "bar_counter",
        "dresser",
        "nightstand",
        "display_table",
        "study_desk",
        "exam_table",
    }
)

_CHAIR_CATEGORIES = frozenset({"chair", "office_chair", "stool", "dining_chair", "armchair"})

# (category, tag, size_xyz, material_hint)
_TableItem = tuple[str, str, tuple[float, float, float], str]
_FloorItem = tuple[str, str, tuple[float, float, float], str]

# Domain-aligned tabletop & surface micro-traces across all 6 themes / 36 roles
_ROLE_TABLE_TRACES: dict[str, list[_TableItem]] = {
    # Hospital / Clinic (6)
    "triage_lobby": [
        ("book", "intake_clipboard", (0.24, 0.32, 0.025), "linen"),
        ("bottle", "hand_sanitizer", (0.08, 0.08, 0.18), "frost"),
        ("box", "mask_dispenser", (0.22, 0.12, 0.09), "frost"),
        ("cup", "water_cup", (0.08, 0.08, 0.10), "frost"),
        ("tray", "triage_tray", (0.28, 0.20, 0.03), "steel"),
    ],
    "emergency_bay": [
        ("tray", "instrument_tray", (0.30, 0.22, 0.035), "steel"),
        ("bottle", "saline_bottle", (0.09, 0.09, 0.20), "glass"),
        ("box", "glove_box", (0.24, 0.13, 0.08), "frost"),
        ("book", "er_chart", (0.24, 0.30, 0.025), "linen"),
        ("bottle", "antiseptic_bottle", (0.08, 0.08, 0.16), "glass"),
    ],
    "clinic_exam": [
        ("book", "patient_folder", (0.25, 0.32, 0.03), "linen"),
        ("bottle", "sanitizer_pump", (0.08, 0.08, 0.18), "frost"),
        ("tray", "exam_kit_tray", (0.26, 0.18, 0.04), "steel"),
        ("box", "cotton_swab_box", (0.14, 0.12, 0.10), "frost"),
        ("cup", "clinician_mug", (0.09, 0.09, 0.11), "frost"),
    ],
    "pharmacy_lab": [
        ("bottle", "rx_vial_a", (0.07, 0.07, 0.15), "glass"),
        ("bottle", "rx_vial_b", (0.07, 0.07, 0.17), "glass"),
        ("box", "med_carton", (0.20, 0.14, 0.11), "frost"),
        ("tray", "dispense_tray", (0.28, 0.20, 0.035), "steel"),
        ("book", "pharmacy_log", (0.24, 0.30, 0.03), "linen"),
    ],
    "nurse_station": [
        ("book", "shift_binder", (0.26, 0.32, 0.04), "denim"),
        ("cup", "nurse_coffee", (0.09, 0.09, 0.12), "frost"),
        ("tray", "med_cups_tray", (0.28, 0.20, 0.035), "steel"),
        ("box", "label_printer_box", (0.18, 0.15, 0.12), "frost"),
        ("bottle", "water_bottle", (0.08, 0.08, 0.22), "glass"),
    ],
    "inpatient_ward": [
        ("cup", "patient_cup", (0.08, 0.08, 0.10), "frost"),
        ("box", "tissue_box", (0.22, 0.12, 0.09), "linen"),
        ("bottle", "water_pitcher", (0.11, 0.11, 0.20), "glass"),
        ("book", "bedside_book", (0.18, 0.24, 0.03), "sage"),
        ("tray", "meal_tray", (0.32, 0.22, 0.035), "frost"),
    ],
    # Office / Lab (6)
    "lobby": [
        ("book", "visitor_registry", (0.28, 0.34, 0.03), "walnut"),
        ("box", "brochure_holder", (0.18, 0.12, 0.16), "frost"),
        ("cup", "reception_mug", (0.09, 0.09, 0.11), "frost"),
        ("tray", "badge_tray", (0.24, 0.18, 0.03), "steel"),
    ],
    "open_office": [
        ("laptop", "work_laptop", (0.34, 0.24, 0.03), "steel"),
        ("cup", "coffee_mug", (0.09, 0.09, 0.11), "denim"),
        ("book", "notebook_stack", (0.22, 0.28, 0.04), "linen"),
        ("bottle", "thermos_flask", (0.08, 0.08, 0.22), "steel"),
        ("box", "desk_organizer", (0.18, 0.14, 0.10), "oak"),
    ],
    "meeting_room": [
        ("laptop", "presenter_laptop", (0.34, 0.24, 0.03), "steel"),
        ("book", "agenda_folder", (0.24, 0.30, 0.025), "denim"),
        ("cup", "meeting_cup_a", (0.08, 0.08, 0.10), "frost"),
        ("bottle", "mineral_water", (0.08, 0.08, 0.21), "glass"),
        ("box", "speakerphone_puck", (0.16, 0.16, 0.05), "steel"),
    ],
    "exec_office": [
        ("laptop", "exec_laptop", (0.34, 0.24, 0.03), "steel"),
        ("book", "hardcover_report", (0.24, 0.30, 0.035), "walnut"),
        ("cup", "espresso_cup", (0.08, 0.08, 0.09), "frost"),
        ("tray", "document_inbox", (0.30, 0.24, 0.05), "oak"),
        ("bottle", "glass_carafe", (0.10, 0.10, 0.22), "glass"),
    ],
    "wet_lab": [
        ("bottle", "reagent_flask_a", (0.09, 0.09, 0.19), "glass"),
        ("bottle", "reagent_flask_b", (0.08, 0.08, 0.17), "glass"),
        ("tray", "sample_rack", (0.28, 0.16, 0.06), "steel"),
        ("book", "lab_notebook", (0.22, 0.29, 0.03), "denim"),
        ("box", "pipette_tip_box", (0.16, 0.12, 0.09), "frost"),
    ],
    "break_lounge": [
        ("cup", "latte_mug_a", (0.09, 0.09, 0.11), "frost"),
        ("cup", "latte_mug_b", (0.09, 0.09, 0.11), "sage"),
        ("tray", "snack_tray", (0.30, 0.22, 0.035), "oak"),
        ("box", "napkin_box", (0.16, 0.16, 0.10), "linen"),
        ("bottle", "juice_bottle", (0.08, 0.08, 0.20), "glass"),
    ],
    # Dorm / Apartment (6)
    "dorm_lobby": [
        ("box", "parcel_small", (0.26, 0.20, 0.14), "oak"),
        ("book", "mail_ledger", (0.24, 0.30, 0.03), "linen"),
        ("cup", "warden_tea", (0.09, 0.09, 0.11), "frost"),
        ("tray", "key_drop_tray", (0.22, 0.16, 0.03), "oak"),
    ],
    "dorm_quad": [
        ("laptop", "student_laptop", (0.34, 0.24, 0.03), "steel"),
        ("book", "textbook_stack", (0.22, 0.28, 0.07), "denim"),
        ("cup", "instant_noodle_cup", (0.10, 0.10, 0.12), "frost"),
        ("bottle", "sports_bottle", (0.08, 0.08, 0.22), "sage"),
        ("box", "stationery_caddy", (0.16, 0.12, 0.10), "oak"),
    ],
    "dorm_double": [
        ("laptop", "study_laptop", (0.33, 0.23, 0.03), "steel"),
        ("book", "course_notes", (0.22, 0.29, 0.04), "linen"),
        ("cup", "ceramic_mug", (0.09, 0.09, 0.11), "sage"),
        ("bottle", "water_flask", (0.08, 0.08, 0.21), "steel"),
        ("box", "desk_storage_box", (0.20, 0.15, 0.11), "linen"),
    ],
    "apt_living": [
        ("cup", "tea_cup", (0.09, 0.09, 0.10), "frost"),
        ("book", "magazine_stack", (0.24, 0.30, 0.04), "linen"),
        ("tray", "fruit_tray", (0.30, 0.22, 0.04), "oak"),
        ("box", "tissue_holder", (0.22, 0.12, 0.09), "linen"),
        ("bottle", "soda_bottle", (0.08, 0.08, 0.22), "glass"),
    ],
    "study_lounge": [
        ("laptop", "research_laptop", (0.34, 0.24, 0.03), "steel"),
        ("book", "reference_book_a", (0.20, 0.27, 0.045), "denim"),
        ("book", "reference_book_b", (0.19, 0.26, 0.04), "walnut"),
        ("cup", "study_coffee", (0.09, 0.09, 0.12), "frost"),
        ("bottle", "tumbler", (0.08, 0.08, 0.20), "steel"),
    ],
    "washroom": [
        ("bottle", "soap_dispenser", (0.08, 0.08, 0.18), "frost"),
        ("box", "towel_stack", (0.24, 0.18, 0.10), "linen"),
        ("cup", "rinse_cup", (0.08, 0.08, 0.10), "frost"),
        ("bottle", "detergent_bottle", (0.10, 0.10, 0.22), "denim"),
    ],
    # Warehouse / Factory (6)
    "loading_bay": [
        ("book", "shipping_manifest", (0.25, 0.32, 0.03), "linen"),
        ("box", "packing_tape_box", (0.24, 0.18, 0.14), "oak"),
        ("tray", "barcode_tray", (0.28, 0.20, 0.04), "steel"),
        ("bottle", "work_flask", (0.09, 0.09, 0.23), "steel"),
    ],
    "high_rack_storage": [
        ("box", "parts_bin_a", (0.28, 0.20, 0.15), "denim"),
        ("box", "parts_bin_b", (0.26, 0.19, 0.14), "oak"),
        ("book", "inventory_sheet", (0.24, 0.30, 0.025), "linen"),
        ("tray", "hardware_tray", (0.30, 0.22, 0.05), "steel"),
    ],
    "packing_floor": [
        ("box", "sealed_parcel_a", (0.30, 0.22, 0.16), "oak"),
        ("box", "sealed_parcel_b", (0.24, 0.18, 0.13), "oak"),
        ("tray", "label_roll_tray", (0.26, 0.18, 0.05), "steel"),
        ("book", "packing_slip", (0.22, 0.28, 0.02), "linen"),
        ("cup", "shop_mug", (0.09, 0.09, 0.11), "steel"),
    ],
    "assembly_line": [
        ("tray", "fastener_tray", (0.30, 0.22, 0.045), "steel"),
        ("box", "component_kit", (0.26, 0.18, 0.12), "denim"),
        ("bottle", "lubricant_bottle", (0.08, 0.08, 0.20), "steel"),
        ("book", "sop_manual", (0.24, 0.30, 0.03), "linen"),
    ],
    "qc_office": [
        ("laptop", "qc_laptop", (0.34, 0.24, 0.03), "steel"),
        ("book", "inspection_log", (0.24, 0.30, 0.035), "denim"),
        ("tray", "caliper_tray", (0.28, 0.18, 0.04), "steel"),
        ("cup", "inspector_mug", (0.09, 0.09, 0.11), "frost"),
    ],
    "tool_locker": [
        ("box", "toolbox_small", (0.32, 0.18, 0.14), "steel"),
        ("tray", "wrench_tray", (0.30, 0.20, 0.04), "steel"),
        ("bottle", "cleaner_spray", (0.09, 0.09, 0.22), "frost"),
        ("book", "tool_checkout_log", (0.22, 0.28, 0.03), "linen"),
    ],
    # Retail / Mall (6)
    "atrium_plaza": [
        ("box", "promo_stand_box", (0.22, 0.16, 0.14), "frost"),
        ("book", "mall_directory_brochure", (0.22, 0.28, 0.03), "linen"),
        ("cup", "takeaway_coffee", (0.09, 0.09, 0.13), "frost"),
        ("tray", "info_tray", (0.26, 0.18, 0.03), "steel"),
    ],
    "fashion_boutique": [
        ("box", "folded_apparel_box", (0.30, 0.24, 0.10), "linen"),
        ("box", "shoe_box", (0.32, 0.20, 0.12), "frost"),
        ("tray", "accessory_tray", (0.26, 0.18, 0.035), "walnut"),
        ("book", "lookbook", (0.24, 0.30, 0.03), "linen"),
    ],
    "convenience_mart": [
        ("bottle", "drink_bottle_a", (0.08, 0.08, 0.21), "glass"),
        ("bottle", "drink_bottle_b", (0.08, 0.08, 0.21), "sage"),
        ("box", "snack_pack_a", (0.20, 0.14, 0.12), "oak"),
        ("box", "snack_pack_b", (0.18, 0.14, 0.11), "denim"),
        ("tray", "checkout_tray", (0.26, 0.18, 0.03), "steel"),
    ],
    "cafe_bistro": [
        ("cup", "cappuccino_a", (0.09, 0.09, 0.10), "frost"),
        ("cup", "iced_latte_b", (0.08, 0.08, 0.14), "glass"),
        ("tray", "pastry_tray", (0.30, 0.22, 0.04), "oak"),
        ("box", "sugar_caddy", (0.14, 0.12, 0.09), "walnut"),
        ("book", "cafe_menu", (0.20, 0.28, 0.02), "linen"),
    ],
    "food_court": [
        ("tray", "lunch_tray_a", (0.34, 0.24, 0.035), "frost"),
        ("cup", "soda_cup_a", (0.09, 0.09, 0.14), "frost"),
        ("box", "napkin_dispenser", (0.16, 0.14, 0.11), "steel"),
        ("bottle", "water_bottle_fc", (0.08, 0.08, 0.20), "glass"),
    ],
    "book_showroom": [
        ("book", "display_novel_a", (0.18, 0.25, 0.04), "denim"),
        ("book", "display_artbook_b", (0.26, 0.32, 0.045), "walnut"),
        ("book", "paperback_stack", (0.16, 0.22, 0.08), "sage"),
        ("cup", "reader_cup", (0.09, 0.09, 0.11), "frost"),
        ("box", "bookmark_box", (0.16, 0.12, 0.08), "oak"),
    ],
    # Hotel / Residence (6)
    "hotel_lobby": [
        ("book", "concierge_folio", (0.26, 0.32, 0.03), "walnut"),
        ("tray", "welcome_refreshment", (0.30, 0.22, 0.04), "steel"),
        ("cup", "welcome_tea", (0.09, 0.09, 0.10), "frost"),
        ("box", "keycard_holder", (0.18, 0.12, 0.08), "walnut"),
    ],
    "guest_king": [
        ("tray", "room_service_tray", (0.32, 0.24, 0.04), "walnut"),
        ("cup", "hotel_tea_cup", (0.09, 0.09, 0.10), "frost"),
        ("bottle", "complimentary_water", (0.08, 0.08, 0.21), "glass"),
        ("book", "guest_guide", (0.22, 0.28, 0.025), "linen"),
        ("box", "amenity_kit", (0.20, 0.14, 0.08), "linen"),
    ],
    "exec_suite": [
        ("laptop", "traveler_laptop", (0.34, 0.24, 0.03), "steel"),
        ("bottle", "sparkling_water", (0.09, 0.09, 0.23), "glass"),
        ("cup", "suite_mug", (0.09, 0.09, 0.10), "frost"),
        ("tray", "welcome_fruit_tray", (0.32, 0.22, 0.04), "walnut"),
        ("book", "briefing_folder", (0.24, 0.30, 0.03), "walnut"),
    ],
    "all_day_dining": [
        ("tray", "breakfast_tray", (0.34, 0.24, 0.035), "oak"),
        ("cup", "coffee_cup_dining", (0.09, 0.09, 0.10), "frost"),
        ("bottle", "table_carafe", (0.10, 0.10, 0.22), "glass"),
        ("box", "condiment_caddy", (0.16, 0.14, 0.10), "walnut"),
    ],
    "linen_service": [
        ("box", "folded_linen_pack_a", (0.32, 0.24, 0.14), "linen"),
        ("box", "towel_bundle_b", (0.28, 0.22, 0.12), "linen"),
        ("bottle", "fabric_spray", (0.09, 0.09, 0.21), "frost"),
        ("book", "housekeeping_sheet", (0.22, 0.29, 0.025), "linen"),
    ],
    "fitness_lounge": [
        ("bottle", "gym_bottle_a", (0.08, 0.08, 0.22), "sage"),
        ("bottle", "gym_bottle_b", (0.08, 0.08, 0.22), "denim"),
        ("box", "gym_towel_pack", (0.26, 0.18, 0.11), "linen"),
        ("cup", "protein_shaker", (0.09, 0.09, 0.18), "steel"),
    ],
}

_DEFAULT_TABLE_TRACES: list[_TableItem] = [
    ("book", "folder_stack", (0.24, 0.30, 0.035), "linen"),
    ("cup", "mug", (0.09, 0.09, 0.11), "frost"),
    ("bottle", "water_bottle", (0.08, 0.08, 0.20), "glass"),
    ("box", "storage_caddy", (0.20, 0.14, 0.10), "oak"),
]

_THEME_FLOOR_TRACES: dict[str, list[_FloorItem]] = {
    "hospital_clinic": [
        ("cardboard_box", "medical_supply_case", (0.42, 0.32, 0.30), "frost"),
        ("trash_can", "bio_waste_bin", (0.32, 0.32, 0.44), "steel"),
    ],
    "office_lab": [
        ("cardboard_box", "archive_file_box", (0.40, 0.32, 0.28), "oak"),
        ("trash_can", "recycle_bin", (0.32, 0.28, 0.42), "denim"),
    ],
    "dorm_apartment": [
        ("cardboard_box", "delivery_parcel", (0.38, 0.30, 0.28), "oak"),
        ("cardboard_box", "laundry_basket", (0.40, 0.34, 0.40), "linen"),
    ],
    "warehouse_factory": [
        ("cardboard_box", "freight_carton", (0.48, 0.38, 0.34), "oak"),
        ("cardboard_box", "parts_tote", (0.44, 0.34, 0.28), "denim"),
    ],
    "retail_mall": [
        ("cardboard_box", "restock_carton", (0.42, 0.32, 0.30), "oak"),
        ("trash_can", "mall_waste_bin", (0.34, 0.34, 0.46), "steel"),
    ],
    "hotel_residence": [
        ("cardboard_box", "guest_suitcase", (0.46, 0.28, 0.52), "walnut"),
        ("cardboard_box", "linen_hamper", (0.38, 0.32, 0.44), "linen"),
    ],
}


def _prop_size(prop: PropSpec) -> tuple[float, float, float]:
    sz = prop.attributes.get("size_xyz")
    if sz and len(sz) == 3:
        return (float(sz[0]), float(sz[1]), float(sz[2]))
    return (0.6, 0.5, 0.75)


def _support_top_z(prop: PropSpec) -> float | None:
    if not prop.pose_xyz_yaw:
        return None
    if "support_top_z" in prop.attributes:
        return float(prop.attributes["support_top_z"])
    _, _, h = _prop_size(prop)
    return float(prop.pose_xyz_yaw[2]) + h


def _is_support_prop(prop: PropSpec) -> bool:
    if prop.parent_prop_id or prop.attributes.get("supported_by"):
        return False
    if not prop.pose_xyz_yaw:
        return False
    if prop.attributes.get("is_receptacle") or prop.attributes.get("support_top_z") is not None:
        return True
    if prop.category in _SUPPORT_CATEGORIES:
        return True
    low = prop.category.lower()
    return any(tok in low for tok in ("desk", "table", "counter", "cabinet", "bench", "cart", "shelf"))


def _rotated_half_extents(sx: float, sy: float, yaw: float) -> tuple[float, float]:
    ca, sa = abs(math.cos(yaw)), abs(math.sin(yaw))
    return (0.5 * (sx * ca + sy * sa), 0.5 * (sx * sa + sy * ca))


def _find_surface_slots(
    parent: PropSpec,
    existing_children: list[PropSpec],
    items_to_place: list[_TableItem],
    rng,
) -> list[tuple[_TableItem, list[float], float]]:
    """Find strictly non-overlapping, footprint-contained 2D slots on top of `parent`."""
    assert parent.pose_xyz_yaw is not None
    px, py, _pz, pyaw = [float(v) for v in parent.pose_xyz_yaw]
    top_z = _support_top_z(parent)
    if top_z is None or top_z < 0.25 or top_z > 1.85:
        return []
    psx, psy, _ = _prop_size(parent)
    # Use conservative usable surface area (88% of footprint) in parent's local frame
    usable_hx = max(0.0, 0.44 * psx)
    usable_hy = max(0.0, 0.44 * psy)
    if usable_hx < 0.14 or usable_hy < 0.14:
        return []

    c_inv, s_inv = math.cos(-pyaw), math.sin(-pyaw)
    c_fwd, s_fwd = math.cos(pyaw), math.sin(pyaw)

    # Track occupied boxes in world-frame rotated AABB as well as parent-local frame
    occupied_world: list[tuple[float, float, float, float]] = []
    for ch in existing_children:
        if not ch.pose_xyz_yaw:
            continue
        csx, csy, _ = _prop_size(ch)
        chx, chy = _rotated_half_extents(csx, csy, float(ch.pose_xyz_yaw[3]))
        occupied_world.append((float(ch.pose_xyz_yaw[0]), float(ch.pose_xyz_yaw[1]), chx, chy))

    placed: list[tuple[_TableItem, list[float], float]] = []
    pad = 0.035
    for item in items_to_place:
        _cat, _tag, (isx, isy, _isz), _mat = item
        iyaw = round(pyaw + rng.uniform(-0.18, 0.18), 4)
        ihx_loc, ihy_loc = _rotated_half_extents(isx, isy, iyaw - pyaw)
        ihx_w, ihy_w = _rotated_half_extents(isx, isy, iyaw)
        max_lx = usable_hx - ihx_loc - 0.02
        max_ly = usable_hy - ihy_loc - 0.02
        if max_lx < -0.01 or max_ly < -0.01:
            continue
        max_lx = max(0.0, max_lx)
        max_ly = max(0.0, max_ly)

        # Deterministic candidate grid + small jitter in parent local coordinates
        candidates: list[tuple[float, float]] = []
        for gx in (-0.82, -0.50, -0.20, 0.0, 0.20, 0.50, 0.82):
            for gy in (-0.75, -0.35, 0.0, 0.35, 0.75):
                candidates.append((gx * max_lx, gy * max_ly))
        rng.shuffle(candidates)

        found = None
        for lx, ly in candidates:
            jx = max(-max_lx, min(max_lx, lx + rng.uniform(-0.04, 0.04)))
            jy = max(-max_ly, min(max_ly, ly + rng.uniform(-0.04, 0.04)))
            wx_c = round(px + jx * c_fwd - jy * s_fwd, 4)
            wy_c = round(py + jx * s_fwd + jy * c_fwd, 4)
            if all(
                abs(wx_c - ox) >= (ihx_w + ohx + pad) or abs(wy_c - oy) >= (ihy_w + ohy + pad)
                for ox, oy, ohx, ohy in occupied_world
            ):
                found = (wx_c, wy_c)
                break
        if found is None:
            continue
        wx, wy = found
        occupied_world.append((wx, wy, ihx_w, ihy_w))
        wz = round(top_z + 0.001, 4)
        placed.append((item, [wx, wy, wz], iyaw))
    return placed


def _find_floor_trace_pose(
    room: RoomSpec,
    openings: list[Any],
    existing_floor_boxes: list[tuple[float, float, float, float]],
    size_xyz: tuple[float, float, float],
    rng,
) -> tuple[list[float], float] | None:
    poly = outline(room)
    (x0, y0), (x1, y1) = room.bounds_xy
    sx, sy, _sz = size_xyz
    hx, hy = 0.5 * sx, 0.5 * sy
    pad = 0.14
    # Candidate wall-hugging perimeter spots inside the room (keeps center walkway clear)
    pts: list[tuple[float, float]] = []
    margin_x = max(0.32, hx + 0.22)
    margin_y = max(0.32, hy + 0.22)
    if (x1 - x0) <= 2 * margin_x + 0.2 or (y1 - y0) <= 2 * margin_y + 0.2:
        return None
    for fx in (0.12, 0.28, 0.45, 0.62, 0.78, 0.88):
        for fy in (0.14, 0.86):
            pts.append((x0 + margin_x + fx * (x1 - x0 - 2 * margin_x), y0 + margin_y + fy * (y1 - y0 - 2 * margin_y)))
    for fy in (0.30, 0.50, 0.70):
        for fx in (0.10, 0.90):
            pts.append((x0 + margin_x + fx * (x1 - x0 - 2 * margin_x), y0 + margin_y + fy * (y1 - y0 - 2 * margin_y)))
    rng.shuffle(pts)

    for cx, cy in pts:
        yaw = round(rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2]) + rng.uniform(-0.12, 0.12), 4)
        ehx, ehy = _rotated_half_extents(sx, sy, yaw)
        if not footprint_inside_polygon(poly, cx, cy, 2 * ehx, 2 * ehy, 0.0, wall_margin_m=0.18):
            continue
        if not door_sweep_clearance_ok(openings, room.room_id, cx, cy, 2 * ehx, 2 * ehy, 0.0, extra_margin_m=0.25):
            continue
        if any(
            abs(cx - ox) < (ehx + ohx + pad) and abs(cy - oy) < (ehy + ohy + pad)
            for ox, oy, ohx, ohy in existing_floor_boxes
        ):
            continue
        existing_floor_boxes.append((cx, cy, ehx, ehy))
        return ([round(cx, 4), round(cy, 4), round(float(room.elevation_z) + 0.002, 4)], yaw)
    return None


def apply_life_traces(
    spec: WorldSpec,
    *,
    level: LifeTraceLevel = "lived_in",
    seed: int = 10001,
    density_scale: float = 1.0,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Apply (or strip for `clean`) a provenance-tagged life-traces layer onto `spec`.

    Guarantees 0 floating, 0 clipping, and 0 out-of-bounds items across all 36 room roles.
    """
    out = spec.model_copy(deep=True)
    # Always strip previous life_traces items and restore saved baseline chair yaws & room light factors
    # so repeated calls are strictly idempotent and `clean` restores the exact original state.
    out.props = [p for p in out.props if p.attributes.get("provenance") != "life_traces"]
    for p in out.props:
        if "_life_traces_base_yaw" in p.attributes and p.pose_xyz_yaw is not None:
            bx, by, bz, _ = [float(v) for v in p.pose_xyz_yaw]
            base_yaw = float(p.attributes["_life_traces_base_yaw"])
            p.pose_xyz_yaw = (bx, by, bz, base_yaw)
            p.attributes.pop("life_trace_rotated_rad", None)
            if level == "clean":
                p.attributes.pop("_life_traces_base_yaw", None)
    for rm in out.structure.rooms:
        if "_life_traces_base_light_factor" in rm.attributes:
            base_lf = rm.attributes["_life_traces_base_light_factor"]
            if base_lf == "__unset__":
                rm.attributes.pop("l2_light_factor", None)
            else:
                rm.attributes["l2_light_factor"] = float(base_lf)
            if level == "clean":
                rm.attributes.pop("_life_traces_base_light_factor", None)
    out.meta.tags = [t for t in out.meta.tags if not t.startswith("life_traces:")]
    out.meta.tags.append(f"life_traces:{level}")

    base_prop_count = len(out.props)
    if level == "clean":
        for rm in out.structure.rooms:
            rm.attributes.pop("life_traces_state", None)
        return out, {
            "level": "clean",
            "base_props": base_prop_count,
            "added_tabletop": 0,
            "added_floor": 0,
            "angled_chairs": 0,
            "dimmed_rooms": 0,
            "total_props": len(out.props),
            "density_ratio": 1.0,
        }

    scale = max(0.4, min(2.0, float(density_scale)))
    theme = str(out.meta.theme or "office_lab")
    floor_catalog = _THEME_FLOOR_TRACES.get(theme, _THEME_FLOOR_TRACES["office_lab"])
    existing_ids = {p.prop_id for p in out.props}

    props_by_room: dict[str, list[PropSpec]] = {}
    children_by_parent: dict[str, list[PropSpec]] = {}
    for p in out.props:
        props_by_room.setdefault(p.room_id, []).append(p)
        par = p.parent_prop_id or p.attributes.get("supported_by")
        if par:
            children_by_parent.setdefault(str(par), []).append(p)

    added_tabletop = 0
    added_floor = 0
    angled_chairs = 0
    dimmed_rooms = 0
    new_props: list[PropSpec] = []

    for room in out.structure.rooms:
        if room.room_type in ("corridor", "stairwell"):
            continue
        role = str(room.attributes.get("role") or room.room_type)
        rng = entity_rng(seed, "life_traces", room.room_id)
        room_props = props_by_room.get(room.room_id, [])

        # Existing floor-standing prop boxes in this room for collision avoidance
        floor_boxes: list[tuple[float, float, float, float]] = []
        for p in room_props:
            if p.parent_prop_id or p.attributes.get("supported_by") or not p.pose_xyz_yaw:
                continue
            sx, sy, _ = _prop_size(p)
            ehx, ehy = _rotated_half_extents(sx, sy, float(p.pose_xyz_yaw[3]))
            floor_boxes.append((float(p.pose_xyz_yaw[0]), float(p.pose_xyz_yaw[1]), ehx, ehy))

        # 1. Grounded tabletop/surface clutter on every receptacle in the room
        role_items = list(_ROLE_TABLE_TRACES.get(role, _DEFAULT_TABLE_TRACES))
        supports = [p for p in room_props if _is_support_prop(p)]
        target_per_support = max(3, int(round((5.5 if level == "lived_in" else 3.8) * scale)))
        for sup in supports:
            rng.shuffle(role_items)
            # Repeat catalog with distinct tags if a large surface can hold more items
            picks: list[_TableItem] = []
            for k in range(target_per_support):
                cat, tag, sz, mat = role_items[k % len(role_items)]
                picks.append((cat, f"{tag}_{k}", sz, mat))
            existing_ch = list(children_by_parent.get(sup.prop_id, []))
            slots = _find_surface_slots(sup, existing_ch, picks, rng)
            for (cat, tag, sz, mat), xyz, iyaw in slots:
                pid_base = f"lt_{room.room_id}_{tag}"
                pid = pid_base
                idx_s = 1
                while pid in existing_ids:
                    pid = f"{pid_base}_{idx_s}"
                    idx_s += 1
                existing_ids.add(pid)
                np = PropSpec(
                    prop_id=pid,
                    category=cat,
                    room_id=room.room_id,
                    pose_xyz_yaw=(xyz[0], xyz[1], xyz[2], iyaw),
                    parent_prop_id=sup.prop_id,
                    physics_mode="dynamic_pushable",
                    attributes={
                        "size_xyz": list(sz),
                        "material_hint": mat,
                        "supported_by": sup.prop_id,
                        "provenance": "life_traces",
                        "trace_level": level,
                        "trace_kind": "tabletop_clutter",
                        "room_role": role,
                    },
                )
                new_props.append(np)
                children_by_parent.setdefault(sup.prop_id, []).append(np)
                added_tabletop += 1

        # 2. Grounded floor micro-traces (boxes, totes, bins, suitcases) strictly clearing doorways
        n_floor = max(2, int(round((3.2 if level == "lived_in" else 2.2) * scale)))
        for fi in range(n_floor):
            f_cat, f_tag, f_sz, f_mat = floor_catalog[fi % len(floor_catalog)]
            res_pose = _find_floor_trace_pose(room, out.structure.openings, floor_boxes, f_sz, rng)
            if res_pose is None:
                continue
            fxyz, fyaw = res_pose
            pid_base = f"lt_{room.room_id}_{f_tag}_{fi}"
            pid = pid_base
            idx_f = 1
            while pid in existing_ids:
                pid = f"{pid_base}_{idx_f}"
                idx_f += 1
            existing_ids.add(pid)
            new_props.append(
                PropSpec(
                    prop_id=pid,
                    category=f_cat,
                    room_id=room.room_id,
                    pose_xyz_yaw=(fxyz[0], fxyz[1], fxyz[2], fyaw),
                    physics_mode="dynamic_pushable",
                    attributes={
                        "size_xyz": list(f_sz),
                        "material_hint": f_mat,
                        "provenance": "life_traces",
                        "trace_level": level,
                        "trace_kind": "floor_clutter",
                        "room_role": role,
                    },
                )
            )
            added_floor += 1

        # 3. Subtle natural chair angle variations (checked against polygon, door sweeps & neighbor AABBs)
        poly = outline(room)
        for p in room_props:
            if p.category not in _CHAIR_CATEGORIES or not p.pose_xyz_yaw or p.parent_prop_id:
                continue
            cx, cy, cz, cyaw = [float(v) for v in p.pose_xyz_yaw]
            sx, sy, _ = _prop_size(p)
            delta = rng.uniform(0.16, 0.36) * rng.choice([-1.0, 1.0])
            new_yaw = round(cyaw + delta, 4)
            nhx, nhy = _rotated_half_extents(sx, sy, new_yaw)
            hits_neighbor = False
            for other in room_props:
                if other.prop_id == p.prop_id or other.parent_prop_id or other.attributes.get("supported_by") or not other.pose_xyz_yaw:
                    continue
                ox, oy = float(other.pose_xyz_yaw[0]), float(other.pose_xyz_yaw[1])
                osx, osy, _ = _prop_size(other)
                ohx, ohy = _rotated_half_extents(osx, osy, float(other.pose_xyz_yaw[3]))
                if abs(cx - ox) < (nhx + ohx + 0.04) and abs(cy - oy) < (nhy + ohy + 0.04):
                    hits_neighbor = True
                    break
            if (
                not hits_neighbor
                and footprint_inside_polygon(poly, cx, cy, sx, sy, new_yaw, wall_margin_m=0.06)
                and door_sweep_clearance_ok(
                    out.structure.openings, room.room_id, cx, cy, sx, sy, new_yaw, extra_margin_m=0.10
                )
            ):
                p.attributes.setdefault("_life_traces_base_yaw", cyaw)
                p.pose_xyz_yaw = (cx, cy, cz, new_yaw)
                p.attributes["life_trace_rotated_rad"] = round(delta, 4)
                angled_chairs += 1

        # 4. Post-shift evening dimming for secondary work/exam/study rooms
        if level == "post_shift" and rng.random() < 0.45:
            room.attributes.setdefault(
                "_life_traces_base_light_factor",
                room.attributes["l2_light_factor"] if "l2_light_factor" in room.attributes else "__unset__",
            )
            room.attributes["l2_light_factor"] = round(rng.uniform(0.24, 0.42), 2)
            dimmed_rooms += 1
        elif level == "lived_in":
            room.attributes.setdefault(
                "_life_traces_base_light_factor",
                room.attributes["l2_light_factor"] if "l2_light_factor" in room.attributes else "__unset__",
            )
            room.attributes["l2_light_factor"] = 1.0
        room.attributes["life_traces_state"] = level

    out.props.extend(new_props)
    ratio = round(len(out.props) / max(base_prop_count, 1), 3)
    return out, {
        "level": level,
        "base_props": base_prop_count,
        "added_tabletop": added_tabletop,
        "added_floor": added_floor,
        "angled_chairs": angled_chairs,
        "dimmed_rooms": dimmed_rooms,
        "total_props": len(out.props),
        "density_ratio": ratio,
    }


def audit_life_traces_geometry(spec: WorldSpec) -> dict[str, Any]:
    """Verify 0 floating, 0 clipping, and 0 out-of-bounds across all life-trace props."""
    rooms_by_id = {r.room_id: r for r in spec.structure.rooms}
    props_by_id = {p.prop_id: p for p in spec.props}
    floating: list[dict[str, Any]] = []
    oob: list[dict[str, Any]] = []
    clipping: list[dict[str, Any]] = []

    lt_props = [p for p in spec.props if p.attributes.get("provenance") == "life_traces"]

    # Check grounding & room containment
    for p in lt_props:
        if not p.pose_xyz_yaw:
            continue
        x, y, z, yaw = [float(v) for v in p.pose_xyz_yaw]
        rm = rooms_by_id.get(p.room_id)
        if rm is None:
            oob.append({"prop_id": p.prop_id, "reason": "unknown_room"})
            continue
        if not contains(outline(rm), x, y):
            oob.append({"prop_id": p.prop_id, "room_id": p.room_id, "xyz": [x, y, z]})
        par_id = p.parent_prop_id or p.attributes.get("supported_by")
        if par_id:
            par = props_by_id.get(str(par_id))
            top_z = _support_top_z(par) if par is not None else None
            if par is None or top_z is None or abs(z - top_z) > 0.025:
                floating.append({"prop_id": p.prop_id, "z": z, "expected_z": top_z, "parent": par_id})
        else:
            if abs(z - float(rm.elevation_z)) > 0.025:
                floating.append({"prop_id": p.prop_id, "z": z, "expected_z": rm.elevation_z})

    # Check pairwise clipping among life_trace items on the same parent or same floor
    by_parent: dict[str, list[PropSpec]] = {}
    by_room_floor: dict[str, list[PropSpec]] = {}
    for p in spec.props:
        if not p.pose_xyz_yaw:
            continue
        par = p.parent_prop_id or p.attributes.get("supported_by")
        if par:
            by_parent.setdefault(str(par), []).append(p)
        else:
            by_room_floor.setdefault(p.room_id, []).append(p)

    def _check_group(group: list[PropSpec], tol: float = 0.005) -> None:
        n = len(group)
        for i in range(n):
            a = group[i]
            if a.attributes.get("provenance") != "life_traces":
                continue
            ax, ay, _az, ayaw = [float(v) for v in a.pose_xyz_yaw]
            asx, asy, _ = _prop_size(a)
            ahx, ahy = _rotated_half_extents(asx, asy, ayaw)
            for j in range(n):
                if i == j:
                    continue
                b = group[j]
                if j < i and b.attributes.get("provenance") == "life_traces":
                    continue
                bx, by, _bz, byaw = [float(v) for v in b.pose_xyz_yaw]
                bsx, bsy, _ = _prop_size(b)
                bhx, bhy = _rotated_half_extents(bsx, bsy, byaw)
                if abs(ax - bx) < (ahx + bhx - tol) and abs(ay - by) < (ahy + bhy - tol):
                    clipping.append({"a": a.prop_id, "b": b.prop_id})

    for grp in by_parent.values():
        _check_group(grp)
    for grp in by_room_floor.values():
        _check_group(grp)

    return {
        "checked": len(lt_props),
        "floating_count": len(floating),
        "oob_count": len(oob),
        "clipping_count": len(clipping),
        "passed": len(floating) == 0 and len(oob) == 0 and len(clipping) == 0,
        "floating": floating[:10],
        "oob": oob[:10],
        "clipping": clipping[:10],
    }


def _diff_two_specs(before: WorldSpec, after: WorldSpec, label: str) -> dict[str, Any]:
    b_props = {p.prop_id: p for p in before.props}
    a_props = {p.prop_id: p for p in after.props}
    added = sorted(set(a_props) - set(b_props))
    removed = sorted(set(b_props) - set(a_props))
    moved: list[dict[str, Any]] = []
    rotated: list[dict[str, Any]] = []
    for pid in sorted(set(b_props) & set(a_props)):
        bp, ap = b_props[pid], a_props[pid]
        if not bp.pose_xyz_yaw or not ap.pose_xyz_yaw:
            continue
        disp = math.dist(bp.pose_xyz_yaw[:3], ap.pose_xyz_yaw[:3])
        dyaw = abs(((ap.pose_xyz_yaw[3] - bp.pose_xyz_yaw[3] + math.pi) % (2 * math.pi)) - math.pi)
        if disp > 0.01:
            moved.append({"prop_id": pid, "displacement_m": round(disp, 4), "from": list(bp.pose_xyz_yaw[:3]), "to": list(ap.pose_xyz_yaw[:3])})
        elif dyaw > 0.05:
            rotated.append({"prop_id": pid, "delta_yaw_deg": round(math.degrees(dyaw), 2)})

    b_lit = {r.room_id: float(r.attributes.get("l2_light_factor", 1.0)) for r in before.structure.rooms}
    a_lit = {r.room_id: float(r.attributes.get("l2_light_factor", 1.0)) for r in after.structure.rooms}
    light_changes = [
        {"room_id": rid, "before": b_lit.get(rid, 1.0), "after": a_lit.get(rid, 1.0)}
        for rid in sorted(a_lit)
        if abs(a_lit.get(rid, 1.0) - b_lit.get(rid, 1.0)) > 0.02
    ]
    return {
        "transition": label,
        "added_count": len(added),
        "removed_count": len(removed),
        "moved_count": len(moved),
        "rotated_count": len(rotated),
        "light_changes_count": len(light_changes),
        "added_ids": added,
        "removed_ids": removed,
        "moved": moved,
        "rotated": rotated,
        "light_changes": light_changes,
    }


def generate_multi_timepoint_snapshots(
    base_spec: WorldSpec,
    *,
    seed: int = 10001,
    density_scale: float = 1.0,
) -> dict[str, Any]:
    """Generate `T0_morning -> T1_midday -> T2_evening` coherent snapshots + object-level diff ledgers."""
    t0_spec, t0_rep = apply_life_traces(base_spec, level="clean", seed=seed)
    t0_spec.meta.world_id = f"{base_spec.meta.world_id}_T0_morning"

    t1_spec, t1_rep = apply_life_traces(t0_spec, level="lived_in", seed=seed, density_scale=density_scale)
    t1_spec.meta.world_id = f"{base_spec.meta.world_id}_T1_midday"

    # Build T2_evening directly as an evolution of T1_midday (partial tidying + evening additions + dimming)
    t2_spec = t1_spec.model_copy(deep=True)
    t2_spec.meta.world_id = f"{base_spec.meta.world_id}_T2_evening"
    t2_spec.meta.tags = [t for t in t2_spec.meta.tags if not t.startswith("life_traces:")] + ["life_traces:post_shift"]
    rng = entity_rng(seed, "multi_timepoint", "t2_evening")

    kept_props: list[PropSpec] = []
    removed_from_t1 = 0
    for p in t2_spec.props:
        if p.attributes.get("provenance") == "life_traces" and rng.random() < 0.35:
            removed_from_t1 += 1
            continue
        kept_props.append(p)
    t2_spec.props = kept_props

    # Add a few evening-specific surface traces on freed spots & dim secondary rooms
    dimmed_t2 = 0
    for rm in t2_spec.structure.rooms:
        if rm.room_type in ("corridor", "stairwell"):
            continue
        if rng.random() < 0.45:
            rm.attributes["l2_light_factor"] = round(rng.uniform(0.22, 0.40), 2)
            dimmed_t2 += 1
        rm.attributes["life_traces_state"] = "post_shift"

    t2_extra_spec, t2_extra_rep = apply_life_traces(base_spec, level="post_shift", seed=seed + 777, density_scale=0.55)
    # Merge non-overlapping evening additions onto T2
    t2_existing_ids = {p.prop_id for p in t2_spec.props}
    t2_by_parent: dict[str, list[PropSpec]] = {}
    for p in t2_spec.props:
        par = p.parent_prop_id or p.attributes.get("supported_by")
        if par:
            t2_by_parent.setdefault(str(par), []).append(p)
    added_evening = 0
    for ep in t2_extra_spec.props:
        if ep.attributes.get("provenance") != "life_traces" or not ep.parent_prop_id or not ep.pose_xyz_yaw:
            continue
        siblings = t2_by_parent.get(ep.parent_prop_id, [])
        ex, ey, _ez, eyaw = [float(v) for v in ep.pose_xyz_yaw]
        esx, esy, _ = _prop_size(ep)
        ehx, ehy = _rotated_half_extents(esx, esy, eyaw)
        overlaps = False
        for s in siblings:
            if not s.pose_xyz_yaw:
                continue
            sx, sy, _sz, syaw = [float(v) for v in s.pose_xyz_yaw]
            ssx, ssy, _ = _prop_size(s)
            shx, shy = _rotated_half_extents(ssx, ssy, syaw)
            if abs(ex - sx) < (ehx + shx + 0.03) and abs(ey - sy) < (ehy + shy + 0.03):
                overlaps = True
                break
        if overlaps:
            continue
        new_id = f"eve_{ep.prop_id}"
        while new_id in t2_existing_ids:
            new_id += "_1"
        t2_existing_ids.add(new_id)
        ep_copy = ep.model_copy(deep=True)
        ep_copy.prop_id = new_id
        ep_copy.attributes["timepoint"] = "T2_evening"
        t2_spec.props.append(ep_copy)
        t2_by_parent.setdefault(ep.parent_prop_id, []).append(ep_copy)
        added_evening += 1

    audits = {
        "T0_morning": audit_life_traces_geometry(t0_spec),
        "T1_midday": audit_life_traces_geometry(t1_spec),
        "T2_evening": audit_life_traces_geometry(t2_spec),
    }
    diffs = {
        "T0_to_T1": _diff_two_specs(t0_spec, t1_spec, "T0_morning->T1_midday"),
        "T1_to_T2": _diff_two_specs(t1_spec, t2_spec, "T1_midday->T2_evening"),
        "T0_to_T2": _diff_two_specs(t0_spec, t2_spec, "T0_morning->T2_evening"),
    }
    return {
        "snapshots": {
            "T0_morning": t0_spec,
            "T1_midday": t1_spec,
            "T2_evening": t2_spec,
        },
        "reports": {
            "T0_morning": t0_rep,
            "T1_midday": t1_rep,
            "T2_evening": {
                "level": "post_shift",
                "removed_from_t1": removed_from_t1,
                "added_evening": added_evening,
                "dimmed_rooms": dimmed_t2,
                "total_props": len(t2_spec.props),
            },
        },
        "audits": audits,
        "diffs": diffs,
    }
