"""Building-wide architectural style palettes ensuring rich visual differentiation across floors & themes.

v0.2 expands material diversity across the full 40-material PolyHaven PBR library
(clinical white plaster, raw concrete walls, red brick, marble lobbies, dark walnut/oak planks,
worn industrial concrete, painted lab floors) and adds time-of-day HDRI lighting presets plus
mixed-use skyscraper styles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


TIME_OF_DAY_LIGHTING: dict[str, dict[str, Any]] = {
    "morning": {
        "hdri_asset": "polyhaven/paul_lobe_haus_2k.exr",
        "sun_azimuth_deg": -72.0,
        "sun_elevation_deg": 28.0,
        "sun_intensity": 2800.0,
        "exposure_ev": 0.0,
    },
    "midday": {
        "hdri_asset": "polyhaven/paul_lobe_haus_2k.exr",
        "sun_azimuth_deg": -45.0,
        "sun_elevation_deg": 56.0,
        "sun_intensity": 3600.0,
        "exposure_ev": 0.0,
    },
    "golden_hour": {
        "hdri_asset": "polyhaven/kloppenheim_02_2k.exr",
        "sun_azimuth_deg": 58.0,
        "sun_elevation_deg": 18.0,
        "sun_intensity": 2200.0,
        "exposure_ev": 0.1,
    },
    "night": {
        "hdri_asset": "polyhaven/paul_lobe_haus_2k.exr",
        "sun_azimuth_deg": 180.0,
        "sun_elevation_deg": 8.0,
        "sun_intensity": 120.0,
        "exposure_ev": -0.3,
    },
}


@dataclass(frozen=True)
class BuildingStyleSpec:
    """Unified style contract applied top-down across every floor and room of a building."""

    style_id: str
    building_theme: str
    ceiling_height_m: float
    default_floor_material: str
    default_wall_material: str
    floor_materials_by_role: dict[str, str]
    wall_materials_by_role: dict[str, str] = field(default_factory=dict)
    furniture_wood: str = "oak"
    furniture_body: str = "frost"
    accent_material: str = "denim"
    textile_material: str = "linen"
    lighting: dict[str, Any] = field(default_factory=dict)
    hdri_asset: str = "polyhaven/paul_lobe_haus_2k.exr"
    sign_primary_hex: str = "#1d5b79"
    sign_secondary_hex: str = "#2b6e57"
    sign_paper_hex: str = "#f4f7f9"
    glass_partition_roles: tuple[str, ...] = ()

    def floor_material_for(self, role: str) -> str:
        mat = self.floor_materials_by_role.get(role, self.default_floor_material)
        return mat if "/" in mat else f"polyhaven/{mat}"

    def wall_material_for(self, role: str) -> str:
        mat = self.wall_materials_by_role.get(role, self.default_wall_material)
        return mat if "/" in mat else f"polyhaven/{mat}"


BUILDING_STYLES: dict[str, BuildingStyleSpec] = {
    "tech_office_bright": BuildingStyleSpec(
        style_id="tech_office_bright",
        building_theme="office_lab",
        ceiling_height_m=3.2,
        default_floor_material="grey_cartago_03",
        default_wall_material="white_plaster_02",
        floor_materials_by_role={
            "lobby": "marble_01",
            "corridor": "terrazzo_tiles",
            "stairwell": "concrete_tiles_02",
            "open_office": "grey_cartago_03",
            "meeting_room": "oak_veneer_01",
            "exec_office": "brown_planks_03",
            "wet_lab": "concrete_floor_painted",
            "break_lounge": "interior_tiles",
        },
        wall_materials_by_role={
            "lobby": "white_plaster_02",
            "wet_lab": "concrete_wall_003",
            "exec_office": "oak_veneer_01",
            "break_lounge": "red_brick",
        },
        furniture_wood="oak",
        furniture_body="frost",
        accent_material="denim",
        textile_material="linen",
        lighting={
            "ceiling": 6400,
            "kelvin": 5000,
            "task": 2600,
            "sun": 3600,
            "azimuth": -55,
        },
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#1d5b79",
        sign_secondary_hex="#2d6a4f",
        sign_paper_hex="#f4f7f9",
        glass_partition_roles=("meeting_room", "open_office", "wet_lab"),
    ),
    "institute_lab_clinical": BuildingStyleSpec(
        style_id="institute_lab_clinical",
        building_theme="office_lab",
        ceiling_height_m=3.3,
        default_floor_material="concrete_floor_painted",
        default_wall_material="white_plaster_02",
        floor_materials_by_role={
            "lobby": "terrazzo_tiles",
            "corridor": "grey_cartago_03",
            "stairwell": "concrete_tiles_02",
            "open_office": "laminate_floor_02",
            "meeting_room": "oak_veneer_01",
            "exec_office": "wood_floor",
            "wet_lab": "concrete_floor_painted",
            "break_lounge": "interior_tiles",
        },
        wall_materials_by_role={
            "wet_lab": "concrete_wall_003",
            "corridor": "white_plaster_02",
        },
        furniture_wood="frost",
        furniture_body="frost",
        accent_material="steel",
        textile_material="sage",
        lighting={
            "ceiling": 6600,
            "kelvin": 5300,
            "task": 2800,
            "sun": 3400,
            "azimuth": -42,
        },
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#154864",
        sign_secondary_hex="#1f7a4c",
        sign_paper_hex="#f1f6f9",
        glass_partition_roles=("meeting_room", "wet_lab"),
    ),
    "campus_dorm_modern": BuildingStyleSpec(
        style_id="campus_dorm_modern",
        building_theme="dorm_apartment",
        ceiling_height_m=3.0,
        default_floor_material="wood_floor",
        default_wall_material="beige_wall_001",
        floor_materials_by_role={
            "dorm_lobby": "stone_embedded_tiles",
            "corridor": "laminate_floor_02",
            "stairwell": "concrete_tiles_02",
            "dorm_quad": "wood_floor",
            "dorm_double": "brown_planks_03",
            "apt_living": "oak_veneer_01",
            "study_lounge": "wood_floor",
            "washroom": "worn_tile_floor",
        },
        wall_materials_by_role={
            "dorm_lobby": "red_brick",
            "study_lounge": "red_brick",
            "corridor": "beige_wall_001",
            "washroom": "interior_tiles",
        },
        furniture_wood="oak",
        furniture_body="frost",
        accent_material="sage",
        textile_material="linen",
        lighting={
            "ceiling": 5400,
            "kelvin": 4200,
            "task": 2400,
            "sun": 3500,
            "azimuth": -68,
        },
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#1f5c6e",
        sign_secondary_hex="#7a4d2b",
        sign_paper_hex="#f8f6f0",
        glass_partition_roles=("study_lounge",),
    ),
    "urban_apt_warm": BuildingStyleSpec(
        style_id="urban_apt_warm",
        building_theme="dorm_apartment",
        ceiling_height_m=2.95,
        default_floor_material="brown_planks_03",
        default_wall_material="painted_plaster_wall",
        floor_materials_by_role={
            "dorm_lobby": "terrazzo_tiles",
            "corridor": "laminate_floor_02",
            "stairwell": "concrete_tiles_02",
            "dorm_quad": "brown_planks_03",
            "dorm_double": "wood_floor",
            "apt_living": "oak_veneer_01",
            "study_lounge": "wood_floor",
            "washroom": "interior_tiles",
        },
        wall_materials_by_role={
            "study_lounge": "red_brick",
            "apt_living": "beige_wall_001",
        },
        furniture_wood="oak",
        furniture_body="linen",
        accent_material="denim",
        textile_material="sage",
        lighting={
            "ceiling": 5100,
            "kelvin": 4000,
            "task": 2300,
            "sun": 3400,
            "azimuth": -72,
        },
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#5c3d2e",
        sign_secondary_hex="#2f5d62",
        sign_paper_hex="#fbf8f3",
        glass_partition_roles=("study_lounge",),
    ),
    # --- Hospital / Clinic ---
    "hospital_clinical_white": BuildingStyleSpec(
        style_id="hospital_clinical_white",
        building_theme="hospital_clinic",
        ceiling_height_m=3.3,
        default_floor_material="interior_tiles",
        default_wall_material="white_plaster_02",
        floor_materials_by_role={
            "triage_lobby": "marble_01",
            "corridor": "interior_tiles",
            "stairwell": "concrete_tiles_02",
            "emergency_bay": "terrazzo_tiles",
            "clinic_exam": "laminate_floor_02",
            "pharmacy_lab": "concrete_floor_painted",
            "inpatient_ward": "laminate_floor_02",
            "nurse_station": "terrazzo_tiles",
        },
        wall_materials_by_role={
            "triage_lobby": "white_plaster_02",
            "emergency_bay": "white_plaster_02",
            "pharmacy_lab": "white_plaster_02",
            "corridor": "white_plaster_02",
        },
        furniture_wood="frost",
        furniture_body="frost",
        accent_material="steel",
        textile_material="sage",
        lighting={"ceiling": 6900, "kelvin": 5700, "task": 3000, "sun": 3400, "azimuth": -48},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#0f5c7a",
        sign_secondary_hex="#1c7c54",
        sign_paper_hex="#f4fafc",
        glass_partition_roles=("nurse_station", "pharmacy_lab", "emergency_bay"),
    ),
    "clinic_warm_oak": BuildingStyleSpec(
        style_id="clinic_warm_oak",
        building_theme="hospital_clinic",
        ceiling_height_m=3.2,
        default_floor_material="laminate_floor_02",
        default_wall_material="white_plaster_02",
        floor_materials_by_role={
            "triage_lobby": "terrazzo_tiles",
            "corridor": "laminate_floor_02",
            "stairwell": "concrete_tiles_02",
            "emergency_bay": "interior_tiles",
            "clinic_exam": "wood_floor",
            "pharmacy_lab": "interior_tiles",
            "inpatient_ward": "oak_veneer_01",
            "nurse_station": "terrazzo_tiles",
        },
        furniture_wood="oak",
        furniture_body="frost",
        accent_material="sage",
        textile_material="linen",
        lighting={"ceiling": 6200, "kelvin": 4800, "task": 2700, "sun": 3500, "azimuth": -58},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#1e6070",
        sign_secondary_hex="#3a7d5c",
        sign_paper_hex="#faf8f3",
        glass_partition_roles=("nurse_station",),
    ),
    # --- Warehouse / Light Industrial ---
    "industrial_steel_grey": BuildingStyleSpec(
        style_id="industrial_steel_grey",
        building_theme="warehouse_factory",
        ceiling_height_m=4.2,
        default_floor_material="concrete_floor_worn_001",
        default_wall_material="concrete_wall_003",
        floor_materials_by_role={
            "loading_bay": "concrete_floor_worn_001",
            "corridor": "concrete_tiles_02",
            "stairwell": "concrete_floor_01",
            "high_rack_storage": "concrete_floor_worn_001",
            "packing_floor": "concrete_floor_painted",
            "assembly_line": "metal_plate",
            "qc_office": "grey_cartago_03",
            "tool_locker": "concrete_floor_02",
        },
        wall_materials_by_role={
            "loading_bay": "concrete_wall_003",
            "high_rack_storage": "red_brick",
            "assembly_line": "concrete_wall_003",
            "packing_floor": "concrete_layers_02",
            "corridor": "concrete_wall_003",
            "qc_office": "painted_plaster_wall",
        },
        furniture_wood="steel",
        furniture_body="steel",
        accent_material="denim",
        textile_material="steel",
        lighting={"ceiling": 6700, "kelvin": 5500, "task": 2900, "sun": 3300, "azimuth": -35},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#2f4858",
        sign_secondary_hex="#b5651d",
        sign_paper_hex="#f3f4f6",
        glass_partition_roles=("qc_office",),
    ),
    "logistics_safety_yellow": BuildingStyleSpec(
        style_id="logistics_safety_yellow",
        building_theme="warehouse_factory",
        ceiling_height_m=4.0,
        default_floor_material="concrete_floor_02",
        default_wall_material="concrete_wall_003",
        floor_materials_by_role={
            "loading_bay": "concrete_floor_worn_001",
            "corridor": "grey_cartago_03",
            "stairwell": "concrete_tiles_02",
            "high_rack_storage": "concrete_floor_02",
            "packing_floor": "concrete_floor_painted",
            "assembly_line": "metal_plate",
            "qc_office": "wood_floor",
            "tool_locker": "concrete_tiles_02",
        },
        wall_materials_by_role={
            "loading_bay": "red_brick",
            "corridor": "concrete_wall_003",
        },
        furniture_wood="oak",
        furniture_body="steel",
        accent_material="steel",
        textile_material="denim",
        lighting={"ceiling": 6300, "kelvin": 5100, "task": 2700, "sun": 3600, "azimuth": -60},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#9c5a00",
        sign_secondary_hex="#264653",
        sign_paper_hex="#fffcf2",
        glass_partition_roles=("qc_office",),
    ),
    # --- Retail Mall ---
    "mall_modern_bright": BuildingStyleSpec(
        style_id="mall_modern_bright",
        building_theme="retail_mall",
        ceiling_height_m=3.6,
        default_floor_material="marble_01",
        default_wall_material="white_plaster_02",
        floor_materials_by_role={
            "atrium_plaza": "marble_01",
            "corridor": "marble_01",
            "stairwell": "terrazzo_tiles",
            "fashion_boutique": "oak_veneer_01",
            "convenience_mart": "interior_tiles",
            "cafe_bistro": "brown_planks_03",
            "food_court": "terrazzo_tiles",
            "book_showroom": "wood_floor",
        },
        wall_materials_by_role={
            "cafe_bistro": "red_brick",
            "book_showroom": "oak_veneer_01",
            "fashion_boutique": "white_plaster_02",
            "corridor": "white_plaster_02",
        },
        furniture_wood="oak",
        furniture_body="frost",
        accent_material="denim",
        textile_material="linen",
        lighting={"ceiling": 6800, "kelvin": 4600, "task": 2800, "sun": 4000, "azimuth": -50},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#244c7c",
        sign_secondary_hex="#8f3d2e",
        sign_paper_hex="#fafaf7",
        glass_partition_roles=("fashion_boutique", "convenience_mart", "cafe_bistro", "book_showroom"),
    ),
    "boutique_warm_stone": BuildingStyleSpec(
        style_id="boutique_warm_stone",
        building_theme="retail_mall",
        ceiling_height_m=3.5,
        default_floor_material="terrazzo_tiles",
        default_wall_material="beige_wall_001",
        floor_materials_by_role={
            "atrium_plaza": "marble_01",
            "corridor": "terrazzo_tiles",
            "stairwell": "concrete_tiles_02",
            "fashion_boutique": "wood_floor",
            "convenience_mart": "laminate_floor_02",
            "cafe_bistro": "brown_planks_03",
            "food_court": "stone_embedded_tiles",
            "book_showroom": "dark_wood",
        },
        wall_materials_by_role={
            "cafe_bistro": "red_brick",
            "book_showroom": "wood_cabinet_worn_long",
        },
        furniture_wood="oak",
        furniture_body="linen",
        accent_material="sage",
        textile_material="linen",
        lighting={"ceiling": 6000, "kelvin": 4100, "task": 2500, "sun": 3800, "azimuth": -65},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#6b3e26",
        sign_secondary_hex="#2d5a4c",
        sign_paper_hex="#fbf7f0",
        glass_partition_roles=("fashion_boutique", "cafe_bistro", "book_showroom"),
    ),
    # --- Hotel / Residence ---
    "hotel_luxury_warm": BuildingStyleSpec(
        style_id="hotel_luxury_warm",
        building_theme="hotel_residence",
        ceiling_height_m=3.15,
        default_floor_material="brown_planks_03",
        default_wall_material="beige_wall_001",
        floor_materials_by_role={
            "hotel_lobby": "marble_01",
            "corridor": "dark_wood",
            "stairwell": "stone_embedded_tiles",
            "guest_king": "brown_planks_03",
            "exec_suite": "oak_veneer_01",
            "all_day_dining": "brown_floor_tiles",
            "linen_service": "worn_tile_floor",
            "fitness_lounge": "grey_cartago_03",
        },
        wall_materials_by_role={
            "hotel_lobby": "dark_wood",
            "corridor": "beige_wall_001",
            "exec_suite": "oak_veneer_01",
            "all_day_dining": "red_brick",
        },
        furniture_wood="oak",
        furniture_body="linen",
        accent_material="denim",
        textile_material="linen",
        lighting={"ceiling": 5300, "kelvin": 3600, "task": 2400, "sun": 3500, "azimuth": -70},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#5a3921",
        sign_secondary_hex="#2b4c5e",
        sign_paper_hex="#fcf8f0",
        glass_partition_roles=("fitness_lounge", "all_day_dining"),
    ),
    "apartment_nordic_clean": BuildingStyleSpec(
        style_id="apartment_nordic_clean",
        building_theme="hotel_residence",
        ceiling_height_m=3.1,
        default_floor_material="oak_veneer_01",
        default_wall_material="white_plaster_02",
        floor_materials_by_role={
            "hotel_lobby": "marble_01",
            "corridor": "laminate_floor_02",
            "stairwell": "concrete_tiles_02",
            "guest_king": "oak_veneer_01",
            "exec_suite": "wood_floor",
            "all_day_dining": "terrazzo_tiles",
            "linen_service": "interior_tiles",
            "fitness_lounge": "grey_cartago_03",
        },
        furniture_wood="oak",
        furniture_body="frost",
        accent_material="sage",
        textile_material="sage",
        lighting={"ceiling": 5600, "kelvin": 4400, "task": 2500, "sun": 3600, "azimuth": -52},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#284b63",
        sign_secondary_hex="#3c6e71",
        sign_paper_hex="#f7f9fa",
        glass_partition_roles=("fitness_lounge",),
    ),
    # --- v0.2 Mixed-Use Skyscraper Tower ---
    "skyscraper_mixed_glass": BuildingStyleSpec(
        style_id="skyscraper_mixed_glass",
        building_theme="skyscraper_mixed",
        ceiling_height_m=3.4,
        default_floor_material="grey_cartago_03",
        default_wall_material="white_plaster_02",
        floor_materials_by_role={
            "atrium_plaza": "marble_01",
            "lobby": "marble_01",
            "corridor": "terrazzo_tiles",
            "stairwell": "concrete_tiles_02",
            "fashion_boutique": "oak_veneer_01",
            "cafe_bistro": "brown_planks_03",
            "refuge_deck": "concrete_floor_01",
            "mechanical_room": "concrete_floor_worn_001",
            "open_office": "grey_cartago_03",
            "meeting_room": "oak_veneer_01",
            "exec_office": "dark_wood",
            "guest_king": "brown_planks_03",
            "exec_suite": "oak_veneer_01",
        },
        wall_materials_by_role={
            "mechanical_room": "concrete_wall_003",
            "refuge_deck": "concrete_wall_003",
            "cafe_bistro": "red_brick",
            "exec_office": "dark_wood",
        },
        furniture_wood="oak",
        furniture_body="frost",
        accent_material="steel",
        textile_material="linen",
        lighting={"ceiling": 6500, "kelvin": 4800, "task": 2600, "sun": 3600, "azimuth": -50},
        hdri_asset="polyhaven/paul_lobe_haus_2k.exr",
        sign_primary_hex="#0f3d5e",
        sign_secondary_hex="#b45309",
        sign_paper_hex="#f8fafc",
        glass_partition_roles=("meeting_room", "open_office", "fashion_boutique", "cafe_bistro"),
    ),
}


def get_building_style(
    building_theme: str, style_id: str | None = None, seed: int = 0
) -> BuildingStyleSpec:
    if style_id is not None:
        if style_id not in BUILDING_STYLES:
            raise KeyError(
                f"Unknown building style {style_id!r}. Available: {sorted(BUILDING_STYLES)}"
            )
        return BUILDING_STYLES[style_id]
    matching = [s for s in BUILDING_STYLES.values() if s.building_theme == building_theme]
    if not matching:
        raise ValueError(f"Unknown building theme: {building_theme!r}")
    return matching[seed % len(matching)]
