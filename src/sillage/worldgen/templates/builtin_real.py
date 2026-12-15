"""Curated realistic, asymmetric architectural floorplan templates (non-grid).

Provides immediate offline access to realistic multi-room topologies (L-shaped
living rooms, entry foyers, bathrooms, asymmetric offices, clinics, and labs)
sharing the exact same FloorplanTemplate schema as CubiCasa5k and RPLAN imports.
"""

from __future__ import annotations

from .schema import FloorplanTemplate, TemplateOpening, TemplateRoom

BUILTIN_REAL_TEMPLATES: dict[str, FloorplanTemplate] = {
    "real_apt_2br_lshape": FloorplanTemplate(
        template_id="real_apt_2br_lshape",
        source="builtin_real",
        archetype="apartment",
        ceiling_height=2.9,
        rooms=[
            # Entry foyer in SW corner leading into an L-shaped living/dining open plan
            TemplateRoom(room_id="entry", room_type="entryway", bounds_xy=((0.0, 0.0), (2.6, 2.4))),
            TemplateRoom(room_id="kitchen", room_type="kitchen", bounds_xy=((0.0, 2.4), (2.6, 6.0))),
            TemplateRoom(
                room_id="living",
                room_type="living_room",
                polygon=[(2.6, 0.0), (8.4, 0.0), (8.4, 4.0), (5.8, 4.0), (5.8, 6.0), (2.6, 6.0)],
            ),
            TemplateRoom(room_id="dining", room_type="dining_room", bounds_xy=((5.8, 4.0), (8.4, 6.8))),
            TemplateRoom(room_id="bath", room_type="bathroom", bounds_xy=((0.0, 6.0), (2.6, 8.6))),
            TemplateRoom(room_id="hall", room_type="corridor", bounds_xy=((2.6, 6.0), (5.8, 7.6))),
            TemplateRoom(room_id="master_bed", room_type="bedroom", bounds_xy=((2.6, 7.6), (7.2, 11.2))),
            TemplateRoom(room_id="study", room_type="study", bounds_xy=((7.2, 6.8), (10.8, 11.2))),
        ],
        openings=[
            TemplateOpening(opening_id="d_entry_living", connects=("entry", "living"), center_xy=(2.6, 1.2), width_m=1.4),
            TemplateOpening(opening_id="d_entry_kitchen", connects=("entry", "kitchen"), center_xy=(1.3, 2.4), width_m=1.2),
            TemplateOpening(opening_id="d_kitchen_living", connects=("kitchen", "living"), center_xy=(2.6, 4.2), width_m=1.8),
            TemplateOpening(opening_id="d_living_dining", connects=("living", "dining"), center_xy=(5.8, 5.0), width_m=1.6),
            TemplateOpening(opening_id="d_living_hall", connects=("living", "hall"), center_xy=(4.2, 6.0), width_m=1.4),
            TemplateOpening(opening_id="d_hall_bath", connects=("hall", "bath"), center_xy=(2.6, 6.8), width_m=1.0, door_mode="ajar"),
            TemplateOpening(opening_id="d_hall_master", connects=("hall", "master_bed"), center_xy=(4.2, 7.6), width_m=1.1, door_mode="ajar"),
            TemplateOpening(opening_id="d_dining_study", connects=("dining", "study"), center_xy=(7.8, 6.8), width_m=1.1),
        ],
        metadata={"bedrooms": 2, "style": "urban_asymmetric_2br"},
    ),
    "real_apt_studio_corner": FloorplanTemplate(
        template_id="real_apt_studio_corner",
        source="builtin_real",
        archetype="apartment",
        ceiling_height=2.85,
        rooms=[
            TemplateRoom(room_id="foyer", room_type="entryway", bounds_xy=((0.0, 0.0), (2.2, 2.2))),
            TemplateRoom(room_id="bath", room_type="bathroom", bounds_xy=((0.0, 2.2), (2.2, 5.6))),
            TemplateRoom(room_id="kitchen", room_type="kitchen", bounds_xy=((2.2, 0.0), (5.4, 2.4))),
            TemplateRoom(
                room_id="living",
                room_type="living_room",
                polygon=[(2.2, 2.4), (5.4, 2.4), (5.4, 0.0), (9.2, 0.0), (9.2, 5.6), (2.2, 5.6)],
            ),
            TemplateRoom(room_id="bedroom", room_type="bedroom", bounds_xy=((5.0, 5.6), (9.2, 9.2))),
            TemplateRoom(room_id="study", room_type="study", bounds_xy=((0.0, 5.6), (5.0, 9.2))),
        ],
        openings=[
            TemplateOpening(opening_id="d_foyer_kitchen", connects=("foyer", "kitchen"), center_xy=(2.2, 1.1), width_m=1.2),
            TemplateOpening(opening_id="d_kitchen_living", connects=("kitchen", "living"), center_xy=(3.8, 2.4), width_m=2.0),
            TemplateOpening(opening_id="d_bath_living", connects=("bath", "living"), center_xy=(2.2, 3.6), width_m=1.0),
            TemplateOpening(opening_id="d_living_bed", connects=("living", "bedroom"), center_xy=(7.0, 5.6), width_m=1.2),
            TemplateOpening(opening_id="d_living_study", connects=("living", "study"), center_xy=(3.6, 5.6), width_m=1.2),
        ],
        metadata={"bedrooms": 1, "style": "corner_open_plan"},
    ),
    "real_office_l_corridor": FloorplanTemplate(
        template_id="real_office_l_corridor",
        source="builtin_real",
        archetype="office",
        ceiling_height=3.2,
        rooms=[
            TemplateRoom(room_id="reception", room_type="lobby", bounds_xy=((0.0, 0.0), (6.0, 5.0))),
            TemplateRoom(
                room_id="corridor_l",
                room_type="corridor",
                polygon=[(6.0, 0.0), (14.0, 0.0), (14.0, 10.0), (11.6, 10.0), (11.6, 2.4), (6.0, 2.4)],
            ),
            TemplateRoom(room_id="boardroom", room_type="meeting_room", bounds_xy=((6.0, 2.4), (11.6, 7.2))),
            TemplateRoom(room_id="open_office", room_type="office", bounds_xy=((0.0, 5.0), (6.0, 11.4))),
            TemplateRoom(room_id="exec_office", room_type="office", bounds_xy=((6.0, 7.2), (11.6, 11.4))),
            TemplateRoom(room_id="break_lounge", room_type="lounge", bounds_xy=((14.0, 0.0), (19.0, 5.6))),
            TemplateRoom(room_id="team_room", room_type="office", bounds_xy=((14.0, 5.6), (19.0, 10.0))),
        ],
        openings=[
            TemplateOpening(opening_id="d_rec_corr", connects=("reception", "corridor_l"), center_xy=(6.0, 1.2), width_m=1.8),
            TemplateOpening(opening_id="d_rec_open", connects=("reception", "open_office"), center_xy=(3.0, 5.0), width_m=1.8),
            TemplateOpening(opening_id="d_corr_board", connects=("corridor_l", "boardroom"), center_xy=(8.8, 2.4), width_m=1.6),
            TemplateOpening(opening_id="d_corr_exec", connects=("corridor_l", "exec_office"), center_xy=(11.6, 8.6), width_m=1.3),
            TemplateOpening(opening_id="d_corr_lounge", connects=("corridor_l", "break_lounge"), center_xy=(14.0, 2.8), width_m=2.0),
            TemplateOpening(opening_id="d_corr_team", connects=("corridor_l", "team_room"), center_xy=(14.0, 7.8), width_m=1.5),
            TemplateOpening(opening_id="d_open_board", connects=("open_office", "boardroom"), center_xy=(6.0, 6.1), width_m=1.4),
        ],
        metadata={"style": "asymmetric_tech_office"},
    ),
    "real_clinic_outpatient": FloorplanTemplate(
        template_id="real_clinic_outpatient",
        source="builtin_real",
        archetype="clinic",
        ceiling_height=3.1,
        rooms=[
            TemplateRoom(room_id="waiting", room_type="lobby", bounds_xy=((0.0, 0.0), (6.4, 5.2))),
            TemplateRoom(room_id="triage_hall", room_type="corridor", bounds_xy=((6.4, 0.0), (15.4, 2.6))),
            TemplateRoom(room_id="exam_1", room_type="clinic_room", bounds_xy=((6.4, 2.6), (10.9, 6.8))),
            TemplateRoom(room_id="exam_2", room_type="clinic_room", bounds_xy=((10.9, 2.6), (15.4, 6.8))),
            TemplateRoom(room_id="ward_a", room_type="ward", bounds_xy=((0.0, 5.2), (6.4, 9.6))),
            TemplateRoom(room_id="ward_b", room_type="ward", bounds_xy=((6.4, 6.8), (12.0, 11.2))),
            TemplateRoom(room_id="supply", room_type="utility_room", bounds_xy=((12.0, 6.8), (15.4, 11.2))),
        ],
        openings=[
            TemplateOpening(opening_id="d_wait_hall", connects=("waiting", "triage_hall"), center_xy=(6.4, 1.3), width_m=1.8),
            TemplateOpening(opening_id="d_wait_ward_a", connects=("waiting", "ward_a"), center_xy=(3.2, 5.2), width_m=1.4),
            TemplateOpening(opening_id="d_hall_exam1", connects=("triage_hall", "exam_1"), center_xy=(8.6, 2.6), width_m=1.3),
            TemplateOpening(opening_id="d_hall_exam2", connects=("triage_hall", "exam_2"), center_xy=(13.1, 2.6), width_m=1.3),
            TemplateOpening(opening_id="d_exam1_wardb", connects=("exam_1", "ward_b"), center_xy=(8.6, 6.8), width_m=1.4),
            TemplateOpening(opening_id="d_exam2_supply", connects=("exam_2", "supply"), center_xy=(13.7, 6.8), width_m=1.3),
        ],
        metadata={"style": "outpatient_clinic_wing"},
    ),
    "real_lab_research_suite": FloorplanTemplate(
        template_id="real_lab_research_suite",
        source="builtin_real",
        archetype="laboratory",
        ceiling_height=3.4,
        rooms=[
            TemplateRoom(room_id="airlock_entry", room_type="entryway", bounds_xy=((0.0, 0.0), (3.4, 3.2))),
            TemplateRoom(room_id="wet_lab", room_type="packing_room", bounds_xy=((3.4, 0.0), (11.4, 6.2))),
            TemplateRoom(room_id="analysis_office", room_type="study", bounds_xy=((0.0, 3.2), (3.4, 9.2))),
            TemplateRoom(room_id="equipment_bay", room_type="storage_bay", bounds_xy=((3.4, 6.2), (8.4, 11.0))),
            TemplateRoom(room_id="seminar_room", room_type="classroom", bounds_xy=((8.4, 6.2), (14.4, 11.0))),
        ],
        openings=[
            TemplateOpening(opening_id="d_entry_wet", connects=("airlock_entry", "wet_lab"), center_xy=(3.4, 1.6), width_m=1.5),
            TemplateOpening(opening_id="d_entry_office", connects=("airlock_entry", "analysis_office"), center_xy=(1.7, 3.2), width_m=1.3),
            TemplateOpening(opening_id="d_wet_office", connects=("wet_lab", "analysis_office"), center_xy=(3.4, 4.7), width_m=1.3),
            TemplateOpening(opening_id="d_wet_equip", connects=("wet_lab", "equipment_bay"), center_xy=(5.9, 6.2), width_m=1.8),
            TemplateOpening(opening_id="d_wet_seminar", connects=("wet_lab", "seminar_room"), center_xy=(9.9, 6.2), width_m=1.6),
        ],
        metadata={"style": "asymmetric_research_lab"},
    ),
    "real_commercial_corner_store": FloorplanTemplate(
        template_id="real_commercial_corner_store",
        source="builtin_real",
        archetype="commercial",
        ceiling_height=3.6,
        rooms=[
            TemplateRoom(room_id="atrium", room_type="atrium", bounds_xy=((0.0, 0.0), (7.0, 6.0))),
            TemplateRoom(
                room_id="retail_floor",
                room_type="retail_hall",
                polygon=[(7.0, 0.0), (16.0, 0.0), (16.0, 10.0), (10.0, 10.0), (10.0, 6.0), (7.0, 6.0)],
            ),
            TemplateRoom(room_id="cafe_nook", room_type="cafe_area", bounds_xy=((0.0, 6.0), (10.0, 10.0))),
            TemplateRoom(room_id="back_stock", room_type="storage_bay", bounds_xy=((16.0, 4.0), (21.0, 10.0))),
        ],
        openings=[
            TemplateOpening(opening_id="d_atrium_retail", connects=("atrium", "retail_floor"), center_xy=(7.0, 3.0), width_m=3.2),
            TemplateOpening(opening_id="d_atrium_cafe", connects=("atrium", "cafe_nook"), center_xy=(3.5, 6.0), width_m=2.6),
            TemplateOpening(opening_id="d_retail_cafe", connects=("retail_floor", "cafe_nook"), center_xy=(10.0, 8.0), width_m=2.2),
            TemplateOpening(opening_id="d_retail_stock", connects=("retail_floor", "back_stock"), center_xy=(16.0, 7.0), width_m=1.8),
        ],
        metadata={"style": "corner_retail_cafe"},
    ),
    "real_industrial_warehouse": FloorplanTemplate(
        template_id="real_industrial_warehouse",
        source="builtin_real",
        archetype="warehouse",
        ceiling_height=4.8,
        rooms=[
            TemplateRoom(room_id="loading_dock", room_type="entryway", bounds_xy=((0.0, 0.0), (6.0, 6.4))),
            TemplateRoom(room_id="high_bay", room_type="storage_bay", bounds_xy=((6.0, 0.0), (16.0, 8.0))),
            TemplateRoom(room_id="packing_zone", room_type="packing_room", bounds_xy=((16.0, 0.0), (20.0, 8.0))),
            TemplateRoom(room_id="dispatch_office", room_type="office", bounds_xy=((0.0, 6.4), (6.0, 12.0))),
            TemplateRoom(room_id="tool_crib", room_type="utility_room", bounds_xy=((6.0, 8.0), (13.0, 12.0))),
            TemplateRoom(room_id="qc_bay", room_type="packing_room", bounds_xy=((13.0, 8.0), (20.0, 12.0))),
        ],
        openings=[
            TemplateOpening(opening_id="d_dock_bay", connects=("loading_dock", "high_bay"), center_xy=(6.0, 3.2), width_m=3.0),
            TemplateOpening(opening_id="d_bay_pack", connects=("high_bay", "packing_zone"), center_xy=(16.0, 4.0), width_m=2.8),
            TemplateOpening(opening_id="d_dock_office", connects=("loading_dock", "dispatch_office"), center_xy=(3.0, 6.4), width_m=1.15),
            TemplateOpening(opening_id="d_office_tool", connects=("dispatch_office", "tool_crib"), center_xy=(6.0, 10.0), width_m=1.15),
            TemplateOpening(opening_id="d_bay_tool", connects=("high_bay", "tool_crib"), center_xy=(9.5, 8.0), width_m=2.2),
            TemplateOpening(opening_id="d_bay_qc", connects=("high_bay", "qc_bay"), center_xy=(14.5, 8.0), width_m=2.0),
            TemplateOpening(opening_id="d_pack_qc", connects=("packing_zone", "qc_bay"), center_xy=(18.0, 8.0), width_m=1.8),
        ],
        metadata={"style": "asymmetric_industrial_plant"},
    ),
}


def list_builtin_templates() -> list[str]:
    return sorted(BUILTIN_REAL_TEMPLATES.keys())


def get_builtin_template(template_id: str) -> FloorplanTemplate:
    if template_id not in BUILTIN_REAL_TEMPLATES:
        raise KeyError(f"Unknown builtin template: {template_id}. Available: {list_builtin_templates()}")
    return BUILTIN_REAL_TEMPLATES[template_id].model_copy(deep=True)
