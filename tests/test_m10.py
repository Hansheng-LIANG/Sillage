"""M10 comprehensive test suite: 6 non-isomorphic skeletons (1-5F), visual architectural details,
36-role life-traces & T0/T1/T2 multi-timepoint evolution, 10-op WorldEditor Patch API,
pluggable LLM/Asset3D providers + Physics Ingest QA Gate, and all 3 multimodal importers
(20 external/converted DXF/JSON/MansionWorld/ProcTHOR floorplans, NL+Critic+Edit, Photo Real-to-Sim).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw
from pxr import Usd, UsdPhysics

from sillage.assets.providers.base import RawAssetBundle
from sillage.assets.registry import AssetRegistry
from sillage.authoring.editor import SpecPatch, WorldEditor
from sillage.authoring.floorplan_import import (
    render_floorplan_overlay,
    snap_and_close_floorplan,
)
from sillage.authoring.importers.cad_json import (
    convert_mansion_world_json,
    convert_procthor_house,
    import_building_json,
    import_dxf_floorplan,
    write_sample_dxf,
)
from sillage.authoring.importers.photo_reconstruct import (
    reconstruct_world_from_photos,
)
from sillage.authoring.importers.text_architect import (
    critic_and_repair_loop,
    edit_world_by_instruction,
    generate_world_from_text,
)
from sillage.cli import _offline_manifest_from_spec
from sillage.providers import (
    Asset3DProvider,
    LLMProvider,
    default_provider_registry,
    ingest_generated_mesh,
)
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.life_traces import (
    apply_life_traces,
    audit_life_traces_geometry,
    generate_multi_timepoint_snapshots,
)
from sillage.worldgen.modular.building_v2 import build_v2_building
from sillage.worldgen.modular.program_planner import (
    ALL_BUILDING_THEMES,
    ALL_SKELETON_TYPES,
)
from sillage.worldgen.navigation.traversability3d import (
    analyze_multifloor_connectivity,
)
from sillage.worldgen.templates.schema import (
    FloorplanTemplate,
    TemplateOpening,
    TemplateRoom,
)


# ---------------------------------------------------------------------------
# Helpers & Offline Mock Providers
# ---------------------------------------------------------------------------


class _MockLLMProvider(LLMProvider):
    name = "mock_llm"

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def health_check(self) -> dict[str, Any]:
        return {"ok": True, "provider": self.name}

    def chat(self, messages: list[dict[str, Any]], *, temperature: float = 0.2, max_tokens: int = 2048) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return json.dumps(self._responses[idx])


class _MockAsset3DProvider(Asset3DProvider):
    """Writes a genuine Y-up table/chair OBJ mesh to verify the full Physics Ingest QA Gate."""

    name = "mock_asset3d"

    def health_check(self) -> dict[str, Any]:
        return {"ok": True, "provider": self.name}

    def generate(
        self,
        *,
        category: str,
        out_dir: Path,
        prompt: str | None = None,
        image_path: Path | None = None,
        asset_name: str | None = None,
        target_height_m: float | None = None,
        target_size_xyz: tuple[float, float, float] | None = None,
        seed: int = 42,
    ) -> RawAssetBundle:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = asset_name or category
        obj_path = out_dir / f"{stem}.obj"
        # Unit cube offset in Y-up space (y in [0.5, 1.5]) to verify bottom-origin + Y->Z alignment
        obj_text = "\n".join(
            [
                "v -0.5 0.5 -0.5",
                "v  0.5 0.5 -0.5",
                "v  0.5 0.5  0.5",
                "v -0.5 0.5  0.5",
                "v -0.5 1.5 -0.5",
                "v  0.5 1.5 -0.5",
                "v  0.5 1.5  0.5",
                "v -0.5 1.5  0.5",
                "f 1 2 3 4",
                "f 5 8 7 6",
                "f 1 5 6 2",
                "f 2 6 7 3",
                "f 3 7 8 4",
                "f 4 8 5 1",
            ]
        )
        obj_path.write_text(obj_text, encoding="utf-8")
        return RawAssetBundle(
            source="gen3d",
            category=category,
            mesh_path=obj_path,
            asset_name=stem,
            prompt=prompt,
            target_height_m=target_height_m,
            target_size_xyz=target_size_xyz,
            up_axis="Y",
        )


def _make_dummy_photo(path: Path, color: tuple[int, int, int] = (210, 200, 185)) -> Path:
    img = Image.new("RGB", (640, 480), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 320, 600, 460), fill=(140, 110, 80))
    draw.rectangle((160, 200, 340, 340), fill=(90, 60, 40))
    draw.rectangle((400, 220, 520, 350), fill=(50, 80, 120))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# 1. Six Non-Isomorphic Multi-Floor Skeletons (1-5F) + Architectural Details
# ---------------------------------------------------------------------------


def test_six_themes_have_six_distinct_non_isomorphic_topology_hashes() -> None:
    """All 6 default theme shells yield 6 pairwise-distinct topology_graph_hashes and full reachability."""
    hashes: dict[str, str] = {}
    skeletons_used: set[str] = set()
    for theme in ALL_BUILDING_THEMES:
        spec, meta = build_v2_building(theme=theme, seed=10101, reverse_infer_from_shell=True)
        hashes[theme] = meta["layered_fingerprints"]["topology_graph_hash"]
        skeletons_used.add(meta["skeleton_type"])
        vc = analyze_multifloor_connectivity(spec, _offline_manifest_from_spec(spec))
        assert vc["all_floors_reachable"], f"{theme} not vertically reachable: {vc}"
        assert vc["blocked_stairs"] == [], f"{theme} has blocked stairs: {vc}"
    assert len(skeletons_used) == 6, f"Expected 6 distinct skeletons, got {skeletons_used}"
    assert len(set(hashes.values())) == 6, f"Topology hash collision: {hashes}"


@pytest.mark.parametrize("num_floors,skel", [(1, "single_corridor"), (2, "u_courtyard"), (3, "loop_ring"), (4, "atrium_gallery"), (5, "dual_core_split")])
def test_skeletons_scale_across_1_to_5_floors(num_floors: int, skel: str) -> None:
    spec, meta = build_v2_building(
        theme="office_lab",
        skeleton_type=skel,
        num_floors=num_floors,
        seed=10200 + num_floors,
        reverse_infer_from_shell=False,
    )
    assert spec.meta.num_floors == num_floors
    assert meta["skeleton_type"] == skel
    vc = analyze_multifloor_connectivity(spec, _offline_manifest_from_spec(spec))
    assert vc["all_floors_reachable"] is True
    assert vc["blocked_stairs"] == []


def test_architectural_details_multi_bay_lighting_and_six_theme_door_styles(tmp_path: Path) -> None:
    """All 6 themes emit distinct door styles (with real hinges), multi-bay LEDs, pilasters & EXIT signs."""
    reg = AssetRegistry([])
    observed_styles: set[str] = set()
    for theme in ALL_BUILDING_THEMES:
        spec, _ = build_v2_building(theme=theme, num_floors=1, seed=10250, reverse_infer_from_shell=False)
        out_dir = tmp_path / theme
        compile_indoor_world(spec, registry=reg, output_dir=out_dir)
        arch = Usd.Stage.Open(str(out_dir / "01_architecture.usd"))
        env = Usd.Stage.Open(str(out_dir / "04_disturbance_env.usda"))

        fixtures = [p for p in arch.Traverse() if p.GetName().startswith("CeilingFixture") and "Bezel" not in p.GetName()]
        exit_signs = [p for p in arch.Traverse() if p.GetName() == "ExitSignFace"]
        hinges = [p for p in arch.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
        door_styles = {
            p.GetCustomDataByKey("door_style")
            for p in arch.Traverse()
            if p.GetName().startswith("Door_") and p.GetCustomDataByKey("door_style")
        }
        panel_lights = [p for p in env.Traverse() if "_panel_" in p.GetName()]

        assert len(fixtures) >= 12, f"{theme}: expected multi-bay ceiling fixtures"
        assert len(exit_signs) >= 1, f"{theme}: expected corridor EXIT sign"
        assert len(hinges) >= 2, f"{theme}: expected real hinged doors"
        assert len(panel_lights) >= 4, f"{theme}: expected multi-panel RectLights"
        assert len(door_styles) == 1
        observed_styles |= door_styles
    assert len(observed_styles) == 6, f"Expected 6 distinct door styles, got {observed_styles}"


# ---------------------------------------------------------------------------
# 2. Life-Traces Layer (36 Roles, 2-3x Density, 0 Errors) & T0/T1/T2 Snapshots
# ---------------------------------------------------------------------------


def test_life_traces_all_36_roles_and_multi_timepoint_evolution() -> None:
    roles_seen: set[str] = set()
    for theme in ALL_BUILDING_THEMES:
        spec, _ = build_v2_building(theme=theme, seed=10301, reverse_infer_from_shell=True)
        for r in spec.structure.rooms:
            role = r.attributes.get("role")
            if role not in (None, "corridor", "stairwell", "concourse", "atrium_well"):
                roles_seen.add(role)
        mt = generate_multi_timepoint_snapshots(spec, seed=10350)
        assert mt["reports"]["T1_midday"]["density_ratio"] >= 2.0
        assert mt["audits"]["T0_morning"]["passed"] is True
        assert mt["audits"]["T1_midday"]["passed"] is True
        assert mt["audits"]["T2_evening"]["passed"] is True
        assert mt["audits"]["T1_midday"]["floating_count"] == 0
        assert mt["audits"]["T1_midday"]["clipping_count"] == 0
        assert mt["audits"]["T1_midday"]["oob_count"] == 0
        assert mt["diffs"]["T0_to_T1"]["added_count"] >= 60
        assert mt["diffs"]["T1_to_T2"]["removed_count"] >= 10
        assert mt["diffs"]["T1_to_T2"]["light_changes_count"] >= 1

        # Idempotent strip back to clean restores exact baseline prop count
        cleaned, clean_rep = apply_life_traces(mt["snapshots"]["T1_midday"], level="clean")
        assert clean_rep["total_props"] == len(spec.props)
        assert audit_life_traces_geometry(cleaned)["checked"] == 0
    assert len(roles_seen) == 36


# ---------------------------------------------------------------------------
# 3. Declarative WorldEditor Patch API (10 Ops, 0.0m Untouched Diff)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theme", ["hospital_clinic", "office_lab", "hotel_residence"])
def test_world_editor_ten_patch_ops_and_strict_untouched_isolation(theme: str, tmp_path: Path) -> None:
    spec, _ = build_v2_building(theme=theme, num_floors=2, seed=10401, reverse_infer_from_shell=False)
    non_core = [r for r in spec.structure.rooms if r.room_type not in ("corridor", "stairwell") and r.attributes.get("role") not in ("concourse", "atrium_well")]
    r_edit = non_core[0]
    r_repurpose = non_core[1]
    r_untouched = non_core[-1]
    untouched_before = {
        p.prop_id: tuple(p.pose_xyz_yaw)
        for p in spec.props
        if p.room_id == r_untouched.room_id and p.pose_xyz_yaw
    }
    assert untouched_before

    room_props = [p for p in spec.props if p.room_id == r_edit.room_id and not p.parent_prop_id and p.pose_xyz_yaw]
    p_move = room_props[0]
    p_swap = room_props[-1]
    hinged_door = next(o for o in spec.structure.openings if o.door_mode == "closed_pushable")

    # Apply 9 surgical room-local patches (leaving r_untouched strictly intact)
    patches = [
        SpecPatch(op="add_prop", room_id=r_edit.room_id, target_id="editor_test_box", params={"category": "cardboard_box", "size_xyz": [0.4, 0.35, 0.35]}),
        SpecPatch(op="move_prop", target_id=p_move.prop_id, params={"dx": 0.15, "dy": 0.10, "delta_yaw_rad": 0.2}),
        SpecPatch(op="swap_asset", target_id=p_swap.prop_id, params={"material_hint": "walnut", "category": p_swap.category}),
        SpecPatch(op="set_prop_state", target_id="editor_test_box", params={"physics_mode": "static", "attributes": {"tagged": True}}),
        SpecPatch(op="remove_prop", target_id="editor_test_box"),
        SpecPatch(op="set_door", target_id=hinged_door.opening_id, params={"initial_angle_deg": 45.0}),
        SpecPatch(op="set_light", room_id=r_edit.room_id, params={"factor": 0.55, "kelvin": 3600.0}),
        SpecPatch(op="restyle", room_id=r_edit.room_id, params={"floor_material": "polyhaven/wood_floor"}),
        SpecPatch(op="repurpose_room", room_id=r_repurpose.room_id, params={"new_role": "meeting_room", "new_room_type": "office"}),
    ]
    edited, rep = WorldEditor.apply_patch(spec, patches)
    assert rep["patches_applied"] == 9
    assert rep["validation"]["passed"] is True
    assert r_untouched.room_id not in rep["touched_rooms"]

    # Untouched room objects MUST have 0.0m position/yaw diff and identical IDs
    untouched_after = {
        p.prop_id: tuple(p.pose_xyz_yaw)
        for p in edited.props
        if p.room_id == r_untouched.room_id and p.pose_xyz_yaw
    }
    assert set(untouched_before.keys()) == set(untouched_after.keys())
    for pid, before_pose in untouched_before.items():
        assert math.dist(before_pose[:3], untouched_after[pid][:3]) == 0.0
        assert before_pose[3] == untouched_after[pid][3]

    # 10th op: set_life_traces + full OpenUSD compile verification
    edited_lt, lt_rep = WorldEditor.apply_patch(edited, SpecPatch(op="set_life_traces", params={"level": "lived_in"}))
    assert lt_rep["patches_applied"] == 1
    assert len(edited_lt.props) > len(edited.props)
    compile_indoor_world(edited_lt, registry=AssetRegistry([]), output_dir=tmp_path / theme)


# ---------------------------------------------------------------------------
# 4. Pluggable Providers & Strict Physics Ingest QA Gate
# ---------------------------------------------------------------------------


def test_provider_registry_and_physics_ingest_qa_gate(tmp_path: Path) -> None:
    reg = default_provider_registry()
    avail = reg.list_providers()
    assert "qwen4" in avail["llm"]
    assert "hunyuan3d" in avail["asset3d"]
    assert "null" in avail["geometry_prior"]

    mock_3d = _MockAsset3DProvider()
    gate = mock_3d.generate_and_ingest(
        category="table",
        cache_dir=tmp_path / "cache",
        prompt="modern oak side table",
        asset_name="hero_table",
        target_size_xyz=(1.2, 0.7, 0.78),
    )
    assert gate.qa_passed is True
    assert abs(gate.bottom_z_after_norm) <= 1e-5
    assert gate.size_xyz == (1.2, 0.7, 0.78)
    assert len(gate.support_surfaces) >= 1
    assert abs(gate.support_surfaces[0]["z_m"] - 0.78) <= 0.02
    assert gate.usd_path.exists()
    assert gate.cache_manifest_path.exists()

    # Independently reopen emitted USD to verify Z-up, VisualMesh, and ColliderProxy
    st = Usd.Stage.Open(str(gate.usd_path))
    assert st.GetPrimAtPath("/Asset/VisualMesh").IsValid()
    assert st.GetPrimAtPath("/Asset/ColliderProxy").HasAPI(UsdPhysics.CollisionAPI)


# ---------------------------------------------------------------------------
# 5. Multimodal Importer 1: 20 Diverse Structured Floorplans (DXF / JSON / MansionWorld / ProcTHOR)
# ---------------------------------------------------------------------------


def _make_rect_building_dict(idx: int, num_floors: int = 1, jitter: float = 0.05) -> dict[str, Any]:
    w_main = 12.0 + (idx % 4) * 2.0
    h_room = 4.0 + (idx % 3) * 0.5
    h_corr = 2.2
    floors = []
    for fi in range(num_floors):
        rooms = [
            {"id": f"f{fi}_corr", "role": "corridor", "type": "corridor", "bounds": [[0.0, h_room], [w_main, h_room + h_corr]]},
            {"id": f"f{fi}_r0", "role": "office", "type": "office", "bounds": [[0.0, 0.0], [w_main * 0.5 + jitter, h_room - jitter]]},
            {"id": f"f{fi}_r1", "role": "meeting_room", "type": "office", "bounds": [[w_main * 0.5, 0.0], [w_main, h_room]]},
            {"id": f"f{fi}_r2", "role": "wet_lab", "type": "lab", "bounds": [[0.0, h_room + h_corr + jitter], [w_main - 3.6, h_room * 2 + h_corr]]},
            {"id": f"f{fi}_stair", "role": "stairwell", "type": "stairwell", "bounds": [[w_main - 3.6, h_room + h_corr], [w_main, h_room * 2 + h_corr]]},
        ]
        floors.append({"floor_index": fi, "rooms": rooms, "doors": []})
    return {"building_id": f"fp_{idx:02d}", "theme": ALL_BUILDING_THEMES[idx % 6], "floors": floors}


def test_twenty_external_and_converted_floorplans_compile_to_usd(tmp_path: Path) -> None:
    """Import & compile 20 diverse floorplans (6 DXF + 5 JSON + 5 MansionWorld + 4 ProcTHOR) into USD."""
    reg = AssetRegistry([])
    compiled_count = 0

    # 1) 6 ASCII DXF vector plans (single & multi-floor with tolerance jitter repaired)
    for i in range(6):
        bdict = _make_rect_building_dict(i, num_floors=1 + (i % 2), jitter=0.06)
        dxf_p = write_sample_dxf(tmp_path / f"plan_{i}.dxf", bdict)
        spec, rep = import_dxf_floorplan(dxf_p, theme=bdict["theme"], seed=10500 + i)
        assert rep["repair_report"]["ok"] is True
        vc = analyze_multifloor_connectivity(spec, _offline_manifest_from_spec(spec))
        assert vc["all_floors_reachable"] is True
        compile_indoor_world(spec, registry=reg, output_dir=tmp_path / f"usd_dxf_{i}")
        compiled_count += 1

    # 2) 5 Multi-floor standardized Building JSON plans
    for i in range(5):
        bdict = _make_rect_building_dict(i + 10, num_floors=2, jitter=0.04)
        jp = tmp_path / f"bldg_{i}.json"
        jp.write_text(json.dumps(bdict), encoding="utf-8")
        spec, rep = import_building_json(jp, seed=10520 + i)
        assert rep["repair_report"]["ok"] is True
        assert spec.meta.num_floors == 2
        compile_indoor_world(spec, registry=reg, output_dir=tmp_path / f"usd_json_{i}")
        compiled_count += 1

    # 3) 5 MansionWorld JSON plans
    for i in range(5):
        span = 4.0 + i * 0.5
        mw = {
            "building_id": f"mansion_{i}",
            "theme": "dorm_apartment",
            "floors": [
                {
                    "level": 0,
                    "rooms": [
                        {"room_id": "hall", "category": "corridor", "bbox": [0.0, 4.0, span * 2, 6.2]},
                        {"room_id": "living", "category": "living_room", "bbox": [0.0, 0.0, span, 4.0]},
                        {"room_id": "bed", "category": "bedroom", "bbox": [span, 0.0, span * 2, 4.0]},
                        {"room_id": "kitchen", "category": "kitchen", "bbox": [0.0, 6.2, span, 10.0]},
                        {"room_id": "bath", "category": "bathroom", "bbox": [span, 6.2, span * 2, 10.0]},
                    ],
                    "portals": [],
                }
            ],
        }
        spec, rep = convert_mansion_world_json(mw, seed=10540 + i)
        assert rep["repair_report"]["ok"] is True
        compile_indoor_world(spec, registry=reg, output_dir=tmp_path / f"usd_mw_{i}")
        compiled_count += 1

    # 4) 4 ProcTHOR houses (Unity X-Z ground plane -> OpenUSD X-Y Z-up)
    for i in range(4):
        w0 = 4.2 + i * 0.4
        house = {
            "metadata": {"house_id": f"procthor_{i}"},
            "proceduralParameters": {"ceilingHeight": 3.0},
            "rooms": [
                {
                    "id": "room|1",
                    "roomType": "LivingRoom",
                    "floorPolygon": [{"x": 0, "y": 0, "z": 0}, {"x": w0, "y": 0, "z": 0}, {"x": w0, "y": 0, "z": 4.2}, {"x": 0, "y": 0, "z": 4.2}],
                },
                {
                    "id": "room|2",
                    "roomType": "Kitchen",
                    "floorPolygon": [{"x": w0, "y": 0, "z": 0}, {"x": w0 * 2, "y": 0, "z": 0}, {"x": w0 * 2, "y": 0, "z": 4.2}, {"x": w0, "y": 0, "z": 4.2}],
                },
                {
                    "id": "room|3",
                    "roomType": "Bedroom",
                    "floorPolygon": [{"x": 0, "y": 0, "z": 4.2}, {"x": w0, "y": 0, "z": 4.2}, {"x": w0, "y": 0, "z": 8.0}, {"x": 0, "y": 0, "z": 8.0}],
                },
            ],
            "doors": [
                {"room0": "room|1", "room1": "room|2", "assetPosition": {"x": w0, "z": 2.1}, "width": 1.1},
                {"room0": "room|1", "room1": "room|3", "assetPosition": {"x": w0 * 0.5, "z": 4.2}, "width": 1.0},
            ],
        }
        spec, rep = convert_procthor_house(house, seed=10560 + i)
        assert rep["repair_report"]["ok"] is True
        compile_indoor_world(spec, registry=reg, output_dir=tmp_path / f"usd_pt_{i}")
        compiled_count += 1

    assert compiled_count == 20


def test_floorplan_image_snapping_and_overlay_render(tmp_path: Path) -> None:
    raw = {
        "rooms": [
            {"id": "hall", "type": "corridor", "bounds": [[0.0, 4.0], [10.0, 6.0]]},
            {"id": "r1", "type": "office", "bounds": [[0.0, 0.0], [5.04, 3.94]]},
            {"id": "r2", "type": "lab", "bounds": [[4.98, 0.0], [10.0, 4.0]]},
        ],
        "doors": [],
    }
    snapped, rep = snap_and_close_floorplan(raw, total_width_m=12.0)
    assert rep["ok"] is True
    assert abs(rep["scale_factor"] - 1.2) < 0.01
    assert len(snapped["doors"]) >= 2

    tpl = FloorplanTemplate(
        template_id="overlay_test",
        source="vlm_import",
        archetype="office",
        rooms=[TemplateRoom(room_id=r["id"], room_type=r["type"], bounds_xy=((r["bounds"][0][0], r["bounds"][0][1]), (r["bounds"][1][0], r["bounds"][1][1]))) for r in snapped["rooms"]],
        openings=[TemplateOpening(opening_id=f"d{i}", connects=(d["rooms"][0], d["rooms"][1]), center_xy=(d["center"][0], d["center"][1]), width_m=d["width"]) for i, d in enumerate(snapped["doors"])],
    )
    src_img = _make_dummy_photo(tmp_path / "src_plan.png", color=(245, 245, 245))
    ov_path = render_floorplan_overlay(src_img, tpl, tmp_path / "overlay.png")
    assert ov_path.exists() and ov_path.stat().st_size > 1000


# ---------------------------------------------------------------------------
# 6. Multimodal Importer 2: NL Generation + VLM Critic Repair + 3-Round Local Editing
# ---------------------------------------------------------------------------


def test_text_architect_generation_critic_repair_and_three_round_editing(tmp_path: Path) -> None:
    briefs = [
        ("Build a 2-floor L-wing office lab with lived-in desks", {"theme": "office_lab", "skeleton_type": "l_wing", "num_floors": 2, "life_traces_level": "lived_in", "density_scale": 1.0, "rationale": "L-wing office"}),
        ("Build a 2-floor loop-ring boutique hotel", {"theme": "hotel_residence", "skeleton_type": "loop_ring", "num_floors": 2, "life_traces_level": "lived_in", "density_scale": 0.9, "rationale": "Loop hotel"}),
        ("Build a 2-floor dual-core clinic", {"theme": "hospital_clinic", "skeleton_type": "dual_core_split", "num_floors": 2, "life_traces_level": "clean", "density_scale": 1.0, "rationale": "Dual-core clinic"}),
    ]
    reg = AssetRegistry([])
    for b_idx, (prompt, mock_plan) in enumerate(briefs):
        gen_llm = _MockLLMProvider([mock_plan])
        spec, gen_rep = generate_world_from_text(prompt, gen_llm, seed=10600 + b_idx)
        assert spec.meta.theme == mock_plan["theme"]
        assert gen_rep["building_meta"]["skeleton_type"] == mock_plan["skeleton_type"]

        # VLM Critic Auto-Repair Loop (round 0 flags dim corridor -> emits set_light patch -> round 1 passes)
        r0_id = spec.structure.rooms[0].room_id
        critic_llm = _MockLLMProvider(
            [
                {"passed": False, "score": 0.62, "issues": ["corridor dim"], "patches": [{"op": "set_light", "room_id": r0_id, "params": {"factor": 1.25}}]},
                {"passed": True, "score": 0.91, "issues": [], "patches": []},
            ]
        )

        def _fake_render(_sp, r_i: int) -> list[Path]:
            return [_make_dummy_photo(tmp_path / f"b{b_idx}_r{r_i}.png")]

        repaired, c_rep = critic_and_repair_loop(spec, _fake_render, critic_llm, max_rounds=3)
        assert c_rep["rounds_executed"] == 2
        assert c_rep["final_passed"] is True

        # 3 consecutive rounds of natural-language local editing
        non_core_room = next(r for r in repaired.structure.rooms if r.room_type not in ("corridor", "stairwell"))
        door_op = next(o for o in repaired.structure.openings if o.door_mode == "closed_pushable")
        edit_llm = _MockLLMProvider(
            [
                {"summary": "Add supply box", "patches": [{"op": "add_prop", "room_id": non_core_room.room_id, "target_id": f"nl_box_{b_idx}", "params": {"category": "cardboard_box", "size_xyz": [0.4, 0.35, 0.35]}}]},
                {"summary": "Open door to 55 deg", "patches": [{"op": "set_door", "target_id": door_op.opening_id, "params": {"initial_angle_deg": 55.0}}]},
                {"summary": "Dim room light", "patches": [{"op": "set_light", "room_id": non_core_room.room_id, "params": {"factor": 0.45}}]},
            ]
        )
        cur = repaired
        for instr in ("Add a supply box in the first room", "Open the first door to 55 degrees", "Dim the first room light"):
            cur, _ = edit_world_by_instruction(cur, instr, edit_llm)
        assert any(p.prop_id == f"nl_box_{b_idx}" for p in cur.props)
        assert next(o for o in cur.structure.openings if o.opening_id == door_op.opening_id).initial_angle_deg == 55.0
        compile_indoor_world(cur, registry=reg, output_dir=tmp_path / f"nl_usd_{b_idx}")


# ---------------------------------------------------------------------------
# 7. Multimodal Importer 3: Few-Photo Semantic Real-to-Sim (+ Image-to-3D Ingest)
# ---------------------------------------------------------------------------


def test_photo_semantic_real_to_sim_with_image_to_3d_ingest_and_critic(tmp_path: Path) -> None:
    """Reconstruct 3 indoor photo sets into editable OpenUSD worlds with >=2 Image-to-3D assets ingested."""
    reg = AssetRegistry([])
    mock_3d = _MockAsset3DProvider()
    total_gen3d = 0

    for s_idx, (rname, rtype, theme, sig_cat) in enumerate(
        [
            ("study_corner", "office", "office_lab", "desk"),
            ("cozy_bedroom", "bedroom", "dorm_apartment", "table"),
            ("clinic_consult", "clinic", "hospital_clinic", "cabinet"),
        ]
    ):
        p0 = _make_dummy_photo(tmp_path / f"set{s_idx}_view0.jpg")
        p1 = _make_dummy_photo(tmp_path / f"set{s_idx}_view1.jpg", color=(200, 195, 190))

        scene_json = {
            "room_name": rname,
            "room_type": rtype,
            "theme": theme,
            "room_size_xyz": [5.4, 4.6, 3.0],
            "floor_material": "wood_floor",
            "wall_material": "painted_plaster_wall",
            "lighting_kelvin": 4100.0,
            "lighting_intensity": 7600.0,
            "clutter_level": "lived_in",
            "door_wall": "S",
            "window_wall": "N",
            "objects": [
                {
                    "object_id": f"hero_{sig_cat}",
                    "category": sig_cat,
                    "description": f"signature oak {sig_cat}",
                    "size_xyz": [1.3, 0.7, 0.78],
                    "pose_xy_yaw": [2.6, 3.2, 0.0],
                    "is_signature_object": True,
                    "source_photo_index": 0,
                    "bbox_norm": [0.22, 0.35, 0.60, 0.78],
                },
                {
                    "object_id": "side_chair",
                    "category": "chair",
                    "description": "wooden chair",
                    "size_xyz": [0.55, 0.55, 0.85],
                    "pose_xy_yaw": [1.2, 2.2, 0.4],
                    "is_signature_object": False,
                },
                {
                    "object_id": "desk_laptop",
                    "category": "laptop",
                    "description": "silver laptop",
                    "size_xyz": [0.34, 0.24, 0.03],
                    "pose_xy_yaw": [2.6, 3.2, 0.0],
                    "supported_by": f"hero_{sig_cat}",
                    "is_signature_object": False,
                },
            ],
        }
        critic_pass = {"passed": True, "score": 0.88, "differences": [], "patches": []}
        llm = _MockLLMProvider([scene_json, critic_pass])

        def _render_matched(_sp, _cam, r_i: int) -> Path:
            return _make_dummy_photo(tmp_path / f"set{s_idx}_sim_r{r_i}.png")

        spec, rep = reconstruct_world_from_photos(
            [p0, p1],
            llm,
            asset3d_provider=mock_3d,
            registry=reg,
            world_id=f"photo_r2s_{s_idx}",
            cache_dir=tmp_path / f"r2s_cache_{s_idx}",
            render_matched_view_fn=_render_matched,
            max_critic_rounds=2,
            seed=10700 + s_idx,
        )
        assert rep["stage23"]["generated_3d_count"] == 1
        total_gen3d += rep["stage23"]["generated_3d_count"]
        assert rep["critic_rounds"][-1]["passed"] is True

        # Compile to full 5-layer OpenUSD and verify generated mesh + real hinged door exist!
        usd_out = tmp_path / f"r2s_usd_{s_idx}"
        compile_indoor_world(spec, registry=reg, output_dir=usd_out)
        props_st = Usd.Stage.Open(str(usd_out / "02_interactive_props.usd"))
        assert props_st.GetPrimAtPath(f"/World/Props/hero_{sig_cat}").IsValid()
        arch_st = Usd.Stage.Open(str(usd_out / "01_architecture.usd"))
        assert any(p.IsA(UsdPhysics.RevoluteJoint) for p in arch_st.Traverse())

    assert total_gen3d >= 2
