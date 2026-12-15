"""M4 authoring invariants. Kit integration runs separately on the server."""

import json
from pathlib import Path

import pytest
import yaml

from sillage.worldgen.templates.residence import (
    apply_furnishing_delta,
    catalog,
    furnishing_delta,
    residence,
)


def test_catalog_measured_orientation(tmp_path):
    rows = [
        {
            "id": "b",
            "dims": [0.1, 0.5, 0.36],
            "category": "monitor",
            "source": "grscenes_home",
            "status": "bounded",
        },
        {
            "id": "a",
            "category": "monitor",
            "source": "grscenes_home",
            "status": "empty",
        },
    ]
    (tmp_path / "part0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    select = catalog(tmp_path)
    assert select("monitor", (0.5, 0.1, 0.36))[0] == (0, "b", 1, 1)
    assert not select("medical_monitor", (0.5, 0.1, 0.36))


def test_dorm_pair():
    recipe = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/m4/W01.yaml").read_text()
    )

    def select(category, size):
        return [(0, category, 0, 1)]

    normal, cluttered = [
        residence(recipe, select, state) for state in ["normal", "cluttered"]
    ]
    delta = furnishing_delta(normal, cluttered)
    assert apply_furnishing_delta(normal, json.loads(json.dumps(delta))) == cluttered
    with pytest.raises(ValueError, match="Wrong world"):
        apply_furnishing_delta(cluttered, delta)
    assert not delta["removed"]
    assert {f"{x}_seat" for x in "ABCD"} <= set(delta["modified"])
    assert normal.structure.openings == cluttered.structure.openings
    for spec in [normal, cluttered]:
        objects = {p.prop_id: p for p in spec.props}
        for label in "ABCD":
            device = "laptop" if label == "B" else "monitor"
            assert objects[label + "_" + device].parent_prop_id == label + "_work"
            assert objects[label + "_drawer"].attributes["slide_m"] > 0
            assert objects[label + "_seat"].physics_mode == "dynamic_pushable"
        assert objects["A_seat"].pose_xyz_yaw[0] > objects["A_work"].pose_xyz_yaw[0]
        assert objects["C_seat"].pose_xyz_yaw[0] < objects["C_work"].pose_xyz_yaw[0]
        assert "cardboard_box" not in {o.category for o in objects.values()}
    with pytest.raises(ValueError, match="Missing asset"):
        residence(recipe, lambda category, size: [], "normal")


def test_apartment_pair():
    recipe = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/m4/W02.yaml").read_text()
    )
    normal, used = [
        residence(recipe, lambda category, size: [(0, category, 0, 1)], state)
        for state in ("normal", "cluttered")
    ]
    rooms = normal.structure.rooms
    assert sum(r.room_type == "bedroom" for r in rooms) == 2
    assert {p.room_id for p in normal.props} == {r.room_id for r in rooms}
    assert normal.structure.openings == used.structure.openings
    assert any(
        o.opening_id == recipe["probe_door"] and o.door_mode == "closed_pushable"
        for o in normal.structure.openings
    )
    delta = furnishing_delta(normal, used)
    assert "dining_seat1" in delta["modified"]
    assert "lounge_plate" in delta["added"]
    assert apply_furnishing_delta(normal, delta) == used
    for world in (normal, used):
        assert set(recipe["chair_impulses_Ns"]) == {
            p.prop_id
            for p in world.props
            if p.category == "chair" and p.physics_mode == "dynamic_pushable"
        }


def test_seeded_transfer():
    from sillage.worldgen.templates.variation import sample

    base = Path(__file__).parents[1] / "configs/m4"
    dorm = yaml.safe_load((base / "W01.yaml").read_text())
    old, trace = sample(dorm, 0)
    new, expanded = sample(dorm, 0, 0.65)
    assert expanded["active"] == trace["active"]
    assert new["spawn"] == old["spawn"]
    assert new["openings"]["terrace"][2][1] == pytest.approx(7.25)
    assert new["stations"]["B"][1] > old["stations"]["B"][1]
    assert new["fixtures"]["wash_unit"][2][1] == pytest.approx(8.21)
    assert old["fixtures"]["wash_unit"] == dorm["fixtures"]["wash_unit"]
    apt = yaml.safe_load((base / "W02.yaml").read_text())
    layouts = []
    for seed in range(5):
        recipe, log = sample(apt, seed)
        assert sample(apt, seed) == (recipe, log)
        dining = recipe["groups"]["dining"]
        items = dining["items"] | dining["used"]
        layouts.append(tuple(dining["origin"]))
        for key, row in items.items():
            if key.startswith("seat"):
                assert (
                    dining["origin"][0] + row[1][0] - row[2][0] / 2
                    >= 5.8 + apt["reuse"]["passage"] - 1e-6
                )
                assert (
                    dining["origin"][0] + row[1][0] + row[2][0] / 2
                    <= 8.4 - apt["reuse"]["wall_clearance"] + 1e-6
                )
            if key in apt["reuse"]["settings"]:
                assert row[1][2] == pytest.approx(
                    items["top"][1][2] + items["top"][2][2]
                )
    assert len(set(layouts)) == 5
    apt["reuse"]["passage"] = 3
    with pytest.raises(ValueError, match="No feasible"):
        sample(apt, 0)


def test_floor_seam_preserves_clearance():
    from pxr import Usd, UsdGeom, UsdPhysics

    from sillage.worldgen.navigation.occupancy import Grid

    stage = Usd.Stage.CreateInMemory()
    for i in range(2):
        floor = UsdGeom.Cube.Define(stage, f"/World/Architecture/Floor{i}")
        floor.AddTranslateOp().Set((1, 1 + 2 * i, -0.08))
        floor.AddScaleOp().Set((1, 1 - 5e-8, 0.08))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    grid = Grid(stage, 0)
    assert grid.path((1, 1), (1, 3))
    floor.GetPrim().GetAttribute("xformOp:translate").Set((1, 3.2, -0.08))
    assert not Grid(stage, 0).path((1, 1), (1, 3))


def test_office_pair():
    recipe = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/m4/W03.yaml").read_text()
    )
    normal, used = [
        residence(recipe, lambda category, size: [(0, category, 0, 1)], state)
        for state in ("normal", "cluttered")
    ]
    rooms = normal.structure.rooms
    assert len(rooms) == 7
    assert {p.room_id for p in normal.props} == {r.room_id for r in rooms}
    assert normal.structure.openings == used.structure.openings
    assert any(
        o.opening_id == recipe["probe_door"] and o.door_mode == "closed_pushable"
        for o in normal.structure.openings
    )
    delta = furnishing_delta(normal, used)
    assert "workstations_seat1" in delta["modified"]
    assert "boardroom_seat1" in delta["modified"]
    assert "boardroom_laptop1" in delta["added"]
    assert apply_furnishing_delta(normal, delta) == used
    for world in (normal, used):
        ids = {p.prop_id for p in world.props}
        # Verify the six priority office landmarks are represented.
        assert {
            "workstations_screen_mid",
            "print_team_copier_base",
            "boardroom_wall_whiteboard",
            "boardroom_wall_proj_body",
            "reception_badge_body",
            "pantry_disp_body",
        } <= ids
        assert set(recipe["chair_impulses_Ns"]) == {
            p.prop_id
            for p in world.props
            if p.category == "chair" and p.physics_mode == "dynamic_pushable"
        }


def test_office_seeded_transfer():
    from sillage.worldgen.templates.variation import sample

    office = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/m4/W03.yaml").read_text()
    )
    ws_origins, br_origins = [], []
    for seed in range(5):
        recipe, log = sample(office, seed)
        assert sample(office, seed) == (recipe, log)
        ws = recipe["groups"]["workstations"]
        br = recipe["groups"]["boardroom"]
        ws_origins.append(tuple(ws["origin"]))
        br_origins.append(tuple(br["origin"]))
        ws_cfg, br_cfg = office["reuse"]["targets"]
        for key, row in (ws["items"] | ws["used"]).items():
            if key.startswith("seat"):
                assert (
                    ws["origin"][0] + row[1][0] - row[2][0] / 2
                    >= 0.0 + ws_cfg["passage"] - 1e-6
                )
                assert (
                    ws["origin"][0] + row[1][0] + row[2][0] / 2
                    <= 6.0 - ws_cfg["wall_clearance"] + 1e-6
                )
            if key in ws_cfg["settings"]:
                assert row[1][2] == pytest.approx(
                    ws["items"]["top"][1][2] + ws["items"]["top"][2][2]
                )
        for key, row in (br["items"] | br["used"]).items():
            if key.startswith("seat"):
                assert (
                    br["origin"][0] + row[1][0] - row[2][0] / 2
                    >= 6.0 + br_cfg["passage"] - 1e-6
                )
                assert (
                    br["origin"][0] + row[1][0] + row[2][0] / 2
                    <= 11.6 - br_cfg["wall_clearance"] + 1e-6
                )
            if key in br_cfg["settings"]:
                assert row[1][2] == pytest.approx(
                    br["items"]["top"][1][2] + br["items"]["top"][2][2]
                )
    assert len(set(ws_origins)) == 5
    assert len(set(br_origins)) == 5
    office["reuse"]["targets"][1]["passage"] = 4.5
    with pytest.raises(ValueError, match="No feasible"):
        sample(office, 0)


@pytest.mark.parametrize(
    ("wid", "room_count", "landmarks"),
    [
        (
            "W04",
            5,
            {
                "lab_bench_micro_base",
                "wet_wall_centrifuge_body",
                "lab_bench_pip_base",
                "wet_wall_fh_base",
                "airlock_eyewash_bowl",
                "lab_bench_shelf1",
            },
        ),
        (
            "W05",
            6,
            {
                "racks_sr_b1",
                "racks_jack_pump",
                "packing_wrap_mast",
                "racks_guard_sw",
                "dock_shutter_leaf",
                "racks_tray_rail",
            },
        ),
        (
            "W06",
            7,
            {
                "ward_a_b1_rail_l",
                "ward_a_vm_body",
                "ward_a_iv1_pole",
                "ward_a_headwall",
                "ward_a_call1_body",
                "ward_a_curt_cloth",
            },
        ),
    ],
)
def test_w04_to_w06_pairs_and_reuse(wid, room_count, landmarks):
    from sillage.worldgen.templates.variation import sample

    recipe = yaml.safe_load(
        (Path(__file__).parents[1] / f"configs/m4/{wid}.yaml").read_text()
    )
    normal, used = [
        residence(recipe, lambda category, size: [(0, category, 0, 1)], state)
        for state in ("normal", "cluttered")
    ]
    rooms = normal.structure.rooms
    assert len(rooms) == room_count
    assert {p.room_id for p in normal.props} == {r.room_id for r in rooms}
    assert normal.structure.openings == used.structure.openings
    assert any(
        o.opening_id == recipe["probe_door"] and o.door_mode == "closed_pushable"
        for o in normal.structure.openings
    )
    delta = furnishing_delta(normal, used)
    assert apply_furnishing_delta(normal, delta) == used
    for world in (normal, used):
        ids = {p.prop_id for p in world.props}
        assert landmarks <= ids
        assert set(recipe["chair_impulses_Ns"]) == {
            p.prop_id
            for p in world.props
            if p.category == "chair" and p.physics_mode == "dynamic_pushable"
        }
    origins_seen = []
    for seed in range(5):
        sampled, trace = sample(recipe, seed)
        assert sample(recipe, seed) == (sampled, trace)
        origins_seen.append(
            tuple(tuple(v) for v in trace["origins"].values())
        )
    assert len(set(origins_seen)) == 5
