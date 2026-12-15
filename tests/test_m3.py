import math
from types import SimpleNamespace
import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from sillage.assets.registry import AssetRegistry, AssetEntry
from sillage.authoring.world_builder import WorldBuilder
from sillage.recorder.stream_writer import Streams
from sillage.recorder.replay import frames, validate
from sillage.runtime.disturbances.smoke_dust import SmokeDustController
from sillage.runtime.events.scheduler import Scheduler, Effect
from sillage.runtime.sensors import world_rays
from sillage.specs.scenario import ScenarioSpec
from sillage.specs.world_spec import WorldSpec, SmokeDustZoneSpec
from sillage.verification.audit import audit
from sillage.verification.cases import branches, pedestrians
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.navigation.occupancy import Grid
from sillage.worldgen.archetypes import indoor_set
from sillage.runtime.waypoints import build_default_waypoints


def test_legacy_and_no_overwrite(tmp_path):
    spec = WorldSpec.from_yaml("configs/default_indoor_demo.yaml")
    compile_indoor_world(spec, AssetRegistry([]), tmp_path)
    assert audit(tmp_path)["passed"]
    with pytest.raises(FileExistsError):
        compile_indoor_world(spec, AssetRegistry([]), tmp_path)


def test_disconnected_components(tmp_path):
    b = WorldBuilder()
    f = b.add_floor("main")
    for i in range(4):
        f.add_room(f"r{i}", bounds_xy=((i * 5, 0), (i * 5 + 5, 5)))
    for i in (0, 2):
        f.connect(f"r{i}", f"r{i + 1}", (i * 5 + 5, 2))
    w = b.build()
    manifest = compile_indoor_world(w, AssetRegistry([]), tmp_path)
    assert manifest.verification.connectivity_ratio == 0.5
    with pytest.raises(ValueError):
        build_default_waypoints(w)


def test_source_rigid_and_oversized_collider(tmp_path):
    p = tmp_path / "import.usda"
    stage = Usd.Stage.CreateNew(str(p))
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    joint = UsdPhysics.FixedJoint.Define(stage, "/Asset/SourceJoint")
    joint.CreateJointEnabledAttr(True)
    UsdGeom.Cube.Define(stage, "/Asset/Mesh").CreateSizeAttr(1.0)
    guide = UsdGeom.Cube.Define(stage, "/Asset/Collider")
    guide.CreatePurposeAttr("guide")
    guide.CreateSizeAttr(79.0)
    UsdPhysics.CollisionAPI.Apply(guide.GetPrim())
    stage.GetRootLayer().Save()
    b = WorldBuilder()
    b.add_floor("main").add_room("office", bounds_xy=((0, 0), (6, 5)))
    b.add_object("bin", "office", "box", asset_id="asset")
    m = compile_indoor_world(
        b.build(),
        AssetRegistry([AssetEntry("asset", "test", "box", str(p))]),
        tmp_path / "w",
    )
    assert m.objects[0].attributes["collision_replacement"]
    assert audit(tmp_path / "w")["passed"]
    assert root.HasAPI(UsdPhysics.RigidBodyAPI)
    assert joint.GetJointEnabledAttr().Get()
    built = Usd.Stage.Open(str(tmp_path / "w" / "world.usda"))
    assert not any(p.IsA(UsdPhysics.Joint) for p in built.Traverse())
    assert not built.GetPrimAtPath(
        m.objects[0].prim_path + "/Normalize/Asset/SourceJoint"
    ).IsActive()
    assert np.load(tmp_path / "w/walkable_0.npz")["free"].any()


def test_paths_and_rubble(tmp_path):
    for w in [*branches(), *pedestrians()]:
        folder = tmp_path / w.meta.world_id
        compile_indoor_world(w, AssetRegistry([]), folder)
        stage = Usd.Stage.Open(str(folder / "world.usda"))
        grid = Grid(stage, 0)
        if w.meta.world_id.endswith("heavy"):
            assert grid.path((2, 2), (9, 2)) == []
        if w.meta.world_id.endswith("intact"):
            assert grid.path((2, 2), (9, 2))
        for person in WorldSpec.from_yaml(folder / "world_spec.yaml").actors:
            pts = person.waypoints_xy
            assert len(pts) >= 2
            assert all(grid.clear(u, v) for u, v in zip(pts, pts[1:]))


def test_density():
    specs = iter(indoor_set())
    for normal, dense in zip(specs, specs):
        from collections import Counter
        from sillage.verification.audit import group_deficits

        for world in (normal, dense):
            for room in world.structure.rooms:
                counts = Counter(
                    p.category for p in world.props if p.room_id == room.room_id
                )
                assert not group_deficits(room.room_type, counts), (
                    world.meta.world_id,
                    room.room_id,
                    counts,
                )
        assert len(dense.props) > len(normal.props)
        assert [r.bounds_xy for r in dense.structure.rooms] == [
            r.bounds_xy for r in normal.structure.rooms
        ]


def test_events():
    s = Scheduler(
        ScenarioSpec(
            name="test",
            events=[
                dict(
                    event_id="a",
                    action="light",
                    value=0,
                    target="lamp",
                    trigger="enter",
                    condition="office",
                    duration=0.2,
                ),
                dict(
                    event_id="b",
                    action="light",
                    value=1,
                    target="lamp",
                    trigger="after",
                    condition="a",
                    duration=0.1,
                ),
            ],
        )
    )
    log = []

    def apply(e):
        log.append(e.event_id)
        return Effect(lambda: log.append("undo"), e.value)

    for t in [0, 0.1, 0.2, 0.3, 0.4]:
        s.step(t, {"enter": ["office"]}, apply)
    assert log == ["a", "undo", "b", "undo"]


def test_smoke_ray_length():
    zone = SmokeDustZoneSpec(
        zone_id="zone",
        center_xyz=(0, 0, 4),
        scale_xyz=(2, 2, 2),
        density=0.5,
        depth_beta=0.4,
    )
    smoke = SmokeDustController(
        SimpleNamespace(disturbances=SimpleNamespace(smoke_dust=[zone]))
    )
    rays = world_rays((1, 2), np.eye(3), [1, 0, 0, 0])
    depth = np.array([[6, 6]], np.float32)
    optical, active = smoke.optical_depth(depth, (0, 0, 0), rays)
    assert active and np.allclose(optical, [[0.4, 0]])
    assert not smoke.optical_depth(depth / 3, (0, 0, 0), rays)[1]


def test_synchronized_io(tmp_path):
    s = Streams(tmp_path, {})
    for i in range(1, 7):
        s.append("policy", i, cmd=[i])
        if i % 2 == 0:
            s.append("camera", i, depth=np.array([[i, np.nan]], np.float32))
    with pytest.raises(ValueError):
        s.append("camera", 6, depth=np.zeros((1, 2), np.float32))
    s.close()
    file = tmp_path / "streams.h5"
    assert validate(file)["camera"] == 3
    for policy, cam in frames(file):
        assert policy["cmd"][0] == cam["depth"][0, 0]
        assert np.isnan(cam["depth"][0, 1])


def test_scenario_keeps_structure_and_authored_route(tmp_path):
    w = next(pedestrians())
    w.actors[0].waypoints_xy = [(1, 1), (4, 1), (4, 5)]
    parent = tmp_path / "parent"
    child = tmp_path / "variant"
    registry = AssetRegistry([])
    compile_indoor_world(w, registry, parent)
    assert (4, 1) in WorldSpec.from_yaml(parent / "world_spec.yaml").actors[
        0
    ].waypoints_xy
    scenario = ScenarioSpec(name="empty", actors=[])
    scenario.compile(parent, registry, child)
    for key in ("01", "02"):
        assert (
            next(parent.glob(key + "*")).read_bytes()
            == next(child.glob(key + "*")).read_bytes()
        )
    assert not WorldSpec.from_yaml(child / "world_spec.yaml").actors
    assert audit(child)["passed"]


def test_corner_stairs_and_invalid_aperture(tmp_path):
    w = WorldBuilder()
    w.add_floor("base").add_room("a", bounds_xy=((0, 0), (9, 9)))
    upper = w.add_floor("up", elevation_z=3.4)
    upper.add_room("b", bounds_xy=((0, 0), (9, 9)))
    w.transition(
        transition_id="corner",
        from_room="a",
        to_room="b",
        start_xy=(2.7, 2),
        end_xy=(7, 6.3),
        floor_cutout_xy=((2, 2), (7, 7)),
        stair_shape="L_landing",
        num_steps=17,
    )
    spec = w.build()
    compile_indoor_world(spec, AssetRegistry([]), tmp_path)
    assert audit(tmp_path)["passed"]
    assert len(build_default_waypoints(spec)[1]) == 4
    upper.connect("b", "exterior", (3, 3))
    with pytest.raises(ValueError):
        w.build()


def test_blocked_final_approach(tmp_path):
    from sillage.runtime.waypoints import route_from_bundle

    b = WorldBuilder()
    f = b.add_floor("ground")
    f.add_room("a", bounds_xy=((0, 0), (6, 6)))
    f.add_room("b", bounds_xy=((6, 0), (12, 6)))
    f.connect("a", "b", (6, 3))
    b.add_object(
        "furniture",
        "b",
        "chair",
        placement="explicit",
        pose_xyz_yaw=(7.7, 3, 0, 0),
        attributes=dict(procedural=True, size_xyz=(0.5, 1.3, 0.65)),
    )
    spec = b.build()
    compile_indoor_world(spec, AssetRegistry([]), tmp_path)
    _, base = build_default_waypoints(spec)
    _, planned = route_from_bundle(spec, tmp_path)
    g = Grid.load(tmp_path / "walkable_0.npz")
    assert planned[-1] == base[-1] and not g.clear(*base[-2:])
    assert all(g.clear(a, b) for a, b in zip(planned, planned[1:]))


def test_moving_camera_detection():
    from sillage.verification.recording import calibration_error

    poses = np.array([[0.0, 0, 0, 1, 0, 0, 0], [3, 0, 1, 0, 0, 0, 1]])
    views = np.array([[0.34, 0, 0.13], [2.66, 0, 1.13]])
    assert calibration_error(poses, views) < 1e-6
    assert calibration_error(poses, np.repeat(views[:1], 2, axis=0)) > 2


def test_queue_crosses_narrow_portal(tmp_path):
    from sillage.runtime.actors.manager import ActorManager

    spec = list(pedestrians())[3]
    compile_indoor_world(spec, AssetRegistry([]), tmp_path)
    manager = ActorManager(WorldSpec.from_yaml(tmp_path / "world_spec.yaml"))
    stage = Usd.Stage.Open(str(tmp_path / "world.usda"))
    manager.grids[0] = Grid(stage, 0)
    origins = {k: s.x for k, s in manager._states.items()}
    crossed = set()
    for i in range(1, 601):
        manager.step_actors(stage, i / 30)
        for key, s in manager._states.items():
            if abs(s.x - origins[key]) > 8:
                crossed.add(key)
            assert manager.telemetry[key]["nearest_person_m"] >= 0.48
    assert crossed == set(origins)


def test_fixture_joints_and_proxy_queries(tmp_path):
    from sillage.verification.physical_cases import fixture
    from sillage.verification.audit import colliders

    compile_indoor_world(fixture(), AssetRegistry([]), tmp_path)
    stage = Usd.Stage.Open(str(tmp_path / "world.usda"))
    assert len(list(colliders(stage.GetPrimAtPath("/World/Props/table")))) == 5
    assert UsdPhysics.PrismaticJoint(
        stage.GetPrimAtPath("/World/Props/drawer_slide")
    ).GetUpperLimitAttr().Get() == pytest.approx(0.35)


def test_light_group_and_restoration(tmp_path):
    from sillage.runtime.world_env import WorldEnv
    from sillage.runtime.disturbances.lighting import (
        LightingDisturbanceController,
    )

    b = WorldBuilder()
    b.add_floor("floor").add_room("room", bounds_xy=((0, 0), (15, 4)))
    b.meta.tags.append("auto_resolve")
    spec = b.build()
    compile_indoor_world(spec, AssetRegistry([]), tmp_path)
    scenario = ScenarioSpec(
        name="loss",
        events=[
            dict(
                event_id="off",
                action="light",
                target="room",
                duration=2,
                fade_seconds=1,
                value=0,
            )
        ],
    )
    env = WorldEnv(tmp_path, scenario=scenario)
    env.engine = SimpleNamespace(lighting=LightingDisturbanceController(spec))
    env.stage = Usd.Stage.Open(str(tmp_path / "world.usda"))
    manager = Scheduler(scenario)
    intensity = env.stage.GetPrimAtPath(
        "/World/Disturbances/Lights/RoomLight_room_panel_1_0"
    ).GetAttribute("inputs:intensity")
    before = intensity.Get()
    for t, ratio in [(0, 1), (0.5, 0.5), (1, 0), (2, 1)]:
        manager.step(t, {}, env.apply_event)
        assert intensity.Get() == pytest.approx(before * ratio)


def test_robot_stairs_both_directions(tmp_path):
    from sillage.verification.cases import robot_courses

    steps = next(robot_courses())
    compile_indoor_world(steps, AssetRegistry([]), tmp_path)
    from sillage.queries.world import WorldQueries

    stage = Usd.Stage.Open(str(tmp_path / "world.usda"))
    query = WorldQueries(SimpleNamespace(directory=tmp_path, stage=stage, adapter=None))
    assert [
        query.floor_height(x, 2) for x in (2, 4.95, 5.37, 5.79, 8, 10.63, 14)
    ] == pytest.approx([0, 0.2, 0.4, 0.6, 0.6, 0.4, 0], abs=1e-5)
    assert query.floor_height(5.37, 2, 0.25) == pytest.approx(0, abs=1e-5)
    _, points = build_default_waypoints(steps)
    assert [x for x, _ in points] == sorted(x for x, _ in points)
    assert audit(tmp_path)["passed"]


def test_effects_across_midpoint():
    scenario = ScenarioSpec(
        name="fade",
        events=[
            dict(
                event_id="off",
                action="light",
                target="main",
                at=1,
                value=0,
                duration=3,
                fade_seconds=2,
            )
        ],
    )
    source = Scheduler(scenario)
    values = []

    def apply(event, start=1):
        def update(t):
            values.append((start, t))
            return t

        return Effect(lambda: values.append("undo"), 0, update)

    source.step(1, {}, apply)
    saved = source.overrides()
    target = Scheduler(scenario)
    target.resume(saved, apply, 2.25)
    assert values[-1] == (1.0, 1.25)
    target.step(4, {}, apply)
    assert values[-1] == "undo" and not target.active


def test_pedestrian_rejoins_route_after_yield(tmp_path):
    from sillage.runtime.actors.manager import ActorManager

    compile_indoor_world(list(pedestrians())[4], AssetRegistry([]), tmp_path)
    manager = ActorManager(WorldSpec.from_yaml(tmp_path / "world_spec.yaml"))
    stage = Usd.Stage.Open(str(tmp_path / "world.usda"))
    manager.grids[0] = Grid(stage, 0)
    gap, west = 12.0, 12.0
    for i in range(1, 1001):
        robot = (min(9.0, 1.92 + i * 0.65 / 50), 3.0, 0.4)
        manager.step_actors(stage, i / 50, robot, (0.65, 0))
        state = next(iter(manager._states.values()))
        gap = min(gap, math.hypot(state.x - robot[0], state.y - robot[1]))
        west = min(west, state.x)
    assert gap > 0.8 and west < 1.25


def test_arrival_opens_hinge_and_removes_barrier(tmp_path):
    from sillage.verification.automatic import world, scenario
    from sillage.runtime.world_env import WorldEnv
    from sillage.runtime.actors.manager import ActorManager

    spec = world()
    compile_indoor_world(spec, AssetRegistry([]), tmp_path)
    stage = Usd.Stage.Open(str(tmp_path / "world.usda"))
    manager = ActorManager(WorldSpec.from_yaml(tmp_path / "world_spec.yaml"))
    manager.grids[0] = Grid(stage, 0, ignore_doors=manager.automatic)
    for i in range(1, 301):
        manager.step_actors(stage, i / 50)
    assert manager._states["visitor"].x < 6
    env = WorldEnv(tmp_path, scenario=scenario())
    env.stage = stage
    env.engine = SimpleNamespace(actors=manager, step_sim=lambda *a: [])
    env.sim = SimpleNamespace(step=lambda **kw: None)
    env.scheduler = Scheduler(env.scenario)
    env.step()
    assert env.scheduler.log[0]["id"] == "open"
    barrier = stage.GetPrimAtPath("/World/Props/barrier").GetAttribute(
        "xformOp:translate"
    )
    for tick in range(10 * 60):
        env.step()
    assert barrier.Get()[1] == pytest.approx(3)
    for tick in range(60):
        env.step()
    assert barrier.Get()[1] == pytest.approx(1)


def test_track1_floor_height_polygon_and_atomic_streams(tmp_path):
    from sillage.queries.world import WorldQueries

    w = WorldBuilder("poly_cutout", seed=7)
    f0 = w.add_floor("f0")
    f0.add_room("lshape", polygon=[(0, 0), (8, 0), (8, 4), (4, 4), (4, 8), (0, 8)])
    f1 = w.add_floor("f1", elevation_z=3.4)
    f1.add_room("upper", bounds_xy=((0, 0), (8, 8)))
    w.transition(
        transition_id="u_stair",
        from_room="lshape",
        to_room="upper",
        start_xy=(2.0, 2.0),
        end_xy=(6.0, 2.0),
        floor_cutout_xy=((1.0, 1.5), (4.5, 3.8)),
        stair_shape="U_landing",
        num_steps=17,
    )
    compile_indoor_world(w.build(), AssetRegistry([]), tmp_path / "w")
    stage = Usd.Stage.Open(str(tmp_path / "w/world.usda"))
    q = WorldQueries(
        SimpleNamespace(
            directory=tmp_path / "w",
            stage=stage,
            adapter=None,
            spec=WorldSpec.from_yaml(tmp_path / "w/world_spec.yaml"),
        )
    )
    assert q.floor_height(2.0, 6.0) == pytest.approx(3.4, abs=1e-4)
    assert q.floor_height(2.0, 6.0, below=1.0) == pytest.approx(0.0, abs=1e-4)
    assert q.room_at(2.0, 6.0, 0.2) == "lshape"
    assert q.room_at(2.0, 6.0, 3.6) == "upper"
    assert q.room_at(6.0, 6.0, 0.2) is None

    # Atomic Streams.append: a schema mismatch on a later field must not resize earlier fields
    s = Streams(tmp_path / "io", {})
    s.append("policy", 1, a=np.array([1.0], np.float32), b=np.array([2.0], np.float32))
    with pytest.raises(ValueError):
        s.append("policy", 2, a=np.array([3.0], np.float32), b=np.array([4.0, 5.0], np.float32))
    assert len(s.file["policy"]["a"]) == 1
    assert len(s.file["policy"]["tick"]) == 1
    s.close()


def test_track2_edit_stability_overlap_and_registry(tmp_path):
    from sillage.verification.dorm import bedrooms

    # Registry: outdoor HDRI preference, civilian people without replacement, specific-first aliases
    reg = AssetRegistry(
        [
            AssetEntry("polyhaven/artist_workshop_2k.exr", "polyhaven_hdri", "hdri", "/tmp/w.exr"),
            AssetEntry("polyhaven/kloppenheim_06_puresky_2k.exr", "polyhaven_hdri", "hdri", "/tmp/sky.exr"),
            AssetEntry("isaac_people/male_adult_construction_03", "isaac_people", "person", "/tmp/c.usd", extra={"role": "worker"}),
            AssetEntry("isaac_people/F_Business_02", "isaac_people", "person", "/tmp/a.usd", extra={"role": "business"}),
            AssetEntry("isaac_people/F_Medical_01", "isaac_people", "person", "/tmp/b.usd", extra={"role": "medical"}),
            AssetEntry("grscenes_home/chair/c1", "grscenes_home", "chair", "/tmp/c1.usd"),
            AssetEntry("grscenes_commercial/office_chair/oc1", "grscenes_commercial", "office_chair", "/tmp/oc1.usd"),
        ]
    )
    assert reg.find_hdri(None).asset_id == "polyhaven/kloppenheim_06_puresky_2k.exr"
    assert reg.find_prop("office_chair").asset_id == "grscenes_commercial/office_chair/oc1"
    p1 = reg.find_person(rng=__import__("random").Random(1))
    p2 = reg.find_person(rng=__import__("random").Random(1), exclude_ids={p1.asset_id})
    assert p1.asset_id != p2.asset_id and "construction" not in p1.asset_id and "construction" not in p2.asset_id

    # Dorm base & edit compile cleanly without overlap
    specs = {w.meta.world_id: w for w in bedrooms()}
    m_base = compile_indoor_world(specs["bedroom_base"], AssetRegistry([]), tmp_path / "base")
    m_edit = compile_indoor_world(specs["bedroom_edit"], AssetRegistry([]), tmp_path / "edit")
    seat_base = next(o for o in m_base.objects if o.object_id == "seat")
    seat_edit = next(o for o in m_edit.objects if o.object_id == "seat")
    assert seat_base.pose_xyz == seat_edit.pose_xyz
    assert seat_base.asset_id == seat_edit.asset_id

    # Explicit overlap must fail fast
    bad = WorldBuilder("overlap", seed=1)
    bad.add_floor("f").add_room("r", bounds_xy=((0, 0), (6, 6)))
    bad.add_object("a", "r", "cardboard_box", placement="explicit", pose_xyz_yaw=(2, 2, 0, 0), attributes=dict(procedural=True, size_xyz=(1, 1, 1)))
    bad.add_object("b", "r", "cardboard_box", placement="explicit", pose_xyz_yaw=(2.2, 2, 0, 0), attributes=dict(procedural=True, size_xyz=(1, 1, 1)))
    with pytest.raises(ValueError, match="Explicit prop overlap"):
        compile_indoor_world(bad.build(), AssetRegistry([]), tmp_path / "bad")


def test_track3_and_track4_lighting_smoke_and_damage(tmp_path):
    from sillage.runtime.disturbances.lighting import LightingDisturbanceController
    from sillage.worldgen.damage.builder import damaged

    # Sun at azimuth 0 deg -> facing yaw=0 looks INTO sun (glare=True), facing pi looks away (glare=False)
    b = WorldBuilder("sun_test", seed=1)
    f = b.add_floor("f")
    f.add_room("r", bounds_xy=((0, 0), (6, 6)))
    f.connect("r", "exterior", (6, 3), width_m=2.0)
    spec = b.build()
    spec.disturbances.lighting.sun_azimuth_deg = 0.0
    spec.disturbances.lighting.sun_elevation_deg = 12.0
    spec.disturbances.lighting.sun_intensity = 3500.0
    lit = LightingDisturbanceController(spec)
    img = np.full((32, 32, 3), 80, dtype=np.uint8)
    _, glare_facing = lit.apply_fpv_glare(img, 0.0, camera_xyz=(2.0, 3.0, 0.5))
    _, glare_away = lit.apply_fpv_glare(img, math.pi, camera_xyz=(2.0, 3.0, 0.5))
    assert glare_facing and not glare_away

    # Smoke RGB haze applies to NaN depth pixels behind a smoke zone without leaving un-fogged holes
    zone = SmokeDustZoneSpec(zone_id="z", center_xyz=(0, 0, 4), scale_xyz=(2, 2, 2), density=0.8, depth_beta=0.6)
    smoke = SmokeDustController(SimpleNamespace(disturbances=SimpleNamespace(smoke_dust=[zone])))
    rays = world_rays((1, 2), np.eye(3), [1, 0, 0, 0])
    rgb_in = np.zeros((1, 2, 3), np.uint8)
    dep_in = np.array([[np.nan, 6.0]], np.float32)
    rgb_out, dep_out, active = smoke.apply_rgbd(rgb_in, dep_in, (0, 0, 0), rays)
    assert active and rgb_out[0, 0].mean() > 50 and np.isnan(dep_out[0, 0])

    # Damage builder with topple_furniture & step-over vs conservative Grid clearance
    src = WorldBuilder("dmg_src", seed=5)
    fl = src.add_floor("f")
    fl.add_room("a", bounds_xy=((0, 0), (5, 4)))
    fl.add_room("b", bounds_xy=((5, 0), (10, 4)))
    fl.connect("a", "b", (5, 2), width_m=1.5, opening_id="mid")
    src.add_object("chair_1", "a", "chair", placement="explicit", pose_xyz_yaw=(1.5, 2.0, 0, 0), attributes=dict(procedural=True, size_xyz=(0.5, 0.5, 0.8)))
    heavy = damaged(src.build(), "heavy", "mid", topple_furniture=True)
    assert any(p.attributes.get("tilt_deg") for p in heavy.props)
    assert any(p.attributes.get("material_hint") == "concrete_rubble" for p in heavy.props)
    compile_indoor_world(heavy, AssetRegistry([]), tmp_path / "heavy")
    st = Usd.Stage.Open(str(tmp_path / "heavy/world.usda"))
    g_cons = Grid(st, 0, step_height_m=0.015)
    g_leg = Grid(st, 0, step_height_m=0.14)
    assert g_leg.free.sum() >= g_cons.free.sum()
    assert g_cons.path((1.5, 1.0), (8.0, 2.0)) == []
