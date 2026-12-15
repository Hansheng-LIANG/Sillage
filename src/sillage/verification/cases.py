from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.world_spec import ActorSpec, DisturbanceSpec
from sillage.worldgen.damage.builder import damaged


def pedestrians():
    for i, count in enumerate((1, 1, 3, 5, 1), 1):
        b = WorldBuilder(f"P0{i}", 301)
        f = b.add_floor("level")
        f.add_room("west", bounds_xy=((0, 0), (6, 6)))
        if i > 1:
            f.add_room("east", bounds_xy=((6, 0), (12, 6)))
            f.connect("west", "east", (6, 3), width_m=1.45)
        w = b.build()
        for j in range(count):
            y = 1 + j
            path = [(1, y), (5 if i == 1 else 11, 6 - y)]
            if i == 5:
                path = [(11, 3), (1, 3)]
            elif j % 2:
                path.reverse()
            w.actors.append(
                ActorSpec(
                    actor_id=f"pedestrian_{j:02d}", waypoints_xy=path, speed_mps=1.1
                )
            )
        yield w


def conditions(source):
    for i in range(9):
        w = source.model_copy(deep=True)
        w.meta.world_id = f"D0{i}"
        if i != 8:
            if i != 7:
                w.actors = []
            d = w.disturbances
            if i not in (1, 2):
                d.lighting = DisturbanceSpec().lighting
                d.lighting.hdri_asset = source.disturbances.lighting.hdri_asset
            if i == 1:
                d.lighting.flicker_rooms = []
            if i == 2:
                d.lighting = DisturbanceSpec().lighting
                d.lighting.hdri_asset = source.disturbances.lighting.hdri_asset
                d.lighting.flicker_rooms = list(
                    source.disturbances.lighting.flicker_rooms
                )
            if i != 3:
                d.smoke_dust = []
            d.occlusions = [
                o for o in d.occlusions if i == 4 and o.kind == "lens_smudge"
            ]
            d.physics_forces = [
                e
                for e in d.physics_forces
                if (i == 5 and e.kind == "base_impulse")
                or (i == 6 and e.kind == "friction_patch")
            ]
        yield w


def branches():
    b = WorldBuilder("affected_office", 42)
    f = b.add_floor("main")
    f.add_room("entry", bounds_xy=((0, 0), (6, 5)))
    f.add_room("office", "office", bounds_xy=((6, 0), (12, 5)))
    f.connect("entry", "office", (6, 2.5), width_m=1.6)
    b.add_object(
        "workstation",
        "office",
        "desk",
        placement="explicit",
        pose_xyz_yaw=(10.0, 4.0, 0.0, 0.0),
    )
    b.add_object(
        "storage",
        "office",
        "cabinet",
        placement="explicit",
        pose_xyz_yaw=(11.0, 1.0, 0.0, 0.0),
    )
    for level in ("intact", "light", "medium", "heavy"):
        yield damaged(b.build(), level, "door_0")


def robot_courses():
    b = WorldBuilder("R04_steps", 301)
    f = b.add_floor("level", height=3.6)
    for key, x, width, z in [
        ("low", 0, 6, 0.0),
        ("upper", 6, 4, 0.6),
        ("exit", 10, 6, 0.0),
    ]:
        f.add_room(key, bounds_xy=((x, 0), (x + width, 4)), elevation_z=z)
    for name, room, start, end in [("up", "low", 4.74, 6), ("down", "exit", 11.26, 10)]:
        b.transition(
            transition_id=name,
            from_room=room,
            to_room="upper",
            start_xy=(start, 2),
            end_xy=(end, 2),
            num_steps=3,
            width_m=1.95,
            step_height_m=0.2,
        )
    yield b.build()
    b = WorldBuilder("R05_box_door", 301)
    f = b.add_floor("level")
    f.add_room("entry", bounds_xy=((0, 0), (6, 5)))
    f.add_room("office", bounds_xy=((6, 0), (11, 5)))
    f.connect(
        "entry",
        "office",
        (6, 2.5),
        width_m=1.8,
        door_mode="closed_pushable",
        damping=0.6,
    )
    b.add_object(
        "parcel",
        "entry",
        "cardboard_box",
        placement="explicit",
        pose_xyz_yaw=(3.6, 2.7, 0.0, 0.25),
        mass_kg=1.0,
        physics_mode="dynamic_pushable",
    )
    yield b.build()
