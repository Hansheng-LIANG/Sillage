from sillage.authoring.world_builder import WorldBuilder
from sillage.specs.world_spec import SmokeDustZoneSpec


def bedrooms():
    for mode in ("base", "edit", "block", "dust"):
        b = WorldBuilder("bedroom_" + mode, 301)
        f = b.add_floor("main")
        f.add_room("sleep", "bedroom", bounds_xy=((0, 0), (6, 6)))
        f.add_room("study", "study", bounds_xy=((6, 0), (12, 6)))
        f.connect(
            "sleep",
            "study",
            (6, 3),
            width_m=1.8,
            door_mode="closed_pushable",
            initial_angle_deg=-45 if mode == "block" else 0,
            opening_id="entry",
            damping=0.6,
        )
        for name, cat, x, y, angle in [
            ("bed", "bed", 1.45, 4.45, 0),
            ("closet", "cabinet", 4.45, 5.25, 0),
            ("desk", "desk", 10.0, 5.0, -1.57),
            ("seat", "office_chair", 10.0, 4.0, -1.57),
        ]:
            b.add_object(
                name,
                "sleep" if x < 6 else "study",
                cat,
                placement="explicit",
                pose_xyz_yaw=(x, y, 0, angle),
            )
        b.add_object(
            "crate",
            "study",
            "cardboard_box",
            placement="explicit",
            pose_xyz_yaw=(8, 3 if mode == "block" else 1, 0, 0),
            physics_mode="dynamic_pushable",
            mass_kg=2,
            attributes=dict(procedural=True, size_xyz=(0.48, 0.48, 0.48)),
        )
        b.add_object(
            "side_cabinet",
            "study",
            "cabinet",
            placement="explicit",
            pose_xyz_yaw=(11.0, 1.0, 0.0, 0.0),
            physics_mode="static",
            attributes=dict(procedural=True, size_xyz=(0.56, 0.50, 0.68)),
        )
        b.add_object(
            "drawer",
            "study",
            "drawer",
            placement="explicit",
            parent_prop_id="side_cabinet",
            pose_xyz_yaw=(11.0, 1.0, 0.68, 0.0),
            physics_mode="dynamic_pushable",
            mass_kg=2,
            attributes=dict(procedural=True, size_xyz=(0.50, 0.45, 0.18), slide_m=0.35),
        )
        b.anchor("spawn", "sleep", (2, 3, 0))
        if mode == "edit":
            b.move_object("bed", (1.45, 1.55, 0, 0))
            b.replace_object(
                "desk",
                "table",
                attributes=dict(
                    procedural=True, component_furniture=True, size_xyz=(0.7, 1.4, 0.77)
                ),
            )
        w = b.build()
        if mode == "dust":
            w.disturbances.lighting.flicker_rooms = ["study"]
            w.disturbances.smoke_dust.append(
                SmokeDustZoneSpec(
                    zone_id="dust", center_xyz=(8, 3, 1), scale_xyz=(3, 3, 2)
                )
            )
        yield w
