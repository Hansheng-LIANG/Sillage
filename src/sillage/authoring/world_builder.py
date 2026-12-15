from sillage.specs.structure import FloorSpec, check_polygon
from sillage.specs.world_spec import (
    WorldMeta,
    WorldSpec,
    StructureSpec,
    RoomSpec,
    OpeningSpec,
    ElevationTransitionSpec,
    PropSpec,
)


class FloorBuilder:
    def __init__(self, world, index):
        self.world = world
        self.index = index

    def add_room(
        self, room_id, room_type="room", *, bounds_xy=None, polygon=None, **kwargs
    ):
        if polygon:
            (x, u), (y, v) = check_polygon([tuple(p) for p in polygon])
            bounds_xy = ((x, y), (u, v))
        floor = self.world.structure.floors[self.index]
        room = RoomSpec(
            room_id=room_id,
            room_type=room_type,
            bounds_xy=bounds_xy,
            polygon=polygon,
            floor_index=self.index,
            elevation_z=kwargs.pop("elevation_z", floor.elevation_z),
            ceiling_height=kwargs.pop("ceiling_height", floor.height),
            **kwargs,
        )
        self.world.structure.rooms.append(room)
        return room

    def connect(self, a, b, center_xy, width_m=1.4, **kw):
        st = self.world.structure
        op = OpeningSpec(
            opening_id=kw.pop("opening_id", f"door_{len(st.openings)}"),
            connects=(a, b),
            center_xy=center_xy,
            width_m=width_m,
            **kw,
        )
        st.openings.append(op)
        return op

    def window(self, room_id, center_xy, width_m=1.6, height_m=1.4, **kw):
        st = self.world.structure
        oid = kw.pop("opening_id", None) or f"window_{room_id}_{len(st.openings)}"
        return self.connect(
            room_id,
            "exterior",
            center_xy,
            width_m=width_m,
            height_m=height_m,
            door_mode="none",
            opening_id=oid,
            **kw,
        )


class WorldBuilder:
    def __init__(self, world_id="custom", seed=0):
        self.meta = WorldMeta(
            world_id=world_id,
            seed=seed,
            schema_version="0.3.0",
            building_archetype="custom",
        )
        self.structure = StructureSpec()
        self.props = []
        self.actors = []

    def add_floor(self, floor_id, height=3.2, elevation_z=None):
        floors = self.structure.floors
        if elevation_z is None:
            elevation_z = (
                floors[-1].elevation_z + floors[-1].height + 0.16 if floors else 0
            )
        floors.append(
            FloorSpec(floor_id=floor_id, height=height, elevation_z=elevation_z)
        )
        return FloorBuilder(self, len(floors) - 1)

    def add_object(self, prop_id, room_id, category, **kw):
        self.props.append(
            PropSpec(prop_id=prop_id, room_id=room_id, category=category, **kw)
        )

    def move_object(self, key, pose):
        import math
        from sillage.specs.structure import contains
        from sillage.worldgen.compiler.geometry import outline

        item = next((o for o in self.props if o.prop_id == key), None)
        if item is None:
            raise KeyError(key)
        if item.attributes.get("locked") or item.placement != "explicit":
            raise ValueError(f"Cannot move {key}")
        candidate = PropSpec.model_validate({**item.model_dump(), "pose_xyz_yaw": pose})
        x, y, z, yaw = candidate.pose_xyz_yaw
        room = next(r for r in self.structure.rooms if r.room_id == item.room_id)
        if not (
            contains(outline(room), x, y)
            and math.isfinite(z)
            and math.isfinite(yaw)
            and room.elevation_z - 0.05 <= z <= room.elevation_z + room.ceiling_height
        ):
            raise ValueError(f"{key} outside {item.room_id}")
        for door in self.structure.openings:
            if (
                item.room_id in door.connects
                and math.dist((x, y), door.center_xy) < door.width_m / 2
            ):
                raise ValueError(f"{key} blocks {door.opening_id}")
        item.pose_xyz_yaw = candidate.pose_xyz_yaw
        return self

    def replace_object(self, key, category, *, asset_id=None, attributes=None):
        item = next((o for o in self.props if o.prop_id == key), None)
        if item is None:
            raise KeyError(key)
        if item.attributes.get("locked"):
            raise ValueError(f"Cannot replace {key}")
        merged_attrs = dict(attributes or {})
        if item.attributes.get("generated") and "generated" not in merged_attrs:
            merged_attrs["generated"] = True
        self.props[self.props.index(item)] = PropSpec.model_validate(
            {
                **item.model_dump(),
                "category": category,
                "asset_id": asset_id,
                "attributes": merged_attrs,
            }
        )
        return self

    def lock_object(self, key):
        item = next((o for o in self.props if o.prop_id == key), None)
        if item is None:
            raise KeyError(key)
        if not item.attributes.get("locked"):
            self.move_object(key, item.pose_xyz_yaw)
            item.attributes["locked"] = True
        return self

    def transition(self, **kwargs):
        self.structure.elevation_transitions.append(ElevationTransitionSpec(**kwargs))

    def build(self):
        self.meta.num_floors = len(self.structure.floors)
        return WorldSpec(
            meta=self.meta,
            structure=self.structure,
            props=self.props,
            actors=self.actors,
        ).model_copy(deep=True)

    def compile(self, registry, directory):
        from sillage.worldgen.indoor_compiler import compile_indoor_world

        return compile_indoor_world(self.build(), registry, directory)

    def add_actor(self, actor_id, points, **kwargs):
        from sillage.specs.world_spec import ActorSpec

        actor = ActorSpec(actor_id=actor_id, waypoints_xy=points, **kwargs)
        self.actors.append(actor)
        return actor

    def anchor(self, anchor_id, room_id, xyz, yaw=0.0):
        from sillage.specs.structure import AnchorSpec

        item = AnchorSpec(anchor_id=anchor_id, room_id=room_id, xyz=xyz, yaw=yaw)
        self.structure.anchors.append(item)
        return item

    def region(self, region_id, bounds_xy, z_range, floor_index=0):
        from sillage.specs.structure import RegionSpec

        region = RegionSpec(
            region_id=region_id,
            bounds_xy=bounds_xy,
            z_range=z_range,
            floor_index=floor_index,
        )
        self.structure.regions.append(region)
        return region

    def furnish(self, rooms=None):
        """Fill selected empty rooms while keeping user-authored furniture fixed."""
        from sillage.worldgen.room_furnisher import furnish_rooms_with_groups

        occupied = {p.room_id for p in self.props}
        selected = (
            set(rooms)
            if rooms is not None
            else {r.room_id for r in self.structure.rooms} - occupied
        )
        if selected & occupied:
            raise ValueError("Choose empty rooms for automatic furnishing")
        group = [r for r in self.structure.rooms if r.room_id in selected]
        if len(group) != len(selected):
            raise ValueError("Unknown room")
        if not selected:
            return self
        props, _ = furnish_rooms_with_groups(
            group,
            self.structure.openings,
            self.structure.elevation_transitions,
            seed=self.meta.seed,
            theme=self.meta.theme,
        )
        existing_ids = {p.prop_id for p in self.props}
        for prop in props:
            base_id = prop.prop_id
            suffix = 1
            while prop.prop_id in existing_ids:
                prop.prop_id = f"{base_id}_{suffix}"
                suffix += 1
            existing_ids.add(prop.prop_id)
            prop.attributes["generated"] = True
        self.props.extend(props)
        if "auto_resolve" not in self.meta.tags:
            self.meta.tags.append("auto_resolve")
        return self
