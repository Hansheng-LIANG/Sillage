"""Compose housing from local furniture groups and measured registry candidates."""

import json
import math
from collections import defaultdict
from functools import lru_cache

from sillage.authoring.world_builder import WorldBuilder


def catalog(audit, extra_assets_dir=None):
    candidates = defaultdict(list)
    for file in sorted(audit.glob("part*.jsonl")):
        for line in file.open():
            row = json.loads(line)
            if row["status"] == "bounded" and row["source"].startswith("grscenes"):
                candidates[row["category"]].append((row["id"], row["dims"]))
    if extra_assets_dir is not None:
        from pathlib import Path

        ed = Path(extra_assets_dir)
        if ed.exists():
            for meta_file in sorted(ed.rglob("asset_meta.json")):
                try:
                    m = json.loads(meta_file.read_text(encoding="utf-8"))
                    dims = m.get("extra", {}).get("size_xyz_m")
                    if dims and len(dims) == 3 and all(float(v) > 1e-3 for v in dims):
                        candidates[m["category"]].append((m["asset_id"], [float(v) for v in dims]))
                except Exception:
                    continue

    @lru_cache(None)
    def ranked(category, box):
        options = []
        for key, size in candidates[category]:
            for turn, axes in enumerate((size, (size[1], size[0], size[2]))):
                ratios = [a / b for a, b in zip(axes, box)]
                score = sum(abs(math.log(v)) for v in ratios)
                options.append((score, key, turn, 1 / max(ratios)))
        return sorted(options)

    return ranked


def residence(recipe, choose, state):
    if state not in ("normal", "cluttered"):
        raise ValueError(state)
    w = WorldBuilder(recipe["id"] + "_" + state, recipe["seed"])
    if "template" in recipe:
        return apartment(w, recipe, choose, state)
    w.meta.building_archetype = "dormitory"
    w.meta.theme = recipe["style"]
    fl = w.add_floor("main", height=recipe["height"])
    light = recipe["styles"][w.meta.theme]
    for key, r in recipe["rooms"].items():
        fl.add_room(
            key,
            r["type"],
            polygon=r["polygon"],
            density=state,
            wall_material="polyhaven/" + r["wall"],
            floor_material="polyhaven/" + r["floor"],
            attributes={"lighting": light},
        )
    for oid, (a, b, xy, width, mode) in recipe["openings"].items():
        fl.connect(a, b, xy, width, opening_id=oid, door_mode=mode)
    for room, xy, width, h in recipe["windows"]:
        fl.window(room, xy, width, h)
    w.anchor("spawn", "sleep", tuple(recipe["spawn"]), yaw=math.pi / 2)
    clutter = state == "cluttered"

    from functools import partial

    from sillage.worldgen.room_furnisher import furnishing_group

    group = partial(furnishing_group, w, choose)

    for name, sign in recipe["signs"].items():
        group(sign["room"])(name, "sign", sign["pos"], sign["size"], "frost", sign=sign)
    fixtures = dict(recipe["fixtures"])
    if clutter:
        fixtures.update(recipe.get("used_parts", {}))
    for name, (room, kind, pos, size, mat) in fixtures.items():
        group(room)(name, kind, pos, size, mat)
    shared = dict(recipe["shared"])
    if clutter:
        shared.update(recipe.get("common_used", {}))
    for name, (room, kind, pos, size, angle, *parent) in shared.items():
        group(room)(
            name, kind, pos, size, rotation=angle, support=parent[0] if parent else None
        )
    for i, (key, origin) in enumerate(recipe["stations"].items()):
        put = group("sleep", key, origin, i)
        profile = recipe.get("profiles", {}).get(key, {})
        if "wall" in profile:
            put(
                "wall",
                "poster",
                (-0.32, 0.588, 2.22),
                (0.78, 0.006, 0.63),
                "frost",
                sign=profile["wall"],
            )
        extras = dict(profile.get("fixed", {}))
        if clutter:
            extras.update(profile.get("used", {}))
        for name, (category, pos, size, angle, *support) in extras.items():
            put(
                name,
                category,
                pos,
                size,
                rotation=angle,
                support=support[0] if support else None,
            )
        if stack := profile.get("stack"):
            x, y, h = stack["origin"]
            base = "work"
            for num, (title, color, thick, turn) in enumerate(stack["books"]):
                book = f"textbook_{num}"
                put(
                    book,
                    "book",
                    (x, y, h),
                    [*stack["size"], thick],
                    "frost",
                    rotation=turn,
                    support=base,
                    sign={
                        "title": title,
                        "color": color,
                        "flat": True,
                        "lines": ["第  三  版", "大学本科教材", " ", "高等教育系列"],
                    },
                )
                h += thick
                base = book
        if clutter:
            for name, page in profile.get("papers", {}).items():
                put(
                    name,
                    page.get("category", "worksheet"),
                    page["pos"],
                    page["size"],
                    "frost",
                    rotation=page["angle"],
                    support="work",
                    sign={**page["print"], "flat": True},
                )
        if key in recipe.get("memos", {}):
            put(
                "memo",
                "sign",
                (-0.368, 0.348, 1.051),
                (0.192, 0.004, 0.23),
                "frost",
                sign=recipe["memos"][key],
            )
        put(
            "label",
            "sign",
            (-0.754, -0.340, 1.442),
            (0.212, 0.006, 0.088),
            "frost",
            sign=recipe["labels"][i],
        )
        for name, (kind, pos, size, mat) in recipe["station_parts"].items():
            if kind == "mattress":
                mat = profile.get("bedding", mat)
            if kind == "drawer":
                put(
                    name,
                    kind,
                    pos,
                    [size[1], size[0], size[2]],
                    mat,
                    rotation=-90,
                    mass=2.5,
                    slide_m=0.26,
                )
            else:
                put(name, kind, pos, size, mat)
        for j, (u, v) in enumerate(recipe["posts"]):
            put(f"post_{j}", "post", (u, v, 0), (0.043, 0.043, 2.32), "steel")
        for j in range(6):
            put(
                f"step_{j}",
                "rung",
                (0.831, -0.559, 0.244 + 0.285 * j),
                (0.325, 0.038, 0.027),
                "steel",
            )
        for j in range(5):
            put(
                f"rail_{j}",
                "guard",
                (-0.83 + 0.31 * j, -0.495, 1.855),
                (0.018, 0.026, 0.42),
                "steel",
            )
        changes = recipe["clutter"][key]
        for name, (category, xyz, size, angle, parent) in recipe["personal"].items():
            if name in profile.get("omit", []):
                continue
            u, v, z = xyz
            angle += recipe.get("facing_correction_deg", {}).get(key, {}).get(name, 0)
            if name == "book":
                for j in range(recipe["book_count"][i]):
                    put(
                        f"book_{j}",
                        category,
                        (u + j * 0.042, v, z),
                        size,
                        support=parent,
                        selection=17 * i + j,
                    )
                continue
            if clutter and name in changes.get("shift", {}):
                dx, dy, turn = changes["shift"][name]
                u += dx
                v += dy
                angle += turn
            if name == "seat" and clutter:
                v -= changes["pull"]
                angle += changes["turn"]
            put(
                name,
                category,
                (u, v, z),
                size,
                rotation=angle,
                support=parent,
                mass=6 if name == "seat" else None,
            )
        if clutter:
            for name in changes["extras"]:
                category, xyz, size, angle, *parent = recipe["extras"][name]
                put(
                    name,
                    category,
                    xyz,
                    size,
                    rotation=angle,
                    support=parent[0] if parent else None,
                )
    spec = w.build()
    lit = spec.disturbances.lighting
    lit.hdri_asset = recipe.get("hdri", "polyhaven/kloppenheim_02_2k.exr")
    lit.sun_intensity = light["sun"]
    lit.sun_azimuth_deg = light["azimuth"]
    lit.sun_elevation_deg = 24
    return spec


def furnishing_delta(parent, variant):
    """Record only changed placements and densities. Asset geometry stays in the registry."""
    from sillage.worldgen.damage.builder import damage_manifest

    delta = damage_manifest(parent, variant)
    changed = set(delta["added"] + delta["modified"])
    delta.update(
        parent_world_id=parent.meta.world_id,
        placements=[
            p.model_dump(mode="json") for p in variant.props if p.prop_id in changed
        ],
        order=[p.prop_id for p in variant.props],
        density={r.room_id: r.density for r in variant.structure.rooms},
    )
    if apply_furnishing_delta(parent, delta).model_dump(
        mode="json"
    ) != variant.model_dump(mode="json"):
        raise ValueError(
            "Furnishing variants must preserve the parent structure and environment"
        )
    return delta


def apply_furnishing_delta(parent, delta):
    from sillage.specs.world_spec import WorldSpec

    if parent.meta.world_id != delta["parent_world_id"]:
        raise ValueError("Wrong world for furnishing variant")
    data = parent.model_dump(mode="json")
    data["meta"]["world_id"] = delta["world"]
    props = {
        p["prop_id"]: p for p in data["props"] if p["prop_id"] not in delta["removed"]
    }
    props.update({p["prop_id"]: p for p in delta["placements"]})
    if set(delta["order"]) != set(props):
        raise ValueError("Incomplete object list")
    data["props"] = [props[k] for k in delta["order"]]
    for r in data["structure"]["rooms"]:
        r["density"] = delta["density"][r["room_id"]]
    return WorldSpec.model_validate(data)


def apartment(w, recipe, choose, state):
    from sillage.worldgen.room_furnisher import furnishing_group

    from .builtin_real import get_builtin_template

    plan = get_builtin_template(recipe["template"])
    w.meta.building_archetype = plan.archetype
    w.meta.theme = recipe["style"]
    floor = w.add_floor("main", height=plan.ceiling_height)
    light = recipe["light"]
    for room in plan.rooms:
        key = room.room_id
        floor.add_room(
            key,
            recipe.get("types", {}).get(key, room.room_type),
            bounds_xy=room.resolved_bounds(),
            polygon=room.polygon,
            density=state,
            floor_material="polyhaven/"
            + recipe.get("floors", {}).get(
                key, recipe.get("default_floor", "wood_floor")
            ),
            wall_material="polyhaven/"
            + recipe.get("walls", {}).get(
                key, recipe.get("default_wall", "painted_plaster_wall")
            ),
            attributes={"lighting": light},
        )
    for op in plan.openings:
        floor.connect(
            *op.connects,
            op.center_xy,
            recipe.get("widths", {}).get(op.opening_id, op.width_m),
            opening_id=op.opening_id,
            door_mode=recipe.get("doors", {}).get(op.opening_id, "none"),
        )
    for key, xy, width, height in recipe["windows"]:
        floor.window(key, xy, width, height)
    w.anchor(
        "spawn",
        recipe["spawn_room"],
        tuple(recipe["spawn"]),
        yaw=math.radians(recipe["yaw"]),
    )
    for key, group in recipe["groups"].items():
        put = furnishing_group(w, choose, group["room"], key, group["origin"])
        items = dict(group["items"])
        if state == "cluttered":
            items.update(group.get("used", {}))
        for name, (kind, pos, size, *opts) in items.items():
            put(name, kind, pos, size, **(opts[0] if opts else {}))
    spec = w.build()
    lit = spec.disturbances.lighting
    lit.hdri_asset = recipe["hdri"]
    lit.sun_intensity = light["sun"]
    lit.sun_azimuth_deg = light["azimuth"]
    lit.sun_elevation_deg = 30
    return spec
