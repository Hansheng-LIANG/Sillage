"""Draw navigable areas and vertical slices of the composed collision geometry."""

from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom

from sillage.specs.manifest import WorldManifest
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.navigation.occupancy import Grid
from .audit import colliders


def export(directory, destination):
    directory, destination = map(Path, (directory, destination))
    destination.mkdir(parents=True, exist_ok=False)
    spec = WorldSpec.from_yaml(directory / "world_spec.yaml")
    manifest = WorldManifest.load(directory / "world_manifest.json")
    result = dict(
        world=manifest.world_id, path=str(directory), planes=[], rooms={}, views=[]
    )
    for room in manifest.rooms:
        result["rooms"][room.room_id] = dict(
            neighbors=room.neighbors,
            spawn=room.safe_spawn_xyz,
            room_type=room.room_type,
        )
    for path in sorted((directory / "previews").glob("*.png")):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("L"))
            result["views"].append(
                dict(
                    name=path.name,
                    mean=round(float(pixels.mean()), 2),
                    std=round(float(pixels.std()), 2),
                )
            )
    stage = Usd.Stage.Open(str(directory / "world.usda"))
    box_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), ["default", "proxy", "guide", "render"]
    )
    boxes = []
    for group in ("Architecture", "Props", "PhysicsOverrides", "Disturbances"):
        prim = stage.GetPrimAtPath("/World/" + group)
        if not prim:
            continue
        for child in colliders(prim):
            b = box_cache.ComputeWorldBound(child).ComputeAlignedRange()
            if not b.IsEmpty():
                boxes.append(
                    (tuple(b.GetMin()), tuple(b.GetMax()), str(child.GetPath()))
                )
    for level in sorted({r.elevation_z for r in spec.structure.rooms}):
        grid = Grid.load(directory / f"walkable_{level:g}.npz")
        scale = min(96.0, 1240 / (grid.free.shape[0] * grid.res))
        w, h = [int(n * scale * grid.res) for n in grid.free.shape]
        rooms = [r for r in spec.structure.rooms if r.elevation_z == level]
        x0, y0 = grid.origin
        # Slice through stairs where present, otherwise through the longest room.
        center = max(rooms, key=lambda r: r.bounds_xy[1][0] - r.bounds_xy[0][0])
        cut = (center.bounds_xy[0][1] + center.bounds_xy[1][1]) / 2
        axis = 0
        for tr in spec.structure.elevation_transitions:
            if not any(r.room_id in (tr.from_room, tr.to_room) for r in rooms):
                continue
            if tr.stair_shape == "U_landing" and tr.floor_cutout_xy:
                (x, _), (right, _) = tr.floor_cutout_xy
                axis = 1
                cut = (
                    x
                    + 0.04
                    + max(1.05, min(tr.width_m, (right - x - 0.16) * 0.5)) * 0.5
                )
            else:
                cut = tr.start_xy[1]
            break
        ceiling = (
            max(r.elevation_z + r.ceiling_height for r in spec.structure.rooms) + 0.4
        )
        base = min(r.elevation_z for r in spec.structure.rooms) - 0.35
        canvas = Image.new(
            "RGB",
            (
                max(w, h if axis else w, 450) + 48,
                h + int((ceiling - base) * scale) + 132,
            ),
            "#fafafa",
        )
        draw = ImageDraw.Draw(canvas)

        def top(x, y):
            return (24 + (x - x0) * scale, 44 + h - (y - y0) * scale)

        def section(pos, z):
            return (
                24 + (pos - grid.origin[axis]) * scale,
                100 + h + (ceiling - z) * scale,
            )

        draw.text(
            (24, 14),
            f"{manifest.world_id}   |   Z = {level:g} m    |    agent r = {grid.radius} m   h = {grid.height} m",
            fill="#132f42",
        )
        mask = Image.fromarray((grid.free.T[::-1] * 255).astype("uint8")).resize(
            (w, h), Image.Resampling.NEAREST
        )
        canvas.paste("#bbe4db", (24, 44, 24 + w, 44 + h), mask)
        for lo, hi, path in boxes:
            color = "#95713b" if "/Props/" in path else "#243e52"
            if "Transition_" in path:
                color = "#5b65a3"
            if lo[2] < level + grid.height and hi[2] > level + 0.015:
                draw.rectangle([top(lo[0], hi[1]), top(hi[0], lo[1])], fill=color)
            if lo[1 - axis] <= cut <= hi[1 - axis]:
                draw.rectangle(
                    [section(lo[axis], hi[2]), section(hi[axis], lo[2])], fill=color
                )
        if axis:
            line = [top(cut, y0), top(cut, y0 + h / scale)]
        else:
            line = [top(x0, cut), top(x0 + w / scale, cut)]
        draw.line(line, fill="#f25b45", width=2)
        for room in manifest.rooms:
            for x, y, z in room.safe_spawn_xyz:
                if z != level:
                    continue
                px, py = top(x, y)
                draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill="#146a51")
        draw.text(
            (24, h + 65),
            f"Section along {'Y' if axis else 'X'}   |   {'X' if axis else 'Y'} = {cut:.2f} m    |    collision bounds",
            fill="#132f42",
        )
        filename = f"floor_{level:g}.png"
        canvas.save(destination / filename)
        result["planes"].append(
            dict(
                level=level,
                free_area_m2=round(float(grid.free.sum() * grid.res**2), 3),
                image=filename,
            )
        )
    (destination / "index.json").write_text(json.dumps(result, indent=2))
    return result
