"""Typeset a physical sign in the compiled world at build time."""

import os
from pathlib import Path

from sillage.assets.registry import AssetEntry


def sign_material(stage, folder: Path, prop, size):
    from PIL import Image, ImageDraw, ImageFont

    from .primitives import _define_pbr_material

    sx, sy, sz = size
    config = prop.attributes["sign"]
    font_path = os.environ.get(
        "CAW_CJK_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    width = 1024
    u, v = (sx, sy) if config.get("flat") else (max(sx, sy), sz)
    height = round(width * v / u)
    paper = Image.new("RGB", (width, height), config.get("paper", "#f4f0db"))
    draw = ImageDraw.Draw(paper)
    rows = [config["title"], *config.get("lines", [])]
    for j, row in enumerate(rows):
        top = height * j // len(rows)
        bottom = height * (j + 1) // len(rows)
        if not j:
            draw.rectangle((0, 0, width, bottom), fill=config["color"])
        elif j % 2 == 0:
            draw.rectangle((0, top, width, bottom), fill="#dce1df")
        font = ImageFont.truetype(
            font_path,
            min(int((bottom - top) * 0.65), int(width * 0.9 / len(row))),
            index=int(os.environ.get("CAW_CJK_INDEX", "2")),
        )
        draw.text(
            (width // 2, (top + bottom) // 2),
            row,
            font=font,
            anchor="mm",
            fill="#fffefa" if not j else "#233f48",
        )
    target = folder / (prop.prop_id + ".png")
    paper.save(target)
    texture = AssetEntry(
        "procedural/" + prop.prop_id,
        "procedural",
        prop.category,
        "",
        extra={"diffuse": "./" + target.name},
    )
    return _define_pbr_material(
        stage,
        "/World/Props/Materials/sign_" + prop.prop_id,
        pbr_entry=texture,
        uv_scale=(1 / u, 1 / v),
    )
