"""Typeset a physical sign in the compiled world at build time (cross-platform font fallback)."""

import os
from pathlib import Path

from sillage.assets.registry import AssetEntry


def _load_sign_font(size_px: int):
    from PIL import ImageFont

    size_px = max(12, int(size_px))
    candidates = [
        (os.environ.get("SILLAGE_SIGN_FONT", ""), int(os.environ.get("SILLAGE_SIGN_FONT_INDEX", "0"))),
        (os.environ.get("CAW_CJK_FONT", ""), int(os.environ.get("CAW_CJK_INDEX", "2"))),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
        ("/System/Library/Fonts/PingFang.ttc", 0),
    ]
    for path_str, idx in candidates:
        if path_str and Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size_px, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path_str, size_px)
                except Exception:
                    continue
    return ImageFont.load_default()


def sign_material(stage, folder: Path, prop, size):
    from PIL import Image, ImageDraw

    from .primitives import _define_pbr_material

    sx, sy, sz = size
    config = prop.attributes["sign"]
    width = 1024
    u, v = (sx, sy) if config.get("flat") else (max(sx, sy), sz)
    u = max(0.05, float(u))
    v = max(0.05, float(v))
    height = max(64, round(width * v / u))
    paper = Image.new("RGB", (width, height), config.get("paper", "#f4f0db"))
    draw = ImageDraw.Draw(paper)
    rows = [str(config["title"]), *[str(x) for x in config.get("lines", [])]]
    for j, row in enumerate(rows):
        top = height * j // len(rows)
        bottom = height * (j + 1) // len(rows)
        if not j:
            draw.rectangle((0, 0, width, bottom), fill=config["color"])
        elif j % 2 == 0:
            draw.rectangle((0, top, width, bottom), fill="#dce1df")
        font_sz = min(int((bottom - top) * 0.62), int(width * 0.88 / max(1, len(row))))
        font = _load_sign_font(font_sz)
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
