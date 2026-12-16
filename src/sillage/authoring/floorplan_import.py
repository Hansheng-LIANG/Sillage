"""Parse public-building floorplan or fire-evacuation images into FloorplanTemplates via VLM + orthogonal snapping (M10)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from sillage.authoring.importers.cad_json import repair_floorplan_geometry
from sillage.worldgen.llm_architect import _extract_json_block
from sillage.worldgen.room_furnisher import ROOM_PROFILES
from sillage.worldgen.templates.schema import (
    FloorplanTemplate,
    TemplateOpening,
    TemplateRoom,
)


def snap_and_close_floorplan(
    data: dict[str, Any],
    *,
    total_width_m: float | None = None,
    snap_tol_m: float = 0.16,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply scale calibration, orthogonal coordinate snapping, shared-wall closure, and door repair."""
    raw_rooms = list(data.get("rooms", []))
    if not raw_rooms:
        raise ValueError("Floorplan JSON has no rooms")

    # Optional horizontal scale calibration against known architectural width
    all_xs: list[float] = []
    for r in raw_rooms:
        if r.get("polygon"):
            all_xs.extend(float(p[0]) for p in r["polygon"])
        elif r.get("bounds"):
            all_xs.extend([float(r["bounds"][0][0]), float(r["bounds"][1][0])])
    scale_factor = 1.0
    if total_width_m and all_xs:
        span_x = max(all_xs) - min(all_xs)
        if span_x > 0.5 and abs(span_x - total_width_m) / total_width_m > 0.04:
            scale_factor = float(total_width_m) / span_x

    scaled_rooms = []
    for r in raw_rooms:
        nr = dict(r)
        if nr.get("polygon"):
            nr["polygon"] = [[round(float(p[0]) * scale_factor, 3), round(float(p[1]) * scale_factor, 3)] for p in nr["polygon"]]
        elif nr.get("bounds"):
            b = nr["bounds"]
            nr["bounds"] = [
                [round(float(b[0][0]) * scale_factor, 3), round(float(b[0][1]) * scale_factor, 3)],
                [round(float(b[1][0]) * scale_factor, 3), round(float(b[1][1]) * scale_factor, 3)],
            ]
        scaled_rooms.append(nr)

    scaled_doors = []
    for d in data.get("doors", []):
        nd = dict(d)
        if nd.get("center"):
            nd["center"] = [round(float(nd["center"][0]) * scale_factor, 3), round(float(nd["center"][1]) * scale_factor, 3)]
        scaled_doors.append(nd)

    repaired, rep = repair_floorplan_geometry(
        {"floors": [{"floor_index": 0, "rooms": scaled_rooms, "doors": scaled_doors}]},
        snap_tol_m=snap_tol_m,
    )
    rep["scale_factor"] = round(scale_factor, 4)
    fl0 = repaired["floors"][0]
    return {"rooms": fl0["rooms"], "doors": fl0["doors"]}, rep


def render_floorplan_overlay(
    image_path: str | Path,
    tpl: FloorplanTemplate,
    out_path: str | Path,
) -> Path:
    """Render snapped room polygons, shared walls, doors, and labels overlaid onto the source floorplan image."""
    from PIL import Image, ImageDraw

    base = Image.open(Path(image_path)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    xs: list[float] = []
    ys: list[float] = []
    for rm in tpl.rooms:
        if rm.polygon:
            xs.extend(p[0] for p in rm.polygon)
            ys.extend(p[1] for p in rm.polygon)
        elif rm.bounds_xy:
            xs.extend([rm.bounds_xy[0][0], rm.bounds_xy[1][0]])
            ys.extend([rm.bounds_xy[0][1], rm.bounds_xy[1][1]])
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-3)
    span_y = max(max_y - min_y, 1e-3)
    pad = 24
    scale = min((base.width - 2 * pad) / span_x, (base.height - 2 * pad) / span_y)

    def _to_px(x: float, y: float) -> tuple[float, float]:
        return (pad + (x - min_x) * scale, base.height - pad - (y - min_y) * scale)

    palette = [
        (37, 99, 235, 65),
        (16, 185, 129, 65),
        (245, 158, 11, 65),
        (139, 92, 246, 65),
        (236, 72, 153, 65),
        (14, 165, 233, 65),
    ]
    for idx, rm in enumerate(tpl.rooms):
        pts = rm.polygon or [
            (rm.bounds_xy[0][0], rm.bounds_xy[0][1]),
            (rm.bounds_xy[1][0], rm.bounds_xy[0][1]),
            (rm.bounds_xy[1][0], rm.bounds_xy[1][1]),
            (rm.bounds_xy[0][0], rm.bounds_xy[1][1]),
        ]
        px_pts = [_to_px(x, y) for x, y in pts]
        draw.polygon(px_pts, fill=palette[idx % len(palette)], outline=(15, 23, 42, 235))
        cx = sum(p[0] for p in px_pts) / len(px_pts)
        cy = sum(p[1] for p in px_pts) / len(px_pts)
        draw.text((cx - 24, cy - 6), f"{rm.room_id}\n({rm.room_type})", fill=(15, 23, 42, 255))

    for op in tpl.openings:
        px, py = _to_px(op.center_xy[0], op.center_xy[1])
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(220, 38, 38, 220), outline=(255, 255, 255, 255))

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    composed.save(out)
    return out


def import_floorplan_image(
    client,
    image_path: str | Path,
    template_id: str,
    *,
    archetype: str = "office",
    total_width_m: float | None = None,
    ceiling_height: float = 3.2,
    attempts: int = 3,
    overlay_out_path: str | Path | None = None,
) -> tuple[FloorplanTemplate, dict[str, Any]]:
    """Use a multimodal LLM (e.g. local Qwen4-35B-A3B-FP8) + orthogonal snapping to extract a FloorplanTemplate."""
    img_path = Path(image_path).resolve()
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"

    scale_hint = (
        f"The total horizontal width of the floorplan is approximately {total_width_m:.1f} metres."
        if total_width_m
        else "Estimate realistic architectural dimensions in metres."
    )
    sys_prompt = (
        "Extract the architectural floorplan from the image as one JSON object.\n"
        f"{scale_hint}\n"
        "Keys: rooms (list of {id, type, bounds [[x0,y0],[x1,y1]] or orthogonal polygon [[x,y],...]}), "
        "doors (list of {rooms: [room_a, room_b], center: [x, y], width: metres}).\n"
        "All coordinates must be axis-aligned in metres, non-overlapping, with adjacent rooms sharing exact wall coordinates.\n"
        "Available room types: " + ", ".join(ROOM_PROFILES)
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Extract this {archetype} floorplan into JSON."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        },
    ]
    log = []
    for _ in range(attempts):
        raw = client._chat(messages, temperature=0.1, max_tokens=2800)
        row: dict[str, Any] = {"response": raw}
        log.append(row)
        try:
            data = _extract_json_block(raw)
            snapped, snap_report = snap_and_close_floorplan(data, total_width_m=total_width_m)
            rooms = []
            for r in snapped["rooms"]:
                rtype = r.get("type", "office")
                if rtype not in ROOM_PROFILES:
                    rtype = "office"
                if r.get("polygon") and len(r["polygon"]) > 4:
                    rooms.append(
                        TemplateRoom(
                            room_id=r["id"],
                            room_type=rtype,
                            polygon=[tuple(p) for p in r["polygon"]],
                        )
                    )
                else:
                    if r.get("bounds"):
                        b = r["bounds"]
                    else:
                        xs = [p[0] for p in r["polygon"]]
                        ys = [p[1] for p in r["polygon"]]
                        b = [[min(xs), min(ys)], [max(xs), max(ys)]]
                    rooms.append(
                        TemplateRoom(
                            room_id=r["id"],
                            room_type=rtype,
                            bounds_xy=((float(b[0][0]), float(b[0][1])), (float(b[1][0]), float(b[1][1]))),
                        )
                    )
            openings = [
                TemplateOpening(
                    opening_id=f"door_{idx:02d}",
                    connects=(d["rooms"][0], d["rooms"][1]),
                    center_xy=(float(d["center"][0]), float(d["center"][1])),
                    width_m=float(d.get("width", 1.2)),
                )
                for idx, d in enumerate(snapped.get("doors", []), start=1)
            ]
            tpl = FloorplanTemplate(
                template_id=template_id,
                source="vlm_import",
                archetype=archetype,
                ceiling_height=ceiling_height,
                rooms=rooms,
                openings=openings,
                metadata={"source_image": str(img_path), "model": getattr(client, "model", None), "snap_report": snap_report},
            )
            tpl.to_world_builder(world_id=template_id, furnish=False).build()
            overlay_saved = None
            if overlay_out_path is not None:
                overlay_saved = str(render_floorplan_overlay(img_path, tpl, overlay_out_path))
            return tpl, {"attempts": log, "program": snapped, "snap_report": snap_report, "overlay_path": overlay_saved}
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            row["error"] = str(exc)
            messages.extend(
                [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Fix this geometry/schema error and return complete JSON: {exc}"},
                ]
            )
    raise ValueError(log)
