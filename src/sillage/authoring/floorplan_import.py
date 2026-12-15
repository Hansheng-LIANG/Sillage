"""Parse public-building floorplan or fire-evacuation images into FloorplanTemplates via local VLM."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from sillage.worldgen.llm_architect import _extract_json_block
from sillage.worldgen.room_furnisher import ROOM_PROFILES
from sillage.worldgen.templates.schema import (
    FloorplanTemplate,
    TemplateOpening,
    TemplateRoom,
)


def import_floorplan_image(
    client,
    image_path: str | Path,
    template_id: str,
    *,
    archetype: str = "office",
    total_width_m: float | None = None,
    ceiling_height: float = 3.2,
    attempts: int = 3,
) -> tuple[FloorplanTemplate, dict[str, Any]]:
    """Use a multimodal LLM (e.g. local Qwen4-35B-A3B-FP8) to extract a FloorplanTemplate from an image."""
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
            rooms = []
            for r in data["rooms"]:
                if r["type"] not in ROOM_PROFILES:
                    raise ValueError(f"Unsupported room type: {r['type']}")
                if r.get("polygon"):
                    rooms.append(
                        TemplateRoom(
                            room_id=r["id"],
                            room_type=r["type"],
                            polygon=[tuple(p) for p in r["polygon"]],
                        )
                    )
                else:
                    b = r["bounds"]
                    rooms.append(
                        TemplateRoom(
                            room_id=r["id"],
                            room_type=r["type"],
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
                for idx, d in enumerate(data.get("doors", []), start=1)
            ]
            tpl = FloorplanTemplate(
                template_id=template_id,
                source="vlm_import",
                archetype=archetype,
                ceiling_height=ceiling_height,
                rooms=rooms,
                openings=openings,
                metadata={"source_image": str(img_path), "model": getattr(client, "model", None)},
            )
            # Dry-validate via WorldBuilder (without furnishing) to guarantee geometric soundness
            tpl.to_world_builder(world_id=template_id, furnish=False).build()
            return tpl, {"attempts": log, "program": data}
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            row["error"] = str(exc)
            messages.extend(
                [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Fix this geometry/schema error and return complete JSON: {exc}"},
                ]
            )
    raise ValueError(log)
