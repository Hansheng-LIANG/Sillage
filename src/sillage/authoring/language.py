"""A declarative plan is validated and compiled without executing model-produced code."""

from .world_builder import WorldBuilder
from sillage.worldgen.llm_architect import _extract_json_block
from sillage.worldgen.room_furnisher import ROOM_PROFILES


def design_floor(client, brief, world_id, seed=301, attempts=3):
    prompt = (
        "Design a single-floor, task-neutral indoor layout. Return only one JSON object.\n"
        "Use metres. Keys are rooms, doors, anchors. rooms is a list of objects with id, type, "
        "either bounds [[x0,y0],[x1,y1]] OR orthogonal polygon [[x,y], ...], and density (normal or cluttered).\n"
        "doors contains objects with rooms [room_a,room_b], center [x,y] on the common edge and width (metres).\n"
        "anchors contains objects with id, room, xyz. Room ids are valid ASCII identifiers.\n"
        "Rooms must be non-overlapping orthogonal polygons or rectangles and doors must fit both edges. "
        "Never write Python.\nAvailable room types: " + ", ".join(ROOM_PROFILES)
    )
    messages = [dict(role="system", content=prompt), dict(role="user", content=brief)]
    log = []
    for _ in range(attempts):
        raw = client._chat(messages, temperature=0.15, max_tokens=2400)
        row = dict(response=raw)
        log.append(row)
        try:
            program = _extract_json_block(raw)
            b = WorldBuilder(world_id, seed)
            f = b.add_floor("first")
            for r in program["rooms"]:
                if r["type"] not in ROOM_PROFILES:
                    raise ValueError(r["type"])
                if "polygon" in r and r["polygon"]:
                    f.add_room(
                        r["id"],
                        r["type"],
                        polygon=[tuple(p) for p in r["polygon"]],
                        density=r.get("density", "normal"),
                    )
                else:
                    f.add_room(
                        r["id"],
                        r["type"],
                        bounds_xy=r["bounds"],
                        density=r.get("density", "normal"),
                    )
            for d in program["doors"]:
                f.connect(*d["rooms"], d["center"], width_m=d["width"])
            for a in program.get("anchors", []):
                b.anchor(a["id"], a["room"], a["xyz"])
            b.build()
            spec = b.furnish().build()
            return spec, dict(
                model=client.model, brief=brief, program=program, attempts=log
            )
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            row["error"] = str(exc)
            messages.extend(
                [
                    dict(role="assistant", content=raw),
                    dict(
                        role="user",
                        content=f"Correct this layout error and return complete JSON. {exc}",
                    ),
                ]
            )
    raise ValueError(log)
