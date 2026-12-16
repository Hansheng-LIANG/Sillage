#!/usr/bin/env python3
"""Example 05: Registering a custom `LLMProvider` plugin for NL building generation & local editing."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from sillage.assets.registry import AssetRegistry
from sillage.authoring.importers.text_architect import (
    edit_world_by_instruction,
    generate_world_from_text,
)
from sillage.providers import LLMProvider, default_provider_registry
from sillage.worldgen.indoor_compiler import compile_indoor_world


class CustomTemplateLLMProvider(LLMProvider):
    """Minimal drop-in LLMProvider illustrating how to wrap any custom/hosted LLM API."""

    name = "custom_architect_llm"

    def health_check(self) -> dict[str, Any]:
        return {"ok": True, "provider": self.name}

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        user_text = str(messages[-1]["content"])
        if "Edit instruction:" in user_text:
            # Parse target room ID directly from inventory JSON for surgical local patching
            inv_json = user_text.split("Current building inventory:\n", 1)[1].split("\n\nEdit instruction:", 1)[0]
            inv = json.loads(inv_json)
            target_room = next(r["room_id"] for r in inv["rooms"] if not r["room_id"].startswith(("corridor", "stair")))
            return json.dumps(
                {
                    "patches": [
                        {
                            "op": "add_prop",
                            "room_id": target_room,
                            "target_id": "custom_llm_supply_crate",
                            "params": {"category": "cardboard_box", "size_xyz": [0.45, 0.38, 0.36]},
                        },
                        {"op": "set_light", "room_id": target_room, "params": {"factor": 0.55}},
                    ],
                    "summary": f"Added supply crate and dimmed lights in {target_room}",
                }
            )
        return json.dumps(
            {
                "theme": "office_lab",
                "skeleton_type": "l_wing",
                "num_floors": 2,
                "life_traces_level": "lived_in",
                "density_scale": 0.85,
                "extra_patches": [],
                "rationale": "2-floor L-wing research lab with lived-in desks",
            }
        )


def main() -> None:
    registry = default_provider_registry()
    registry.register_llm("custom_architect", CustomTemplateLLMProvider)
    llm = registry.get_llm("custom_architect")

    spec, gen_rep = generate_world_from_text(
        "Build a 2-floor L-wing research office with lived-in workstations.", llm, seed=5001
    )
    edited_spec, edit_rep = edit_world_by_instruction(spec, "Add a supply crate and dim the first room.", llm)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "custom_llm_world"
        manifest = compile_indoor_world(edited_spec, registry=AssetRegistry([]), output_dir=out_dir)
        print(
            f"[Example 05 OK] skeleton={gen_rep['building_meta']['skeleton_type']} "
            f"edits={edit_rep['edit_report']['patches_applied']} compiled_objects={len(manifest.objects)}"
        )


if __name__ == "__main__":
    main()
