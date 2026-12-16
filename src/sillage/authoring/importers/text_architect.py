"""Natural-language multi-floor building generator, VLM Critic Auto-Repair Loop & conversational editor (M10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from sillage.authoring.editor import SpecPatch, WorldEditor
from sillage.providers.llm_base import LLMProvider
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.life_traces import apply_life_traces
from sillage.worldgen.modular.building_v2 import build_v2_building
from sillage.worldgen.modular.program_planner import (
    ALL_BUILDING_THEMES,
    ALL_SKELETON_TYPES,
    default_shell_for_theme,
)

TEXT_TO_WORLD_SYSTEM_PROMPT = f"""You are a senior architectural world designer for an OpenUSD indoor simulator.
Translate the user's natural-language building description into ONE JSON object with these exact keys:
{{
  "theme": one of {list(ALL_BUILDING_THEMES)},
  "skeleton_type": one of {list(ALL_SKELETON_TYPES)},
  "num_floors": integer 1 to 5,
  "life_traces_level": "clean" | "lived_in" | "post_shift",
  "density_scale": float between 0.6 and 1.4,
  "extra_patches": [ optional list of SpecPatch dicts with op in ["set_light","set_door","add_prop","restyle"] ],
  "rationale": "concise architectural rationale"
}}
Return ONLY valid JSON without markdown fences."""

VLM_CRITIC_PATCH_PROMPT = """You are a 3D indoor environment QA critic auditing multi-view rendered screenshots of an OpenUSD building.
You are also given a JSON summary of room IDs, opening IDs, and lighting factors.
Evaluate visual realism, indoor lighting readability, clutter balance, and navigability.
Output ONLY ONE valid JSON object:
{
  "passed": boolean,
  "score": float in [0.0, 1.0],
  "issues": ["concise visual or geometric issues, empty if none"],
  "patches": [
    {"op": "set_light"|"set_door"|"add_prop"|"remove_prop"|"set_life_traces"|"restyle", "room_id": "...", "target_id": "...", "params": {...}}
  ]
}
Only emit patches referencing real room_ids / opening_ids / prop_ids from the provided scene summary."""

EDIT_INSTRUCTION_SYSTEM_PROMPT = """You are a surgical indoor 3D scene editor.
Given the current building's rooms, openings, and props summary plus a natural-language edit instruction,
output ONLY ONE valid JSON object containing the minimal list of SpecPatch operations:
{
  "patches": [
    {"op": "add_prop"|"remove_prop"|"move_prop"|"swap_asset"|"set_prop_state"|"set_door"|"set_light"|"set_life_traces"|"restyle"|"repurpose_room",
     "room_id": "optional room id",
     "target_id": "optional prop or opening id",
     "params": {...}}
  ],
  "summary": "one-sentence summary of edits"
}
Parameter conventions:
- add_prop: room_id=<room_id>, params={"category": "...", "size_xyz": [sx,sy,sz]}
- set_door: target_id=<opening_id>, params={"initial_angle_deg": float, "door_mode": "closed_pushable"|"open"}
- set_light: room_id=<room_id>, params={"factor": float}
- move_prop: target_id=<prop_id>, params={"dx": float, "dy": float}
Use ONLY real IDs from the provided scene inventory."""


def _scene_inventory(spec: WorldSpec) -> dict[str, Any]:
    return {
        "world_id": spec.meta.world_id,
        "theme": spec.meta.theme,
        "num_floors": spec.meta.num_floors,
        "rooms": [
            {
                "room_id": r.room_id,
                "floor": r.floor_index,
                "role": r.attributes.get("role", r.room_type),
                "light_factor": r.attributes.get("l2_light_factor", 1.0),
            }
            for r in spec.structure.rooms[:36]
        ],
        "doors": [
            {"opening_id": o.opening_id, "connects": list(o.connects), "door_mode": o.door_mode, "angle_deg": o.initial_angle_deg}
            for o in spec.structure.openings
            if o.door_mode != "none" and "exterior" not in o.connects
        ][:24],
        "props_sample": [
            {"prop_id": p.prop_id, "category": p.category, "room_id": p.room_id}
            for p in spec.props[:36]
        ],
    }


def generate_world_from_text(
    prompt: str,
    llm_provider: LLMProvider,
    *,
    world_id: str | None = None,
    seed: int = 10501,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Compile a natural-language building description into a multi-floor editable `WorldSpec`."""
    plan = llm_provider.chat_json(TEXT_TO_WORLD_SYSTEM_PROMPT, prompt, temperature=0.15, max_tokens=1600)
    theme = str(plan.get("theme", "office_lab"))
    if theme not in ALL_BUILDING_THEMES:
        theme = "office_lab"
    skeleton = str(plan.get("skeleton_type", default_shell_for_theme(theme).skeleton_type))
    if skeleton not in ALL_SKELETON_TYPES:
        skeleton = default_shell_for_theme(theme).skeleton_type
    num_floors = max(1, min(5, int(plan.get("num_floors", 3))))
    lt_level = str(plan.get("life_traces_level", "lived_in"))
    if lt_level not in ("clean", "lived_in", "post_shift"):
        lt_level = "lived_in"
    d_scale = max(0.6, min(1.4, float(plan.get("density_scale", 1.0))))

    spec, meta = build_v2_building(
        theme=theme,
        world_id=world_id or f"nl_{theme}_{skeleton}_s{seed}",
        seed=seed,
        skeleton_type=skeleton,
        num_floors=num_floors,
        reverse_infer_from_shell=False,
    )
    spec, lt_rep = apply_life_traces(spec, level=lt_level, seed=seed + 11, density_scale=d_scale)

    patch_rep = None
    valid_patches = []
    for raw_p in plan.get("extra_patches", []) or []:
        try:
            valid_patches.append(SpecPatch.model_validate(raw_p))
        except Exception:
            continue
    if valid_patches:
        try:
            spec, patch_rep = WorldEditor.apply_patch(spec, valid_patches)
        except Exception:
            patch_rep = {"patches_applied": 0, "skipped_invalid_initial_patches": len(valid_patches)}

    return spec, {
        "prompt": prompt,
        "parsed_plan": plan,
        "building_meta": meta,
        "life_traces_report": lt_rep,
        "initial_patches": patch_rep,
    }


def edit_world_by_instruction(
    spec: WorldSpec,
    instruction: str,
    llm_provider: LLMProvider,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Translate a natural-language local edit instruction into validated `SpecPatch` edits."""
    inv = _scene_inventory(spec)
    user_msg = f"Current building inventory:\n{json.dumps(inv, indent=2)}\n\nEdit instruction:\n{instruction}"
    parsed = llm_provider.chat_json(EDIT_INSTRUCTION_SYSTEM_PROMPT, user_msg, temperature=0.1, max_tokens=1600)
    raw_patches = parsed.get("patches", [])
    if not raw_patches:
        return spec.model_copy(deep=True), {"instruction": instruction, "patches_applied": 0, "parsed": parsed}
    patches = [SpecPatch.model_validate(p) for p in raw_patches]
    updated, edit_rep = WorldEditor.apply_patch(spec, patches)
    return updated, {
        "instruction": instruction,
        "summary": parsed.get("summary", ""),
        "parsed": parsed,
        "edit_report": edit_rep,
    }


def critic_and_repair_loop(
    spec: WorldSpec,
    render_views_fn: Callable[[WorldSpec, int], list[Path]],
    llm_provider: LLMProvider,
    *,
    max_rounds: int = 3,
    min_score: float = 0.78,
) -> tuple[WorldSpec, dict[str, Any]]:
    """Multi-view Render -> VLM Critic -> SpecPatch Auto-Repair Loop."""
    cur_spec = spec.model_copy(deep=True)
    rounds_log: list[dict[str, Any]] = []

    for r_idx in range(max(1, int(max_rounds))):
        img_paths = [Path(p) for p in render_views_fn(cur_spec, r_idx)]
        inv = _scene_inventory(cur_spec)
        verdict = llm_provider.chat_json(
            VLM_CRITIC_PATCH_PROMPT,
            f"Scene inventory:\n{json.dumps(inv, indent=2)}\n\nAudit the attached rendered views and suggest SpecPatches if needed.",
            image_paths=img_paths,
            temperature=0.1,
            max_tokens=1600,
        )
        passed = bool(verdict.get("passed", False)) and float(verdict.get("score", 0.0)) >= min_score
        row: dict[str, Any] = {
            "round": r_idx,
            "images": [str(p) for p in img_paths],
            "passed": passed,
            "score": float(verdict.get("score", 0.0)),
            "issues": verdict.get("issues", []),
            "patches_applied": 0,
        }
        rounds_log.append(row)
        if passed:
            break

        raw_patches = verdict.get("patches", []) or []
        if not raw_patches:
            break
        applied_ok = 0
        for rp in raw_patches:
            try:
                sp = SpecPatch.model_validate(rp)
                cur_spec, _ = WorldEditor.apply_patch(cur_spec, sp)
                applied_ok += 1
            except Exception as exc:
                row.setdefault("patch_errors", []).append(str(exc))
        row["patches_applied"] = applied_ok
        if applied_ok == 0:
            break

    return cur_spec, {
        "rounds_executed": len(rounds_log),
        "final_passed": rounds_log[-1]["passed"] if rounds_log else False,
        "final_score": rounds_log[-1]["score"] if rounds_log else 0.0,
        "rounds": rounds_log,
    }
