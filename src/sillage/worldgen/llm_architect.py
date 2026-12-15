"""Hybrid LLM World Architect + Multimodal VLM Visual QA Gatekeeper (M2-3).

Talks to any OpenAI-compatible local server (designed for `Qwen/Qwen4-35B-A3B-FP8`
served via a local vLLM / SGLang endpoint) to:
  1. Translate natural-language scenario briefs into deterministic, collision-safe
     `WorldSpec` objects (LLM chooses semantics/layout/disturbance recipe ->
     deterministic solver guarantees connected walkable geometry).
  2. Visually audit compiled worlds from their 4 rendered multi-view PNGs using
     Qwen4's native multimodal vision capability and write `vlm_score` / `vlm_notes`
     directly into `world_manifest.json`.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

import requests

from sillage.specs.manifest import WorldManifest
from sillage.specs.world_spec import PropSpec, WorldSpec
from sillage.worldgen.layout_generator import (
    DisturbancePreset,
    ThemeType,
    TopologyType,
    generate_indoor_world_spec,
)

DEFAULT_API_BASE = os.environ.get("QWEN4_API_BASE", "http://127.0.0.1:8000/v1")
DEFAULT_MODEL_NAME = os.environ.get("QWEN4_MODEL_NAME", "Qwen4-35B-A3B-FP8")

VALID_THEMES: set[str] = {
    "residential",
    "office_corridor",
    "warehouse",
    "commercial",
    "clinic",
}
VALID_TOPOLOGIES: set[str] = {
    "linear",
    "L_turn",
    "T_junction",
    "cross_hub",
    "apartment_suite",
    "office_floor",
    "warehouse_complex",
    "commercial_mall",
    "clinic_wing",
    "multi_story_building",
}
VALID_PRESETS: set[str] = {
    "clean",
    "backlight",
    "smoke_haze",
    "physics_stress",
    "hard_mixed",
}

ARCHITECT_SYSTEM_PROMPT = """You are an Embodied AI 3D World Architect designing task-independent interactive indoor simulation worlds.
Given a natural-language scenario brief, output ONLY a valid JSON object (no markdown fences) with these exact keys:
{
  "theme": "residential" | "office_corridor" | "warehouse" | "commercial" | "clinic",
  "topology": "apartment_suite" | "office_floor" | "warehouse_complex" | "commercial_mall" | "clinic_wing" | "multi_story_building" | "linear" | "L_turn" | "T_junction" | "cross_hub",
  "num_floors": int between 1 and 3 (set 2 or 3 for multi-story buildings),
  "corridor_width_m": float between 1.35 and 3.0,
  "include_stairs": boolean,
  "num_props": int between 12 and 28,
  "num_actors": int between 1 and 4,
  "disturbance_preset": "clean" | "backlight" | "smoke_haze" | "physics_stress" | "hard_mixed",
  "extra_props": [
    {
      "category": "sofa"|"office_chair"|"chair"|"table"|"desk"|"cabinet"|"cardboard_box"|"plant"|"trash_can",
      "room_index": int (0=start room, -1=goal room),
      "placement": "against_wall"|"center_room"|"blocking_corridor_partial",
      "physics_mode": "static"|"dynamic_pushable",
      "attributes": {"color": "...", "role": "..."}
    }
  ],
  "lighting_overrides": {
    "sun_elevation_deg": float (6.0-60.0),
    "sun_intensity": float (1000.0-6000.0),
    "flicker_enabled": boolean
  },
  "smoke_overrides": {
    "depth_beta": float (0.0-0.65)
  },
  "rationale": "1-2 sentence explanation"
}"""

CRITIC_SYSTEM_PROMPT = """You are a 3D simulation quality-assurance critic auditing procedurally compiled indoor USD worlds for robotics training.
You are given up to 4 static rendered views: View 0 is a top-down cutaway (ceilings hidden, exterior shows an HDRI skydome backdrop — ignore exterior background outside the walls), and Views 1-3 are eye-level interior views of rooms/corridors.
Note: Dynamic runtime disturbances (volumetric smoke haze, flickering lights, wet-floor friction overrides, lateral forces) are injected at simulation runtime and are NOT expected to appear in these static USD geometry previews.
Evaluate ONLY what is visible in the static indoor USD build:
1. Geometric integrity (upright grounded furniture, clean walls/floors/doorways, no exploding meshes or camera-inside-object black occlusions).
2. Navigable clearances (at least ~0.6m clear path through corridors/doorways for a 0.55m-wide quadruped robot).
3. Indoor lighting & readability (well-lit readable interior surfaces, not pitch-black or totally washed out).
Set passed=true and score>=0.75 if the indoor structure is clean, readable, and navigable without severe geometry/occlusion bugs.
Output ONLY a valid JSON object:
{
  "passed": boolean,
  "score": float between 0.0 and 1.0,
  "issues": ["short issue strings, empty if none"],
  "repair_hint": "concise suggestion if passed is false, else empty string"
}"""


def _extract_json_block(text: str) -> dict[str, Any]:
    text = text.strip()
    # Strip <think>...</think> reasoning traces if emitted
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def _encode_image_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


class Qwen4WorldClient:
    """OpenAI-compatible client for local Qwen4-35B-A3B-FP8 (Architect + VLM QA)."""

    def __init__(
        self,
        api_base: str = DEFAULT_API_BASE,
        model: str = DEFAULT_MODEL_NAME,
        api_key: str = "EMPTY",
        timeout_s: float = 120.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def is_healthy(self) -> bool:
        try:
            r = requests.get(f"{self.api_base}/models", timeout=5.0)
            if r.ok:
                data = r.json().get("data", [])
                if data and self.model == DEFAULT_MODEL_NAME:
                    # Auto-adopt served model ID if server uses local path as model id
                    self.model = data[0]["id"]
                return True
        except requests.RequestException:
            pass
        return False

    def _chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        r = requests.post(
            f"{self.api_base}/chat/completions",
            json=payload,
            headers=headers,
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        return (msg.get("content") or msg.get("reasoning_content") or "").strip()

    def design_world_spec(
        self,
        brief: str,
        world_id: str,
        seed: int = 0,
        max_retries: int = 2,
    ) -> tuple[WorldSpec, dict[str, Any]]:
        """Generate a guaranteed-valid WorldSpec from a natural-language scenario brief."""
        last_err = ""
        recipe: dict[str, Any] = {}
        for attempt in range(max_retries + 1):
            user_msg = (
                f"Scenario brief: {brief}\nTarget world_id: {world_id}\nSeed: {seed}"
            )
            if last_err:
                user_msg += f"\nPrevious JSON failed validation ({last_err}). Fix it and output ONLY valid JSON."
            raw = self._chat(
                [
                    {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.3 if attempt == 0 else 0.1,
            )
            try:
                recipe = _extract_json_block(raw)
                break
            except Exception as e:
                last_err = str(e)
        else:
            raise RuntimeError(
                f"LLM Architect failed to produce valid JSON: {last_err}"
            )

        theme: ThemeType = recipe.get("theme", "office_corridor")
        if theme not in VALID_THEMES:
            theme = "office_corridor"
        topology: TopologyType = recipe.get("topology", "L_turn")
        if topology not in VALID_TOPOLOGIES:
            topology = "L_turn"
        preset: DisturbancePreset = recipe.get("disturbance_preset", "hard_mixed")
        if preset not in VALID_PRESETS:
            preset = "hard_mixed"

        cw = float(recipe.get("corridor_width_m", 1.8))
        cw = max(1.30, min(3.20, cw))
        num_props = max(6, min(28, int(recipe.get("num_props", 16))))
        num_actors = max(0, min(4, int(recipe.get("num_actors", 2))))
        include_stairs = bool(recipe.get("include_stairs", True))
        num_floors = max(
            1,
            min(
                3,
                int(
                    recipe.get(
                        "num_floors", 2 if topology == "multi_story_building" else 1
                    )
                ),
            ),
        )

        spec = generate_indoor_world_spec(
            world_id=world_id,
            seed=seed,
            theme=theme,
            topology=topology,
            corridor_width_m=cw,
            include_stairs=include_stairs,
            num_floors=num_floors,
            num_props=num_props,
            num_actors=num_actors,
            disturbance_preset=preset,
        )

        # Merge optional semantic extra props safely into existing rooms
        rooms = spec.structure.rooms
        for idx, ep in enumerate(recipe.get("extra_props", [])[:6]):
            if not isinstance(ep, dict) or not rooms:
                continue
            r_idx = int(ep.get("room_index", 0))
            room = rooms[r_idx % len(rooms)]
            cat = str(ep.get("category", "chair")).lower()
            placement = ep.get("placement", "against_wall")
            if placement not in (
                "against_wall",
                "center_room",
                "blocking_corridor_partial",
            ):
                placement = "against_wall"
            pmode = ep.get("physics_mode", "static")
            if pmode not in ("static", "dynamic_pushable"):
                pmode = "static"
            attrs = (
                ep.get("attributes", {})
                if isinstance(ep.get("attributes"), dict)
                else {}
            )
            spec.props.append(
                PropSpec(
                    prop_id=f"llm_{cat}_{idx + 1:02d}",
                    category=cat,
                    room_id=room.room_id,
                    placement=placement,
                    physics_mode=pmode,
                    mass_kg=3.0 if pmode == "dynamic_pushable" else None,
                    attributes=attrs,
                )
            )

        # Merge lighting & smoke overrides
        lo = recipe.get("lighting_overrides", {})
        if isinstance(lo, dict):
            if "sun_elevation_deg" in lo:
                spec.disturbances.lighting.sun_elevation_deg = max(
                    5.0, min(75.0, float(lo["sun_elevation_deg"]))
                )
            if "sun_intensity" in lo:
                spec.disturbances.lighting.sun_intensity = max(
                    500.0, min(8000.0, float(lo["sun_intensity"]))
                )
            if (
                lo.get("flicker_enabled")
                and not spec.disturbances.lighting.flicker_rooms
            ):
                corr = [r.room_id for r in rooms if r.room_type == "corridor"]
                if corr:
                    spec.disturbances.lighting.flicker_rooms = [corr[0]]

        so = recipe.get("smoke_overrides", {})
        if isinstance(so, dict) and "depth_beta" in so:
            beta = max(0.0, min(0.70, float(so["depth_beta"])))
            for sz in spec.disturbances.smoke_dust:
                sz.depth_beta = beta

        spec.meta.tags.append("llm_designed")
        return spec, recipe

    def critique_world_previews(
        self,
        world_dir: Path,
        brief: str = "",
    ) -> dict[str, Any]:
        """Run multimodal visual QA on the world's rendered preview PNGs and update world_manifest.json."""
        manifest_path = world_dir / "world_manifest.json"
        previews_dir = world_dir / "previews"
        pngs = sorted(previews_dir.glob("*.png"))
        if not pngs:
            return {
                "passed": False,
                "score": 0.0,
                "issues": ["No preview images found"],
                "repair_hint": "",
            }

        manifest = WorldManifest.load(manifest_path)
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"World ID: {manifest.world_id}\n"
                    f"Brief: {brief or 'Procedural indoor robotics scene'}\n"
                    f"Rooms: {len(manifest.rooms)}, Objects: {len(manifest.objects)}, "
                    f"PhysX settle passed: {manifest.verification.physx_settle_passed} "
                    f"(max drift {manifest.verification.max_object_drift_m:.3f}m).\n"
                    "Inspect these rendered views and return the JSON audit."
                ),
            }
        ]
        groups = []
        for i in range(0, len(pngs), 6):
            batch = pngs[i : i + 6]
            items = list(content)
            for p in batch:
                items.extend(
                    [
                        {"type": "text", "text": p.stem},
                        {
                            "type": "image_url",
                            "image_url": {"url": _encode_image_data_url(p)},
                        },
                    ]
                )
            raw = self._chat(
                [
                    {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                    {"role": "user", "content": items},
                ],
                temperature=0.1,
                max_tokens=1024,
            )
            groups.append(dict(_extract_json_block(raw), views=[p.name for p in batch]))
        verdict = {
            "score": min(float(g["score"]) for g in groups),
            "passed": all(g.get("passed", False) for g in groups),
            "issues": [issue for g in groups for issue in g.get("issues", [])],
            "repair_hint": " ".join(str(g.get("repair_hint", "")) for g in groups),
            "model": self.model,
            "groups": groups,
        }
        (world_dir / "visual_review.json").write_text(
            json.dumps(verdict, indent=2, ensure_ascii=False)
        )
        score = float(verdict.get("score", 0.0))
        issues = verdict.get("issues", [])
        hint = str(verdict.get("repair_hint", ""))

        manifest.verification.vlm_score = round(score, 3)
        notes = "; ".join(str(x) for x in issues) if issues else "Clean visual audit"
        if hint:
            notes = f"{notes} | hint: {hint}"
        manifest.verification.vlm_notes = notes
        manifest.save(manifest_path)
        return verdict
