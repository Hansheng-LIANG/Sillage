"""M11 Strict Single-Variable Counterfactual Branching Engine (`BranchManager`).

Forks parallel counterfactual timelines copy-on-write from the EXACT same L2 disk snapshot,
sharing deterministic entity-level RNG streams (`worldgen/rng.py`) so unperturbed entities
and exogenous noise stay bit-for-bit identical.

Supports all 5 single-variable interventions:
  1. `door_angle`            — open/close angle & mode of a single opening (gating smoke & flood)
  2. `power_elevator_outage` — trip or keep powered a single local electrical circuit + elevator
  3. `l2_prop_move`          — relocate or insert a blocking prop in a single L2 room
  4. `disaster_kind_severity`— switch disaster kind/preset or continuous severity ∈ [0, 1]
  5. `trigger_time`          — vary disaster trigger timestamp (or L2 timepoint `T0`/`T1`/`T2`)
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from sillage.assets.registry import AssetRegistry
from sillage.authoring.editor import SpecPatch, WorldEditor
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.damage.operators import (
    extract_locomotion_recon_voids,
    plan_composite_disaster,
)

InterventionKind = Literal[
    "door_angle",
    "power_elevator_outage",
    "l2_prop_move",
    "disaster_kind_severity",
    "trigger_time",
]


class InterventionSpec(BaseModel):
    """Declarative single-variable counterfactual intervention applied at branch fork time."""

    intervention_id: str = "iv_0"
    kind: InterventionKind
    target_id: str | None = None
    room_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class BranchRecord(BaseModel):
    """Metadata ledger for one forked counterfactual world branch."""

    branch_id: str
    parent_l2_world_id: str
    parent_l2_dir: str
    branch_dir: str
    seed: int
    disaster_preset_or_ops: str | list[str] = "normal"
    severity: float = 0.0
    target_room_id: str | None = None
    trigger_time_s: float = 60.0
    interventions: list[dict[str, Any]] = Field(default_factory=list)
    causal_summary: dict[str, Any] = Field(default_factory=dict)


_BRANCH_MANAGED_MARKER = ".sillage_branch_managed"
_LEGACY_MANAGED_TOP_FILES: frozenset[str] = frozenset(
    {
        "world.usda",
        "01_architecture.usd",
        "02_interactive_props.usd",
        "03_dynamic_actors.usd",
        "04_disturbance_env.usda",
        "05_physics_overrides.usda",
        "00_tower_shell_proxy.usd",
        "00_tower_vertical_cores.usd",
        "tower_streaming_index.json",
        "source_spec.yaml",
        "world_spec.yaml",
        "world_manifest.json",
        "branch_meta.json",
        "causal_damage_manifest.json",
        "recon_voids.json",
        _BRANCH_MANAGED_MARKER,
        ".sillage_managed.json",
    }
)
_LEGACY_MANAGED_BRANCH_ENTRIES = _LEGACY_MANAGED_TOP_FILES


def _collect_branch_rel_files(root: Path) -> list[str]:
    out: list[str] = []
    if not root.is_dir():
        return out

    def _walk(cur: Path) -> None:
        for child in cur.iterdir():
            if child.is_symlink() or child.is_file():
                out.append(child.relative_to(root).as_posix())
            elif child.is_dir():
                _walk(child)

    _walk(root)
    out.sort()
    return out


def _collect_branch_known_prop_ids(root: Path) -> set[str]:
    prop_ids: set[str] = set()
    m_path = root / "world_manifest.json"
    if m_path.is_file():
        try:
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            for obj in m_data.get("objects", []) or []:
                if isinstance(obj, dict) and obj.get("object_id"):
                    prop_ids.add(str(obj["object_id"]))
        except Exception:
            pass
    for sp_name in ("world_spec.yaml", "source_spec.yaml"):
        sp_path = root / sp_name
        if sp_path.is_file():
            try:
                import yaml

                sp_data = yaml.safe_load(sp_path.read_text(encoding="utf-8")) or {}
                for pr in sp_data.get("props", []) or []:
                    if isinstance(pr, dict) and pr.get("prop_id"):
                        prop_ids.add(str(pr["prop_id"]))
            except Exception:
                pass
    return prop_ids


def _is_known_branch_legacy_relpath(
    rel_posix: str,
    *,
    has_streaming_index: bool,
    known_prop_ids: set[str] | None = None,
) -> bool:
    if "/" not in rel_posix:
        if rel_posix in _LEGACY_MANAGED_TOP_FILES:
            return True
        if rel_posix.startswith("walkable_") and rel_posix.endswith(".npz"):
            return True
        if rel_posix.endswith(".png") and known_prop_ids and rel_posix[:-4] in known_prop_ids:
            return True
        return False
    if not has_streaming_index:
        return False
    parts = rel_posix.split("/")
    if len(parts) != 3 or parts[0] != "floors":
        return False
    fl_dir, fname = parts[1], parts[2]
    if not (fl_dir.startswith("floor_") and fl_dir[6:].isdigit()):
        return False
    if fname in {
        "arch.usd",
        "props.usd",
        "actors.usd",
        "env.usda",
        "05_physics_overrides.usda",
        f"{fl_dir}.usda",
    }:
        return True
    if fname.endswith(".png") and known_prop_ids and fname[:-4] in known_prop_ids:
        return True
    return False
_SAFE_BRANCH_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_branch_target(branches_root: Path, branch_id: str, l2_dir: Path | None) -> Path:
    """Validate that `branch_id` resolves to a direct safe child of `branches_root` disjoint from `l2_dir`."""
    if not isinstance(branch_id, str) or not branch_id or branch_id in {".", ".."}:
        raise ValueError(f"Invalid branch_id: {branch_id!r}")
    if not _SAFE_BRANCH_ID_RE.fullmatch(branch_id):
        raise ValueError(
            f"Invalid branch_id {branch_id!r}: must be a single path segment matching [A-Za-z0-9._-]+"
        )
    root_res = branches_root.resolve()
    target = (root_res / branch_id).resolve()
    if target.parent != root_res:
        raise ValueError(f"branch_id {branch_id!r} escapes branches_root {root_res}")
    if l2_dir is not None:
        l2_res = l2_dir.resolve()
        if target == l2_res or target in l2_res.parents or l2_res in target.parents:
            raise ValueError(
                f"Branch directory {target} overlaps immutable parent L2 directory {l2_res}"
            )
    return target


class BranchManager:
    """Copy-on-write counterfactual branch manager rooted at one immutable L2 world snapshot."""

    def __init__(
        self,
        l2_source: str | Path | WorldSpec,
        branches_root: str | Path,
        *,
        registry: AssetRegistry | None = None,
    ) -> None:
        self.branches_root = Path(branches_root)
        self.branches_root.mkdir(parents=True, exist_ok=True)
        self.registry = registry or AssetRegistry([])
        if isinstance(l2_source, WorldSpec):
            self.l2_dir: Path | None = None
            self.base_spec = l2_source.model_copy(deep=True)
        else:
            self.l2_dir = Path(l2_source).resolve()
            sp_path = self.l2_dir / "source_spec.yaml"
            if not sp_path.exists():
                sp_path = self.l2_dir / "world_spec.yaml"
            self.base_spec = WorldSpec.from_yaml(sp_path)
        self.branches: dict[str, BranchRecord] = {}

    def _apply_pre_disaster_interventions(
        self,
        spec: WorldSpec,
        interventions: list[InterventionSpec],
    ) -> tuple[WorldSpec, dict[str, Any]]:
        """Apply single-variable interventions on the forked L2 copy before disaster execution."""
        cur = spec.model_copy(deep=True)
        overrides: dict[str, Any] = {
            "disaster_preset_or_ops": None,
            "severity": None,
            "target_room_id": None,
            "trigger_time_s": 60.0,
            "extra_ops": [],
            "disabled_ops": set(),
            "extra_params": {},
            "door_angle_overrides": {},
            "applied_interventions": [],
        }

        for iv in interventions:
            p = iv.params
            if iv.kind == "door_angle":
                oid = str(iv.target_id or p.get("opening_id"))
                angle = float(p.get("initial_angle_deg", p.get("angle_deg", 80.0)))
                mode = str(p.get("door_mode", "open" if angle >= 75.0 else "closed_pushable"))
                cur, _ = WorldEditor.apply_patch(
                    cur,
                    SpecPatch(
                        op="set_door",
                        target_id=oid,
                        params={"initial_angle_deg": angle, "door_mode": mode},
                    ),
                    validate=False,
                )
                overrides["door_angle_overrides"][oid] = angle
                overrides["applied_interventions"].append(
                    {"intervention_id": iv.intervention_id, "kind": iv.kind, "opening_id": oid, "angle_deg": angle, "door_mode": mode}
                )

            elif iv.kind == "l2_prop_move":
                pid = iv.target_id or p.get("prop_id")
                if p.get("insert_new", False):
                    rid = str(iv.room_id or p.get("room_id"))
                    cur, rep = WorldEditor.apply_patch(
                        cur,
                        SpecPatch(
                            op="add_prop",
                            room_id=rid,
                            target_id=pid,
                            params={
                                "category": p.get("category", "cardboard_box"),
                                "size_xyz": p.get("size_xyz", [0.85, 0.65, 0.95]),
                                "x": p["x"] if "x" in p else None,
                                "y": p["y"] if "y" in p else None,
                                "auto_snap": bool(p.get("auto_snap", True)),
                                "physics_mode": p.get("physics_mode", "static"),
                            }
                            if ("x" in p and "y" in p)
                            else {
                                "category": p.get("category", "cardboard_box"),
                                "size_xyz": p.get("size_xyz", [0.85, 0.65, 0.95]),
                                "physics_mode": p.get("physics_mode", "static"),
                            },
                        ),
                        validate=False,
                    )
                    overrides["applied_interventions"].append(
                        {"intervention_id": iv.intervention_id, "kind": iv.kind, "action": "insert", "room_id": rid, "log": rep["log"]}
                    )
                else:
                    move_params = {k: v for k, v in p.items() if k in ("x", "y", "z", "dx", "dy", "yaw_rad", "delta_yaw_rad", "auto_snap")}
                    cur, rep = WorldEditor.apply_patch(
                        cur,
                        SpecPatch(op="move_prop", target_id=str(pid), room_id=iv.room_id, params=move_params),
                        validate=False,
                    )
                    overrides["applied_interventions"].append(
                        {"intervention_id": iv.intervention_id, "kind": iv.kind, "action": "move", "prop_id": str(pid), "log": rep["log"]}
                    )

            elif iv.kind == "power_elevator_outage":
                enabled = bool(p.get("outage_enabled", True))
                if enabled:
                    overrides["disabled_ops"].discard("power_outage")
                    if "power_outage" not in overrides["extra_ops"]:
                        overrides["extra_ops"].append("power_outage")
                    po_params: dict[str, Any] = {
                        "stall_coupled_elevators": bool(p.get("stall_coupled_elevators", True)),
                    }
                    if "circuit_rooms" in p:
                        po_params["circuit_rooms"] = list(p["circuit_rooms"])
                    if iv.room_id:
                        overrides["target_room_id"] = overrides["target_room_id"] or iv.room_id
                    overrides["extra_params"]["power_outage"] = po_params
                else:
                    overrides["disabled_ops"].add("power_outage")
                    overrides["extra_ops"] = [op for op in overrides["extra_ops"] if op != "power_outage"]
                    overrides["extra_params"].pop("power_outage", None)
                overrides["applied_interventions"].append(
                    {"intervention_id": iv.intervention_id, "kind": iv.kind, "outage_enabled": enabled, "room_id": iv.room_id}
                )

            elif iv.kind == "disaster_kind_severity":
                if "preset_or_ops" in p:
                    overrides["disaster_preset_or_ops"] = p["preset_or_ops"]
                if "severity" in p:
                    overrides["severity"] = float(p["severity"])
                if "target_room_id" in p or iv.room_id:
                    overrides["target_room_id"] = str(p.get("target_room_id") or iv.room_id)
                overrides["applied_interventions"].append(
                    {"intervention_id": iv.intervention_id, "kind": iv.kind, "preset_or_ops": overrides["disaster_preset_or_ops"], "severity": overrides["severity"], "target_room_id": overrides["target_room_id"]}
                )

            elif iv.kind == "trigger_time":
                t_s = float(p.get("trigger_time_s", 60.0))
                overrides["trigger_time_s"] = t_s
                # Propagate trigger_time_s into smoke diffusion duration / timepoint tagging
                base_dur = max(10.0, float(p.get("horizon_s", 90.0)) - t_s)
                overrides["extra_params"].setdefault("fire_smoke", {})["diffusion_duration_s"] = round(base_dur, 2)
                if "timepoint_level" in p:
                    from sillage.worldgen.life_traces import apply_life_traces

                    cur, _ = apply_life_traces(cur, level=str(p["timepoint_level"]), seed=cur.meta.seed + 55)
                cur.meta.tags.append(f"trigger_time_s:{t_s:.1f}")
                overrides["applied_interventions"].append(
                    {"intervention_id": iv.intervention_id, "kind": iv.kind, "trigger_time_s": t_s, "effective_duration_s": round(base_dur, 2)}
                )

        return cur, overrides

    def fork_branch(
        self,
        branch_id: str,
        *,
        disaster: str | list[str] = "normal",
        severity: float = 0.0,
        target_room_id: str | None = None,
        interventions: list[InterventionSpec | dict[str, Any]] | None = None,
        seed: int | None = None,
        compile_usd: bool = True,
        overwrite: bool = False,
        force_clean: bool = False,
        extra_params: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[WorldSpec, BranchRecord]:
        """Fork one counterfactual branch from the immutable L2 snapshot."""
        b_dir = _validate_branch_target(self.branches_root, branch_id, self.l2_dir)
        if b_dir.exists():
            marker_path = b_dir / _BRANCH_MANAGED_MARKER
            is_managed = marker_path.is_file() or (b_dir / "branch_meta.json").is_file()
            if not is_managed:
                raise FileExistsError(
                    f"Refusing to modify unmanaged existing directory {b_dir} (missing {_BRANCH_MANAGED_MARKER})"
                )
            if not overwrite:
                raise FileExistsError(
                    f"Branch directory {b_dir} already exists. Pass overwrite=True to replace a managed branch."
                )
            if not force_clean:
                actual_rel_files = _collect_branch_rel_files(b_dir)
                has_stream_idx = (b_dir / "tower_streaming_index.json").is_file()
                allowed_rel_files: set[str] | None = None
                if marker_path.is_file():
                    try:
                        marker_meta = json.loads(marker_path.read_text(encoding="utf-8"))
                    except Exception as exc:
                        raise RuntimeError(
                            f"Refusing to overwrite managed branch {b_dir}: {_BRANCH_MANAGED_MARKER} is unreadable/corrupt "
                            f"({exc}). Inspect the directory or pass force_clean=True."
                        ) from exc
                    if not isinstance(marker_meta, dict):
                        raise RuntimeError(
                            f"Refusing to overwrite managed branch {b_dir}: invalid {_BRANCH_MANAGED_MARKER} payload. "
                            f"Pass force_clean=True to force replacement."
                        )
                    rec_files = marker_meta.get("managed_files")
                    if isinstance(rec_files, list) and rec_files:
                        allowed_rel_files = {str(x) for x in rec_files} | {_BRANCH_MANAGED_MARKER}
                    else:
                        known_pids = _collect_branch_known_prop_ids(b_dir)
                        rec_entries = marker_meta.get("managed_entries")
                        if isinstance(rec_entries, list) and rec_entries:
                            top_allowed = {str(x) for x in rec_entries if "/" not in str(x) and str(x) not in {"floors", "assets", "materials", "textures"}}
                            allowed_rel_files = {
                                rf
                                for rf in actual_rel_files
                                if (rf in top_allowed)
                                or _is_known_branch_legacy_relpath(
                                    rf,
                                    has_streaming_index=(has_stream_idx or "floors" in rec_entries),
                                    known_prop_ids=known_pids,
                                )
                            }
                if allowed_rel_files is None:
                    known_pids = _collect_branch_known_prop_ids(b_dir)
                    allowed_rel_files = {
                        rf
                        for rf in actual_rel_files
                        if _is_known_branch_legacy_relpath(
                            rf,
                            has_streaming_index=has_stream_idx,
                            known_prop_ids=known_pids,
                        )
                    }

                extra_files = sorted(rf for rf in actual_rel_files if rf not in allowed_rel_files)
                if extra_files:
                    raise RuntimeError(
                        f"Refusing to overwrite managed branch {b_dir}: found unmanaged files "
                        f"{extra_files}. Move them outside the branch dir or pass force_clean=True."
                    )

        iv_list = [
            iv if isinstance(iv, InterventionSpec) else InterventionSpec.model_validate(iv)
            for iv in (interventions or [])
        ]
        branch_seed = int(seed if seed is not None else self.base_spec.meta.seed)

        # 1. Copy-on-write fork from L2 base + apply single-variable pre-disaster interventions
        fork_spec, ov = self._apply_pre_disaster_interventions(self.base_spec, iv_list)

        eff_disaster = ov["disaster_preset_or_ops"] if ov["disaster_preset_or_ops"] is not None else disaster
        eff_severity = ov["severity"] if ov["severity"] is not None else float(severity)
        eff_target_room = ov["target_room_id"] or target_room_id

        # Merge extra ops and honor explicit disabled ops (e.g. power_elevator_outage outage_enabled=False)
        if ov["extra_ops"] or ov["disabled_ops"]:
            from sillage.worldgen.damage.operators import DISASTER_PRESETS

            base_ops = (
                list(DISASTER_PRESETS.get(eff_disaster, [] if eff_disaster == "normal" else [eff_disaster]))
                if isinstance(eff_disaster, str)
                else list(eff_disaster)
            )
            for eo in ov["extra_ops"]:
                if eo not in base_ops:
                    base_ops.append(eo)
            if ov["disabled_ops"]:
                base_ops = [op for op in base_ops if op not in ov["disabled_ops"]]
            if not base_ops:
                eff_disaster = "normal"
                eff_severity = 0.0
            else:
                eff_disaster = base_ops
                if ov["extra_ops"] and eff_severity <= 1e-4:
                    eff_severity = 0.70

        merged_params: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (extra_params or {}).items()}
        for k, v in ov["extra_params"].items():
            merged_params.setdefault(k, {}).update(v)
        if ov["door_angle_overrides"]:
            merged_params.setdefault("fire_smoke", {})["door_angle_overrides"] = dict(ov["door_angle_overrides"])
            merged_params.setdefault("flood_water", {})["door_angle_overrides"] = dict(ov["door_angle_overrides"])

        # 2. Apply composite disaster operators with deterministic shared entity-level RNG
        out_spec, causal_plan = plan_composite_disaster(
            fork_spec,
            eff_disaster,
            severity=eff_severity,
            target_room_id=eff_target_room,
            seed=branch_seed,
            branch_suffix=branch_id,
            extra_params=merged_params,
        )
        out_spec.meta.tags.append(f"counterfactual_branch:{branch_id}")

        # 3. Stage all artifacts in an isolated temp dir, then atomically swap into b_dir
        #    so failed compiles never corrupt existing dirs and spec-only overwrites leave zero stale USD files.
        staging_dir = self.branches_root.resolve() / f".staging_{branch_id}_{uuid.uuid4().hex[:8]}"
        backup_dir = self.branches_root.resolve() / f".backup_{branch_id}_{uuid.uuid4().hex[:8]}"
        try:
            if compile_usd:
                if getattr(out_spec.meta, "streaming_enabled", False):
                    from sillage.specs.manifest import WorldManifest
                    from sillage.worldgen.compiler.streaming import compile_streaming_tower

                    stream_idx = compile_streaming_tower(out_spec, registry=self.registry, out_dir=staging_dir)
                    stream_idx["world_usd"] = str(b_dir / "world.usda")
                    stream_idx["proxy_usd"] = str(b_dir / "00_tower_shell_proxy.usd")
                    stream_idx["vertical_cores_usd"] = str(b_dir / "00_tower_vertical_cores.usd")
                    (staging_dir / "tower_streaming_index.json").write_text(
                        json.dumps(stream_idx, indent=2), encoding="utf-8"
                    )
                    manifest = WorldManifest.load(staging_dir / "world_manifest.json")
                else:
                    from sillage.worldgen.indoor_compiler import compile_indoor_world

                    manifest = compile_indoor_world(out_spec, registry=self.registry, output_dir=staging_dir)
                (staging_dir / "causal_damage_manifest.json").write_text(
                    json.dumps(causal_plan, indent=2), encoding="utf-8"
                )
                voids = extract_locomotion_recon_voids(out_spec, manifest)
                (staging_dir / "recon_voids.json").write_text(json.dumps(voids, indent=2), encoding="utf-8")
            else:
                staging_dir.mkdir(parents=True, exist_ok=True)
                out_spec.to_yaml(staging_dir / "source_spec.yaml")
                (staging_dir / "causal_damage_manifest.json").write_text(
                    json.dumps(causal_plan, indent=2), encoding="utf-8"
                )

            rec = BranchRecord(
                branch_id=branch_id,
                parent_l2_world_id=self.base_spec.meta.world_id,
                parent_l2_dir=str(self.l2_dir or ""),
                branch_dir=str(b_dir),
                seed=branch_seed,
                disaster_preset_or_ops=eff_disaster,
                severity=round(float(eff_severity), 4),
                target_room_id=eff_target_room,
                trigger_time_s=float(ov["trigger_time_s"]),
                interventions=ov["applied_interventions"],
                causal_summary={
                    "events_count": len(causal_plan.get("events", [])),
                    "structural_changes_count": len(causal_plan.get("structural_changes", [])),
                    "secondary_hazards_count": len(causal_plan.get("secondary_hazards", [])),
                    "baked_bodies_count": len(causal_plan.get("baked_body_ids", [])),
                    "compile_usd": bool(compile_usd),
                },
            )
            (staging_dir / "branch_meta.json").write_text(rec.model_dump_json(indent=2), encoding="utf-8")
            managed_files = sorted(set(_collect_branch_rel_files(staging_dir)) | {_BRANCH_MANAGED_MARKER})
            managed_entries = sorted({p.name for p in staging_dir.iterdir()} | {_BRANCH_MANAGED_MARKER})
            (staging_dir / _BRANCH_MANAGED_MARKER).write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "branch_id": branch_id,
                        "compile_usd": bool(compile_usd),
                        "managed_files": managed_files,
                        "managed_entries": managed_entries,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            moved_old = False
            if b_dir.exists():
                b_dir.rename(backup_dir)
                moved_old = True
            try:
                staging_dir.rename(b_dir)
            except Exception as publish_exc:
                if moved_old and backup_dir.exists() and not b_dir.exists():
                    try:
                        backup_dir.rename(b_dir)
                    except Exception as rollback_exc:
                        raise RuntimeError(
                            f"Branch publish failed ({publish_exc}) and rollback failed ({rollback_exc}); "
                            f"original branch preserved at {backup_dir}"
                        ) from rollback_exc
                raise
            else:
                if moved_old and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        self.branches[branch_id] = rec
        return out_spec, rec


def verify_counterfactual_isolation(
    branch_a_dir: str | Path,
    branch_b_dir: str | Path,
    *,
    expected_affected_rooms: set[str] | list[str] | None = None,
    expected_affected_elevators: set[str] | list[str] | None = None,
    expected_affected_doors: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Verify strict counterfactual isolation across rooms, objects, doors & elevators.

    Never self-certifies: if `expected_affected_rooms` is not provided, returns a descriptive
    diff with `isolation_checked=False` and `isolation_passed=None`. When expected sets ARE
    provided, verifies zero unexpected leaks across rooms, objects, doors, and elevators, and
    explicitly reports whether non-empty negative-control rooms were actually tested.
    """
    from sillage.queries.offline import OfflineWorldQuery, diff_loaded_branches

    q_a = OfflineWorldQuery(branch_a_dir)
    q_b = OfflineWorldQuery(branch_b_dir)
    diff = diff_loaded_branches(q_a, q_b)

    all_rooms = sorted(set(q_a.rooms_by_id) | set(q_b.rooms_by_id))
    changed_rooms = set(diff["affected_rooms"])
    changed_elevators = {str(ed["elevator_id"]) for ed in diff.get("elevator_deltas", [])}
    changed_doors = {str(dd["opening_id"]) for dd in diff.get("door_deltas", [])}

    if expected_affected_rooms is None:
        return {
            "branch_a": diff["branch_a_world_id"],
            "branch_b": diff["branch_b_world_id"],
            "isolation_checked": False,
            "has_negative_control_rooms": False,
            "affected_rooms": sorted(changed_rooms),
            "checked_unaffected_rooms": [],
            "unaffected_rooms_count": len(diff["unaffected_rooms"]),
            "unexpected_leak_rooms": [],
            "unexpected_leak_elevators": [],
            "unexpected_leak_doors": [],
            "unexpected_leak_objects": [],
            "unaffected_rooms_discrete_diff_count": None,
            "isolation_passed": None,
            "diff": diff,
        }

    expected_rooms = set(expected_affected_rooms)
    expected_elevs = set(expected_affected_elevators or ())
    expected_doors_set = set(expected_affected_doors or ())

    # If doors weren't explicitly enumerated, doors touching expected_rooms are allowed to change
    if expected_affected_doors is None:
        for dd in diff.get("door_deltas", []):
            side = dd.get("after") or dd.get("before")
            if side and any(cid in expected_rooms for cid in side[2]):
                expected_doors_set.add(str(dd["opening_id"]))

    unexpected_leak_rooms = sorted(changed_rooms - expected_rooms)
    unexpected_leak_elevators = sorted(changed_elevators - expected_elevs)
    unexpected_leak_doors = sorted(changed_doors - expected_doors_set)
    unexpected_leak_objects = sorted(
        {
            str(o["object_id"])
            for o in diff.get("objects", [])
            if (o.get("room_id_after") or o.get("room_id") or o.get("room_id_before")) not in expected_rooms
        }
    )

    checked_unaffected_rooms = sorted(r for r in all_rooms if r not in expected_rooms)
    has_neg_ctrl = len(checked_unaffected_rooms) > 0
    leak_count = (
        len(unexpected_leak_rooms)
        + len(unexpected_leak_elevators)
        + len(unexpected_leak_doors)
        + len(unexpected_leak_objects)
    )

    return {
        "branch_a": diff["branch_a_world_id"],
        "branch_b": diff["branch_b_world_id"],
        "isolation_checked": True,
        "has_negative_control_rooms": has_neg_ctrl,
        "affected_rooms": sorted(changed_rooms),
        "checked_unaffected_rooms": checked_unaffected_rooms,
        "unaffected_rooms_count": len(checked_unaffected_rooms),
        "unexpected_leak_rooms": unexpected_leak_rooms,
        "unexpected_leak_elevators": unexpected_leak_elevators,
        "unexpected_leak_doors": unexpected_leak_doors,
        "unexpected_leak_objects": unexpected_leak_objects,
        "unaffected_rooms_discrete_diff_count": leak_count,
        "isolation_passed": (leak_count == 0),
        "diff": diff,
    }
