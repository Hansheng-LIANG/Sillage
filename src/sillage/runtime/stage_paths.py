"""Unified OpenUSD stage path helpers for both monolithic 5-layer worlds and per-floor streaming towers."""

from __future__ import annotations

from typing import Any


def normalize_world_root(stage: Any = None, world_root: str | None = None) -> str:
    if isinstance(stage, str):
        return (stage.rstrip("/") or "/World")
    if world_root:
        return (world_root.rstrip("/") or "/World")
    if stage is not None and stage.GetPrimAtPath("/World/CompiledWorld"):
        return "/World/CompiledWorld"
    return "/World"


def has_streaming_floors(stage: Any, world_root: str = "/World") -> bool:
    if stage is None:
        return False
    p = stage.GetPrimAtPath(f"{world_root.rstrip('/')}/Floors")
    return bool(p and p.IsValid())


def floor_prim_path(floor_index: int, world_root: str = "/World") -> str:
    return f"{world_root.rstrip('/')}/Floors/Floor_{int(floor_index):02d}"


def is_floor_loaded(stage: Any, floor_index: int, world_root: str = "/World") -> bool:
    """Return True if a monolithic world is open or if `Floor_{floor_index:02d}` payload is loaded."""
    if stage is None:
        return False
    root = world_root.rstrip("/")
    if not has_streaming_floors(stage, root):
        return True
    fpath = floor_prim_path(floor_index, root)
    fp = stage.GetPrimAtPath(fpath)
    if not (fp and fp.IsValid() and fp.IsLoaded()):
        return False
    arch = stage.GetPrimAtPath(f"{fpath}/Architecture")
    return bool(arch and arch.IsValid())


def loaded_floor_signature(stage: Any, world_root: str = "/World") -> tuple[str, ...]:
    """Return an immutable signature of currently loaded floor payloads for cache invalidation."""
    if stage is None:
        return ()
    root = world_root.rstrip("/")
    floors_p = stage.GetPrimAtPath(f"{root}/Floors")
    if not (floors_p and floors_p.IsValid()):
        return ("monolithic",)
    loaded: list[str] = []
    for child in floors_p.GetChildren():
        if child.IsValid() and child.IsLoaded():
            arch = stage.GetPrimAtPath(f"{child.GetPath()}/Architecture")
            if arch and arch.IsValid():
                loaded.append(child.GetName())
    return tuple(sorted(loaded))


def floor_stage_prefix(
    stage: Any,
    floor_index: int | None,
    world_root: str = "/World",
) -> str:
    """Return `{world_root}/Floors/Floor_{fl:02d}` on streaming stages, else `{world_root}`."""
    root = world_root.rstrip("/")
    if floor_index is not None and has_streaming_floors(stage, root):
        return floor_prim_path(floor_index, root)
    return root


def iter_loaded_group_roots(
    stage: Any,
    group_name: str,
    world_root: str = "/World",
) -> list[Any]:
    """Yield all valid `{root}/{group_name}` and loaded `{root}/Floors/Floor_XX/{group_name}` prims."""
    if stage is None:
        return []
    root = world_root.rstrip("/")
    out: list[Any] = []
    top = stage.GetPrimAtPath(f"{root}/{group_name}")
    if top and top.IsValid():
        out.append(top)
    floors_p = stage.GetPrimAtPath(f"{root}/Floors")
    if floors_p and floors_p.IsValid():
        for fp in floors_p.GetChildren():
            if not (fp.IsValid() and fp.IsLoaded()):
                continue
            cand = stage.GetPrimAtPath(f"{fp.GetPath()}/{group_name}")
            if cand and cand.IsValid():
                out.append(cand)
    return out


def iter_loaded_prop_roots(stage: Any, world_root: str = "/World") -> list[Any]:
    return iter_loaded_group_roots(stage, "Props", world_root)


def iter_loaded_arch_roots(stage: Any, world_root: str = "/World") -> list[Any]:
    return iter_loaded_group_roots(stage, "Architecture", world_root)


def iter_loaded_physics_override_roots(stage: Any, world_root: str = "/World") -> list[Any]:
    return iter_loaded_group_roots(stage, "PhysicsOverrides", world_root)


def find_door_prims(
    stage: Any,
    opening_id: str,
    world_root: str = "/World",
    floor_index: int | None = None,
) -> tuple[Any, Any]:
    """Locate `(leaf_prim, hinge_prim)` across monolithic `/Architecture` and streaming `/Floors/Floor_XX/Architecture`."""
    if stage is None:
        return None, None
    root = world_root.rstrip("/")
    prefixes: list[str] = []
    if floor_index is not None and has_streaming_floors(stage, root):
        prefixes.append(floor_prim_path(floor_index, root))
    prefixes.append(root)
    floors_p = stage.GetPrimAtPath(f"{root}/Floors")
    if floors_p and floors_p.IsValid():
        for fp in floors_p.GetChildren():
            if fp.IsValid() and fp.IsLoaded():
                p_str = str(fp.GetPath())
                if p_str not in prefixes:
                    prefixes.append(p_str)

    for pref in prefixes:
        leaf = stage.GetPrimAtPath(f"{pref}/Architecture/Door_{opening_id}")
        hinge = stage.GetPrimAtPath(f"{pref}/Architecture/Door_{opening_id}_hinge")
        if leaf and leaf.IsValid():
            return leaf, (hinge if (hinge and hinge.IsValid()) else None)
    return None, None


def find_prop_prim(
    stage: Any,
    prop_id: str,
    world_root: str = "/World",
    floor_index: int | None = None,
) -> Any:
    """Locate a prop prim across monolithic `/Props` and streaming `/Floors/Floor_XX/Props`."""
    if stage is None:
        return None
    root = world_root.rstrip("/")
    if floor_index is not None and has_streaming_floors(stage, root):
        fp = floor_prim_path(floor_index, root)
        cand = stage.GetPrimAtPath(f"{fp}/Props/{prop_id}")
        if cand and cand.IsValid():
            return cand
    top = stage.GetPrimAtPath(f"{root}/Props/{prop_id}")
    if top and top.IsValid():
        return top
    for p_root in iter_loaded_prop_roots(stage, root):
        cand = stage.GetPrimAtPath(f"{p_root.GetPath()}/{prop_id}")
        if cand and cand.IsValid():
            return cand
    return None


def find_actor_prim(
    stage: Any,
    actor_id: str,
    world_root: str = "/World",
    floor_index: int | None = None,
) -> Any:
    """Locate an actor prim across monolithic `/Actors` and streaming `/Floors/Floor_XX/Actors`."""
    if stage is None:
        return None
    root = normalize_world_root(stage, world_root)
    if floor_index is not None and has_streaming_floors(stage, root):
        fp = floor_prim_path(floor_index, root)
        cand = stage.GetPrimAtPath(f"{fp}/Actors/{actor_id}")
        if cand and cand.IsValid():
            return cand
    top = stage.GetPrimAtPath(f"{root}/Actors/{actor_id}")
    if top and top.IsValid():
        return top
    floors_p = stage.GetPrimAtPath(f"{root}/Floors")
    if floors_p and floors_p.IsValid():
        for fp_child in floors_p.GetChildren():
            if fp_child.IsValid() and fp_child.IsLoaded():
                cand = stage.GetPrimAtPath(f"{fp_child.GetPath()}/Actors/{actor_id}")
                if cand and cand.IsValid():
                    return cand
    return None
