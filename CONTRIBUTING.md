# Contributing to Sillage

Thank you for your interest in contributing to **Sillage**!

## Development Setup (Tier 0 & Tier 1)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check src tests examples
```

## Common Extension Points

1. **Adding a New Building Theme**
   - Register a canonical `EmptyShellSpec` and floor program in `src/sillage/worldgen/modular/program_planner.py`.
   - Add style palettes in `src/sillage/worldgen/modular/styles.py`.
   - Add room-role `FurnitureGroupRecipe` entries in `src/sillage/worldgen/modular/furniture_groups.py` and tabletop co-occurrence priors in `configs/assets/receptacle_priors.json`.
   - Add a 6-actor SimLife template in `src/sillage/runtime/actors/behavior_system.py` (`_THEME_SIMLIFE_PROFILES`).
   - Add coverage in `tests/test_m8.py`.

2. **Adding a New Spatial Disturbance Channel**
   - Extend `SpatialFieldSpec` in `src/sillage/specs/world_spec.py` and update frozen JSON Schemas via `sillage schema export --out schemas/v1.0`.
   - Implement deterministic 3D sampling and snapshot/restore in `src/sillage/runtime/disturbances/spatial_fields.py`.

3. **Adding a Custom Robot Embodiment**
   - Subclass `EmbodimentAdapter` in `src/sillage/runtime/embodiments/` (see `examples/04_custom_embodiment_and_hdf5.py`).
   - Core world generation and SimLife behaviors must remain 100% robot- and task-agnostic.

## Pull Request Checklist

- All existing and new unit tests pass (`pytest -q`).
- No hardcoded absolute machine paths, credentials, or third-party binary assets are committed.
- Any `WorldSpec` / `WorldManifest` schema changes include regenerated `schemas/v1.0/*.schema.json`.
