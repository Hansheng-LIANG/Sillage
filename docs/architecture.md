# Architecture Overview

**Sillage** (*French: `/si.jaʒ/` — lingering trail / wake*) is an open-source, OpenUSD-native physical world data infrastructure designed to generate **scalable, non-repetitive, autonomously living multi-floor buildings** and **causally evolved pre/post-disaster environments** decoupled from any specific robot embodiment or downstream task.

## 1. Core Design Philosophy

Traditional robotics simulation datasets suffer from two structural gaps:
1. **Static, task-coupled scenes**: Assets are assembled once for a single benchmark task and never evolve unless a robot touches them.
2. **Hand-staged post-disaster ruins**: Rubble scenes are scattered synthetically without any physical prior of the intact, lived-in building they collapsed from—eliminating object-level pre/post identity tracking.

Sillage solves both via a **four-layer causal lifecycle (`L1 → L2 → L3 → L4`)** compiled onto a **5-layer OpenUSD stage**:

```mermaid
flowchart LR
    Shell["Empty Building Shell\n(Dimensions, Cores, Daylight)"] -->|"Reverse Inference\n& Wing Partition"| L1["L1 · Intact Modular World\n(5-Layer OpenUSD)"]
    L1 -->|"Robot-Free SimLife\n& 3D Spatial Fields"| L2["L2 · Lived-In Snapshot(t)\n(Moved Carts, Open Doors,\nSpills, Actor Poses)"]
    L2 -->|"Intact Branch"| L2C["L2+ · Continued Daily Ops"]
    L2 -->|"Snapshot-Branched\nBatched PhysX Disaster"| L3["L3 · Causal Post-Disaster\n(0-Relocation D7, Slanted Slabs,\nOBB Void Pockets)"]
    L3 -->|"Frozen-Geometry\nSampling"| L4["L4 · Multi-Variant Tasks\n(Continuous L2 + N Survivor Layouts)"]
```

## 2. Five-Layer OpenUSD Composition

Every compiled world bundle is a self-contained directory centered on `world.usda`, sublayering five cleanly separated domains:

| Layer | File | Contents |
|---|---|---|
| Root | `world.usda` | Stage metadata (`metersPerUnit = 1.0`, `upAxis = Z`) + sublayer composition stack |
| Layer 1 | `01_architecture.usd` | Multi-floor slabs, concave/irregular room walls, exterior windows, hinged doors (`UsdPhysics.RevoluteJoint` + angular drives), U-landing stairwells with cutouts, elevator shafts & cars |
| Layer 2 | `02_interactive_props.usd` | Data-driven furniture groups, receptacle-supported small objects (`snap_to_support`), dynamic pushable props, and post-disaster baked debris |
| Layer 3 | `03_dynamic_actors.usd` | Articulated human characters (`Biped_Setup.usd` skeletal animation graphs) with multi-floor routines |
| Layer 4 | `04_disturbance_env.usda` | HDRI dome light, directional sun, per-room & multi-bay corridor ceiling panel lights, geometric occlusions, smoke zone guides |
| Layer 5 | `05_physics_overrides.usda` | Floor-bound 3D friction patches (`room_id` / `floor_index` isolated) and physics materials |

Alongside `world.usda`, compilation emits `source_spec.yaml` and `world_manifest.json` (plus `causal_damage_manifest.json` on `L3` worlds), enabling **zero-simulator offline queries** (`sillage.queries.offline`) without booting Isaac Sim or even importing `pxr`.

## 3. Isolated Deterministic RNG & Layered Fingerprints

To prevent cross-subsystem seed coupling (e.g., changing a wallpaper style accidentally scrambling room partitions or debris), Sillage uses BLAKE2b domain- and entity-isolated RNG (`sillage.worldgen.rng.entity_rng(seed, domain, entity_id)`).

Structural diversity is audited via four independent hashes (`compute_world_layered_fingerprints`):
- `topology_graph_hash`: room count, opening degrees, polygon irregularity, stairwell/elevator cores
- `program_hash`: theme and per-floor functional area ratios
- `furniture_group_hash`: furniture group recipes, object categories, and physical support structure
- `style_hash`: architectural material and lighting palette

## 4. Embodiment-Agnostic Runtime & Unified 3D Spatial Fields

- **Zero robot coupling**: `WorldEnv` accepts any `EmbodimentAdapter` (`FreeCameraAgent`, differential wheeled robots, quadrupeds, or custom adapters in `examples/04_custom_embodiment_and_hdf5.py`). Daily SimLife behaviors and environmental disturbances run identically with or without a robot present.
- **Unified 3D Spatial Disturbance Fields** (`SpatialFieldSpec` + `SpatialFieldEngine`):
  - `wind_force`: 3D AABB-gated force vectors acting directly on dynamic PhysX bodies (no floor bleed).
  - `surface_friction`: `floor_index` + `room_id` isolated friction patches (static or dynamically spawned/cleaned by SimLife wet spills).
  - `smoke_diffusion`: room-graph diffusion modulated by live hinged door angles (`door_conductance(angle_deg)`) driving volumetric Beer-Lambert RGB/depth haze.
  - `window_glare`: derived from true polygon exterior wall outward normals (handling recessed concave facades accurately).
