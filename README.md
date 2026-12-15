# Sillage

**Living Multi-Floor OpenUSD Worlds & Causal Pre/Post-Disaster Data Infrastructure for Embodied AI**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)
[![OpenUSD](https://img.shields.io/badge/Scene_Format-OpenUSD_5--Layer-orange.svg)](docs/architecture.md)

[中文文档 (README_CN.md)](README_CN.md) · [Architecture](docs/architecture.md) · [Quickstart](docs/quickstart.md) · [6-Theme Benchmarks](docs/benchmark_results.md) · [Dependencies](docs/assets_and_dependencies.md)

> **Sillage** *(French `/si.jaʒ/`: lingering wake or trail left in space)* — capturing both the persistent physical traces left behind by humans living inside a building and the causal structural prior preserved inside post-disaster ruins.

---

## 1. Motivation & Goals

Modern embodied-AI and robotics simulation pipelines still hit two fundamental bottlenecks:

1. **Scalable, non-repetitive, *living* environments**: Existing indoor generators mostly build static single-floor layouts tied to one benchmark task. In reality, buildings are modular multi-floor systems—rooms compose wings, wings compose floors, and floors compose buildings with coherent architectural purpose, while independent human occupants continually move objects, open doors, switch lights, and create spills *even when no robot is present*.
2. **Causal post-disaster environments**: Existing disaster datasets scatter rubble synthetically without a physical prior of the intact building before collapse. Real ruins have strict **causal provenance**: every fallen desk, blocked stairwell, tilted slab, and crawlable under-slab void pocket evolved physically from a specific lived-in building state.

**Sillage** addresses both problems on a single **OpenUSD + PhysX** backbone through a four-layer decoupled lifecycle (`L1 → L2 → L3 → L4`):

```mermaid
flowchart LR
    Shell["Empty Building Shell"] -->|"Reverse Inference +\nIrregular Wing Partition"| L1["L1 · Intact 5-Layer OpenUSD\n(6 Aligned Themes)"]
    L1 -->|"Robot-Free SimLife +\n3D Spatial Fields"| L2["L2 · Lived-In Snapshot(t)\n(Exact Restore + L1→L2 Ledger)"]
    L2 -->|"Snapshot-Branched\n4-Batch PhysX Collapse"| L3["L3 · Causal Post-Disaster\n(0-Relocation D7 + OBB Voids)"]
    L3 -->|"Frozen-Geometry\nSampling"| L4["L4 · Multi-Variant Tasks\n(Continuous L2 + N Survivor Sets)"]
```

![Six Aligned Themes](docs/assets/six_themes_corridors.jpg)
*Six aligned themes (`hospital_clinic`, `office_lab`, `dorm_apartment`, `warehouse_factory`, `retail_mall`, `hotel_residence`) reverse-inferred from empty shells, with even multi-bay corridor lighting and distinct PBR palettes.*

---

## 2. Core Features

- **Modular Bottom-Up + Reverse-Inferred Architecture (`program_planner.py`, `wing_partition.py`, `building_v2.py`)**
  - Infers the most geometrically feasible building theme purely from an `EmptyShellSpec` (dimensions, floor count, ceiling height, corridor width, daylight perimeter, elevator/atrium cores), or builds under an explicit theme constraint.
  - Partitions wings into interlocking non-rectangular polygons with 3-layer topology verification (`required_adjacency`, `shared_wall_graph`, `passable_opening_graph`).
  - Populates all **36 room roles** (6 themes × 6 roles) via polygon- and door-sweep-validated `FurnitureGroupRecipe`s, automatic complementary add-on groups for rooms `> 28 m²`, and data-driven tabletop small objects (`configs/assets/receptacle_priors.json`) strictly separating semantic `group_id` from physical `parent_prop_id`.
- **Robot-Free SimLife Autonomous Living (`behavior_system.py`)**
  - Six role-differentiated human actors per theme run continuously across floors (stairs & elevators) with shared-resource contention (`ResourceLedger`) and **5 persistent, snapshot-recoverable side effects**: hinged door angles, collision-free cart/trolley relocation, tabletop item placement/removal, room lighting switches, and floor-bound wet spills with cleaner dispatch.
  - Exact disk snapshot/restore (`0.0 m` error) and `L2` `WorldSpec` + `L1 → L2` ledger export at any timestamp `t`.
- **Unified 3D Spatial Disturbance Fields (`spatial_fields.py`)**
  - Location-bound environmental fields decoupled from robots: 3D AABB wind forces (acting directly on dynamic PhysX bodies), floor-isolated surface friction patches, door-angle-gated room-to-room smoke diffusion, and true-polygon-normal window glare.
- **Snapshot-Branched Causal Disasters & Zero-Sim Offline Queries (`causal_planner.py`, `physics_baker.py`, `traversability3d.py`, `queries/offline.py`)**
  - Zero-relocation (`relocated = 0`) natural-in-place multi-floor `D7` slab breaches + RubbleSim-style sequential 4-batch PhysX settling + `0.0 mm` post-bake stability.
  - OBB-slice vertical headroom recovery exposing real crawlable under-slab void pockets erased by naive AABBs.
  - Dual-stage `diff_lifecycle(L1, L2, L3)` and DisasterWorld-style frozen-geometry `L4` survivor variants alongside continuous `L2` occupants—queryable with **zero simulator boot**.

---

## 3. Empirical Results (6-Theme RTX 4090 Verification)

| Theme | Rooms (Irregular) | L1 / L3 30s Drift | Door Probe | Moving / Anim Miss | Restore Err | Cross-Floor Falls (`reloc=0`) | OBB Voids Recovered | Stage Leaks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hospital_clinic` | 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **20** | **90** | **0** |
| `office_lab` | 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **21** | **49** | **0** |
| `dorm_apartment` | 21 (9) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **19** | **98** | **0** |
| `warehouse_factory` | 14 (7) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **17** | **72** | **0** |
| `retail_mall` | 24 (8, atrium) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **18** | **84** | **0** |
| `hotel_residence` | 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **15** | **52** | **0** |

**Causal `L1 → L2 → L3` Visual Comparisons (Hospital Triage Lobby & Hotel Lobby):**

![Hospital L1 vs L3](docs/assets/hospital_l1_vs_l3.jpg)
![Hotel L1 vs L3](docs/assets/hotel_l1_vs_l3.jpg)
*Right: In `hotel_residence`, the brass bellhop trolley is relocated to the corridor during `L2` SimLife daily operations; when `L3` strikes, the 2F king bed and walnut luggage rack fall naturally through the ceiling breach into the vacated lobby (`relocated = 0`, `0.0 mm` post-bake drift).*

**Door-Gated 3D Smoke Diffusion (`0°` Closed vs `75°` Open):**

![Smoke Door Control](docs/assets/smoke_door_control.jpg)
*Identical pharmacy smoke source: closed door (`0°`) keeps corridor smoke density at `0.040` (RGB MAE `0.098`); open door (`75°`) diffuses density to `0.605` (RGB MAE `72.149`).*

See [docs/benchmark_results.md](docs/benchmark_results.md) for the complete quantitative breakdown.

---

## 4. Tiered Quickstart & Reproduction

Sillage runs smoothly across three tiers—start immediately on a CPU laptop without installing Isaac Sim or external 3D asset packs:

### Tier 0 — Pure Python (~30 seconds, no GPU, no OpenUSD)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Inspect bundled L1 -> L2 -> L3 offline hospital demo immediately
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# Generate your own L1 -> L2 -> L3 -> L4 lifecycle from scratch
sillage themes
sillage plan --theme hospital_clinic --out outputs/plan.json
sillage build --theme hospital_clinic --spec-only --out outputs/L1
sillage run --spec outputs/L1 --duration 120 --snapshot-at 60 --spec-only --out outputs/live
sillage branch --l2 outputs/live/L2_snapshot --l1 outputs/L1 --spec-only --out outputs/L3
sillage inspect --world outputs/L3
```

### Tier 1 — Pure OpenUSD 5-Layer Compilation (~2 minutes, no Isaac Sim)

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
pytest -q
python examples/01_empty_shell_to_usd.py
python examples/02_simlife_and_l2_snapshot.py
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/04_custom_embodiment_and_hdf5.py
```

### Tier 2 — NVIDIA Isaac Sim 5.1 GPU PhysX & RTX Rendering

See [docs/quickstart.md](docs/quickstart.md) and [configs/env.example.sh](configs/env.example.sh) for full GPU setup, optional photorealistic asset mounting, and running `scripts/run_all_themes_isaac.py`.

---

## 5. Dependencies, Licensing & Citation

- **License**: Apache-2.0 (see [LICENSE](LICENSE)). Third-party runtime dependencies, optional external asset packs (PolyHaven CC0, GRScenes-100, NVIDIA Isaac Assets, Hunyuan3D 2.0), and conceptual references (MANSION, ProcTHOR, SimLife, RubbleSim, DisasterWorld) are documented cleanly in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md).
- **Author**: **Hansheng LIANG** (Beijing Institute of Technology)

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Living Multi-Floor OpenUSD Worlds and Causal Pre/Post-Disaster Data Infrastructure},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {0.1.0},
  license      = {Apache-2.0}
}
```
