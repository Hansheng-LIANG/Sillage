<div align="center">

# Sillage

### Living Multi-Floor OpenUSD Worlds & Causal Pre/Post-Disaster Data Infrastructure for Embodied AI

*Worlds that live before robots arrive — and remember what they were after disaster strikes.*

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-10B981.svg)](pyproject.toml)
[![OpenUSD](https://img.shields.io/badge/Scene_Format-OpenUSD_5--Layer-EA580C.svg)](docs/architecture.md)
[![Themes](https://img.shields.io/badge/Aligned_Building_Themes-6_×_36_Room_Roles-7C3AED.svg)](#2-whole-building-modularity--six-unmistakable-worlds)

[中文文档 (README_CN.md)](README_CN.md) · [Architecture](docs/architecture.md) · [Quickstart](docs/quickstart.md) · [6-Theme Benchmarks](docs/benchmark_results.md) · [Dependencies](docs/assets_and_dependencies.md)

</div>

<p align="center">
  <img src="docs/assets/hero_banner.jpg" alt="Sillage L1 to L4 Lifecycle Showcase" width="100%"/>
</p>

> **Sillage** *(French `/si.jaʒ/`: the lingering wake or trace left in space)* — capturing both the persistent physical traces left behind by autonomous humans living inside a building and the causal structural prior that survives inside post-disaster ruins.

---

## 1. Vision & First-Principles Philosophy

Most embodied-AI and robotics simulators still manufacture **disposable movie sets**: static rooms scripted around a single robot and a single benchmark task, frozen whenever no policy is running, or post-disaster rubble piles scattered procedurally without any physical past.

**Sillage** starts from a fundamentally different premise: **simulation infrastructure should behave like a real physical world — existing, operating, aging, and evolving on its own, completely decoupled from any downstream robot or task.**

Achieving that vision requires solving **two intertwined scientific challenges** from first principles:

### Pillar I · Scalable, Non-Repetitive *Living* Environments

How do we generate vast, realistic, non-repetitive indoor worlds that never feel like cloned templates — while remaining alive even when no robot is present? Sillage derives the entire world constructively in four decoupled layers:

1. **Bottom-Up Modular Spatial Composition (`Room → Wing → Floor → Multi-Story Building`)**
   Start from minimal physical building blocks to assemble an empty multi-story architectural shell — footprint, floor count, ceiling clearance, corridor spine, daylight perimeter, U-stairwells, elevators, and multi-story open atriums — then partition wings into interlocking non-rectangular polygons (L-shaped & stepped rooms) with 3-layer topology verification.
2. **Top-Down Reverse Inference (`Empty Shell → Building Purpose & Style → Floor Programs → Room Interiors`)**
   Instead of forcing generic props into arbitrary boxes, Sillage **reverse-infers** what an empty building shell naturally serves (clinical hospital, research office, walk-up dormitory, tall-bay warehouse, open-atrium retail mall, or luxury hotel), derives vertically coherent floor programs, and populates all **36 room roles** with polygon- and door-sweep-validated furniture groups, large-room complementary add-on zones (`> 28 m²`), and data-driven tabletop micro-clutter — cleanly reusing high-fidelity static/dynamic and tidy/cluttered asset libraries.
3. **Robot-Agnostic Long-Horizon Living Occupants (`SimLife`)**
   Populate the building with heterogeneous, role-differentiated human actors who continuously live across floors via stairs and elevators, compete for shared resources, and mutate the environment on their own schedules — leaving behind hinged doors at varied angles, relocated carts, tabletop items, switched lights, and wet spills **whether or not any robot ever enters**.
4. **Location-Bound 3D Spatial Disturbance Fields**
   Treat environmental disturbances — 3D cross-wind forces, floor-isolated surface friction patches, door-angle-gated smoke diffusion, and true-polygon-normal window glare — as **intrinsic physical properties of 3D space itself**, rather than scripted triggers attached to a robot's camera or episode loop.

### Pillar II · Causal Post-Disaster Environments From Living Priors

> Post-disaster ruins look shattered and chaotic — **yet they are never random noise.** Every overturned desk, choked stairwell, leaning ceiling slab, and crawlable under-slab void pocket is the physical consequence of a specific intact, lived-in building failing at instant `t`.

Rather than generating ruins from scratch, Sillage **branches directly from any live `L2` daily-operation snapshot** along a unified four-stage OpenUSD + PhysX causal lifecycle (`L1 → L2 → L3 → L4`):

```mermaid
flowchart LR
    Shell["Empty Building Shell\nRoom → Wing → Floor → Building"] -->|"Top-Down Reverse Inference\n+ Irregular Wing Partition"| L1["L1 · Intact 5-Layer OpenUSD\n6 Themes · 36 Room Roles"]
    L1 -->|"Robot-Free SimLife +\nLocation-Bound 3D Fields"| L2["L2 · Living Snapshot(t)\n0.0 m Exact Restore + L1→L2 Ledger"]
    L2 -->|"Snapshot Branching\n0-Relocation D7 + 4-Batch PhysX"| L3["L3 · Causal Post-Disaster\n0.0 mm Drift + OBB Crawl Voids"]
    L3 -->|"Frozen Geometry +\nOffline Provenance Queries"| L4["L4 · Multi-Variant Tasks\nContinuous L2 + N Survivor Sets"]
```

- **Complete Pre-Disaster Living Prior**: Every wall, floor load, room role, and even items moved minutes earlier by `SimLife` occupants persist into the collapse initial condition.
- **Zero-Relocation Natural Physics (`relocated = 0`)**: Load-bearing floor breaches open naturally under populated upstairs rooms; structural slabs, primary furniture, collateral clutter, and rubble settle sequentially in 4 PhysX batches (`0.0 mm` post-bake drift).
- **Real Crawlable Void Topology**: 3D OBB vertical slicing recovers genuine under-slab crawl pockets that naive axis-aligned bounding boxes erase.
- **Zero-Simulator Provenance**: Dual-stage `diff_lifecycle(L1, L2, L3)` tracks every object's exact daily-use vs. disaster history without booting a GPU simulator.

### Positioning Against Related Paradigms

Sillage synthesizes architectural scale, autonomous human life, and physics-baked collapse into one continuous, robot-agnostic world-evolution substrate:

| Related Work | Core Strength | Sillage's Differentiated Contribution |
|---|---|---|
| **ProcTHOR** | Large-scale procedural indoor room generation | **Multi-floor modular buildings** with irregular interlocking wings, vertical cores, and **continuous temporal evolution** |
| **MANSION** *(CVPR 2026)* | Multi-floor architectural zoning, stairs & elevators at 1,000+ building scale | **Post-generation autonomous life & state evolution** (`L1 → L2 → L3`) plus empty-shell reverse inference & OpenUSD 5-layer decoupling |
| **SimLife** | Long-horizon human daily routines and behavioral patterns | **Cross-building reusable multi-floor occupants** coupled physically to **location-bound 3D spatial disturbance fields** |
| **RubbleSim** | Physics-driven rubble settling and internal crawlable voids | **Pre-disaster living architectural priors** and **object-level `L1 → L2 → L3` causal correspondence** (zero random rubble synthesis) |
| **DisasterWorld** | Procedural disaster environments, physics settling & multi-robot SAR | **Indoor object-level pre/post-disaster pairing** with controlled snapshot-branched evolution, continuous `L2` occupants & frozen `L4` variants |

---

## 2. Whole-Building Modularity & Six Unmistakable Worlds

Sillage does not stitch isolated single rooms together — it builds coherent **multi-story architectural volumes** whose structural geometry directly drives function, circulation, daylighting, and interior identity.

<p align="center">
  <img src="docs/assets/whole_building_modularity.jpg" alt="Whole-Building Cross-Sections and 3-Floor Irregular Blueprints" width="100%"/>
</p>

- **True Multi-Floor Structural Diversity**: Compare the **3-story Hospital Clinic** (21 rooms, wheelchair triage, emergency bay, stepped exam clinics, inpatient wards), the **2-story 4.2 m Tall Warehouse Factory** (industrial loading docks, yellow hydraulic pallet jacks, pallet stacks, safety cones, freight elevator), and the **3-story Skylit Retail Mall** (open multi-level glass-railed atrium overlooking ground plaza).
- **Exact Reverse-Inferred Blueprints**: As shown in the bottom row above, every floor is partitioned into non-rectangular interlocking polygons with verified shared walls, hinged doors, daylight exterior windows, U-stairwells, elevator shafts, and oriented furniture + Hunyuan3D specialty footprints.

Across all **6 aligned themes** (`hospital_clinic`, `office_lab`, `dorm_apartment`, `warehouse_factory`, `retail_mall`, `hotel_residence`), every empty shell yields an unmistakably distinct world spanning **36 domain-specific room roles**:

<p align="center">
  <img src="docs/assets/six_themes_showcase.jpg" alt="Six Unmistakable Worlds Signature Interiors" width="100%"/>
</p>

---

## 3. Robot-Free Living World (`SimLife`) & 3D Spatial Fields

An empty building is only a stage; **human life and spatial physics make it a world.** Sillage evolves every compiled building autonomously — zero robot required — while binding physical disturbances directly to 3D space:

<p align="center">
  <img src="docs/assets/living_world_simlife.jpg" alt="Robot-Free SimLife Occupants and Door-Gated Smoke Diffusion" width="100%"/>
</p>

- **5 Persistent, Snapshot-Recoverable Living Side Effects** (`0.0 m` exact disk restore error):
  1. **Hinged door angles** left ajar or closed after passage (`45.0°` live PhysX actuation verified)
  2. **Collision-free cart/trolley relocation** (hospital crash carts, hotel brass bellhop trolleys, warehouse pallet jacks, retail stock carts checked against true floor-wide 2D footprints)
  3. **Tabletop item placement & retrieval** via collision-free receptacle slot sampling
  4. **Room lighting circuit switches** toggled on occupancy entry/exit
  5. **Floor-bound wet spills & cleaner dispatch** strictly isolated to the originating floor slab
- **4 Unified Location-Bound 3D Spatial Fields**:
  - **Door-Gated 3D Smoke Diffusion**: As shown above, identical pharmacy smoke remains contained (`ρ = 0.040`, RGB MAE `0.098`) when a door is closed (`0°`), and plumes directly into the corridor (`ρ = 0.605`, RGB MAE `72.149`) when an occupant leaves that door ajar (`75°`).
  - **3D AABB Wind Forces**: Acts directly on dynamic PhysX bodies inside a doorway zone (`4.027 m` box displacement inside vs. `0.0 m` outside and `0.0 m` directly upstairs on 2F).
  - **Floor-Isolated Surface Friction**: Wet spill friction (`μ_s = 0.22`) never bleeds across vertically stacked floor slabs (`μ_s = 2.0` on adjacent floors at identical XY).
  - **Concave-Polygon Window Glare**: Outward glare azimuths computed from true 2D room polygon wall normals, including recessed L-shaped facades.

---

## 4. Causal Post-Disaster Evolution (`L1 → L2 → L3 → L4`)

Branching from a live `L2` snapshot turns pre-disaster architecture and daily human traces into the **exact physical initial condition** for structural failure:

<p align="center">
  <img src="docs/assets/causal_disaster_evolution.jpg" alt="Causal Post-Disaster Evolution Gallery" width="100%"/>
</p>

- **Zero-Relocation Natural Cross-Floor Collapse (`Panels 1–3`)**: In `hospital_clinic`, a natural floor slab breach opens directly beneath loaded 2F clinical rooms (`relocated = 0`); **20 upstairs objects** tumble naturally through the 2F opening into the 1F triage lobby across 4 sequential PhysX settling batches, stabilizing at **`0.0 mm` post-bake drift** while **90 OBB-sliced crawlable void cells** emerge beneath tilted debris.
- **Living-Prior Causality in Action (`Panel 4`)**: In `hotel_residence`, a SimLife concierge pushes the golden brass bellhop trolley out of the lobby into the corridor during `L2` daily operations; when `L3` strikes, the 2F king bed and walnut luggage rack crash directly into the exact floor space vacated minutes earlier.
- **Multi-Mode Structural Failures (`Panels 5–6`)**: Supports cross-floor slab breaches (`D7`), industrial rack-on-pallet-jack collapses, leaning roof slabs carving triangular crawl pockets, and concrete rubble severing U-stairwell vertical egress (`D8`).

---

## 5. Empirical Verification Across All 6 Aligned Themes

Every theme below was built purely via **empty-shell reverse inference** and verified end-to-end (`L1 → L2 → L3 → L4`) under **NVIDIA Isaac Sim 5.1 (PhysX + RTX + `omni.anim.people`)** on a single RTX 4090 GPU:

| Theme | Floors / Rooms (Irregular) | L1 / L3 30s Drift | Door Probe | Live Actors / Anim Miss | Restore Err | Cross-Floor Falls (`reloc=0`) | OBB Voids Recovered | Stage Leaks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hospital_clinic`** | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **20** | **90** | **0** |
| **`office_lab`** | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **21** | **49** | **0** |
| **`dorm_apartment`** | 3F / 21 (9) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **19** | **98** | **0** |
| **`warehouse_factory`** | 2F / 14 (7) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **17** | **72** | **0** |
| **`retail_mall`** | 3F / 24 (8, atrium) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **18** | **84** | **0** |
| **`hotel_residence`** | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **15** | **52** | **0** |

See [docs/benchmark_results.md](docs/benchmark_results.md) for the full quantitative matrix (including elevator trips, shared-resource contention, continuous `L2` occupants, frozen `L4` survivor sets, and spatial-field physical controls).

---

## 6. Three-Tier Quickstart & Reproduction

Start immediately on a CPU laptop with zero GPU, zero Isaac Sim, and zero external 3D asset packs — then scale smoothly to OpenUSD compilation and RTX/PhysX simulation:

### Tier 0 · Pure Python (~30 seconds, CPU only, no OpenUSD)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. Inspect bundled L1 -> L2 -> L3 causal hospital provenance immediately
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# 2. Run the full Empty Shell -> L1 -> L2 -> L3 -> L4 lifecycle from scratch
sillage themes
sillage plan --theme hospital_clinic --out outputs/plan.json
sillage build --theme hospital_clinic --spec-only --out outputs/L1
sillage run --spec outputs/L1 --duration 120 --snapshot-at 60 --spec-only --out outputs/live
sillage branch --l2 outputs/live/L2_snapshot --l1 outputs/L1 --spec-only --out outputs/L3
sillage inspect --world outputs/L3
```

### Tier 1 · Pure OpenUSD 5-Layer Compilation (~2 minutes, no Isaac Sim)

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
pytest -q   # 78/78 tests passing

python examples/01_empty_shell_to_usd.py
python examples/02_simlife_and_l2_snapshot.py
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/04_custom_embodiment_and_hdf5.py
```

### Tier 2 · NVIDIA Isaac Sim 5.1 GPU PhysX & RTX Rendering

See [docs/quickstart.md](docs/quickstart.md) and [configs/env.example.sh](configs/env.example.sh) for GPU environment setup, optional photorealistic asset mounting (PolyHaven CC0, GRScenes-100, NVIDIA Isaac Assets, Hunyuan3D 2.0), and reproducing all 6 themes via `scripts/run_all_themes_isaac.py`.

---

## 7. Dependencies, Open-Source Governance & Citation

- **License**: **Apache-2.0** (see [LICENSE](LICENSE)). Clear separation between Sillage's Apache-2.0 codebase, runtime dependencies (`usd-core`, Isaac Sim 5.1, Pydantic, NumPy, h5py), optional external asset packs, and academic references is documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md).
- **Author**: **Hansheng LIANG** *(Beijing Institute of Technology)*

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
