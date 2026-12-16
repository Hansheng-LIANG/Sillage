<div align="center">

# Sillage

### Living Multi-Floor OpenUSD Worlds & Causal Pre/Post-Disaster Data Infrastructure for Embodied AI

*Worlds that live before robots arrive — and remember what they were after disaster strikes.*

[![Version](https://img.shields.io/badge/Release-v0.2.0-EC4899.svg)](#whats-new-in-v020)
[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-10B981.svg)](pyproject.toml)
[![OpenUSD](https://img.shields.io/badge/Scene_Format-OpenUSD_5--Layer_%2B_Streaming-EA580C.svg)](docs/architecture.md)
[![Scale](https://img.shields.io/badge/Scale-6_Themes_%2B_20F_Skyscraper-7C3AED.svg)](#3-scaling-to-20-story-skyscrapers-with-openusd-active-floor-streaming)

[中文文档 (README_CN.md)](README_CN.md) · [Architecture](docs/architecture.md) · [Quickstart](docs/quickstart.md) · [6-Theme Benchmarks](docs/benchmark_results.md) · [Dependencies](docs/assets_and_dependencies.md)

</div>

<p align="center">
  <img src="docs/assets/hero_banner.jpg" alt="Sillage L1 to L4 Lifecycle Showcase" width="100%"/>
</p>

> **Sillage** *(French `/si.jaʒ/`: the lingering wake or trace left in space)* — capturing both the persistent physical traces left behind by autonomous humans living inside a building and the causal structural prior that survives inside post-disaster ruins.

### What's New in `v0.2.0`

- **4-Tier Lived-In Interior Dresser, 40-PBR Diversity & Transparent Glass Partitions**: Raises interior prop density **`2.55×–2.78×`** (`17.5–23.8` props/room) across all 6 themes with rugs, window drapery, indoor plants, wall art/whiteboards, aluminum-framed corridor glazing (`14–24` panes/building), time-of-day lighting, and **Fast-Forward Living Entropy** (`apply_living_entropy`) circadian aging.
- **20-Story Mixed-Use Setback Skyscraper & OpenUSD Active-Floor Streaming**: Scales modular generation up to **60 floors** (verified on a **20-story, 73.5 m, 138-room, 1,329-prop** tower with 3F retail podium, mechanical refuge floors, blue-glass office tower, bronze hotel crown, dual elevator banks, and dual U-stairwells). OpenUSD per-floor `Usd.Payload` streaming (`ActiveFloorStreamer`) keeps `<= 3/20` floors resident at flat **`6.06–6.73 GB`** process VRAM on a single RTX 4090.
- **Multi-Hazard Causal Evolution (Voronoi + Rebar · Fire/Thermal IR · Flood/Buoyancy · Evacuation & 3D Acoustics)**: Pure-Python 2D Voronoi slab fracture with extruded 3D prism `convexHull` meshes and protruding rusted rebar (`0` relocated, `0.0 mm` post-bake drift, `105` OBB crawl voids recovered), DAG-orchestrated `earthquake → fire → flood` cascades (`FireThermalEngine` + aligned **LWIR Thermal IR** resolving a `36.8 °C` survivor through dark smoke), volume-conserving shallow-water flooding (`0.000 m³` error) with real **PhysX Archimedes buoyancy** (`0.685 m` lift, `1.079 m` drift), hazard-aware evacuation, and door-gated 3D acoustics (`+15.0 dB` open vs. closed).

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

Sillage does not stitch isolated single rooms together — it builds coherent **multi-story architectural volumes** spanning **6 distinct structural topologies** (*T-Junction, L-Wing, Hollow Courtyard, Linear Single-Bay, Central Open-Atrium Ring, and Irregular-Wing Tower*) across **6 aligned themes** and **36 domain-specific room roles**.

### Macro · HM3D-Style Whole-Building Isometric Dollhouses (`6 Themes × 6 Topologies`)

<p align="center">
  <img src="docs/assets/six_themes_hm3d.jpg" alt="HM3D-Style Whole-Building Isometric Dollhouses Across 6 Themes and 6 Topologies" width="100%"/>
</p>

### Architecture · Irregular Wing Partitioning & Reverse-Inferred Multi-Floor Blueprints

<p align="center">
  <img src="docs/assets/whole_building_modularity.jpg" alt="Irregular Wing HM3D Cutaways and Exact 3-Floor Architectural Blueprints" width="100%"/>
</p>

- **1-to-1 Structural Coherence**: Compare the floating 3D isometric cutaway of `hospital_clinic` (top-left) directly against its exact reverse-inferred 3-floor blueprint underneath — every interlocking stepped partition wall, vertical circulation core (U-stairwell & elevator tower), hinged door, daylight window, hospital bed, and Hunyuan3D specialty asset aligns strictly in 3D space.

### Micro · Eye-Level Photorealistic Signature Interiors (`36 Room Roles`)

<p align="center">
  <img src="docs/assets/six_themes_showcase.jpg" alt="Six Unmistakable Worlds Signature Interiors" width="100%"/>
</p>

### Living Interiors (`v0.2`) · 4-Tier Dresser, 40-PBR Differentiation & Transparent Corridor Glazing

<p align="center">
  <img src="docs/assets/v02_density_before_after.jpg" alt="Sillage v0.2 Before and After Interior Density and Glass Partitions" width="100%"/>
</p>

- **Real Lived-In Trace Density (`2.55×–2.78×`)**: Unlocks 50,072 indexed assets across 4 tiers — domain hero equipment (Tier 1), soft furnishings/rugs/curtains/plants (Tier 2), wall art/signage/glass corridor storefronts (Tier 3), and collision-free tabletop micro-clutter (Tier 4) — plus fast-forward **Living Entropy** (`--entropy --aging-days 14`) that ages a newly furnished `L1` building into a cluttered `L2` lived-in snapshot in `< 1 s`.

---

## 3. Scaling to 20-Story Skyscrapers with OpenUSD Active-Floor Streaming

<p align="center">
  <img src="docs/assets/v02_skyscraper_20f.jpg" alt="Sillage v0.2 20-Story Setback Skyscraper and OpenUSD Active-Floor Streaming" width="100%"/>
</p>

- **Compound Architectural Zoning**: `build_skyscraper(num_floors=20)` composes a wide 4.2 m travertine **Retail Podium (`F00–F02`)**, dark louvered **Refuge/Mechanical Floors**, a sleek blue-glass **Mid-Rise Office Tower (`F03–F13`)**, and a stepped setback bronze **Hotel Crown (`F14–F19`)** connected by dual U-stairwells and dual low-rise/high-rise express elevator banks (`73.5 m`, `138` rooms, `1,329` props).
- **Constant-VRAM OpenUSD Streaming**: `compile_streaming_tower()` writes an always-on exterior shell proxy (`00_tower_shell_proxy.usd`) plus 20 independent per-floor OpenUSD Payloads (`floors/floor_XX/floor_XX.usda`). As an agent moves between floors `0 → 10 → 19`, `ActiveFloorStreamer` keeps only `[k-1 .. k+1]` (`<= 3/20` floors) resident via `stage.Load` / `stage.Unload`, maintaining flat **`6.06–6.73 GB`** process VRAM on a single RTX 4090 GPU.

---

## 4. Robot-Free Living World (`SimLife`) & 3D Spatial Fields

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

## 5. Multi-Hazard Causal Evolution (`L1 → L2 → L3 → L4`)

Branching from a live `L2` snapshot turns pre-disaster architecture and daily human traces into the **exact physical initial condition** for structural failure and cascading secondary hazards:

<p align="center">
  <img src="docs/assets/v02_multihazard_causal.jpg" alt="Sillage v0.2 Multi-Hazard Causal Evolution — Voronoi, Fire, Thermal IR and Flood Buoyancy" width="100%"/>
</p>

- **Voronoi Pre-Fractured Slabs & Protruding Rebar (`Panels A–C`)**: Pure-Python 2D Voronoi slab fracture extrudes watertight 3D concrete/brick prisms with `convexHull` PhysX collision and rusted rebar rods around jagged floor breach rims (`relocated = 0`, **`0.0 mm`** 30s post-bake settle across 62 dynamic bodies, **`22` OBB crawlable void cells / `105` cells recovered** from naive AABB-blocked).
- **Cascading Fire, Soot Charring & Aligned LWIR Thermal IR (`Panels D–E`)**: `CascadingHazardDAG` schedules coupled `earthquake → fire → flood` cascades. `FireThermalEngine` solves door-angle-gated two-zone thermal dynamics (`532.6 °C` upper layer, automatic `68 °C` overhead sprinklers, cumulative `soot = 1.0` PBR wall darkening) and renders an aligned **LWIR Thermal IR** camera penetrating dark smoke/shadow to resolve both the `511 °C` fire core and a `36.8 °C` human survivor (`Panel E`, right).
- **Volume-Conserving Shallow-Water Flood & PhysX Archimedes Buoyancy (`Panel F`)**: `FloodHydroEngine` conserves total injected water to **`0.000 m³` error**, drains upper-floor water downward through D7 breach holes, renders dynamic translucent water surfaces (`0.33 m` depth), and applies live PhysX Archimedes upward lift (`0.685 m`) and horizontal current drift (`1.079 m`) to submerged furniture.
- **Emergency Evacuation & Door-Gated 3D Acoustics**: `EvacuationEngine` dynamically reroutes occupants around fire/flood/blocked stairwells via hazard-weighted Dijkstra and activates `82 dB` survivor distress beacons when trapped; `AcousticPropagationEngine` propagates topology- and door-angle-gated SPL (`51.49 dB` closed vs. `66.49 dB` open, **`+15.0 dB`** isolation).

<p align="center">
  <img src="docs/assets/causal_disaster_evolution.jpg" alt="Causal Post-Disaster Evolution Gallery Across Hospital, Hotel and Warehouse" width="100%"/>
</p>

- **Cross-Theme Living-Prior Causality**: Across `hospital_clinic`, `hotel_residence`, and `warehouse_factory`, items moved by SimLife occupants during `L2` (such as a bellhop trolley wheeled out of the hotel lobby) directly shape `L3` impact geometry across natural slab breaches (`D7`), rack collapses, slanted roof slabs, and stairwell egress blockages (`D8`).

---

## 6. Empirical Verification (`v0.1` 6-Theme Parity + `v0.2` RTX 4090 Benchmarks)

Every theme below was built purely via **empty-shell reverse inference** and verified end-to-end (`L1 → L2 → L3 → L4`) under **NVIDIA Isaac Sim 5.1 (PhysX + RTX + `omni.anim.people`)** on a single RTX 4090 GPU:

| Theme | Floors / Rooms (Irregular) | L1 / L3 30s Drift | Door Probe | Live Actors / Anim Miss | Restore Err | Cross-Floor Falls (`reloc=0`) | OBB Voids Recovered | Stage Leaks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hospital_clinic`** | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **20** | **90** | **0** |
| **`office_lab`** | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **21** | **49** | **0** |
| **`dorm_apartment`** | 3F / 21 (9) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **19** | **98** | **0** |
| **`warehouse_factory`** | 2F / 14 (7) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **17** | **72** | **0** |
| **`retail_mall`** | 3F / 24 (8, atrium) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **18** | **84** | **0** |
| **`hotel_residence`** | 3F / 21 (11) | **0.0 / 0.0 mm** | 45.0° | 6/6 · **0** | **0.0 m** | **15** | **52** | **0** |

See [docs/benchmark_results.md](docs/benchmark_results.md) for the full quantitative matrix (including `v0.2.0` 4-tier density uplift, 20-story skyscraper streaming VRAM logs, Voronoi + Fire/Thermal IR + Flood/Buoyancy + 3D Acoustics GPU verification, and spatial-field controls).

---

## 7. Three-Tier Quickstart & Reproduction

Start immediately on a CPU laptop with zero GPU, zero Isaac Sim, and zero external 3D asset packs — then scale smoothly to OpenUSD compilation and RTX/PhysX simulation:

### Tier 0 · Pure Python (~30 seconds, CPU only, no OpenUSD)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. Inspect bundled L1 -> L2 -> L3 causal hospital provenance immediately
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# 2. Build a 4-tier rich hospital + fast-forward Living Entropy + Voronoi + Fire/Flood DAG
sillage build --theme hospital_clinic --dressing rich --time-of-day golden_hour --spec-only --out outputs/L1
sillage run --spec outputs/L1 --entropy --aging-days 14 --entropy-level 0.75 --spec-only --out outputs/L2_ent
sillage branch --l2 outputs/L2_ent/L2_snapshot --l1 outputs/L1 --hazards earthquake,fire,flood --fracture voronoi --spec-only --out outputs/L3

# 3. Generate a 20-story mixed-use setback skyscraper spec in seconds
sillage build --theme skyscraper_mixed --floors 20 --spec-only --out outputs/skyscraper_20f
```

### Tier 1 · Pure OpenUSD 5-Layer & Per-Floor Payload Compilation (~2 minutes, no Isaac Sim)

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --dressing rich --procedural-only --out outputs/mall_L1
sillage build --theme skyscraper_mixed --floors 20 --streaming --procedural-only --out outputs/sky20_usd
pytest -q   # 85/85 tests passing (v0.1 + v0.2 W1–W5)

python examples/01_empty_shell_to_usd.py
python examples/02_simlife_and_l2_snapshot.py
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/04_custom_embodiment_and_hdf5.py
python examples/05_skyscraper_streaming.py
python examples/06_cascading_fire_flood_dag.py
```

### Tier 2 · NVIDIA Isaac Sim 5.1 GPU PhysX & RTX Rendering

See [docs/quickstart.md](docs/quickstart.md) and [configs/env.example.sh](configs/env.example.sh) for GPU environment setup, optional photorealistic asset mounting (PolyHaven CC0, GRScenes-100, NVIDIA Isaac Assets, Hunyuan3D 2.0, OpenVDB), and reproducing all 6 themes + `v0.2` benchmarks.

---

## 8. Dependencies, Open-Source Governance & Citation

- **License**: **Apache-2.0** (see [LICENSE](LICENSE)). Clear separation between Sillage's Apache-2.0 codebase, runtime dependencies (`usd-core`, Isaac Sim 5.1, Pydantic, NumPy, h5py), optional external asset packs, and academic references is documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md).
- **Author**: **Hansheng LIANG** *(Beijing Institute of Technology)*

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Living Multi-Floor OpenUSD Worlds and Causal Pre/Post-Disaster Data Infrastructure},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {0.2.0},
  license      = {Apache-2.0}
}
```
