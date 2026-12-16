<div align="center">

# Sillage: Persistent Living & Post-Disaster 3D Worlds

Hansheng LIANG · Beijing Institute of Technology

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-2563eb?style=for-the-badge" alt="English"></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/中文-e5e7eb?style=for-the-badge" alt="中文"></a>
</p>

<p>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/Architecture-OpenUSD_5--Layer-blue" alt="Architecture"></a>
  <a href="docs/quickstart.md"><img src="https://img.shields.io/badge/Quickstart-3--Tier_Guide-teal" alt="Quickstart"></a>
  <a href="docs/benchmark_results.md"><img src="https://img.shields.io/badge/Benchmarks-6_Themes-green" alt="Benchmarks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-lightgrey" alt="License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python"></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/fig1-sillage.jpg" alt="Sillage — multi-floor modular buildings, living occupants, 3D spatial fields, and causal post-disaster collapse" width="100%"/>
</p>

> **Sillage** is an OpenUSD world engine that generates multi-floor buildings, simulates autonomous human life and 3D environmental fields with no robot present, and branches physically settled post-disaster scenes directly from live daily-life snapshots.

---

## Core Idea

Most indoor simulators treat environments as static task stages, and disaster benchmarks generate rubble from scratch without an intact building behind it. **Sillage** models the environment as a persistent physical world that runs on its own first—and fails causally from whatever state it is in.

<p align="center">
  <img src="docs/assets/fig2-lifecycle.jpg" alt="Sillage L1 to L4 lifecycle on the same 3-floor hospital building" width="100%"/>
</p>

### 1. Modular Whole-Building Composition & Reverse Inference (`L1`)
Instead of stitching isolated rooms or filling fixed templates, Sillage assembles multi-story architectural shells from modular units (`room → wing → floor → building`) with irregular interlocking wing partitions, U-stairwells, elevators, glazed exterior walls, and open multi-level atriums. Building function, floor zoning, and 36 domain-specific room roles are then inferred top-down from the empty shell geometry.

### 2. Robot-Free Living Worlds & 3D Spatial Fields (`L2`)
Autonomous multi-floor occupants live in the building with no robot present: they walk across floors via stairs and elevators, queue at narrow doorways, push carts with cargo riding in the cart frame, place or retrieve tabletop items, adjust room lighting, and leave floor-bound spills. Environmental disturbances—3D wind forces, surface friction patches, door-angle-gated smoke diffusion, and window glare—are bound to 3D space inside the building rather than scripted around a robot episode.

### 3. Causal Post-Disaster Branching (`L3`)
Post-disaster scenes are not random clutter. At any chosen time `t`, Sillage exports a synchronized `L2` snapshot and branches directly from that lived-in state: structural floor breaches open in place without relocating rooms (`relocated = 0`), and slabs, furniture, and everyday objects settle sequentially in PhysX until converged inside building bounds—preserving object identity from `L1 → L2 → L3`, true 3D orientations, and crawlable 3D OBB voids.

### 4. Decoupled OpenUSD & Offline Provenance (`L4`)
Every world compiles into a 5-layer OpenUSD hierarchy decoupled from specific robots and task definitions. Downstream tasks run on frozen `L3` geometry—preserving continuous `L2` occupants and sampling clearance-verified `L4` variants—while `diff_lifecycle` inspects daily-life vs. disaster changes per object on CPU without booting a GPU simulator.

---

## Six Building Themes

All six themes run end-to-end (`L1 → L2 → L3 → L4`) from empty-shell reverse inference through 120 s autonomous simulation and PhysX collapse in Isaac Sim 5.1. Full verification tables, audit checks, and spatial-field control experiments are documented in [docs/benchmark_results.md](docs/benchmark_results.md).

| Theme | Floors / Rooms (Irregular) | L1 Objects | 120 s SimLife (Actors · Contention · Moved) | L3 Cross-Floor Falls (Orig + Debris) | Daily→Damaged | Independent USD Audit (`L4 Isect`) |
|---|---:|---:|---|---:|---:|---:|
| `hospital_clinic` | 3F / 21 (11) | 112 | 6 actors · 2 contentions · 3 props | 18 (6 + 12) | 3 | 0/15 (3 × 5) |
| `office_lab` | 3F / 21 (11) | 127 | 6 actors · 2 contentions · 3 props | 19 (7 + 12) | 3 | 0/15 (3 × 5) |
| `dorm_apartment` | 3F / 21 (9) | 97 | 6 actors · 3 contentions · 4 props | 15 (3 + 12) | 3 | 0/15 (3 × 5) |
| `warehouse_factory` | 2F / 14 (7) | 71 | 6 actors · 3 contentions · 4 props | 18 (6 + 12) | 2 | 0/15 (3 × 5) |
| `retail_mall` | 3F / 24 (8, atrium) | 116 | 6 actors · 2 contentions · 3 props | 15 (3 + 12) | 1 | 0/15 (3 × 5) |
| `hotel_residence` | 3F / 21 (11) | 97 | 6 actors · 3 contentions · 3 props | 15 (3 + 12) | 0 | 0/15 (3 × 5) |

---

## Roadmap

- [x] Modular multi-floor V2 generator with irregular wing partitioning and empty-shell reverse inference (6 themes, 36 room roles)
- [x] Robot-free multi-floor `SimLife` actors, synchronized `L2` snapshot export, and exact USD stage rollback
- [x] Unified 3D spatial disturbance fields (wind, floor-isolated friction, door-gated smoke, polygon-normal glare)
- [x] In-place PhysX disaster branching (`L2 → L3`), 3D OBB void extraction, posture-checked `L4` variants, and offline `diff_lifecycle`
- [ ] Larger multi-building districts and indoor-to-outdoor transitions
- [ ] Multi-robot search-and-rescue benchmark suite and public pre-baked dataset release

---

## Repository Layout

```text
Sillage/
├── sillage/
│   ├── cli.py                # Unified CLI (themes / plan / build / run / branch / inspect)
│   ├── specs/                # WorldSpec, Structure, Scenario, WorldManifest schemas
│   ├── worldgen/modular/     # Multi-floor shell generator, wing partitioning, reverse inference
│   ├── worldgen/compiler/    # 5-layer OpenUSD compiler (architecture, props, lighting, colliders)
│   ├── worldgen/damage/      # In-place disaster planner, PhysX baker, L4 variant sampler
│   ├── worldgen/navigation/  # 3D OBB clearance & floor-cutout traversability
│   ├── runtime/              # SimLife multi-floor actors, 3D spatial fields, robot embodiments
│   ├── queries/              # Live stage queries & zero-simulator diff_lifecycle
│   └── data/                 # Bundled tabletop statistical priors (wheel-safe)
├── demo_data/                # Pre-generated hospital_clinic L1/L2/L3 sample manifests
├── examples/                 # Minimal Python examples (01–04)
├── scripts/                  # Full 6-theme Isaac Sim pipeline (run_all_themes_isaac.py)
├── docs/                     # Architecture, quickstart, asset guide, benchmark results
└── tests/                    # Automated test suite (pytest)
```

---

## Quick Start

### 1. CPU-Only (No USD or GPU Required)

```bash
pip install -e .
sillage themes
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# Generate L1 -> run SimLife -> export synchronized L2 -> plan L3 branch
sillage build --theme hospital_clinic --spec-only --out outputs/L1
sillage run --spec outputs/L1 --duration 120 --snapshot-at 60 --out outputs/live
sillage branch --l2 outputs/live/L2_snapshot --l1 outputs/L1 --out outputs/L3
sillage inspect --world outputs/L3
```

### 2. Pure OpenUSD Compilation (CPU, No Isaac Sim)

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
pytest -q
```

To re-sample `L4` variants directly on an already PhysX-baked `L3` directory without re-planning:

```bash
sillage branch --from-baked path/to/L3_natural_d7 --l2 path/to/L2_snapshot --l1 path/to/L1_intact --out outputs/L4_eval
```

### 3. Full PhysX Baking & RTX Rendering (NVIDIA Isaac Sim 5.1)

See [docs/quickstart.md](docs/quickstart.md) and [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md) for Isaac Sim environment setup, optional photorealistic asset packs, and running `scripts/run_all_themes_isaac.py` (which also supports `--procedural-only` for asset-free GPU runs).

---

## Citation

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Persistent Living and Post-Disaster 3D Worlds in OpenUSD},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {0.1.0},
  license      = {Apache-2.0}
}
```

## License

Released under the [Apache-2.0 License](LICENSE). Third-party runtime dependencies and optional external asset packs are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
