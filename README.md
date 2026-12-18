<div align="center">

# Sillage: Code-as-World OpenUSD Infrastructure for Living & Multi-Disaster 3D Environments

Hansheng LIANG · Beijing Institute of Technology

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-2563eb?style=for-the-badge" alt="English"></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/中文-e5e7eb?style=for-the-badge" alt="中文"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Release-v1.0.0-059669" alt="Release v1.0.0"></a>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/Architecture-OpenUSD_5--Layer-blue" alt="Architecture"></a>
  <a href="docs/quickstart.md"><img src="https://img.shields.io/badge/Quickstart-3--Tier_Guide-teal" alt="Quickstart"></a>
  <a href="docs/benchmark_results.md"><img src="https://img.shields.io/badge/Benchmarks-Full_Suite-green" alt="Benchmarks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-lightgrey" alt="License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python"></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/fig1-sillage.jpg" alt="Sillage — multi-floor topologies, 20-story skyscraper streaming, 4-tier glass-partition interiors, autonomous SimLife priors, Voronoi rebar breaches, coupled fire-smoke-LWIR sensing, and corridor floods" width="100%"/>
</p>

> ***Sillage*** *(French `/si.jaʒ/`: the lingering wake or trace left in space)* — referring both to the persistent physical traces of daily human activity inside a building and to the pre-disaster architectural prior that remains legible after failure strikes.
>
> **Sillage** is an OpenUSD simulation and data infrastructure built on the **Code-as-World** paradigm, designed to batch-produce physically faithful, editable, and causally evolving 3D indoor worlds and paired datasets for scaling embodied AI (VLA, EQA, and perception-locomotion).

---

## 🎯 Motivation & Code-as-World

Scaling embodied intelligence requires large volumes of physically consistent 3D environments and longitudinally grounded training data. Across existing simulation stacks, three structural tensions commonly appear:

1. **Fidelity vs. Scale-Up**: Hand-authored scenes achieve strong visual and physical realism, yet remain expensive to diversify, locally revise, or scale vertically into multi-story and high-rise buildings. Conventional procedural pipelines scale in volume, but frequently stay limited to static single-floor templates with sparse interiors.
2. **Loss of Pre-Disaster Priors & Causal Evolution**: Most indoor simulators remain static unless actuated by a robot, while post-disaster benchmarks are typically assembled from standalone rubble piles. Yet **pre-disaster historical priors—floorplan layout, room semantics, door hinge states, furniture placement, and routine human traces—carry high-value information for post-disaster localization, search under occlusion, and reasoning**. Without a continuously running pre-event building underneath, it is difficult to preserve those cues or construct controlled, single-variable counterfactual comparisons.
3. **Fragmented Environment & Data Pipelines**: Scene authoring, autonomous crowd simulation, online locomotion control, and offline VLA/EQA dataset export often depend on incompatible formats, preventing a single audited physical world from serving multiple downstream research tasks.

**Sillage approaches this via Code-as-World**: rather than treating 3D environments as opaque static meshes, the full world—multi-floor or 20-story architecture, 4-tier interior dressing, autonomous living activity, 3D physical fields, cascading multi-hazard dynamics, and ground-truth schemas—is specified as **typed, composable, versionable code** (`WorldSpec`) and deterministically compiled into a **non-destructive 5-layer OpenUSD stage** (with on-demand floor-payload streaming for high-rise towers). Every world can be locally edited with zero drift on untouched rooms, evolved robot-free into exact-rollback snapshots, forked in place into coupled multi-hazard or single-variable counterfactual branches, independently audited on disk USD, and consumed in batch by both online locomotion policies and offline VLA/EQA data pipelines.

<p align="center">
  <img src="docs/assets/fig2-architecture.png" alt="Sillage Code-as-World causal lifecycle from L1 programmatic worlds through L2 autonomous living and L3 coupled multi-hazards to L4 embodied scale-up" width="100%"/>
</p>

---

## 📰 News

- **[2026-12]** **Sillage v1.0.0 unified release** — consolidates the full Code-as-World stack: 6 non-isomorphic multi-floor skeletons, **20-story mixed-use skyscraper with OpenUSD `[k-1..k+1]` active-floor streaming**, **4-tier rich living interiors with transparent glass partitions**, multimodal authoring (CAD/JSON, NL, sparse photos), **cascading multi-hazard DAG** (Voronoi rebar fracture, coupled fire/smoke/LWIR thermal IR/sprinklers, flood buoyancy, active evacuation & door-gated 3D acoustics), single-variable counterfactual `BranchManager`, `WorldEnv` / `IsaacLabWorldAdapter`, offline query & HDF5/EQA exporters, 10 runnable examples, and 3 pre-baked demo bundles.
- **[2026-12]** **CPU-only inspection & export** — inspect bundled `L1 → L2 → L3` hospital worlds, run 20-story skyscraper planning and cascading hazard dynamics, or export 5-family evidence-traceable EQA datasets in pure Python without a GPU. See [Quick Start](#-quick-start).

## 🚀 Release Roadmap

- [x] 6 non-isomorphic multi-floor skeletons, 4-tier glass-partition interiors & zero-drift `WorldEditor` — [architecture](docs/architecture.md)
- [x] 20-story mixed-use setback skyscraper & OpenUSD `[k-1..k+1]` active-floor streaming — [`examples/09`](examples/09_skyscraper_streaming.py)
- [x] Multimodal authoring (CAD/JSON, empty-shell reverse inference, NL + VLM critic, few-photo Real-to-Sim + Physics QA Gate) — [`examples/01`](examples/01_empty_shell_to_usd.py) · [`05`](examples/05_custom_llm_provider.py) · [`06`](examples/06_custom_asset3d_provider.py)
- [x] Robot-free `SimLife` occupants, living entropy (`T0 → T2`) & 3D spatial physical fields — [`examples/02`](examples/02_simlife_and_l2_snapshot.py)
- [x] Cascading multi-hazard DAG (Voronoi rebar, coupled fire/smoke/LWIR/outage, flood buoyancy, evacuation & 3D acoustics) + 5-axis `BranchManager` — [`examples/03`](examples/03_snapshot_branch_and_lifecycle_diff.py) · [`07`](examples/07_custom_disaster_operator.py) · [`10`](examples/10_cascading_fire_flood_dag.py)
- [x] Zero-leak `WorldEnv` / `IsaacLabWorldAdapter`, lossless replay, offline SDK & HDF5/EQA exporters — [`examples/04`](examples/04_custom_embodiment_and_hdf5.py) · [`08`](examples/08_downstream_vla_eqa_exporter.py)
- [x] Pre-baked multi-stage & multi-disaster demo bundles (`3.3 MB`) — [`demo_data/`](demo_data/)
- [ ] Multi-building urban districts & indoor-to-outdoor transitions
- [ ] Public multi-robot search-and-rescue benchmark & large-scale pre-baked world corpus

---

## ✨ Core Capabilities

### 🏗️ 1. Programmatic Architecture, 4-Tier Interiors & Skyscraper Streaming (`L1`)
- **Non-Isomorphic Topologies, Arbitrary Oblique Polygons & Vertical Scale**: Six distinct multi-floor skeletons (`dual_core_split`, `l_wing`, `single_corridor`, `u_courtyard`, `atrium_gallery`, `loop_ring`) spanning 36 semantic room roles, **general non-orthogonal/chamfered/concave 2D room polygons** (ear-clipped extruded slabs, arbitrary-angle walls, continuous-yaw glass partitions, and real PhysX `RevoluteJoint` doors aligned to diagonal walls), plus a **20-story mixed-use setback skyscraper** (scalable up to 60 floors; default `73.5 m`, retail podium → refuge transfer floors → glass offices → hotel crown, 138 rooms, 1,303+ props, dual elevator banks, and dual U-stairwell cores).
- **Constant-VRAM OpenUSD Streaming**: `compile_streaming_tower` + `ActiveFloorStreamer` mount high-rise stages with `Usd.Stage.LoadNone` and dynamically stream only the active `[k-1, k, k+1]` floor payloads (`≤ 3/20` floors resident, holding GPU VRAM flat at `6.06–6.73 GB`).
- **4-Tier Living Interiors & Multimodal Authoring**: Procedural blueprints, DXF/JSON/raster floorplans, empty-shell reverse inference, natural language with a VLM critic, and sparse indoor photos (with pluggable `LLMProvider` / `Asset3DProvider` behind a **Physics Ingest QA Gate**) all compile into one typed `WorldSpec`. Rich interior dressing populates 4 hierarchical tiers (`≥ 14` props/room) with transparent aluminum-framed glass partitions, 40 PBR surface variants, time-of-day lighting, and local `WorldEditor` patching (`0.0 m` drift on untouched rooms).

### 🚶 2. Robot-Free Living World & Pre-Disaster Priors (`L2`)
Before any robot enters, `SimLife` occupants traverse stairs, hinged doors, and elevators, queue at doorways, push carts, and leave floor-bound physical traces alongside configurable living entropy (`aging_days`, `entropy_level`, `T0 → T2` clutter). These living states couple directly to location-bound 3D physical fields (3D AABB wind, floor-isolated friction, door-gated smoke diffusion, and window glare) and freeze into exact-rollback `L2` snapshots—retaining the full pre-event structural, semantic, and behavioral prior as ground truth for post-disaster reasoning.

<p align="center">
  <img src="docs/assets/fig3-scale-and-living.jpg" alt="Six non-isomorphic multi-floor topologies, 20-story skyscraper with OpenUSD active-floor streaming, 4-tier glass-partition interiors, and door-gated SimLife smoke coupling" width="100%"/>
</p>

### 🌋 3. Coupled Multi-Hazard Causality & Counterfactual Branching (`L3`)
From any immutable `L2` snapshot, `BranchManager` forks copy-on-write worlds with entity-isolated deterministic RNG (`BLAKE2b`) and zero pre-impact object relocation. Rather than stacking independent visual effects, `CascadingHazardDAG` and modular PhysX operators link hazards along explicit physical causal pathways:
- **Structural Fracture, Fallen Beams, Random Collapse & Crawl Voids**: Irregular Voronoi concrete slab/wall breaches (axis-aligned and oblique) with protruding steel rebar, tilted bridging `fallen_beam` girders, and multi-room `sample_random_collapse_plan()` scenarios drop upper-story furniture and masonry under gravity into intact lower rooms, creating disk-USD audited 3D OBB crawl voids (`0` USD penetrations), opening cross-floor pathways, and scheduling seismic mainshock + aftershock runtime impulses.
- **Coupled Fire, Buoyant Smoke, LWIR Thermal IR & Electrical Outage**: Two-zone compartment fire HRR simultaneously drives surface soot charring, door-angle-gated buoyant smoke stratification (`0°` sealed vs. `75°` corridor spill), overhead sprinkler actuation (`68 °C` with wet-floor side effects), circuit-isolated power outages and elevator stalls, and pixel-aligned **smoke-penetrating LWIR Thermal IR (`8–14 μm`)** alongside dual clean vs. degraded RGB-D streams.
- **Floor-Isolated Hydrology, Freeform Puddles, Drainage & Buoyancy**: Polygon-exact, volume-conserving shallow flood propagation (plus arbitrary cross-room freeform `SpatialFieldSpec.polygon_xy` puddles) respects room thresholds, drains downward through structural breaches and stairwells, applies wet-floor slip friction, and computes per-prop Archimedes buoyancy and drag (lightweight furniture floats; heavy fixtures stay grounded).
- **Active Evacuation & Door-Gated 3D Acoustics**: Occupants dynamically reroute around fire, flood, and blocked cores; trapped survivors fall back to shelter-in-place and emit door-gated 3D distress acoustics (`+15 dB` attenuation delta across open vs. closed hinges).
- **Single-Variable Counterfactuals**: Controlled A/B interventions along 5 axes (`door_angle`, `power_elevator_outage`, `l2_prop_move`, `disaster_kind_severity`, `trigger_time`) keep unaffected rooms strictly identical (`0` discrete drift).

<p align="center">
  <img src="docs/assets/fig4-causal-disasters.jpg" alt="Voronoi concrete slab breach with exposed rebar and cross-floor provenance, coupled fire with rising smoke and pixel-aligned LWIR thermal IR, and floor-isolated corridor floods" width="100%"/>
</p>

### 🤖 4. Embodied Scale-Up Runtime & Dataset Production (`L4`)
One disk-USD audited world serves both online control and offline multimodal data generation:
- **Embodiment-Agnostic Realtime Runtime**: `WorldEnv` and `IsaacLabWorldAdapter` support swappable embodiments (`Lynx S10` quadruped, differential-drive robot, 6-DoF free camera) with zero-leak `reset()`, `switch_branch()`, `set_curriculum()`, and full-precision lossless tick-aligned replay—exposing local elevation/clearance slices, unified floor friction and water depth, door/elevator states (including streamed high-rise floors), contact forces, and dual-channel clean vs. degraded RGB-D + Thermal IR.
- **Zero-Simulator Offline Query & Export**: Pure-Python `OfflineWorldQuery` answers object provenance, reachability, visibility, lifecycle diffs, and counterfactual branch diffs without launching a simulator, paired with synchronized dual-channel HDF5 trajectory export, 5-family 100%-traceable EQA JSONL generation, and frozen JSON Schema export (`sillage schema export`).

---

## 📁 Repository Layout

```text
src/sillage/
  specs/          typed WorldSpec, Structure, Scenario & WorldManifest schemas
  worldgen/       6 skeletons, 20F skyscraper, 4-tier dresser, OpenUSD & streaming compiler, Voronoi/DAG damage
  authoring/      declarative WorldEditor (10 patch ops) & CAD/text/photo/empty-shell importers
  providers/      pluggable LLMProvider, Asset3DProvider (+ Physics QA Gate) & GeometryPriorProvider
  runtime/        WorldEnv, IsaacLabWorldAdapter, BranchManager, SimLife, living entropy, fire/flood/acoustics/evac
  queries/        live stage queries & zero-simulator OfflineWorldQuery / diff_branches
  exporters/      synchronized dual-channel HDF5 trajectories & 5-family EQA JSONL
  verification/   independent re-opened disk-USD truth auditor
demo_data/        bundled hospital L1/L2/L3 manifests + 3 multi-disaster bundles (3.3 MB)
examples/         10 runnable scripts (01–04 lifecycle/env · 05–08 plugins/exporters · 09–10 skyscraper/hazard DAG)
schemas/v1.0/     6 frozen v1.0 JSON Schema contracts (WorldSpec, WorldManifest, Structure, Disturbance, SpatialField, Actor)
scripts/          asset downloader, registry builder & full 6-theme Isaac Sim pipeline
tests/            198 Tier 0/1 unit, contract & regression tests (pytest)
docs/             architecture, tiered quickstart, asset guide & full verification benchmarks
```

All authoring and simulation workflows share one unified CLI across all hardware tiers:

```bash
sillage {themes | plan | build | run | branch | inspect | schema}
```

---

## 🏃 Quick Start

**1. Hardware Tiers & Installation**

| Tier | Requirements | Install | Capabilities |
|---|---|---|---|
| **Tier 0** | Python 3.10+ (CPU only) | `pip install -e .` | Modular & 20F skyscraper planning, offline SimLife/entropy, cascading fire/flood/evac/acoustics, counterfactual diffs, EQA/HDF5 export |
| **Tier 1** | Python + `usd-core` (CPU) | `pip install -e ".[dev]"` | Everything in Tier 0 + 5-layer OpenUSD & streaming tower compilation (`--procedural-only`) + full `pytest` suite |
| **Tier 2** | Linux GPU + NVIDIA Isaac Sim 5.1 | See [docs/quickstart.md](docs/quickstart.md) | Full GPU PhysX settling, batched multi-disaster baking, `omni.anim.people` crowds, RTX rendering |

```bash
git clone https://github.com/Hansheng-LIANG/Sillage.git
cd Sillage
pip install -e ".[dev]"   # or `pip install -e .` for Tier 0 pure Python
```

<a id="assets"></a>
**2. Bundled Data, Optional Assets & Providers** — all Tier 0/1 workflows and Tier 2 `--procedural-only` builds run with **zero external downloads**:

| Component | Used By | Source |
|---|---|---|
| `demo_data/L1_intact..L3_natural_d7` & `demo_data/bundles/` | Tier 0/1 instant inspection, counterfactual diffs & EQA demos | Bundled in repo (`3.3 MB`) |
| Built-in procedural geometry & 40-PBR specs (`--procedural-only`) | Tier 1 OpenUSD/streaming compilation & Tier 2 asset-free PhysX runs | Bundled (zero downloads) |
| PolyHaven PBR / GRScenes-100 / NVIDIA Isaac Assets / OpenVDB | Tier 2 photorealistic meshes, MDL materials, volumetric fire/smoke & skeletal crowds | Optional — [assets & dependencies](docs/assets_and_dependencies.md) |
| `LLMProvider` (`Qwen4Provider` or any OpenAI-compatible API) | Natural-language authoring, VLM critic & photo scene-graph parsing | Optional plugin (`providers/`) |
| `Asset3DProvider` (`Hunyuan3DAssetProvider`) | Long-tail Image-to-3D assets via Physics Ingest QA Gate | Optional plugin (`providers/`) |

**3. Core Workflows** — choose the entry point matching your task:

```bash
# a) Instant zero-sim inspection & lifecycle diff on bundled demo_data (CPU, ~2s)
sillage themes
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# b) Compile a rich 4-tier building or a 20-story streaming skyscraper into OpenUSD
sillage build --theme hospital_clinic --dressing rich --procedural-only --out outputs/hosp_L1
sillage build --theme skyscraper_mixed --floors 20 --streaming --dressing rich --procedural-only --out outputs/tower_20f
python examples/01_empty_shell_to_usd.py
python examples/09_skyscraper_streaming.py

# c) Evolve robot-free living traces (L2) and fork cascading multi-hazard / counterfactual branches (L3)
sillage run --spec outputs/hosp_L1 --duration 120 --snapshot-at 60 --entropy afternoon_cluttered --procedural-only --out outputs/hosp_live
sillage branch --l2 outputs/hosp_live/L2_snapshot --l1 outputs/hosp_L1 --hazards earthquake,fire,flood --procedural-only --out outputs/hosp_L3
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/10_cascading_fire_flood_dag.py

# d) Pluggable authoring providers, WorldEnv runtime, HDF5 trajectories, EQA export & frozen schemas
python examples/04_custom_embodiment_and_hdf5.py
python examples/05_custom_llm_provider.py
python examples/06_custom_asset3d_provider.py
python examples/07_custom_disaster_operator.py
python examples/08_downstream_vla_eqa_exporter.py
sillage schema export --out outputs/schemas
pytest -q
```

For **Tier 2 GPU** (6-theme PhysX settling, `omni.anim.people`, and RTX rendering in NVIDIA Isaac Sim 5.1):

```bash
"${ISAAC_SIM_PATH}/python.sh" scripts/run_all_themes_isaac.py --stage build_all --procedural-only --out outputs/tier2
```

See [docs/quickstart.md](docs/quickstart.md) and [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md) for Isaac Sim setup, optional asset indexing, and per-theme verification stages.

**4. World Bundle Contract & Offline Python Query** — every compiled world follows one uniform 5-layer OpenUSD layout on disk (when `--streaming` is enabled on skyscrapers, per-floor payloads live under `floors/floor_XX/floor_XX.usda` alongside `00_tower_shell_proxy.usd`, `00_tower_vertical_cores.usd`, and `tower_streaming_index.json`, with file-level `.sillage_managed.json` tracking for safe overwrites):

```text
outputs/hosp_L1/
  world.usda                  non-destructive SubLayer / Payload root
  01_architecture.usd         floors, cutout walls, glass partitions, hinged doors, stairs & elevators
  02_interactive_props.usd    physically normalized furniture & 4-tier life-trace props
  03_dynamic_actors.usd       SimLife occupant rigs & waypoint metadata
  04_disturbance_env.usda     HDRI, circuits, emergency lights, char decals & smoke volumes
  05_physics_overrides.usda   low-friction spills, flood drag & spatial force metadata
  source_spec.yaml            typed WorldSpec (also mirrored to world_spec.yaml; zero-USD readable)
  world_manifest.json         exact 3D object ground truth, topology & audit hashes
```

Query any compiled world or pre-baked bundle directly in pure Python:

```python
from sillage.queries.offline import OfflineWorldQuery, diff_lifecycle

q = OfflineWorldQuery("demo_data/L3_natural_d7")
print(q.summary_3d()["num_floors"], q.void_pockets()["void_cells"])

diff = diff_lifecycle("demo_data/L1_intact", "demo_data/L2_snapshot", "demo_data/L3_natural_d7")
print(diff["L1_to_L2_changed_count"], diff["L2_to_L3_changed_count"], diff["cross_floor_falls_count"])
```

---

## 📊 Verification & Benchmarks

Batch production quality is guarded by an independent re-opened disk-USD truth auditor in NVIDIA Isaac Sim 5.1 alongside Tier 0/1 CPU regression tests. Detailed per-theme tables, isolation controls, and galleries are documented in [docs/benchmark_results.md](docs/benchmark_results.md).

| Verification Dimension | Scope | Measured Result |
|---|---|---|
| **6-Theme Lifecycle & Disk-USD Audit** | 6 themes (`L1 → L2 → L3 → L4`, Isaac Sim 5.1) | **6/6 pass**, `0/90` L4 slab intersections, `0/128` L2 prop errors, `0/36` actor errors, `43/43` hinged doors, `0.0 mm` settle drift |
| **Topology Diversity, 4-Tier Dressing & Skyscraper Streaming** | 6 skeletons × 36 roles + 20F setback tower + `WorldEditor` | **6/6** unique topology graphs, **2.1×–3.3×** rich prop density (`≥ 14` props/room), **20F** (`73.5 m`, 138 rooms) streaming `≤ 3/20` floors at **`6.06–6.73 GB`** flat VRAM, `0.0 m` untouched-room edit diff |
| **Multimodal Authoring & Physics QA Gate** | 20 floorplans + 3 NL/edit worlds + 3 Photo Real-to-Sim worlds | **20/20** floorplans, **9/9** NL edit rounds, **3/3** Image-to-3D worlds (`0.0 mm` PhysX drift) |
| **Coupled Multi-Hazard DAG & Counterfactual Isolation** | 15 GPU disaster branches + 16 counterfactual pairs + Voronoi/thermal/flood/evac/acoustics | **15/15** GPU branches pass, `0` USD void penetrations, `0` OOB, **16/16** pairs with `0` unaffected-room discrete diffs, `+15 dB` door-gated acoustic contrast, strict flood volume conservation |
| **Runtime Stability, Oblique Kernel & Data Exporters** | `WorldEnv` (50 CPU / 20 GPU resets) + GPU HDF5 & 5-family EQA + Oblique 2D Boolean / 15-axis Wall & Rubble SAT / Hardened GPU V1–V8 + Tier-0 Base Wheel | **0** Prim/stage leaks, **100%** evidence traceability across **5/5** EQA families, oblique PhysX hinge (`-0.00° → 59.98°`, fixed `29/29` bodies `0.0 mm` every-step steady & transient drift), **Tier-0 no-`pxr` wheel**, **10/10** examples, **6/6** frozen v1.0 schemas & **`198`-test regression suite** (`0` failures) |

---

## 🙏 Acknowledgements

Sillage builds upon ideas, open standards, and community ecosystems across embodied AI, procedural world generation, and 3D graphics:

- **Conceptual Inspirations**: We thank the authors of **ProcTHOR**, **MANSION**, **SimLife**, **RubbleSim**, and **DisasterWorld** for pioneering procedural indoor layouts, multi-story architectural modeling, living-environment simulation, and post-disaster robotics benchmarks.
- **Open Frameworks, Models & Assets**: We gratefully acknowledge **Pixar OpenUSD**, **NVIDIA Isaac Sim & Isaac Lab** (including PhysX and `omni.anim.people`), **Qwen** (optional `LLMProvider` / VLM critic backend), **Tencent Hunyuan3D 2.0** (optional `Asset3DProvider` Image-to-3D backend), **GRScenes-100**, **PolyHaven** (CC0 PBR textures and HDRIs), and **OpenVDB**.

## 📬 Contact & Contributing

For research collaboration or inquiries, contact **hansheng.liang@bit.edu.cn**. Contributions and custom plugins (`LLMProvider`, `Asset3DProvider`, `DisasterOperator`, `EmbodimentAdapter`) are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## 📝 Citation

If you find Sillage useful for your research, please cite:

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Code-as-World OpenUSD Infrastructure for Living and Multi-Disaster 3D Environments},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {1.0.0},
  url          = {https://github.com/Hansheng-LIANG/Sillage},
  license      = {Apache-2.0}
}
```

## 📄 License

Released under the [Apache-2.0 License](LICENSE). Optional third-party simulators, asset packs, and model providers are governed by their own licenses — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
