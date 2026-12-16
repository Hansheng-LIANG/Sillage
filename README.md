<div align="center">

# Sillage: Editable Living & Multi-Disaster 3D Worlds in OpenUSD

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
  <img src="docs/assets/fig1-sillage.jpg" alt="Sillage — multi-floor modular buildings, living occupants, multimodal authoring, and causal multi-disaster evolution" width="100%"/>
</p>

> **Sillage v1.0** is an editable, high-fidelity, dynamic OpenUSD world infrastructure for embodied AI (VLA, EQA, and perception-locomotion). It builds diverse multi-floor indoor worlds from procedural blueprints, floorplans, natural language, or sparse indoor photos; simulates autonomous human life and lived-in traces with no robot present; forks physically settled multi-disaster and single-variable counterfactual branches directly from live snapshots; and exposes stable runtime, offline query, and multimodal dataset export APIs.

---

## Core Capabilities

Most indoor simulators treat environments as static single-task stages, and disaster benchmarks generate rubble from scratch without an intact building behind it. **Sillage** models the environment as a persistent, editable physical world that lives on its own first—and evolves causally from whatever state it is in.

<p align="center">
  <img src="docs/assets/fig2-lifecycle.jpg" alt="Sillage L1 to L4 lifecycle on the same 3-floor hospital building" width="100%"/>
</p>

### 1. Diverse Multi-Floor Architecture, Life-Traces & Declarative Editing (`L1`)
- **Six Non-Isomorphic Multi-Floor Skeletons (1–5F)**: `dual_core_split`, `l_wing`, `single_corridor`, `u_courtyard`, `atrium_gallery`, and `loop_ring`—eliminating single-corridor homogeneity (`6/6` unique topology graph hashes) with 36 domain room roles, architectural micro-details (LED grids, beams, columns, EXIT signs, fire hydrants, breaker boxes), and 6 theme-differentiated actuable hinged door styles.
- **Lived-In Traces & Multi-Timepoint Evolution**: `apply_life_traces` and `generate_multi_timepoint_snapshots` boost room prop realism by **2.10×–2.41×** with `0` floating/clipping/OOB violations and export synchronized `T0_morning → T1_midday → T2_evening` state transitions with per-object diffs.
- **Declarative Local Patching (`WorldEditor`)**: 10 atomic editing operators (`add/remove/move/swap_asset/set_prop_state/set_door/set_light/set_life_traces/restyle/repurpose_room`) with `0.0 m` drift on untouched rooms.

### 2. Multimodal Authoring & Pluggable Model Providers
All inputs compile into the same editable `WorldSpec` / `BuildingBlueprint` and 5-layer OpenUSD hierarchy:
- **Floorplans (`cad_json.py`, `floorplan_import.py`)**: Pure-Python DXF, multi-floor JSON, MansionWorld/ProcTHOR converters, and raster floorplans with orthogonal snapping and overlay inspection (`20/20` benchmark pass).
- **Natural Language & Iterative Editing (`text_architect.py`)**: Prompt-to-building generation, VLM visual critic auto-repair loop, and multi-round conversational local editing.
- **Few-Photo Semantic Real-to-Sim (`photo_reconstruct.py`)**: 1–N indoor photos → VLM scene graph → procedural architectural shell → catalog retrieval + bespoke Image-to-3D generation through a strict **Physics Ingest QA Gate** (`bottom_z = 0.0`, real metric scale, `support_surfaces`, `convexHull+boxProxy` colliders).
- **Pluggable Providers (`providers/`)**: OpenAI-compatible `LLMProvider` (reference `Qwen4Provider`), `Asset3DProvider` (reference `Hunyuan3DAssetProvider`), and optional `GeometryPriorProvider`.

### 3. Robot-Free Living Worlds, Multi-Disaster Evolution & Counterfactual Branching (`L2 → L3`)
- **Robot-Free `SimLife` & 3D Spatial Fields (`L2`)**: Multi-floor animated occupants walk via stairs and elevators, queue at doorways, push loaded carts, perform colocated resource handoffs, and leave floor-bound spills inside unified 3D wind, friction, door-gated smoke, and glare fields.
- **Modular Multi-Disaster Operators (`worldgen/damage/operators/`)**:
  - **Earthquake (`earthquake_irregular`)**: Serrated breach rims, exposed rebar, hanging ceiling tiles, dangling cables, slanted slabs, and continuous-OBB **locomotion recon voids** audited independently on disk USD (`0` penetrations).
  - **Fire, Smoke & Circuit-Isolated Power Outage (`fire_smoke`, `power_outage`)**: Door/breach/shaft-gated multi-room smoke diffusion, soot/char PBR decals, fire glow lights, dual-channel clean vs degraded RGB-D sensor degradation, and circuit-isolated dimming + emergency lights + coupled elevator `power_off` (`0` cross-circuit bleed).
  - **Quasi-Static Flood (`flood_water`)**: Floor-isolated, doorway-threshold-gated water depth solver (`< 1e-6 m³` volume error), translucent specular water surfaces, wet-stain decals, depth-modulated drag/low-friction patches, and buoyant small-prop drift.
  - **Composite & Continuous Curriculum**: `plan_composite_disaster(l2_spec, preset_or_ops, severity=0.0..1.0)`.
- **Strict Single-Variable Counterfactuals (`BranchManager`)**: Copy-on-write parallel branches from the same immutable `L2` snapshot with deterministic entity RNG across 5 intervention axes (`door_angle`, `power_elevator_outage`, `l2_prop_move`, `disaster_kind_severity`, `trigger_time`) and zero-simulator `diff_branches()`.

### 4. Downstream Runtime APIs, Offline SDK & Multimodal Exporters (`L4`)
- **Perception-Locomotion Realtime API (`WorldEnv` & `IsaacLabWorldAdapter`)**: Zero-leak `reset()` / `switch_branch()` / `set_curriculum()` (verified across 50 CPU resets/switches and 20 GPU resets + 4-branch GPU switches with `0` Prim/stage leaks), plus `query_local_elevation_and_clearance_slice()`, `query_surface_friction_and_water()`, `query_door_and_elevator_states()`, `capture_dual_channel_rgbd()`, and `query_contact_forces()`.
- **VLA / EQA Offline SDK & Reference Exporters (`queries/offline.py`, `exporters/`)**: Zero-simulator `query_object_history()`, `query_reachability()`, `query_visibility()`, `diff_states()`, `diff_branches()`, synchronized dual-channel RGB-D HDF5 trajectory export, and **5-family EQA JSONL generation** with **100% evidence traceability** verification.

---

## Empirical Highlights

Full M9–M12 verification tables, independent disk-USD truth audits, 3×5 GPU multi-disaster matrices, and visual galleries are in [docs/benchmark_results.md](docs/benchmark_results.md).

| Benchmark Dimension | Scope | Key Measured Result |
|---|---|---|
| **6-Theme Lifecycle & Disk-USD Audit** | 6 themes (`L1 → L2 → L3 → L4`, Isaac Sim 5.1) | **6/6 pass**, `0/90` L4 slab intersections, `0/128` L2 prop errors, `0/36` actor errors, `43/43` real hinged doors, `0.0 mm` settle drift |
| **Topology Diversity & Life-Traces** | 6 skeletons × 36 room roles | **6/6** unique topology hashes, **2.10×–2.41×** prop density, `0` float/clip/OOB, `0.0 m` untouched `WorldEditor` diff |
| **Multimodal Authoring** | 20 floorplans + 3 live NL/edit worlds + 3 live Photo Real-to-Sim worlds | **20/20** floorplans, **9/9** NL edit rounds, **3/3** Image-to-3D worlds (`62k–108k` verts, `0.0 mm` PhysX drift) |
| **Multi-Disaster & Counterfactuals** | 3 buildings × 5 GPU branches (15 total) + 16 counterfactual pairs | **15/15** GPU branches pass, `0` USD void penetrations, `0` OOB, `0.0 mm` drift, **16/16** pairs with `0` unaffected-room discrete diffs |
| **Downstream API & Exporters** | `WorldEnv` (50 CPU / 20 GPU resets) + 3 demo bundles + GPU HDF5/EQA | **0** Prim/stage leaks, `11.68 MB` dual-channel GPU HDF5, **5/5** EQA families with **100%** evidence traceability |

---

## Roadmap

- [x] Modular multi-floor generator with 6 non-isomorphic skeletons, irregular wing partitioning, empty-shell reverse inference, and 36 room roles
- [x] Lived-in life-traces layer (`T0 / T1 / T2`), declarative `WorldEditor`, and multimodal importers (DXF/JSON/raster floorplans, natural language, few-photo Semantic Real-to-Sim)
- [x] Pluggable `LLMProvider`, `Asset3DProvider` (+ Physics Ingest QA Gate), and `GeometryPriorProvider`
- [x] Robot-free multi-floor `SimLife` actors, synchronized `L2` snapshot export, exact USD rollback, and unified 3D spatial disturbance fields
- [x] Modular multi-disaster operators (irregular earthquake + recon voids, fire/smoke + circuit-isolated outage, quasi-static flood, composite curriculum) and single-variable `BranchManager`
- [x] Stable perception-locomotion `WorldEnv` / `IsaacLabWorldAdapter`, offline VLA/EQA query SDK, HDF5 & 5-family EQA exporters, 8 plugin examples, and 3 lightweight pre-baked demo bundles (`v1.0.0`)
- [ ] Larger multi-building districts and indoor-to-outdoor transitions
- [ ] Multi-robot search-and-rescue leaderboard & large-scale public pre-baked dataset release

---

## Repository Layout

```text
Sillage/
├── src/sillage/
│   ├── cli.py                # Unified CLI (themes / plan / build / run / branch / inspect)
│   ├── specs/                # WorldSpec, Structure, Scenario, WorldManifest schemas
│   ├── providers/            # Pluggable LLMProvider, Asset3DProvider (+ Physics QA), GeometryPriorProvider
│   ├── authoring/            # WorldEditor (10 patch ops) & multimodal importers (CAD/JSON, text, photo)
│   ├── worldgen/modular/     # 6 non-isomorphic multi-floor skeletons, wing partitioning, reverse inference
│   ├── worldgen/life_traces.py  # 36-role life-traces layer & T0/T1/T2 multi-timepoint generator
│   ├── worldgen/compiler/    # 5-layer OpenUSD compiler (architecture, props, lighting, colliders)
│   ├── worldgen/damage/      # Modular disaster operators (earthquake, fire_smoke, flood_water), PhysX baker, L4 sampler
│   ├── worldgen/navigation/  # 3D OBB clearance, recon-void extraction & floor-cutout traversability
│   ├── runtime/              # WorldEnv, IsaacLabWorldAdapter, BranchManager, SimLife, 3D spatial fields
│   ├── queries/              # Live stage queries & zero-simulator OfflineWorldQuery / diff_branches
│   ├── exporters/            # Synchronized dual-channel HDF5 trajectory & 5-family EQA JSONL exporters
│   ├── verification/         # Independent re-opened disk-USD truth auditor
│   └── data/                 # Bundled tabletop statistical priors (wheel-safe)
├── demo_data/                # Pre-generated L1/L2/L3 manifests + 3 multi-stage/multi-disaster bundles (3.1 MB)
├── examples/                 # 8 runnable examples (01–04 lifecycle/embodiment, 05–08 plugins/exporters)
├── scripts/                  # Full 6-theme Isaac Sim pipeline (run_all_themes_isaac.py)
├── docs/                     # Architecture, quickstart, asset guide, M9–M12 benchmark results
└── tests/                    # Automated test suite (pytest)
```

---

## Quick Start

### 1. CPU-Only (No USD or GPU Required)

```bash
pip install -e .
sillage themes
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7

# Run plugin & downstream exporter examples
python examples/05_custom_llm_provider.py
python examples/06_custom_asset3d_provider.py
python examples/07_custom_disaster_operator.py
python examples/08_downstream_vla_eqa_exporter.py
```

### 2. Pure OpenUSD Compilation & Full Offline Suite (CPU, No Isaac Sim)

```bash
pip install -e ".[dev]"
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
pytest -q
```

### 3. Full PhysX Baking, Multi-Disaster Branches & RTX Rendering (NVIDIA Isaac Sim 5.1)

See [docs/quickstart.md](docs/quickstart.md) and [docs/assets_and_dependencies.md](docs/assets_and_dependencies.md) for Isaac Sim environment setup, optional photorealistic asset catalogs, and running `scripts/run_all_themes_isaac.py` (supports `--procedural-only` for asset-free GPU runs).

---

## Citation

```bibtex
@software{liang2026sillage,
  author       = {LIANG, Hansheng},
  title        = {Sillage: Editable Living and Multi-Disaster 3D Worlds in OpenUSD},
  institution  = {Beijing Institute of Technology},
  year         = {2026},
  version      = {1.0.0},
  license      = {Apache-2.0}
}
```

## License

Released under the [Apache-2.0 License](LICENSE). Third-party runtime dependencies and optional external asset packs are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
