# Empirical Verification, Benchmarks & Ablation Results (v1.0.0)

All GPU metrics below were measured on **NVIDIA Isaac Sim 5.1 (PhysX + RTX + `omni.anim.people`)** running on NVIDIA RTX 4090 GPUs with a 50,072-entry photorealistic 3D asset & PolyHaven PBR catalog, paired with live `Qwen4-35B-A3B-FP8` (LLM/VLM) and `Hunyuan3D 2.0` (Image-to-3D) providers, plus independent disk-USD truth auditing (`sillage.verification.truth_audit`) and Tier 0/1 CPU regression testing (`pytest -q`).

---

## 1. Six-Theme Lifecycle Parity & Independent Disk-USD Truth Audit (`L1 → L2 → L3 → L4`)

Measured in a single consistent batch (`batch_20261216_131929_6b23fe9e`, **6/6 themes passing**). Every theme is generated via **empty-shell reverse inference** (`reverse_infer_from_shell=True`), partitioned into interlocking irregular wing polygons, populated with domain-specific furniture + large-room complementary groups, evolved robot-free with 6 animated SimLife actors for 120 s (real actuated hinged doors, physically colocated resource handoffs, synchronized `t = 60.0 s` / tick 3600 midpoint snapshot export & rollback check), and branched in place (`natural_in_place=True`, `relocated = 0`) into a sequential 4-batch PhysX floor-slab breach + corridor slanted-slab collapse.

| Theme | Floors / Rooms (Irregular) | L1 Objs (3D Gen) | L1 30 s Drift / Door Probe / Blocked Stairs | SimLife Moving / MultiF / Elev Trips / Anim Miss | Midpoint Restore Err / Contentions / Moved / Spills | L3 Reloc / Cross-Floor Falls (Orig + Debris) / OOB / Drift | OBB Voids (Rec) / Daily→Damaged | Independent USD Audit (`Prop/Actor/Door/Pickup/L4 Isect`) / Stage Leaks |
|---|---:|---:|---|---|---|---|---|---|
| **`hospital_clinic`** | 3F / 21 (11) | 112 (5) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 15 · **0** | **0.0 m** / 2 / 3 / 4→4 | **0** / **18** (6+12) / **0** / **0.0 mm** | 14 (9) / **3** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`office_lab`** | 3F / 21 (11) | 127 (6) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 15 · **0** | **0.0 m** / 2 / 3 / 4→4 | **0** / **19** (7+12) / **0** / **0.0 mm** | 13 (24) / **3** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`dorm_apartment`** | 3F / 21 (9) | 97 (0) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 0 (walk-up) · **0** | **0.0 m** / 3 / 4 / 6→5 | **0** / **15** (3+12) / **0** / **0.0 mm** | 22 (32) / **3** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`warehouse_factory`** | 2F / 14 (7) | 71 (12) | **0.0 mm** / 45.0° / **0** | 6/6 · 5 · 14 · **0** | **0.0 m** / 3 / 4 / 5→5 | **0** / **18** (6+12) / **0** / **0.0 mm** | 9 (9) / **2** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`retail_mall`** | 3F / 24 (8, atrium) | 116 (14) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 15 · **0** | **0.0 m** / 2 / 3 / 4→4 | **0** / **15** (3+12) / **0** / **0.0 mm** | 21 (17) / **1** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`hotel_residence`** | 3F / 21 (11) | 97 (20) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 15 · **0** | **0.0 m** / 3 / 3 / 6→4 | **0** / **15** (3+12) / **0** / **0.0 mm** | 17 (21) / **0** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |

**Independent Re-Opened Disk-USD Truth Audit (6/6 Themes, Zero Self-Certification):**
- **Exact `L2` Physical Snapshot Consistency**: **0 / 128** dynamic prop pose errors (`<= 1 mm`, `<= 0.5°` yaw) and **0 / 36** actor orientation or floor-elevation label errors; `0.0 m` midpoint rollback error and `0.0 m` 10 s continuation error.
- **Actuable Hinged Doors & Physical Spatial Handoffs**: **43 / 43** door angle deltas correspond to real `UsdPhysics.RevoluteJoint` doors (`<= 1°` ledger vs USD delta); **18 / 18** snapshot resource pickups occur physically colocated in the same room and floor.
- **Intact Multi-Floor Connectivity & Breach Cutouts**: **0 / 6** blocked stairs (`6 / 6` `all_floors_reachable = True`, including walk-up 3F `dorm_apartment`); **8 / 8** breach/atrium cutout point queries agree with grid traversal (`unsupported/blocked`).
- **Continuous Posture-Volume vs USD Slanted-Slab Clearance**: **90 / 90** sampled `L4` survivors pass exact continuous posture-volume intersection checks against re-opened `L3` USD collision slabs (`0 / 90` intersections).
- **True `L1 → L2 → L3` Causal Continuity**: **12** daily-life moved/placed objects across **5 / 6** themes are directly damaged in place by subsequent `L3` collapse (`relocated = 0`, `0` OOB escapes, `0` stage leaks).

---

## 2. Structural Diversity, Life-Traces & Multimodal Authoring

### 2.1 Six Non-Isomorphic Multi-Floor Skeletons & Life-Traces Layer (`36` Room Roles)

| Theme | Skeleton Type | Unique Topology Hash | Floors / Rooms | Base → Lived-In Props | Density Gain | Geometry Audit (Float/Clip/OOB) | 30 s PhysX Drift |
|---|---|---|---:|---:|---:|---:|---:|
| `hospital_clinic` | `dual_core_split` | `414fb1c0c38c31cb` | 3F / 39 | 155 → 341 | **2.20×** | **0 / 0 / 0** | **0.0 mm** (`208` dyn) |
| `office_lab` | `l_wing` | `9d6dea01c32fe338` | 3F / 30 | 176 → 377 | **2.14×** | **0 / 0 / 0** | **0.0 mm** (`207` dyn, `T1`) |
| `dorm_apartment` | `single_corridor` | `7c912cf89a05242b` | 3F / 21 | 97 → 225 | **2.32×** | **0 / 0 / 0** | — |
| `warehouse_factory` | `u_courtyard` | `a46b83d73bc6bea1` | 3F / 21 | 63 → 149 | **2.37×** | **0 / 0 / 0** | — |
| `retail_mall` | `atrium_gallery` | `d15f6215092d8f8d` | 3F / 28 | 114 → 239 | **2.10×** | **0 / 0 / 0** | — |
| `hotel_residence` | `loop_ring` | `f41d0c00f8cebdbb` | 3F / 33 | 115 → 277 | **2.41×** | **0 / 0 / 0** | — |

- **Topological Uniqueness**: **6 / 6** pairwise non-isomorphic default building graphs (`0` collisions).
- **Multi-Timepoint Evolution (`T0_morning → T1_midday → T2_evening`)**: On `office_lab`, prop count evolves `117 → 297 → 266` (`149` added daily objects, `10` chair angle shifts, `5` evening room dimmings) with `0.0 mm` 30 s PhysX settle drift across `207` dynamic rigid bodies.
- **Declarative Local Patch Editing (`WorldEditor`, 10 Operators)**: 8-operator composite patch on `hospital_clinic` yields **`0.0 m`** pose delta on all untouched rooms while passing post-edit stability checks.

### 2.2 Multimodal World Construction Benchmarks (Floorplans, Natural Language, Few-Photo Semantic Real-to-Sim)

| Input Modality | Pipeline / Providers | Benchmark Coverage | Success & QA Rate | 30 s PhysX Settle Drift |
|---|---|---|---|---:|
| **Floorplans (DXF / JSON / MansionWorld / ProcTHOR / Raster)** | `cad_json.py` + `floorplan_import.py` | 20 diverse multi-floor plans | **20 / 20 (100%)** USD compile & connectivity pass | — (CPU USD verified) |
| **Natural Language + 3-Round Local Editing** | `text_architect.py` + live `Qwen4-35B-A3B-FP8` | 3 multi-floor worlds (`office_lab`, `hotel_residence`, `hospital_clinic`) × 3 edit rounds | **3 / 3 worlds**, **9 / 9 edit rounds** applied (`[1,1,1]`) | **0.000 – 0.001 mm** (`24–216` dyn) |
| **Few-Image Semantic Real-to-Sim** | `photo_reconstruct.py` + live `Qwen4-35B` VLM + live `Hunyuan3D 2.0` + Physics Ingest QA Gate | 3 synthetic rendered indoor room images (`clinic_waiting_room`, `modern_waiting_area`, `hotel_lobby_lounge`) | **3 / 3 worlds**; 3 bespoke 3D meshes (`62k–108k` verts, `bottom_z = 0.0 m`, independent USD asset-ref audit **3/3 PASS**) | **0.0 mm** across all 3 |

---

## 3. Multi-Disaster Evolution & Single-Variable Counterfactual Matrix

### 3.1 3-Building × 5-Branch GPU Multi-Disaster Matrix (15 Branches Forked from Live `L2_snapshot_t60`)

All 15 branches were forked directly from real 120 s SimLife `L2` snapshots and verified in Isaac Sim 5.1 (RTX + 30 s PhysX settle + independent re-opened disk-USD recon-void collision audit).

| Source Building (`L2_t60`) | Branch Preset | Independent USD Recon-Void Audit (`Voids / Penetrations`) | Dynamic Bodies | 30 s PhysX Drift | OOB Escapes | Target-Room Field-Driven Degradation & Camera Clearance | Status |
|---|---|---:|---:|---:|---:|---|:---:|
| `hospital_clinic` | `normal` | — | 24 | **0.0 mm** | **0** | Clean baseline (`cam clr=1.48 m, hits=0/0`) | **PASS** |
| `hospital_clinic` | `earthquake` | **10 / 0** | 56 | **0.0 mm** | **0** | Solid interior breach (`0.4389 m³`, USD diff `0.0`), 14/14 rubble in-polygon | **PASS** |
| `hospital_clinic` | `fire_outage` | — | 24 | **0.0 mm** | **0** | `smoke=1.11` / `light=0.089` / **32.3%** dropout / **0.203** trans. | **PASS** |
| `hospital_clinic` | `flood` | — | 24 | **0.0 mm** | **0** | `5.34 cm` floor water / **8.5%** reflection / **0** upper-floor leaks | **PASS** |
| `hospital_clinic` | `composite_quake_fire` | **10 / 0** | 56 | **0.0 mm** | **0** | `smoke=1.09` / `light=0.092` / **30.6%** dropout / **0.222** trans. | **PASS** |
| `office_lab` | `normal` | — | 29 | **0.0 mm** | **0** | Clean baseline (`cam clr=1.48 m, hits=0/0`) | **PASS** |
| `office_lab` | `earthquake` | **12 / 0** | 62 | **0.0 mm** | **0** | Solid interior breach (`0.4389 m³`, USD diff `0.0`), 14/14 rubble in-polygon | **PASS** |
| `office_lab` | `fire_outage` | — | 29 | **0.0 mm** | **0** | `smoke=1.11` / `light=0.089` / **32.1%** dropout / **0.213** trans. | **PASS** |
| `office_lab` | `flood` | — | 29 | **0.0 mm** | **0** | `5.90 cm` floor water / **9.4%** reflection / **0** upper-floor leaks | **PASS** |
| `office_lab` | `composite_quake_fire` | **12 / 0** | 62 | **0.0 mm** | **0** | `smoke=1.09` / `light=0.092` / **31.7%** dropout / **0.218** trans. | **PASS** |
| `hotel_residence` | `normal` | — | 25 | **0.0 mm** | **0** | Clean baseline (`cam clr=1.58 m, hits=0/0`) | **PASS** |
| `hotel_residence` | `earthquake` | **5 / 0** | 54 | **0.0 mm** | **0** | Solid interior breach (`0.4389 m³`, USD diff `0.0`), 14/14 rubble in-polygon | **PASS** |
| `hotel_residence` | `fire_outage` | — | 25 | **0.0 mm** | **0** | `smoke=1.11` / `light=0.089` / **33.4%** dropout / **0.188** trans. | **PASS** |
| `hotel_residence` | `flood` | — | 25 | **0.0 mm** | **0** | `5.63 cm` floor water / **9.0%** reflection / **0** upper-floor leaks | **PASS** |
| `hotel_residence` | `composite_quake_flood` | **5 / 0** | 54 | **0.0 mm** | **0** | `smoke=0.0` (no fire) / `5.38 cm` water / **8.6%** reflection | **PASS** |

### 3.2 Unified 3D Spatial Fields & Single-Variable Counterfactual Isolation Controls

| Control / Ablation Study | Setup | Measured Result | Isolation Guarantee |
|---|---|---|---|
| **3D Wind Force** (`wind_force`) | 3 identical 1.2 kg boxes: inside 1F doorway field, outside 1F field, directly upstairs on 2F (same XY) — zero robot present | Inside 1F: **4.027 m**; Outside 1F: **0.0 m**; Upstairs 2F: **0.0 m** | Strict 3D AABB & floor isolation |
| **Floor-Bound Friction** (`surface_friction`) | Wet spill patch (`μ = 0.22`) on 2F corridor (`corridor_f1`) | 2F query `μ_s = 0.22`; 1F same-XY query `μ_s = 2.0` | Zero cross-floor friction bleed |
| **Door-Gated Smoke Diffusion** (`smoke_diffusion`) | Identical smoke source connected to 1F corridor via hinged door at `0°` (closed) vs `75°` (open) | Door `0°`: density **0.040** (RGB MAE **0.098**); Door `75°`: density **0.605** (RGB MAE **72.149**) | Real door angle controls optical & depth haze |
| **Concave Window Glare** (`window_glare`) | Recessed exterior wall normal computed from true 2D room polygon | Outward normal accurately oriented on recessed walls | Polygon-exact azimuth alignment |
| **16-Pair Strict Counterfactual Suite** (`BranchManager`) | 16 distinct single-variable pairs across all 5 intervention axes (`door_angle` ×3, `power_elevator_outage` ×3, `l2_prop_move` ×4, `disaster_kind_severity` ×3 with matched `0.85` severity, `trigger_time` ×1) + 2 no-op negative controls | **16 / 16 pairs PASS `verify_counterfactual_isolation()`** with explicit negative-control rooms (`0` discrete diffs); GPU isolated-circuit control = **0** diffs across **17** untouched rooms | Deterministic entity RNG & per-room marginal causal attribution |

---

## 4. Downstream Runtime Stability & Exporter Contract Benchmarks

| Benchmark | Execution Tier | Measured Result |
|---|---|---|
| **High-Frequency `reset()` Leak Test** | Tier 1 CPU (`50×`) & Tier 2 Isaac Sim GPU (`20×` on `hospital_clinic`) | **0** `/World` Prim leaks (`5085 == 5085` on GPU), **0** stage cache leaks |
| **Multi-Branch `switch_branch()` Stress** | Tier 1 CPU (`50×` alternating) & Tier 2 GPU (`normal → fire_outage → flood → composite → normal → fire_outage → normal`) | **0** warm-cycle Prim leaks (`5091 == 5091`, `5120 == 5120`), **0** stage leaks |
| **Perception-Locomotion Realtime APIs** | `WorldEnv` + `IsaacLabWorldAdapter` (`elevation/clearance slice` incl. runtime USD spawns, unified `floor-height friction/water` + `camera_submerged`, `door/elevator`, `dual RGB-D`, `contact forces`, `set_curriculum`) | **100% pass** (CPU + GPU `13 × 13` local clearance slice & bit-exact water parity between `surface_and_water` and `rgbd_dual_channel`) |
| **Multimodal Trajectory HDF5 & 5-Family EQA JSONL** | Tier 1 CPU (`3` pre-baked bundles) + Tier 2 GPU (`episode_m12_gpu.h5`, `12.08 MB`, `6` frames `360 × 640` across `normal` & `composite`) | **5 / 5 EQA task families** covered, **100%** per-world entity traceability & **100%** checked frame/branch/view-angle/per-world-source grounding (`124` marginal-verified causal edges, `missing_refs = []`, `frame_mismatches = []`) |
| **20-Story Streaming Tower & Cascading Hazard Contracts** | `compile_streaming_tower` (`20F`, `73.5 m`, `138` rooms, `1,303` props) + `CascadingHazardDAG` / `FireThermalEngine` / `FloodHydroEngine` / `ActiveEvacuationEngine` | **38/38** cross-floor stair transitions & **2/2** resident elevator banks preserved, **0** unsupported stairwell spawns, streaming door actuation & snapshot verified, monotonic `dt` + exact polygon flood conservation + stairwell drainage + seismic mainshock/aftershock + full-precision `float64` replay |
| **Arbitrary Oblique Polygons, Freeform Puddles & Random Collapse (`V1–V8` + 44-Item Hardening)** | Exact pure-Python 2D vertical-slab Boolean kernel (`3,000/3,000` multi-hole stress, `< 1e-7 m²`), 15-axis USD wall & rubble SAT audit (`850/850` concave/oblique disk-USD matrix), OBB/cylinder visibility & occupancy + Tier 2 Isaac Sim 5.1 GPU (`oblique_disaster_bench_collapsed`) | **4/4 V1–V8 & 25/25 44-item + contract regression tests PASS**; hardened GPU 30 s (`1,800`-step every-step audited) PhysX settle across fixed **29/29** canonical dynamic body roster: **`0.0 mm` steady & transient drift, `0` transient/final OOB**; real geometric PhysX oblique hinged door on `-60.95°` wall swings **`-0.00° → 59.98°`**; 4/4 distinct RTX renders (`min MAE = 20.73`) |
| **Clean Packaging, Tier-0 Base Wheel, CLI & Examples** | Fresh `sillage==1.0.0` base wheel install **without `usd-core`/`pxr`** (Tier 0 `themes`, `plan`, `schema export`) + full editable install, examples `01..10`, full `pytest -q` | **Tier-0 base wheel PASS (no `pxr`)**, **10 / 10 examples PASS**, **`198`-test regression suite (`197 passed, 1 optional server-GPU-script test skipped`, `0` failures)**, **6 / 6** frozen `schemas/v1.0` match live Pydantic models (`0` sync drift, `0` Ruff errors, `0` privacy leaks) |

---

## 5. Visual Overview

### Multi-Theme Worlds, Living Occupants & Causal Collapse
![Sillage Overview](assets/fig1-sillage.jpg)

### Single-Building Lifecycle (`L1 → L2 → L3 → L4`)
![Single-Building Lifecycle](assets/fig2-lifecycle.jpg)

### Six Non-Isomorphic Multi-Floor Skeletons & Architectural Details
![Six Non-Isomorphic Skeletons](assets/m10_six_skeletons_overview.jpg)

### Multi-Timepoint Life-Traces Evolution (`T0_morning → T1_midday → T2_evening`)
![Multi-Timepoint Life Traces](assets/m10_life_traces_t0_t1_t2.jpg)

### Few-Photo Semantic Real-to-Sim Reconstruction (VLM + Image-to-3D + Physics QA)
![Photo Semantic Real-to-Sim](assets/m10_photo_real2sim_overview.jpg)

### 3-Building × 5-Branch Multi-Disaster Matrix (Normal / Earthquake / Fire+Outage / Flood / Composite)
![Multi-Disaster 3x5 Matrix](assets/m11_multi_disaster_matrix_3x5.jpg)

### Dual-Channel Sensor Degradation Pairs (Clean RGB vs Fire/Smoke/Outage Degraded RGB)
![Dual-Channel Sensor Degradation](assets/m11_sensor_degradation_pairs.jpg)

### Arbitrary Non-Orthogonal Polygons, Oblique Hinged Doors, Tilted Bridging Beams & Freeform Puddles (Isaac Sim 5.1 RTX)
![Oblique Disaster Benchmark GPU Verification](assets/oblique_disaster_gpu_verify.jpg)
