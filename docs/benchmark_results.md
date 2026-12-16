# Empirical Verification & 6-Theme Benchmark Results

All metrics below were measured in a single consistent **M9 verified batch** (`batch_20261216_131929_6b23fe9e`, **6/6 themes passing**) on **NVIDIA Isaac Sim 5.1 (PhysX + RTX + `omni.anim.people`)** on RTX 4090 GPUs using `scripts/run_all_themes_isaac.py` (`build_all` → 6× `verify_theme --sim-seconds 120` → `report`), alongside full Tier 0/1 offline verification (`107/107` passing in `pytest -q`) and independent disk-USD truth auditing (`sillage.verification.truth_audit`).

## 1. Full 6-Theme Parity Matrix (`L1 → L2 → L3 → L4`)

Every theme was generated via **empty-shell reverse inference** (`reverse_infer_from_shell=True`), partitioned into interlocking irregular wing polygons, populated with domain-specific furniture groups + large-room complementary groups (`area > 28 m²`), evolved robot-free with 6 animated SimLife actors for 120 s (real actuated hinged doors, physically colocated resource handoffs, synchronized `t = 60.0 s` / tick 3600 midpoint snapshot export & stage rollback check), and branched from the live `L2` snapshot into a **zero-relocation** (`natural_in_place=True`) sequential 4-batch PhysX floor-slab breach + corridor slanted-slab disaster with PhysX CCD, pre-freeze convergence gating, building-bounds checks, and exact continuous OBB/USD posture clearance auditing.

| Theme | Floors / Rooms (Irregular) | L1 Objs (Hunyuan3D) | L1 30s Drift / Door Probe / Blocked Stairs | SimLife Moving / MultiF / Elev Trips / Anim Miss | Midpoint Restore Err / Contentions / Moved / Spills | L3 Reloc / Cross-Floor Falls (Orig + Debris) / OOB / Drift | OBB Voids (Rec) / Daily→Damaged | Independent USD Audit (`Prop/Actor/Door/Pickup/L4 Isect`) / Stage Leaks |
|---|---:|---:|---|---|---|---|---|---|
| **`hospital_clinic`** | 3F / 21 (11) | 112 (5) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 15 · **0** | **0.0 m** / 2 / 3 / 4→4 | **0** / **18** (6+12) / **0** / **0.0 mm** | 14 (9) / **3** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`office_lab`** | 3F / 21 (11) | 127 (6) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 15 · **0** | **0.0 m** / 2 / 3 / 4→4 | **0** / **19** (7+12) / **0** / **0.0 mm** | 13 (24) / **3** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`dorm_apartment`** | 3F / 21 (9) | 97 (0) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 0 (walk-up) · **0** | **0.0 m** / 3 / 4 / 6→5 | **0** / **15** (3+12) / **0** / **0.0 mm** | 22 (32) / **3** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`warehouse_factory`** | 2F / 14 (7) | 71 (12) | **0.0 mm** / 45.0° / **0** | 6/6 · 5 · 14 · **0** | **0.0 m** / 3 / 4 / 5→5 | **0** / **18** (6+12) / **0** / **0.0 mm** | 9 (9) / **2** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`retail_mall`** | 3F / 24 (8, atrium) | 116 (14) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 15 · **0** | **0.0 m** / 2 / 3 / 4→4 | **0** / **15** (3+12) / **0** / **0.0 mm** | 21 (17) / **1** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |
| **`hotel_residence`** | 3F / 21 (11) | 97 (20) | **0.0 mm** / 45.0° / **0** | 6/6 · 6 · 15 · **0** | **0.0 m** / 3 / 3 / 6→4 | **0** / **15** (3+12) / **0** / **0.0 mm** | 17 (21) / **0** | **0 / 0 / 0 / 0 / 0** (0/15) · **0** |

**Independent Re-Opened Disk-USD Truth Audit (6/6 Themes, Zero Self-Certification):**
- **Exact `L2` Physical Snapshot Consistency**: Re-opening every exported `L2` USD stage directly against the captured `t = 60.0 s` physical snapshot (`l2_state_t60.json`) verifies **0 / 128** dynamic prop pose errors (`<= 1 mm` position, `<= 0.5°` yaw) and **0 / 36** actor orientation or floor-elevation label errors, with `0.0 m` midpoint rollback error and `0.0 m` 10 s continuation error.
- **Actuable Hinged Doors & Physical Spatial Handoffs**: All **43 / 43** recorded door angle deltas correspond to real `UsdPhysics.RevoluteJoint` doors (`<= 1°` ledger vs USD delta; `0` phantom open-portal records). All **18 / 18** snapshot resource pickups occur physically colocated in the same room and floor (`0` cross-floor or out-of-room acquisitions).
- **Intact Multi-Floor Connectivity & Breach Hole Queries**: **0 / 6** blocked stairs on intact `L1` buildings (`6 / 6` `all_floors_reachable = True`, including walk-up 3F `dorm_apartment`). **8 / 8** post-collapse breach/atrium cutout point queries agree with grid traversal (`unsupported/blocked`).
- **Continuous Posture-Volume vs USD Slanted-Slab Clearance**: **90 / 90** sampled `L4` survivors pass exact continuous posture-volume intersection checks against re-opened `L3` USD collision slabs (`0 / 90` intersections).
- **True `L1 → L2 → L3` Causal Continuity**: **5 / 6** themes (`hospital_clinic=3`, `office_lab=3`, `dorm_apartment=3`, `warehouse_factory=2`, `retail_mall=1`) directly document **12** daily-life moved/placed objects subsequently damaged in place by `L3` collapse (`relocated_props_count = 0`, `0` OOB escapes, `0.0 m` max pre-freeze residual, `0` stage cache leaks).

## 2. Unified 3D Spatial Disturbance Field Physical Controls

Measured on the 3-floor `hospital_clinic` benchmark under PhysX + RTX:

| Spatial Field Channel | Experimental Setup | Measured Result | Isolation / Causality |
|---|---|---|---|
| **3D Wind Force** (`wind_force`) | 3 identical 1.2 kg boxes: inside 1F doorway field, outside 1F field, directly upstairs on 2F (same XY) — zero robot present | Inside 1F: **4.027 m** displacement; Outside 1F: **0.0 m**; Upstairs 2F: **0.0 m** | Strict 3D AABB & floor isolation |
| **Floor-Bound Friction** (`surface_friction`) | Wet spill patch (`μ = 0.22`) applied on 2F corridor (`corridor_f1`) | 2F query `μ_s = 0.22`; 1F same-XY query `μ_s = 2.0` (dry baseline) | Zero cross-floor friction bleed |
| **Door-Gated Smoke Diffusion** (`smoke_diffusion`) | Identical smoke source in pharmacy lab connected to 1F corridor via hinged door at `0°` (closed) vs `75°` (open) | Door `0°`: corridor density **0.040** (RGB MAE **0.098**); Door `75°`: corridor density **0.605** (RGB MAE **72.149**) | Real door angle controls optical & depth haze |
| **Concave Window Glare** (`window_glare`) | Recessed exterior wall normal computed from true 2D room polygon | Outward normal accurately oriented on recessed walls (not bounding box) | Polygon-exact azimuth alignment |

## 3. Visual Overview

### Multi-Theme Worlds, Living Occupants & Causal Collapse
![Sillage Overview](assets/fig1-sillage.jpg)

### Single-Building Lifecycle (`L1 → L2 → L3 → L4`)
![Single-Building Lifecycle](assets/fig2-lifecycle.jpg)

### Whole-Building Modularity & Irregular Multi-Floor Blueprints
![Whole-Building Modularity](assets/whole_building_modularity.jpg)

### Six Functional Themes (36 Room Roles)
![Six Themes Showcase](assets/six_themes_showcase.jpg)

### Robot-Free SimLife Occupants & Door-Gated 3D Smoke Diffusion
![Living World & Spatial Fields](assets/living_world_simlife.jpg)
