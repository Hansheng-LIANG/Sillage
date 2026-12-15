# Empirical Verification & 6-Theme Benchmark Results

All metrics below were measured end-to-end on **NVIDIA Isaac Sim 5.1 (PhysX + RTX + `omni.anim.people`)** on a single RTX 4090 GPU using `scripts/run_all_themes_isaac.py`, alongside full Tier 0/1 offline verification (`pytest -q`, 78/78 tests passing).

## 1. Full 6-Theme Parity Matrix (`L1 → L2 → L3 → L4`)

Every theme was generated purely via **empty-shell reverse inference** (`reverse_infer_from_shell=True`), partitioned into interlocking irregular wing polygons, populated with domain-specific furniture groups + large-room complementary groups (`area > 28 m²`), evolved robot-free with 6 animated SimLife actors, and branched from the live `L2` snapshot into a **zero-relocation** (`natural_in_place=True`) sequential 4-batch PhysX floor-slab breach + corridor slanted-slab disaster.

| Theme | Floors / Rooms (Irregular) | L1 Objs (Hunyuan3D) | L1 30s Drift / Door Probe | SimLife Moving / MultiF / Elev Trips / Anim Miss | Midpoint Restore Err | GPU Contentions / Moved Props / Spills | L3 Reloc / Batches / Cross-Floor Falls | L3 30s Drift / OBB Void Cells Recovered | Continuous L2 / Verified L4 / Stage Leaks |
|---|---:|---:|---|---:|---:|---|---:|---:|---|
| **`hospital_clinic`** | 3F / 21 (11) | 112 (5) | **0.0 mm** / 45.0° | 6/6 · 5F+ · 14 · **0** | **0.0 m** | 3 / 2 / 3→2 | **0** / `[0..3]` / **20** | **0.0 mm** / **90** | 6 / 3/3 / **0** |
| **`office_lab`** | 3F / 21 (11) | 127 (6) | **0.0 mm** / 45.0° | 6/6 · 6F+ · 15 · **0** | **0.0 m** | 4 / 3 / 5→4 | **0** / `[0..3]` / **21** | **0.0 mm** / **49** | 6 / 3/3 / **0** |
| **`dorm_apartment`** | 3F / 21 (9) | 97 (0) | **0.0 mm** / 45.0° | 6/6 · 5F+ · 0 (walk-up) · **0** | **0.0 m** | 2 / 2 / 2→2 | **0** / `[0..3]` / **19** | **0.0 mm** / **98** | 6 / 3/3 / **0** |
| **`warehouse_factory`** | 2F / 14 (7) | 71 (12) | **0.0 mm** / 45.0° | 6/6 · 6F+ · 14 · **0** | **0.0 m** | 2 / 2 / 2→2 | **0** / `[0..3]` / **17** | **0.0 mm** / **72** | 6 / 3/3 / **0** |
| **`retail_mall`** | 3F / 24 (8, atrium) | 116 (14) | **0.0 mm** / 45.0° | 6/6 · 6F+ · 14 · **0** | **0.0 m** | 2 / 3 / 2→2 | **0** / `[0..3]` / **18** | **0.0 mm** / **84** | 6 / 3/3 / **0** |
| **`hotel_residence`** | 3F / 21 (11) | 97 (20) | **0.0 mm** / 45.0° | 6/6 · 5F+ · 22 · **0** | **0.0 m** | 0* / 1 / 2→2 | **0** / `[0..3]` / **15** | **0.0 mm** / **52** | 6 / 3/3 / **0** |

*\*Note on `hotel_residence`: In the 180s GPU run, all 6 actors shared a single 3-floor passenger elevator (22 trips), so bellhop cart usage did not overlap another actor's stop window within 180s; in Tier 0 offline SimLife (`tests/test_m8.py`), all 6/6 themes trigger deterministic shared-resource contention (`>= 1`).*

## 2. Unified 3D Spatial Disturbance Field Physical Controls

Measured on the 3-floor `hospital_clinic` benchmark under PhysX + RTX:

| Spatial Field Channel | Experimental Setup | Measured Result | Isolation / Causality |
|---|---|---|---|
| **3D Wind Force** (`wind_force`) | 3 identical 1.2 kg boxes: inside 1F doorway field, outside 1F field, directly upstairs on 2F (same XY) — zero robot present | Inside 1F: **4.027 m** displacement; Outside 1F: **0.0 m**; Upstairs 2F: **0.0 m** | Strict 3D AABB & floor isolation |
| **Floor-Bound Friction** (`surface_friction`) | Wet spill patch (`μ = 0.22`) applied on 2F corridor (`corridor_f1`) | 2F query `μ_s = 0.22`; 1F same-XY query `μ_s = 2.0` (dry baseline) | Zero cross-floor friction bleed |
| **Door-Gated Smoke Diffusion** (`smoke_diffusion`) | Identical smoke source in pharmacy lab connected to 1F corridor via hinged door at `0°` (closed) vs `75°` (open) | Door `0°`: corridor density **0.040** (RGB MAE **0.098**); Door `75°`: corridor density **0.605** (RGB MAE **72.149**) | Real door angle controls optical & depth haze |
| **Concave Window Glare** (`window_glare`) | Recessed exterior wall normal computed from true 2D room polygon | Outward normal accurately oriented on recessed walls (not bounding box) | Polygon-exact azimuth alignment |

## 3. Visual Showcase

### Six Aligned Themes — Even Multi-Bay Corridor Lighting & Distinct Architectural Palettes
![Six Themes Overview](assets/six_themes_corridors.jpg)

### Causal `L1 → L2 → L3` Natural Cross-Floor Collapse (`relocated = 0`, `0.0 mm` Post-Bake Drift)

**Hospital Triage Lobby (`L1` intact vs `L3` after 20 items fell through 2F ceiling breach):**
![Hospital L1 vs L3](assets/hospital_l1_vs_l3.jpg)

**Hotel Lobby (`L1` brass bellhop cart vs `L3` cart moved during `L2` SimLife + 2F king bed & walnut rack crashed in):**
![Hotel L1 vs L3](assets/hotel_l1_vs_l3.jpg)

**Dormitory Lobby (`L1` intact vs `L3` tilted study desk & bed creating 98 OBB-recovered crawlable void cells):**
![Dorm L1 vs L3](assets/dorm_l1_vs_l3.jpg)

### Door-Gated Dynamic Smoke Diffusion (`0°` Closed vs `75°` Open)
![Smoke Door Control](assets/smoke_door_control.jpg)
