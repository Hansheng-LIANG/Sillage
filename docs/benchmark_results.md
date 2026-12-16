# Empirical Verification & Benchmark Results (`v0.1` + `v0.2`)

All metrics below were measured end-to-end on **NVIDIA Isaac Sim 5.1 (PhysX + RTX + `omni.anim.people`)** on a single RTX 4090 GPU alongside full Tier 0/1 offline verification (`pytest -q`, **85/85 tests passing**).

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

## 3. `v0.2.0` RTX 4090 GPU Verification Summary (W1–W5)

### W1 · 4-Tier Living Interior Dresser, 40-PBR Diversity & Transparent Glass Partitions

| Theme (Seed) | `v0.1` Standard Props | `v0.2` Rich Props | Density Uplift | Avg Props / Functional Room | Corridor Glass Partitions | 30s PhysX Settle Drift |
|---|---:|---:|---:|---:|---:|---:|
| **`office_lab`** (`9201`) | 127 | **324** | **2.55×** | **21.6** | **18** | **0.0 mm** *(108/109 bodies; static `<1.5 kg` tabletop patch applied)* |
| **`retail_mall`** (`9202`) | 116 | **298** | **2.57×** | **19.9** | **24** | — |
| **`hospital_clinic`** (`9203`) | 112 | **262** | **2.34×** | **17.5** | **14** | **0.0 mm** *(78/78 dynamic bodies)* |
| **`warehouse_factory`** (`9204`) | 71 | **136** | **1.92×** | **13.6** | **4** | — |

### W2 · 20-Story Mixed-Use Setback Skyscraper Active-Floor GPU Streaming

Compiled via `compile_streaming_tower()` into `00_tower_shell_proxy.usd` + 20 per-floor OpenUSD Payloads (`73.5 m`, `138` rooms, `1,329` props, dual elevator banks, dual U-stairwells) and streamed live on a single RTX 4090 via `ActiveFloorStreamer(half_window=1)`:

| Focus Floor | Tower Zone | Resident Payloads (`<= 3/20`) | Measured Process VRAM |
|---|---|---|---:|
| **Floor 0** | 4.2 m Travertine Retail Podium | `[0, 1]` (**2 / 20**) | **6,206 MiB (6.06 GB)** |
| **Floor 10** | Mid-Rise Blue-Glass Office Tower | `[9, 10, 11]` (**3 / 20**) | **6,894 MiB (6.73 GB)** |
| **Floor 19** | Setback Bronze Penthouse Hotel Crown | `[18, 19]` (**2 / 20**) | **6,888 MiB (6.73 GB)** |

### W3–W5 · Multi-Hazard Causal Evolution (Voronoi + Fire/Thermal IR + Flood/Buoyancy + Evacuation + 3D Acoustics)

| Subsystem | Verification Condition | RTX 4090 Measured Result |
|---|---|---|
| **Voronoi Fracture & Rebar (`D7`)** | 4-batch PhysX bake on `L2_entropy` hospital (`fracture_style="voronoi"`) | **`0` relocated**, **`0.0 mm`** 30s post-bake drift across 62 dynamic bodies, **`22` OBB crawl void cells** (`0.46–1.24 m` headroom, **`105`** recovered from AABB-blocked) |
| **Fire, Soot & LWIR Thermal IR** | `FireThermalEngine` (`peak_hrr=920 kW`, door `75°`, `t=45 s`) | Upper gas **`532.64 °C`**, **`1`** sprinkler triggered (`>= 68 °C`), **`soot=1.00`** wall charring, aligned Thermal IR peak **`511.14 °C`** resolving **`36.8 °C`** survivor through shadow/smoke |
| **Shallow-Water Flood & Buoyancy** | `FloodHydroEngine` (`t=35 s`, 180 PhysX buoyancy steps) | Water depth **`0.327 m`**, volume conservation error **`0.00000 m³`**, submerged furniture lifted **`0.685 m`** and drifted **`1.079 m`** (`2/2` tracked bodies) |
| **Evacuation & 3D Acoustics** | Blocked stairwell (`stair_f0/f1`), `82 dB` trapped survivor emitter | `nurse_f0` **evacuated**, `patient_f1` **sheltering_trapped** with active distress beacon; corridor SPL **`51.49 dB`** (door `0°`) vs **`66.49 dB`** (door `75°`) → **`+15.0 dB`** delta |

## 4. Visual Verification Gallery

### `v0.2` 4-Tier Interior Density, 40-PBR Differentiation & Glass Partitions
![v0.2 Density Before After](assets/v02_density_before_after.jpg)

### `v0.2` 20-Story Mixed-Use Setback Skyscraper & OpenUSD Active-Floor Streaming
![v0.2 20-Story Skyscraper](assets/v02_skyscraper_20f.jpg)

### `v0.2` Multi-Hazard Causal Evolution (Voronoi, Fire/Thermal IR & Flood Buoyancy)
![v0.2 Multi-Hazard Causal Evolution](assets/v02_multihazard_causal.jpg)

### HM3D-Style Whole-Building Isometric Dollhouses (`6 Themes × 6 Topologies`)
![HM3D 6-Theme Dollhouses](assets/six_themes_hm3d.jpg)

### Whole-Building Irregular Modularity & Multi-Floor Blueprints
![Whole-Building Modularity](assets/whole_building_modularity.jpg)

### Six Unmistakable Worlds (36 Domain-Specific Room Roles)
![Six Themes Showcase](assets/six_themes_showcase.jpg)

### Robot-Free SimLife Occupants & Door-Gated 3D Smoke Diffusion
![Living World & Spatial Fields](assets/living_world_simlife.jpg)

### Causal `L1 → L2 → L3 → L4` Post-Disaster Evolution (`relocated = 0`)
![Causal Disaster Evolution](assets/causal_disaster_evolution.jpg)
