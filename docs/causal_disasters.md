# Causal Post-Disaster Evolution (`L2 → L3 → L4`)

Sillage never stages post-disaster rubble from scratch. Every disaster world (`L3`) is **causally branched from a live `L2` snapshot**, inheriting the exact furniture layout, open/closed door angles, moved carts, spawned tabletop items, active spills, and live occupant positions present at the moment the disaster strikes.

## 1. Snapshot-Branched Causal Planning (`causal_planner.py`)

- **Zero relocation shortcut (`natural_in_place=True`, `select_loaded_slab_zone=True`)**: For `D7` multi-floor slab breaches (`floor_slab_breach`), Sillage selects a naturally loaded slab region directly beneath existing upper-floor furniture rather than artificially teleporting props over a cutout. `relocated_props_count` is strictly verified as `0`.
- **Explicit slab volume accounting**: Gross breached concrete slab volume (`m³`) is explicitly partitioned into large chunks, fine rubble, and unmodeled dust loss.
- **Sequential multi-batch release (`batched_release=True`)**: Inspired by RubbleSim, fracture elements are tagged into causal collapse batches (`0..3`): structural primary slabs fall first, followed by secondary upper-floor furniture/equipment, loose masonry, and fine dust/rubble.

## 2. Batched GPU PhysX Settling (`physics_baker.py`)

During Tier 2 baking (`bake_causal_world`), PhysX releases batches sequentially, settles the stacked debris pile with an extended tail settle window (`4.0 s`), freezes settled / perched / tilted bodies cleanly into `02_interactive_props.usd`, and writes `causal_damage_manifest.json` linking every original prop ID from `L1` and `L2` to its post-disaster resting floor, displacement, tilt angle, and occlusion state.

## 3. OBB-Slice Under-Slab Void Pocket Recovery (`traversability3d.py`)

Naive axis-aligned bounding boxes (AABBs) treat tilted concrete slabs and collapsed beams as solid vertical walls, erasing crawlable shelter pockets underneath. Sillage slices every tilted rigid body's true 3D Oriented Bounding Box (`baked_matrix`) across vertical headroom slabs, recovering genuine `low_clearance` crawlable void pockets while preserving strict obstacle safety.

## 4. Dual-Stage Lifecycle Diff & Frozen-Geometry `L4` Variants

- **`diff_lifecycle(L1_dir, L2_dir, L3_dir)`** (`queries/offline.py`): Zero-simulator audit distinguishing objects that moved during daily living (`L1 → L2`), objects damaged/displaced by collapse (`L2 → L3`), and objects that experienced both (`daily_then_damaged`).
- **Dual occupant tracks (`survivor_variants.py`)**:
  1. `continuous_from_L2`: Evaluates the exact 6 actors who were already inside the building at snapshot time `t` against the post-disaster `L3` 3D traversability & void-pocket map.
  2. `L4` frozen-geometry variants: Samples `N` independent search-and-rescue survivor/target placements inside verified clear and under-slab void cells on the exact same frozen `L3` OpenUSD geometry—enabling multi-seed evaluation without re-baking PhysX.
