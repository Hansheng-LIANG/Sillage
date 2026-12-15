# Building Themes, Modular Generation & SimLife Autonomous Behaviors

All **six building themes** in Sillage share the exact same unified pipeline (`build_v2_building` + `attach_simlife_behaviors`), ensuring complete architectural, behavioral, and causal-disaster parity across every category.

## 1. Six Aligned Building Themes

| Theme | Canonical Empty Shell | Vertical Cores & Features | 6 Domain Room Roles | Movable Contendable SimLife Resources |
|---|---|---|---|---|
| `hospital_clinic` | 21.0 × 13.6 m, 3F, 3.2 m ceil, 2.8 m corridor, 4-side daylight | U-stairwell + Hospital Elevator | `triage_lobby`, `emergency_bay`, `pharmacy_lab`, `nurse_station`, `clinic_exam`, `inpatient_ward` | `crash_cart`, `wheelchair` |
| `office_lab` | 21.0 × 13.6 m, 3F, 3.2 m ceil, 2.4 m corridor, N/S daylight | U-stairwell + Passenger Elevator | `lobby`, `open_office`, `wet_lab`, `meeting_room`, `exec_office`, `break_lounge` | `reagent_cart`, `office_chair` |
| `dorm_apartment` | 18.0 × 11.8 m, 3F, 3.0 m ceil, 2.0 m corridor, 4-side daylight | Walk-up U-stairwell (no elevator) | `dorm_lobby`, `dorm_quad`, `dorm_double`, `apt_living`, `study_lounge`, `washroom` | `luggage_case`, `study_chair` |
| `warehouse_factory` | 22.0 × 14.0 m, 2F, 4.2 m ceil, 2.6 m corridor, N/S daylight | U-stairwell + Freight Elevator | `loading_bay`, `high_rack_storage`, `packing_floor`, `assembly_line`, `qc_office`, `tool_locker` | `pallet_jack`, `safety_cone` |
| `retail_mall` | 22.0 × 14.4 m, 3F, 3.5 m ceil, 2.8 m corridor, open atrium | U-stairwell + Passenger Elevator + 3F Atrium Lightwell | `atrium_plaza`, `fashion_boutique`, `convenience_mart`, `cafe_bistro`, `food_court`, `book_showroom` | `restock_cart`, `mall_chair` |
| `hotel_residence` | 21.0 × 13.4 m, 3F, 3.15 m ceil, 2.2 m corridor, 4-side daylight | U-stairwell + Passenger Elevator | `hotel_lobby`, `all_day_dining`, `fitness_lounge`, `guest_king`, `exec_suite`, `linen_service` | `luggage_cart`, `luggage_rack` |

## 2. Empty-Shell Reverse Inference & Irregular Wing Partitioning

1. **Empty-shell scoring** (`program_planner.py`): Given only an `EmptyShellSpec` (footprint, floor count, ceiling height, corridor width, elevator/atrium flags, daylight perimeter ratio), Sillage scores geometric feasibility across all 6 themes and synthesizes per-floor room slots, area ratios, required adjacencies, and restricted transitions.
2. **Irregular interlocking wing partitioning** (`wing_partition.py`): Pure-NumPy multi-candidate grid growth partitions south and north wings into interlocking L-shaped / stepped polygons while enforcing corridor access, area-ratio fidelity, and a 3-layer topology check (`required_adjacency`, `shared_wall_graph`, `passable_opening_graph`).
3. **Data-driven furniture groups & receptacle priors** (`furniture_groups.py` + `configs/assets/receptacle_priors.json`):
   - Every one of the **36 room roles** has a dedicated primary `FurnitureGroupRecipe`, validated against the room's true 2D polygon and interior hinged-door sweep arcs.
   - Rooms exceeding `28 m²` automatically receive a complementary secondary furniture group (`seating_corner_addon`, `storage_shelf_addon`, or `workstation_addon`) placed collision-free against existing footprints.
   - Tabletop small objects are populated from `receptacle_priors.json` with strict decoupling between semantic `group_id` and physical support (`parent_prop_id` / `supported_by` / `snap_to_support`).
   - Long corridors and halls (`span > 8.0 m`) automatically receive evenly spaced multi-bay ceiling light panels.

## 3. SimLife Autonomous Daily Living (`behavior_system.py`)

Six role-differentiated human actors run continuously with **zero robot or task dependency**:
- **Shared resource contention** (`ResourceLedger`): Multiple actors request the same primary movable asset (e.g., `crash_cart`, `reagent_cart`, `pallet_jack`, `luggage_cart`); busy locks trigger deterministic wait/fallback activity reordering.
- **Five persistent, snapshot-recoverable environmental side effects**:
  1. **Hinged door angles**: Retained on `/World/Architecture/Door_<id>_hinge`, directly gating smoke diffusion conductance.
  2. **Movable prop relocation**: Carts, wheelchairs, pallet jacks, luggage trolleys, and chairs are escorted and parked only at footprint-verified collision-free poses (clearing walls, door sweeps, and static props using each asset's true `size_xyz`).
  3. **Tabletop item lifecycle**: Charts, bottles, trays, and parcels are placed onto collision-free tabletop slots (`_find_free_surface_slot`) and later collected/removed.
  4. **Lighting circuit switching**: Rooms switch on upon entry and dim when vacated.
  5. **Floor-bound wet spills**: Created at actor locations as 3D-isolated low-friction patches (`floor_index` + `room_id`) and cleaned up by maintenance/cleaner actors.
- **Exact snapshot/restore & L2 export**: Any runtime timestamp `t` can be saved/restored to `0.0 m` determinism and exported via `export_snapshot_as_world_spec` as a standalone `L2` `WorldSpec` + `L1 → L2` change ledger.
