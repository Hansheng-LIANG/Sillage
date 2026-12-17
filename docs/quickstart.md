# Quickstart & Tiered Reproduction Guide

Sillage is engineered to run smoothly across **three hardware tiers**, from a laptop with pure Python to a GPU workstation running NVIDIA Isaac Sim 5.1.

| Tier | Requirements | Time to Run | Capabilities |
|---|---|---|---|
| **Tier 0** | Python >= 3.10 (CPU only, no OpenUSD, no GPU) | ~30 seconds | Empty-shell reverse inference, irregular wing partitioning, 6-theme modular `WorldSpec`, offline SimLife rollouts, `L1→L2→L3` lifecycle diffs, OBB void queries, frozen `L4` variants, JSON Schema export |
| **Tier 1** | Python + `usd-core` (`pip install -e ".[usd]"`) | ~2 minutes | Everything in Tier 0 + compiling full 5-layer OpenUSD `world.usda` bundles (`--procedural-only`, zero external asset packs needed) |
| **Tier 2** | Linux GPU + NVIDIA Isaac Sim 5.1 (+ optional asset packs) | ~15 minutes (6 themes) | Full GPU PhysX settling, batched causal debris baking, `omni.anim.people` skeletal crowds, RTX photorealistic rendering, robot policy evaluation |

---

## Tier 0: Pure Python (Zero GPU, Zero OpenUSD)

```bash
git clone https://github.com/Hansheng-LIANG/Sillage.git
cd Sillage
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 1. Inspect the bundled `demo_data/` lifecycle immediately (2 seconds)

```bash
sillage inspect --diff demo_data/L1_intact demo_data/L2_snapshot demo_data/L3_natural_d7
sillage inspect --world demo_data/L3_natural_d7
```

### 2. Run the full `L1 → L2 → L3 → L4` pipeline from scratch

```bash
# List all 6 aligned building themes
sillage themes

# Reverse-infer a building program purely from an empty shell
sillage plan --theme hospital_clinic --out outputs/plan.json

# Generate L1 intact building spec
sillage build --theme hospital_clinic --spec-only --out outputs/L1

# Run 120s robot-free SimLife daily life & export L2 snapshot
sillage run --spec outputs/L1 --duration 120 --snapshot-at 60 --spec-only --out outputs/live

# Branch zero-relocation natural D7 + slanted slab L3 disaster plan & 3 L4 preview variants
# (Note: Tier 0/1 writes geometry_stage="pre_bake_planned"; pass --from-baked <baked_l3_dir> to evaluate L4 on PhysX-baked geometry)
sillage branch --l2 outputs/live/L2_snapshot --l1 outputs/L1 --spec-only --out outputs/L3

# Query 3D traversability, OBB void pockets, and dual-stage lifecycle diff
sillage inspect --world outputs/L3
sillage inspect --diff outputs/L1 outputs/live/L2_snapshot outputs/L3
```

---

## Tier 1: Pure OpenUSD Compilation (No Isaac Sim Required)

Install `usd-core` (and dev tools if running the test suite):

```bash
pip install -e ".[dev]"
```

Run the exact same CLI commands with `--procedural-only` (removing `--spec-only`) to compile real 5-layer OpenUSD stages (`world.usda` + `01_architecture.usd` .. `05_physics_overrides.usda`; pass `--theme skyscraper_mixed --floors 20 --streaming` to emit per-floor `floors/floor_XX/floor_XX.usda` payloads + `00_tower_shell_proxy.usd` + `00_tower_vertical_cores.usd`):

```bash
sillage build --theme retail_mall --procedural-only --out outputs/mall_L1
sillage run --spec outputs/mall_L1 --duration 120 --snapshot-at 60 --procedural-only --out outputs/mall_live
sillage branch --l2 outputs/mall_live/L2_snapshot --l1 outputs/mall_L1 --procedural-only --out outputs/mall_L3
```

Run the full regression suite and all 10 example scripts (lifecycle, custom embodiments, plugin providers, custom disaster operators, VLA/EQA exporters, 20-story skyscraper payload streaming, and cascading multi-hazard DAGs):

```bash
pytest -q
python examples/01_empty_shell_to_usd.py
python examples/02_simlife_and_l2_snapshot.py
python examples/03_snapshot_branch_and_lifecycle_diff.py
python examples/04_custom_embodiment_and_hdf5.py
python examples/05_custom_llm_provider.py
python examples/06_custom_asset3d_provider.py
python examples/07_custom_disaster_operator.py
python examples/08_downstream_vla_eqa_exporter.py
python examples/09_skyscraper_streaming.py
python examples/10_cascading_fire_flood_dag.py
```

---

## Tier 2: Full GPU PhysX & RTX Rendering (NVIDIA Isaac Sim 5.1)

1. Install NVIDIA Isaac Sim 5.1 (standalone or pip) and configure environment variables from [configs/env.example.sh](../configs/env.example.sh):
   ```bash
   cp configs/env.example.sh env.local.sh
   # Edit ISAAC_SIM_PATH and SILLAGE_ASSETS_DIR
   source env.local.sh
   ```
2. *(Optional)* Fetch public PolyHaven PBR materials/HDRIs and external 3D asset packs (see [assets_and_dependencies.md](assets_and_dependencies.md)):
   ```bash
   python scripts/download_assets.py --out "${SILLAGE_ASSETS_DIR}"
   python -m sillage.assets.registry
   ```
3. Run full 6-theme build, GPU PhysX settling, SimLife `omni.anim.people` rollout, batched causal disaster baking, and RTX rendering (pass `--procedural-only` on `build_all` / `verify_theme` if running without optional furniture/PBR asset packs):
   ```bash
   export PYTHONPATH="${PWD}/src:${PYTHONPATH}"
   "${ISAAC_SIM_PATH}/python.sh" scripts/run_all_themes_isaac.py --stage build_all --out outputs/tier2_all_themes
   for T in hospital_clinic office_lab dorm_apartment warehouse_factory retail_mall hotel_residence; do
     "${ISAAC_SIM_PATH}/python.sh" scripts/run_all_themes_isaac.py --stage verify_theme --theme "$T" --out outputs/tier2_all_themes
   done
   "${ISAAC_SIM_PATH}/python.sh" scripts/run_all_themes_isaac.py --stage report --out outputs/tier2_all_themes
   ```
