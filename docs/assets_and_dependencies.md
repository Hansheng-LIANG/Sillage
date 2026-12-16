# External Dependencies, Assets & Licensing

Sillage strictly separates **open-source infrastructure code** (Apache-2.0, bundled in this repo) from **optional large third-party 3D asset packs and simulators** (fetched separately by users only for Tier 2 photorealistic GPU deployments).

## 1. Software Dependency Stack

| Layer | Dependency | Required For | Install |
|---|---|---|---|
| Core Python | `pydantic`, `pyyaml`, `numpy`, `h5py`, `imageio`, `pillow`, `requests` | Tier 0, 1, 2 | `pip install -e .` |
| OpenUSD | `usd-core >= 24.5` | Tier 1 (pure USD compilation without Isaac Sim) | `pip install -e ".[usd]"` |
| GPU Physics & RTX | NVIDIA Isaac Sim 5.1 (+ optional Isaac Lab 2.3+) | Tier 2 (PhysX settling, batched debris bake, RTX rendering, `omni.anim.people`) | NVIDIA Isaac Sim distribution |

## 2. Optional Asset Packs (Tier 2 Only)

All Tier 0 and Tier 1 workflows—as well as Tier 2 building/physics builds—work **out of the box with zero external furniture or PBR asset packs** via `--procedural-only`:

```bash
# Build all 6 themes (L1_intact + L1_live) procedurally with zero external assets
"${ISAAC_SIM_PATH}/python.sh" scripts/run_all_themes_isaac.py --stage build_all --procedural-only --out outputs/tier2_procedural
```

> **Note on animated humans (`verify_theme`)**: Running `--stage verify_theme` with `omni.anim.people` skeletal crowds still requires the NVIDIA Isaac Sim character assets (`Biped_Setup.usd` / `Characters/`) installed locally under `$SILLAGE_ASSETS_DIR` (or Isaac Sim's built-in asset pack). Building worlds (`--stage build_all --procedural-only`), compiling 5-layer OpenUSD bundles (`sillage build/run/branch --procedural-only`), and running all Tier 0/1 offline pipelines require **zero** external assets.

When photorealistic meshes, PBR textures, and animated humans are desired, point `SILLAGE_ASSETS_DIR` to a local directory containing any subset of:

| Asset Source | Directory Layout under `$SILLAGE_ASSETS_DIR` | Acquisition | License |
|---|---|---|---|
| **PolyHaven** (PBR textures & HDRIs) | `assets_raw/env_assets/` | `python scripts/download_assets.py --polyhaven` | CC0 1.0 |
| **GRScenes-100** (indoor furniture meshes & MDL) | `assets/grscenes_100/` | HuggingFace `LightwheelAI/GRScenes-100` | Upstream dataset license |
| **NVIDIA Isaac Assets** (`Biped_Setup.usd`, characters) | `assets/isaac_5.1.0/Assets/Isaac/5.1/` | NVIDIA Isaac Sim Local Assets Pack | NVIDIA Software / Assets License |
| **Hunyuan3D 2.0** (16 domain specialty props) | `assets/generated_m6/` | Local server (`scripts/hunyuan3d_server.py`) + `configs/assets/specialty_assets.yaml` + `scripts/ingest_asset.py` | Tencent Hunyuan3D 2.0 License |
| **OpenVDB** (volumetric smoke/dust guides) | `assets/openvdb/` | Optional public OpenVDB smoke volumes | Upstream asset license |

After placing any optional asset pack under `$SILLAGE_ASSETS_DIR`, rebuild the unified local index once:

```bash
python -m sillage.assets.registry
```

## 3. Conceptual Lineage & Attribution

Sillage's architecture synthesizes insights from five complementary research directions—re-implemented cleanly from scratch on a unified OpenUSD + PhysX backbone:
- **MANSION**: Empty-shell multi-floor program planning and irregular wing partitioning.
- **ProcTHOR**: Data-driven furniture groupings and receptacle small-object co-occurrence priors.
- **SimLife**: Long-horizon autonomous human routines decoupled from robot tasks.
- **RubbleSim**: Physics-driven sequential debris settling and internal rubble voids.
- **DisasterWorld**: Frozen-geometry multi-variant post-disaster evaluation.

See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for the complete license matrix.
