# Third-Party Notices & Dependency Boundaries

**Sillage** itself is released under the **Apache License 2.0** (Copyright 2026 Hansheng LIANG, Beijing Institute of Technology).

This repository contains **only original source code, declarative schemas, procedural recipes, lightweight offline demo JSON/YAML data, and documentation**. External third-party simulators, 3D asset packs, generative models, and datasets are **not redistributed** inside this repository and remain subject to their respective licenses.

## 1. Core Runtime Dependencies (Installed via PyPI or NVIDIA)

| Package / Platform | Role in Sillage | License |
|---|---|---|
| [OpenUSD (`usd-core`)](https://github.com/PixarAnimationStudios/OpenUSD) | Tier 1 & Tier 2 5-layer `.usda`/`.usd` world compilation & inspection | Modified Apache-2.0 (TOST) |
| [NVIDIA Isaac Sim 5.1](https://developer.nvidia.com/isaac/sim) | Tier 2 GPU PhysX baking, RTX rendering, `omni.anim.people` | NVIDIA Software License / Apache-2.0 (open components) |
| [NVIDIA Isaac Lab 2.3+](https://github.com/isaac-sim/IsaacLab) | Optional Tier 2 robot policy / RL integration | BSD-3-Clause |
| [Pydantic](https://github.com/pydantic/pydantic) | Declarative `WorldSpec` / `WorldManifest` / `SpatialFieldSpec` contracts | MIT |
| [NumPy](https://numpy.org/), [PyYAML](https://pyyaml.org/), [h5py](https://www.h5py.org/), [Pillow](https://python-pillow.org/), [imageio](https://imageio.readthedocs.io/) | Geometry, offline grids, HDF5 episode storage, image export | BSD / MIT |

## 2. Optional External Asset Packs & Generative Services (Fetched Separately by Users)

Users running **Tier 0** (pure Python) or **Tier 1** (`--procedural-only` pure OpenUSD) do **not** need any external assets. For photorealistic **Tier 2** deployments, Sillage supports plugging in:

| External Resource | Purpose | License / Terms |
|---|---|---|
| [PolyHaven](https://polyhaven.com/) | PBR floor/wall textures and HDRI environment domes | CC0 1.0 |
| [GRScenes-100](https://huggingface.co/datasets/LightwheelAI/GRScenes-100) | High-fidelity indoor interactive furniture meshes & MDL materials | Subject to upstream GRScenes dataset license |
| NVIDIA Isaac Sim Local Assets (`Biped_Setup.usd`, civilian/worker characters) | Articulated human characters & skeletal motion graphs | NVIDIA Omniverse / Isaac Assets License |
| [Hunyuan3D 2.0](https://github.com/Tencent/Hunyuan3D-2) | Optional local HTTP generation of domain-specialty meshes (wheelchairs, crash carts, pallet jacks, luggage carts) | Tencent Hunyuan3D 2.0 Community License |
| OpenVDB Smoke/Fog Volumes | Optional volumetric smoke assets | Upstream asset license |
| Qwen VLM / OpenAI-compatible Local LLM | Optional natural-language architectural layout refinement | Upstream model license |

## 3. Research Works Referenced for Architectural Inspiration

Sillage implements all algorithms cleanly from scratch on OpenUSD + PhysX without bundling code from external research repositories, while acknowledging conceptual inspiration from:
- **MANSION** (multi-floor architectural program planning and irregular wing partitioning)
- **ProcTHOR** (data-driven furniture groupings and receptacle small-object co-occurrence priors)
- **SimLife** (long-horizon autonomous human routines decoupled from robot tasks)
- **RubbleSim** (physics-driven sequential debris settling and internal rubble voids)
- **DisasterWorld** (frozen-geometry multi-variant post-disaster evaluation)
