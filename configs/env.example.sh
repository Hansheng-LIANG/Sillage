#!/usr/bin/env bash
# Example environment configuration for Tier 2 (NVIDIA Isaac Sim 5.1 GPU deployment).
# Copy to `env.local.sh`, adjust paths for your machine, and `source env.local.sh`.

export SILLAGE_ASSETS_DIR="${HOME}/.cache/sillage/assets"
export SILLAGE_CACHE_DIR="${HOME}/.cache/sillage"
export SILLAGE_OUTPUT_DIR="${PWD}/outputs"

# Optional Tier 2 paths (leave unset for Tier 0 / Tier 1 procedural-only usage)
export ISAAC_SIM_PATH="/path/to/isaac-sim-5.1.0"
export SILLAGE_ISAAC_ASSETS="${SILLAGE_ASSETS_DIR}/isaac_5.1.0/Assets/Isaac/5.1"
export SILLAGE_GRSCENES_DIR="${SILLAGE_ASSETS_DIR}/grscenes_100"

# Optional GRScenes MDL search paths (only needed if GRScenes-100 is installed)
if [ -d "${SILLAGE_GRSCENES_DIR}" ]; then
  export GRSCENES_MDL_PATHS="${SILLAGE_GRSCENES_DIR}/commercial_scenes/Materials:${SILLAGE_GRSCENES_DIR}/home_scenes/Materials"
  export MDL_SYSTEM_PATH="${GRSCENES_MDL_PATHS}${MDL_SYSTEM_PATH:+:${MDL_SYSTEM_PATH}}"
  export MDL_USER_PATH="${GRSCENES_MDL_PATHS}${MDL_USER_PATH:+:${MDL_USER_PATH}}"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y
