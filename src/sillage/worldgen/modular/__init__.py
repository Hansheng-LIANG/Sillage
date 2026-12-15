"""Modular multi-floor building synthesis: styles, port-constrained modules, and top-down furnishing."""

from .assembler import (
    BuildingGraph,
    PlacedModule,
    assemble_building,
    build_modular_world,
    diversity_metrics,
)
from .building_v2 import build_v2_building
from .furniture_groups import (
    ALL_GROUP_RECIPES,
    HOSPITAL_GROUP_RECIPES,
    SECONDARY_GROUP_RECIPES,
    FurnitureGroupRecipe,
    GroupMemberSpec,
    load_receptacle_priors,
    place_furniture_group,
    recipe_for_role,
    secondary_recipe_for_role,
)
from .hospital_flagship import (
    build_m7_hospital_flagship,
    compute_world_layered_fingerprints,
)
from .modules import MODULE_LIBRARY, PortSpec, RoomModuleSpec
from .program_planner import (
    ALL_BUILDING_THEMES,
    BuildingProgramPlan,
    EmptyShellSpec,
    FloorProgramSpec,
    RoomProgramSlot,
    default_shell_for_theme,
    plan_building_program,
    score_empty_shell_themes,
)
from .styles import BUILDING_STYLES, BuildingStyleSpec, get_building_style
from .wing_partition import (
    PartitionedRoom,
    WingPartitionResult,
    WingRoomRequest,
    partition_wing,
)

__all__ = [
    "ALL_BUILDING_THEMES",
    "ALL_GROUP_RECIPES",
    "BUILDING_STYLES",
    "BuildingGraph",
    "BuildingProgramPlan",
    "BuildingStyleSpec",
    "EmptyShellSpec",
    "FloorProgramSpec",
    "FurnitureGroupRecipe",
    "GroupMemberSpec",
    "HOSPITAL_GROUP_RECIPES",
    "MODULE_LIBRARY",
    "PartitionedRoom",
    "PlacedModule",
    "PortSpec",
    "RoomModuleSpec",
    "RoomProgramSlot",
    "SECONDARY_GROUP_RECIPES",
    "WingPartitionResult",
    "WingRoomRequest",
    "assemble_building",
    "build_m7_hospital_flagship",
    "build_modular_world",
    "build_v2_building",
    "compute_world_layered_fingerprints",
    "default_shell_for_theme",
    "diversity_metrics",
    "get_building_style",
    "load_receptacle_priors",
    "partition_wing",
    "place_furniture_group",
    "plan_building_program",
    "recipe_for_role",
    "score_empty_shell_themes",
    "secondary_recipe_for_role",
]
