"""Real architectural floorplan templates, dataset converters (CubiCasa5k / RPLAN), and mutators."""

from .builtin_real import BUILTIN_REAL_TEMPLATES, get_builtin_template, list_builtin_templates
from .converters import (
    batch_import_cubicasa,
    batch_import_rplan,
    from_cubicasa_svg,
    from_rplan_mask,
)
from .mutator import mutate_template
from .schema import FloorplanTemplate, TemplateAnchor, TemplateOpening, TemplateRoom

__all__ = [
    "BUILTIN_REAL_TEMPLATES",
    "FloorplanTemplate",
    "TemplateAnchor",
    "TemplateOpening",
    "TemplateRoom",
    "batch_import_cubicasa",
    "batch_import_rplan",
    "from_cubicasa_svg",
    "from_rplan_mask",
    "get_builtin_template",
    "list_builtin_templates",
    "mutate_template",
]
