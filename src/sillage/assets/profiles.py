"""Dimensional bounds and physical/breakability asset profiles for indoor worlds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import random
from typing import Any

# Acceptable footprint (long and short edges) and height in metres.
BOUNDS = {
    "conference_table": ((1.8, 2.8), (0.78, 1.32), (0.66, 0.88)),
    "desk": ((0.9, 1.9), (0.44, 1.0), (0.62, 0.95)),
    "dining_table": ((1.15, 2.0), (0.64, 1.25), (0.62, 0.95)),
    "office_chair": ((0.45, 0.84), (0.36, 0.82), (0.70, 1.28)),
    "bed": ((1.78, 2.4), (0.75, 2.05), (0.32, 1.4)),
    "sofa": ((1.4, 2.7), (0.58, 1.16), (0.49, 1.12)),
    "plant": ((0.15, 0.85), (0.13, 0.75), (0.28, 1.6)),
    "refrigerator": ((0.55, 1.10), (0.50, 0.95), (1.35, 2.25)),
    "cabinet": ((0.45, 1.80), (0.30, 0.85), (0.55, 2.15)),
    "bookshelf": ((0.50, 1.80), (0.25, 0.65), (0.85, 2.25)),
    "shelf": ((0.50, 1.80), (0.25, 0.65), (0.80, 2.25)),
    "chair": ((0.40, 0.85), (0.38, 0.80), (0.65, 1.15)),
    "coffee_table": ((0.60, 1.50), (0.40, 0.95), (0.30, 0.60)),
    "table": ((0.80, 2.00), (0.50, 1.20), (0.60, 0.95)),
    "tv": ((0.70, 1.60), (0.06, 0.40), (0.45, 1.10)),
    # Extended domain-specific assets (medical, laboratory, commercial, disaster)
    "hospital_bed": ((1.95, 2.35), (0.88, 1.15), (0.75, 1.25)),
    "medical_monitor": ((0.35, 0.75), (0.35, 0.70), (1.15, 1.65)),
    "iv_stand": ((0.40, 0.65), (0.40, 0.65), (1.50, 2.05)),
    "fume_hood": ((1.20, 2.00), (0.75, 1.05), (1.95, 2.45)),
    "lab_bench": ((1.40, 2.40), (0.65, 1.00), (0.78, 0.95)),
    "microscope": ((0.18, 0.38), (0.16, 0.34), (0.30, 0.52)),
    "checkout_counter": ((1.40, 2.40), (0.65, 1.00), (0.85, 1.15)),
    "display_fridge": ((0.65, 1.40), (0.55, 0.90), (1.65, 2.15)),
    "rubble_pile": ((0.55, 1.60), (0.45, 1.30), (0.20, 0.75)),
}


@dataclass(frozen=True)
class PhysicalAssetProfile:
    """Standardized physical, support, and breakability metadata for an asset category."""

    category: str
    material_class: str  # wood | metal | glass | concrete | plastic | fabric | ceramic | paper | composite
    physics_role: str  # fixed | pushable | articulated | topple_prone | fragile
    mass_kg: float
    mass_range_kg: tuple[float, float]
    com_height_ratio: float  # 0..1 normalized Z of center of mass
    support_surface_ratio: float  # 0 means non-supporting, 1.0 means top surface
    collision_proxy: str  # box | compound_legs | convex_hull | convex_decomp | none
    breakable: bool = False
    shatter_material: str | None = None
    fragment_count_range: tuple[int, int] = (0, 0)
    friction_static: float = 0.75
    friction_dynamic: float = 0.60
    restitution: float = 0.05
    canonical_front_axis: str = "+X"

    def topple_susceptibility(
        self, size_xyz: tuple[float, float, float] | None = None
    ) -> float:
        """Estimate topple tendency from aspect ratio and center-of-mass height.

        Returns a dimensionless score (> 1.0 means tall/narrow and easily toppled by lateral shock).
        """
        if not size_xyz:
            return 1.35 if self.physics_role == "topple_prone" else 0.45
        sx, sy, sz = (max(float(v), 0.02) for v in size_xyz)
        narrow_base = min(sx, sy)
        com_z = sz * self.com_height_ratio
        # Tipping acceleration threshold is roughly g * (narrow_base / (2 * com_z))
        return round((2.0 * com_z) / narrow_base, 3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _p(
    cat: str,
    mat: str,
    role: str,
    mass: float,
    mrange: tuple[float, float],
    com: float = 0.50,
    supp: float = 0.0,
    proxy: str = "box",
    brk: bool = False,
    shatter: str | None = None,
    frags: tuple[int, int] = (0, 0),
    fs: float = 0.75,
    fd: float = 0.60,
) -> PhysicalAssetProfile:
    return PhysicalAssetProfile(
        category=cat,
        material_class=mat,
        physics_role=role,
        mass_kg=mass,
        mass_range_kg=mrange,
        com_height_ratio=com,
        support_surface_ratio=supp,
        collision_proxy=proxy,
        breakable=brk,
        shatter_material=shatter,
        fragment_count_range=frags,
        friction_static=fs,
        friction_dynamic=fd,
    )


# Curated physical & breakability profiles covering core office/lab, dorm/apartment,
# industrial, medical, and general indoor categories.
CATEGORY_PROFILES: dict[str, PhysicalAssetProfile] = {
    # --- High-COM / Topple-prone furniture & tall fixtures ---
    "bookshelf": _p("bookshelf", "wood", "topple_prone", 34.0, (18.0, 65.0), 0.56, 0.95, "compound_legs"),
    "shelf": _p("shelf", "metal", "topple_prone", 30.0, (15.0, 70.0), 0.55, 0.95, "compound_legs"),
    "rack": _p("rack", "metal", "topple_prone", 45.0, (25.0, 120.0), 0.54, 0.95, "compound_legs"),
    "refrigerator": _p("refrigerator", "metal", "topple_prone", 68.0, (45.0, 110.0), 0.48, 1.0, "box"),
    "wardrobe": _p("wardrobe", "wood", "topple_prone", 58.0, (35.0, 95.0), 0.54, 1.0, "box"),
    "locker": _p("locker", "metal", "topple_prone", 42.0, (25.0, 75.0), 0.54, 1.0, "box"),
    "water_dispenser": _p("water_dispenser", "plastic", "topple_prone", 18.0, (12.0, 28.0), 0.62, 1.0, "box"),
    "iv_stand": _p("iv_stand", "metal", "topple_prone", 5.5, (3.5, 9.0), 0.64, 0.0, "compound_legs"),
    "medical_monitor": _p("medical_monitor", "plastic", "topple_prone", 14.0, (8.0, 22.0), 0.62, 0.0, "compound_legs", True, "glass_plastic", (2, 4)),
    "plant": _p("plant", "ceramic", "topple_prone", 6.5, (1.5, 18.0), 0.52, 0.0, "convex_hull", True, "ceramic_soil", (2, 4)),
    "lamp": _p("lamp", "metal", "topple_prone", 2.8, (0.8, 8.0), 0.58, 0.0, "convex_hull", True, "glass_metal", (2, 3)),
    "partition": _p("partition", "composite", "topple_prone", 16.0, (8.0, 32.0), 0.56, 0.0, "box"),
    # --- Tables, desks, beds, counters, sofas (primary support furniture) ---
    "desk": _p("desk", "wood", "fixed", 32.0, (18.0, 55.0), 0.62, 1.0, "compound_legs"),
    "table": _p("table", "wood", "fixed", 28.0, (14.0, 50.0), 0.60, 1.0, "compound_legs"),
    "dining_table": _p("dining_table", "wood", "fixed", 36.0, (20.0, 60.0), 0.60, 1.0, "compound_legs"),
    "conference_table": _p("conference_table", "wood", "fixed", 55.0, (35.0, 95.0), 0.58, 1.0, "compound_legs"),
    "coffee_table": _p("coffee_table", "wood", "pushable", 14.0, (7.0, 26.0), 0.55, 1.0, "compound_legs"),
    "lab_bench": _p("lab_bench", "metal", "fixed", 78.0, (50.0, 130.0), 0.58, 1.0, "compound_legs"),
    "counter": _p("counter", "wood", "fixed", 52.0, (30.0, 90.0), 0.48, 1.0, "box"),
    "worktop": _p("worktop", "composite", "fixed", 24.0, (12.0, 45.0), 0.50, 1.0, "box"),
    "cabinet": _p("cabinet", "wood", "fixed", 30.0, (12.0, 65.0), 0.48, 1.0, "box"),
    "fume_hood": _p("fume_hood", "metal", "fixed", 120.0, (85.0, 180.0), 0.52, 0.42, "box"),
    "bed": _p("bed", "wood", "fixed", 55.0, (35.0, 95.0), 0.40, 0.43, "box"),
    "hospital_bed": _p("hospital_bed", "metal", "fixed", 85.0, (60.0, 130.0), 0.42, 0.50, "box"),
    "bunk_bed": _p("bunk_bed", "metal", "fixed", 92.0, (65.0, 140.0), 0.55, 0.68, "compound_legs"),
    "mattress": _p("mattress", "fabric", "fixed", 18.0, (10.0, 32.0), 0.50, 1.0, "box"),
    "couch": _p("couch", "fabric", "fixed", 45.0, (28.0, 78.0), 0.42, 0.48, "box"),
    "sofa": _p("sofa", "fabric", "fixed", 45.0, (28.0, 78.0), 0.42, 0.48, "box"),
    "sofachair": _p("sofachair", "fabric", "pushable", 18.0, (12.0, 28.0), 0.44, 0.48, "box"),
    # --- Movable & articulated furniture ---
    "chair": _p("chair", "composite", "pushable", 5.5, (3.5, 11.0), 0.52, 0.52, "compound_legs", fs=0.65, fd=0.52),
    "office_chair": _p("office_chair", "composite", "pushable", 9.0, (6.0, 15.0), 0.50, 0.52, "compound_legs", fs=0.45, fd=0.35),
    "stool": _p("stool", "metal", "pushable", 4.2, (2.5, 7.5), 0.56, 1.0, "compound_legs"),
    "cart": _p("cart", "metal", "pushable", 14.0, (8.0, 28.0), 0.46, 0.90, "compound_legs", fs=0.35, fd=0.25),
    "door": _p("door", "wood", "articulated", 22.0, (14.0, 38.0), 0.50, 0.0, "box"),
    "drawer": _p("drawer", "wood", "articulated", 4.5, (2.0, 9.0), 0.48, 0.85, "box"),
    "drawer_front": _p("drawer_front", "wood", "fixed", 1.8, (0.8, 4.0), 0.50, 0.0, "box"),
    # --- Fragile / surface props (released during disaster bake) ---
    "monitor": _p("monitor", "glass", "fragile", 4.2, (2.2, 8.5), 0.58, 0.0, "convex_hull", True, "glass_plastic", (2, 4)),
    "tv": _p("tv", "glass", "fragile", 11.0, (5.5, 22.0), 0.55, 0.0, "box", True, "glass_plastic", (3, 5)),
    "laptop": _p("laptop", "metal", "fragile", 1.8, (1.1, 3.0), 0.42, 0.0, "box", True, "plastic_metal", (1, 2)),
    "keyboard": _p("keyboard", "plastic", "pushable", 0.7, (0.4, 1.4), 0.50, 0.0, "box"),
    "mouse": _p("mouse", "plastic", "pushable", 0.12, (0.08, 0.2), 0.50, 0.0, "box"),
    "printer": _p("printer", "plastic", "pushable", 14.0, (6.0, 35.0), 0.48, 1.0, "box"),
    "copier": _p("copier", "metal", "topple_prone", 58.0, (35.0, 95.0), 0.48, 1.0, "box"),
    "projector": _p("projector", "plastic", "fragile", 3.5, (2.0, 6.5), 0.50, 0.0, "box", True, "glass_plastic", (2, 3)),
    "telephone": _p("telephone", "plastic", "pushable", 0.8, (0.4, 1.5), 0.48, 0.0, "box"),
    "speaker": _p("speaker", "composite", "pushable", 2.2, (0.8, 6.0), 0.50, 0.0, "box"),
    "microwave": _p("microwave", "metal", "pushable", 12.0, (8.0, 18.0), 0.48, 1.0, "box", True, "glass_metal", (2, 3)),
    "coffeemaker": _p("coffeemaker", "plastic", "fragile", 3.2, (1.8, 6.0), 0.52, 0.0, "convex_hull", True, "glass_plastic", (2, 3)),
    "electriccooker": _p("electriccooker", "metal", "pushable", 3.5, (2.0, 6.0), 0.46, 0.0, "convex_hull"),
    "microscope": _p("microscope", "metal", "fragile", 4.5, (2.5, 8.0), 0.55, 0.0, "convex_hull", True, "glass_metal", (2, 4)),
    "bottle": _p("bottle", "glass", "fragile", 0.65, (0.2, 1.8), 0.52, 0.0, "convex_hull", True, "glass", (2, 4)),
    "cup": _p("cup", "ceramic", "fragile", 0.35, (0.15, 0.7), 0.50, 0.0, "convex_hull", True, "ceramic", (2, 3)),
    "plate": _p("plate", "ceramic", "fragile", 0.45, (0.2, 0.9), 0.50, 0.0, "convex_hull", True, "ceramic", (2, 4)),
    "bowl": _p("bowl", "ceramic", "fragile", 0.40, (0.2, 0.8), 0.45, 0.0, "convex_hull", True, "ceramic", (2, 3)),
    "tray": _p("tray", "plastic", "pushable", 0.50, (0.2, 1.2), 0.50, 1.0, "box"),
    "book": _p("book", "paper", "pushable", 0.65, (0.2, 1.8), 0.50, 1.0, "box"),
    "worksheet": _p("worksheet", "paper", "pushable", 0.05, (0.02, 0.2), 0.50, 0.0, "box"),
    "pen": _p("pen", "plastic", "pushable", 0.03, (0.01, 0.08), 0.50, 0.0, "box"),
    "box": _p("box", "paper", "pushable", 3.2, (0.8, 12.0), 0.48, 1.0, "box"),
    "basket": _p("basket", "plastic", "pushable", 1.8, (0.5, 5.0), 0.46, 0.0, "convex_hull"),
    "trashcan": _p("trashcan", "plastic", "pushable", 2.0, (0.8, 6.0), 0.44, 0.0, "convex_hull"),
    "backpack": _p("backpack", "fabric", "pushable", 3.5, (1.2, 8.0), 0.42, 0.0, "convex_hull"),
    "luggage": _p("luggage", "plastic", "topple_prone", 8.5, (4.0, 20.0), 0.52, 1.0, "box"),
    "shoe": _p("shoe", "fabric", "pushable", 0.45, (0.25, 0.9), 0.45, 0.0, "convex_hull"),
    "clothes": _p("clothes", "fabric", "pushable", 0.60, (0.2, 1.5), 0.45, 0.0, "convex_hull"),
    "pillow": _p("pillow", "fabric", "pushable", 0.80, (0.4, 1.5), 0.50, 0.0, "convex_hull"),
    "towel": _p("towel", "fabric", "pushable", 0.35, (0.15, 0.8), 0.50, 0.0, "box"),
    # --- Fixtures, structural trims & wall mounts ---
    "mirror": _p("mirror", "glass", "fragile", 6.0, (2.0, 15.0), 0.50, 0.0, "box", True, "glass", (3, 6)),
    "picture": _p("picture", "glass", "fragile", 2.5, (1.0, 6.0), 0.50, 0.0, "box", True, "glass_wood", (2, 4)),
    "clock": _p("clock", "plastic", "fragile", 1.1, (0.5, 2.5), 0.50, 0.0, "box", True, "glass_plastic", (2, 3)),
    "sign": _p("sign", "composite", "fixed", 1.2, (0.2, 4.0), 0.50, 0.0, "none"),
    "poster": _p("poster", "paper", "fixed", 0.2, (0.05, 0.5), 0.50, 0.0, "none"),
    "whiteboard": _p("whiteboard", "composite", "fixed", 12.0, (6.0, 24.0), 0.50, 0.0, "box"),
    "panel": _p("panel", "composite", "fixed", 6.0, (1.0, 25.0), 0.50, 1.0, "box"),
    "post": _p("post", "metal", "fixed", 8.0, (2.0, 25.0), 0.50, 1.0, "box"),
    "leg": _p("leg", "metal", "fixed", 3.5, (1.0, 10.0), 0.50, 1.0, "box"),
    "pedestal": _p("pedestal", "metal", "fixed", 10.0, (4.0, 22.0), 0.50, 1.0, "box"),
    "handle": _p("handle", "metal", "fixed", 0.3, (0.1, 1.0), 0.50, 0.0, "none"),
    "sink": _p("sink", "ceramic", "fixed", 14.0, (8.0, 25.0), 0.45, 0.0, "box"),
    "faucet": _p("faucet", "metal", "fixed", 1.5, (0.8, 3.0), 0.50, 0.0, "none"),
    "toilet": _p("toilet", "ceramic", "fixed", 32.0, (22.0, 48.0), 0.42, 0.0, "box"),
    "washingmachine": _p("washingmachine", "metal", "fixed", 62.0, (45.0, 85.0), 0.42, 1.0, "box"),
    "curtain": _p("curtain", "fabric", "fixed", 2.5, (1.0, 6.0), 0.50, 0.0, "none"),
    "rug": _p("rug", "fabric", "fixed", 3.0, (1.0, 8.0), 0.50, 1.0, "none"),
    "task_light": _p("task_light", "metal", "fragile", 1.8, (0.5, 5.0), 0.50, 0.0, "box", True, "glass_metal", (2, 3)),
    # --- Post-disaster / rubble ---
    "rubble": _p("rubble", "concrete", "pushable", 6.5, (0.8, 35.0), 0.46, 0.0, "convex_hull", fs=0.90, fd=0.80),
    "rubble_pile": _p("rubble_pile", "concrete", "fixed", 45.0, (15.0, 120.0), 0.38, 0.0, "convex_hull", fs=0.92, fd=0.82),
    "ceiling_tile": _p("ceiling_tile", "composite", "pushable", 2.4, (0.8, 6.0), 0.50, 0.0, "box", fs=0.75, fd=0.65),
    "glass_shard": _p("glass_shard", "glass", "pushable", 0.35, (0.1, 1.2), 0.50, 0.0, "convex_hull", fs=0.60, fd=0.50),
    "brick_fragment": _p("brick_fragment", "concrete", "pushable", 2.2, (0.6, 5.0), 0.48, 0.0, "convex_hull", fs=0.88, fd=0.78),
    "slab_debris": _p("slab_debris", "concrete", "fixed", 85.0, (35.0, 220.0), 0.48, 0.90, "box", fs=0.90, fd=0.82),
    # M6 horizontal-expansion specialty assets (hospital, warehouse, retail, hotel)
    "wheelchair": _p("wheelchair", "metal", "pushable", 18.0, (12.0, 25.0), 0.46, 0.48, "compound_boxes", fs=0.45, fd=0.35),
    "crash_cart": _p("crash_cart", "metal", "pushable", 42.0, (28.0, 60.0), 0.52, 0.95, "compound_boxes", fs=0.50, fd=0.40),
    "pharmacy_counter": _p("pharmacy_counter", "composite", "fixed", 110.0, (70.0, 160.0), 0.48, 0.96, "box"),
    "pallet_jack": _p("pallet_jack", "metal", "pushable", 68.0, (50.0, 95.0), 0.35, 0.25, "compound_boxes", fs=0.55, fd=0.45),
    "control_cabinet": _p("control_cabinet", "metal", "topple_prone", 95.0, (60.0, 160.0), 0.54, 0.98, "box"),
    "safety_cone": _p("safety_cone", "plastic", "pushable", 2.2, (1.0, 4.5), 0.35, 0.0, "convex_hull", fs=0.70, fd=0.60),
    "pallet_stack": _p("pallet_stack", "wood", "fixed", 140.0, (80.0, 260.0), 0.48, 0.95, "box"),
    "checkout_counter": _p("checkout_counter", "composite", "fixed", 105.0, (70.0, 150.0), 0.48, 0.96, "box"),
    "display_fridge": _p("display_fridge", "metal", "topple_prone", 135.0, (90.0, 200.0), 0.52, 0.95, "box", True, "glass", (3, 7)),
    "mannequin": _p("mannequin", "plastic", "topple_prone", 12.0, (7.0, 20.0), 0.56, 0.0, "convex_hull"),
    "vending_machine": _p("vending_machine", "metal", "topple_prone", 180.0, (120.0, 260.0), 0.52, 0.98, "box", True, "glass", (3, 8)),
    "luggage_cart": _p("luggage_cart", "metal", "pushable", 32.0, (20.0, 50.0), 0.44, 0.22, "compound_boxes", fs=0.45, fd=0.35),
    "minibar_cabinet": _p("minibar_cabinet", "wood", "fixed", 42.0, (28.0, 65.0), 0.48, 0.96, "box"),
    "luggage_rack": _p("luggage_rack", "wood", "pushable", 6.5, (4.0, 12.0), 0.45, 0.90, "compound_boxes"),
    "reception_desk": _p("reception_desk", "wood", "fixed", 120.0, (80.0, 180.0), 0.48, 0.96, "box"),
}

_MATERIAL_HINT_MAP = {
    "oak": "wood",
    "wood": "wood",
    "walnut": "wood",
    "steel": "metal",
    "mirror": "glass",
    "glass": "glass",
    "frost": "composite",
    "linen": "fabric",
    "sage": "fabric",
    "denim": "fabric",
    "concrete": "concrete",
    "brick": "concrete",
    "led": "glass",
}


def resolve_asset_profile(
    category: str,
    size_xyz: tuple[float, float, float] | None = None,
    attributes: dict[str, Any] | None = None,
) -> PhysicalAssetProfile:
    """Resolve physical & breakability metadata for any prop category + attributes."""
    key = category.lower().strip()
    base = CATEGORY_PROFILES.get(key)
    if base is None:
        for alias, target in (
            ("bookshel", "bookshelf"),
            ("chair", "chair"),
            ("table", "table"),
            ("desk", "desk"),
            ("cabinet", "cabinet"),
            ("fridge", "refrigerator"),
            ("screen", "monitor"),
            ("glass", "glass_shard"),
            ("debris", "rubble"),
        ):
            if alias in key:
                base = CATEGORY_PROFILES[target]
                break
    if base is None:
        base = _p(key, "composite", "pushable", 4.0, (0.5, 20.0))

    attrs = attributes or {}
    mat = base.material_class
    hint = str(attrs.get("material_hint", "")).lower()
    for token, mapped in _MATERIAL_HINT_MAP.items():
        if token in hint:
            mat = mapped
            break

    role = base.physics_role
    if size_xyz:
        sx, sy, sz = (max(float(v), 0.02) for v in size_xyz)
        # Tall slender objects behave as topple_prone unless explicitly anchored
        if sz >= 1.15 and min(sx, sy) / sz < 0.45 and role == "fixed" and key not in (
            "door",
            "fume_hood",
            "bunk_bed",
        ):
            role = "topple_prone"

    if mat == base.material_class and role == base.physics_role:
        return base
    return PhysicalAssetProfile(
        category=base.category,
        material_class=mat,
        physics_role=role,
        mass_kg=base.mass_kg,
        mass_range_kg=base.mass_range_kg,
        com_height_ratio=base.com_height_ratio,
        support_surface_ratio=base.support_surface_ratio,
        collision_proxy=base.collision_proxy,
        breakable=base.breakable or mat == "glass",
        shatter_material=base.shatter_material or ("glass" if mat == "glass" else None),
        fragment_count_range=base.fragment_count_range
        if base.fragment_count_range != (0, 0)
        else ((2, 5) if mat == "glass" else (0, 0)),
        friction_static=base.friction_static,
        friction_dynamic=base.friction_dynamic,
        restitution=base.restitution,
        canonical_front_axis=base.canonical_front_axis,
    )


def build_core_profile_catalog(
    audit_dir: Path | None = None,
    *,
    per_category_limit: int = 8,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Build a curated JSON catalog pairing audited asset IDs with physical profiles."""
    target_cats = categories or sorted(CATEGORY_PROFILES.keys())
    entries: list[dict[str, Any]] = []
    if audit_dir and audit_dir.exists():
        by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in target_cats}
        for file in sorted(audit_dir.glob("part*.jsonl")):
            for line in file.open():
                row = json.loads(line)
                cat = str(row.get("category", "")).lower()
                if row.get("status") != "bounded" or cat not in by_cat:
                    continue
                if len(by_cat[cat]) >= per_category_limit:
                    continue
                dims = tuple(float(v) for v in row["dims"])
                prof = resolve_asset_profile(cat, dims)
                by_cat[cat].append(
                    {
                        "asset_id": row["id"],
                        "source": row.get("source", "unknown"),
                        "category": cat,
                        "dims_m": list(dims),
                        "topple_susceptibility": prof.topple_susceptibility(dims),
                        "profile": prof.to_dict(),
                    }
                )
        for cat in target_cats:
            entries.extend(by_cat[cat])
    return {
        "schema_version": "1.0",
        "category_count": len(CATEGORY_PROFILES),
        "asset_count": len(entries),
        "categories": {k: v.to_dict() for k, v in sorted(CATEGORY_PROFILES.items())},
        "assets": entries,
    }


@lru_cache(1024)
def dimensions(path, convert):
    from sillage.worldgen.compiler.primitives import _inspect_referenced_usd

    _, _, a, b = _inspect_referenced_usd(path, convert)
    x, y, z = [d - c for c, d in zip(a, b)]
    return max(x, y), min(x, y), z


def select(registry, prop, entry, sources, seed):
    limits = BOUNDS.get(prop.category)
    if not limits or not entry or prop.asset_id:
        return entry
    rng = random.Random(f"{seed}/{prop.prop_id}")
    choices = [entry]
    best = None
    seen = set()
    for _ in range(60):
        item = (
            choices.pop()
            if choices
            else registry.find_prop(prop.category, rng=rng, allowed_sources=sources)
        )
        if not item or item.asset_id in seen:
            continue
        seen.add(item.asset_id)
        values = dimensions(item.usd_path, not item.source.startswith("grscenes"))
        penalty = sum(
            max(low - x, 0, x - high) / (high - low)
            for x, (low, high) in zip(values, limits)
        )
        if best is None or penalty < best[0]:
            best = (penalty, item, values)
        if penalty == 0 or len(seen) >= 16:
            break
    penalty, item, values = best
    prop.attributes["asset_selection"] = dict(
        initial=entry.asset_id,
        chosen=item.asset_id,
        dimensions_m=values,
        inspected=len(seen),
        within_range=penalty == 0,
        reason="functional_dimensions",
    )
    return item
