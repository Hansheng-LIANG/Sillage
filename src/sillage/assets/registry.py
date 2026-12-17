"""Asset discovery, indexing, and lookup across GRScenes, Isaac Sim 5.1, PolyHaven, and OpenVDB."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AssetEntry:
    asset_id: str
    source: str  # grscenes_home | grscenes_commercial | isaac_people | isaac_props | polyhaven_hdri | polyhaven_pbr | openvdb
    category: str
    usd_path: str
    articulated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


CATEGORY_ALIASES: dict[str, list[str]] = {
    # Seating & Living (most-specific first so generic "chair"/"table" never shadows)
    "sofa": ["sofa", "couch", "loveseat", "sectional"],
    "armchair": ["armchair", "chair", "stool"],
    "office_chair": ["office_chair", "swivel_chair", "desk_chair", "chair", "stool"],
    "chair": ["dining_chair", "chair", "armchair", "stool"],
    "stool": ["stool", "chair"],
    # Tables & Desks
    "coffee_table": ["coffee_table", "tea_table", "side_table", "table"],
    "dining_table": ["dining_table", "table"],
    "conference_table": ["conference_table", "table", "desk"],
    "table": ["table", "dining_table", "coffee_table", "side_table", "desk"],
    "desk": ["office_desk", "desk", "table"],
    "nightstand": ["nightstand", "cabinet", "table"],
    # Storage & Bedroom
    "cabinet": ["cabinet", "wardrobe", "cupboard", "drawer"],
    "bookshelf": ["bookshelf", "bookcase", "shelf", "cabinet"],
    "shelf": ["shelf", "bookshelf", "cabinet"],
    "bed": ["bed"],
    # Appliances & Home
    "tv": ["tv", "monitor"],
    "refrigerator": ["refrigerator", "cabinet"],
    "washingmachine": ["washingmachine", "cabinet"],
    # Tabletop / on_surface small items
    "monitor": ["monitor", "tv"],
    "laptop": ["laptop", "monitor"],
    "keyboard": ["keyboard"],
    "mouse": ["mouse"],
    "book": ["book"],
    "cup": ["cup", "mugs", "bottle"],
    "bottle": ["bottle", "cup"],
    "plate": ["plate", "bowl"],
    "lamp": ["lamp", "light"],
    "ceiling_light": ["ceiling_light", "light"],
    "decoration": ["decoration", "plant", "clock"],
    "pillow": ["pillow"],
    # Industrial / Warehouse / Commercial
    "packing_table": ["packingtable", "table", "desk"],
    "pallet": ["pallet"],
    "klt_bin": ["klt_bin", "flip_stack", "box"],
    "dolly": ["dolly", "shoppingtrolley"],
    "forklift": ["forklift"],
    "conveyor": ["conveyors"],
    "industrial_rack": ["industrial_rack", "rack", "storage_rack", "sektion_cabinet", "shelf", "packingtable"],
    "shopping_trolley": ["shoppingtrolley", "dolly"],
    "storage_box": ["storage_box", "klt_bin", "flip_stack", "box", "basket"],
    "cardboard_box": ["cardboard_box", "carton", "crate", "cardboard", "package", "box", "storage_box"],
    # General & v0.2 4-Tier Living Details
    "plant": ["potted_plant", "plant", "flower"],
    "door": ["door"],
    "trash_can": ["trashcan", "wastebasket", "trash", "bin", "garbage"],
    "trashcan": ["trashcan", "wastebasket", "trash", "bin"],
    "curtain": ["curtain", "drape", "blinds"],
    "picture": ["picture", "painting", "poster", "frame"],
    "poster": ["poster", "picture", "sign"],
    "mirror": ["mirror"],
    "clock": ["clock", "decoration"],
    "blanket": ["blanket", "towel", "pillow"],
    "towel": ["towel", "blanket"],
    "shoe": ["shoe", "shoes"],
    "backpack": ["backpack", "bag", "basket"],
    "luggage": ["luggage", "suitcase", "box"],
    "basket": ["basket", "box"],
    "clothes": ["clothes", "towel", "blanket"],
    "microwave": ["microwave", "oven", "electriccooker"],
    "coffeemaker": ["coffeemaker", "electriccooker", "pot"],
    "oven": ["oven", "microwave"],
    "sink": ["sink", "faucet"],
    "pen": ["pen", "book"],
    "bowl": ["bowl", "plate", "cup"],
    "whiteboard": ["whiteboard", "poster", "picture"],
    "rug": ["rug", "carpet", "mat"],
    "wardrobe": ["wardrobe", "cabinet", "locker"],
    "locker": ["locker", "cabinet"],
    "partition": ["partition", "panel", "shelf"],
    "beaker": ["beaker", "bottle", "cup"],
    "brick_fragment": ["brick_fragment", "rubble", "box"],
    "glass_shard": ["glass_shard", "rubble"],
    "ceiling_tile": ["ceiling_tile", "panel", "rubble"],
    # Domain-specific (medical, laboratory, commercial, disaster; populated via gen3d / procedural)
    "hospital_bed": ["hospital_bed", "bed"],
    "medical_monitor": ["medical_monitor", "monitor", "iv_stand"],
    "iv_stand": ["iv_stand", "medical_monitor", "lamp"],
    "fume_hood": ["fume_hood", "cabinet"],
    "lab_bench": ["lab_bench", "packing_table", "desk", "table"],
    "microscope": ["microscope", "decoration", "lamp"],
    "checkout_counter": ["checkout_counter", "cabinet", "desk", "table"],
    "display_fridge": ["display_fridge", "refrigerator", "cabinet"],
    "rubble_pile": ["rubble_pile", "storage_box", "cardboard_box"],
}

DEFAULT_PROP_SOURCES: tuple[str, ...] = (
    "grscenes_home",
    "grscenes_commercial",
    "isaac_props",
    "gen3d",
    "procedural",
)


def _scan_grscenes(gr_root: Path) -> list[AssetEntry]:
    entries: list[AssetEntry] = []
    if not gr_root.exists():
        return entries

    for split in ("home_scenes", "commercial_scenes"):
        models_dir = gr_root / split / "models" / "object"
        if not models_dir.exists():
            continue
        source_name = f"grscenes_{split.split('_')[0]}"
        for group_name in ("articulated", "others"):
            group_dir = models_dir / group_name
            if not group_dir.exists():
                continue
            is_art = group_name == "articulated"
            for cat_dir in sorted(group_dir.iterdir()):
                if not cat_dir.is_dir():
                    continue
                cat = cat_dir.name.lower()
                # Each asset UID sits one level beneath cat_dir with instance.usd
                for uid_dir in sorted(cat_dir.iterdir()):
                    if not uid_dir.is_dir():
                        continue
                    usd = uid_dir / "instance.usd"
                    if not usd.is_file():
                        # Fallback: first sorted .usd in uid_dir for determinism
                        usds = sorted(uid_dir.glob("*.usd"))
                        if not usds:
                            continue
                        usd = usds[0]
                    entries.append(
                        AssetEntry(
                            asset_id=f"{source_name}/{cat}/{uid_dir.name}",
                            source=source_name,
                            category=cat,
                            usd_path=str(usd),
                            articulated=is_art,
                        )
                    )
    return entries


def _classify_person_role(name: str, extended: bool = False) -> str:
    low = name.lower()
    if extended:
        return "civilian"
    if "construction" in low or "worker" in low:
        return "worker"
    if "police" in low:
        return "police"
    if "medical" in low or "doctor" in low or "nurse" in low:
        return "medical"
    if "business" in low:
        return "business"
    return "civilian"


def _classify_hdri_kind(filename: str) -> str:
    low = filename.lower()
    if any(
        tok in low
        for tok in (
            "studio",
            "workshop",
            "autoshop",
            "interior",
            "warehouse",
            "fireplace",
            "hall",
            "lobe_haus",
            "lebombo",
        )
    ):
        return "indoor_studio"
    if any(tok in low for tok in ("night", "moonless")):
        return "outdoor_night"
    if any(tok in low for tok in ("sunset", "sunrise", "dawn", "on_fire")):
        return "outdoor_dusk"
    return "outdoor_day"


def _scan_isaac_people(isaac_root: Path) -> list[AssetEntry]:
    entries: list[AssetEntry] = []
    people_root = isaac_root / "Isaac" / "People"
    # Characters/ uses Reallusion RL_BoneRoot (natively compatible with Biped_Setup.usd AnimationGraph).
    # DH_Characters_Extended/ uses 110k-vert DHGen Root/Hips rigs and is indexed separately as `isaac_people_dh`.
    scan_dirs = [
        (people_root / "Characters", "isaac_people", "isaac_people", False),
        (people_root / "DH_Characters_Extended", "isaac_people_dh", "isaac_people_dh", True),
    ]
    for chars_dir, source_name, id_prefix, is_extended in scan_dirs:
        if not chars_dir.exists():
            continue
        for char_dir in sorted(chars_dir.iterdir()):
            if (
                not char_dir.is_dir()
                or char_dir.name.startswith(".")
                or char_dir.name == "biped_demo"
            ):
                continue
            candidates = sorted(char_dir.glob("*.usd"))
            if not candidates:
                continue
            chosen = candidates[0]
            for c in candidates:
                if c.stem.lower() in char_dir.name.lower():
                    chosen = c
                    break
            entries.append(
                AssetEntry(
                    asset_id=f"{id_prefix}/{char_dir.name}",
                    source=source_name,
                    category="person",
                    usd_path=str(chosen),
                    articulated=True,
                    extra={"role": _classify_person_role(char_dir.name, is_extended)},
                )
            )
    return entries


def _scan_isaac_people_animations(isaac_root: Path) -> list[AssetEntry]:
    entries: list[AssetEntry] = []
    anim_dir = isaac_root / "Isaac" / "People" / "Animations"
    if not anim_dir.exists():
        return entries
    for usd in sorted(anim_dir.glob("*.usd")):
        entries.append(
            AssetEntry(
                asset_id=f"isaac_people_anim/{usd.stem}",
                source="isaac_people_anim",
                category="animation",
                usd_path=str(usd),
            )
        )
    return entries


def _scan_isaac_props(isaac_root: Path) -> list[AssetEntry]:
    entries: list[AssetEntry] = []
    props_dir = isaac_root / "Isaac" / "Props"
    if not props_dir.exists():
        return entries
    for usd in sorted(props_dir.rglob("*.usd")):
        # Skip sub-component / thumbnail / payload directories
        rel = usd.relative_to(props_dir)
        parts_lower = [p.lower() for p in rel.parts]
        if any(skip in parts_lower for skip in ("textures", "materials", "thumbs", ".thumbs", "subusds")):
            continue
        cat = rel.parts[0].lower() if len(rel.parts) > 1 else usd.stem.lower()
        entries.append(
            AssetEntry(
                asset_id=f"isaac_props/{rel.with_suffix('').as_posix()}",
                source="isaac_props",
                category=cat,
                usd_path=str(usd),
            )
        )
    return entries


def _scan_polyhaven(env_assets_root: Path) -> list[AssetEntry]:
    entries: list[AssetEntry] = []
    hdri_dir = env_assets_root / "polyhaven_hdris"
    if hdri_dir.exists():
        for f in sorted(hdri_dir.iterdir()):
            if f.suffix.lower() in (".exr", ".hdr") and f.is_file():
                entries.append(
                    AssetEntry(
                        asset_id=f"polyhaven/{f.name}",
                        source="polyhaven_hdri",
                        category="hdri",
                        usd_path=str(f),
                        extra={"lighting_kind": _classify_hdri_kind(f.name)},
                    )
                )

    tex_dir = env_assets_root / "polyhaven_textures"
    if tex_dir.exists():
        for mat_dir in sorted(tex_dir.iterdir()):
            if not mat_dir.is_dir():
                continue
            maps: dict[str, str] = {}
            for img in sorted(mat_dir.iterdir()):
                if not img.is_file():
                    continue
                name_l = img.name.lower()
                if "_diff_" in name_l:
                    maps["diffuse"] = str(img)
                elif "_rough_" in name_l:
                    maps["roughness"] = str(img)
                elif "_nor_gl_" in name_l:
                    maps["normal"] = str(img)
                elif "_disp_" in name_l:
                    maps["displacement"] = str(img)
            if "diffuse" in maps:
                entries.append(
                    AssetEntry(
                        asset_id=f"polyhaven/{mat_dir.name}",
                        source="polyhaven_pbr",
                        category="pbr_material",
                        usd_path=maps["diffuse"],
                        extra=maps,
                    )
                )
    return entries


def _scan_openvdb(openvdb_root: Path) -> list[AssetEntry]:
    entries: list[AssetEntry] = []
    if not openvdb_root.exists():
        return entries
    for f in sorted(openvdb_root.rglob("*.vdb")):
        entries.append(
            AssetEntry(
                asset_id=f"openvdb/{f.name}",
                source="openvdb",
                category="smoke_vdb",
                usd_path=str(f),
            )
        )
    return entries


def _scan_ingested_assets(root_dir: Path, source_name: str) -> list[AssetEntry]:
    """Scan assets ingested via sillage.assets.ingest (instance.usd + asset_meta.json)."""
    entries: list[AssetEntry] = []
    if not root_dir.exists():
        return entries
    for meta_file in sorted(root_dir.rglob("asset_meta.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            usd = Path(meta.get("usd_path") or (meta_file.parent / "instance.usd"))
            if not usd.is_file():
                usd = meta_file.parent / "instance.usd"
            if not usd.is_file():
                continue
            entries.append(
                AssetEntry(
                    asset_id=meta["asset_id"],
                    source=meta.get("source", source_name),
                    category=meta["category"],
                    usd_path=str(usd.resolve()),
                    articulated=bool(meta.get("articulated", False)),
                    extra=meta.get("extra", {}),
                )
            )
        except Exception:
            continue
    return entries


class AssetRegistry:
    """Fast in-memory asset index loaded from or compiled into JSON."""

    def __init__(self, entries: list[AssetEntry]) -> None:
        self.entries = entries
        self._by_id: dict[str, AssetEntry] = {e.asset_id: e for e in entries}
        self._by_source: dict[str, list[AssetEntry]] = {}
        self._by_category: dict[str, list[AssetEntry]] = {}
        for e in entries:
            self._by_source.setdefault(e.source, []).append(e)
            self._by_category.setdefault(e.category.lower(), []).append(e)

    @classmethod
    def build(
        cls,
        data_infra_root: str | Path | None = None,
        save_path: str | Path | None = None,
    ) -> AssetRegistry:
        from sillage.config import default_assets_dir

        root = Path(data_infra_root) if data_infra_root is not None else default_assets_dir()
        entries: list[AssetEntry] = []
        entries.extend(_scan_grscenes(root / "assets" / "grscenes_100"))
        entries.extend(_scan_isaac_people(root / "assets" / "isaac_5.1.0" / "Assets" / "Isaac" / "5.1"))
        entries.extend(_scan_isaac_people_animations(root / "assets" / "isaac_5.1.0" / "Assets" / "Isaac" / "5.1"))
        entries.extend(_scan_isaac_props(root / "assets" / "isaac_5.1.0" / "Assets" / "Isaac" / "5.1"))
        poly_root = root / "assets_raw" / "env_assets"
        if not poly_root.exists() and (root / "env_assets").exists():
            poly_root = root / "env_assets"
        entries.extend(_scan_polyhaven(poly_root))
        entries.extend(_scan_openvdb(root / "assets" / "openvdb"))
        entries.extend(_scan_ingested_assets(root / "assets" / "gen3d", "gen3d"))
        entries.extend(_scan_ingested_assets(root / "assets" / "procedural", "procedural"))

        reg = cls(entries)
        if save_path is not None:
            reg.save(save_path)
        return reg

    def upsert(self, entry: AssetEntry, save_path: str | Path | None = None) -> None:
        """Insert or replace an AssetEntry in memory (and persist if save_path is provided)."""
        if entry.asset_id in self._by_id:
            old = self._by_id[entry.asset_id]
            self.entries = [e for e in self.entries if e.asset_id != entry.asset_id]
            if old.source in self._by_source:
                self._by_source[old.source] = [
                    e for e in self._by_source[old.source] if e.asset_id != entry.asset_id
                ]
            old_cat = old.category.lower()
            if old_cat in self._by_category:
                self._by_category[old_cat] = [
                    e for e in self._by_category[old_cat] if e.asset_id != entry.asset_id
                ]
        self.entries.append(entry)
        self._by_id[entry.asset_id] = entry
        self._by_source.setdefault(entry.source, []).append(entry)
        self._by_category.setdefault(entry.category.lower(), []).append(entry)
        if save_path is not None:
            self.save(save_path)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_entries": len(self.entries),
            "counts_by_source": {k: len(v) for k, v in sorted(self._by_source.items())},
            "entries": [asdict(e) for e in self.entries],
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> AssetRegistry:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = [AssetEntry(**item) for item in data["entries"]]
        return cls(entries)

    def get(self, asset_id: str) -> AssetEntry | None:
        return self._by_id.get(asset_id)

    def find_prop(
        self,
        category: str,
        asset_id: str | None = None,
        rng: random.Random | None = None,
        allowed_sources: list[str] | None = None,
    ) -> AssetEntry | None:
        if asset_id and asset_id in self._by_id:
            return self._by_id[asset_id]

        valid_sources = (
            tuple(allowed_sources)
            if allowed_sources
            else DEFAULT_PROP_SOURCES
        )
        cat_l = category.lower()
        search_terms = CATEGORY_ALIASES.get(cat_l, [cat_l])

        def _usable(e: AssetEntry) -> bool:
            if e.extra.get("qa_failed"):
                return False
            low_p = e.usd_path.lower()
            if "/configurations/" in low_p:
                return False
            return not low_p.endswith(
                (
                    "_collisions.usd",
                    "_collision.usd",
                    "_physics.usd",
                    "_visuals.usd",
                    "_base.usd",
                    "_inst.usd",
                    "_instanceable.usd",
                )
            )

        def _search(sources: tuple[str, ...]) -> list[AssetEntry]:
            found: list[AssetEntry] = []
            # Exact category match first
            for term in search_terms:
                for e in self._by_category.get(term, []):
                    if e.source in sources and _usable(e):
                        found.append(e)
                if found:
                    return found
            # Substring fallback across category or asset_id
            for term in search_terms:
                for e in self.entries:
                    if e.source not in sources or not _usable(e):
                        continue
                    if term in e.category.lower() or term in e.asset_id.lower():
                        found.append(e)
                if found:
                    return found
            return found

        candidates = _search(valid_sources)
        if not candidates and allowed_sources:
            # Graceful fallback to all prop sources only if restricted pool has zero matches
            candidates = _search(DEFAULT_PROP_SOURCES)

        if not candidates:
            return None
        picker = rng or random.Random(0)
        return picker.choice(candidates)

    def find_person_animation(self, animation: str = "walk") -> AssetEntry | None:
        anims = self._by_source.get("isaac_people_anim", [])
        if not anims:
            return None
        pref_map = {
            "walk": ("stand_walk_loop_in_place", "stand_walk_loop"),
            "idle": ("stand_idle_loop",),
            "wave": ("stand_idle_wave_loop",),
            "look_around": ("lookaround",),
            "sit": ("sit",),
        }
        keywords = pref_map.get(animation.lower(), ("stand_walk_loop_in_place",))
        for kw in keywords:
            for e in anims:
                if kw in e.asset_id.lower():
                    return e
        return anims[0]

    def find_person(
        self,
        asset_id: str | None = None,
        rng: random.Random | None = None,
        exclude_ids: set[str] | None = None,
        prefer_civilian: bool = True,
    ) -> AssetEntry | None:
        if asset_id and asset_id in self._by_id:
            return self._by_id[asset_id]
        people = self._by_source.get("isaac_people", [])
        if not people:
            return None
        # Prefer cleaner non-"original_" USD wrappers if available
        preferred = [p for p in people if not Path(p.asset_id).name.startswith("original_")]
        pool = preferred or people
        if exclude_ids:
            fresh = [p for p in pool if p.asset_id not in exclude_ids]
            if fresh:
                pool = fresh
        if prefer_civilian:
            non_worker = [
                p
                for p in pool
                if (p.extra.get("role") or _classify_person_role(p.asset_id, False))
                != "worker"
            ]
            if non_worker:
                pool = non_worker
        picker = rng or random.Random(0)
        return picker.choice(pool)

    def find_pbr(self, material_ref: str | None) -> AssetEntry | None:
        if not material_ref:
            return None
        if material_ref in self._by_id:
            return self._by_id[material_ref]
        key = material_ref.split("/")[-1].lower()
        pbrs = self._by_source.get("polyhaven_pbr", [])
        for e in pbrs:
            if key in e.asset_id.lower():
                return e
        # Keyword fallback (wood, concrete, marble, tile, plaster, wall, floor)
        for token in key.split("_"):
            if len(token) < 3:
                continue
            for e in pbrs:
                if token in e.asset_id.lower():
                    return e
        return pbrs[0] if pbrs else None

    def find_hdri(
        self,
        hdri_ref: str | None,
        rng: random.Random | None = None,
        prefer_outdoor: bool = True,
    ) -> AssetEntry | None:
        hdris = self._by_source.get("polyhaven_hdri", [])
        if not hdris:
            return None
        if hdri_ref:
            if hdri_ref in self._by_id:
                return self._by_id[hdri_ref]
            key = hdri_ref.split("/")[-1].lower()
            for e in hdris:
                if key in e.asset_id.lower():
                    return e
        pool = hdris
        if prefer_outdoor:
            outdoor = [
                e
                for e in hdris
                if (e.extra.get("lighting_kind") or _classify_hdri_kind(Path(e.usd_path).name))
                in ("outdoor_day", "outdoor_dusk")
            ]
            if outdoor:
                pool = outdoor
        return (rng or random.Random(0)).choice(pool)

    def summary(self) -> dict[str, Any]:
        top_cats = sorted(
            ((k, len(v)) for k, v in self._by_category.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )[:25]
        return {
            "total": len(self.entries),
            "by_source": {k: len(v) for k, v in sorted(self._by_source.items())},
            "top_categories": top_cats,
        }


if __name__ == "__main__":
    from sillage.config import default_assets_dir

    root = default_assets_dir()
    out_file = root / "assets" / "registry" / "asset_index.json"
    reg = AssetRegistry.build(data_infra_root=root, save_path=out_file)
    print(json.dumps(reg.summary(), indent=2, ensure_ascii=False))
    print(f"Saved asset registry to {out_file}")
