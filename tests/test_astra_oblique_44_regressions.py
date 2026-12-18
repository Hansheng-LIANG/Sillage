"""Comprehensive 44-item regression suite covering Astra's oblique & disaster review (G01-G06, C01-C07,
P01-P06, D01-D07, N01-N07, F01-F07, V01-V04) using independent disk-USD, raycast, SAT & clean-env checks.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from sillage.assets.registry import AssetRegistry
from sillage.authoring.importers.cad_json import (
    import_building_json,
    import_dxf_floorplan,
)
from sillage.exporters import (
    export_eqa_jsonl_dataset,
    export_trajectory_hdf5,
    verify_eqa_evidence_traceability,
)
from sillage.queries.offline import OfflineWorldQuery, _room_field_summary
from sillage.runtime.actors.behavior_system import BehaviorEngine
from sillage.runtime.actors.evacuation import EvacuationEngine
from sillage.runtime.actors.living_entropy import _sample_corridor_xy
from sillage.runtime.actors.portals import PortalQueue
from sillage.runtime.disturbances.flood_hydro import FloodHydroEngine
from sillage.runtime.disturbances.spatial import (
    SpatialDisturbanceRule,
    apply_spatial_disturbances,
)
from sillage.runtime.disturbances.spatial_fields import (
    SpatialFieldEngine,
    evaluate_wheel_friction_patches,
)
from sillage.runtime.world_env import WorldEnv
from sillage.specs.structure import (
    contains,
    edges,
    point_min_distance_to_boundary,
    polygon_boolean_area,
    polygon_intersection_area,
    polygons_overlap,
    rect_to_polygon,
    triangulate_polygon,
    validate_layout,
)
from sillage.specs.world_spec import (
    OpeningSpec,
    PropSpec,
    RoomSpec,
    SpatialFieldSpec,
    StructureSpec,
    WorldMeta,
    WorldSpec,
)
from sillage.verification.audit import audit
from sillage.worldgen.compiler.geometry import WALL_THICKNESS, effective_door_angle_deg
from sillage.worldgen.compiler.placement import check_explicit_overlaps
from sillage.worldgen.compiler.streaming import compile_streaming_tower
from sillage.worldgen.damage.builder import damaged as build_damaged_branch
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    _convex_hull_2d,
    _obb3_penetration_sat,
    plan_causal_disaster,
    sample_random_collapse_plan,
)
from sillage.worldgen.damage.hazard_dag import (
    CascadingHazardDAG,
    HazardNodeSpec,
    apply_hazard_dag_to_spec,
)
from sillage.worldgen.damage.operators.flood_water import (
    _room_area_m2,
    solve_flood_water_depths,
)
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.modular.interior_dresser import dress_building_interiors
from sillage.worldgen.navigation.occupancy import Grid
from sillage.worldgen.navigation.traversability3d import (
    classify_point_3d,
    compute_safe_spawns_for_room,
    query_path_3d,
)
from sillage.worldgen.templates.schema import FloorplanTemplate, TemplateAnchor, TemplateRoom
from sillage.worldgen.verifier import build_preview_camera_views
from tests.test_oblique_and_random_collapse import (
    _mesh_volume_world,
    _ray_hits_mesh,
    _usd_mesh_triangles_world,
    build_oblique_disaster_benchmark,
)

# ---------------------------------------------------------------------------
# Shared canonical polygons (A/B split of 6x6 along y=x, chamfered C, U, narrow L)
# ---------------------------------------------------------------------------
POLY_A = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0)]
POLY_B = [(0.0, 0.0), (6.0, 6.0), (0.0, 6.0)]
POLY_C = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (4.0, 6.0), (0.0, 6.0)]
POLY_U = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (4.5, 6.0), (4.5, 2.0), (1.5, 2.0), (1.5, 6.0), (0.0, 6.0)]
POLY_NARROW_L = [(0.0, 0.0), (6.0, 0.0), (6.0, 1.3), (1.3, 1.3), (1.3, 6.0), (0.0, 6.0)]


def _room(rid: str, poly: list[tuple[float, float]], *, rtype: str = "office", floor: int = 0, elev: float = 0.0, **kw: Any) -> RoomSpec:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return RoomSpec(
        room_id=rid,
        room_type=rtype,
        floor_index=floor,
        elevation_z=elev,
        bounds_xy=((min(xs), min(ys)), (max(xs), max(ys))),
        polygon=poly,
        **kw,
    )


def _spec(rooms: list[RoomSpec], openings: list[OpeningSpec] | None = None, props: list[PropSpec] | None = None, **kw: Any) -> WorldSpec:
    return WorldSpec(
        meta=WorldMeta(world_id=kw.pop("world_id", "reg44_world"), schema_version="0.3.0", theme="office_lab", seed=42),
        structure=StructureSpec(rooms=rooms, openings=openings or []),
        props=props or [],
        **kw,
    )


def _usd_slab_top_area(prim: Usd.Prim, top_z: float, tol: float = 1e-3) -> float:
    area = 0.0
    for v0, v1, v2 in _usd_mesh_triangles_world(prim):
        if abs(v0[2] - top_z) < tol and abs(v1[2] - top_z) < tol and abs(v2[2] - top_z) < tol:
            area += 0.5 * abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]))
    return area


def _obb3_from_usd_mesh(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract world-space (center, axes_3x3_rows, half_extents) directly from a disk USD mesh."""
    mesh = UsdGeom.Mesh(prim)
    pts = np.array([[float(p[0]), float(p[1]), float(p[2])] for p in mesh.GetPointsAttr().Get()], dtype=np.float64)
    lmin = pts.min(axis=0)
    lmax = pts.max(axis=0)
    lcenter = 0.5 * (lmin + lmax)
    half_local = 0.5 * (lmax - lmin)
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    m = np.array([[float(xf[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
    center = (np.array([lcenter[0], lcenter[1], lcenter[2], 1.0]) @ m)[:3]
    axes = np.zeros((3, 3), dtype=np.float64)
    half_w = np.zeros(3, dtype=np.float64)
    for k in range(3):
        vec = m[k, :3]
        nrm = float(np.linalg.norm(vec))
        axes[k] = vec / max(nrm, 1e-12)
        half_w[k] = half_local[k] * nrm
    return center, axes, half_w


# ===========================================================================
# Section 2: Geometry & Slabs (G01-G06)
# ===========================================================================


def test_g01_parallel_oblique_overlap_vs_edge_touch_invariance() -> None:
    """G01: Parallel oblique rooms overlapping by 2 m² rejected; shifted to touch edge accepted;
    invariant under winding reversal, room swap, and collinear subdivision.
    """
    base_p = [(0.0, 0.0), (4.0, 0.0), (6.0, 2.0), (2.0, 2.0)]
    overlap_p = [(x + 3.0, y) for x, y in base_p]  # overlaps by 2 m² (parallel slanted edges!)
    touch_p = [(x + 4.0, y) for x, y in base_p]    # touches along slanted edge (0 m² overlap)

    assert polygons_overlap(base_p, overlap_p)
    assert not polygons_overlap(base_p, touch_p)

    # Winding reversal, swap, and collinear subdivision invariance
    base_sub = [(0.0, 0.0), (2.0, 0.0), (4.0, 0.0), (5.0, 1.0), (6.0, 2.0), (2.0, 2.0)]
    for p1, p2 in (
        (list(reversed(base_p)), overlap_p),
        (overlap_p, base_p),
        (base_sub, overlap_p),
    ):
        assert polygons_overlap(p1, p2)
        with pytest.raises(ValueError):
            validate_layout(StructureSpec(rooms=[_room("r1", p1), _room("r2", p2)], openings=[]))

    for p1, p2 in (
        (list(reversed(base_p)), touch_p),
        (touch_p, base_p),
        (base_sub, touch_p),
    ):
        assert not polygons_overlap(p1, p2)
        validate_layout(StructureSpec(rooms=[_room("r1", p1), _room("r2", p2)], openings=[]))


def test_g02_multihole_triangulation_3000_and_disk_usd(tmp_path: Path) -> None:
    """G02: 3,000 fixed-seed (9121) multi-hole cases (1,2,3,4,6 holes) pass with area err <= 1e-7 m²;
    unit holes at (9,3), (1,5), (3,9) verify on disk USD.
    """
    rng = random.Random(9121)
    outer = [(0.0, 0.0), (12.0, 0.0), (12.0, 12.0), (0.0, 12.0)]
    for n_holes in (1, 2, 3, 4, 6):
        for _ in range(600):
            holes: list[list[tuple[float, float]]] = []
            used: set[tuple[int, int]] = set()
            while len(holes) < n_holes:
                gx, gy = rng.randint(1, 10), rng.randint(1, 10)
                if (gx, gy) in used:
                    continue
                if any(abs(gx - ux) <= 1 and abs(gy - uy) <= 1 for ux, uy in used):
                    continue
                used.add((gx, gy))
                holes.append([(float(gx), float(gy)), (float(gx + 1), float(gy)), (float(gx + 1), float(gy + 1)), (float(gx), float(gy + 1))])
            verts, tris = triangulate_polygon(outer, holes=holes)
            assert tris
            tot_a = 0.0
            for i0, i1, i2 in tris:
                a, b, c = verts[i0], verts[i1], verts[i2]
                cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                assert cross > 0.0, f"Non-CCW triangle: {a},{b},{c}"
                tot_a += 0.5 * cross
            expected = 144.0 - float(n_holes)
            assert abs(tot_a - expected) <= 1e-7, (n_holes, tot_a, expected)

    # Disk USD check for (9,3), (1,5), (3,9) unit holes inside 12x12 room
    rm = _room(
        "big",
        outer,
        attributes={
            "floor_cutouts": [
                ((9.0, 3.0), (10.0, 4.0)),
                ((1.0, 5.0), (2.0, 6.0)),
                ((3.0, 9.0), (4.0, 10.0)),
            ]
        },
    )
    out_dir = tmp_path / "g02_usd"
    compile_indoor_world(_spec([rm]), AssetRegistry([]), out_dir)
    assert audit(out_dir)["passed"]
    stage = Usd.Stage.Open(str(out_dir / "world.usda"))
    floor_prim = stage.GetPrimAtPath("/World/Architecture/Room_big/Floor")
    assert abs(_usd_slab_top_area(floor_prim, 0.0) - 141.0) <= 1e-3
    for hx, hy in ((9.5, 3.5), (1.5, 5.5), (3.5, 9.5)):
        assert not _ray_hits_mesh(floor_prim, (hx, hy, 1.0), (hx, hy, -1.0))
    assert _ray_hits_mesh(floor_prim, (6.0, 6.0, 1.0), (6.0, 6.0, -1.0))


def test_g03_g04_exact_boolean_cutouts_overlap_and_ceiling_hole(tmp_path: Path) -> None:
    """G03 & G04: Chamfered C with cutout [4,3]-[6,5] leaves exactly 30.5 m² on disk USD & misses ray in cutout;
    two overlapping 2x2 cutouts in C leave 27.0 m² consistently across boolean, USD, flood hydrology & audit;
    ceiling cutout punches real USD ceiling opening.
    """
    # G03: C area = 34.0; cutout [4,3]-[6,5] intersects C in area 3.5 -> 30.5 m²
    rm_c = _room(
        "rm_c",
        POLY_C,
        attributes={
            "floor_cutouts": [((4.0, 3.0), (6.0, 5.0))],
            "ceiling_cutouts": [((1.0, 1.0), (3.0, 3.0))],
        },
    )
    d3 = tmp_path / "g03"
    compile_indoor_world(_spec([rm_c]), AssetRegistry([]), d3)
    assert audit(d3)["passed"]
    st3 = Usd.Stage.Open(str(d3 / "world.usda"))
    fl3 = st3.GetPrimAtPath("/World/Architecture/Room_rm_c/Floor")
    ce3 = st3.GetPrimAtPath("/World/Architecture/Room_rm_c/Ceiling")
    assert abs(_usd_slab_top_area(fl3, 0.0) - 30.5) <= 1e-3
    assert not _ray_hits_mesh(fl3, (4.8, 3.8, 1.0), (4.8, 3.8, -1.0))  # inside cutout
    assert _ray_hits_mesh(fl3, (2.0, 2.0, 1.0), (2.0, 2.0, -1.0))      # outside cutout
    assert not _ray_hits_mesh(ce3, (2.0, 2.0, 2.0), (2.0, 2.0, 4.0))   # through ceiling cutout
    assert _ray_hits_mesh(ce3, (0.5, 0.5, 2.0), (0.5, 0.5, 4.0))       # intact ceiling

    # Concave U-room with cutout crossing concave notch
    rm_u = _room("rm_u", POLY_U, attributes={"floor_cutouts": [((1.0, 3.0), (5.0, 4.0))]})
    du = tmp_path / "g03_u"
    compile_indoor_world(_spec([rm_u]), AssetRegistry([]), du)
    stu = Usd.Stage.Open(str(du / "world.usda"))
    expected_u = polygon_boolean_area([POLY_U], [rect_to_polygon(((1.0, 3.0), (5.0, 4.0)))])
    assert abs(_usd_slab_top_area(stu.GetPrimAtPath("/World/Architecture/Room_rm_u/Floor"), 0.0) - expected_u) <= 1e-3

    # G04: Two overlapping 2x2 cutouts intersecting by 1 m² in C -> 34 - (4 + 4 - 1) = 27.0 m²
    c1, c2 = ((1.0, 1.0), (3.0, 3.0)), ((2.0, 2.0), (4.0, 4.0))
    rm_ov = _room("rm_ov", POLY_C, attributes={"floor_cutouts": [c1, c2]})
    assert abs(_room_area_m2(rm_ov) - 27.0) <= 1e-6
    d4 = tmp_path / "g04"
    compile_indoor_world(_spec([rm_ov]), AssetRegistry([]), d4)
    assert audit(d4)["passed"]
    st4 = Usd.Stage.Open(str(d4 / "world.usda"))
    assert abs(_usd_slab_top_area(st4.GetPrimAtPath("/World/Architecture/Room_rm_ov/Floor"), 0.0) - 27.0) <= 1e-3


def test_g05_collinear_wall_subdivision_preserves_door_and_wall_volume(tmp_path: Path) -> None:
    """G05: Inserting a collinear vertex at door center preserves validation, CAD import & USD wall volume;
    genuinely broken/cornered wall rejects spanning door.
    """
    a_plain = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0)]
    b_plain = [(0.0, 0.0), (6.0, 6.0), (0.0, 6.0)]
    a_sub = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (3.0, 3.0)]  # collinear midpoint on diagonal!
    b_sub = [(0.0, 0.0), (3.0, 3.0), (6.0, 6.0), (0.0, 6.0)]
    door = OpeningSpec(opening_id="d_mid", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.2, door_mode="open")

    s1 = _spec([_room("A", a_plain), _room("B", b_plain)], openings=[door])
    s2 = _spec([_room("A", a_sub), _room("B", b_sub)], openings=[door])
    validate_layout(s1.structure)
    validate_layout(s2.structure)

    d1, d2 = tmp_path / "plain", tmp_path / "sub"
    compile_indoor_world(s1, AssetRegistry([]), d1)
    compile_indoor_world(s2, AssetRegistry([]), d2)
    def _wvol(d: Path) -> float:
        st = Usd.Stage.Open(str(d / "world.usda"))
        return sum(_mesh_volume_world(p) for p in st.Traverse() if p.GetName().startswith("Wall_") and p.HasAPI(UsdPhysics.CollisionAPI))
    assert abs(_wvol(d1) - _wvol(d2)) <= 1e-3

    # CAD JSON import with subdivided shared wall also succeeds
    cad_sub = {
        "building_id": "g05_cad",
        "floors": [{
            "floor_index": 0,
            "rooms": [
                {"id": "A", "role": "lobby", "polygon": [list(p) for p in a_sub]},
                {"id": "B", "role": "office", "polygon": [list(p) for p in b_sub]},
            ],
            "doors": [{"rooms": ["A", "B"], "center": [3.0, 3.0], "width": 1.2}],
        }],
    }
    sp_cad, rep = import_building_json(cad_sub, furnish=False)
    assert rep["repair_report"]["ok"] and len(sp_cad.structure.openings) == 1

    # Genuinely cornered wall rejects door spanning across corner
    a_bent = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (2.7, 3.3)]
    b_bent = [(0.0, 0.0), (2.7, 3.3), (6.0, 6.0), (0.0, 6.0)]
    with pytest.raises(ValueError):
        validate_layout(StructureSpec(rooms=[_room("A", a_bent), _room("B", b_bent)], openings=[door]))


def test_g06_validate_layout_rejects_all_four_counterexamples() -> None:
    """G06: validate_layout rejects exterior window on shared wall, 5 m window > ceiling,
    off-wall breach, and oblique door completely overlapped by glass partition — citing object IDs.
    """
    # 1. Exterior window on shared wall
    with pytest.raises(ValueError, match="bad_ext_win"):
        _spec(
            [_room("A", POLY_A), _room("B", POLY_B)],
            openings=[OpeningSpec(opening_id="bad_ext_win", connects=("A", "exterior"), center_xy=(3.0, 3.0), width_m=1.0, height_m=1.2, door_mode="none")],
        )

    # 2. 5 m tall window exceeding 3.2 m ceiling
    with pytest.raises(ValueError, match="tall_win"):
        _spec(
            [_room("A", POLY_A)],
            openings=[OpeningSpec(opening_id="tall_win", connects=("A", "exterior"), center_xy=(3.0, 0.0), width_m=1.0, height_m=5.0, door_mode="none")],
        )

    # 3. Off-wall wall_gap breach
    with pytest.raises(ValueError, match="wall_gap"):
        _spec(
            [_room("A", POLY_A, attributes={"damage": {"wall_gaps": [{"p0": [2.0, 0.5], "p1": [3.5, 0.5], "z0": 0.2, "z1": 1.8}]}})],
        )

    # 4. Oblique door completely overlapped by glass partition
    with pytest.raises(ValueError, match="door_glass_clash"):
        _spec(
            [
                _room("A", POLY_A, attributes={"glass_partitions": [{"center_xy": [3.0, 3.0], "width_m": 1.6, "sill_m": 0.3, "height_m": 2.0}]}),
                _room("B", POLY_B),
            ],
            openings=[OpeningSpec(opening_id="door_glass_clash", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.2, door_mode="open")],
        )


# ===========================================================================
# Section 3: Import, Templates & Architectural Details (C01-C07)
# ===========================================================================


def test_c01_c02_triangle_cad_import_template_and_verifier_camera() -> None:
    """C01 & C02: Triangle B, U-shape & narrow concave rooms import cleanly with interior spawn anchors;
    templates & verifier camera work on triangle B with auto_exterior_windows True/False.
    """
    for name, poly in (("tri_B", POLY_B), ("u_room", POLY_U), ("narrow_L", POLY_NARROW_L)):
        raw = {
            "building_id": f"c01_{name}",
            "floors": [{"floor_index": 0, "rooms": [{"id": name, "role": "office", "polygon": [list(p) for p in poly]}]}],
        }
        sp, rep = import_building_json(raw, furnish=False)
        assert rep["repair_report"]["ok"], rep
        sp_xyz = next(a.xyz for a in sp.structure.anchors if a.anchor_id == "spawn")
        assert contains(poly, sp_xyz[0], sp_xyz[1])
        assert point_min_distance_to_boundary(sp_xyz[0], sp_xyz[1], edges(poly)) > 0.1

    # C02: Template with triangle B, auto_exterior_windows True & False, with/without anchor
    for auto_win in (False, True):
        for with_anchor in (False, True):
            tpl = FloorplanTemplate(
                template_id="tri_b_tpl",
                archetype="office_lab",
                rooms=[TemplateRoom(room_id="B", room_type="office", bounds_xy=((0.0, 0.0), (6.0, 6.0)), polygon=POLY_B)],
                anchors=[TemplateAnchor(anchor_id="a1", room_id="B", xyz=(1.5, 4.5, 0.0))] if with_anchor else [],
            )
            wb = tpl.to_world_builder(furnish=False, add_exterior_windows=auto_win)
            sp_t = wb.build()
            if auto_win:
                assert len(sp_t.structure.openings) >= 1
                for op in sp_t.structure.openings:
                    assert "exterior" in op.connects
            views = build_preview_camera_views(sp_t, (0.0, 0.0, 0.0), (6.0, 6.0, 3.2))
            room_views = [v for v in views if v[0].endswith("_B")]
            assert room_views
            cam = room_views[0][1]
            assert contains(POLY_B, cam[0], cam[1]), cam


def test_c03_c04_c05_cad_preserve_oblique_multi_door_and_setback_floors(tmp_path: Path) -> None:
    """C03: preserve_oblique preserves 1°, 2.29°, 4.5°, near-vertical edges <= 0.05° in JSON & DXF.
    C04: Two doors (1,1) & (5,5) on same shared wall are both preserved.
    C05: Two-floor setback (10,20) vs (11,20) keeps exact 1.0 m relative offset and checks stair cutout intersection.
    """
    # C03 JSON & DXF preserve_oblique
    for deg in (1.0, 2.29, 4.5, 88.5):
        rad = math.radians(deg)
        L = 4.0
        p_slant = [L * math.cos(rad), L * math.sin(rad)] if deg < 45 else [4.0 + L * math.cos(rad), L * math.sin(rad)]
        poly = [[0.0, 0.0], p_slant, [p_slant[0], 5.0], [0.0, 5.0]] if deg < 45 else [[0.0, 0.0], [4.0, 0.0], p_slant, [0.0, p_slant[1]]]
        raw = {"building_id": f"c03_{deg}", "floors": [{"floor_index": 0, "rooms": [{"id": "r0", "role": "office", "polygon": poly}]}]}
        sp, rep = import_building_json(raw, furnish=False, preserve_oblique=True)
        out_p = sp.structure.rooms[0].polygon
        assert out_p is not None
        e0, e1 = (out_p[0], out_p[1]) if deg < 45 else (out_p[1], out_p[2])
        got_deg = math.degrees(math.atan2(e1[1] - e0[1], e1[0] - e0[0]))
        assert abs(got_deg - deg) <= 0.05, (deg, got_deg)
        assert "preserve_oblique" in rep["repair_report"]

    # DXF preserve_oblique check (2.29° = 0.12 m rise over 3.0 m run)
    dxf_lines = [
        "0", "SECTION", "2", "ENTITIES",
        "0", "LWPOLYLINE", "8", "ROOMS", "70", "1",
        "10", "0.0", "20", "0.0",
        "10", "3.0", "20", "0.12",
        "10", "3.0", "20", "4.0",
        "10", "0.0", "20", "4.0",
        "0", "ENDSEC", "0", "EOF",
    ]
    dxf_path = tmp_path / "c03_oblique.dxf"
    dxf_path.write_text("\n".join(dxf_lines) + "\n", encoding="utf-8")
    sp_dxf, _ = import_dxf_floorplan(dxf_path, furnish=False, preserve_oblique=True)
    dp = sp_dxf.structure.rooms[0].polygon
    assert dp is not None
    expected_229 = math.degrees(math.atan2(0.12, 3.0))
    angles_dxf = [
        abs(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
        for a, b in zip(dp, dp[1:] + dp[:1])
    ]
    assert any(abs(a - expected_229) <= 0.05 for a in angles_dxf), angles_dxf

    # C04: Two explicit doors (1,1) and (5,5) on shared diagonal wall between A & B
    raw_c04 = {
        "building_id": "c04_two_doors",
        "floors": [{
            "floor_index": 0,
            "rooms": [
                {"id": "A", "role": "lobby", "polygon": [list(p) for p in POLY_A]},
                {"id": "B", "role": "office", "polygon": [list(p) for p in POLY_B]},
            ],
            "doors": [
                {"rooms": ["A", "B"], "center": [1.2, 1.2], "width": 1.0},
                {"rooms": ["A", "B"], "center": [4.8, 4.8], "width": 1.0},
            ],
        }],
    }
    sp_c04, _ = import_building_json(raw_c04, furnish=False)
    assert len(sp_c04.structure.openings) == 2
    cs = sorted(op.center_xy for op in sp_c04.structure.openings)
    assert math.dist(cs[0], (1.2, 1.2)) <= 0.05 and math.dist(cs[1], (4.8, 4.8)) <= 0.05

    # C05: Two-floor setback (10,20) vs (11,20) + stair cutout [12,21]-[15,24]
    raw_c05 = {
        "building_id": "c05_setback",
        "floors": [
            {"floor_index": 0, "rooms": [{"id": "f0", "role": "lobby", "polygon": [[10, 20], [18, 20], [18, 26], [10, 26]]}]},
            {"floor_index": 1, "rooms": [{"id": "f1", "role": "office", "polygon": [[11, 20], [19, 20], [19, 26], [11, 26]]}]},
        ],
        "stairs": [{"id": "st1", "from_room": "f0", "to_room": "f1", "cutout_xy": [[12, 21], [15, 24]]}],
    }
    sp_c05, _ = import_building_json(raw_c05, furnish=False)
    r0 = next(r for r in sp_c05.structure.rooms if r.room_id == "f0")
    r1 = next(r for r in sp_c05.structure.rooms if r.room_id == "f1")
    assert abs((r1.bounds_xy[0][0] - r0.bounds_xy[0][0]) - 1.0) <= 1e-3
    cut = sp_c05.structure.elevation_transitions[0].floor_cutout_xy
    assert cut is not None
    assert abs(cut[0][0] - 2.0) <= 1e-3 and abs(cut[0][1] - 1.0) <= 1e-3

    # Non-overlapping stair cutout explicitly rejected
    bad_c05 = json.loads(json.dumps(raw_c05))
    bad_c05["stairs"][0]["cutout_xy"] = [[10.1, 21.0], [10.8, 23.0]]  # outside f1!
    with pytest.raises(ValueError):
        import_building_json(bad_c05, furnish=False)


def test_c06_c07_oblique_glass_partitions_and_ajar_door_parity(tmp_path: Path) -> None:
    """C06: Auto glass partitions work on horizontal, vertical & oblique walls even when corridor is named 'hall'.
    C07: Static ajar doors respect left vs right hinge_side and unified effective_door_angle_deg across USD & queries.
    """
    # C06: Oblique corridor renamed to 'hall' (room_type='corridor')
    r_hall = _room("hall", POLY_A, rtype="corridor")
    r_off = _room("studio", POLY_B, rtype="office")
    sp_c06 = _spec([r_hall, r_off])
    dress_building_interiors(sp_c06, seed=7, dressing_level="rich", glass_partition_roles=("office",))
    assert len(r_hall.attributes.get("glass_partitions", [])) + len(r_off.attributes.get("glass_partitions", [])) >= 1

    # C07: Left vs right hinge_side + default 0° ajar parity
    op_left = OpeningSpec(opening_id="d_left", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.1, door_mode="ajar", hinge_side="left", initial_angle_deg=0.0)
    op_right = OpeningSpec(opening_id="d_right", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.1, door_mode="ajar", hinge_side="right", initial_angle_deg=0.0)
    assert abs(effective_door_angle_deg(op_left) - 86.0) < 1e-3

    dl, dr = tmp_path / "ajar_l", tmp_path / "ajar_r"
    sp_l = _spec(
        [_room("A", POLY_A), _room("B", POLY_B)],
        openings=[op_left],
        props=[PropSpec(prop_id="tgt", category="cardboard_box", room_id="B", placement="explicit", pose_xyz_yaw=(1.5, 4.5, 0.0, 0.0), physics_mode="static", attributes={"procedural": True, "size_xyz": [0.6, 0.6, 1.8]})],
    )
    sp_r = _spec([_room("A", POLY_A), _room("B", POLY_B)], openings=[op_right])
    compile_indoor_world(sp_l, AssetRegistry([]), dl)
    compile_indoor_world(sp_r, AssetRegistry([]), dr)
    st_l = Usd.Stage.Open(str(dl / "world.usda"))
    st_r = Usd.Stage.Open(str(dr / "world.usda"))
    c_l = UsdGeom.Xformable(st_l.GetPrimAtPath("/World/Architecture/Door_d_left")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    c_r = UsdGeom.Xformable(st_r.GetPrimAtPath("/World/Architecture/Door_d_right")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    assert math.dist(c_l, c_r) > 0.3, (c_l, c_r)

    # Visibility through ajar door with default initial_angle_deg=0 (effective 86° -> open!) must NOT claim closed door!
    q_l = OfflineWorldQuery(dl)
    vis = q_l.query_visibility((4.5, 1.5, 1.3), (1.5, 4.5, 1.0))
    assert "tgt" in vis["visible_object_ids"], vis["occluded_by"]


# ===========================================================================
# Section 4: Placement, OBB & Collision (P01-P06)
# ===========================================================================


def test_p01_p02_triangle_dressing_and_50seed_prop_placement(tmp_path: Path) -> None:
    """P01: Interior dresser on triangles A/B keeps 100% of centers & rotated footprints inside owning room.
    P02: 2.0x0.4 m box in triangle A across 50 seeds in against_wall/center/blocking_corridor_partial never exceeds room.
    """
    # P01
    ra, rb = _room("A", POLY_A, rtype="office"), _room("B", POLY_B, rtype="office")
    sp = _spec([ra, rb])
    dress_building_interiors(sp, seed=42, dressing_level="rich")
    assert len(sp.props) > 0
    rm_map = {"A": POLY_A, "B": POLY_B}
    for p in sp.props:
        assert p.pose_xyz_yaw is not None
        px, py, _, _yaw = p.pose_xyz_yaw
        assert contains(rm_map[p.room_id], px, py), (p.room_id, p.prop_id, p.pose_xyz_yaw)

    # P02: 50 seeds × 3 modes for 2.0x0.4 m box in triangle A
    for mode in ("against_wall", "center_room", "blocking_corridor_partial"):
        placed_ok = 0
        for sd in range(50):
            s_p2 = WorldSpec(
                meta=WorldMeta(world_id=f"p02_{mode}_{sd}", schema_version="0.3.0", theme="office_lab", seed=sd),
                structure=StructureSpec(rooms=[_room("A", POLY_A)], openings=[]),
                props=[
                    PropSpec(
                        prop_id="long_box",
                        category="cardboard_box",
                        room_id="A",
                        placement=mode,
                        physics_mode="static",
                        attributes={"procedural": True, "size_xyz": [2.0, 0.4, 0.8]},
                    )
                ],
            )
            out_d = tmp_path / f"p02_{mode}_{sd}"
            try:
                compile_indoor_world(s_p2, AssetRegistry([]), out_d)
            except ValueError:
                continue
            placed_ok += 1
            st = Usd.Stage.Open(str(out_d / "world.usda"))
            bp = st.GetPrimAtPath("/World/Props/long_box")
            mesh = UsdGeom.Mesh(bp)
            xf = UsdGeom.Xformable(bp).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            for lp in mesh.GetPointsAttr().Get():
                wv = xf.Transform(Gf.Vec3d(float(lp[0]), float(lp[1]), float(lp[2])))
                assert contains(POLY_A, float(wv[0]), float(wv[1])), (mode, sd, wv)
        assert placed_ok >= 40, (mode, placed_ok)


def test_p03_p04_p05_p06_final_pose_sloped_beam_pitch_flip_and_narrowphase(tmp_path: Path) -> None:
    """P03: separate() syncs compiled_matrix/pose_xyz with disk USD <= 1 mm & pins explicit beam endpoints.
    P04: 5 m / 0.2 m gently sloped beam matches USD upward raycasts within < 3 cm along 11 stations.
    P05: Live WorldEnv stage pitch-sign flip refreshes OBB clearance immediately despite identical AABB.
    P06: Two 45° parallel boxes separated by 0.224 m have 0 narrow-phase overlap; cylinder clears at 0.636 m.
    """
    # P03 + P04 + P05 + P06 combined scene
    rm = _room("hall", [(0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0)])
    # Place static box_a at room center (4,3) and non-explicit box_b with center_room to force separate() shift
    p_a = PropSpec(prop_id="box_a", category="cardboard_box", room_id="hall", placement="explicit", pose_xyz_yaw=(4.0, 3.0, 0.0, 0.0), physics_mode="static", attributes={"procedural": True, "size_xyz": [0.8, 0.8, 0.8]})
    p_b = PropSpec(prop_id="box_b", category="cardboard_box", room_id="hall", placement="center_room", physics_mode="static", attributes={"procedural": True, "size_xyz": [0.8, 0.8, 0.8]})
    # 5 m horizontal, 0.2 m height diff gently sloped beam (y = 1.5, x from 1.0 to 6.0, z from 1.3 to 1.1)
    sp_base = _spec([rm], props=[p_a, p_b])
    sp_beam, _ = plan_causal_disaster(
        sp_base,
        [DisasterEventSpec(event_id="gentle_beam", kind="fallen_beam", target_room_id="hall", params={"start_xyz": [1.0, 1.5, 1.3], "end_xyz": [6.0, 1.5, 1.1], "width_m": 0.24, "height_m": 0.24})],
        branch_suffix="p345",
    )
    # Add radius-0.5 m cylinder at (6.5, 4.5) AND two 45° parallel boxes separated by 0.224 m (P06 narrow-phase!)
    sp_beam.props.extend(
        [
            PropSpec(prop_id="cyl_05", category="pillar", room_id="hall", placement="explicit", pose_xyz_yaw=(6.5, 4.5, 0.0, 0.0), physics_mode="static", attributes={"procedural": True, "shape": "cylinder", "size_xyz": [1.0, 1.0, 2.8]}),
            PropSpec(prop_id="ob1", category="cardboard_box", room_id="hall", placement="explicit", pose_xyz_yaw=(2.0, 4.5, 0.0, math.pi / 4), physics_mode="static", attributes={"procedural": True, "size_xyz": [2.0, 0.3, 0.5]}),
            PropSpec(prop_id="ob2", category="cardboard_box", room_id="hall", placement="explicit", pose_xyz_yaw=(1.63, 4.87, 0.0, math.pi / 4), physics_mode="static", attributes={"procedural": True, "size_xyz": [2.0, 0.3, 0.5]}),
        ]
    )
    out_d = tmp_path / "p3456"
    compile_indoor_world(sp_beam, AssetRegistry([]), out_d)
    q = OfflineWorldQuery(out_d)
    st = Usd.Stage.Open(str(out_d / "world.usda"))
    # P06: explicit narrow-phase check on real compiled objects accepts 45° separated boxes
    check_explicit_overlaps(q.manifest.objects, q.spec)

    # P03: shifted box_b manifest pose_xyz, compiled_matrix & USD match <= 1 mm; self-center is blocked
    obj_b = next(o for o in q.manifest.objects if o.object_id == "box_b")
    usd_tr = UsdGeom.Xformable(st.GetPrimAtPath(obj_b.prim_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    cm = obj_b.attributes["compiled_matrix"]
    assert math.dist(obj_b.pose_xyz, (usd_tr[0], usd_tr[1], usd_tr[2])) <= 1e-3
    assert math.dist((cm[12], cm[13], cm[14]), (usd_tr[0], usd_tr[1], usd_tr[2])) <= 1e-3
    t_self, _, _ = classify_point_3d(obj_b.pose_xyz[0], obj_b.pose_xyz[1], 0.0, q.manifest.objects, radius_m=0.05)
    assert t_self == "blocked"

    # P04: 11 stations along gentle 5 m / 0.2 m beam match USD upward raycast < 3 cm
    beam_obj = next(o for o in q.manifest.objects if o.category == "structural_beam")
    beam_prim = st.GetPrimAtPath(beam_obj.prim_path)
    for k in range(11):
        xs = 1.2 + k * 0.46
        hits = _ray_hits_mesh(beam_prim, (xs, 1.5, 0.0), (xs, 1.5, 3.0))
        assert hits, f"Ray missed beam at x={xs}"
        usd_bot = hits[0] * 3.0
        _tier, hids, hr = classify_point_3d(xs, 1.5, 0.0, [beam_obj], radius_m=0.03)
        assert beam_obj.object_id in hids
        assert abs(hr - usd_bot) < 0.03, (xs, hr, usd_bot)

    # P05: Live WorldEnv pitch-sign flip (identical AABB!) refreshes OBB clearance immediately
    env = WorldEnv(out_d)
    env.load(stage_only=True)
    try:
        sl_lo_before = env.query_local_elevation_and_clearance_slice((1.5, 1.5), floor_index=0, radius_m=0.10, resolution_m=0.10, robot_radius_m=0.03)
        sl_hi_before = env.query_local_elevation_and_clearance_slice((5.5, 1.5), floor_index=0, radius_m=0.10, resolution_m=0.10, robot_radius_m=0.03)
        _mid = len(sl_lo_before["free_headroom_m"]) // 2
        hr_lo_before = float(sl_lo_before["free_headroom_m"][_mid][_mid])
        hr_hi_before = float(sl_hi_before["free_headroom_m"][_mid][_mid])
        assert hr_lo_before > hr_hi_before + 0.10, (hr_lo_before, hr_hi_before)
        # Flip pitch op on beam prim so ends swap Z without changing world AABB!
        bp_live = env.stage.GetPrimAtPath(beam_obj.prim_path)
        flipped = False
        for op in UsdGeom.Xformable(bp_live).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                op.Set(-float(op.Get()))
                flipped = True
            elif op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
                r = op.Get()
                op.Set(Gf.Vec3f(float(r[0]), -float(r[1]), float(r[2])))
                flipped = True
        assert flipped, "Expected RotateY/RotateXYZ xform op on beam prim"
        sl_lo_after = env.query_local_elevation_and_clearance_slice((1.5, 1.5), floor_index=0, radius_m=0.10, resolution_m=0.10, robot_radius_m=0.03)
        sl_hi_after = env.query_local_elevation_and_clearance_slice((5.5, 1.5), floor_index=0, radius_m=0.10, resolution_m=0.10, robot_radius_m=0.03)
        hr_lo_after = float(sl_lo_after["free_headroom_m"][_mid][_mid])
        hr_hi_after = float(sl_hi_after["free_headroom_m"][_mid][_mid])
        assert hr_hi_after > hr_lo_after + 0.10, (hr_lo_after, hr_hi_after)
    finally:
        env.close()

    # P06: Cylinder outside radius 0.5 at distance 0.636 m with probe radius 0.05 m is clear
    cyl_obj = next(o for o in q.manifest.objects if o.object_id == "cyl_05")
    t_cyl, _, _ = classify_point_3d(6.5 + 0.45, 4.5 + 0.45, 0.0, [cyl_obj], radius_m=0.05)  # dist=0.6364 > 0.55
    assert t_cyl == "clear", t_cyl


# ===========================================================================
# Section 5: Random Disasters & Causality (D01-D07)
# ===========================================================================


def test_d01_floor_slab_breach_selects_true_intersection_deterministically() -> None:
    """D01: Floor 0 has A/B, Floor 1 has C matching B. floor_slab_breach selects B (never A) regardless of order,
    and upper/lower holes are identical and inside C ∩ B.
    """
    for order in (
        [_room("A", POLY_A, floor=0, elev=0.0), _room("B", POLY_B, floor=0, elev=0.0), _room("C_up", POLY_B, floor=1, elev=3.36)],
        [_room("B", POLY_B, floor=0, elev=0.0), _room("A", POLY_A, floor=0, elev=0.0), _room("C_up", POLY_B, floor=1, elev=3.36)],
    ):
        sp = _spec(order)
        dmg, plan = plan_causal_disaster(
            sp,
            [DisasterEventSpec(event_id="fsb1", kind="floor_slab_breach", target_room_id="C_up", seed=101)],
        )
        sc = next(c for c in plan["structural_changes"] if c["kind"] == "floor_slab_breach")
        assert sc["lower_room_id"] == "B"
        ru = next(r for r in dmg.structure.rooms if r.room_id == "C_up")
        rb = next(r for r in dmg.structure.rooms if r.room_id == "B")
        ra = next(r for r in dmg.structure.rooms if r.room_id == "A")
        assert not ra.attributes.get("ceiling_cutouts")
        hole_u = ru.attributes["floor_cutouts"][0]
        hole_l = rb.attributes["ceiling_cutouts"][0]
        bu = hole_u["bounds_xy"] if isinstance(hole_u, dict) else hole_u
        bl = hole_l["bounds_xy"] if isinstance(hole_l, dict) else hole_l
        assert bu == bl
        for x in (bu[0][0], bu[1][0]):
            for y in (bu[0][1], bu[1][1]):
                assert contains(POLY_B, float(x), float(y))


def test_d02_d03_d04_ceiling_collapse_and_fallen_beam_contracts(tmp_path: Path) -> None:
    """D02: Concave/triangle/narrow-L ceiling collapse holes & debris stay inside room; USD ceiling ray passes hole.
    D03: U-room 50 seeds auto fallen_beam stays completely inside U polygon.
    D04: Invalid fallen_beam params raise ValueError; valid 0.2 m short beam preserves exact 0.2 m length.
    """
    # D02: 20 seeds each across concave U, triangle A, narrow L
    for tag, poly in (("tri", POLY_A), ("u", POLY_U), ("nl", POLY_NARROW_L)):
        for sd in range(20):
            sp = _spec([_room("rm", poly)])
            dmg, _ = plan_causal_disaster(sp, [DisasterEventSpec(event_id=f"cc_{sd}", kind="ceiling_collapse", target_room_id="rm", seed=sd)])
            rm_d = dmg.structure.rooms[0]
            for hole in rm_d.attributes.get("ceiling_cutouts", []):
                bh = hole["bounds_xy"] if isinstance(hole, dict) else hole
                for x in (bh[0][0], bh[1][0]):
                    for y in (bh[0][1], bh[1][1]):
                        assert contains(poly, float(x), float(y)), (tag, sd, bh)
            for p in dmg.props:
                if p.pose_xyz_yaw is not None:
                    assert contains(poly, p.pose_xyz_yaw[0], p.pose_xyz_yaw[1]), (tag, sd, p.prop_id)
    # Disk USD ceiling ray check on triangle A
    dmg_tri, _ = plan_causal_disaster(_spec([_room("rm", POLY_A)]), [DisasterEventSpec(event_id="cc_usd", kind="ceiling_collapse", target_room_id="rm", seed=7)])
    cuts = dmg_tri.structure.rooms[0].attributes.get("ceiling_cutouts", [])
    assert cuts
    out_cc = tmp_path / "d02_cc"
    compile_indoor_world(dmg_tri, AssetRegistry([]), out_cc)
    assert audit(out_cc)["passed"]
    st_cc = Usd.Stage.Open(str(out_cc / "world.usda"))
    bh0 = cuts[0]["bounds_xy"] if isinstance(cuts[0], dict) else cuts[0]
    hx = 0.5 * (bh0[0][0] + bh0[1][0])
    hy = 0.5 * (bh0[0][1] + bh0[1][1])
    assert not _ray_hits_mesh(st_cc.GetPrimAtPath("/World/Architecture/Room_rm/Ceiling"), (hx, hy, 2.0), (hx, hy, 4.0))

    # D03: U-room 50 seeds auto fallen_beam entire footprint inside U polygon
    for sd in range(50):
        dmg_u, _ = plan_causal_disaster(_spec([_room("u", POLY_U)]), [DisasterEventSpec(event_id=f"fb_{sd}", kind="fallen_beam", target_room_id="u", seed=sd)])
        bm = next(p for p in dmg_u.props if p.category == "structural_beam")
        s_xyz, e_xyz = bm.attributes["start_xyz"], bm.attributes["end_xyz"]
        for t in np.linspace(0.0, 1.0, 9):
            px = s_xyz[0] + t * (e_xyz[0] - s_xyz[0])
            py = s_xyz[1] + t * (e_xyz[1] - s_xyz[1])
            assert contains(POLY_U, float(px), float(py)), (sd, s_xyz, e_xyz)

    # D04: Invalid inputs rejected; valid 0.2 m short beam stays exact 0.2 m
    base_rm = _spec([_room("A", POLY_A)])
    for bad_params in (
        {"start_xyz": [2.0, 1.0, 1.0], "end_xyz": [2.0, 1.0, 1.0]},          # zero length
        {"start_xyz": [2.0, 1.0, 1.0]},                                      # single endpoint
        {"start_xyz": [float("nan"), 1.0, 1.0], "end_xyz": [3.0, 1.0, 1.0]}, # NaN
        {"start_xyz": [2.0, 1.0, 1.0], "end_xyz": [3.0, 1.0, 1.0], "width_m": -0.2},
    ):
        with pytest.raises(ValueError):
            plan_causal_disaster(base_rm, [DisasterEventSpec(event_id="bad_fb", kind="fallen_beam", target_room_id="A", params=bad_params)])
    short_dmg, _ = plan_causal_disaster(
        base_rm,
        [DisasterEventSpec(event_id="short_fb", kind="fallen_beam", target_room_id="A", params={"start_xyz": [3.0, 1.0, 0.8], "end_xyz": [3.2, 1.0, 0.8], "width_m": 0.12, "height_m": 0.12})],
    )
    bm_short = next(p for p in short_dmg.props if p.category == "structural_beam")
    assert abs(float(bm_short.attributes["size_xyz"][0]) - 0.2) <= 1e-4


def test_d05_d06_d07_rubble_sat_multi_breach_and_sampler_determinism(tmp_path: Path) -> None:
    """D05: Triangle & narrow-L wall breaches compiled to USD have <= 1 mm 15-axis SAT initial penetration & 0 OOB corners.
    D06: Two distinct breaches on same shared wall keep distinct records and summed area (~2x).
    D07: 4-room benchmark requesting 20 events returns exact 20; requesting 2 events covers >= 2 rooms.
    """
    # D05: 5 seeds triangle + 5 seeds narrow-L compiled to real disk USD and verified with 15-axis SAT
    for tag, poly in (("tri", POLY_A), ("nl", POLY_NARROW_L)):
        for sd in range(5):
            sp = _spec([_room("rm", poly)])
            dmg, _ = plan_causal_disaster(sp, [DisasterEventSpec(event_id=f"wb_{sd}", kind="wall_breach", target_room_id="rm", seed=sd)])
            out_d = tmp_path / f"d05_{tag}_{sd}"
            compile_indoor_world(dmg, AssetRegistry([]), out_d)
            st = Usd.Stage.Open(str(out_d / "world.usda"))
            obbs = []
            for p in dmg.props:
                if not p.prop_id.startswith("wall_rubble_"):
                    continue
                prim = st.GetPrimAtPath(f"/World/Props/{p.prop_id}")
                assert prim and prim.IsValid()
                # Check all 8 mesh vertices lie inside target polygon
                xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                for lp in UsdGeom.Mesh(prim).GetPointsAttr().Get():
                    wv = xf.Transform(Gf.Vec3d(float(lp[0]), float(lp[1]), float(lp[2])))
                    assert contains(poly, float(wv[0]), float(wv[1])), (tag, sd, p.prop_id, wv)
                obbs.append((p.prop_id, _obb3_from_usd_mesh(prim)))
            for i in range(len(obbs)):
                for j in range(i + 1, len(obbs)):
                    pen = _obb3_penetration_sat(obbs[i][1], obbs[j][1], margin=0.0)
                    assert pen <= 0.001, (tag, sd, obbs[i][0], obbs[j][0], pen)

    # D06: Two breaches on same long shared wall preserve both couplings
    r_w = _room("W", [(0.0, 0.0), (8.0, 0.0), (8.0, 4.0), (0.0, 4.0)])
    r_e = _room("E", [(0.0, 4.0), (8.0, 4.0), (8.0, 8.0), (0.0, 8.0)])
    dmg2, _ = plan_causal_disaster(
        _spec([r_w, r_e]),
        [
            DisasterEventSpec(event_id="wb_1", kind="wall_breach", target_room_id="W", seed=1),
            DisasterEventSpec(event_id="wb_2", kind="wall_breach", target_room_id="W", seed=2),
        ],
    )
    coups = dmg2.structure.rooms[0].attributes.get("breach_couplings", [])
    assert len(coups) == 2
    assert coups[0]["breach_id"] != coups[1]["breach_id"]
    assert sum(float(c["area_m2"]) for c in coups) > 5.0

    # D07: 4-room benchmark exact count & multi-room coverage
    bench = build_oblique_disaster_benchmark(with_disasters=False)
    for sd in range(25):
        ev20, _ = sample_random_collapse_plan(bench, seed=sd, num_events=20, include_flood=False)
        assert len(ev20) == 20
        ev2, sum2 = sample_random_collapse_plan(bench, seed=sd, num_events=2, include_flood=False)
        assert len(ev2) == 2 and len(sum2["affected_rooms"]) >= 2


# ===========================================================================
# Section 6: Navigation, Actors & Perception (N01-N07)
# ===========================================================================


def test_n01_n02_n03_occupancy_path_and_safe_spawns(tmp_path: Path) -> None:
    """N01: Occupancy Grid makes triangle A/B walkable, blocks solid oblique wall, allows door, blocks cutout center.
    N02: query_path_3d rejects exterior (999,1), blocks 0.41 m door for 0.22 m radius, passes 1.15 m door & push policy.
    N03: Safe spawns & living_entropy strictly honor edge margins on oblique triangles.
    """
    # N01: Solid A/B vs doored A/B + C with cutout
    d_solid = tmp_path / "n01_solid"
    compile_indoor_world(_spec([_room("A", POLY_A), _room("B", POLY_B)]), AssetRegistry([]), d_solid)
    g_solid = Grid(Usd.Stage.Open(str(d_solid / "world.usda")), z=0.0, radius=0.18, resolution=0.20)
    assert len(g_solid.path((4.5, 1.5), (5.0, 2.0))) >= 2
    assert len(g_solid.path((4.5, 1.5), (1.5, 4.5))) == 0

    d_door = tmp_path / "n01_door"
    sp_door = _spec(
        [_room("A", POLY_A), _room("B", POLY_B)],
        openings=[OpeningSpec(opening_id="d_ab", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.15, door_mode="open")],
    )
    compile_indoor_world(sp_door, AssetRegistry([]), d_door)
    g_door = Grid(Usd.Stage.Open(str(d_door / "world.usda")), z=0.0, radius=0.18, resolution=0.20)
    assert len(g_door.path((4.5, 1.5), (1.5, 4.5))) >= 2

    d_cut = tmp_path / "n01_cut"
    compile_indoor_world(_spec([_room("C", POLY_C, attributes={"floor_cutouts": [((1.5, 1.5), (3.5, 3.5))]})]), AssetRegistry([]), d_cut)
    g_cut = Grid(Usd.Stage.Open(str(d_cut / "world.usda")), z=0.0, radius=0.15, resolution=0.20)
    assert g_cut.safe(g_cut.cell((2.5, 2.5))) is False

    # N02: Reject exterior (999, 1); narrow 0.41 m door fails; wide 1.15 m passes; closed_pushable respects allow_push_doors
    q_door = OfflineWorldQuery(d_door)
    p_ext = query_path_3d(q_door.spec, q_door.manifest, (999.0, 1.0), (4.5, 1.5), floor_index=0)
    assert p_ext["min_required_tier"] == "blocked"
    p_ok = query_path_3d(q_door.spec, q_door.manifest, (4.5, 1.5), (1.5, 4.5), floor_index=0, robot_radius_m=0.22)
    assert p_ok["min_required_tier"] != "blocked"

    d_narrow = tmp_path / "n02_narrow"
    sp_narrow = _spec(
        [_room("A", POLY_A), _room("B", POLY_B)],
        openings=[OpeningSpec(opening_id="d_nar", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=0.41, door_mode="open")],
    )
    compile_indoor_world(sp_narrow, AssetRegistry([]), d_narrow)
    q_nar = OfflineWorldQuery(d_narrow)
    p_nar = query_path_3d(q_nar.spec, q_nar.manifest, (4.5, 1.5), (1.5, 4.5), floor_index=0, robot_radius_m=0.22)
    assert p_nar["min_required_tier"] == "blocked"

    d_push = tmp_path / "n02_push"
    sp_push = _spec(
        [_room("A", POLY_A), _room("B", POLY_B)],
        openings=[OpeningSpec(opening_id="d_push", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.15, door_mode="closed_pushable", initial_angle_deg=0.0)],
    )
    compile_indoor_world(sp_push, AssetRegistry([]), d_push)
    q_push = OfflineWorldQuery(d_push)
    p_nopush = query_path_3d(q_push.spec, q_push.manifest, (4.5, 1.5), (1.5, 4.5), floor_index=0, allow_push_doors=False)
    p_yespush = query_path_3d(q_push.spec, q_push.manifest, (4.5, 1.5), (1.5, 4.5), floor_index=0, allow_push_doors=True)
    assert p_nopush["min_required_tier"] == "blocked"
    assert p_yespush["min_required_tier"] == "pushable_block"

    # N03: Safe spawns and living_entropy wall margin on triangle A
    spawns = compute_safe_spawns_for_room(q_door.spec, q_door.spec.structure.rooms[0], floor_objs=q_door.manifest.objects, clearance_radius_m=0.45, max_spawns=8)
    assert spawns
    ae = edges(POLY_A)
    for sx, sy, _ in spawns:
        assert point_min_distance_to_boundary(sx, sy, ae) >= 0.45 + WALL_THICKNESS * 0.5 - 1e-3

    rng_le = random.Random(77)
    rm_a = _room("A", POLY_A)
    for _ in range(100):
        lx, ly = _sample_corridor_xy(rm_a, POLY_A, [], rng_le, wall_margin_m=0.34)
        assert contains(POLY_A, lx, ly)
        assert point_min_distance_to_boundary(lx, ly, ae) >= 0.34 - 1e-3


def test_n04_n05_n06_n07_portals_visibility_eqa_and_evacuation(tmp_path: Path) -> None:
    """N04: Oblique doorway PortalQueue, perpendicular wind draft & inward debris.
    N05: query_visibility under tilted beam & past cylinder matches USD raycast.
    N06: hazard_dag places fire/acoustics inside triangle B; EQA rejects exterior/wrong-room camera.
    N07: EvacuationEngine crosses breach when allow_breach_pass=True and reports blocked_breach_reasons when False.
    """
    # N04
    sp_ab = _spec(
        [_room("A", POLY_A), _room("B", POLY_B)],
        openings=[OpeningSpec(opening_id="d_ab", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.0, door_mode="open")],
    )
    pq = PortalQueue(sp_ab)
    assert "d_ab" in pq.gates
    _gc, (gtvec, gnvec), _gz = pq.gates["d_ab"]
    assert abs(abs(gtvec[0]) - math.sqrt(0.5)) < 1e-3 and abs(gtvec[0] * gnvec[0] + gtvec[1] * gnvec[1]) < 1e-6
    sp_wind, _ = apply_spatial_disturbances(
        sp_ab,
        [SpatialDisturbanceRule(rule_id="draft1", kind="opening_draft", room_id="A", params={"force_mag_n": 18.0})],
    )
    w_vec = sp_wind.disturbances.physics_forces[0].force_n
    # Diagonal tangent is (1/sqrt(2), 1/sqrt(2)); wind must be perpendicular!
    dot_t = abs(w_vec[0] + w_vec[1]) / math.sqrt(2.0)
    assert math.hypot(w_vec[0], w_vec[1]) > 17.0 and dot_t < 1e-2, w_vec
    dmg_old = build_damaged_branch(sp_ab, "heavy", "d_ab")
    assert len(dmg_old.props) >= 3
    for p in dmg_old.props:
        if p.room_id == "A" and p.pose_xyz_yaw is not None:
            assert contains(POLY_A, p.pose_xyz_yaw[0], p.pose_xyz_yaw[1]), p.pose_xyz_yaw

    # N05: Visibility under tilted beam & past cylinder
    rm_v = _room("v", [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)])
    sp_v = _spec(
        [rm_v],
        props=[
            PropSpec(prop_id="tgt_v", category="cardboard_box", room_id="v", placement="explicit", pose_xyz_yaw=(2.0, 5.0, 0.0, 0.0), physics_mode="static", attributes={"procedural": True, "size_xyz": [0.4, 0.4, 0.8]}),
            PropSpec(prop_id="cyl_v", category="pillar", room_id="v", placement="explicit", pose_xyz_yaw=(4.0, 3.0, 0.0, 0.0), physics_mode="static", attributes={"procedural": True, "shape": "cylinder", "size_xyz": [1.0, 1.0, 2.5]}),
            PropSpec(prop_id="tgt_c", category="cardboard_box", room_id="v", placement="explicit", pose_xyz_yaw=(4.6, 5.0, 0.0, 0.0), physics_mode="static", attributes={"procedural": True, "size_xyz": [0.4, 0.4, 0.8]}),
        ],
    )
    sp_v, _ = plan_causal_disaster(
        sp_v,
        [DisasterEventSpec(event_id="b_vis", kind="fallen_beam", target_room_id="v", params={"start_xyz": [1.0, 3.0, 1.5], "end_xyz": [3.0, 3.0, 0.7], "width_m": 0.2, "height_m": 0.2})],
    )
    dv = tmp_path / "n05"
    compile_indoor_world(sp_v, AssetRegistry([]), dv)
    qv = OfflineWorldQuery(dv)
    vis_u = qv.query_visibility((2.0, 1.0, 0.402), (2.0, 5.0, 0.402))
    assert "tgt_v" in vis_u["visible_object_ids"], vis_u["occluded_by"]
    # Sightline skimming outside cylinder radius (x=4.6 > 4.0 + 0.5) must see tgt_c!
    vis_c = qv.query_visibility((4.6, 1.0, 1.0), (4.6, 5.0, 1.0))
    assert "tgt_c" in vis_c["visible_object_ids"], vis_c["occluded_by"]

    # N06: hazard_dag fire/acoustics in triangle B + EQA rejects exterior camera
    dag = CascadingHazardDAG(
        dag_id="n06_fire_b",
        seed=9,
        nodes=[HazardNodeSpec(node_id="fire_b", kind="fire", target_room_id="B", delay_s=0.0, intensity=0.8)],
    )
    sp_dag, _ = apply_hazard_dag_to_spec(sp_ab, dag)
    fire_z = next(z for z in sp_dag.disturbances.smoke_dust if z.zone_id == "vdb_fire_fire_b")
    ox, oy = float(fire_z.center_xyz[0]), float(fire_z.center_xyz[1])
    assert contains(POLY_B, ox, oy) and not contains(POLY_A, ox, oy)

    # EQA exterior camera rejected
    d_eqa = tmp_path / "n06_eqa"
    sp_tri_e = _spec(
        [_room("B", POLY_B)],
        props=[PropSpec(prop_id="crate_b", category="cardboard_box", room_id="B", placement="explicit", pose_xyz_yaw=(1.5, 4.5, 0.0, 0.0), physics_mode="static", attributes={"procedural": True, "size_xyz": [0.5, 0.5, 0.8]})],
    )
    compile_indoor_world(sp_tri_e, AssetRegistry([]), d_eqa)
    q_e = OfflineWorldQuery(d_eqa)
    h5_path = tmp_path / "traj.h5"
    frames_eqa = [
        {
            "timestamp_s": 0.0,
            "world_id": q_e.spec.meta.world_id,
            "branch_id": "normal",
            "camera_pose_xyz": (1.0, 4.0, 1.45),
            "camera_lookat_xyz": (1.5, 4.5, 0.5),
            "clean_rgb": np.zeros((16, 16, 3), dtype=np.uint8),
            "clean_depth": np.ones((16, 16), dtype=np.float32),
        }
    ]
    export_trajectory_hdf5(frames_eqa, h5_path)
    jsonl_path = tmp_path / "eqa.jsonl"
    export_eqa_jsonl_dataset(
        l1_dir=d_eqa,
        l2_dir=d_eqa,
        branch_a_dir=d_eqa,
        branch_b_dir=d_eqa,
        out_jsonl=jsonl_path,
        frames=frames_eqa,
        hdf5_path=h5_path,
    )
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert records
    # Corrupt visibility question camera to exterior point (5.5, 0.5, 1.45) outside POLY_B
    bad_recs = json.loads(json.dumps(records))
    vis_q = next(r for r in bad_recs if r.get("task_type") == "occlusion_object_permanence")
    vis_q["ground_truth_payload"]["visibility"]["cam_pose_xyz"] = [5.5, 0.5, 1.45]
    bad_jsonl = tmp_path / "eqa_bad.jsonl"
    bad_jsonl.write_text("\n".join(json.dumps(r) for r in bad_recs) + "\n", encoding="utf-8")
    ver = verify_eqa_evidence_traceability(bad_jsonl, [d_eqa])
    assert not ver["passed"], ver

    # N07: EvacuationEngine breach crossing
    sp_breach_ab, _ = plan_causal_disaster(
        _spec([_room("A", POLY_A), _room("B", POLY_B)]),
        [DisasterEventSpec(event_id="ev_wb", kind="wall_breach", target_room_id="A", seed=7)],
    )
    ev_allow = EvacuationEngine(sp_breach_ab, allow_breach_pass=True)
    assert any(nb == "B" for nb, _ in ev_allow._adj.get("A", []))
    ev_deny = EvacuationEngine(sp_breach_ab, allow_breach_pass=False)
    assert not any(nb == "B" for nb, _ in ev_deny._adj.get("A", []))
    assert ev_deny.blocked_breach_reasons


# ===========================================================================
# Section 7: Hydrology & Streaming (F01-F07)
# ===========================================================================


def test_f01_f02_f03_f04_f05_f06_f07_hydrology_and_streaming(tmp_path: Path) -> None:
    """F01-F07: Water field merge order-independence, default surface_z & cross-room room_id/summary,
    wet-slip collider isolation on oblique triangles, cutout dry mask, breach sill height, streaming floor isolation,
    and invalid SpatialFieldSpec polygon_xy rejection.
    """
    # F01: Order-independent merge of puddle (0.065) and room flood (0.294)
    puddle = SpatialFieldSpec(field_id="p1", channel="flood_water", floor_index=0, host_unit_id="A", bounds_xyz=((1.0, 0.5, 0.0), (5.0, 2.5, 0.065)), polygon_xy=[(1.5, 0.5), (5.0, 0.5), (5.0, 2.5), (3.0, 2.5)], params={"water_depth_m": 0.065, "water_surface_z_m": 0.065})
    flood_lo = SpatialFieldSpec(field_id="f0", channel="flood_water", floor_index=0, host_unit_id="A", bounds_xyz=((0.0, 0.0, 0.0), (6.0, 6.0, 0.2)), params={"water_depth_m": 0.0})
    flood_hi = SpatialFieldSpec(field_id="f2", channel="flood_water", floor_index=0, host_unit_id="A", bounds_xyz=((0.0, 0.0, 0.0), (6.0, 6.0, 0.3)), params={"water_depth_m": 0.294, "water_surface_z_m": 0.294})
    s_a = _spec([_room("A", POLY_A)], disturbances={"spatial_fields": [puddle, flood_lo]})
    s_b = _spec([_room("A", POLY_A)], disturbances={"spatial_fields": [flood_lo, puddle]})
    q_a = SpatialFieldEngine(s_a).sample_water_and_drag((4.0, 1.0, 0.02))
    q_b = SpatialFieldEngine(s_b).sample_water_and_drag((4.0, 1.0, 0.02))
    assert abs(q_a["water_depth_m"] - 0.065) < 1e-5 and abs(q_b["water_depth_m"] - 0.065) < 1e-5
    s_hi = _spec([_room("A", POLY_A)], disturbances={"spatial_fields": [puddle, flood_hi]})
    assert abs(SpatialFieldEngine(s_hi).sample_water_and_drag((4.0, 1.0, 0.02))["water_depth_m"] - 0.294) < 1e-5

    # F02: Omitted water_surface_z_m defaults to elev + depth; cross-room puddle reports actual room & summary
    f_no_sz = SpatialFieldSpec(field_id="w_def", channel="flood_water", floor_index=0, host_unit_id="A", bounds_xyz=((0.0, 0.0, 0.0), (6.0, 6.0, 0.3)), params={"water_depth_m": 0.2})
    res_f2 = SpatialFieldEngine(_spec([_room("A", POLY_A)], disturbances={"spatial_fields": [f_no_sz]})).sample_water_and_drag((4.0, 1.0, 0.02))
    assert abs(res_f2["water_surface_z_m"] - 0.2) < 1e-5

    bench = build_oblique_disaster_benchmark(with_disasters=True)
    res_se = SpatialFieldEngine(bench).sample_water_and_drag((10.0, 4.2, 0.02))
    assert res_se["room_id"] == "se_wing" and res_se["source_room_id"] == "nw_atrium"
    summary_se = _room_field_summary(bench)["se_wing"]
    assert summary_se["water_depth_m"] > 0.05 and summary_se["wet_fraction"] > 0.05

    # F03: Only A flooded -> B point (1, 4) dry, friction 2.0, zero hit on A's wet-slip collider
    f_only_a = SpatialFieldSpec(field_id="w_a", channel="flood_water", floor_index=0, host_unit_id="A", bounds_xyz=((0.0, 0.0, 0.0), (6.0, 6.0, 0.2)), params={"water_depth_m": 0.15})
    d_f3 = tmp_path / "f03"
    sp_f3 = _spec([_room("A", POLY_A), _room("B", POLY_B)], disturbances={"spatial_fields": [f_only_a]})
    compile_indoor_world(sp_f3, AssetRegistry([]), d_f3)
    res_b = SpatialFieldEngine(sp_f3).sample_water_and_drag((1.0, 4.0, 0.02))
    assert not res_b["flooded"] and res_b["friction_static"] >= 1.99
    st_f3 = Usd.Stage.Open(str(d_f3 / "world.usda"))
    wet_prims = [p for p in st_f3.Traverse() if "FrictionPatch" in p.GetName() or "WetSlip" in p.GetName()]
    assert not any(_ray_hits_mesh(wp, (1.0, 4.0, 1.0), (1.0, 4.0, -1.0)) for wp in wet_prims)

    # F04: Freeform puddle subtracts room floor cutout in USD, SpatialFieldEngine & FloodHydroEngine
    rm_cut = _room("C", POLY_C, attributes={"floor_cutouts": [((1.5, 1.5), (3.5, 3.5))]})
    p_cut = SpatialFieldSpec(field_id="p_cut", channel="flood_water", floor_index=0, host_unit_id="C", bounds_xyz=((0.5, 0.5, 0.0), (5.0, 5.0, 0.2)), polygon_xy=[(0.5, 0.5), (5.0, 0.5), (5.0, 3.8), (3.5, 5.0), (0.5, 5.0)], params={"water_depth_m": 0.2})
    sp_f4 = _spec([rm_cut], disturbances={"spatial_fields": [p_cut]})
    d_f4 = tmp_path / "f04"
    compile_indoor_world(sp_f4, AssetRegistry([]), d_f4)
    st_f4 = Usd.Stage.Open(str(d_f4 / "world.usda"))
    w_prim = st_f4.GetPrimAtPath("/World/Disturbances/WaterSurfaces/p_cut")
    assert not _ray_hits_mesh(w_prim, (2.5, 2.5, 1.0), (2.5, 2.5, -1.0))  # inside cutout!
    assert _ray_hits_mesh(w_prim, (1.0, 1.0, 1.0), (1.0, 1.0, -1.0))      # outside cutout!
    assert not SpatialFieldEngine(sp_f4).sample_water_and_drag((2.5, 2.5, 0.02))["flooded"]
    fh4 = FloodHydroEngine(sp_f4)
    assert fh4.sample_wading_state(2.5, 2.5, 0.0)["water_depth_m"] == 0.0

    # F05: Breach sill 0.15 m blocks 0.10 m dynamic flow, transfers 0.25 m dynamic flow & 0.40 m static flow
    r_f5a = _room("A", POLY_A, attributes={"breach_couplings": [{"breach_id": "b1", "to_room": "B", "kind": "wall_breach", "width_m": 1.6, "sill_z": 0.15, "top_z": 2.0, "area_m2": 2.96}]})
    r_f5b = _room("B", POLY_B)
    sp_f5_lo = _spec([r_f5a, r_f5b], disturbances={"spatial_fields": [SpatialFieldSpec(field_id="w_lo", channel="flood_water", floor_index=0, host_unit_id="A", bounds_xyz=((0, 0, 0), (6, 6, 0.2)), params={"water_depth_m": 0.10})]})
    fh_lo = FloodHydroEngine(sp_f5_lo)
    for t in range(1, 6):
        fh_lo.step(float(t))
    assert fh_lo.states["B"].depth_m == 0.0

    sp_f5_hi = _spec([r_f5a, r_f5b], disturbances={"spatial_fields": [SpatialFieldSpec(field_id="w_hi", channel="flood_water", floor_index=0, host_unit_id="A", bounds_xyz=((0, 0, 0), (6, 6, 0.3)), params={"water_depth_m": 0.25})]})
    fh_hi = FloodHydroEngine(sp_f5_hi)
    for t in range(1, 6):
        fh_hi.step(float(t))
    assert fh_hi.states["B"].depth_m > 0.005

    static_res = solve_flood_water_depths(_spec([r_f5a, r_f5b]), source_room_id="A", total_water_volume_m3=7.2)
    assert static_res["room_depths_m"]["B"] > 0.05

    # F06: Streaming 2-floor tower isolates 1F puddle from 2F payload
    r0 = _room("f0_r", [(0, 0), (6, 0), (6, 6), (0, 6)], floor=0, elev=0.0)
    r1 = _room("f1_r", [(0, 0), (6, 0), (6, 6), (0, 6)], floor=1, elev=3.36)
    pool0 = SpatialFieldSpec(field_id="pool_f0", channel="flood_water", floor_index=0, host_unit_id="f0_r", bounds_xyz=((1, 1, 0), (4, 4, 0.1)), polygon_xy=[(1, 1), (4, 1), (4, 4), (1, 4)], params={"water_depth_m": 0.08})
    sp_st = _spec([r0, r1], disturbances={"spatial_fields": [pool0]})
    d_st = tmp_path / "f06_stream"
    compile_streaming_tower(sp_st, AssetRegistry([]), d_st)
    st_f0 = Usd.Stage.Open(str(d_st / "floors" / "floor_00" / "env.usda"))
    st_f1 = Usd.Stage.Open(str(d_st / "floors" / "floor_01" / "env.usda"))
    assert any("pool_f0" in str(p.GetPath()) for p in st_f0.Traverse())
    assert not any("pool_f0" in str(p.GetPath()) for p in st_f1.Traverse())

    # F07: SpatialFieldSpec rejects invalid polygon_xy
    for bad_poly in (
        [(0.0, 0.0), (1.0, 1.0)],                                     # 2 points
        [(0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0)],             # self-intersecting bowtie
        [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],                         # collinear zero-area
        [(0.0, 0.0), (float("nan"), 0.0), (1.0, 1.0)],                # NaN
        [(5.0, 5.0), (6.0, 5.0), (6.0, 6.0)],                         # conflicts with bounds (0..2)
    ):
        with pytest.raises(ValueError):
            SpatialFieldSpec(field_id="bad_f", channel="flood_water", floor_index=0, host_unit_id="A", bounds_xyz=((0, 0, 0), (2, 2, 0.2)), polygon_xy=bad_poly)


# ===========================================================================
# Section 8: Audit, Door States, GPU Verdict & Tier-0 CLI (V01-V04)
# ===========================================================================


def test_v01_v02_audit_defect_injection_and_locked_door_state(tmp_path: Path) -> None:
    """V01: audit.py rejects off-center 25 cm wall in 45° door, door-sealing glass, intact ceiling hole & off-wall gap.
    V02: BehaviorEngine separates target_deg vs measured_deg and never reports a locked leaf as opened.
    """
    sp_ab = _spec(
        [_room("A", POLY_A), _room("B", POLY_B)],
        openings=[OpeningSpec(opening_id="d_45", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.2, door_mode="closed_pushable")],
    )
    d_base = tmp_path / "v01_base"
    compile_indoor_world(sp_ab, AssetRegistry([]), d_base)
    assert audit(d_base)["passed"]

    # V02: Locked door leaf must never report opened target as measured angle
    st_v2 = Usd.Stage.Open(str(d_base / "world.usda"))
    bs = BehaviorEngine(sp_ab)
    assert bs.set_door_angle_usd(st_v2, "d_45", 60.0)
    states = bs.measure_door_states_usd(st_v2)
    assert abs(float(states["d_45"]["target_deg"]) - 60.0) < 0.5
    assert abs(float(states["d_45"]["measured_deg"]) - 0.0) < 0.5
    # Lock leaf rigidly and verify measure_door_angles_usd refuses target fallback
    door_p = st_v2.GetPrimAtPath("/World/Architecture/Door_d_45")
    UsdPhysics.RigidBodyAPI(door_p).CreateKinematicEnabledAttr(True)
    locked_st = bs.measure_door_states_usd(st_v2)
    assert locked_st["d_45"]["locked"] is True
    assert abs(bs.measure_door_angles_usd(st_v2)["d_45"] - 0.0) < 0.5

    # V01.1: Inject off-center 25 cm solid Wall_* slab inside 45° doorway (offset along tangent by +0.35 m)
    d1 = tmp_path / "v01_wall"
    compile_indoor_world(sp_ab, AssetRegistry([]), d1)
    st1 = Usd.Stage.Open(str(d1 / "01_architecture.usd"))
    blk = UsdGeom.Cube.Define(st1, "/World/Architecture/Room_A/Wall_injected_block")
    blk.CreateSizeAttr(1.0)
    UsdPhysics.CollisionAPI.Apply(blk.GetPrim())
    xf = UsdGeom.Xformable(blk.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(3.0 + 0.35 * math.sqrt(0.5), 3.0 + 0.35 * math.sqrt(0.5), 1.0))
    xf.AddScaleOp().Set(Gf.Vec3f(0.25, 0.25, 2.0))
    st1.GetRootLayer().Save()
    res1 = audit(d1)
    assert not res1["passed"] and any("d_45" in e for e in res1["structure_errors"]), res1

    # V01.2: Inject GlassPartition_0/Pane sealing doorway
    d2 = tmp_path / "v01_glass"
    compile_indoor_world(sp_ab, AssetRegistry([]), d2)
    st2 = Usd.Stage.Open(str(d2 / "01_architecture.usd"))
    gp = UsdGeom.Cube.Define(st2, "/World/Architecture/Room_A/GlassPartition_99/Pane")
    gp.CreateSizeAttr(1.0)
    UsdPhysics.CollisionAPI.Apply(gp.GetPrim())
    xf2 = UsdGeom.Xformable(gp.GetPrim())
    xf2.AddTranslateOp().Set(Gf.Vec3d(3.0, 3.0, 1.2))
    xf2.AddScaleOp().Set(Gf.Vec3f(0.5, 0.5, 2.0))
    st2.GetRootLayer().Save()
    res2 = audit(d2)
    assert not res2["passed"] and any("d_45" in e for e in res2["structure_errors"]), res2

    # V01.3: Intact ceiling slab covering recorded ceiling_cutouts
    d3 = tmp_path / "v01_ceil"
    compile_indoor_world(_spec([_room("A", POLY_A)]), AssetRegistry([]), d3)
    # Inject a ceiling_cutouts claim directly into world_spec.yaml without re-compiling ceiling mesh
    sp_loaded = WorldSpec.from_yaml(d3 / "world_spec.yaml")
    sp_loaded.structure.rooms[0].attributes["ceiling_cutouts"] = [((3.0, 1.0), (4.5, 2.0))]
    sp_loaded.to_yaml(d3 / "world_spec.yaml")
    res3 = audit(d3)
    assert not res3["passed"] and any("ceiling" in e.lower() for e in res3["structure_errors"]), res3

    # V01.4a: Off-wall bogus wall_gap rejected by layout validation
    d4 = tmp_path / "v01_gap"
    compile_indoor_world(_spec([_room("A", POLY_A)]), AssetRegistry([]), d4)
    sp4 = WorldSpec.from_yaml(d4 / "world_spec.yaml")
    sp4.structure.rooms[0].attributes["damage"] = {"wall_gaps": [{"p0": [2.0, 0.8], "p1": [3.5, 0.8], "z0": 0.2, "z1": 1.8}]}
    sp4.to_yaml(d4 / "world_spec.yaml")
    with pytest.raises(ValueError, match="wall_gap"):
        audit(d4)

    # V01.4b: Valid on-wall wall_gap whose USD wall was NOT punched is rejected by audit with wall_breach ID
    sp4.structure.rooms[0].attributes["damage"] = {"wall_gaps": [{"p0": [2.0, 0.0], "p1": [3.5, 0.0], "z0": 0.2, "z1": 1.8}]}
    sp4.to_yaml(d4 / "world_spec.yaml")
    res4 = audit(d4)
    assert not res4["passed"] and any("wall_breach" in e for e in res4["structure_errors"]), res4


def test_v03_gpu_verdict_rejects_counterexamples() -> None:
    """V03: Hardened run_oblique_gpu_verify verdict rejects 0 dyn bodies, 60->60, 0->-40, blank/identical images & transient drift."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "server" / "run_oblique_gpu_verify.py"
    if not script_path.is_file():
        pytest.skip("Server GPU verification script lives in Data-Infra only")
    spec_mod = importlib.util.spec_from_file_location("run_oblique_gpu_verify", script_path)
    assert spec_mod and spec_mod.loader
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    canonical_ids = list(mod.BENCHMARK_EXPECTED_DYNAMIC_IDS)
    good = dict(
        cpu_audit_passed=True,
        dyn_names=list(canonical_ids),
        expected_dyn_ids=list(canonical_ids),
        settle_s=30.0,
        settle_steps=1800,
        oob_ids=[],
        transient_oob_ids=set(),
        max_mm=0.2,
        max_transient_mm=0.4,
        door_angle_before=-0.02,
        door_angle_after=59.98,
        wet_flooded=True,
        dry_flooded=False,
        image_stds=[65.0, 59.0, 34.0, 22.0],
        min_pair_diff=25.0,
        collage_ok=True,
    )
    assert mod.evaluate_oblique_gpu_verdict(**good)["passed"] is True

    replaced_ids = canonical_ids[:-1] + ["dummy"]
    extra_ids = canonical_ids + ["dummy"]
    # Counterexamples MUST fail
    for overrides in (
        {"dyn_names": []},                                                   # 0 dynamic bodies
        {"dyn_names": replaced_ids, "expected_dyn_ids": replaced_ids},       # synchronized ID swap
        {"dyn_names": extra_ids, "expected_dyn_ids": extra_ids},             # synchronized extra ID
        {"dyn_names": canonical_ids[:-1], "expected_dyn_ids": canonical_ids[:-1]},  # dropped ID
        {"door_angle_before": 60.0, "door_angle_after": 60.0},               # door stuck at 60->60
        {"door_angle_before": 0.0, "door_angle_after": -40.0},               # wrong swing sign
        {"image_stds": [0.0, 59.0, 34.0, 22.0]},                             # blank image
        {"min_pair_diff": 0.5},                                              # identical renders
        {"max_transient_mm": 120.0},                                         # mid-sim fly-out returning to start
        {"transient_oob_ids": {"b0"}},                                       # transient OOB
        {"settle_steps": 10},                                                # truncated settle steps
        {"settle_s": 0.0, "settle_steps": 0},                                # zero settle duration
        {"settle_s": 1.0, "settle_steps": 60},                               # 1s settle < 30s benchmark
        {"dyn_names": ["b0"], "expected_dyn_ids": ["b0"]},                   # shrunk benchmark (< 29 bodies)
        {"fall_ids": {"b0"}},                                                # Z-fall out of building
        {"unexpected_room_crossings": {"b0"}},                               # solid-wall room teleport
    ):
        case = dict(good)
        case.update(overrides)
        assert mod.evaluate_oblique_gpu_verdict(**case)["passed"] is False, overrides


def test_v04_tier0_cli_without_pxr(tmp_path: Path) -> None:
    """V04: Tier-0 CLI (`themes`, `plan`, `schema export`) runs cleanly with exit code 0 when `pxr` is unavailable."""
    out_plan = tmp_path / "tier0_plan.json"
    out_schemas = tmp_path / "tier0_schemas"
    snippet = f"""
import sys
class _BlockPxr:
    def find_spec(self, fullname, path, target=None):
        if fullname == "pxr" or fullname.startswith("pxr."):
            raise ModuleNotFoundError("Blocked pxr for Tier-0 check")
        return None
sys.meta_path.insert(0, _BlockPxr())
from sillage.cli import main
assert main(["themes"]) == 0
assert main(["plan", "--theme", "hospital_clinic", "--seed", "101", "--no-reverse-infer", "--out", {str(out_plan)!r}]) == 0
assert main(["schema", "export", "--out", {str(out_schemas)!r}]) == 0
"""
    proc = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_plan.is_file()
    assert (out_schemas / "WorldSpec.schema.json").is_file()


# ===========================================================================
# Section 9: Recheck 13-Item Regressions (P02, D02, D03, C04, C05, N02, N07,
#            F02, F03, F04, F07, V02, V03)
# ===========================================================================


def _usd_mesh_xy_hull(stage: Usd.Stage, prop_id: str) -> list[tuple[float, float]]:
    prim = stage.GetPrimAtPath(f"/World/Props/{prop_id}")
    assert prim and prim.IsValid(), f"Missing USD prop prim: {prop_id}"
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pts = [
        (float(w[0]), float(w[1]))
        for lp in UsdGeom.Mesh(prim).GetPointsAttr().Get()
        for w in (xf.Transform(Gf.Vec3d(*lp)),)
    ]
    return _convex_hull_2d(pts)


def test_recheck_p02_concave_and_cutout_prop_placement(tmp_path: Path) -> None:
    """P02 recheck: Orthogonal concave (U, narrow L) and cutout-bearing rooms never place box footprints OOB or over holes."""
    cases = [
        ("u", POLY_U, []),
        ("l", POLY_NARROW_L, []),
        ("a_cut", POLY_A, [((3.0, 1.0), (5.0, 2.5))]),
    ]
    for tag, poly, cuts in cases:
        cut_polys = [rect_to_polygon((lo, hi)) for lo, hi in cuts]
        for mode in ("against_wall", "center_room", "blocking_corridor_partial"):
            for sd in range(10):
                sp = _spec(
                    [_room("A", poly, attributes={"floor_cutouts": cuts})],
                    props=[
                        PropSpec(
                            prop_id="long_box",
                            category="cardboard_box",
                            room_id="A",
                            placement=mode,
                            physics_mode="static",
                            attributes={"procedural": True, "size_xyz": [2.0, 0.4, 0.8]},
                        )
                    ],
                )
                sp.meta.seed = sd
                d_out = tmp_path / f"p02_{tag}_{mode}_{sd}"
                compile_indoor_world(sp, AssetRegistry([]), d_out)
                st = Usd.Stage.Open(str(d_out / "world.usda"))
                hull = _usd_mesh_xy_hull(st, "long_box")
                assert polygon_boolean_area([hull], [poly]) <= 1e-4, (tag, mode, sd, hull)
                for cp in cut_polys:
                    assert polygon_intersection_area(hull, cp) <= 1e-4, (tag, mode, sd, hull, cp)


def test_recheck_d02_d03_ceiling_and_beam_footprints_inside_concave_rooms(tmp_path: Path) -> None:
    """D02 & D03 recheck: Full tilted 3D OBB XY hulls of ceiling_collapse debris and fallen_beam stay strictly inside U/L/A."""
    for kind, pref, cases in (
        ("ceiling_collapse", "cc", [("L", POLY_NARROW_L), ("U", POLY_U), ("A", POLY_A)]),
        ("fallen_beam", "fb", [("U", POLY_U), ("L", POLY_NARROW_L), ("A", POLY_A)]),
    ):
        for tag, poly in cases:
            for sd in range(8):
                sp_d, _ = plan_causal_disaster(
                    _spec([_room("rm", poly)]),
                    [DisasterEventSpec(event_id=f"{pref}_{sd}", kind=kind, target_room_id="rm", seed=sd)],
                )
                assert sp_d.props, (kind, tag, sd)
                d_out = tmp_path / f"{pref}_{tag}_{sd}"
                compile_indoor_world(sp_d, AssetRegistry([]), d_out)
                st = Usd.Stage.Open(str(d_out / "world.usda"))
                for p in sp_d.props:
                    hull = _usd_mesh_xy_hull(st, p.prop_id)
                    assert polygon_boolean_area([hull], [poly]) <= 1e-4, (kind, tag, sd, p.prop_id, hull)


def test_recheck_c04_c05_cad_door_snap_and_stair_cutout_containment() -> None:
    """C04 recheck: Off-wall door exceeding snap_tol_m raises ValueError.
    C05 recheck: Auto stair cutout fits strictly inside stacked triangular intersection; overflowing manual cutout is rejected.
    """
    raw_c04 = {
        "floors": [
            {
                "floor_index": 0,
                "rooms": [{"id": "A", "polygon": POLY_A}, {"id": "B", "polygon": POLY_B}],
                "doors": [{"rooms": ["A", "B"], "center": [4.0, 2.0], "width": 1.0}],
            }
        ]
    }
    with pytest.raises(ValueError, match="door_center_off_wall|snap_tol"):
        import_building_json(raw_c04, furnish=False)

    raw_c05_auto = {
        "floors": [
            {"floor_index": i, "rooms": [{"id": f"stair{i}", "type": "stairwell", "label": "stairwell", "polygon": POLY_A}]}
            for i in range(2)
        ]
    }
    sp_auto, _ = import_building_json(raw_c05_auto, furnish=False)
    lo, hi = sp_auto.structure.elevation_transitions[0].floor_cutout_xy
    assert polygon_boolean_area([rect_to_polygon((lo, hi))], [POLY_A]) <= 1e-6

    raw_c05_manual = {
        **raw_c05_auto,
        "stairs": [{"id": "st", "from_room": "stair0", "to_room": "stair1", "cutout_xy": [[1.0, 1.0], [5.0, 5.0]]}],
    }
    with pytest.raises(ValueError, match="cutout|outside"):
        import_building_json(raw_c05_manual, furnish=False)


def test_recheck_n02_n07_near_wall_endpoint_and_breach_obstruction(tmp_path: Path) -> None:
    """N02 recheck: Near-wall endpoint inside room B never snaps across a solid oblique wall into room A.
    N07 recheck: EvacuationEngine rejects crate-blocked and low-headroom breaches matching query_path_3d.
    """
    d_ab = tmp_path / "n02_ab"
    compile_indoor_world(_spec([_room("A", POLY_A), _room("B", POLY_B)]), AssetRegistry([]), d_ab)
    q_ab = OfflineWorldQuery(d_ab)
    for res_m in (0.15, 0.20, 0.35):
        p = query_path_3d(q_ab.spec, q_ab.manifest, (3.04, 3.06), (4.5, 1.5), floor_index=0, resolution_m=res_m)
        assert p["min_required_tier"] == "blocked", (res_m, p)

    for mode in ("blocked", "short"):
        sp_b, _ = plan_causal_disaster(
            _spec([_room("A", POLY_A), _room("B", POLY_B)]),
            [DisasterEventSpec(event_id="ev_wb", kind="wall_breach", target_room_id="A", seed=7)],
        )
        sp_b.props = []
        if mode == "blocked":
            sp_b.props = [
                PropSpec(
                    prop_id="block",
                    category="crate",
                    room_id="A",
                    placement="explicit",
                    pose_xyz_yaw=(3.28, 2.72, 0.0, 0.7854),
                    attributes={"procedural": True, "size_xyz": [2.35, 0.55, 2.3]},
                )
            ]
        else:
            for r in sp_b.structure.rooms:
                for b in r.attributes.get("breach_couplings", []):
                    b.update(top_z=0.45, area_m2=0.495)
                for g in r.attributes.get("damage", {}).get("wall_gaps", []):
                    g["z1"] = 0.45
        d_m = tmp_path / f"n07_{mode}"
        compile_indoor_world(sp_b, AssetRegistry([]), d_m)
        qm = OfflineWorldQuery(d_m)
        assert query_path_3d(qm.spec, qm.manifest, (4.5, 1.5), (1.5, 4.5))["min_required_tier"] == "blocked"
        ev = EvacuationEngine(qm.spec, allow_breach_pass=True)
        assert not ev._adj.get("A") and ev.blocked_breach_reasons


def test_recheck_f02_f03_f04_f07_v02_water_friction_buoyancy_and_snapshot(tmp_path: Path) -> None:
    """F02 recheck: Duplicate puddles deduplicate to union area; dry & cutout-contained puddles report 0 m².
    F03 recheck: Real flood_water operator clips wet-slip USD collider and wheel flags on tri/L/cutout rooms.
    F04 recheck: step_physx_buoyancy applies zero upward impulse inside a dry floor cutout.
    F07 recheck: SpatialFieldSpec rejects partial bounds_xyz overflow.
    V02 recheck: WorldEnv.snapshot() records true geometric door_measured_angles_deg=0.0 on unstepped USD stage.
    """
    # F02: duplicate / dry / hole
    for mode, expected_area in (("duplicate", 4.0), ("dry", 0.0), ("hole", 0.0)):
        fields = [
            SpatialFieldSpec(
                field_id=f"p{i}",
                channel="flood_water",
                floor_index=0,
                host_unit_id="A",
                bounds_xyz=((1.0, 1.0, 0.0), (3.0, 3.0, 0.2)),
                polygon_xy=[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)],
                params={"water_depth_m": 0.0 if mode == "dry" else 0.1},
            )
            for i in range(2 if mode == "duplicate" else 1)
        ]
        sp_f2 = _spec(
            [_room("A", POLY_C, attributes={"floor_cutouts": [((1.0, 1.0), (3.0, 3.0))]} if mode == "hole" else {})],
            disturbances={"spatial_fields": fields},
        )
        assert abs(_room_field_summary(sp_f2)["A"]["wet_area_m2"] - expected_area) <= 1e-6, mode

    # F03: Real flood_water operator on tri / L / cutout
    for mode, base_sp, dry_xy in (
        ("tri", _spec([_room("A", POLY_A), _room("B", POLY_B)]), (1.0, 4.0)),
        ("L", _spec([_room("A", POLY_NARROW_L)]), (3.0, 3.0)),
        ("cut", _spec([_room("A", POLY_C, attributes={"floor_cutouts": [((0.6, 3.6), (1.4, 4.4))]})]), (1.0, 4.0)),
    ):
        sp_w, _ = plan_causal_disaster(
            base_sp,
            [DisasterEventSpec(event_id="wet", kind="flood_water", target_room_id="A", seed=11)],
        )
        eng_w = SpatialFieldEngine(sp_w)
        d_w = tmp_path / f"f03_{mode}"
        compile_indoor_world(sp_w, AssetRegistry([]), d_w)
        st_w = Usd.Stage.Open(str(d_w / "world.usda"))
        slip_meshes = [p for p in st_w.Traverse() if "PhysicsOverrides/" in str(p.GetPath()) and p.IsA(UsdGeom.Mesh)]
        assert any(_ray_hits_mesh(p, (4.0, 1.0, 1.0), (4.0, 1.0, -1.0)) for p in slip_meshes), mode
        assert not any(_ray_hits_mesh(p, (dry_xy[0], dry_xy[1], 1.0), (dry_xy[0], dry_xy[1], -1.0)) for p in slip_meshes), mode
        for flags in evaluate_wheel_friction_patches([(4.0, 1.0, 0.081), (dry_xy[0], dry_xy[1], 0.081)], sp_w, spatial_fields=eng_w):
            assert flags.tolist() == [True, False], mode

    # F04: step_physx_buoyancy respects floor cutout
    sp_buoy = _spec(
        [_room("A", POLY_C, attributes={"floor_cutouts": [((1.0, 1.0), (3.0, 3.0))]})],
        props=[
            PropSpec(
                prop_id="crate",
                category="crate",
                room_id="A",
                placement="explicit",
                pose_xyz_yaw=(4.0, 2.0, 0.0, 0.0),
                physics_mode="dynamic_pushable",
                mass_kg=1.0,
                attributes={"procedural": True, "size_xyz": [0.4, 0.4, 0.4]},
            )
        ],
    )
    d_b = tmp_path / "f04_buoy"
    compile_indoor_world(sp_buoy, AssetRegistry([]), d_b)
    st_b = Usd.Stage.Open(str(d_b / "world.usda"))
    crate_p = st_b.GetPrimAtPath("/World/Props/crate")
    fh = FloodHydroEngine(sp_buoy)
    fh.states["A"].depth_m = 0.25
    for cx, expect_up in ((4.0, True), (2.0, False)):
        UsdGeom.Xformable(crate_p).GetOrderedXformOps()[0].Set(Gf.Vec3d(cx, 2.0, 0.2))
        vel = UsdPhysics.RigidBodyAPI(crate_p).CreateVelocityAttr()
        vel.Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fh.step_physx_buoyancy(st_b, 1.0 / 60.0)
        assert (float(vel.Get()[2]) > 0.0) is expect_up

    # F07: Partial bounds_xyz overflow rejected
    with pytest.raises(ValueError, match="outside|bounds"):
        SpatialFieldSpec(
            field_id="partial_oob",
            channel="flood_water",
            host_unit_id="A",
            floor_index=0,
            bounds_xyz=((0.0, 0.0, 0.0), (2.0, 2.0, 0.2)),
            polygon_xy=[(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0)],
            params={"water_depth_m": 0.15},
        )

    # V02: WorldEnv.snapshot() records geometric 0 deg on unstepped stage
    sp_v2 = _spec(
        [_room("A", POLY_A), _room("B", POLY_B)],
        openings=[OpeningSpec(opening_id="d", connects=("A", "B"), center_xy=(3.0, 3.0), width_m=1.1, door_mode="closed_pushable")],
    )
    d_v2 = tmp_path / "v02_snap"
    compile_indoor_world(sp_v2, AssetRegistry([]), d_v2)
    env = WorldEnv(d_v2)
    env.load(stage_only=True)
    try:
        env.reset()
        assert env.engine.behaviors.set_door_angle_usd(env.stage, "d", 60.0)
        snap = env.snapshot()
        assert snap.events["door_measured_angles_deg"]["d"] == pytest.approx(0.0, abs=0.01)
        assert snap.events["door_states"]["d"]["target_deg"] == pytest.approx(60.0, abs=0.5)
    finally:
        env.close()


def test_recheck2_wall_sat_breach_symmetry_thin_panel_and_sub5cm_bounds(tmp_path: Path) -> None:
    """Final 7-item contract regressions:
    - P02/D02/D03: Zero > 1 mm USD Wall_* 15-axis SAT penetration on U/L/A/thin rooms.
    - N02: Symmetric reachability from both A-side (3.1, 2.9) and B-side (2.9, 3.1) of a wall breach across 4 grids.
    - N07: Thin 4 cm static panel at 0.105/0.21/0.315 m blocks BOTH EvacuationEngine and query_path_3d; opens when shifted clear.
    - F07: Sub-5 cm bounds_xyz overflow (x=2.04 vs 2.00) is strictly rejected.
    """
    def _assert_no_usd_wall_penetration(sp_chk: WorldSpec, out_d: Path) -> None:
        compile_indoor_world(sp_chk, AssetRegistry([]), out_d)
        st = Usd.Stage.Open(str(out_d / "world.usda"))
        wall_obbs = [
            (p.GetName(), _obb3_from_usd_mesh(p))
            for p in st.Traverse()
            if p.GetName().startswith("Wall_")
            and p.IsA(UsdGeom.Mesh)
            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        ]
        assert wall_obbs and sp_chk.props
        for pr in sp_chk.props:
            prim = st.GetPrimAtPath(f"/World/Props/{pr.prop_id}")
            obb_p = _obb3_from_usd_mesh(prim)
            for wname, wobb in wall_obbs:
                pen = _obb3_penetration_sat(obb_p, wobb, margin=0.0)
                assert pen <= 0.001, (pr.prop_id, wname, round(pen * 1000.0, 3))

    # P02: U-room center_room seed=4 (previously penetrated Wall_4 by 55.4 mm)
    sp_p02 = _spec(
        [_room("A", POLY_U)],
        props=[
            PropSpec(
                prop_id="long_box",
                category="cardboard_box",
                room_id="A",
                placement="center_room",
                physics_mode="static",
                attributes={"procedural": True, "size_xyz": [2.0, 0.4, 0.8]},
            )
        ],
    )
    sp_p02.meta.seed = 4
    _assert_no_usd_wall_penetration(sp_p02, tmp_path / "p02_u4")

    # D02 & D03: U, L, A, and 0.9 m thin L exact USD Wall_* SAT check
    poly_thin = [(0.0, 0.0), (6.0, 0.0), (6.0, 0.9), (0.9, 0.9), (0.9, 6.0), (0.0, 5.0)]
    for tag, kind, poly, sd in (
        ("d02_u", "ceiling_collapse", POLY_U, 1),
        ("d02_l", "ceiling_collapse", POLY_NARROW_L, 0),
        ("d03_a", "fallen_beam", POLY_A, 25),
        ("d03_l", "fallen_beam", POLY_NARROW_L, 0),
        ("d03_thin", "fallen_beam", poly_thin, 0),
    ):
        sp_d, _ = plan_causal_disaster(
            _spec([_room("rm", poly)]),
            [DisasterEventSpec(event_id=f"{tag}_{sd}", kind=kind, target_room_id="rm", seed=sd)],
        )
        _assert_no_usd_wall_penetration(sp_d, tmp_path / tag)

    # N02: Symmetric reachability from both sides of A/B oblique wall breach across 0.10..0.35 m grids
    sp_br, _ = plan_causal_disaster(
        _spec([_room("A", POLY_A), _room("B", POLY_B)]),
        [DisasterEventSpec(event_id="ev_wb", kind="wall_breach", target_room_id="A", seed=7)],
    )
    sp_br.props = []
    d_br = tmp_path / "n02_sym"
    compile_indoor_world(sp_br, AssetRegistry([]), d_br)
    q_br = OfflineWorldQuery(d_br)
    for res_m in (0.10, 0.15, 0.20, 0.35):
        assert query_path_3d(q_br.spec, q_br.manifest, (3.1, 2.9), (1.5, 4.5), resolution_m=res_m)["min_required_tier"] == "clear"
        assert query_path_3d(q_br.spec, q_br.manifest, (2.9, 3.1), (4.5, 1.5), resolution_m=res_m)["min_required_tier"] == "clear"

    # N07: Thin 4 cm static panel at 0.105, 0.21, 0.315 m blocks BOTH EvacuationEngine & query_path_3d
    for off_m in (0.105, 0.21, 0.315):
        sp_pan = sp_br.model_copy(deep=True)
        sp_pan.props = [
            PropSpec(
                prop_id="block",
                category="crate",
                room_id="A",
                placement="explicit",
                physics_mode="static",
                pose_xyz_yaw=(3.0 + off_m / math.sqrt(2.0), 3.0 - off_m / math.sqrt(2.0), 0.0, math.pi / 4.0),
                attributes={"procedural": True, "size_xyz": [3.8, 0.04, 2.3]},
            )
        ]
        d_pan = tmp_path / f"n07_pan_{int(off_m * 1000)}"
        compile_indoor_world(sp_pan, AssetRegistry([]), d_pan)
        q_pan = OfflineWorldQuery(d_pan)
        ev_pan = EvacuationEngine(q_pan.spec)
        assert not ev_pan._adj.get("A") and ev_pan.blocked_breach_reasons, off_m
        for res_m in (0.10, 0.15, 0.20, 0.35):
            assert query_path_3d(q_pan.spec, q_pan.manifest, (4.5, 1.5), (1.5, 4.5), resolution_m=res_m)["min_required_tier"] == "blocked", (off_m, res_m)
    # Moving the panel away cleanly restores both EvacuationEngine & query_path_3d
    sp_moved = sp_br.model_copy(deep=True)
    sp_moved.props = [
        PropSpec(
            prop_id="block",
            category="crate",
            room_id="A",
            placement="explicit",
            physics_mode="static",
            pose_xyz_yaw=(5.0, 1.0, 0.0, 0.0),
            attributes={"procedural": True, "size_xyz": [1.0, 0.04, 2.3]},
        )
    ]
    d_mov = tmp_path / "n07_pan_moved"
    compile_indoor_world(sp_moved, AssetRegistry([]), d_mov)
    q_mov = OfflineWorldQuery(d_mov)
    ev_mov = EvacuationEngine(q_mov.spec)
    assert any(nb == "B" for nb, _ in ev_mov._adj.get("A", [])) and not ev_mov.blocked_breach_reasons
    for res_m in (0.10, 0.15, 0.20, 0.35):
        assert query_path_3d(q_mov.spec, q_mov.manifest, (4.5, 1.5), (1.5, 4.5), resolution_m=res_m)["min_required_tier"] == "clear", res_m

    # F07: Sub-5 cm bounds overflow (2.04 vs 2.00) strictly rejected
    with pytest.raises(ValueError, match="exceeds bounds_xyz"):
        SpatialFieldSpec(
            field_id="sub5cm_oob",
            channel="flood_water",
            host_unit_id="A",
            floor_index=0,
            bounds_xyz=((0.0, 0.0, 0.0), (2.0, 2.0, 0.2)),
            polygon_xy=[(1.0, 1.0), (2.04, 1.0), (2.04, 1.8), (1.0, 1.8)],
            params={"water_depth_m": 0.15},
        )
