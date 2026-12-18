"""V1-V8 independent disk-USD verification suite for oblique polygons, freeform puddles & random collapse."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from sillage.assets.registry import AssetRegistry
from sillage.authoring.importers.cad_json import import_building_json
from sillage.queries.offline import OfflineWorldQuery
from sillage.runtime.actors.behavior_system import BehaviorEngine
from sillage.runtime.disturbances.spatial_fields import SpatialFieldEngine
from sillage.runtime.world_env import WorldEnv
from sillage.specs.structure import (
    check_polygon,
    contains,
    is_axis_aligned,
    polygon_area,
    polygons_overlap,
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
from sillage.worldgen.damage.causal_planner import (
    DisasterEventSpec,
    plan_causal_disaster,
    sample_random_collapse_plan,
)
from sillage.worldgen.damage.fracture_mesh import generate_voronoi_slab_chunks
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.navigation.traversability3d import (
    classify_point_3d,
    query_path_3d,
)


def build_oblique_disaster_benchmark(*, with_disasters: bool = True) -> WorldSpec:
    """Construct the golden non-orthogonal disaster benchmark (45° chamfers, oblique partitions,
    angled glass, hinged door on oblique wall, tilted red beam, Voronoi rubble, pillars & curved puddle).
    """
    poly_south = [(1.5, 0.0), (8.8, 0.0), (6.8, 3.6), (0.0, 3.6), (0.0, 1.5)]
    poly_se = [(8.8, 0.0), (9.5, 0.0), (12.0, 2.5), (12.0, 6.2), (8.4, 6.2), (6.8, 3.6)]
    poly_nw = [(0.0, 3.6), (6.8, 3.6), (8.4, 6.2), (8.4, 10.5), (5.2, 10.5), (0.0, 8.8)]
    poly_ne = [(8.4, 6.2), (12.0, 6.2), (12.0, 10.5), (8.4, 10.5)]

    def _b(poly: list[tuple[float, float]]) -> tuple[tuple[float, float], tuple[float, float]]:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        return ((min(xs), min(ys)), (max(xs), max(ys)))

    rooms = [
        RoomSpec(
            room_id="south_foyer",
            room_type="lobby",
            bounds_xy=_b(poly_south),
            polygon=poly_south,
            floor_index=0,
            elevation_z=0.0,
            ceiling_height=3.2,
            floor_material="default/concrete",
            wall_material="default/plaster",
        ),
        RoomSpec(
            room_id="se_wing",
            room_type="office",
            bounds_xy=_b(poly_se),
            polygon=poly_se,
            floor_index=0,
            elevation_z=0.0,
            ceiling_height=3.2,
            floor_material="default/concrete",
            wall_material="default/plaster",
            attributes={
                # Transparent glass partition strictly on the 58.4° diagonal wall (6.8,3.6)->(8.4,6.2)
                "glass_partitions": [
                    {
                        "center_xy": [7.6, 4.9],
                        "width_m": 1.5,
                        "height_m": 2.1,
                        "sill_m": 0.3,
                    }
                ]
            },
        ),
        RoomSpec(
            room_id="nw_atrium",
            room_type="lobby",
            bounds_xy=_b(poly_nw),
            polygon=poly_nw,
            floor_index=0,
            elevation_z=0.0,
            ceiling_height=3.2,
            floor_material="default/concrete",
            wall_material="default/plaster",
        ),
        RoomSpec(
            room_id="ne_bay",
            room_type="storage",
            bounds_xy=_b(poly_ne),
            polygon=poly_ne,
            floor_index=0,
            elevation_z=0.0,
            ceiling_height=3.2,
            floor_material="default/concrete",
            wall_material="default/concrete",
        ),
    ]

    openings = [
        OpeningSpec(
            opening_id="door_south_nw",
            connects=("south_foyer", "nw_atrium"),
            center_xy=(2.4, 3.6),
            width_m=1.4,
            height_m=2.2,
            door_mode="open",
        ),
        # Actuable hinged door on 119.05° / -60.95° oblique wall (8.8,0.0)->(6.8,3.6)
        OpeningSpec(
            opening_id="door_oblique_se",
            connects=("south_foyer", "se_wing"),
            center_xy=(7.8, 1.8),
            width_m=1.15,
            height_m=2.15,
            door_mode="closed_pushable",
            initial_angle_deg=0.0,
        ),
        OpeningSpec(
            opening_id="door_nw_ne",
            connects=("nw_atrium", "ne_bay"),
            center_xy=(8.4, 8.6),
            width_m=1.25,
            height_m=2.2,
            door_mode="ajar",
            initial_angle_deg=55.0,
        ),
    ]

    props: list[PropSpec] = [
        # Three cylindrical structural pillars
        PropSpec(
            prop_id="pillar_south_w",
            category="pillar",
            room_id="south_foyer",
            placement="explicit",
            pose_xyz_yaw=(3.8, 1.8, 0.0, 0.0),
            physics_mode="static",
            attributes={"procedural": True, "shape": "cylinder", "size_xyz": [0.42, 0.42, 3.18], "material_hint": "concrete_pillar"},
        ),
        PropSpec(
            prop_id="pillar_south_e",
            category="pillar",
            room_id="south_foyer",
            placement="explicit",
            pose_xyz_yaw=(6.1, 1.7, 0.0, 0.0),
            physics_mode="static",
            attributes={"procedural": True, "shape": "cylinder", "size_xyz": [0.42, 0.42, 3.18], "material_hint": "concrete_pillar"},
        ),
        PropSpec(
            prop_id="pillar_nw_mid",
            category="pillar",
            room_id="nw_atrium",
            placement="explicit",
            pose_xyz_yaw=(5.2, 5.4, 0.0, 0.0),
            physics_mode="static",
            attributes={"procedural": True, "shape": "cylinder", "size_xyz": [0.42, 0.42, 3.18], "material_hint": "concrete_pillar"},
        ),
        # Cabinet tucked along the sloped 18° NW exterior wall
        PropSpec(
            prop_id="cabinet_nw_wall",
            category="cabinet",
            room_id="nw_atrium",
            placement="explicit",
            pose_xyz_yaw=(1.35, 8.65, 0.0, math.atan2(-5.2, 1.7)),
            physics_mode="static",
            attributes={"procedural": True, "size_xyz": [1.05, 0.52, 1.15], "material_hint": "cocoa"},
        ),
        # Small blue crate inside SE wing
        PropSpec(
            prop_id="crate_se_01",
            category="cardboard_box",
            room_id="se_wing",
            placement="explicit",
            pose_xyz_yaw=(9.8, 3.2, 0.0, 0.42),
            physics_mode="dynamic_pushable",
            mass_kg=8.0,
            attributes={"procedural": True, "size_xyz": [0.55, 0.55, 0.52], "material_hint": "denim"},
        ),
    ]

    spec = WorldSpec(
        meta=WorldMeta(
            world_id="oblique_disaster_bench",
            schema_version="0.3.0",
            theme="office_lab",
            seed=9501,
            num_floors=1,
        ),
        structure=StructureSpec(rooms=rooms, openings=openings),
        props=props,
    )

    if not with_disasters:
        return spec

    # Add two Voronoi rubble piles (NW atrium + NE bay)
    for tag, rid, b_xy, sd in (
        ("nw", "nw_atrium", ((3.2, 7.0), (5.0, 8.8)), 701),
        ("ne", "ne_bay", ((9.4, 6.9), (11.2, 8.7)), 702),
    ):
        chunks = generate_voronoi_slab_chunks(b_xy, num_chunks=7, thickness_m=0.22, seed=sd)
        for ci, ch in enumerate(chunks):
            cx, cy = ch["center_xy"]
            spec.props.append(
                PropSpec(
                    prop_id=f"rubble_{tag}_{ci:02d}",
                    category="rubble",
                    room_id=rid,
                    placement="explicit",
                    pose_xyz_yaw=(cx, cy, 0.05 + (ci % 2) * 0.24, (ci * 0.47) % math.pi),
                    physics_mode="dynamic_pushable",
                    mass_kg=max(2.0, min(16.0, float(ch["mass_kg"]))),
                    attributes={
                        "procedural": True,
                        "material_hint": "concrete_rubble",
                        "size_xyz": list(ch["size_xyz"]),
                        "voronoi_poly_xy": [list(p) for p in ch["local_poly_xy"]],
                        "tilt_deg": [round(-12.0 + 4.0 * (ci % 6), 1), round(-8.0 + 3.0 * (ci % 5), 1)],
                        "allow_overlap": True,
                    },
                )
            )

    # Free-form organic curved shallow flood puddle winding across nw_atrium and se_wing
    puddle_poly = [
        (0.4, 4.1),
        (2.4, 3.85),
        (4.6, 4.25),
        (6.4, 3.95),
        (8.6, 3.3),
        (10.8, 2.55),
        (11.6, 3.6),
        (11.4, 5.4),
        (9.2, 5.75),
        (6.8, 6.2),
        (4.2, 6.7),
        (1.8, 7.6),
        (0.35, 7.2),
    ]
    pxs = [p[0] for p in puddle_poly]
    pys = [p[1] for p in puddle_poly]
    spec.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id="curved_flood_puddle_01",
            channel="flood_water",
            floor_index=0,
            host_unit_id="nw_atrium",
            bounds_xyz=((min(pxs), min(pys), -0.05), (max(pxs), max(pys), 0.35)),
            polygon_xy=puddle_poly,
            params={
                "water_depth_m": 0.065,
                "water_surface_z_m": 0.065,
                "drag_coeff": 1.6,
                "friction_static": 0.22,
                "friction_dynamic": 0.16,
                "freeform_puddle": True,
            },
        )
    )

    # Add tilted red bridging fallen beam across nw_atrium + oblique wall breach in se_wing
    damaged, _plan = plan_causal_disaster(
        spec,
        [
            DisasterEventSpec(
                event_id="red_girder_01",
                kind="fallen_beam",
                target_room_id="nw_atrium",
                seed=9502,
                params={
                    "start_xyz": [5.1, 7.1, 1.22],
                    "end_xyz": [8.35, 6.45, 0.94],
                    "width_m": 0.30,
                    "height_m": 0.24,
                    "material_hint": "steel_red",
                    "dynamic": False,
                    "wall_support_embed": True,
                    "allowed_wall_embed_m": 0.07,
                },
            ),
            DisasterEventSpec(
                event_id="se_wall_breach_01",
                kind="wall_breach",
                target_room_id="se_wing",
                seed=9503,
            ),
        ],
        branch_suffix="collapsed",
    )
    return damaged


def _usd_mesh_triangles_world(prim: Usd.Prim) -> list[tuple[Gf.Vec3d, Gf.Vec3d, Gf.Vec3d]]:
    """Independently read world-space triangles directly from a UsdGeom.Mesh prim or Xform subtree."""
    tris: list[tuple[Gf.Vec3d, Gf.Vec3d, Gf.Vec3d]] = []
    for p in Usd.PrimRange(prim):
        if not p.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(p)
        pts = mesh.GetPointsAttr().Get()
        fvc = mesh.GetFaceVertexCountsAttr().Get()
        fvi = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not fvc or not fvi:
            continue
        xf = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        wpts = [xf.Transform(Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2]))) for pt in pts]
        off = 0
        for cnt in fvc:
            idxs = fvi[off : off + cnt]
            off += cnt
            if cnt < 3:
                continue
            p0 = wpts[idxs[0]]
            for k in range(1, cnt - 1):
                tris.append((p0, wpts[idxs[k]], wpts[idxs[k + 1]]))
    return tris


def _ray_triangle_intersect(
    orig: Gf.Vec3d,
    direction: Gf.Vec3d,
    v0: Gf.Vec3d,
    v1: Gf.Vec3d,
    v2: Gf.Vec3d,
) -> float | None:
    """Möller-Trumbore ray-triangle intersection returning hit distance `t >= 0`, or None."""
    eps = 1e-8
    e1 = v1 - v0
    e2 = v2 - v0
    h = direction ^ e2
    a = e1 * h
    if -eps < a < eps:
        return None
    f = 1.0 / a
    s = orig - v0
    u = f * (s * h)
    if u < -1e-6 or u > 1.0 + 1e-6:
        return None
    q = s ^ e1
    v = f * (direction * q)
    if v < -1e-6 or u + v > 1.0 + 1e-6:
        return None
    t = f * (e2 * q)
    return t if t >= 0.0 else None


def _ray_hits_mesh(
    prim: Usd.Prim,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
) -> list[float]:
    """Return sorted fractional hit parameters `t in [0, 1]` along segment `p0 -> p1`."""
    orig = Gf.Vec3d(*p0)
    delta = Gf.Vec3d(*p1) - orig
    seg_len = delta.GetLength()
    if seg_len < 1e-7:
        return []
    d_hat = delta / seg_len
    hits: list[float] = []
    for v0, v1, v2 in _usd_mesh_triangles_world(prim):
        t = _ray_triangle_intersect(orig, d_hat, v0, v1, v2)
        if t is not None and 0.0 <= t <= seg_len:
            hits.append(t / seg_len)
    hits.sort()
    return hits


def _mesh_volume_world(prim: Usd.Prim) -> float:
    """Compute signed tetrahedral volume of a closed world-space UsdGeom.Mesh."""
    vol = 0.0
    for v0, v1, v2 in _usd_mesh_triangles_world(prim):
        vol += (v0 * (v1 ^ v2)) / 6.0
    return abs(vol)


def test_v1_v2_v3_v4_v6_golden_oblique_benchmark_independent_usd(tmp_path: Path) -> None:
    """Independent re-opened disk-USD truth audit for V1 (floors), V2 (oblique walls & apertures),
    V3 (oblique hinged door + smoke coupling), V4 (tilted beam OBB clearance), and V6 (curved puddle).
    """
    spec = build_oblique_disaster_benchmark(with_disasters=True)
    out_dir = tmp_path / "oblique_bench"
    compile_indoor_world(spec, AssetRegistry([]), out_dir)

    rep = audit(out_dir)
    assert rep["passed"], f"audit failed: {rep}"

    stage = Usd.Stage.Open(str(out_dir / "world.usda"))
    assert stage is not None

    # --- V1: Floor triangle area vs analytic Shoelace + 200-point vertical ray test ---
    for rm in spec.structure.rooms:
        fl_prim = stage.GetPrimAtPath(f"/World/Architecture/Room_{rm.room_id}/Floor")
        assert fl_prim and fl_prim.IsValid()
        tris = _usd_mesh_triangles_world(fl_prim)
        top_area = sum(
            0.5 * abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]))
            for v0, v1, v2 in tris
            if abs(v0[2] - rm.elevation_z) < 1e-3
            and abs(v1[2] - rm.elevation_z) < 1e-3
            and abs(v2[2] - rm.elevation_z) < 1e-3
        )
        expected = polygon_area(rm.polygon) if rm.polygon else (
            (rm.bounds_xy[1][0] - rm.bounds_xy[0][0]) * (rm.bounds_xy[1][1] - rm.bounds_xy[0][1])
        )
        assert abs(top_area - expected) / max(1e-6, expected) < 1e-3, (rm.room_id, top_area, expected)

    # Vertical ray test across the chamfered 7-gon envelope
    outer_7gon = [(1.5, 0.0), (9.5, 0.0), (12.0, 2.5), (12.0, 10.5), (5.2, 10.5), (0.0, 8.8), (0.0, 1.5)]
    floor_prims = [
        stage.GetPrimAtPath(f"/World/Architecture/Room_{rm.room_id}/Floor")
        for rm in spec.structure.rooms
    ]
    inside_hits = inside_total = outside_hits = outside_total = 0
    for ix in range(0, 22):
        for iy in range(0, 12):
            px, py = -0.25 + ix * 0.60, -0.25 + iy * 0.98
            # Skip points right on an edge
            if any(
                abs((px - a[0]) * (b[1] - a[1]) - (py - a[1]) * (b[0] - a[0])) / max(1e-6, math.hypot(b[0] - a[0], b[1] - a[1])) < 0.08
                for a, b in zip(outer_7gon, outer_7gon[1:] + outer_7gon[:1])
            ):
                continue
            hit_any = any(
                _ray_hits_mesh(fp, (px, py, 1.0), (px, py, -0.5))
                for fp in floor_prims
            )
            if contains(outer_7gon, px, py):
                inside_total += 1
                inside_hits += int(hit_any)
            else:
                outside_total += 1
                outside_hits += int(hit_any)
    assert inside_total > 100 and inside_hits == inside_total, (inside_hits, inside_total)
    assert outside_total > 10 and outside_hits == 0, (outside_hits, outside_total)

    # --- V2: Oblique wall deduplication & aperture raycast ---
    wall_prims = [
        p
        for p in stage.Traverse()
        if p.GetName().startswith("Wall_") and p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    # Ray straight through oblique door center (7.8, 1.8) perpendicular to (8.8,0)->(6.8,3.6) must hit 0 walls
    n_oblique = (3.6 / math.hypot(2.0, 3.6), 2.0 / math.hypot(2.0, 3.6))
    p_a = (7.8 - 0.6 * n_oblique[0], 1.8 - 0.6 * n_oblique[1], 1.1)
    p_b = (7.8 + 0.6 * n_oblique[0], 1.8 + 0.6 * n_oblique[1], 1.1)
    assert not any(_ray_hits_mesh(wp, p_a, p_b) for wp in wall_prims), "Oblique doorway blocked by wall collider!"

    # Ray through solid SW 45° chamfer wall at (0.75, 0.75) MUST hit exactly 1 wall
    chamf_hits = [wp.GetName() for wp in wall_prims if _ray_hits_mesh(wp, (0.2, 0.2, 1.2), (1.3, 1.3, 1.2))]
    assert len(chamf_hits) == 1, f"Expected 1 chamfer wall hit, got {chamf_hits}"

    # Ray through oblique glass partition at (7.6, 4.9) hits 0 Wall_* colliders and 1 GlassPartition Pane
    g_n = (2.6 / math.hypot(1.6, 2.6), -1.6 / math.hypot(1.6, 2.6))
    gp0 = (7.6 - 0.5 * g_n[0], 4.9 - 0.5 * g_n[1], 1.2)
    gp1 = (7.6 + 0.5 * g_n[0], 4.9 + 0.5 * g_n[1], 1.2)
    assert not any(_ray_hits_mesh(wp, gp0, gp1) for wp in wall_prims), "Oblique glass aperture blocked by wall!"
    pane_prim = stage.GetPrimAtPath("/World/Architecture/Room_se_wing/GlassPartition_0/Pane")
    assert pane_prim and pane_prim.IsValid() and _ray_hits_mesh(pane_prim, gp0, gp1)

    # --- V3: Oblique hinged door collinearity, actuation & smoke diffusion ---
    door_prim = stage.GetPrimAtPath("/World/Architecture/Door_door_oblique_se")
    hinge_prim = stage.GetPrimAtPath("/World/Architecture/Door_door_oblique_se_hinge")
    assert door_prim.IsValid() and hinge_prim.IsValid()
    expected_yaw_deg = math.degrees(math.atan2(-3.6, 2.0))  # canonical tangent in (-90, 90]
    closed_deg = float(door_prim.GetCustomDataByKey("closed_yaw_deg"))
    assert abs(closed_deg - expected_yaw_deg) < 0.05, (closed_deg, expected_yaw_deg)
    # Check closed door vertices lie strictly on the oblique wall line (within half door thickness 0.03 m)
    tx_d, ty_d = math.cos(math.radians(expected_yaw_deg)), math.sin(math.radians(expected_yaw_deg))
    nx_d, ny_d = -ty_d, tx_d
    d_line = nx_d * 7.8 + ny_d * 1.8
    # Check closed door leaf mesh vertices (excluding protruding Handle child) lie flush on the oblique wall line
    mesh_leaf = UsdGeom.Mesh(door_prim)
    xf_leaf = UsdGeom.Xformable(door_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    for lp in mesh_leaf.GetPointsAttr().Get():
        v = xf_leaf.Transform(Gf.Vec3d(float(lp[0]), float(lp[1]), float(lp[2])))
        perp = abs(nx_d * v[0] + ny_d * v[1] - d_line)
        assert perp <= 0.026, f"Closed oblique door leaf misaligned from wall: perp={perp}"

    # Drive oblique door to 60° and verify separated target vs geometric measured state (V02)
    bs = BehaviorEngine(spec)
    assert bs.set_door_angle_usd(stage, "door_oblique_se", 60.0)
    st_map = bs.measure_door_states_usd(stage)
    assert "door_oblique_se" in st_map
    assert abs(float(st_map["door_oblique_se"]["target_deg"]) - 60.0) < 0.5, st_map["door_oblique_se"]
    assert abs(float(st_map["door_oblique_se"]["measured_deg"]) - 0.0) < 0.5, st_map["door_oblique_se"]
    assert st_map["door_oblique_se"]["source"] == "geometry"
    assert not st_map["door_oblique_se"]["locked"]
    raw_geom_map = bs.measure_door_angles_usd(stage, allow_drive_target_fallback=False)
    assert abs(raw_geom_map["door_oblique_se"] - 0.0) < 0.5, raw_geom_map

    # Smoke diffusion across the oblique hinged door (0° sealed vs 75° open)
    smoke_spec = build_oblique_disaster_benchmark(with_disasters=False)
    smoke_spec.disturbances.spatial_fields.append(
        SpatialFieldSpec(
            field_id="smoke_src_se",
            channel="smoke_diffusion",
            floor_index=0,
            host_unit_id="se_wing",
            bounds_xyz=((6.8, 0.0, 0.0), (12.0, 6.2, 3.2)),
            params={"source_density": 1.0},
        )
    )
    eng_closed = SpatialFieldEngine(smoke_spec)
    eng_open = SpatialFieldEngine(smoke_spec)
    for step_i in range(1, 31):
        eng_closed.step_smoke_diffusion(step_i * 0.5, door_angles_deg={"door_oblique_se": 0.0})
        eng_open.step_smoke_diffusion(step_i * 0.5, door_angles_deg={"door_oblique_se": 75.0})
    assert eng_open.room_smoke_density["south_foyer"] > eng_closed.room_smoke_density["south_foyer"] * 3.0

    # --- V4: Tilted red fallen beam OBB slicing vs independent USD raycast ---
    q = OfflineWorldQuery(out_dir)
    beam_gt = next(o for o in q.manifest.objects if o.category == "structural_beam")
    assert "compiled_matrix" in beam_gt.attributes
    assert "local_bounds" in beam_gt.attributes
    beam_prim = stage.GetPrimAtPath(beam_gt.prim_path)
    # Check beam 3D end-face centers in USD match requested start_xyz / end_xyz within <= 1 mm
    beam_xf = UsdGeom.Xformable(beam_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    lb_beam = beam_gt.attributes["local_bounds"]
    lx_lo, lx_hi = float(lb_beam[0][0]), float(lb_beam[1][0])
    ly_mid = 0.5 * (float(lb_beam[0][1]) + float(lb_beam[1][1]))
    lz_mid = 0.5 * (float(lb_beam[0][2]) + float(lb_beam[1][2]))
    end_lo = beam_xf.Transform(Gf.Vec3d(lx_lo, ly_mid, lz_mid))
    end_hi = beam_xf.Transform(Gf.Vec3d(lx_hi, ly_mid, lz_mid))
    req_s, req_e = (5.1, 7.1, 1.22), (8.35, 6.45, 0.94)
    d_direct = max(math.dist(end_lo, req_s), math.dist(end_hi, req_e))
    d_swapped = max(math.dist(end_lo, req_e), math.dist(end_hi, req_s))
    assert min(d_direct, d_swapped) <= 1e-3, (end_lo, end_hi, req_s, req_e)
    mid_x, mid_y = 0.5 * (5.1 + 8.35), 0.5 * (7.1 + 6.45)  # (6.725, 6.775)
    up_hits = _ray_hits_mesh(beam_prim, (mid_x, mid_y, 0.0), (mid_x, mid_y, 2.5))
    assert up_hits, "Upward ray beneath beam midpoint should hit beam underside!"
    usd_beam_bot_z = up_hits[0] * 2.5
    tier, hits_ids, free_hr = classify_point_3d(mid_x, mid_y, 0.0, q.manifest.objects, radius_m=0.18)
    assert tier == "low_clearance", (tier, hits_ids, free_hr)
    assert beam_gt.object_id in hits_ids
    assert abs(free_hr - usd_beam_bot_z) < 0.03, (free_hr, usd_beam_bot_z)

    # Grounded pillar MUST be blocked
    tier_pil, _, _ = classify_point_3d(3.8, 1.8, 0.0, q.manifest.objects, radius_m=0.18)
    assert tier_pil == "blocked"

    # --- V6: Cross-room freeform curved flood puddle USD area & WorldEnv wet/dry parity ---
    puddle_field = next(f for f in spec.disturbances.spatial_fields if f.field_id == "curved_flood_puddle_01")
    water_prim = stage.GetPrimAtPath("/World/Disturbances/WaterSurfaces/curved_flood_puddle_01")
    assert water_prim and water_prim.IsValid()
    w_tris = _usd_mesh_triangles_world(water_prim)
    w_top_area = sum(
        0.5 * abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]))
        for v0, v1, v2 in w_tris
        if abs(v0[2] - 0.065) < 1e-3 and abs(v1[2] - 0.065) < 1e-3 and abs(v2[2] - 0.065) < 1e-3
    )
    expected_puddle_area = polygon_area(puddle_field.polygon_xy)
    assert abs(w_top_area - expected_puddle_area) / expected_puddle_area < 1e-3, (w_top_area, expected_puddle_area)

    env = WorldEnv(out_dir)
    env.load(stage_only=True)
    try:
        # Wet point inside puddle in nw_atrium AND wet point inside puddle in se_wing
        wet_nw = env.query_floor_surface_and_water((4.0, 5.2, 1.4), floor_index=0)
        wet_se = env.query_floor_surface_and_water((10.0, 4.2, 1.4), floor_index=0)
        # Dry point inside the EXACT SAME room nw_atrium (outside curved puddle) & dry south_foyer
        dry_nw = env.query_floor_surface_and_water((5.5, 9.6, 1.4), floor_index=0)
        dry_south = env.query_floor_surface_and_water((4.5, 1.2, 1.4), floor_index=0)
        assert wet_nw["flooded"] and abs(wet_nw["water_depth_m"] - 0.065) < 1e-4 and wet_nw["friction_static"] <= 0.25
        assert wet_se["flooded"] and abs(wet_se["water_depth_m"] - 0.065) < 1e-4
        assert not dry_nw["flooded"] and dry_nw["water_depth_m"] == 0.0 and dry_nw["friction_static"] >= 1.9
        assert not dry_south["flooded"] and dry_south["water_depth_m"] == 0.0
    finally:
        env.close()


def test_v5_oblique_wall_breach_volume_rubble_path_and_visibility(tmp_path: Path) -> None:
    """V5: Breaching a solid oblique shared wall removes exact USD wall volume, spawns 100% rubble inside
    the oblique polygon, and opens BOTH `query_path_3d` AND `query_visibility` across the oblique wall.
    """
    poly_a = [(0.0, 0.0), (5.5, 0.0), (8.5, 5.0), (0.0, 5.0)]
    poly_b = [(5.5, 0.0), (11.0, 0.0), (11.0, 5.0), (8.5, 5.0)]
    intact = WorldSpec(
        meta=WorldMeta(world_id="oblique_breach_intact", schema_version="0.3.0", theme="office_lab", seed=51),
        structure=StructureSpec(
            rooms=[
                RoomSpec(room_id="west_oblique", room_type="lobby", bounds_xy=((0.0, 0.0), (8.5, 5.0)), polygon=poly_a),
                RoomSpec(room_id="east_oblique", room_type="office", bounds_xy=((5.5, 0.0), (11.0, 5.0)), polygon=poly_b),
            ],
            openings=[],
        ),
        props=[
            PropSpec(
                prop_id="target_crate_east",
                category="cardboard_box",
                room_id="east_oblique",
                placement="explicit",
                pose_xyz_yaw=(9.8, 2.5, 0.0, 0.0),
                physics_mode="static",
                attributes={"procedural": True, "size_xyz": [0.6, 0.6, 1.9]},
            )
        ],
    )
    damaged, plan = plan_causal_disaster(
        intact,
        [DisasterEventSpec(event_id="oblique_wb", kind="wall_breach", target_room_id="west_oblique", seed=77)],
        branch_suffix="breached",
    )
    intact_dir = tmp_path / "intact"
    damaged_dir = tmp_path / "damaged"
    compile_indoor_world(intact, AssetRegistry([]), intact_dir)
    compile_indoor_world(damaged, AssetRegistry([]), damaged_dir)

    assert audit(intact_dir)["passed"]
    assert audit(damaged_dir)["passed"]

    # Check exact USD wall volume removed matches structural_changes record
    def _total_wall_vol(world_dir: Path) -> float:
        st = Usd.Stage.Open(str(world_dir / "world.usda"))
        return sum(
            _mesh_volume_world(p)
            for p in st.Traverse()
            if p.GetName().startswith("Wall_") and p.HasAPI(UsdPhysics.CollisionAPI)
        )

    sc = next(c for c in plan["structural_changes"] if c["kind"] == "wall_breach")
    assert isinstance(sc["wall_gap"], dict) and "p0" in sc["wall_gap"]
    assert sc["neighbor_room_id"] == "east_oblique"
    usd_diff = _total_wall_vol(intact_dir) - _total_wall_vol(damaged_dir)
    assert abs(usd_diff - float(sc["removed_volume_m3"])) < 1e-3, (usd_diff, sc["removed_volume_m3"])

    # Every wall breach rubble prop must lie strictly inside poly_a
    rubble_props = [p for p in damaged.props if p.prop_id.startswith("wall_rubble_")]
    assert len(rubble_props) >= 4
    for rp in rubble_props:
        assert contains(poly_a, rp.pose_xyz_yaw[0], rp.pose_xyz_yaw[1]), rp.pose_xyz_yaw

    # Path and visibility across the shared oblique wall: blocked intact -> open after breach!
    q_intact = OfflineWorldQuery(intact_dir)
    q_damaged = OfflineWorldQuery(damaged_dir)
    path_before = query_path_3d(q_intact.spec, q_intact.manifest, (2.5, 2.5), (9.0, 2.5), floor_index=0)
    path_after = query_path_3d(q_damaged.spec, q_damaged.manifest, (2.5, 2.5), (9.0, 2.5), floor_index=0)
    assert path_before["min_required_tier"] == "blocked", path_before
    assert path_after["min_required_tier"] != "blocked", path_after

    # Line-of-sight through breach center from west room toward target_crate_east
    gp0, gp1 = sc["wall_gap"]["p0"], sc["wall_gap"]["p1"]
    mid_x, mid_y = 0.5 * (gp0[0] + gp1[0]), 0.5 * (gp0[1] + gp1[1])
    # Place camera in west room collinear with breach midpoint and target crate
    vx, vy = mid_x - 9.8, mid_y - 2.5
    vlen = math.hypot(vx, vy)
    cam_x, cam_y = mid_x + (vx / vlen) * 2.5, mid_y + (vy / vlen) * 2.5
    vis_before = q_intact.query_visibility((cam_x, cam_y, 1.65), (9.8, 2.5, 1.45))
    vis_after = q_damaged.query_visibility((cam_x, cam_y, 1.65), (9.8, 2.5, 1.45))
    ids_before = set(vis_before["visible_object_ids"])
    ids_after = set(vis_after["visible_object_ids"])
    assert "target_crate_east" not in ids_before
    assert any(h.startswith("arch:wall:") for h in vis_before["occluded_by"].get("target_crate_east", []))
    assert "target_crate_east" in ids_after
    assert not any(h.startswith("arch:wall:") for h in vis_after["occluded_by"].get("target_crate_east", []))


def test_v7_random_collapse_sampler_diversity_and_validity(tmp_path: Path) -> None:
    """V7: 5 distinct seeds produce 5 distinct, valid, audit-passing random collapse variants."""
    base = build_oblique_disaster_benchmark(with_disasters=False)
    fingerprints: set[tuple[Any, ...]] = set()
    for sd in (101, 202, 303, 404, 505):
        events, summary = sample_random_collapse_plan(
            base, seed=sd, severity=0.80, include_flood=True, include_fallen_beam=True
        )
        assert len(events) >= 4
        assert "fallen_beam" in summary["kinds"]
        collapsed, _plan = plan_causal_disaster(base, events, branch_suffix=f"rand_{sd}")
        # Validate every room polygon stays valid and non-overlapping
        for rm in collapsed.structure.rooms:
            if rm.polygon:
                check_polygon(rm.polygon)
        out_dir = tmp_path / f"rand_{sd}"
        compile_indoor_world(collapsed, AssetRegistry([]), out_dir)
        assert audit(out_dir)["passed"]
        fp = (
            tuple(summary["kinds"]),
            tuple(summary["affected_rooms"]),
            len(collapsed.props),
            tuple(sorted(p.pose_xyz_yaw[:2] for p in collapsed.props if p.category == "structural_beam")),
        )
        fingerprints.add(fp)
    assert len(fingerprints) == 5, f"Expected 5 distinct random collapse variants, got {len(fingerprints)}"
    # Same-seed determinism check
    ev_a, sum_a = sample_random_collapse_plan(base, seed=101, severity=0.80, include_flood=True, include_fallen_beam=True)
    ev_b, sum_b = sample_random_collapse_plan(base, seed=101, severity=0.80, include_flood=True, include_fallen_beam=True)
    assert [e.model_dump() for e in ev_a] == [e.model_dump() for e in ev_b]
    assert sum_a == sum_b


def test_v8_cad_json_oblique_import_preserves_angles_and_connects(tmp_path: Path) -> None:
    """V8: Importing an oblique floorplan JSON preserves 30°/45° angles (< 0.5° drift),
    synthesizes doors on shared oblique walls, and passes USD compilation + audit.
    """
    raw_json = {
        "building_id": "oblique_cad_test",
        "theme": "office_lab",
        "ceiling_height_m": 3.2,
        "floors": [
            {
                "floor_index": 0,
                "rooms": [
                    {
                        "id": "r_west",
                        "role": "lobby",
                        "polygon": [[1.5, 0.0], [6.5, 0.0], [9.5, 3.0], [9.5, 6.0], [0.0, 6.0], [0.0, 1.5]],
                    },
                    {
                        "id": "r_east",
                        "role": "open_office",
                        "polygon": [[6.52, 0.01], [11.5, 0.0], [11.5, 6.0], [9.48, 6.0], [9.51, 3.02]],
                    },
                ],
                "doors": [],  # Intentionally omitted — must auto-connect across shared 45° diagonal wall!
            }
        ],
    }
    spec, report = import_building_json(raw_json, furnish=True, seed=8801, snap_tol_m=0.08)
    assert report["repair_report"]["ok"], report
    assert len(spec.structure.openings) >= 1, "Expected auto-connected doorway across shared oblique wall!"
    rm_w = next(r for r in spec.structure.rooms if r.room_id == "r_west")
    rm_e = next(r for r in spec.structure.rooms if r.room_id == "r_east")
    assert not is_axis_aligned(rm_w.polygon)
    assert not polygons_overlap(rm_w.polygon, rm_e.polygon)

    # Check the 45° chamfer edge preserved within < 0.5°
    chamfer_angles = [
        math.degrees(math.atan2(abs(b[1] - a[1]), abs(b[0] - a[0])))
        for a, b in zip(rm_w.polygon, rm_w.polygon[1:] + rm_w.polygon[:1])
        if abs(b[0] - a[0]) > 0.2 and abs(b[1] - a[1]) > 0.2
    ]
    assert any(abs(ang - 45.0) < 0.5 for ang in chamfer_angles), chamfer_angles

    out_dir = tmp_path / "cad_oblique"
    compile_indoor_world(spec, AssetRegistry([]), out_dir)
    assert audit(out_dir)["passed"]
    from sillage.worldgen.navigation.traversability3d import compute_safe_spawns_for_room

    q = OfflineWorldQuery(out_dir)
    sp_w = compute_safe_spawns_for_room(q.spec, rm_w, floor_objs=q.manifest.objects, max_spawns=1)
    sp_e = compute_safe_spawns_for_room(q.spec, rm_e, floor_objs=q.manifest.objects, max_spawns=1)
    assert sp_w and sp_e, (sp_w, sp_e)
    p = query_path_3d(q.spec, q.manifest, (sp_w[0][0], sp_w[0][1]), (sp_e[0][0], sp_e[0][1]), floor_index=0)
    assert p["min_required_tier"] != "blocked", f"Oblique CAD imported rooms not navigable: {p}"
