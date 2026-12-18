"""Pure-Python offline world & before/after causal diff query API (no Isaac Sim / pxr required)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sillage.specs.manifest import ObjectGroundTruth, WorldManifest
from sillage.specs.structure import contains
from sillage.specs.world_spec import WorldSpec
from sillage.worldgen.compiler.geometry import outline
from sillage.worldgen.navigation.traversability3d import (
    analyze_multifloor_connectivity,
    build_floor_traversability_grid,
    classify_point_3d,
    measure_void_pockets,
    point_in_floor_cutout,
    query_path_3d,
)


def _aabb_center(o: ObjectGroundTruth) -> tuple[float, float, float]:
    return (
        0.5 * (o.aabb_min[0] + o.aabb_max[0]),
        0.5 * (o.aabb_min[1] + o.aabb_max[1]),
        0.5 * (o.aabb_min[2] + o.aabb_max[2]),
    )


def _quat_angle_deg(qa: tuple[float, ...], qb: tuple[float, ...]) -> float:
    """Minimal geodesic rotation angle in degrees between two quaternions (handling q == -q)."""
    na = math.sqrt(sum(float(v) * float(v) for v in qa))
    nb = math.sqrt(sum(float(v) * float(v) for v in qb))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    dot = abs(sum((float(x) / na) * (float(y) / nb) for x, y in zip(qa, qb)))
    dot = min(1.0, max(0.0, dot))
    return round(math.degrees(2.0 * math.acos(dot)), 2)


def _is_buried(obj: ObjectGroundTruth, others: list[ObjectGroundTruth]) -> list[str]:
    """Detect larger debris/fallen objects resting directly above `obj`."""
    cx, cy, _ = _aabb_center(obj)
    top_z = obj.aabb_max[2]
    covering = []
    for o in others:
        if o.object_id == obj.object_id or o.attributes.get("visual_only"):
            continue
        if o.category in ("ceiling_tile", "slab_debris", "rubble", "brick_fragment", "bookshelf", "shelf", "panel"):
            if (
                o.aabb_min[0] <= cx <= o.aabb_max[0]
                and o.aabb_min[1] <= cy <= o.aabb_max[1]
                and o.aabb_max[2] > top_z + 0.04
                and o.aabb_min[2] <= top_z + 0.35
            ):
                covering.append(o.object_id)
    return covering


class OfflineWorldQuery:
    """Query compiled worlds offline using only `source_spec.yaml` + `world_manifest.json`."""

    def __init__(self, world_dir: str | Path) -> None:
        self.world_dir = Path(world_dir)
        spec_path = self.world_dir / "source_spec.yaml"
        if not spec_path.exists():
            spec_path = self.world_dir / "world_spec.yaml"
        self.spec = WorldSpec.from_yaml(spec_path)
        self.manifest = WorldManifest.load(self.world_dir / "world_manifest.json")
        self.objects_by_id = {o.object_id: o for o in self.manifest.objects}
        self.rooms_by_id = {r.room_id: r for r in self.spec.structure.rooms}
        causal_path = self.world_dir / "causal_damage_manifest.json"
        self.causal_manifest = (
            json.loads(causal_path.read_text(encoding="utf-8")) if causal_path.exists() else None
        )
        self._floor_grids: dict[tuple[int, float, float, int], dict[str, Any]] = {}
        self._state_version: int = 0

    def invalidate_cache(self) -> None:
        self._state_version += 1
        self._floor_grids.clear()

    def room_at(self, x: float, y: float, z: float = 0.0) -> str | None:
        best = None
        for r in self.spec.structure.rooms:
            if not (r.elevation_z - 0.15 <= z <= r.elevation_z + r.ceiling_height + 0.15):
                continue
            if contains(outline(r), float(x), float(y)):
                cand = (abs(z - r.elevation_z), r.room_id)
                if best is None or cand < best:
                    best = cand
        return best[1] if best else None

    def floor_grid_3d(
        self,
        floor_index: int = 0,
        resolution_m: float = 0.20,
        *,
        radius_m: float = 0.22,
    ) -> dict[str, Any]:
        key = (int(floor_index), round(float(resolution_m), 6), round(float(radius_m), 6), self._state_version)
        if key not in self._floor_grids:
            self._floor_grids[key] = build_floor_traversability_grid(
                self.spec,
                self.manifest,
                floor_index=floor_index,
                resolution_m=resolution_m,
                radius_m=radius_m,
            )
        return self._floor_grids[key]

    def clearance_at(
        self,
        x: float,
        y: float,
        floor_index: int = 0,
        *,
        radius_m: float = 0.22,
    ) -> dict[str, Any]:
        fl_rooms = [r for r in self.spec.structure.rooms if r.floor_index == floor_index]
        if not fl_rooms:
            raise ValueError(f"Unknown floor_index={floor_index}")
        fz = fl_rooms[0].elevation_z
        rm = next((r for r in fl_rooms if contains(outline(r), float(x), float(y))), None)
        if rm is None:
            return {
                "xyz": [x, y, fz],
                "room_id": None,
                "supported": False,
                "tier": "blocked",
                "free_headroom_m": 0.0,
                "overlapping_objects": ["outside_rooms"],
            }
        if point_in_floor_cutout(self.spec, rm, float(x), float(y), margin_m=0.0):
            return {
                "xyz": [x, y, fz],
                "room_id": rm.room_id,
                "supported": False,
                "tier": "blocked",
                "free_headroom_m": 0.0,
                "overlapping_objects": [f"floor_cutout:{rm.room_id}"],
            }
        ceil_max = max(r.elevation_z + r.ceiling_height for r in fl_rooms)
        fl_objs = [
            o for o in self.manifest.objects if o.aabb_max[2] > fz + 0.02 and o.aabb_min[2] < ceil_max
        ]
        tier, hits, headroom = classify_point_3d(x, y, fz, fl_objs, radius_m=radius_m)
        return {
            "xyz": [x, y, fz],
            "room_id": rm.room_id,
            "supported": True,
            "tier": tier,
            "free_headroom_m": headroom,
            "overlapping_objects": hits,
        }

    def path_3d(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        *,
        floor_index: int = 0,
        resolution_m: float = 0.20,
    ) -> dict[str, Any]:
        grid = self.floor_grid_3d(floor_index=floor_index, resolution_m=resolution_m)
        return query_path_3d(
            self.spec,
            self.manifest,
            start_xy,
            goal_xy,
            floor_index=floor_index,
            resolution_m=resolution_m,
            grid=grid,
        )

    def void_pockets(self, floor_index: int = 0, resolution_m: float = 0.20) -> dict[str, Any]:
        return measure_void_pockets(
            self.spec, self.manifest, floor_index=floor_index, resolution_m=resolution_m
        )

    def summary_3d(self) -> dict[str, Any]:
        floors = {}
        for fl in sorted({r.floor_index for r in self.spec.structure.rooms}):
            g = self.floor_grid_3d(floor_index=fl)
            floors[f"floor_{fl}"] = {
                "floor_z": g["floor_z"],
                "tier_counts": g["tier_counts"],
                "by_room": g["by_room"],
            }
        return {
            "world_id": self.spec.meta.world_id,
            "num_floors": self.spec.meta.num_floors,
            "total_objects": len(self.manifest.objects),
            "floors": floors,
            "multifloor_connectivity": analyze_multifloor_connectivity(
                self.spec, self.manifest, resolution_m=0.25
            ),
        }

    def diff_branches(
        self,
        other: "OfflineWorldQuery | str | Path",
        *,
        resolution_m: float = 0.20,
    ) -> dict[str, Any]:
        """Compare this branch against another counterfactual branch zero-simulation."""
        q_other = other if isinstance(other, OfflineWorldQuery) else OfflineWorldQuery(other)
        return diff_loaded_branches(self, q_other, resolution_m=resolution_m)

    def diff_states(
        self,
        other: "OfflineWorldQuery | str | Path",
        *,
        resolution_m: float = 0.20,
    ) -> dict[str, Any]:
        """Compare this world snapshot against another timepoint snapshot (`T0->T1`, `L1->L2`, `L2->L3`)."""
        q_other = other if isinstance(other, OfflineWorldQuery) else OfflineWorldQuery(other)
        return diff_loaded_worlds(self, q_other, resolution_m=resolution_m)

    def query_reachability(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        *,
        posture: str = "standing",
        floor_index: int = 0,
        resolution_m: float = 0.20,
    ) -> dict[str, Any]:
        """Posture-aware 3D reachability query (`standing`, `step_over`, `crouch`, `quadruped_low`, `prone`, `push`)."""
        res = self.path_3d(start_xy, goal_xy, floor_index=floor_index, resolution_m=resolution_m)
        p = str(posture).lower()
        req = str(res.get("min_required_tier", "blocked"))
        allowed_by_posture = {
            "standing": {"clear"},
            "step_over": {"clear", "step_over"},
            "crouch": {"clear", "step_over", "low_clearance"},
            "quadruped_low": {"clear", "step_over", "low_clearance"},
            "prone": {"clear", "step_over", "low_clearance"},
            "push": {"clear", "step_over", "low_clearance", "pushable_block"},
        }
        allowed = allowed_by_posture.get(p, {"clear"})
        reachable = req in allowed
        return {
            "posture": posture,
            "floor_index": floor_index,
            "start_xy": [round(float(start_xy[0]), 3), round(float(start_xy[1]), 3)],
            "goal_xy": [round(float(goal_xy[0]), 3), round(float(goal_xy[1]), 3)],
            "reachable": reachable,
            "min_required_tier": req,
            "required_tier": req,
            "path_length_m": res.get("path_length_m"),
            "weighted_cost_m": res.get("weighted_cost_m"),
            "path_waypoints": int(res.get("path_waypoints", 0)),
            "blocking_objects": list(res.get("encountered_obstacles", [])),
            "tiers": dict(res.get("tier_counts", {})),
        }

    def query_visibility(
        self,
        cam_pose_xyz: tuple[float, float, float],
        lookat_xyz: tuple[float, float, float],
        *,
        fov_deg: float = 78.0,
        max_range_m: float = 14.0,
    ) -> dict[str, Any]:
        """Offline frustum + line-of-sight occlusion query including floor slabs, ceilings, walls, closed doors & props."""
        cx, cy, cz = [float(v) for v in cam_pose_xyz]
        lx, ly, lz = [float(v) for v in lookat_xyz]
        fx, fy, fz = lx - cx, ly - cy, lz - cz
        fnorm = max(math.sqrt(fx * fx + fy * fy + fz * fz), 1e-6)
        fx, fy, fz = fx / fnorm, fy / fnorm, fz / fnorm
        cos_half_fov = math.cos(math.radians(max(10.0, min(160.0, float(fov_deg))) * 0.5))

        cam_room = self.room_at(cx, cy, cz)
        fields = _room_field_summary(self.spec)
        smoke_d = float(fields.get(cam_room, {}).get("smoke_density", 0.0)) if cam_room else 0.0

        # Precompute architectural planes (floors + ceilings) and room wall segments + openings
        rooms_by_floor: dict[int, list[Any]] = {}
        room_outlines: dict[str, list[tuple[float, float]]] = {}
        wall_segments: list[tuple[str, int, float, float, float, float, float, float]] = []
        for r in self.spec.structure.rooms:
            rooms_by_floor.setdefault(r.floor_index, []).append(r)
            poly = outline(r)
            room_outlines[r.room_id] = poly
            n_v = len(poly)
            z0 = float(r.elevation_z)
            z1 = float(r.elevation_z + r.ceiling_height)
            for i in range(n_v):
                ax, ay = poly[i]
                bx, by = poly[(i + 1) % n_v]
                if math.hypot(bx - ax, by - ay) > 1e-4:
                    wall_segments.append((r.room_id, r.floor_index, z0, z1, float(ax), float(ay), float(bx), float(by)))

        floor_planes: list[tuple[int, float, float]] = []
        for fl, fl_rooms in sorted(rooms_by_floor.items()):
            fl_z = min(float(r.elevation_z) for r in fl_rooms)
            ceil_z = max(float(r.elevation_z + r.ceiling_height) for r in fl_rooms)
            floor_planes.append((fl, fl_z, ceil_z))

        openings_by_floor: dict[int, list[Any]] = {}
        for op in self.spec.structure.openings:
            fl_idx: int | None = None
            for cid in op.connects:
                if cid in self.rooms_by_id:
                    fl_idx = self.rooms_by_id[cid].floor_index
                    break
            if fl_idx is not None:
                openings_by_floor.setdefault(fl_idx, []).append(op)

        def _seg_intersect_2d(
            p0x: float, p0y: float, p1x: float, p1y: float,
            q0x: float, q0y: float, q1x: float, q1y: float,
        ) -> tuple[float, float] | None:
            rx, ry = p1x - p0x, p1y - p0y
            sx, sy = q1x - q0x, q1y - q0y
            denom = rx * sy - ry * sx
            if abs(denom) < 1e-9:
                return None
            qpx, qpy = q0x - p0x, q0y - p0y
            t = (qpx * sy - qpy * sx) / denom
            u = (qpx * ry - qpy * rx) / denom
            if 0.015 < t < 0.985 and -1e-4 <= u <= 1.0 + 1e-4:
                return t, u
            return None

        def _architectural_blockers(
            p0: tuple[float, float, float],
            p1: tuple[float, float, float],
        ) -> list[str]:
            arch_hits: list[str] = []
            dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            z_lo, z_hi = min(p0[2], p1[2]), max(p0[2], p1[2])

            # 1. Horizontal floor slabs & ceiling planes (respecting cutouts, stairwells & atria)
            if abs(dz) > 1e-6:
                for fl, fl_z, ceil_z in floor_planes:
                    for plane_tag, zp in ((f"arch:floor_slab_f{fl}", fl_z), (f"arch:ceiling_f{fl}", ceil_z)):
                        if not (z_lo < zp < z_hi):
                            continue
                        t = (zp - p0[2]) / dz
                        if not (0.015 < t < 0.985):
                            continue
                        ix = p0[0] + t * dx
                        iy = p0[1] + t * dy
                        # Check whether an explicit cutout / atrium / stairwell leaves this plane open at (ix, iy)
                        rm_fl = next((r for r in rooms_by_floor.get(fl, []) if contains(room_outlines[r.room_id], ix, iy)), None)
                        rm_above = next((r for r in rooms_by_floor.get(fl + 1, []) if contains(room_outlines[r.room_id], ix, iy)), None)
                        is_open = False
                        if plane_tag.startswith("arch:floor_slab"):
                            if rm_fl is None:
                                is_open = True
                            elif rm_fl.room_type in ("stairwell", "atrium"):
                                is_open = True
                            elif point_in_floor_cutout(self.spec, rm_fl, ix, iy, margin_m=0.02):
                                is_open = True
                        else:
                            # Ceiling of floor `fl` is open only if upper floor has a floor cutout/stairwell/atrium there
                            if rm_fl is None:
                                is_open = True
                            elif rm_fl.room_type in ("stairwell", "atrium"):
                                is_open = True
                            elif rm_above is not None and (
                                rm_above.room_type in ("stairwell", "atrium")
                                or point_in_floor_cutout(self.spec, rm_above, ix, iy, margin_m=0.02)
                            ):
                                is_open = True
                        if not is_open and plane_tag not in arch_hits:
                            arch_hits.append(plane_tag)

            # 2. Room wall segments & closed door leaves
            for rid, fl, wz0, wz1, ax, ay, bx, by in wall_segments:
                if wz1 < z_lo - 0.05 or wz0 > z_hi + 0.05:
                    continue
                hit = _seg_intersect_2d(p0[0], p0[1], p1[0], p1[1], ax, ay, bx, by)
                if hit is None:
                    continue
                t, _ = hit
                ix = p0[0] + t * dx
                iy = p0[1] + t * dy
                iz = p0[2] + t * dz
                if not (wz0 - 0.05 <= iz <= wz1 + 0.05):
                    continue
                # Check whether (ix, iy, iz) passes through an opening on this wall
                matched_op = None
                for op in openings_by_floor.get(fl, ()):
                    if rid not in op.connects:
                        continue
                    ox, oy = float(op.center_xy[0]), float(op.center_xy[1])
                    half_w = 0.5 * float(op.width_m) + 0.08
                    if math.hypot(ix - ox, iy - oy) <= half_w:
                        is_win = getattr(op, "opening_type", "door") == "window" or "exterior" in op.connects and op.door_mode == "none" and op.height_m < 1.9
                        if is_win:
                            if wz0 + 0.85 <= iz <= wz0 + 0.85 + float(op.height_m):
                                matched_op = op
                                break
                        else:
                            if wz0 - 0.05 <= iz <= wz0 + float(op.height_m) + 0.05:
                                matched_op = op
                                break
                if matched_op is None:
                    # Also allow line-of-sight through causal wall breaches and transparent glass partitions on this floor
                    passed_breach_or_glass = False
                    for rm_w in rooms_by_floor.get(fl, ()):
                        dmg_w = rm_w.attributes.get("damage", {})
                        raw_gaps = list(dmg_w.get("wall_gaps", []))
                        if dmg_w.get("wall_gap"):
                            raw_gaps.append(dmg_w["wall_gap"])
                        for g in raw_gaps:
                            if isinstance(g, dict) and g.get("p0") and g.get("p1"):
                                gax, gay = float(g["p0"][0]), float(g["p0"][1])
                                gbx, gby = float(g["p1"][0]), float(g["p1"][1])
                                gz0, gz1 = float(g.get("z0", 0.0)), float(g.get("z1", 0.0))
                                glen = math.hypot(gbx - gax, gby - gay)
                                if glen > 1e-4 and (gz0 - 0.05 <= iz <= gz1 + 0.05):
                                    tx_g, ty_g = (gbx - gax) / glen, (gby - gay) / glen
                                    proj = (ix - gax) * tx_g + (iy - gay) * ty_g
                                    perp = abs((ix - gax) * (-ty_g) + (iy - gay) * tx_g)
                                    if perp <= 0.14 and -0.05 <= proj <= glen + 0.05:
                                        passed_breach_or_glass = True
                                        break
                            elif isinstance(g, (list, tuple)) and len(g) == 6:
                                wk, wf, ga, gb, gz0, gz1 = g
                                if gz0 - 0.05 <= iz <= gz1 + 0.05:
                                    if wk == 0 and abs(iy - wf) <= 0.14 and ga - 0.05 <= ix <= gb + 0.05:
                                        passed_breach_or_glass = True
                                        break
                                    if wk == 1 and abs(ix - wf) <= 0.14 and ga - 0.05 <= iy <= gb + 0.05:
                                        passed_breach_or_glass = True
                                        break
                        if passed_breach_or_glass:
                            break
                        for gp in rm_w.attributes.get("glass_partitions", []):
                            gxy = gp.get("center_xy")
                            if not gxy:
                                continue
                            gw = float(gp.get("width_m", 1.6))
                            zs = wz0 + float(gp.get("sill_m", 0.35))
                            zh = min(wz1 - 0.12, zs + float(gp.get("height_m", 2.05)))
                            if zs <= iz <= zh and math.hypot(ix - float(gxy[0]), iy - float(gxy[1])) <= gw * 0.52:
                                passed_breach_or_glass = True
                                break
                        if passed_breach_or_glass:
                            break
                    if not passed_breach_or_glass:
                        tag = f"arch:wall:{rid}"
                        if tag not in arch_hits:
                            arch_hits.append(tag)
                else:
                    # Solid closed door leaf blocks line-of-sight (unified effective angle, C07)
                    from sillage.worldgen.compiler.geometry import effective_door_angle_deg

                    if matched_op.door_mode not in ("none", "open") and abs(effective_door_angle_deg(matched_op)) < 18.0:
                        dtag = f"door:{matched_op.opening_id}"
                        if dtag not in arch_hits:
                            arch_hits.append(dtag)

            return arch_hits

        # Precompute candidate objects within frustum & range
        in_frustum: list[tuple[float, ObjectGroundTruth, tuple[float, float, float]]] = []
        for o in self.manifest.objects:
            if o.attributes.get("visual_only"):
                continue
            oc = _aabb_center(o)
            vx, vy, vz = oc[0] - cx, oc[1] - cy, oc[2] - cz
            dist = math.sqrt(vx * vx + vy * vy + vz * vz)
            if dist < 0.05 or dist > max_range_m:
                continue
            dot = (vx * fx + vy * fy + vz * fz) / dist
            if dot >= cos_half_fov:
                in_frustum.append((dist, o, oc))

        in_frustum.sort(key=lambda t: t[0])

        def _ray_hits_aabb(
            p0: tuple[float, float, float],
            p1: tuple[float, float, float],
            bmin: tuple[float, float, float],
            bmax: tuple[float, float, float],
        ) -> bool:
            tmin, tmax = 0.02, 0.96
            for i in range(3):
                d = p1[i] - p0[i]
                if abs(d) < 1e-8:
                    if p0[i] < bmin[i] or p0[i] > bmax[i]:
                        return False
                else:
                    t1 = (bmin[i] - p0[i]) / d
                    t2 = (bmax[i] - p0[i]) / d
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        return False
            return tmin <= tmax

        def _ray_hits_object(
            p0: tuple[float, float, float],
            p1: tuple[float, float, float],
            cand: ObjectGroundTruth,
        ) -> bool:
            # 1. Fast broad-phase world AABB reject
            if not _ray_hits_aabb(p0, p1, cand.aabb_min, cand.aabb_max):
                return False

            # 2. Exact finite vertical cylinder ray intersection (N05)
            if cand.attributes.get("shape") == "cylinder":
                cx_c = 0.5 * (cand.aabb_min[0] + cand.aabb_max[0])
                cy_c = 0.5 * (cand.aabb_min[1] + cand.aabb_max[1])
                sz_c = cand.attributes.get("size_xyz")
                rad_c = (
                    0.25 * (float(sz_c[0]) + float(sz_c[1]))
                    if (sz_c and len(sz_c) >= 2)
                    else 0.25 * ((cand.aabb_max[0] - cand.aabb_min[0]) + (cand.aabb_max[1] - cand.aabb_min[1]))
                )
                dx_r, dy_r, dz_r = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                ox_r, oy_r = p0[0] - cx_c, p0[1] - cy_c
                a_q = dx_r * dx_r + dy_r * dy_r
                b_q = 2.0 * (ox_r * dx_r + oy_r * dy_r)
                c_q = ox_r * ox_r + oy_r * oy_r - rad_c * rad_c
                if a_q < 1e-12:
                    return c_q <= 0.0
                disc = b_q * b_q - 4.0 * a_q * c_q
                if disc < 0.0:
                    return False
                sq = math.sqrt(disc)
                t0_c = (-b_q - sq) / (2.0 * a_q)
                t1_c = (-b_q + sq) / (2.0 * a_q)
                tmin_c = max(0.02, t0_c)
                tmax_c = min(0.96, t1_c)
                if tmin_c > tmax_c:
                    return False
                z_at_lo = p0[2] + tmin_c * dz_r
                z_at_hi = p0[2] + tmax_c * dz_r
                return max(min(z_at_lo, z_at_hi), cand.aabb_min[2]) <= min(max(z_at_lo, z_at_hi), cand.aabb_max[2])

            # 3. Exact local-frame OBB ray intersection whenever transform + local_bounds exist (N05)
            mat = cand.attributes.get("baked_matrix") or cand.attributes.get("compiled_matrix")
            lb = cand.attributes.get("local_bounds")
            if mat and len(mat) == 16:
                import numpy as np

                m4 = np.array(mat, dtype=np.float64).reshape(4, 4)
                try:
                    inv_m4 = np.linalg.inv(m4)
                except np.linalg.LinAlgError:
                    return True
                lp0 = np.array([p0[0], p0[1], p0[2], 1.0], dtype=np.float64) @ inv_m4
                lp1 = np.array([p1[0], p1[1], p1[2], 1.0], dtype=np.float64) @ inv_m4
                if lb and len(lb) == 2 and len(lb[0]) == 3 and len(lb[1]) == 3:
                    lmin = (float(lb[0][0]), float(lb[0][1]), float(lb[0][2]))
                    lmax = (float(lb[1][0]), float(lb[1][1]), float(lb[1][2]))
                else:
                    sz = cand.attributes.get("size_xyz")
                    if not sz or len(sz) != 3:
                        return True
                    hx, hy, hz = float(sz[0]) * 0.5, float(sz[1]) * 0.5, float(sz[2]) * 0.5
                    if cand.attributes.get("procedural"):
                        lmin, lmax = (-hx, -hy, -hz), (hx, hy, hz)
                    else:
                        lmin, lmax = (-hx, -hy, 0.0), (hx, hy, float(sz[2]))
                return _ray_hits_aabb(
                    (float(lp0[0]), float(lp0[1]), float(lp0[2])),
                    (float(lp1[0]), float(lp1[1]), float(lp1[2])),
                    lmin,
                    lmax,
                )
            return True

        visible_ids: list[str] = []
        occluded_by: dict[str, list[str]] = {}
        for idx, (dist, obj, oc) in enumerate(in_frustum):
            # Check architectural occlusion (floor slabs, ceilings, solid walls, closed doors) first
            blockers: list[str] = _architectural_blockers((cx, cy, cz), oc)
            # Check occlusion by closer objects or covering debris (exact OBB/cylinder narrow-phase, N05)
            for d_prev, prev_o, _ in in_frustum[:idx]:
                if prev_o.object_id == obj.object_id:
                    continue
                if _ray_hits_object((cx, cy, cz), oc, prev_o):
                    blockers.append(prev_o.object_id)
            buried = _is_buried(obj, self.manifest.objects)
            for b_id in buried:
                if b_id not in blockers:
                    blockers.append(b_id)
            if blockers:
                occluded_by[obj.object_id] = blockers
            else:
                visible_ids.append(obj.object_id)

        est_trans = round(math.exp(-smoke_d * 0.42 * min(max_range_m, 4.0)), 4) if smoke_d > 1e-4 else 1.0
        return {
            "cam_pose_xyz": [round(cx, 3), round(cy, 3), round(cz, 3)],
            "lookat_xyz": [round(lx, 3), round(ly, 3), round(lz, 3)],
            "room_id": cam_room,
            "smoke_density": round(smoke_d, 4),
            "estimated_transmittance_4m": est_trans,
            "visible_object_ids": visible_ids,
            "occluded_object_ids": sorted(occluded_by.keys()),
            "occluded_by": occluded_by,
        }

    def query_object_history(
        self,
        prop_id: str,
        timeline_dirs: list[str | Path] | None = None,
    ) -> dict[str, Any]:
        """Track one object's poses, room membership, support & provenance across timeline snapshots."""
        dirs = [self.world_dir] if not timeline_dirs else list(timeline_dirs)
        return query_object_history(prop_id, dirs)


def diff_worlds(
    intact_dir: str | Path,
    damaged_dir: str | Path,
    *,
    resolution_m: float = 0.20,
) -> dict[str, Any]:
    """Compare an intact mother world against a derived post-disaster world offline."""
    q_before = OfflineWorldQuery(intact_dir)
    q_after = OfflineWorldQuery(damaged_dir)
    return diff_loaded_worlds(q_before, q_after, resolution_m=resolution_m)


def diff_loaded_worlds(
    q_before: OfflineWorldQuery,
    q_after: OfflineWorldQuery,
    *,
    resolution_m: float = 0.20,
) -> dict[str, Any]:
    """Core before/after world diff operating on two OfflineWorldQuery instances (strict net changes)."""
    before_objs = q_before.objects_by_id
    after_objs = q_after.objects_by_id
    before_causal_by_id: dict[str, dict[str, Any]] = {}
    if q_before.causal_manifest:
        for row in q_before.causal_manifest.get("objects", []):
            before_causal_by_id[row["prop_id"]] = row
    causal_by_id: dict[str, dict[str, Any]] = {}
    if q_after.causal_manifest:
        for row in q_after.causal_manifest.get("objects", []):
            causal_by_id[row["prop_id"]] = row

    object_changes: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}

    for oid, b_obj in before_objs.items():
        if oid not in after_objs:
            status = "removed"
            status_counts[status] = status_counts.get(status, 0) + 1
            object_changes.append(
                {
                    "object_id": oid,
                    "room_id": b_obj.room_id,
                    "room_id_before": b_obj.room_id,
                    "category": b_obj.category,
                    "status": status,
                }
            )
            continue
        a_obj = after_objs[oid]
        bc = _aabb_center(b_obj)
        ac = _aabb_center(a_obj)
        disp = round(math.dist(bc, ac), 4)
        aabb_delta = max(
            max(abs(a_obj.aabb_min[i] - b_obj.aabb_min[i]), abs(a_obj.aabb_max[i] - b_obj.aabb_max[i]))
            for i in range(3)
        )
        b_c_row = before_causal_by_id.get(oid, {})
        c_row = causal_by_id.get(oid, {})
        tilt_before = float(b_c_row.get("tilt_deg", b_obj.attributes.get("baked_tilt_deg", 0.0)))
        tilt_after = float(c_row.get("tilt_deg", a_obj.attributes.get("baked_tilt_deg", 0.0)))
        tilt_delta = round(abs(tilt_after - tilt_before), 2)
        rot_delta_deg = _quat_angle_deg(b_obj.quat_wxyz, a_obj.quat_wxyz)
        support_before = b_obj.attributes.get("supported_by")
        support_after = a_obj.attributes.get("supported_by")
        support_changed = support_before != support_after
        support_broken = bool(support_before and not support_after)
        room_before = q_before.room_at(*bc) or b_obj.room_id
        room_after = q_after.room_at(*ac) or a_obj.room_id
        room_changed = room_before != room_after
        buoyant_changed = bool(b_obj.attributes.get("buoyant_displaced", False)) != bool(
            a_obj.attributes.get("buoyant_displaced", False)
        )
        physics_changed = b_obj.physics_mode != a_obj.physics_mode

        buried_before = set(_is_buried(b_obj, q_before.manifest.objects))
        buried_after = set(_is_buried(a_obj, q_after.manifest.objects))
        newly_buried = sorted(buried_after - buried_before)
        buried_changed = buried_before != buried_after

        has_net_change = (
            disp > 0.04
            or aabb_delta > 0.04
            or tilt_delta >= 5.0
            or rot_delta_deg >= 5.0
            or support_changed
            or room_changed
            or bool(newly_buried)
            or buried_changed
            or buoyant_changed
            or physics_changed
        )

        if not has_net_change:
            status = "intact"
            status_counts[status] = status_counts.get(status, 0) + 1
            continue

        historical_status = c_row.get("status")
        if newly_buried:
            status = "buried"
        elif historical_status and (
            q_before.causal_manifest is None
            or b_c_row.get("status") != historical_status
            or disp > 0.04
            or tilt_delta >= 5.0
        ):
            status = str(historical_status)
        elif tilt_delta >= 20.0 and tilt_after >= 35.0:
            status = "toppled"
        elif support_broken and disp > 0.05:
            status = "scattered_from_support"
        elif disp > 0.04 or aabb_delta > 0.04:
            status = "shifted"
        elif rot_delta_deg >= 5.0:
            status = "rotated"
        elif support_changed:
            status = "support_changed"
        else:
            status = "state_changed"

        status_counts[status] = status_counts.get(status, 0) + 1
        object_changes.append(
            {
                "object_id": oid,
                "room_id_before": room_before,
                "room_id_after": room_after,
                "category": a_obj.category,
                "status": status,
                "historical_status": historical_status,
                "before_center_xyz": [round(v, 4) for v in bc],
                "after_center_xyz": [round(v, 4) for v in ac],
                "displacement_m": disp,
                "tilt_deg": round(tilt_after, 2),
                "tilt_delta_deg": tilt_delta,
                "rotation_delta_deg": rot_delta_deg,
                "support_broken": support_broken,
                "former_supported_by": support_before,
                "covered_by": sorted(buried_after),
                "newly_covered_by": newly_buried,
                "buoyant_displaced": bool(a_obj.attributes.get("buoyant_displaced", False)),
                "provenance": a_obj.attributes.get("provenance") or c_row.get("provenance"),
            }
        )

    # Newly spawned objects: distinguish L2 daily-life items, disaster debris, metastable drops, and generic spawns
    _DEBRIS_CATEGORIES = frozenset({"slab_debris", "brick_fragment", "rubble", "ceiling_tile", "glass_shard"})
    for oid, a_obj in after_objs.items():
        if oid in before_objs:
            continue
        c_row = causal_by_id.get(oid, {})
        prov = a_obj.attributes.get("provenance") or c_row.get("provenance")
        if c_row.get("status"):
            status = str(c_row["status"])
        elif a_obj.attributes.get("secondary_drop"):
            status = "metastable_drop"
        elif a_obj.attributes.get("l2_placed_by") or a_obj.attributes.get("l2_tag"):
            status = "spawned_daily_item"
        elif (
            (isinstance(prov, dict) and prov.get("event_id"))
            or a_obj.category in _DEBRIS_CATEGORIES
            or bool(a_obj.attributes.get("is_debris"))
        ):
            status = "spawned_debris"
        else:
            status = "spawned_object"
        status_counts[status] = status_counts.get(status, 0) + 1
        ac = _aabb_center(a_obj)
        object_changes.append(
            {
                "object_id": oid,
                "room_id_after": q_after.room_at(*ac) or a_obj.room_id,
                "category": a_obj.category,
                "status": status,
                "after_center_xyz": [round(v, 4) for v in ac],
                "provenance": prov,
            }
        )

    # 3D Traversability delta per floor & room
    traversability_delta: dict[str, Any] = {}
    all_floors = sorted(
        {r.floor_index for r in q_before.spec.structure.rooms}
        & {r.floor_index for r in q_after.spec.structure.rooms}
    )
    for fl in all_floors:
        gb = q_before.floor_grid_3d(floor_index=fl, resolution_m=resolution_m)
        ga = q_after.floor_grid_3d(floor_index=fl, resolution_m=resolution_m)
        traversability_delta[f"floor_{fl}"] = {
            "before_tiers": gb["tier_counts"],
            "after_tiers": ga["tier_counts"],
            "delta_clear_cells": ga["tier_counts"]["clear"] - gb["tier_counts"]["clear"],
            "new_step_over_cells": ga["tier_counts"]["step_over"] - gb["tier_counts"]["step_over"],
            "new_low_clearance_cells": ga["tier_counts"]["low_clearance"] - gb["tier_counts"]["low_clearance"],
            "new_pushable_block_cells": ga["tier_counts"]["pushable_block"] - gb["tier_counts"]["pushable_block"],
            "new_blocked_cells": ga["tier_counts"]["blocked"] - gb["tier_counts"]["blocked"],
        }

    conn_before = analyze_multifloor_connectivity(
        q_before.spec, q_before.manifest, resolution_m=resolution_m
    )
    conn_after = analyze_multifloor_connectivity(
        q_after.spec, q_after.manifest, resolution_m=resolution_m
    )
    changed_ids = {o["object_id"] for o in object_changes}
    cross_floor_falls = [
        o
        for o in (q_after.causal_manifest or {}).get("objects", [])
        if o.get("prop_id") in changed_ids
        and o.get("in_bounds", True)
        and o.get("resting_floor") is not None
        and o.get("origin_floor") is not None
        and int(o["resting_floor"]) < int(o["origin_floor"])
    ]
    escaped_oob = [
        o
        for o in (q_after.causal_manifest or {}).get("objects", [])
        if not o.get("in_bounds", True)
    ]

    return {
        "intact_world_id": q_before.spec.meta.world_id,
        "damaged_world_id": q_after.spec.meta.world_id,
        "status_counts": status_counts,
        "changed_object_count": len(object_changes),
        "cross_floor_falls_count": len(cross_floor_falls),
        "cross_floor_falls": cross_floor_falls,
        "escaped_out_of_bounds_count": len(escaped_oob),
        "multifloor_connectivity_before": conn_before,
        "multifloor_connectivity_after": conn_after,
        "structural_changes": (q_after.causal_manifest or {}).get("structural_changes", []),
        "secondary_hazards": (q_after.causal_manifest or {}).get("secondary_hazards", []),
        "traversability_3d_delta": traversability_delta,
        "objects": object_changes,
    }


def diff_lifecycle(
    l1_dir: str | Path,
    l2_dir: str | Path,
    l3_dir: str | Path,
    *,
    resolution_m: float = 0.20,
) -> dict[str, Any]:
    """Dual-stage causal lifecycle diff: tracks every object across L1 (intact) -> L2 (live run) -> L3 (post-disaster)."""
    q1 = OfflineWorldQuery(l1_dir)
    q2 = OfflineWorldQuery(l2_dir)
    q3 = OfflineWorldQuery(l3_dir)

    d12 = diff_loaded_worlds(q1, q2, resolution_m=resolution_m)
    d23 = diff_loaded_worlds(q2, q3, resolution_m=resolution_m)

    d12_by_id = {o["object_id"]: o for o in d12["objects"]}
    d23_by_id = {o["object_id"]: o for o in d23["objects"]}
    all_ids = sorted(set(d12_by_id) | set(d23_by_id))

    lifecycle_objects: list[dict[str, Any]] = []
    daily_then_damaged = 0
    for oid in all_ids:
        c12 = d12_by_id.get(oid)
        c23 = d23_by_id.get(oid)
        if c12 and c23:
            daily_then_damaged += 1
        lifecycle_objects.append(
            {
                "object_id": oid,
                "changed_in_L1_to_L2": c12 is not None,
                "changed_in_L2_to_L3": c23 is not None,
                "L1_to_L2": c12,
                "L2_to_L3": c23,
            }
        )

    voids_by_floor = {
        f"floor_{fl}": q3.void_pockets(floor_index=fl, resolution_m=resolution_m)
        for fl in sorted({r.floor_index for r in q3.spec.structure.rooms})
    }

    return {
        "L1_world_id": q1.spec.meta.world_id,
        "L2_world_id": q2.spec.meta.world_id,
        "L3_world_id": q3.spec.meta.world_id,
        "L1_to_L2_changed_count": d12["changed_object_count"],
        "L2_to_L3_changed_count": d23["changed_object_count"],
        "daily_then_damaged_count": daily_then_damaged,
        "cross_floor_falls_count": d23["cross_floor_falls_count"],
        "multifloor_connectivity_L2": d23["multifloor_connectivity_before"],
        "multifloor_connectivity_L3": d23["multifloor_connectivity_after"],
        "void_pockets_L3": voids_by_floor,
        "L1_to_L2_summary": d12["status_counts"],
        "L2_to_L3_summary": d23["status_counts"],
        "objects": lifecycle_objects,
    }


def _room_field_summary(spec: WorldSpec) -> dict[str, dict[str, Any]]:
    """Extract per-room discrete & continuous physical field summaries (exact wet-area union & cutouts, F02)."""
    from sillage.specs.structure import (
        polygon_boolean_area,
        rect_to_polygon,
    )
    from sillage.worldgen.navigation.traversability3d import room_floor_cutouts

    out: dict[str, dict[str, Any]] = {}
    smoke_by_room: dict[str, float] = {}
    water_by_room: dict[str, float] = {}
    wet_polys_by_room: dict[str, list[list[tuple[float, float]]]] = {r.room_id: [] for r in spec.structure.rooms}
    fric_by_room: dict[str, float] = {}
    room_polys = {r.room_id: outline(r) for r in spec.structure.rooms}
    room_cuts = {r.room_id: [rect_to_polygon(c) for c in room_floor_cutouts(spec, r)] for r in spec.structure.rooms}
    room_areas = {
        r.room_id: max(1e-6, polygon_boolean_area([room_polys[r.room_id]], room_cuts[r.room_id]))
        for r in spec.structure.rooms
    }

    for f in spec.disturbances.spatial_fields:
        if f.channel == "flood_water":
            d_m = float(f.params.get("water_depth_m", 0.0))
            if d_m <= 0.004:
                continue
            fr_d = float(f.params.get("friction_dynamic", 0.6))
            puddle_poly = f.polygon_xy or (f.params.get("polygon_xy") if f.params.get("freeform_puddle") else None)
            if puddle_poly and len(puddle_poly) >= 3:
                pts_p = [(float(p[0]), float(p[1])) for p in puddle_poly]
                for r in spec.structure.rooms:
                    if r.floor_index != f.floor_index:
                        continue
                    ov_net = polygon_boolean_area(
                        [pts_p, room_polys[r.room_id]],
                        room_cuts[r.room_id],
                        require_all_include=True,
                    )
                    if ov_net > 1e-4:
                        water_by_room[r.room_id] = max(water_by_room.get(r.room_id, 0.0), d_m)
                        wet_polys_by_room[r.room_id].append(pts_p)
                        fric_by_room[r.room_id] = min(fric_by_room.get(r.room_id, 1.0), fr_d)
            elif f.host_unit_id in room_polys:
                water_by_room[f.host_unit_id] = max(water_by_room.get(f.host_unit_id, 0.0), d_m)
                wet_polys_by_room[f.host_unit_id].append(room_polys[f.host_unit_id])
                fric_by_room[f.host_unit_id] = min(fric_by_room.get(f.host_unit_id, 1.0), fr_d)
        elif f.channel == "surface_friction":
            fric_by_room[f.host_unit_id] = min(fric_by_room.get(f.host_unit_id, 1.0), float(f.params.get("friction_dynamic", 0.6)))
        elif f.channel == "smoke_diffusion":
            smoke_by_room[f.host_unit_id] = max(smoke_by_room.get(f.host_unit_id, 0.0), float(f.params.get("source_density", 0.0)))

    for z in spec.disturbances.smoke_dust:
        # Attribute smoke zone to matching room by center
        cx, cy, cz = z.center_xyz
        for r in spec.structure.rooms:
            if r.elevation_z - 0.15 <= cz <= r.elevation_z + r.ceiling_height + 0.15 and contains(room_polys[r.room_id], cx, cy):
                smoke_by_room[r.room_id] = max(smoke_by_room.get(r.room_id, 0.0), float(z.density))

    default_fric = float(spec.structure.default_floor_friction_dynamic)
    flicker_set = set(spec.disturbances.lighting.flicker_rooms)
    for r in spec.structure.rooms:
        rid = r.room_id
        attr_wd = float(r.attributes.get("water_depth_m", 0.0))
        w_polys = list(wet_polys_by_room.get(rid, []))
        if attr_wd > 0.004 and not w_polys:
            w_polys.append(room_polys[rid])
        if w_polys:
            # Exact union area clipped to (room_poly \ cutouts): Area(R\C) - Area(R\(C ∪ W)) (F02)
            dry_rem = polygon_boolean_area([room_polys[rid]], room_cuts[rid] + w_polys)
            wa_exact = max(0.0, room_areas[rid] - dry_rem)
        else:
            wa_exact = 0.0
        wa = round(wa_exact, 4)
        wd = round(max(water_by_room.get(rid, 0.0), attr_wd), 4) if wa > 1e-4 else 0.0
        out[rid] = {
            "floor_index": r.floor_index,
            "light_factor": round(float(r.attributes.get("l2_light_factor", 1.0)), 4),
            "flicker": rid in flicker_set,
            "power_outage": bool(r.attributes.get("power_outage_active", False)),
            "smoke_density": round(max(smoke_by_room.get(rid, 0.0), float(r.attributes.get("smoke_density", 0.0))), 4),
            "water_depth_m": wd,
            "wet_area_m2": wa,
            "wet_fraction": round(min(1.0, wa / room_areas[rid]), 4) if wd > 0.004 else 0.0,
            "friction_dynamic": round(fric_by_room.get(rid, default_fric), 4),
        }
    return out


def diff_loaded_branches(
    q_a: OfflineWorldQuery,
    q_b: OfflineWorldQuery,
    *,
    resolution_m: float = 0.20,
) -> dict[str, Any]:
    """Zero-simulation counterfactual branch diff across objects, traversability, voids, fields & causality."""
    base_diff = diff_loaded_worlds(q_a, q_b, resolution_m=resolution_m)

    fields_a = _room_field_summary(q_a.spec)
    fields_b = _room_field_summary(q_b.spec)
    all_rooms = sorted(set(fields_a) | set(fields_b))

    # Door & elevator state deltas
    doors_a = {o.opening_id: (o.door_mode, round(float(o.initial_angle_deg), 2), list(o.connects)) for o in q_a.spec.structure.openings}
    doors_b = {o.opening_id: (o.door_mode, round(float(o.initial_angle_deg), 2), list(o.connects)) for o in q_b.spec.structure.openings}
    door_deltas: list[dict[str, Any]] = []
    for oid in sorted(set(doors_a) | set(doors_b)):
        da, db = doors_a.get(oid), doors_b.get(oid)
        if da != db:
            door_deltas.append({"opening_id": oid, "before": da, "after": db})

    elevs_a = {e.elevator_id: (e.fault_mode, e.fault_floor) for e in getattr(q_a.spec.structure, "elevators", ())}
    elevs_b = {e.elevator_id: (e.fault_mode, e.fault_floor) for e in getattr(q_b.spec.structure, "elevators", ())}
    elevator_deltas: list[dict[str, Any]] = []
    for eid in sorted(set(elevs_a) | set(elevs_b)):
        if elevs_a.get(eid) != elevs_b.get(eid):
            elevator_deltas.append({"elevator_id": eid, "before": elevs_a.get(eid), "after": elevs_b.get(eid)})

    # Per-room spatial field deltas
    field_deltas: dict[str, dict[str, Any]] = {}
    affected_rooms: set[str] = set()
    for rid in all_rooms:
        fa = fields_a.get(rid, {})
        fb = fields_b.get(rid, {})
        delta_row: dict[str, Any] = {}
        for k in ("light_factor", "smoke_density", "water_depth_m", "friction_dynamic"):
            va, vb = float(fa.get(k, 0.0)), float(fb.get(k, 0.0))
            if abs(vb - va) > 1e-4:
                delta_row[k] = {"a": va, "b": vb, "delta": round(vb - va, 4)}
        for k in ("flicker", "power_outage"):
            if bool(fa.get(k, False)) != bool(fb.get(k, False)):
                delta_row[k] = {"a": bool(fa.get(k, False)), "b": bool(fb.get(k, False))}
        if delta_row:
            field_deltas[rid] = delta_row
            affected_rooms.add(rid)

    for obj_c in base_diff["objects"]:
        for k in ("room_id", "room_id_before", "room_id_after"):
            rv = obj_c.get(k)
            if rv in q_a.rooms_by_id or rv in q_b.rooms_by_id:
                affected_rooms.add(str(rv))
    for dd in door_deltas:
        for side in (dd["before"], dd["after"]):
            if side:
                for cid in side[2]:
                    if cid in q_a.rooms_by_id or cid in q_b.rooms_by_id:
                        affected_rooms.add(cid)

    # Low-clearance recon void deltas
    voids_a = {fl: q_a.void_pockets(floor_index=fl, resolution_m=resolution_m).get("void_cells", 0) for fl in sorted({r.floor_index for r in q_a.spec.structure.rooms})}
    voids_b = {fl: q_b.void_pockets(floor_index=fl, resolution_m=resolution_m).get("void_cells", 0) for fl in sorted({r.floor_index for r in q_b.spec.structure.rooms})}
    void_deltas = {
        f"floor_{fl}": {"a": voids_a.get(fl, 0), "b": voids_b.get(fl, 0), "delta": voids_b.get(fl, 0) - voids_a.get(fl, 0)}
        for fl in sorted(set(voids_a) | set(voids_b))
    }

    # Explicit per-effect upstream causal attribution edges (never blindly assigning causes[0])
    causal_edges: list[dict[str, Any]] = []
    meta_a_path = q_a.world_dir / "branch_meta.json"
    meta_b_path = q_b.world_dir / "branch_meta.json"
    meta_a = json.loads(meta_a_path.read_text(encoding="utf-8")) if meta_a_path.is_file() else {}
    meta_b = json.loads(meta_b_path.read_text(encoding="utf-8")) if meta_b_path.is_file() else {}

    def _iv_sig(iv: dict[str, Any]) -> str:
        return json.dumps({k: v for k, v in iv.items() if k != "intervention_id"}, sort_keys=True)

    sigs_a = {_iv_sig(iv) for iv in meta_a.get("interventions", [])}
    sigs_b = {_iv_sig(iv) for iv in meta_b.get("interventions", [])}
    diff_ivs_b = [iv for iv in meta_b.get("interventions", []) if _iv_sig(iv) not in sigs_a]
    diff_ivs_a = [iv for iv in meta_a.get("interventions", []) if _iv_sig(iv) not in sigs_b]

    def _iv_label(iv: dict[str, Any], prefix: str = "intervention") -> str:
        target = iv.get("opening_id") or iv.get("prop_id") or iv.get("room_id") or iv.get("preset_or_ops") or iv.get("trigger_time_s")
        return f"{prefix}:{iv.get('kind')}:{target}"

    # Differential disaster events between branch A and branch B
    def _ev_sig(ev: dict[str, Any]) -> tuple[Any, ...]:
        return (ev.get("event_id"), ev.get("kind"), ev.get("target_room_id"), ev.get("intensity"))

    ev_sigs_a = {_ev_sig(ev) for ev in (q_a.causal_manifest or {}).get("events", [])}
    diff_events_b = [
        ev for ev in (q_b.causal_manifest or {}).get("events", []) if _ev_sig(ev) not in ev_sigs_a
    ]
    ev_by_id = {str(ev.get("event_id")): ev for ev in diff_events_b if ev.get("event_id")}
    events_by_kind: dict[str, list[dict[str, Any]]] = {}
    for ev in diff_events_b:
        events_by_kind.setdefault(str(ev.get("kind", "")), []).append(ev)

    def _ev_label(ev: dict[str, Any]) -> str:
        eid = ev.get("event_id") or f"{ev.get('kind')}@{ev.get('target_room_id')}"
        return f"event:{eid}({ev.get('kind')}@{ev.get('target_room_id')})"

    # Index spatial fields in B by (room_id, channel) -> event_ids
    field_event_ids: dict[tuple[str, str], list[str]] = {}
    for sf in q_b.spec.disturbances.spatial_fields:
        eid = sf.params.get("event_id")
        if eid and str(eid) in ev_by_id:
            key = (sf.host_unit_id, sf.channel)
            lbl = _ev_label(ev_by_id[str(eid)])
            if lbl not in field_event_ids.setdefault(key, []):
                field_event_ids[key].append(lbl)

    from sillage.runtime.disturbances.spatial_fields import door_conductance
    from sillage.worldgen.damage.operators.fire_smoke import compute_room_smoke_propagation
    from sillage.worldgen.damage.operators.flood_water import _room_area_m2, solve_flood_water_depths

    door_ivs = [iv for iv in diff_ivs_b + diff_ivs_a if iv.get("kind") == "door_angle"]
    # Filter door interventions to those that actually change physical airflow/water conductance AND
    # compute per-room counterfactual marginal deltas via fast in-memory ODE/flood solves so rooms
    # whose field value is unchanged by the door (e.g. pinned fire source rooms) get ZERO spurious door edges.
    smoke_door_rooms_by_label: dict[str, set[str]] = {}
    flood_door_rooms_by_label: dict[str, set[str]] = {}

    def _spec_with_single_door(spec_src: Any, opening_id: str, door_mode: str, angle_deg: float) -> Any:
        sp = spec_src.model_copy(deep=True)
        for op in sp.structure.openings:
            if op.opening_id == opening_id:
                op.door_mode = door_mode
                op.initial_angle_deg = float(angle_deg)
                break
        return sp

    smoke_src_fields_ref = [f for f in q_b.spec.disturbances.spatial_fields if f.channel == "smoke_diffusion"]
    smoke_ref_spec = q_b.spec
    smoke_alt_doors = doors_a
    if not smoke_src_fields_ref:
        smoke_src_fields_ref = [f for f in q_a.spec.disturbances.spatial_fields if f.channel == "smoke_diffusion"]
        smoke_ref_spec = q_a.spec
        smoke_alt_doors = doors_b

    flood_src_specs: list[tuple[str, float, float]] = []
    flood_ref_spec = q_b.spec
    flood_alt_doors = doors_a
    seen_fsrc: set[str] = set()
    for sp_cand, alt_d, cm_cand in (
        (q_b.spec, doors_a, q_b.causal_manifest),
        (q_a.spec, doors_b, q_a.causal_manifest),
    ):
        for f in sp_cand.disturbances.spatial_fields:
            if f.channel == "flood_water":
                srid = str(f.params.get("source_room_id") or "")
                if srid and srid not in seen_fsrc and srid in {r.room_id for r in sp_cand.structure.rooms}:
                    seen_fsrc.add(srid)
                    vol = float(f.params.get("total_water_volume_m3", 0.0))
                    thr = float(f.params.get("threshold_height_m", 0.035))
                    if vol > 0.0:
                        flood_src_specs.append((srid, vol, thr))
        if not flood_src_specs and cm_cand:
            for ev in cm_cand.get("events", []):
                if ev.get("kind") == "flood_water":
                    srid = str(ev.get("target_room_id") or "")
                    rm_obj = next((r for r in sp_cand.structure.rooms if r.room_id == srid), None)
                    if rm_obj is not None and srid not in seen_fsrc:
                        seen_fsrc.add(srid)
                        inten = max(0.1, min(1.0, float(ev.get("intensity", 0.75))))
                        vol = float((ev.get("params") or {}).get("water_volume_m3", round(_room_area_m2(rm_obj, sp_cand) * (0.09 + 0.34 * inten), 3)))
                        thr = float((ev.get("params") or {}).get("threshold_height_m", 0.035))
                        flood_src_specs.append((srid, vol, thr))
        if flood_src_specs:
            flood_ref_spec = sp_cand
            flood_alt_doors = alt_d
            break

    for iv in door_ivs:
        oid = str(iv.get("opening_id") or "")
        da = doors_a.get(oid)
        db = doors_b.get(oid)
        if not da or not db:
            continue
        lbl = _iv_label(iv)
        cond_a = door_conductance(da[1], da[0])
        cond_b = door_conductance(db[1], db[0])
        if abs(cond_b - cond_a) > 1e-4:
            if smoke_src_fields_ref:
                alt_d = smoke_alt_doors.get(oid)
                if alt_d is not None:
                    alt_spec = _spec_with_single_door(smoke_ref_spec, oid, alt_d[0], alt_d[1])
                    changed_rids: set[str] = set()
                    for sf in smoke_src_fields_ref:
                        srid = sf.host_unit_id
                        sdens = float(sf.params.get("source_density", 0.90))
                        inten = float(sf.params.get("intensity", 0.75))
                        dur = float(sf.params.get("diffusion_duration_s", 35.0 + 35.0 * inten))
                        s_ref = compute_room_smoke_propagation(smoke_ref_spec, srid, source_density=sdens, duration_s=dur)
                        s_alt = compute_room_smoke_propagation(alt_spec, srid, source_density=sdens, duration_s=dur)
                        for rid in set(s_ref) | set(s_alt):
                            if abs(float(s_ref.get(rid, 0.0)) - float(s_alt.get(rid, 0.0))) > 1e-3:
                                changed_rids.add(rid)
                    if changed_rids:
                        smoke_door_rooms_by_label.setdefault(lbl, set()).update(changed_rids)
            else:
                smoke_door_rooms_by_label.setdefault(lbl, set()).update(all_rooms)

        open_a = da[0] in ("none", "open") or abs(float(da[1])) > 12.0
        open_b = db[0] in ("none", "open") or abs(float(db[1])) > 12.0
        if open_a != open_b:
            if flood_src_specs:
                alt_d = flood_alt_doors.get(oid)
                if alt_d is not None:
                    alt_spec = _spec_with_single_door(flood_ref_spec, oid, alt_d[0], alt_d[1])
                    changed_frids: set[str] = set()
                    for srid, vol, thr in flood_src_specs:
                        d_ref = solve_flood_water_depths(flood_ref_spec, srid, total_water_volume_m3=vol, threshold_height_m=thr)["room_depths_m"]
                        d_alt = solve_flood_water_depths(alt_spec, srid, total_water_volume_m3=vol, threshold_height_m=thr)["room_depths_m"]
                        for rid in set(d_ref) | set(d_alt):
                            if abs(float(d_ref.get(rid, 0.0)) - float(d_alt.get(rid, 0.0))) > 1e-4:
                                changed_frids.add(rid)
                    if changed_frids:
                        flood_door_rooms_by_label.setdefault(lbl, set()).update(changed_frids)
            else:
                d_floor = next(
                    (q_b.rooms_by_id[cid].floor_index for cid in db[2] if cid in q_b.rooms_by_id),
                    None,
                )
                for rid in all_rooms:
                    rm_fl = q_b.rooms_by_id[rid].floor_index if rid in q_b.rooms_by_id else None
                    if d_floor is None or rm_fl is None or d_floor == rm_fl:
                        flood_door_rooms_by_label.setdefault(lbl, set()).add(rid)

    outage_ivs = [iv for iv in diff_ivs_b + diff_ivs_a if iv.get("kind") == "power_elevator_outage"]
    time_ivs = [iv for iv in diff_ivs_b + diff_ivs_a if iv.get("kind") == "trigger_time"]
    move_ivs = [iv for iv in diff_ivs_b + diff_ivs_a if iv.get("kind") == "l2_prop_move"]

    fire_labels = [_ev_label(e) for e in events_by_kind.get("fire_smoke", [])]
    outage_labels = [_ev_label(e) for e in events_by_kind.get("power_outage", [])]
    flood_labels = [_ev_label(e) for e in events_by_kind.get("flood_water", [])]
    quake_labels = [
        _ev_label(e)
        for k in ("earthquake_irregular", "earthquake", "slab_collapse", "ceiling_collapse")
        for e in events_by_kind.get(k, [])
    ]
    custom_labels = [
        _ev_label(e)
        for e in diff_events_b
        if e.get("kind") not in ("fire_smoke", "power_outage", "flood_water", "earthquake_irregular", "earthquake", "slab_collapse", "ceiling_collapse")
    ]

    # 1. Door deltas
    for dd in door_deltas:
        matched = [
            _iv_label(iv) for iv in door_ivs if str(iv.get("opening_id")) == str(dd["opening_id"])
        ]
        for cause in matched or ["unattributed_branch_diff"]:
            causal_edges.append(
                {"cause": cause, "effect_type": "door_state", "target": dd["opening_id"], "delta": dd}
            )

    # 2. Room spatial field deltas (attributed strictly by physical channel & per-room marginal effect!)
    for rid, fd in sorted(field_deltas.items()):
        for ch, vals in fd.items():
            causes_for_ch: list[str] = []
            if ch == "smoke_density":
                causes_for_ch.extend(field_event_ids.get((rid, "smoke_diffusion"), []) or fire_labels)
                for lbl, eff_rids in smoke_door_rooms_by_label.items():
                    if rid in eff_rids:
                        causes_for_ch.append(lbl)
                causes_for_ch.extend(_iv_label(iv) for iv in time_ivs)
            elif ch in ("power_outage", "light_factor", "flicker"):
                causes_for_ch.extend(outage_labels)
                causes_for_ch.extend(_iv_label(iv) for iv in outage_ivs)
                if not causes_for_ch and ch == "light_factor":
                    causes_for_ch.extend(custom_labels)
            elif ch in ("water_depth_m", "friction_dynamic"):
                causes_for_ch.extend(
                    field_event_ids.get((rid, "flood_water"), [])
                    or field_event_ids.get((rid, "surface_friction"), [])
                    or flood_labels
                )
                for lbl, eff_rids in flood_door_rooms_by_label.items():
                    if rid in eff_rids:
                        causes_for_ch.append(lbl)
            else:
                causes_for_ch.extend(custom_labels)
            dedup = list(dict.fromkeys(causes_for_ch)) or ["unattributed_branch_diff"]
            for cause in dedup:
                causal_edges.append(
                    {"cause": cause, "effect_type": f"field:{ch}", "target": rid, "delta": vals}
                )

    # 3. Elevator fault deltas (attributed strictly to power_outage / outage interventions!)
    for ed in elevator_deltas:
        e_causes: list[str] = []
        for ev in events_by_kind.get("power_outage", []):
            e_causes.append(_ev_label(ev))
        for iv in outage_ivs:
            e_causes.append(_iv_label(iv))
        for cause in list(dict.fromkeys(e_causes)) or ["unattributed_branch_diff"]:
            causal_edges.append(
                {"cause": cause, "effect_type": "elevator_fault", "target": ed["elevator_id"], "delta": ed}
            )

    # 4. Object changes (ALL objects — no arbitrary [:60] truncation — attributed by provenance & event_id)
    baked_ids_b = set((q_b.causal_manifest or {}).get("baked_body_ids", []))
    for obj_c in base_diff["objects"]:
        oid = str(obj_c["object_id"])
        o_causes: list[str] = []
        prov = obj_c.get("provenance")
        if isinstance(prov, dict) and prov.get("event_id"):
            eid = str(prov["event_id"])
            o_causes.append(_ev_label(ev_by_id[eid]) if eid in ev_by_id else f"event:{eid}")
        elif isinstance(prov, str) and prov in ev_by_id:
            o_causes.append(_ev_label(ev_by_id[prov]))
        # Match event_id embedded in generated debris/hazard prop_id
        if not o_causes:
            for eid, ev in ev_by_id.items():
                if eid in oid:
                    o_causes.append(_ev_label(ev))
        # Match l2_prop_move intervention
        if not o_causes:
            for iv in move_ivs:
                if str(iv.get("prop_id") or "") == oid:
                    o_causes.append(_iv_label(iv))
                else:
                    for entry in iv.get("log", []) or []:
                        if isinstance(entry, dict) and (entry.get("prop_id") == oid or entry.get("target_id") == oid):
                            o_causes.append(_iv_label(iv))
        # Match flood buoyant displacement
        if not o_causes and obj_c.get("buoyant_displaced"):
            o_causes.extend(flood_labels)
        # Match earthquake baked bodies / secondary drops
        if not o_causes and (oid in baked_ids_b or obj_c.get("status") in ("spawned_debris", "metastable_drop", "toppled", "buried", "fell_through_floor")):
            o_causes.extend(quake_labels or custom_labels)

        for cause in list(dict.fromkeys(o_causes)) or ["unattributed_branch_diff"]:
            causal_edges.append(
                {
                    "cause": cause,
                    "effect_type": f"object:{obj_c.get('status')}",
                    "target": oid,
                    "room_id": obj_c.get("room_id_after") or obj_c.get("room_id"),
                }
            )

    unaffected_rooms = sorted(r for r in all_rooms if r not in affected_rooms)

    return {
        "branch_a_world_id": q_a.spec.meta.world_id,
        "branch_b_world_id": q_b.spec.meta.world_id,
        "changed_object_count": base_diff["changed_object_count"],
        "status_counts": base_diff["status_counts"],
        "objects": base_diff["objects"],
        "door_deltas": door_deltas,
        "elevator_deltas": elevator_deltas,
        "field_deltas_by_room": field_deltas,
        "void_deltas_by_floor": void_deltas,
        "traversability_3d_delta": base_diff["traversability_3d_delta"],
        "multifloor_connectivity_a": base_diff["multifloor_connectivity_before"],
        "multifloor_connectivity_b": base_diff["multifloor_connectivity_after"],
        "affected_rooms": sorted(affected_rooms),
        "unaffected_rooms": unaffected_rooms,
        "causal_attribution_edges": causal_edges,
    }


def diff_branches(
    branch_a_dir: str | Path,
    branch_b_dir: str | Path,
    *,
    resolution_m: float = 0.20,
) -> dict[str, Any]:
    """Zero-simulation counterfactual diff between two compiled branch world directories."""
    return diff_loaded_branches(
        OfflineWorldQuery(branch_a_dir),
        OfflineWorldQuery(branch_b_dir),
        resolution_m=resolution_m,
    )


def query_object_history(
    prop_id: str,
    timeline_dirs: list[str | Path],
) -> dict[str, Any]:
    """Track one object's full lifecycle across an ordered sequence of compiled world snapshots."""
    states: list[dict[str, Any]] = []
    prev_center: tuple[float, float, float] | None = None
    total_disp = 0.0

    for idx, d in enumerate(timeline_dirs):
        q = OfflineWorldQuery(d)
        obj = q.objects_by_id.get(prop_id)
        if obj is None:
            states.append(
                {
                    "step_index": idx,
                    "world_id": q.spec.meta.world_id,
                    "world_dir": str(Path(d)),
                    "present": False,
                }
            )
            continue
        c = _aabb_center(obj)
        step_disp = round(math.dist(prev_center, c), 4) if prev_center is not None else 0.0
        total_disp += step_disp
        prev_center = c
        states.append(
            {
                "step_index": idx,
                "world_id": q.spec.meta.world_id,
                "world_dir": str(Path(d)),
                "present": True,
                "room_id": q.room_at(*c) or obj.room_id,
                "category": obj.category,
                "center_xyz": [round(v, 4) for v in c],
                "step_displacement_m": step_disp,
                "supported_by": obj.attributes.get("supported_by"),
                "buoyant_displaced": bool(obj.attributes.get("buoyant_displaced", False)),
                "provenance": obj.attributes.get("provenance"),
            }
        )

    return {
        "object_id": prop_id,
        "snapshot_count": len(states),
        "total_displacement_m": round(total_disp, 4),
        "timeline": states,
    }
