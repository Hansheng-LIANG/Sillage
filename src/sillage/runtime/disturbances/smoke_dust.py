"""Smoke & dust disturbance controller: Beer-Lambert RGB haze + RGB-D depth degradation."""

from __future__ import annotations

import numpy as np

from sillage.specs.world_spec import WorldSpec


class SmokeDustController:
    """Applies depth-aware RGB smoke scattering and realistic depth noise/dropout inside smoke zones."""

    def __init__(self, spec: WorldSpec, seed: int = 0) -> None:
        self.zones = list(spec.disturbances.smoke_dust)
        self._rng = np.random.default_rng(seed + 101)
        self._smoke_rgb = np.array([208.0, 196.0, 166.0], dtype=np.float32)

    def optical_depth(self, depth, origin, rays):
        """Rays are world vectors per metre of image-plane depth (not unit rays)."""
        optical = np.zeros_like(depth, dtype=np.float32)
        active = []
        for zone in self.zones:
            half = np.asarray(zone.scale_xyz) * 0.5
            center = np.asarray(zone.center_xyz) - np.asarray(origin)
            near = np.zeros_like(depth, dtype=np.float32)
            far = depth.astype(np.float32).copy()
            for i in range(3):
                direction = rays[..., i]
                parallel = np.abs(direction) < 1e-8
                v = np.where(parallel, 1.0, direction)
                a, b = (center[i] - half[i]) / v, (center[i] + half[i]) / v
                near = np.maximum(near, np.where(parallel, 0, np.minimum(a, b)))
                far = np.minimum(
                    far,
                    np.where(
                        parallel,
                        np.inf if abs(center[i]) <= half[i] else 0,
                        np.maximum(a, b),
                    ),
                )
            length = np.maximum(0.0, far - near) * np.linalg.norm(rays, axis=-1)
            if length.any() and zone.depth_beta * zone.density > 0:
                optical += zone.depth_beta * zone.density * length
                active.append(f"smoke:{zone.zone_id}")
        return optical, active

    def apply_rgbd(self, rgb, depth, robot_xyz, rays):
        orig_valid = np.isfinite(depth) & (depth > 0)
        # Treat invalid/infinite/window pixels as far-plane (20 m) for RGB haze so smoke has no crisp holes.
        d_for_rgb = np.where(orig_valid, depth.astype(np.float32), 20.0)
        d_for_rgb = np.clip(d_for_rgb, 0.0, 20.0)
        optical, active = self.optical_depth(d_for_rgb, robot_xyz, rays)
        if not active:
            return rgb, depth, []
        tau = np.exp(-optical)
        # 1. Beer-Lambert RGB scattering: I_out = tau * I_in + (1 - tau) * C_smoke
        rgb_out = (
            tau[..., None] * rgb[..., :3].astype(np.float32)
            + (1.0 - tau[..., None]) * self._smoke_rgb
        )
        rgb_out = np.clip(rgb_out, 0, 255).astype(np.uint8)

        # 2. Realistic ToF/stereo depth degradation strictly on originally valid depth pixels
        d_clean = np.where(orig_valid, depth.astype(np.float32), 0.0)
        noise_std = 0.03 + 0.14 * (1.0 - tau)
        d_noisy = (
            d_clean
            + self._rng.normal(0.0, 1.0, size=d_clean.shape).astype(np.float32)
            * noise_std
        )
        # Random dropout holes increase where transmittance tau drops below 0.55
        drop_prob = np.clip((0.55 - tau) * 0.85, 0.0, 0.65)
        drop_mask = self._rng.random(size=d_clean.shape) < drop_prob
        d_noisy[drop_mask] = 0.0
        d_noisy = np.clip(d_noisy, 0.0, 20.0)
        return (
            rgb_out,
            np.where((optical > 0) & orig_valid, d_noisy, depth),
            active,
        )
