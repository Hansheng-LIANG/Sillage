"""Lens occlusion, independent of physical pedestrians."""

import numpy as np
from sillage.runtime.actors.manager import ActorManager


class LensOcclusion:
    def __init__(self, spec):
        self.lens_occlusions = [
            o for o in spec.disturbances.occlusions if o.kind == "lens_smudge"
        ]
        self._smudge_mask = None

    def apply_lens_smudge(self, rgb: np.ndarray) -> tuple[np.ndarray, bool]:
        """Apply persistent translucent corner dust/droplet smudge when configured."""
        if not self.lens_occlusions:
            return rgb, False
        h, w = rgb.shape[:2]
        if self._smudge_mask is None or self._smudge_mask.shape[:2] != (h, w):
            cov = max(o.coverage_ratio for o in self.lens_occlusions)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            b1 = np.exp(
                -(
                    ((xx - w * 0.84) / (w * 0.14)) ** 2
                    + ((yy - h * 0.20) / (h * 0.18)) ** 2
                )
            )
            b2 = np.exp(
                -(
                    ((xx - w * 0.16) / (w * 0.12)) ** 2
                    + ((yy - h * 0.78) / (h * 0.15)) ** 2
                )
            )
            self._smudge_mask = np.clip(
                (b1 + 0.7 * b2) * min(0.85, cov * 2.4), 0.0, 0.75
            )[..., None]

        smudge_color = np.array([150.0, 146.0, 138.0], dtype=np.float32)
        out = (1.0 - self._smudge_mask) * rgb[..., :3].astype(
            np.float32
        ) + self._smudge_mask * smudge_color
        return np.clip(out, 0, 255).astype(np.uint8), True


class OcclusionAndActorController(ActorManager, LensOcclusion):
    """M2 compatibility entry point."""

    def __init__(self, spec):
        ActorManager.__init__(self, spec)
        LensOcclusion.__init__(self, spec)
