"""Capture actual post-solver state at each Isaac Lab decimation substep."""

from isaaclab.managers import (
    DatasetExportMode,
    RecorderManagerBaseCfg,
    RecorderTerm,
    RecorderTermCfg,
)
from isaaclab.utils import configclass
import os
import torch


class PhysicsSample(RecorderTerm):
    def record_post_physics_decimation_step(self):
        # InteractiveScene updates its cached tensors after this callback.
        # Read the post-step PhysX view directly; copy before the next solver step.
        view = self._env.scene["robot"].root_physx_view
        sample = torch.cat(
            (
                view.get_root_transforms(),
                view.get_root_velocities(),
                view.get_dof_positions(),
                view.get_dof_velocities(),
            ),
            dim=1,
        )
        self._env.m3_substeps.append(sample[0])
        if getattr(self._env, "m3_pairs", None):
            self._env.m3_pairs.record()
        return None, None


@configclass
class PhysicsRecorderCfg(RecorderManagerBaseCfg):
    dataset_export_mode: DatasetExportMode = DatasetExportMode.EXPORT_NONE
    dataset_export_dir_path: str = os.path.join(
        os.environ.get("SILLAGE_OUTPUT_DIR", "."), "runs", "m3"
    )
    state: RecorderTermCfg = RecorderTermCfg(class_type=PhysicsSample)
