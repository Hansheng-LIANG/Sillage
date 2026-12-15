"""Task-agnostic multi-modal episode recorder (3rd-person MP4, 1st-person RGB-D, telemetry JSONL)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np


class EpisodeRecorder:
    """Streams synchronized video, depth snapshots, and physical telemetry to disk."""

    def __init__(self, output_dir: str | Path, fps: float = 25.0) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.keyframes_dir = self.output_dir / "keyframes"
        self.keyframes_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps

        self._third_writer = imageio.get_writer(
            str(self.output_dir / "third_person.mp4"),
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=None,
        )
        self._fpv_writer = imageio.get_writer(
            str(self.output_dir / "fpv_rgb.mp4"),
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=None,
        )
        self._telemetry_f = (self.output_dir / "telemetry.jsonl").open("w", encoding="utf-8")
        self._frame_count = 0
        self._depth_samples: list[np.ndarray] = []

    def record_step(
        self,
        telemetry: dict[str, Any],
        third_person_rgb: np.ndarray | None = None,
        fpv_rgb: np.ndarray | None = None,
        fpv_depth: np.ndarray | None = None,
        save_keyframe_tag: str | None = None,
    ) -> None:
        self._telemetry_f.write(json.dumps(telemetry, ensure_ascii=False) + "\n")
        if third_person_rgb is not None:
            rgb3 = np.asarray(third_person_rgb, dtype=np.uint8)
            if rgb3.ndim == 3 and rgb3.shape[-1] == 4:
                rgb3 = rgb3[..., :3]
            self._third_writer.append_data(rgb3)
            if save_keyframe_tag:
                imageio.imwrite(str(self.keyframes_dir / f"{save_keyframe_tag}_3rd.png"), rgb3)

        if fpv_rgb is not None:
            rgbf = np.asarray(fpv_rgb, dtype=np.uint8)
            if rgbf.ndim == 3 and rgbf.shape[-1] == 4:
                rgbf = rgbf[..., :3]
            self._fpv_writer.append_data(rgbf)
            if save_keyframe_tag:
                imageio.imwrite(str(self.keyframes_dir / f"{save_keyframe_tag}_fpv.png"), rgbf)

        if fpv_depth is not None and save_keyframe_tag:
            d = np.nan_to_num(np.asarray(fpv_depth, dtype=np.float32), nan=10.0, posinf=10.0, neginf=0.0)
            self._depth_samples.append(d)
            d_vis = np.clip(d / 8.0 * 255.0, 0, 255).astype(np.uint8)
            imageio.imwrite(str(self.keyframes_dir / f"{save_keyframe_tag}_depth.png"), d_vis)

        self._frame_count += 1

    def close(self, summary: dict[str, Any] | None = None) -> None:
        self._third_writer.close()
        self._fpv_writer.close()
        self._telemetry_f.close()
        if self._depth_samples:
            np.savez_compressed(
                str(self.output_dir / "depth_keyframes.npz"),
                depths=np.stack(self._depth_samples, axis=0),
            )
        meta = {"recorded_frames": self._frame_count, "fps": self.fps}
        if summary:
            meta.update(summary)
        (self.output_dir / "episode_summary.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
