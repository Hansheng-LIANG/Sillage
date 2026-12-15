"""Lossless per-stream records keyed by integer simulation step."""

from pathlib import Path
import json
import numpy as np


class Streams:
    def __init__(self, directory, metadata):
        import h5py

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(directory / "streams.h5", "x")
        self.file.attrs["metadata"] = json.dumps(metadata)
        self.file.attrs["closed_cleanly"] = False

    def append(self, key, tick, **data):
        g = self.file.require_group(key)
        n = int(g.attrs.get("count", 0))
        if n and tick <= g["tick"][n - 1]:
            raise ValueError(f"Nonmonotonic {key} stream")
        record = {k: np.asarray(v) for k, v in dict(tick=tick, **data).items()}
        if n and set(record) != set(g):
            raise ValueError(f"Changed {key} fields")
        if n:
            for k, a in record.items():
                ds = g[k]
                if a.shape != ds.shape[1:] or a.dtype != ds.dtype:
                    raise ValueError(f"Schema changed for {k}")
        for k, a in record.items():
            if not n:
                shape = (0, *a.shape)
                options = (
                    dict(chunks=(1, *a.shape), compression="lzf") if a.ndim >= 2 else {}
                )
                g.create_dataset(
                    k, shape=shape, maxshape=(None, *a.shape), dtype=a.dtype, **options
                )
            ds = g[k]
            ds.resize(n + 1, axis=0)
            ds[n] = a
        g.attrs["count"] = n + 1
        if n % 100 == 0:
            self.file.flush()

    def close(self, complete=True):
        if self.file is not None:
            self.file.attrs["closed_cleanly"] = complete
            self.file.close()
            self.file = None
