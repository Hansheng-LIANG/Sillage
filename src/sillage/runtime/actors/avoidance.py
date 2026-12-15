"""Temporary local detours around moving box footprints."""

import math
from copy import copy
import numpy as np


def steer(grid, state, target, bounds, speed):
    here = (state.x, state.y)
    if not bounds or not speed:
        return None
    live = copy(grid)
    live.free = grid.free.copy()
    for b in bounds:
        lo, hi = b.GetMin(), b.GetMax()
        if hi[2] <= state.z or lo[2] >= state.z + grid.height:
            continue
        a, c = live.cell((lo[0] - 0.35, lo[1] - 0.35))
        d, e = live.cell((hi[0] + 0.35, hi[1] + 0.35))
        live.free[max(a, 0) : max(d + 1, 0), max(c, 0) : max(e + 1, 0)] = False
    if live.clear(here, target) or not grid.clear(here, target):
        return None
    live.cells = np.argwhere(live.free)
    if not live.safe(live.cell(target)):
        return (0.0, 0.0)
    route = live.path(here, target)
    if len(route) < 2:
        return (0.0, 0.0)
    x, y = route[1]
    scale = speed / max(math.dist(here, (x, y)), 1e-6)
    return (x - state.x) * scale, (y - state.y) * scale
