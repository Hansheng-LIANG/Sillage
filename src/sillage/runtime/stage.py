"""Finish Kit's asynchronous load before authoring session-only changes."""

import time


def open_world(path, timeout=120):
    import omni.usd
    import omni.kit.app

    ctx = omni.usd.get_context()
    app = omni.kit.app.get_app()
    if not ctx.open_stage(str(path)):
        raise RuntimeError(f"Cannot open {path}")
    deadline = time.monotonic() + timeout
    quiet = 0
    while quiet < 5:
        app.update()
        quiet = 0 if ctx.get_stage_loading_status()[2] else quiet + 1
        if time.monotonic() > deadline:
            raise TimeoutError(f"Stage still loading {path}")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage
