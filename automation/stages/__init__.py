"""One function per pipeline stage, each ``stage(run: RunState) -> None``.

``automation.orchestrator.STAGES`` is the order they run in. A stage reads its
options and paths from the run, adds problems to ``run.result.failures``, and
calls ``run.abort(reason)`` when the later stages must not start.

Heavy modules are imported inside the stage, so a skipped stage costs nothing.
"""
