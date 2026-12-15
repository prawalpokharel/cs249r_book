"""A vLLM general plugin that times each decode step on every TP rank with CUDA events.

vLLM calls ``register`` in every process it starts, several times in some. With no
``TP_DECODE_PROBE_FILE`` in the environment it does nothing at all. With one, it
installs the patches in ``runtime`` once per process and records each load in the
control file, so the runner can check that every process has it.

vLLM 0.6.4 catches and only logs a plugin's errors, and 0.35.0 does not catch them,
so ``register`` never raises. It records a failed load in the control file instead.
"""

from __future__ import annotations

import os

ENV = "TP_DECODE_PROBE_FILE"


def register() -> None:
    path = os.environ.get(ENV)
    if not path:
        return
    try:
        from . import runtime

        runtime.install(path)
    except Exception:
        try:
            from . import control

            control.Control(path).register(os.getpid(), control.FAILED)
        except Exception:
            pass
