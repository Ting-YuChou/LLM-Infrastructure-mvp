"""A warning for every Triton kernel compiled once serving has begun.

The engine compiles its kernel variants before it serves (the checks at
load, ModelRunner.warm_up_eager, the CUDA graph captures). A variant first
needed by a request is compiled in the middle of a step instead, which holds
up every running request for hundreds of milliseconds or more. With
NANO_LOG_COMPILES=1 the engine installs Triton's compile hooks once its
graphs are captured, and each later compile is logged with its time and
specialization (which pointer arguments were 16-byte aligned, "*i64D" against
"*i64", and which integers were divisible by 16): what a warm-up still misses.
Unset, nothing is installed.
"""

from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

COMPILE_LOG_ENV = "NANO_LOG_COMPILES"
_installed = False


def log_compiles_from_now() -> bool:
    """Install the hooks when NANO_LOG_COMPILES is set (once a process; any
    hooks already there still run). True when they are on."""
    global _installed
    if _installed:
        return True
    if os.environ.get(COMPILE_LOG_ENV, "").strip().lower() not in ("1", "true", "yes"):
        return False
    try:
        from triton import knobs
    except ImportError:  # no Triton (CPU-only installs), or one without knobs
        return False
    runtime = knobs.runtime
    previous_before, previous_after = runtime.jit_cache_hook, runtime.jit_post_compile_hook
    started = threading.local()

    def before(**kwargs):
        started.at = time.perf_counter()
        return previous_before(**kwargs) if previous_before else None

    def after(**kwargs):
        seconds = time.perf_counter() - getattr(started, "at", time.perf_counter())
        fn = kwargs.get("fn")
        logger.warning(
            "nano-vLLM: Triton compiled %s after the warm-up (%.0f ms): %s",
            getattr(fn, "name", fn), seconds * 1e3, str(kwargs.get("repr", ""))[:600],
        )
        return previous_after(**kwargs) if previous_after else None

    runtime.jit_cache_hook = before
    runtime.jit_post_compile_hook = after
    _installed = True
    logger.info("nano-vLLM: logging every Triton compile from now on (%s)", COMPILE_LOG_ENV)
    return True
