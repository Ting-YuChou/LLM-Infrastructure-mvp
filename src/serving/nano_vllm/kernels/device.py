"""Which launch tables a GPU takes.

Every table in this package was tuned on an A100 and stays as it is: that is
the default profile, and what any GPU without a profile of its own runs.
Another GPU gets a profile here and entries under its name next to the
tables it changes (w4a16.py, paged_attention.py, ...), so nothing tuned for
one GPU moves another. SM counts and shared memory per block stay inputs of
the launch formulas, read from the device.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

DEFAULT_PROFILE = "a100"
SM120_PROFILE = "sm120"  # Blackwell RTX (Colab's G4, an RTX PRO 6000): 99 KB of shared memory per block
PROFILES = (DEFAULT_PROFILE, SM120_PROFILE)
# Forces a profile, e.g. "a100" on a G4 to time the A100's tables next to its own.
PROFILE_ENV = "NANO_VLLM_DEVICE_PROFILE"
# The A100's opt-in shared memory per block (cudaDevAttrMaxSharedMemoryPerBlockOptin).
A100_SMEM_BYTES = 163 * 1024


def profile_for(major: int, minor: int, override: Optional[str] = None) -> str:
    """The profile of a compute capability, or ``override`` when given."""
    if override:
        if override not in PROFILES:
            raise ValueError(f"{PROFILE_ENV} must be one of {PROFILES}, got {override!r}")
        return override
    return SM120_PROFILE if major == 12 else DEFAULT_PROFILE


@functools.lru_cache(maxsize=None)
def device_profile(device_index: int) -> str:  # pragma: no cover - depends on CUDA
    import torch

    return profile_for(*torch.cuda.get_device_capability(device_index), os.getenv(PROFILE_ENV))
