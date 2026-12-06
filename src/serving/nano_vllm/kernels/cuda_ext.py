"""JIT build of the CUDA kernels in csrc/ with torch.utils.cpp_extension."""

from __future__ import annotations

import functools
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def load_cuda_extension(source: str = "gemv_bf16"):
    """Build csrc/<source>.cu once per process; None if it cannot be built.

    Needs nvcc matching torch's CUDA version (CUDA_HOME) and ninja. Call it
    before capturing CUDA graphs: compiling inside a capture is not allowed.
    The build is for the current device (its compute capability and shared
    memory per block) and is cached under a name that says so, so GPUs that
    share a cache directory never load each other's.
    """
    try:
        from torch.utils.cpp_extension import load

        import torch

        path = Path(__file__).with_name("csrc") / f"{source}.cu"
        device = torch.cuda.current_device()
        smem = max_smem_per_block(device)
        major, minor = torch.cuda.get_device_capability(device)
        return load(
            name=f"nano_vllm_{source}_sm{major}{minor}_{smem // 1024}k",
            sources=[str(path)],
            extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math", f"-DNANO_MAX_SMEM_BYTES={smem}"],
            verbose=False,
        )
    except Exception:  # pragma: no cover - depends on the CUDA toolchain
        logger.exception("nano-vLLM: building csrc/%s.cu failed; using the PyTorch path", source)
        return None


# Opt-in shared memory per block by compute capability, for a torch whose
# device properties lack shared_memory_per_block_optin.
_SMEM_OPTIN_BY_CC = {(8, 0): 163 * 1024, (8, 7): 163 * 1024, (9, 0): 227 * 1024, (10, 0): 227 * 1024}
_SMEM_OPTIN_DEFAULT = 99 * 1024  # sm_86, sm_89, sm_120


@functools.lru_cache(maxsize=None)
def max_smem_per_block(device_index: int) -> int:  # pragma: no cover - depends on CUDA
    """The device's opt-in dynamic shared memory per block, in bytes (163 KB
    on the A100, 99 KB on sm_120); the CUDA kernels size their pipelines by it."""
    import torch

    props = torch.cuda.get_device_properties(device_index)
    smem = getattr(props, "shared_memory_per_block_optin", 0)
    return int(smem) or _SMEM_OPTIN_BY_CC.get((props.major, props.minor), _SMEM_OPTIN_DEFAULT)
