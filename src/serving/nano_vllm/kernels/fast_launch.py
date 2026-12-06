"""Triton launches without Triton's per-launch Python work (Qwen3.5's kernels).

A launch ``kernel[grid](*args, **options)`` costs 45-70 us of host time on the
A100 VMs: every time, Triton binds the arguments and works out their
specialization, builds a cache key and the launch metadata, and its launcher
calls two (empty) launch hooks. A prompt step's 266 launches took 18.4 ms of
its 47 that way (run q4p's cProfile), time the step's GPU work mostly waited
for. Two host-side helpers cost too: ``triton.next_power_of_2`` and
``triton.cdiv`` are constexpr functions in Triton 3.8, several microseconds a
call; :func:`pow2` and :func:`cdiv` are the same arithmetic.

:class:`CachedLaunch` launches one kernel. It keeps the compiled kernel of each
specialization it has launched, under a key of what Triton specializes on for
the arguments these kernels take:

- a tensor: its dtype and whether its data pointer is 16-byte aligned;
- an int: whether it is 1 (Triton makes that argument a constant), whether 16
  divides it, and its range (32-bit, 64-bit, unsigned 64-bit);
- a float or a bool: nothing; None: a constant;
- a constexpr parameter: its value and type; and the launch options
  (num_warps, ...).

That is everything Triton 3.8's specialization (native_specialize_impl) reads
for these types, so launches with one key run one compiled kernel; the key may
tell apart more than Triton does, never less (tests/unit/test_nano_vllm_qwen35_fast_launch.py
checks it against Triton's). The first launch of a key goes through Triton,
which compiles the kernel or finds it; later ones go to the compiled kernel's
launcher directly, without launch metadata, each tensor passed as its data
pointer (the launcher then skips a data_ptr() call and a cuPointerGetAttribute
check a tensor). Any other argument type, a launch
hook (a profiler's), a callable grid or an interpreted kernel
(TRITON_INTERPRET) sends the launch through Triton, as ``NANO_FAST_LAUNCH=0``
does for every launch (for comparisons).

Callers pass every parameter of the kernel positionally, constexpr ones too,
in the kernel's order.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch

try:  # pragma: no cover - exercised only in CUDA/Triton environments
    import triton
    from triton import knobs as _knobs

    TRITON_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - default on CPU-only hosts
    triton = None
    _knobs = None
    TRITON_AVAILABLE = False

FAST_LAUNCH = os.environ.get("NANO_FAST_LAUNCH", "1") != "0"

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_U64_MIN = 1 << 63


def pow2(n: int) -> int:
    """``triton.next_power_of_2`` on the host: the smallest power of two that
    is at least ``n`` (0 for 0)."""
    return 1 << (n - 1).bit_length() if n > 0 else 0


def cdiv(a: int, b: int) -> int:
    """``triton.cdiv`` on the host: a / b rounded up."""
    return -(-a // b)


def arg_key(arg: Any) -> Any:
    """What Triton specializes a (non-constexpr) argument on, as
    :class:`CachedLaunch` keys it; TypeError for a type it does not key."""
    if isinstance(arg, torch.Tensor):
        return arg.dtype, not arg.data_ptr() & 15
    if arg is None:
        return None
    kind = type(arg)
    if kind is int:
        return arg == 1, not arg & 15, _I32_MIN <= arg <= _I32_MAX, arg >= _U64_MIN
    if kind is float:
        return "fp32"
    if kind is bool:
        return "u1"
    raise TypeError(f"no launch key for an argument of type {kind.__name__}")


def launch_hooks_set() -> bool:
    """Whether a launch hook (a profiler's) wants Triton's launch metadata."""
    if _knobs is None:
        return False
    runtime = _knobs.runtime
    enter, leave = runtime.launch_enter_hook, runtime.launch_exit_hook
    # Triton 3.8's hooks are chains of calls, empty unless someone adds one.
    return bool(getattr(enter, "calls", enter)) or bool(getattr(leave, "calls", leave))


def _current_stream() -> int:
    return torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())


_C_LAUNCH: list = []


def _c_launch() -> Any:
    """Triton's C launch function, which a compiled kernel's launcher calls."""
    if not _C_LAUNCH:
        try:
            _C_LAUNCH.append(triton.runtime.driver.active.utils.launch)
        except Exception:  # pragma: no cover - another Triton or backend
            _C_LAUNCH.append(None)
    return _C_LAUNCH[0]


def compiled_variant(kernel: Any) -> tuple:
    """What a launch of a compiled kernel needs: (its launcher, its function,
    its packed metadata, and the C launch function with the launcher's own
    arguments for it, or None). The C function directly when the kernel needs
    no scratch memory and no sanitizer (what the launcher's ``__call__`` does
    then is call it with these); otherwise the launcher."""
    launcher = kernel.run  # the compiled kernel's handles exist after its first launch
    direct = None
    launch = getattr(launcher, "launch", None)
    if (
        launch is not None
        and launch is _c_launch()
        and getattr(launcher, "global_scratch_size", None) == 0
        and getattr(launcher, "profile_scratch_size", None) == 0
        and getattr(launcher, "gsan_enabled", None) is False
    ):
        direct = (
            launch, launcher.launch_cooperative_grid, launcher.launch_pdl, launcher.arg_annotations,
            launcher.kernel_signature,
        )
    return launcher, kernel.function, kernel.packed_metadata, direct


class CachedLaunch:
    """``CachedLaunch(fn)(grid, *args, **options)`` launches the ``@triton.jit``
    kernel ``fn`` as ``fn[grid](*args, **options)`` does (module docstring).
    ``args``: every parameter of ``fn``, in order, constexpr ones too."""

    def __init__(self, fn: Any) -> None:
        self.fn = fn
        params = getattr(fn, "params", None)
        # An interpreted kernel (TRITON_INTERPRET=1) has no compiled variants.
        self.fast = FAST_LAUNCH and params is not None and hasattr(fn, "device_caches")
        self.constexpr = tuple(bool(param.is_constexpr) for param in params) if params is not None else ()
        self.variants: dict[tuple, tuple] = {}

    def key(self, args: tuple, options: dict) -> Optional[tuple[tuple, tuple]]:
        """(the launch's key, its arguments for the launcher: each tensor as
        its data pointer), or None when the launch has to go through Triton.
        The launcher takes a pointer as an int as it is; a tensor costs it a
        call of data_ptr() and a cuPointerGetAttribute check, and the launch's
        first time through Triton has checked a tensor of this key."""
        if len(args) != len(self.constexpr):
            return None
        key: list = [tuple(options.items())]
        values: list = []
        for arg, constexpr in zip(args, self.constexpr):
            if constexpr:
                # With its type: 1, 1.0 and True are one key but three
                # constants to Triton.
                key.append((type(arg), arg))
            elif isinstance(arg, torch.Tensor):
                pointer = arg.data_ptr()
                key.append((arg.dtype, not pointer & 15))
                values.append(pointer)
                continue
            elif arg is None:
                key.append(None)
            else:
                kind = type(arg)
                if kind is int:
                    key.append((arg == 1, not arg & 15, _I32_MIN <= arg <= _I32_MAX, arg >= _U64_MIN))
                elif kind is float:
                    key.append("fp32")
                elif kind is bool:
                    key.append("u1")
                else:
                    return None
            values.append(arg)
        return tuple(key), tuple(values)

    def __call__(self, grid: tuple, *args: Any, **options: Any) -> None:
        keyed = self.key(args, options) if self.fast and type(grid) is tuple else None
        key = None
        if keyed is not None:
            key, values = keyed
            try:
                variant = self.variants.get(key)
            except TypeError:  # a constexpr value that cannot be a key
                key = variant = None
            if variant is not None and not launch_hooks_set():
                launcher, function, metadata, direct = variant
                size = len(grid)
                x = grid[0]
                y = grid[1] if size > 1 else 1
                z = grid[2] if size > 2 else 1
                stream = _current_stream()
                if direct is None:
                    launcher(x, y, z, stream, function, metadata, None, None, None, *values)
                else:
                    launch, cooperative, pdl, annotations, signature = direct
                    launch(
                        x, y, z, stream, function, cooperative, pdl, metadata, None, None, None, None, None,
                        annotations, signature, values,
                    )
                return
        kernel = self.fn[grid](*args, **options)
        if key is not None and kernel is not None:
            self.variants[key] = compiled_variant(kernel)
