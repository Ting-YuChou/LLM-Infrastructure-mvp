"""kernels/fast_launch.py on the CPU: the host-side helpers, the launch key
against Triton's own specialization (where Triton is installed), and when a
launch goes straight to the compiled kernel or back through Triton (with
stand-ins for the kernel)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from serving.nano_vllm.kernels import fast_launch  # noqa: E402
from serving.nano_vllm.kernels.fast_launch import CachedLaunch, arg_key, cdiv, pow2  # noqa: E402
from serving.nano_vllm.kernels.gdn_prefill import copy_slots  # noqa: E402


def _triton_next_power_of_2(n: int) -> int:
    """triton.next_power_of_2's arithmetic (Triton 3.8)."""
    n -= 1
    for shift in (1, 2, 4, 8, 16, 32):
        n |= n >> shift
    return n + 1


def test_host_helpers_are_tritons_arithmetic():
    for n in list(range(0, 5000)) + [12288, 24576, 2**31 + 1, 2**33 + 1]:
        assert pow2(n) == _triton_next_power_of_2(n), n
    for a, b in itertools.product(range(0, 300), (1, 3, 16, 1024)):
        assert cdiv(a, b) == (a + b - 1) // b
    triton = pytest.importorskip("triton")
    for n in (0, 1, 2, 3, 127, 128, 129, 4096, 12288):
        assert pow2(n) == triton.next_power_of_2(n)
    assert all(cdiv(a, 1024) == triton.cdiv(a, 1024) for a in (0, 1, 1023, 1024, 1025, 12288))


def test_the_key_tells_apart_what_triton_specializes_on():
    tensor = torch.empty(64, dtype=torch.bfloat16)
    assert arg_key(tensor) == (torch.bfloat16, True)
    assert arg_key(tensor[1:]) == (torch.bfloat16, False)  # 2 bytes in
    assert arg_key(tensor[8:]) == (torch.bfloat16, True)  # 16 bytes in
    assert arg_key(torch.empty(4, dtype=torch.float32)) != arg_key(torch.empty(4, dtype=torch.int32))
    assert arg_key(1) != arg_key(17) != arg_key(16)
    assert arg_key(16) == arg_key(32) and arg_key(2) == arg_key(3)
    assert arg_key(2**31 - 16) != arg_key(2**31)  # 32 bits, then 64
    assert arg_key(2**63) != arg_key(2**62)  # unsigned 64 bits
    assert arg_key(0.5) == arg_key(2.0) and arg_key(True) == arg_key(False) != arg_key(1)
    assert arg_key(None) is None
    with pytest.raises(TypeError):
        arg_key([1, 2])


def test_one_key_means_one_specialization_to_triton():
    """Over many arguments of each kind: arguments with the same key have
    the same specialization in Triton (the key may split finer, never coarser)."""
    pytest.importorskip("triton")
    from triton.backends.compiler import BaseBackend
    from triton.runtime.jit import native_specialize_impl

    base = torch.empty(4096, dtype=torch.uint8)
    values = [base[offset:].view(torch.uint8) for offset in range(0, 64)]
    values += [torch.empty(16, dtype=dtype) for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.int64)]
    values += [base[offset:].view(torch.uint8)[: 512].view(torch.bfloat16) for offset in range(0, 32, 2)]
    values += list(range(-40, 300)) + [2**31 - 1, 2**31, 2**31 + 16, 2**32, 2**63 - 1, 2**63, 2**64 - 1, -(2**31) - 1]
    values += [0.0, 1.0, 0.5, -3.25, True, False, None]
    seen: dict = {}
    for value in values:
        for specialize, align in ((True, True), (False, True), (True, False)):
            spec = native_specialize_impl(BaseBackend, value, False, specialize, align)
            key = arg_key(value)
            # A parameter's flags are fixed, so compare within one setting.
            assert seen.setdefault((specialize, align, key), spec) == spec, (value, specialize, align)


class _Param:
    def __init__(self, constexpr: bool) -> None:
        self.is_constexpr = constexpr


class _Launcher:
    """A compiled kernel's launcher: records its calls."""

    def __init__(self) -> None:
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)


class _Compiled:
    def __init__(self) -> None:
        self.run = _Launcher()
        self.function = 1234
        self.packed_metadata = ("metadata",)


class _Kernel:
    """A @triton.jit kernel's surface: its parameters, and fn[grid](...),
    which records the launch and returns one compiled kernel."""

    def __init__(self, constexpr: tuple[bool, ...]) -> None:
        self.params = [_Param(flag) for flag in constexpr]
        self.device_caches = {}
        self.launches = []
        self.compiled = _Compiled()

    def __getitem__(self, grid):
        def launch(*args, **options):
            self.launches.append((grid, args, options))
            return self.compiled

        return launch


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(fast_launch, "FAST_LAUNCH", True)
    monkeypatch.setattr(fast_launch, "_current_stream", lambda: 77)
    monkeypatch.setattr(fast_launch, "launch_hooks_set", lambda: False)


def test_a_keys_first_launch_goes_through_triton_and_later_ones_straight_to_the_launcher(fake_cuda):
    kernel = _Kernel((False, False, False, True))
    launch = CachedLaunch(kernel)
    x = torch.empty(32, dtype=torch.bfloat16)
    launch((4, 2), x, 7, 0.5, 64, num_warps=4)
    assert len(kernel.launches) == 1 and kernel.launches[0] == ((4, 2), (x, 7, 0.5, 64), {"num_warps": 4})
    y = torch.empty(32, dtype=torch.bfloat16)
    launch((9,), y, 9, 0.25, 64, num_warps=4)  # same key: another aligned bf16 tensor, int, float
    assert len(kernel.launches) == 1
    # The launcher's arguments: grid, stream, function, metadata, no launch
    # metadata or hooks, then every parameter, the tensor as its pointer.
    assert kernel.compiled.run.calls == [(9, 1, 1, 77, 1234, ("metadata",), None, None, None, y.data_ptr(), 9, 0.25, 64)]


@pytest.mark.parametrize(
    "change",
    ["unaligned", "dtype", "one", "divisible", "constexpr", "options", "constexpr_type"],
)
def test_a_launch_with_another_key_goes_through_triton(fake_cuda, change):
    kernel = _Kernel((False, False, True))
    launch = CachedLaunch(kernel)
    x = torch.empty(64, dtype=torch.bfloat16)
    launch((1,), x, 7, 64, num_warps=4)
    args, options = [x, 7, 64], {"num_warps": 4}
    if change == "unaligned":
        args[0] = x[1:]
    elif change == "dtype":
        args[0] = torch.empty(64, dtype=torch.float16)
    elif change == "one":
        args[1] = 1
    elif change == "divisible":
        args[1] = 16
    elif change == "constexpr":
        args[2] = 128
    elif change == "constexpr_type":
        args[2] = 64.0
    else:
        options = {"num_warps": 8}
    launch((1,), *args, **options)
    assert len(kernel.launches) == 2 and not kernel.compiled.run.calls
    launch((1,), *args, **options)  # now that key's too
    assert len(kernel.launches) == 2 and len(kernel.compiled.run.calls) == 1


@pytest.mark.parametrize("case", ["type", "count", "hook", "grid", "off", "interpreted"])
def test_launches_it_cannot_key_always_go_through_triton(fake_cuda, monkeypatch, case):
    kernel = _Kernel((False, False))
    x = torch.empty(8, dtype=torch.float32)
    args, grid = (x, 3), (2,)
    if case == "type":
        args = (x, [3])
    elif case == "count":
        args = (x,)
    elif case == "hook":
        monkeypatch.setattr(fast_launch, "launch_hooks_set", lambda: True)
    elif case == "grid":
        grid = lambda meta: (2,)  # noqa: E731
    elif case == "off":
        monkeypatch.setattr(fast_launch, "FAST_LAUNCH", False)
    else:
        del kernel.device_caches  # TRITON_INTERPRET's kernels have no compiled variants
    launch = CachedLaunch(kernel)
    for _ in range(3):
        launch(grid, *args)
    assert len(kernel.launches) == 3 and not kernel.compiled.run.calls


def test_the_c_launch_function_is_called_directly_when_the_launcher_would_only_pass_it_on(fake_cuda, monkeypatch):
    kernel = _Kernel((False, True))
    launcher = kernel.compiled.run
    c_calls = []

    def c_launch(*args):
        c_calls.append(args)

    launcher.launch = c_launch
    launcher.global_scratch_size = launcher.profile_scratch_size = 0
    launcher.gsan_enabled = False
    launcher.launch_cooperative_grid, launcher.launch_pdl = False, True
    launcher.arg_annotations, launcher.kernel_signature = ["annotations"], b"signature"
    monkeypatch.setattr(fast_launch, "_c_launch", lambda: c_launch)
    launch = CachedLaunch(kernel)
    x = torch.empty(8, dtype=torch.float32)
    launch((3, 2, 1), x, 32)
    launch((3, 2, 1), x, 32)
    assert c_calls == [
        (3, 2, 1, 77, 1234, False, True, ("metadata",), None, None, None, None, None, ["annotations"], b"signature",
         (x.data_ptr(), 32)),
    ]
    assert not launcher.calls
    # A kernel that needs scratch memory goes through its launcher.
    kernel = _Kernel((False, True))
    kernel.compiled.run.launch = c_launch
    kernel.compiled.run.global_scratch_size, kernel.compiled.run.profile_scratch_size = 256, 0
    kernel.compiled.run.gsan_enabled = False
    launch = CachedLaunch(kernel)
    launch((1,), x, 32)
    launch((1,), x, 32)
    assert len(c_calls) == 1 and len(kernel.compiled.run.calls) == 1


def test_copy_slots_is_index_copy_of_index_select():
    pool = torch.randn(8, 3, 5)
    want = pool.clone()
    src, dst = torch.tensor([1, 4]), torch.tensor([6, 2])
    want.index_copy_(0, dst, want.index_select(0, src))
    copy_slots(pool, src, dst)
    torch.testing.assert_close(pool, want, rtol=0, atol=0)
