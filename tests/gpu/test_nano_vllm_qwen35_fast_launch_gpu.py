"""GPU checks for kernels/fast_launch.py: cached launches compute what
Triton's launches do (a kernel of its own, and the toy model's whole paged
path, prefill steps with snapshots included), straight to the C launch
function on the Triton the VMs run, and inside CUDA graphs.

Run on Colab by `benchmarks/qwen35/run_qwen35.sh` (tests step); on a machine
without CUDA every test here is skipped.
"""

import contextlib
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "unit"))

from tiny_qwen35 import PagedDriver, grouped_prefill, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.kernels.gated_attention as gated_attention  # noqa: E402
import serving.nano_vllm.kernels.gdn as gdn  # noqa: E402
import serving.nano_vllm.kernels.gdn_prefill as gdn_prefill  # noqa: E402
import serving.nano_vllm.kernels.scaled_rmsnorm as scaled_rmsnorm  # noqa: E402
import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels.fast_launch import CachedLaunch  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402

# tests/gpu/test_nano_vllm_qwen35_gpu.py's sizes.
SIZES = dict(
    vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
    num_attention_heads=8, num_key_value_heads=2, head_dim=64,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
)
BLOCK_SIZE = 16


@triton.jit
def _axpy_kernel(x_ptr, y_ptr, out_ptr, n, scale, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x * scale + y, mask=mask)


def _axpy(launch, x, y, out, scale=0.5, block=256):
    n = x.shape[0]
    launch((triton.cdiv(n, block),), x, y, out, n, scale, block)
    return out


def test_cached_launches_compute_what_tritons_do():
    launch = CachedLaunch(_axpy_kernel)
    assert launch.fast
    base = torch.randn(4096 + 8, device="cuda")
    # Sizes that are 1, divisible by 16 or not, and pointers aligned to 16
    # bytes or not: each a key (and a variant to Triton) of its own.
    for n, offset, scale in ((1000, 0, 0.5), (1000, 0, 2.0), (1, 0, 0.5), (32, 0, 0.5), (17, 1, 0.5), (4096, 2, 1.5)):
        for _ in range(2):  # the key's first launch through Triton, then straight to the launcher
            x, y = base[offset : offset + n], base[8 : 8 + n].flip(0).contiguous()
            out = torch.empty(n, device="cuda")
            _axpy(launch, x, y, out, scale)
            torch.testing.assert_close(out, x * scale + y)
    assert len(launch.variants) == 5  # 1000 and its other scale share one
    # On the Triton the VMs run, every variant goes to the C launch function.
    assert all(variant[3] is not None for variant in launch.variants.values())


def test_a_cached_launch_inside_a_cuda_graph_replays():
    launch = CachedLaunch(_axpy_kernel)
    x, y, out = (torch.randn(3000, device="cuda") for _ in range(3))
    _axpy(launch, x, y, out)  # through Triton: the variant is cached before the capture
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _axpy(launch, x, y, out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _axpy(launch, x, y, out)
    x.copy_(torch.randn_like(x))
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x * 0.5 + y)


# --- the model's launches -----------------------------------------------------

MODULES = (scaled_rmsnorm, gdn, gdn_prefill, gated_attention, qwen35)


def _launchers():
    return [value for module in MODULES for value in vars(module).values() if isinstance(value, CachedLaunch)]


@contextlib.contextmanager
def _fast(flag):
    launchers = _launchers()
    saved = [launcher.fast for launcher in launchers]
    for launcher in launchers:
        launcher.fast = flag
    try:
        yield launchers
    finally:
        for launcher, fast in zip(launchers, saved):
            launcher.fast = fast


class _Counting:
    """A kernel's Triton launches, counted."""

    def __init__(self, fn):
        self.fn, self.count = fn, 0

    def __getitem__(self, grid):
        self.count += 1
        return self.fn[grid]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_fast_launch_gpu") / "toy"
    write_toy_checkpoint(path, **SIZES)
    return path


def _ids(count, seed=0):
    return torch.randint(0, SIZES["vocab_size"], (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def _run(model):
    """tiny_qwen35.GROUPED_PREFILL (prefill steps beside a decode row), then a
    mixed step with snapshots and decode steps: every logit and state."""
    cache, _, logits = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    driver = PagedDriver(model, num_blocks=64, num_state_slots=8, block_size=BLOCK_SIZE)
    prompts = {0: _ids(90, 1), 1: _ids(70, 2), 2: _ids(37, 3)}
    out = [driver.step([(0, prompts[0][:80]), (2, prompts[2][:5])])]
    out.append(driver.step(
        [(0, prompts[0][80:81]), (1, prompts[1]), (2, prompts[2][5:])], snapshots=[(1, 2, 5), (1, 64, 6), (2, 30, 7)]
    ))
    for step in range(3):
        out.append(driver.step([(0, [prompts[0][81 + step]]), (1, [prompts[1][step]]), (2, [prompts[2][step]])]))
    tensors = [logits[slot] for slot in sorted(logits)] + out
    for pool in (cache, driver.cache):
        tensors += list(pool.recurrent_states) + list(pool.conv_states)
    return [tensor.clone() for tensor in tensors]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_the_models_launches_give_tritons_bits(checkpoint, dtype):
    """Every kernel on (the engine's defaults): the model's logits and states
    through cached launches are the bits of the same steps through Triton's
    own launches, and a second pass launches nothing through Triton."""
    model = NanoQwen35ForCausalLM.from_pretrained(
        checkpoint, device="cuda", dtype=dtype, attention_backend="triton", linear_backend="triton"
    )
    model.gdn_backend = model.gdn_prefill_backend = model.norm_backend = model.fuse_backend = "triton"
    assert model.gdn_prefill_build is not None and model.gdn_warps is not None
    with _fast(False):
        want = _run(model)
    with _fast(True) as launchers:
        first = _run(model)  # each key's first launch through Triton
        counting = [_Counting(launcher.fn) for launcher in launchers]
        for launcher, counter in zip(launchers, counting):
            launcher.fn = counter
        try:
            second = _run(model)
        finally:
            for launcher, counter in zip(launchers, counting):
                launcher.fn = counter.fn
    assert sum(counter.count for counter in counting) == 0
    used = [launcher for launcher in launchers if launcher.variants]
    # The norms, the decode and prefill kernels, the copies of the snapshots, SiLU.
    assert {qwen35._SILU_AND_MUL, gdn_prefill._COPY_SLOTS, gdn._GDN_DECODE, scaled_rmsnorm._ADD_SCALED_RMS_NORM} <= set(used)
    for got in (first, second):
        assert len(got) == len(want)
        for index, (a, b) in enumerate(zip(got, want)):
            assert torch.equal(a, b), index


def test_copy_slots_on_the_device_is_index_copy_of_index_select():
    pool = torch.randn(9, 32, 128, 128, device="cuda")
    want = pool.clone()
    src, dst = torch.tensor([4, 0, 6], device="cuda"), torch.tensor([7, 2, 8], device="cuda")
    want.index_copy_(0, dst, want.index_select(0, src))
    gdn_prefill.copy_slots(pool, src, dst)
    assert torch.equal(pool, want)
