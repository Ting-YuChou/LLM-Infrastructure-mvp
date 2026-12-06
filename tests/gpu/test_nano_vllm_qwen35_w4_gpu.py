"""GPU checks for Qwen3.5's W4A16 path: csrc/w4a16_g32.cu's kernels
(kernels/w4a16_g32.py) against PyTorch, and a pack-quantized checkpoint
through the model, the decode graphs and the engine.

Run on Colab by `benchmarks/qwen35/run_qwen35.sh` (tests step); on a machine
without CUDA every test here is skipped.
"""

import dataclasses
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "unit"))

import torch.nn.functional as F  # noqa: E402
from tiny_qwen35 import grouped_prefill, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.block_manager import BlockManager  # noqa: E402
from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.core import EngineCore, EngineRequest, load_model  # noqa: E402
from serving.nano_vllm.kernels import w4a16_g32  # noqa: E402
from serving.nano_vllm.kernels.cuda_ext import load_cuda_extension  # noqa: E402
from serving.nano_vllm.kernels.dense_rows import DENSE_ROWS_MAX_ROWS  # noqa: E402
from serving.nano_vllm.kernels.w4a16 import tiled_chunk_rows, w4a16_workspace  # noqa: E402
from serving.nano_vllm.kernels.w4a16_g32 import (  # noqa: E402
    W4G32_CONFIG,
    W4G32_EXTENSION,
    W4G32_LARGE_AHEAD,
    W4G32_LARGE_CHUNK_ROWS,
    W4G32_LARGE_EXTENSION,
    W4G32_LARGE_MAX_CHUNKS,
    W4G32_MAX_ROWS,
    W4G32_TILES_BY_MT,
    W4G32Weight,
    dequantize_w4g32,
    pack_w4g32,
    w4g32_large_launches,
    w4g32_launches,
    w4g32_linear,
)
from serving.nano_vllm.model_runner import ModelRunner  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM, Qwen35Config  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.sequence import Sequence  # noqa: E402
from serving.nano_vllm.state_pool import StatePool  # noqa: E402

BF16 = torch.bfloat16
# The 9B model's projections as nano stacks them: (quantized rows, inputs, rows kept in bf16).
SHAPES_9B = [(12288, 4096, 64), (10240, 4096, 0), (4096, 4096, 0), (24576, 4096, 0), (4096, 12288, 0)]
ROWS = (1, 2, 16, 17, 32, 33, 48, 64, 65, 96, 128, 200, 512)


def _weight(n, k, dense=0, seed=0):
    """Random codes, scales that differ twenty-fold between groups (a scale
    read from the wrong group shows), ``dense`` rows after them."""
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), generator=generator, dtype=torch.uint8)
    scales = (torch.rand(n, k // 32, generator=generator) * 0.02 + 0.001).to(BF16)
    rows = (torch.randn(dense, k, generator=generator) * 0.05).to(BF16).cuda() if dense else None
    return pack_w4g32(codes.cuda(), scales.cuda(), rows)


def _x(rows, k, seed=0):
    return torch.randn(rows, k, generator=torch.Generator().manual_seed(100 + seed)).to(BF16).cuda()


def _close(got, want):
    """The kernel against the fp32 product rounded to bf16: both add the same
    products in fp32 in another order, so nearly every output has the same
    bits and the rest sit on the next bf16."""
    assert got.dtype == want.dtype == BF16 and got.shape == want.shape
    got, want = got.float(), want.float()
    error = (got - want).abs()
    bound = 2.0**-7 * want.abs() + 1e-4 * want.square().mean().sqrt()
    assert bool((error <= bound).all()), f"max error {float(error.max())} at {int(error.argmax())}"
    assert float((got == want).float().mean()) > 0.9


@pytest.mark.parametrize("n,k,dense", SHAPES_9B)
def test_the_kernel_matches_pytorch_at_the_9b_shapes(n, k, dense):
    weight = _weight(n, k, dense)
    full = dequantize_w4g32(weight, use_extension=False).float()
    for rows in ROWS:
        x = _x(rows, k, seed=rows)
        got = w4g32_linear(x, weight)
        assert got.shape == (rows, n + dense)
        _close(got[:, :n], F.linear(x.float(), full[:n]).to(BF16))
        if dense:  # cuBLAS on bf16, as for any weight kept in bf16 (two bf16 off the fp32 product at times)
            assert torch.equal(got[:, n:], F.linear(x, weight.dense))


@pytest.mark.parametrize("rows", [1, 20, 40, 64, 100, 300])
def test_every_built_tile_and_grid_matches(rows):
    """Every tile built for the rows, on grids from one block (a block walks
    every slice) to more blocks than tiles, and grids whose stripes end inside
    a slice (blocks meet in the fp32 slots)."""
    n, k = 1024, 768
    weight = _weight(n, k, dense=8, seed=1)
    x = _x(rows, k, seed=rows)
    want = F.linear(x.float(), dequantize_w4g32(weight, use_extension=False)[:n].float()).to(BF16)
    mt = tiled_chunk_rows(rows)[1] // 16
    assert len(W4G32_TILES_BY_MT[mt]) == 3
    for tile in W4G32_TILES_BY_MT[mt]:
        for grid in (1, 5, 7, 108, 400):
            _close(w4g32_linear(x, weight, {"tile": tile, "grid": grid})[:, :n], want)
    _, counters = w4a16_workspace(x.device, n)
    assert int(counters.abs().sum()) == 0


def test_the_dequantize_kernel_gives_pytorchs_bits():
    for n, k, dense in ((256, 384, 8), (12288, 4096, 64), (4096, 12288, 0)):
        weight = _weight(n, k, dense, seed=2)
        got = dequantize_w4g32(weight)
        assert got.dtype == BF16 and got.shape == (n + dense, k)
        assert torch.equal(got, dequantize_w4g32(weight, use_extension=False))


def test_dense_rows_follow_the_quantized_columns():
    weight = _weight(512, 256, dense=16, seed=3)
    bare = W4G32Weight(weight.qweight, weight.scales)
    for rows in (1, 33, 130):
        x = _x(rows, 256, seed=rows)
        out = w4g32_linear(x, weight)
        assert out.shape == (rows, 528)
        assert torch.equal(out[:, :512], w4g32_linear(x, bare))
        assert torch.equal(out[:, 512:], F.linear(x, weight.dense))


def test_the_kernel_writes_only_its_columns_of_a_wider_row():
    extension = load_cuda_extension(W4G32_EXTENSION)
    assert extension is not None
    weight = _weight(256, 384, seed=4)
    x = _x(70, 384)
    _, counters = w4a16_workspace(x.device, 256)
    out = torch.full((70, 280), 7.0, dtype=BF16, device="cuda")
    extension.gemm_w4g32(x, weight.qweight, weight.scales, counters, out, 16, 64, 128, 108)
    assert torch.equal(out[:, 16:272], w4g32_linear(x, weight, {"tile": "64x128", "grid": 108}))
    assert bool((out[:, :16] == 7).all()) and bool((out[:, 272:] == 7).all())


def test_repeat_calls_give_the_same_bits_and_leave_the_counters_zeroed():
    weight = _weight(4096, 4096, seed=5)
    for rows in (1, 64, 200):
        x = _x(rows, 4096, seed=rows)
        first = w4g32_linear(x, weight)
        for _ in range(5):
            assert torch.equal(w4g32_linear(x, weight), first)
    _, counters = w4a16_workspace(torch.device("cuda", torch.cuda.current_device()), 4096)
    assert int(counters.abs().sum()) == 0


def test_a_rows_output_does_not_depend_on_the_rows_beside_it():
    """A decode graph pads its batch, and a row must come out as it does alone."""
    weight = _weight(4096, 4096, seed=6)
    x = _x(64, 4096)
    alone = w4g32_linear(x[:3], weight)
    for rows in (4, 16):  # the same m16 tiles, so the same kernel
        assert torch.equal(w4g32_linear(x[:rows], weight)[:3], alone)


def test_what_a_launch_does_not_take_goes_through_the_dequantized_weight():
    weight = _weight(256, 384, dense=8, seed=7)
    full = dequantize_w4g32(weight)
    x = _x(W4G32_CONFIG["max_rows"] + 88, 384)
    assert torch.equal(w4g32_linear(x, weight), F.linear(x, full))
    assert torch.equal(w4g32_linear(x[:17], weight, {"max_rows": 16}), F.linear(x[:17], full))
    as_float = w4g32_linear(x[:4].float(), weight)  # another dtype than the scales'
    assert as_float.dtype == torch.float32
    torch.testing.assert_close(as_float, F.linear(x[:4].float(), full.float()))
    assert w4g32_linear(x[:0], weight).shape == (0, 264)


@pytest.mark.parametrize("n, k, dense", [(256, 384, 8), (12288, 4096, 64)])
def test_rows_past_a_launch_go_in_further_launches(n, k, dense):
    """Each launch's rows come out as that launch alone gives them, the dense
    rows' columns after them (within rounding), at any row count up to max_rows."""
    weight = _weight(n, k, dense=dense, seed=9)
    full = dequantize_w4g32(weight)
    x = _x(3 * W4G32_MAX_ROWS, k)
    for rows in (W4G32_MAX_ROWS + 1, 600, 1040, 3 * W4G32_MAX_ROWS):
        out = w4g32_linear(x[:rows], weight, {"max_rows": 3 * W4G32_MAX_ROWS})
        assert out.shape == (rows, n + dense)
        start = 0
        for part in w4g32_launches(rows):
            # The quantized columns; the dense rows' are cuBLAS's, whose bits depend on the row count.
            assert torch.equal(out[start : start + part, :n], w4g32_linear(x[start : start + part], weight)[:, :n])
            start += part
        want = F.linear(x[:rows].float(), full.float())
        assert (out.float() - want).abs().mean() <= 2e-2 * want.abs().mean()
    _, counters = w4a16_workspace(torch.device("cuda", torch.cuda.current_device()), n)
    assert int(counters.abs().sum()) == 0


def test_the_extension_checks_its_arguments():
    extension = load_cuda_extension(W4G32_EXTENSION)
    weight = _weight(256, 384, seed=8)
    x = _x(4, 384)
    _, counters = w4a16_workspace(x.device, 256)
    out = torch.empty(4, 264, dtype=BF16, device="cuda")

    def launch(x=x, scales=weight.scales, out=out, col0=0, tile=(128, 128)):
        extension.gemm_w4g32(x, weight.qweight, scales, counters, out, col0, *tile, 108)

    launch()
    with pytest.raises(RuntimeError, match="col0"):
        launch(col0=4)
    with pytest.raises(RuntimeError, match="col0"):
        launch(col0=16)  # 16 + 256 columns in rows of 264
    with pytest.raises(RuntimeError, match="no kernel built"):
        launch(tile=(64, 128))  # built from 33 rows a chunk
    with pytest.raises(RuntimeError, match="must divide"):
        launch(tile=(256, 128))  # K = 384
    with pytest.raises(RuntimeError, match="bf16"):
        launch(x=x.float())
    with pytest.raises(RuntimeError, match="rows per launch"):
        launch(x=_x(600, 384), out=torch.empty(600, 264, dtype=BF16, device="cuda"))
    with pytest.raises(RuntimeError, match="scales must be"):
        launch(scales=weight.scales[:4].contiguous())
    with pytest.raises(RuntimeError, match="out must be"):
        extension.dequantize_w4g32(weight.qweight, weight.scales, torch.empty(128, 384, dtype=BF16, device="cuda"))


# --- the kernel of prefill-sized batches (csrc/w4a16_g32_large.cu) -------------

LARGE = {"large": True, "max_rows": 0}  # every row count through gemm_w4g32_large


def _large(x, weight, out, chunk, ahead, grid, col0=0):
    extension = load_cuda_extension(W4G32_LARGE_EXTENSION)
    assert extension is not None
    _, counters = w4a16_workspace(x.device, weight.quantized_rows)
    extension.gemm_w4g32_large(x, weight.qweight, weight.scales, counters, out, col0, chunk, ahead, grid)
    return out


@pytest.mark.parametrize("n,k,dense", SHAPES_9B)
def test_the_large_kernel_matches_pytorch_at_the_9b_shapes(n, k, dense):
    weight = _weight(n, k, dense)
    full = dequantize_w4g32(weight, use_extension=False).float()
    for rows in (1, 130, 513, 900, 1024, 2048, 2100):  # the last in two launches
        x = _x(rows, k, seed=rows)
        want = F.linear(x.float(), full[:n]).to(BF16)
        for ahead in W4G32_LARGE_AHEAD:
            got = w4g32_linear(x, weight, {**LARGE, "large_ahead": ahead})
            assert got.shape == (rows, n + dense)
            _close(got[:, :n], want)
            if dense:
                assert torch.equal(got[:, n:], F.linear(x, weight.dense))
    _, counters = w4a16_workspace(x.device, n)
    assert int(counters.abs().sum()) == 0


@pytest.mark.parametrize("rows", [1, 100, 129, 300, 700, 1000])
def test_every_large_build_and_grid_matches(rows):
    """Every chunk size that takes the rows and both depths of the loads, on
    grids from one block a chunk (a block walks every slice) through stripes
    that end inside slices (blocks meet in the fp32 slots) to a tile a block."""
    n, k = 1024, 768
    weight = _weight(n, k, seed=1)
    x = _x(rows, k, seed=rows)
    want = F.linear(x.float(), dequantize_w4g32(weight, use_extension=False).float()).to(BF16)
    for chunk in W4G32_LARGE_CHUNK_ROWS:
        if -(-rows // chunk) > W4G32_LARGE_MAX_CHUNKS:
            continue
        for ahead in W4G32_LARGE_AHEAD:
            for grid in (1, 5, 7, 23, 108, 400):
                _close(_large(x, weight, torch.empty(rows, n, dtype=BF16, device="cuda"), chunk, ahead, grid), want)
    _, counters = w4a16_workspace(x.device, n)
    assert int(counters.abs().sum()) == 0


def test_the_large_kernel_writes_only_its_columns_and_rows():
    weight = _weight(256, 384, seed=4)
    x = _x(300, 384)
    out = _large(x, weight, torch.full((300, 280), 7.0, dtype=BF16, device="cuda"), 192, 2, 108, col0=16)
    # 300 rows: w4g32_linear takes two chunks of 192 as well.
    assert torch.equal(out[:, 16:272], w4g32_linear(x, weight, {**LARGE, "large_grid": 108}))
    assert bool((out[:, :16] == 7).all()) and bool((out[:, 272:] == 7).all())
    # A chunk that is not full: the rows after the launch's are someone else's.
    wide = torch.full((400, 256), 7.0, dtype=BF16, device="cuda")
    _large(x[:70], weight, wide[:70], 256, 1, 108)
    _close(wide[:70], F.linear(x[:70].float(), dequantize_w4g32(weight, use_extension=False).float()).to(BF16))
    assert bool((wide[70:] == 7).all())


def test_large_repeat_calls_give_the_same_bits_and_leave_the_counters_zeroed():
    weight = _weight(4096, 4096, seed=5)
    for rows in (1, 600, 1500):
        x = _x(rows, 4096, seed=rows)
        first = w4g32_linear(x, weight, LARGE)
        for _ in range(5):
            assert torch.equal(w4g32_linear(x, weight, LARGE), first)
    _, counters = w4a16_workspace(torch.device("cuda", torch.cuda.current_device()), 4096)
    assert int(counters.abs().sum()) == 0


def test_a_rows_large_output_does_not_depend_on_the_rows_beside_it():
    weight = _weight(4096, 4096, seed=6)
    x = _x(1024, 4096)
    alone = w4g32_linear(x[:3], weight, LARGE)
    assert torch.equal(w4g32_linear(x[:100], weight, LARGE)[:3], alone)  # chunks of 128 both
    whole = w4g32_linear(x, weight, LARGE)  # four chunks of 256
    assert torch.equal(_large(x[:256], weight, torch.empty(256, 4096, dtype=BF16, device="cuda"), 256, 2, 27), whole[:256])


@pytest.mark.parametrize("n, k, dense", [(256, 384, 8), (12288, 4096, 64), (256, 12288, 8)])
def test_large_rows_past_eight_chunks_go_in_further_launches(n, k, dense):
    """Past eight chunks, and (K = 12,288: 24 KB of x a row) past the rows
    whose x fits the launch's budget, the rows go in further launches."""
    weight = _weight(n, k, dense=dense, seed=9)
    full = dequantize_w4g32(weight)
    x = _x(4352, k)
    for rows in (2049, 4352):
        out = w4g32_linear(x[:rows], weight, LARGE)
        assert out.shape == (rows, n + dense)
        launches = w4g32_large_launches(rows, k=k, x_bytes=W4G32_CONFIG["large_x_bytes"])
        assert len(launches) == (-(-rows // 512) if k == 12288 else 2 if rows == 2049 else 3)
        start = 0
        for part, _ in launches:
            assert torch.equal(out[start : start + part, :n], w4g32_linear(x[start : start + part], weight, LARGE)[:, :n])
            start += part
        want = F.linear(x[:rows].float(), full.float())
        assert (out.float() - want).abs().mean() <= 2e-2 * want.abs().mean()


def test_large_takes_only_the_rows_past_max_rows(monkeypatch):
    weight = _weight(256, 384, dense=8, seed=7)
    x = _x(W4G32_CONFIG["max_rows"] + 88, 384)
    on = {"large": True}
    built = []
    monkeypatch.setattr(
        w4a16_g32, "load_cuda_extension", lambda name: built.append(name) or load_cuda_extension(name)
    )
    few = w4g32_linear(x[:200], weight, on)
    many = w4g32_linear(x, weight, on)
    assert built == [W4G32_EXTENSION, W4G32_LARGE_EXTENSION]
    w4g32_linear(x, weight)  # off: the dequantize kernel and cuBLAS
    assert built[2:] == [W4G32_EXTENSION]
    assert torch.equal(few, w4g32_linear(x[:200], weight))
    assert torch.equal(many, w4g32_linear(x, weight, LARGE))
    as_float = w4g32_linear(x[:4].float(), weight, LARGE)  # another dtype than the scales': dequantized
    assert as_float.dtype == torch.float32
    assert w4g32_linear(x[:0], weight, LARGE).shape == (0, 264)
    with pytest.raises(ValueError, match="large_ahead"):
        w4g32_linear(x, weight, {**LARGE, "large_ahead": 3})


def test_the_large_extension_checks_its_arguments():
    weight = _weight(256, 384, seed=8)
    x = _x(300, 384)

    def launch(x=x, columns=264, col0=0, chunk=192, ahead=2, grid=108):
        return _large(x, weight, torch.empty(x.shape[0], columns, dtype=BF16, device="cuda"), chunk, ahead, grid, col0)

    launch()
    with pytest.raises(RuntimeError, match="col0"):
        launch(col0=4)
    with pytest.raises(RuntimeError, match="col0"):
        launch(col0=16)  # 16 + 256 columns in rows of 264
    with pytest.raises(RuntimeError, match="chunks of 128, 192 or 256 rows"):
        launch(chunk=64)
    with pytest.raises(RuntimeError, match="1 or 2 tiles ahead"):
        launch(ahead=3)
    with pytest.raises(RuntimeError, match="at most 8 chunks"):
        launch(x=_x(1100, 384), chunk=128)
    with pytest.raises(RuntimeError, match="bf16"):
        launch(x=x.float())
    with pytest.raises(RuntimeError, match="grid must be positive"):
        launch(grid=0)


@pytest.mark.parametrize("rows", [1, 16, DENSE_ROWS_MAX_ROWS, DENSE_ROWS_MAX_ROWS + 1, 128])
def test_dense_rows_through_their_kernel_leave_the_quantized_columns_alone(rows):
    """A Gated DeltaNet layer's input projection at the 9B model's size with
    its 64 BF16 rows through kernels/dense_rows.py: the 4-bit columns are the
    same bits as without it, the dense ones the fp32 product rounded once
    (past the kernel's row limit: cuBLAS's, as without it)."""
    n, k, dense = SHAPES_9B[0]
    weight, x = _weight(n, k, dense), _x(rows, k)
    plain = w4g32_linear(x, weight)
    got = w4g32_linear(x, weight, dense_kernel=True)
    assert torch.equal(got[:, :n], plain[:, :n])
    if rows > DENSE_ROWS_MAX_ROWS:
        assert torch.equal(got[:, n:], plain[:, n:])
    else:
        _close(got[:, n:], F.linear(x.float(), weight.dense.float()).to(BF16))


# --- a pack-quantized checkpoint through the model ---------------------------

# tests/gpu/test_nano_vllm_qwen35_gpu.py's sizes: Gated DeltaNet heads of
# 128 x 128, where a build of each of that file's kernels is known to pass
# its check; every quantized projection fits the layout.
SIZES = dict(
    vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
    num_attention_heads=8, num_key_value_heads=2, head_dim=64,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
)
BLOCK_SIZE = 16


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    """(checkpoint directory, the full-precision weights its tensors stand for)."""
    path = tmp_path_factory.mktemp("qwen35_w4") / "packed"
    _, weights = write_toy_checkpoint(path, packed=True, **SIZES)
    return path, weights


def _load(path, dtype="bfloat16"):
    """As the engine loads it: every kernel of this line on."""
    model = NanoQwen35ForCausalLM.from_pretrained(
        path, device="cuda", dtype=dtype, attention_backend="triton", linear_backend="triton"
    )
    assert model.weight_quant == "awq" and model.gdn_warps == 4 and model.gdn_prefill_build is not None
    # The attention layer's small kernels and the one for in_proj_b and in_proj_a's rows passed their checks.
    assert model.fuse_backend == "triton" and model.fused == {"attention", "dense"}
    return model


def _near(got, want, share=0.1, same=0.9):
    """bf16 against fp32, or two bf16 paths that round at other points."""
    a = torch.cat([got[slot].float() for slot in sorted(want)])
    b = torch.cat([want[slot].float() for slot in sorted(want)])
    assert float((a - b).abs().mean()) < share * float(b.std())
    assert float((a.argmax(-1) == b.argmax(-1)).float().mean()) > same


def test_a_packed_checkpoint_on_cuda_goes_through_the_kernel(packed, monkeypatch):
    path, weights = packed
    model = _load(path)
    assert all(isinstance(weight, W4G32Weight) and weight.dtype == BF16 for weight in model.linears())
    calls = []
    monkeypatch.setattr(
        qwen35, "w4g32_linear",
        lambda x, weight, **kwargs: calls.append((x.shape[0], *weight.shape, kwargs)) or w4g32_linear(x, weight, **kwargs),
    )
    _, _, got = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    # Two steps (80 and 205 tokens); a layer makes four products: in_proj
    # (1,544 outputs in a Gated DeltaNet layer, 8 of them in_proj_b and
    # in_proj_a's; 1,280 in the attention layer), out_proj, gate_up and down.
    # Only the first of them has BF16 rows, for which it asks kernels/dense_rows.py.
    per_step = [(1544, 256), (256, 512), (1024, 256), (256, 512)] * 3 + [(1280, 256), (256, 512), (1024, 256), (256, 512)]
    assert calls == [
        (rows, *shape, {"dense_kernel": True} if shape[0] == 1544 else {}) for rows in (80, 205) for shape in per_step
    ]

    # The same checkpoint with every product through the dequantized weight.
    monkeypatch.setitem(w4a16_g32.W4G32_CONFIG, "max_rows", 0)
    _, _, dequantized = grouped_prefill(_load(path), SIZES["vocab_size"], block_size=BLOCK_SIZE)
    _near(got, dequantized, share=0.05, same=0.95)

    # And the fp32 reference on the weights the checkpoint's tensors stand for.
    config = dataclasses.replace(Qwen35Config.from_pretrained(path), quantization_config=None)
    reference = NanoQwen35ForCausalLM(config, weights, torch.device("cuda"), torch.float32, use_triton=False)
    _, _, expected = grouped_prefill(reference, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    _near(got, expected)


def test_a_packed_checkpoint_through_the_large_kernel(packed, monkeypatch):
    """Every product of a prefill through gemm_w4g32_large: the logits of the
    dequantized weights, as two bf16 paths."""
    path, _ = packed
    monkeypatch.setitem(w4a16_g32.W4G32_CONFIG, "max_rows", 0)
    _, _, dequantized = grouped_prefill(_load(path), SIZES["vocab_size"], block_size=BLOCK_SIZE)
    for ahead in W4G32_LARGE_AHEAD:
        monkeypatch.setitem(w4a16_g32.W4G32_CONFIG, "large", True)
        monkeypatch.setitem(w4a16_g32.W4G32_CONFIG, "large_ahead", ahead)
        _, _, got = grouped_prefill(_load(path), SIZES["vocab_size"], block_size=BLOCK_SIZE)
        _near(got, dequantized, share=0.05, same=0.95)


def test_a_packed_checkpoint_with_the_prefetch_gives_the_same_logits(packed, monkeypatch):
    """NANO_W4_PREFETCH: every product through the dequantized weight (max_rows
    0), the next weight dequantized on a side stream: the same bits as without."""
    path, _ = packed
    monkeypatch.setitem(w4a16_g32.W4G32_CONFIG, "max_rows", 0)
    monkeypatch.delenv(qwen35.W4_PREFETCH_ENV, raising=False)
    plain = _load(path)
    assert plain.w4_prefetch is None
    _, _, want = grouped_prefill(plain, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    monkeypatch.setenv(qwen35.W4_PREFETCH_ENV, "1")
    model = _load(path)
    assert model.w4_prefetch is not None
    for _ in range(2):  # the second pass starts with the side stream idle again
        _, _, got = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
        assert all(torch.equal(got[slot], want[slot]) for slot in want)
    # Two steps a pass, each of 4 products in every layer: all but each step's first found their weight ready.
    products = 4 * len(model.layers)
    assert model.w4_prefetch.prefetched == 2 * 2 * (products - 1)


def test_the_prefetch_gives_w4g32_linears_bits_in_any_order():
    """W4G32Prefetch.linear against w4g32_linear, bit for bit: passes in order,
    a call out of order (a weight skipped, one again), a pass cut short, and
    calls the 4-bit kernel takes (no prefetch)."""
    weights = [_weight(n, k, dense, seed) for seed, (n, k, dense) in enumerate(SHAPES_9B)]
    prefetch = w4a16_g32.W4G32Prefetch(weights, torch.device("cuda"))
    big = W4G32_CONFIG["max_rows"] + 200
    xs = {k: _x(big, k) for k in {k for _, k, _ in SHAPES_9B}}
    small = {k: _x(64, k, seed=1) for k in xs}
    want = [w4g32_linear(xs[w.shape[1]], w) for w in weights]
    want_small = [w4g32_linear(small[w.shape[1]], w) for w in weights]
    order = [0, 1, 2, 3, 4] * 2 + [0, 2, 2, 3, 1, 4] + [0, 1] + [0, 1, 2, 3, 4]
    got = []
    for index in order:
        got.append((index, prefetch.linear(xs[weights[index].shape[1]], weights[index])))
        if index == 2:  # the 4-bit kernel's rows in between: the prefetch is left alone
            assert torch.equal(prefetch.linear(small[weights[0].shape[1]], weights[0]), want_small[0])
    torch.cuda.synchronize()
    for index, out in got:
        assert torch.equal(out, want[index]), index
    # Ready on arrival: the next weight of each in-order call.
    assert prefetch.prefetched == sum(1 for a, b in zip(order, order[1:]) if b == a + 1)


def test_a_packed_checkpoint_in_fp32_dequantizes(packed):
    """fp32 scales have no kernel: the model still runs, on the weights the
    checkpoint's tensors stand for."""
    path, weights = packed
    model = _load(path, dtype="float32")
    config = dataclasses.replace(Qwen35Config.from_pretrained(path), quantization_config=None)
    reference = NanoQwen35ForCausalLM(config, weights, torch.device("cuda"), torch.float32, use_triton=False)
    ids = torch.randint(0, SIZES["vocab_size"], (1, 60), generator=torch.Generator().manual_seed(9)).cuda()
    got = model.forward(ids, model.new_cache(1, 64))
    torch.testing.assert_close(got, reference.forward(ids, reference.new_cache(1, 64)), atol=2e-3, rtol=2e-3)


def _ids(count, seed=0):
    return torch.randint(0, SIZES["vocab_size"], (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def _decode_runner(model, graph_batch):
    Sequence.block_size = BLOCK_SIZE
    cache = model.new_paged_cache(96, BLOCK_SIZE, num_state_slots=4)
    manager = StatePool(BlockManager(num_blocks=96, block_size=BLOCK_SIZE, enable_prefix_cache=False), 4)
    runner = ModelRunner(model, cache, manager, max_rows=4)
    if graph_batch:
        runner.capture_decode_graphs(max_batch=graph_batch, max_model_len=256)
    return runner, manager


@pytest.mark.parametrize("batch,graph_batch", [(1, 4), (3, 4), (4, 4)])
def test_decode_graphs_replay_the_kernel(packed, batch, graph_batch):
    """The same sequences on two runners, one replaying decode graphs, fed the
    same tokens for 20 steps: the eager runner's logits. The 4-bit products
    are the same bits either way; what the graph pads differs elsewhere (the
    lm_head's rows), so bf16 logits are compared as two bf16 paths."""
    model = _load(packed[0])
    greedy = SamplingOptions(max_tokens=64, temperature=0.0)
    runners, logits = [], []
    for graphs in (graph_batch, 0):
        runner, manager = _decode_runner(model, graphs)
        seqs = [
            Sequence(prompt_token_ids=_ids(length, seed=length), sampling=greedy)
            for length in (21, 40, 9, 33)[:batch]
        ]
        for seq in seqs:
            manager.allocate(seq)
            seq.num_scheduled_tokens = len(seq)
        logits.append(runner.forward(seqs, is_prefill=True).float().cpu())
        for seq in seqs:
            seq.num_cached_tokens, seq.num_scheduled_tokens, seq.is_prefill = len(seq), 0, False
        runners.append((runner, manager, seqs))
    steps = {0: [], 1: []}
    for _ in range(20):
        tokens = logits[1].argmax(-1).tolist()
        for index, (runner, manager, seqs) in enumerate(runners):
            for seq, token in zip(seqs, tokens):
                seq.append_token(token)
                manager.may_append(seq)
            logits[index] = runner.forward(seqs, is_prefill=False).float().cpu()
            for seq in seqs:
                seq.num_cached_tokens += 1
            steps[index].append(logits[index])
    _near({0: torch.cat(steps[0])}, {0: torch.cat(steps[1])}, share=0.05, same=0.95)


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_the_engine_serves_a_packed_checkpoint_on_cuda(packed, enforce_eager):
    config = NanoVLLMConfig(
        model_name=str(packed[0]), device="cuda", dtype="bfloat16", kvcache_block_size=BLOCK_SIZE, num_kvcache_blocks=64,
        max_num_seqs=4, max_num_batched_tokens=32, max_model_len=256, eager_load=False, enforce_eager=enforce_eager,
    )
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    model = core.model_runner.model
    assert model.weight_quant == "awq" and model.dtype == BF16
    assert (core.model_runner._graphs is None) == enforce_eager
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    tokens = {index: [] for index in range(3)}
    finished, step = set(), 0
    while len(finished) < 3:
        for index, prompt in enumerate(prompts):
            if step == (0, 0, 4)[index]:
                core.add_request(EngineRequest(index, prompt, SamplingOptions(max_tokens=24, temperature=0.0)))
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
            if output.finished:
                finished.add(output.req_id)
        step += 1
        assert step < 500
    while core.has_work():
        core.step()
    assert [len(tokens[index]) for index in range(3)] == [24, 24, 24]
    assert core.block_manager.num_free_state_slots == 4
    # The first token of each request is the bf16 static path's (later ones
    # follow whichever token a near-tie gave).
    static = _load(packed[0])
    for index, prompt in enumerate(prompts):
        logits = static.forward(torch.tensor([prompt]).cuda(), static.new_cache(1, 128))[0, -1].float()
        top2 = logits.topk(2).values
        if float(top2[0] - top2[1]) > 0.05 * float(logits.std()):
            assert tokens[index][0] == int(logits.argmax())
