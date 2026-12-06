"""GPU checks for the small kernels of Qwen3.5's paged path:
kernels/gated_attention.py (an attention layer's query and key norms,
rotation and cache write; its output gate) and kernels/dense_rows.py, each
against its reference at the 9B model's sizes. Through the model they are in
test_nano_vllm_qwen35_gpu.py and test_nano_vllm_qwen35_w4_gpu.py.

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
from tiny_qwen35 import write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import rope_cos_sin  # noqa: E402
from serving.nano_vllm.kernels.dense_rows import DENSE_ROWS_MAX_ROWS, WIDE_ROWS, dense_rows  # noqa: E402
from serving.nano_vllm.kernels.gated_attention import (  # noqa: E402
    apply_partial_rope,
    qk_norm_rope,
    qk_norm_rope_reference,
    sigmoid_gate,
    sigmoid_gate_reference,
)
from serving.nano_vllm.kernels.gated_attention import split_projection  # noqa: E402
from serving.nano_vllm.kernels.scaled_rmsnorm import scaled_rms_norm_reference  # noqa: E402
from serving.nano_vllm.qwen35 import Qwen35Config  # noqa: E402

# The 9B model's attention: 16 heads, 4 KV heads, 256 wide, the first 64 dimensions rotated.
HEADS, KV_HEADS, HEAD_DIM, ROTARY = 16, 4, 256, 64
THETA = 1e7


def _case(dtype, tokens, heads=HEADS, kv_heads=KV_HEADS, dim=HEAD_DIM, rotary=ROTARY, extra=0, seed=0):
    generator = torch.Generator().manual_seed(seed + tokens)
    proj = (torch.randn(tokens, (2 * heads + 2 * kv_heads) * dim + extra, generator=generator) * 2).to(dtype).cuda()
    scales = (1 + 0.3 * torch.randn(2, dim, generator=generator)).cuda()
    inv_freq = 1.0 / (THETA ** (torch.arange(0, rotary, 2, dtype=torch.float32, device="cuda") / rotary))
    cos, sin = rope_cos_sin(inv_freq, 4096, dtype)
    positions = torch.randint(0, 4096, (tokens,), generator=generator).cuda()
    slots = torch.randperm(tokens + 40, generator=generator)[:tokens].cuda()
    blocks = -(-(tokens + 40) // 16)
    caches = [torch.zeros(blocks, 16, kv_heads, dim, dtype=dtype, device="cuda") for _ in range(4)]
    return proj, scales, cos, sin, positions, slots, caches


def _rotated_once(proj, scales, cos, sin, positions, heads, kv_heads, dim):
    """The queries and keys with the rotation in fp32, rounded once: the
    norm's output in the model dtype (as the reference has it), then
    n * cos + partner * sin without rounding the products."""
    query, _, key, _ = split_projection(proj, heads, kv_heads, dim)
    cos, sin = cos[positions].unsqueeze(1).float(), sin[positions].unsqueeze(1).float()
    return tuple(
        apply_partial_rope(scaled_rms_norm_reference(x, scale, 1e-6).float(), cos, sin).to(proj.dtype)
        for x, scale in ((query, scales[0]), (key, scales[1]))
    )


def _same_up_to_rounding(got, want, dtype, once=None, same=0.99):
    """fp32: the sums of squares differ in order only. Half precision: the
    kernel rounds the rotation once where the reference rounds it three
    times, so it is bit-equal to ``once`` (the rotation in fp32, rounded
    once) nearly everywhere, and within a step of the format of the
    reference: of the larger of a value and its rotation partner, at most
    1.5 times the vector's largest value."""
    assert got.dtype == want.dtype == dtype and got.shape == want.shape
    if dtype == torch.float32:
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
        return
    assert (got == (want if once is None else once)).float().mean() > same
    error = (got.float() - want.float()).abs()
    bound = 2.0**-6 * want.float().abs() + 2.0**-7 * want.float().abs().amax(dim=-1, keepdim=True)
    assert bool((error <= bound).all()), f"max error {float(error.max())}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens,extra", [(1, 0), (64, 0), (300, 5), (2048, 0)])
def test_qk_norm_rope_kernel_matches_the_reference(dtype, tokens, extra):
    """One decode row, a decode batch and prefill steps of the 9B model's
    attention: the queries, the keys in the cache and the values (a copy:
    bit-equal), with the slots no token names left alone."""
    proj, scales, cos, sin, positions, slots, caches = _case(dtype, tokens, extra=extra)
    want = qk_norm_rope_reference(proj, scales, cos, sin, positions, slots, caches[0], caches[1], HEADS, 1e-6)
    got = qk_norm_rope(proj, scales, cos, sin, positions, slots, caches[2], caches[3], HEADS, 1e-6, use_triton=True)
    assert got.is_contiguous() and got.shape == (tokens, HEADS, HEAD_DIM)
    query_once, key_once = _rotated_once(proj, scales, cos, sin, positions, HEADS, KV_HEADS, HEAD_DIM)
    flat = [cache.view(-1, KV_HEADS, HEAD_DIM) for cache in caches]
    _same_up_to_rounding(got, want, dtype, query_once)
    _same_up_to_rounding(flat[2][slots], flat[0][slots], dtype, key_once)
    assert torch.equal(caches[3], caches[1])
    written = torch.zeros(caches[2].shape[0] * 16, dtype=torch.bool, device="cuda")
    written[slots] = True
    assert not caches[2].view(written.numel(), -1)[~written].any()
    assert not caches[3].view(written.numel(), -1)[~written].any()
    # The dimensions that do not turn are the norm's output: no second rounding to differ in.
    if dtype != torch.float32:
        assert (got[..., ROTARY:] == want[..., ROTARY:]).float().mean() > 0.999


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads,kv_heads,dim,rotary", [(8, 2, 64, 16), (4, 2, 16, 4), (3, 1, 24, 8), (2, 2, 20, 20)])
def test_qk_norm_rope_kernel_at_other_sizes(dtype, heads, kv_heads, dim, rotary):
    """The GPU tests' toy model's sizes, the CPU toy's, and head sizes that are no power of two."""
    proj, scales, cos, sin, positions, slots, caches = _case(dtype, 7, heads, kv_heads, dim, rotary, extra=3)
    want = qk_norm_rope_reference(proj, scales, cos, sin, positions, slots, caches[0], caches[1], heads, 1e-6)
    got = qk_norm_rope(proj, scales, cos, sin, positions, slots, caches[2], caches[3], heads, 1e-6, use_triton=True)
    query_once, key_once = _rotated_once(proj, scales, cos, sin, positions, heads, kv_heads, dim)
    flat = [cache.view(-1, kv_heads, dim) for cache in caches]
    _same_up_to_rounding(got, want, dtype, query_once, same=0.97)
    _same_up_to_rounding(flat[2][slots], flat[0][slots], dtype, key_once, same=0.97)
    assert torch.equal(caches[3], caches[1])


def test_padding_rows_on_one_slot_leave_the_other_rows_alone():
    """A decode graph's padding rows all write the null block's first slot:
    the real rows' queries and cache entries are what they are without them."""
    proj, scales, cos, sin, positions, slots, caches = _case(torch.bfloat16, 8)
    alone = qk_norm_rope(proj[:5], scales, cos, sin, positions[:5], slots[:5], caches[0], caches[1], HEADS, 1e-6, use_triton=True)
    padded_slots = torch.cat((slots[:5], slots[5:6].expand(3))).contiguous()
    padded = qk_norm_rope(proj, scales, cos, sin, positions, padded_slots, caches[2], caches[3], HEADS, 1e-6, use_triton=True)
    assert torch.equal(padded[:5], alone)
    flat = [cache.view(-1, KV_HEADS, HEAD_DIM) for cache in caches]
    assert torch.equal(flat[2][slots[:5]], flat[0][slots[:5]]) and torch.equal(flat[3][slots[:5]], flat[1][slots[:5]])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 64, 2048])
def test_sigmoid_gate_kernel_matches_the_reference(dtype, tokens):
    """PyTorch's sigmoid in half precision may round inside (the kernel
    rounds the sigmoid once, then the product): a step of the format at most,
    most elements bit-equal."""
    proj, *_ = _case(dtype, tokens, extra=5)
    attn = torch.randn(tokens, HEADS, HEAD_DIM, generator=torch.Generator().manual_seed(tokens)).to(dtype).cuda()
    got, want = sigmoid_gate(attn, proj, use_triton=True), sigmoid_gate_reference(attn, proj)
    assert got.shape == want.shape == (tokens, HEADS * HEAD_DIM) and got.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
        return
    same = float((got == want).float().mean())
    print(f"sigmoid gate, {tokens} tokens: {same:.4f} of the elements bit-equal")
    assert same > 0.5
    torch.testing.assert_close(got.float(), want.float(), rtol=3e-2, atol=1e-5)
    # Against the gate in fp32: one rounding of the sigmoid and one of the product.
    gate = proj[:, : 2 * HEADS * HEAD_DIM].reshape(tokens, HEADS, 2 * HEAD_DIM)[..., HEAD_DIM:].float()
    exact = (attn.float() * torch.sigmoid(gate).to(dtype).float()).to(dtype).reshape(tokens, -1)
    assert float((got == exact).float().mean()) > 0.99


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, WIDE_ROWS - 1, WIDE_ROWS, DENSE_ROWS_MAX_ROWS])
@pytest.mark.parametrize("n,k", [(64, 4096), (8, 256), (20, 1000)])
def test_dense_rows_kernel_matches_the_product(dtype, rows, n, k):
    """The 9B model's 64 gate rows of 4096, the packed toy's, and sizes off
    the kernel's blocks, written into the last columns of a wider output: the
    fp32 product rounded once, and nothing before those columns."""
    generator = torch.Generator().manual_seed(rows + n)
    weight = (torch.randn(n, k, generator=generator) * 0.05).to(dtype).cuda()
    x = torch.randn(rows, k, generator=generator).to(dtype).cuda()
    out = torch.full((rows, n + 7), 3.0, dtype=dtype, device="cuda")
    assert dense_rows(x, weight, out[:, 7:], use_triton=True) is not None
    assert bool((out[:, :7] == 3).all())
    want = F.linear(x.float(), weight.float())
    got = out[:, 7:]
    if dtype == torch.float32:
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
        return
    error = (got.float() - want).abs()
    bound = 2.0**-7 * want.abs() + 1e-4 * want.square().mean().sqrt()
    assert bool((error <= bound).all()), f"max error {float(error.max())}"
    assert float((got == want.to(dtype)).float().mean()) > 0.9


def test_dense_rows_past_the_kernels_limit_are_cublas():
    weight = (torch.randn(64, 4096) * 0.05).to(torch.bfloat16).cuda()
    x = torch.randn(DENSE_ROWS_MAX_ROWS + 1, 4096).to(torch.bfloat16).cuda()
    out = torch.zeros(DENSE_ROWS_MAX_ROWS + 1, 64, dtype=torch.bfloat16, device="cuda")
    dense_rows(x, weight, out, use_triton=True)
    assert torch.equal(out, F.linear(x, weight))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_load_time_check_passes_at_the_9b_sizes(dtype, tmp_path, monkeypatch):
    write_toy_checkpoint(tmp_path / "toy")
    config = dataclasses.replace(
        Qwen35Config.from_pretrained(tmp_path / "toy"),
        num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM, rope_theta=THETA,
    )
    assert config.rotary_dim == ROTARY
    monkeypatch.setattr(qwen35, "_VERIFIED_FUSIONS", {})
    device = torch.device("cuda")
    assert qwen35.verified_fusions(config, dtype, device, ((64, 4096),)) == {"attention", "dense"}
    assert qwen35.verified_fusions(config, dtype, device) == {"attention"}


def test_the_kernels_run_inside_a_cuda_graph():
    """Captured once, replayed on new inputs in the same buffers: the
    reference's values for those inputs."""
    proj, scales, cos, sin, positions, slots, caches = _case(torch.bfloat16, 4)
    weight = (torch.randn(64, 4096) * 0.05).to(torch.bfloat16).cuda()
    x = torch.randn(4, 4096).to(torch.bfloat16).cuda()
    dense_out = torch.zeros(4, 64, dtype=torch.bfloat16, device="cuda")

    def step():
        query = qk_norm_rope(proj, scales, cos, sin, positions, slots, caches[2], caches[3], HEADS, 1e-6, use_triton=True)
        dense_rows(x, weight, dense_out, use_triton=True)
        return query, sigmoid_gate(query, proj, use_triton=True)

    step()  # compiled outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        query, gated = step()
    new = _case(torch.bfloat16, 4, seed=7)
    proj.copy_(new[0])
    positions.copy_(new[4])
    slots.copy_(new[5])
    x.copy_(torch.randn(4, 4096).to(torch.bfloat16))
    graph.replay()
    want = qk_norm_rope_reference(proj, scales, cos, sin, positions, slots, caches[0], caches[1], HEADS, 1e-6)
    query_once, key_once = _rotated_once(proj, scales, cos, sin, positions, HEADS, KV_HEADS, HEAD_DIM)
    _same_up_to_rounding(query, want, torch.bfloat16, query_once)
    flat = [cache.view(-1, KV_HEADS, HEAD_DIM) for cache in caches]
    _same_up_to_rounding(flat[2][slots], flat[0][slots], torch.bfloat16, key_once)
    assert torch.equal(flat[3][slots], flat[1][slots])
    torch.testing.assert_close(gated.float(), sigmoid_gate_reference(query, proj).float(), rtol=3e-2, atol=1e-5)
    torch.testing.assert_close(dense_out.float(), F.linear(x.float(), weight.float()), rtol=2e-2, atol=2e-3)


def test_the_kernels_reject_what_they_cannot_take():
    proj, scales, cos, sin, positions, slots, caches = _case(torch.bfloat16, 4)
    args = (cos, sin, positions, slots, caches[2], caches[3], HEADS, 1e-6)
    with pytest.raises(ValueError, match="proj must be"):
        qk_norm_rope(proj[:, :-1], scales, *args, use_triton=True)
    with pytest.raises(ValueError, match="scales must be"):
        qk_norm_rope(proj, scales.to(torch.bfloat16), *args, use_triton=True)
    with pytest.raises(ValueError, match="tables of proj's dtype"):
        qk_norm_rope(proj, scales, cos.float(), sin.float(), *args[2:], use_triton=True)
    with pytest.raises(ValueError, match="int64"):
        qk_norm_rope(proj, scales, cos, sin, positions.int(), *args[3:], use_triton=True)
    with pytest.raises(ValueError, match="KV caches"):
        qk_norm_rope(proj, scales, cos, sin, positions, slots, caches[2].float(), caches[3], HEADS, 1e-6, use_triton=True)
    attn = torch.zeros(4, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="one row per row"):
        sigmoid_gate(attn[:3], proj, use_triton=True)
    with pytest.raises(ValueError, match="one dtype"):
        dense_rows(proj[:, :64], proj[:, :64].float(), torch.zeros(4, 4, dtype=torch.bfloat16, device="cuda"), use_triton=True)


# --- the prefill attention kernel's launch settings at the 9B heads -----------------

# rows x context tokens a program, warps: what kbench_qwen35.py attention sweeps.
PREFILL_SETTINGS = [(16, 32, 4), (32, 32, 4), (32, 32, 8), (32, 64, 8), (64, 16, 8), (64, 32, 8), (64, 32, 16), (64, 64, 8)]


def _heads_9b(tmp_path):
    write_toy_checkpoint(tmp_path / "toy")
    return dataclasses.replace(
        Qwen35Config.from_pretrained(tmp_path / "toy"),
        num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM,
    )


@pytest.mark.parametrize("settings", [None, *PREFILL_SETTINGS], ids=str)
def test_prefill_attention_reproduces_the_reference_under_other_settings(settings, tmp_path):
    """The kernel's own settings and the ones the 9B heads may take: compiled
    code that is wrong for a tile or a warp count shows here (and at load,
    for the one the model uses)."""
    config = _heads_9b(tmp_path)
    launch = settings and dict(zip(("block_m", "block_n", "num_warps"), settings), num_stages=2)
    assert qwen35.attention_prefill_matches(config, torch.bfloat16, torch.device("cuda"), launch)


def test_the_tables_prefill_attention_settings_pass_their_check(tmp_path, monkeypatch):
    config = _heads_9b(tmp_path)
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(qwen35, "_VERIFIED_ATTENTION_PREFILL", {})
    for (profile, head_dim), launch in qwen35.ATTENTION_PREFILL_CONFIGS.items():
        heads = dataclasses.replace(config, head_dim=head_dim)
        assert qwen35.verified_attention_prefill_config(heads, torch.bfloat16, device, profile=profile) == launch
    # fp32 keeps the kernel's own settings: the tiles are sized for two-byte operands.
    assert qwen35.verified_attention_prefill_config(config, torch.float32, device) is None
