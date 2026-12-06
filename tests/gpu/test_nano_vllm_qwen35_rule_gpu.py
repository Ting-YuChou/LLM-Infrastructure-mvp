"""GPU checks for the delta rule's CUDA kernel (kernels/gdn_rule.py,
csrc/gdn_rule.cu): the kernel alone against the rule token by token, inside
kernels/gdn_prefill.py's step against the reference and the Triton kernel,
with snapshots, and through the model.

Run on Colab by `benchmarks/qwen35/run_qwen35.sh` (tests step); on a machine
without CUDA every test here is skipped.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "unit"))

from tiny_qwen35 import (  # noqa: E402
    gdn_config,
    gdn_decode_inputs,
    gdn_decode_proj,
    grouped_prefill,
    write_toy_checkpoint,
)

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import gdn_prefill as prefill_kernels  # noqa: E402
from serving.nano_vllm.kernels.cuda_ext import load_cuda_extension  # noqa: E402
from serving.nano_vllm.kernels.gdn_prefill import GDN_PREFILL_BUILDS, gdn_prefill  # noqa: E402
from serving.nano_vllm.kernels.gdn_rule import (  # noqa: E402
    GDN_RULE_BUILDS,
    GDN_RULE_EXTENSION,
    gdn_rule,
    gdn_rule_supported,
)
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402

DEVICE = torch.device("cuda")
# The sweep's builds, and some whose blocks, chunks and moving warps are not
# round: three moving warps, a slot of one token, a slot longer than a sequence.
BUILDS = GDN_RULE_BUILDS + ((16, 4, 3, 5), (64, 1, 2, 1), (32, 1, 1, 64), (16, 1, 1, 3))
# (key heads, value heads a key head, key head dim, value head dim): the 9B
# model's, and sizes whose columns do not fill a block or a warp.
SHAPES = ((16, 2, 128, 128), (2, 2, 64, 40), (1, 2, 128, 9), (3, 1, 32, 24))
# tests/gpu/test_nano_vllm_qwen35_gpu.py's sizes: Gated DeltaNet heads of 128 x 128.
SIZES = dict(
    vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
    num_attention_heads=8, num_key_value_heads=2, head_dim=64,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
)
BLOCK_SIZE = 16


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_rule_gpu") / "toy"
    write_toy_checkpoint(path, **SIZES)
    return path


def test_the_kernel_builds():
    assert load_cuda_extension(GDN_RULE_EXTENSION) is not None


# --- the kernel alone ---------------------------------------------------------


def _rule_inputs(shape, lens, dtype, seed=0):
    """Random inputs of the third launch for sequences of ``lens`` tokens:
    (keys, gates, values, state pool, starts, lens, slots, keep). Every other
    sequence starts here, on a slot full of NaN the kernel must not read; the
    pool has two slots no sequence names."""
    key_heads, repeat, kd, vd = shape
    heads, tokens, sequences = key_heads * repeat, sum(lens), len(lens)
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randn(tokens, 2 * key_heads * kd, generator=generator) * kd**-0.5
    gates = torch.cat(
        (
            torch.randn(tokens, key_heads, generator=generator) * 0.3,
            torch.rand(tokens, heads, generator=generator),
            0.5 + 0.5 * torch.rand(tokens, heads, generator=generator),
        ),
        dim=1,
    )
    values = torch.randn(tokens, heads * vd, generator=generator).to(dtype)
    state = torch.randn(sequences + 2, heads, kd, vd, generator=generator) * 0.3
    slots = torch.randperm(sequences + 2, generator=generator)[:sequences]
    keep = torch.arange(sequences) % 2
    state[slots[keep == 0]] = float("nan")
    starts = torch.tensor([sum(lens[:i]) for i in range(sequences)])
    return tuple(t.cuda() for t in (keys, gates, values, state, starts, torch.tensor(lens), slots, keep))


def _rule_reference(keys, gates, values, state, starts, lens, slots, keep, key_heads):
    """The rule token by token in fp64: (output [tokens, value dim], the
    state every sequence's slot is left with)."""
    _, heads, kd, vd = state.shape
    repeat, key_dim = heads // key_heads, key_heads * kd
    out = torch.zeros(values.shape, dtype=torch.float64, device=values.device)
    after = {}
    for start, count, slot, kept in zip(starts.tolist(), lens.tolist(), slots.tolist(), keep.tolist()):
        s = state[slot].double() if kept else torch.zeros(heads, kd, vd, dtype=torch.float64, device=state.device)
        for t in range(start, start + count):
            q = keys[t, :key_dim].double().view(key_heads, kd).repeat_interleave(repeat, dim=0)
            k = keys[t, key_dim:].double().view(key_heads, kd).repeat_interleave(repeat, dim=0)
            qk = gates[t, :key_heads].double().repeat_interleave(repeat)[:, None]
            beta = gates[t, key_heads : key_heads + heads].double()[:, None]
            alpha = gates[t, key_heads + heads :].double()[:, None]
            v = values[t].double().view(heads, vd)
            u = torch.einsum("hkv,hk->hv", s, k)
            w = torch.einsum("hkv,hk->hv", s, q)
            delta = beta * (v - alpha * u)
            s = alpha[:, :, None] * s + k[:, :, None] * delta[:, None, :]
            out[t] = (alpha * w + qk * delta).reshape(-1)
        after[slot] = s
    return out, after


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_rule_kernel_is_the_rule_token_by_token(shape, dtype):
    """Every build the kernel has at these head sizes, sequences of 1 to 70
    tokens (within a chunk, across several, one a chunk exactly): the output
    in the model dtype, the states the sequences leave, and nothing else of
    the pool."""
    lens = [5, 1, 70, 16, 33]
    builds = [build for build in BUILDS if gdn_rule_supported(shape[2], build)]
    assert builds
    for build in builds:
        keys, gates, values, state, starts, counts, slots, keep = _rule_inputs(shape, lens, dtype)
        before = state.clone()
        want, after = _rule_reference(keys, gates, values, state, starts, counts, slots, keep, shape[0])
        raw = torch.full_like(values, float("nan"))
        gdn_rule(keys, gates, values, state, starts, counts, slots, keep, raw, shape[0], build)
        rtol = 1e-4 if dtype == torch.float32 else 5e-3 if dtype == torch.bfloat16 else 1e-3
        torch.testing.assert_close(raw.double(), want, rtol=rtol, atol=1e-5, msg=lambda m: f"{build}: {m}")
        for slot, expected in after.items():
            torch.testing.assert_close(
                state[slot].double(), expected, rtol=1e-4, atol=1e-5, msg=lambda m: f"{build}: {m}"
            )
        others = [slot for slot in range(state.shape[0]) if slot not in after]
        assert torch.equal(state[others], before[others]), build


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tokens_in_two_launches_leave_the_bits_of_one(dtype):
    """A sequence's state and outputs do not depend on where a launch (or a
    chunk: the builds' slots differ) ends."""
    shape, lens, first = (16, 2, 128, 128), [300, 37, 129], [130, 5, 64]
    for build in GDN_RULE_BUILDS:
        keys, gates, values, state, starts, counts, slots, keep = _rule_inputs(shape, lens, dtype, seed=1)
        whole_state, whole = state.clone(), torch.empty_like(values)
        gdn_rule(keys, gates, values, whole_state, starts, counts, slots, keep, whole, shape[0], build)
        head = torch.tensor(first, device="cuda")
        split_state, split = state.clone(), torch.empty_like(values)
        gdn_rule(keys, gates, values, split_state, starts, head, slots, keep, split, shape[0], build)
        gdn_rule(
            keys, gates, values, split_state, starts + head, counts - head, slots, torch.ones_like(keep), split,
            shape[0], build,
        )
        assert torch.equal(split, whole) and torch.equal(split_state[slots], whole_state[slots]), build
        assert torch.isfinite(whole.float()).all() and torch.isfinite(whole_state[slots]).all()


def test_the_kernel_rejects_what_it_cannot_take():
    shape = (2, 2, 64, 40)
    keys, gates, values, state, starts, counts, slots, keep = _rule_inputs(shape, [5, 3], torch.float32)
    raw = torch.empty_like(values)
    with pytest.raises(ValueError, match="no build"):
        gdn_rule(keys, gates, values, state, starts, counts, slots, keep, raw, shape[0], (8, 1, 1, 8))
    extension = load_cuda_extension(GDN_RULE_EXTENSION)
    launch = (shape[0], 32, 1, 1, 8)
    with pytest.raises(RuntimeError, match="keys must be"):
        extension.gdn_rule(keys[:, :-4], gates, values, state, starts, counts, slots, keep, raw, *launch)
    with pytest.raises(RuntimeError, match="values must be"):
        extension.gdn_rule(keys, gates, values[:, ::2], state, starts, counts, slots, keep, raw, *launch)
    with pytest.raises(RuntimeError, match="bf16, fp16 or fp32"):
        extension.gdn_rule(keys, gates, values.double(), state, starts, counts, slots, keep, raw.double(), *launch)
    with pytest.raises(RuntimeError, match="one entry a sequence"):
        extension.gdn_rule(keys, gates, values, state, starts, counts[:1], slots, keep, raw, *launch)
    with pytest.raises(RuntimeError, match="state must be"):
        extension.gdn_rule(keys, gates, values, state.double(), starts, counts, slots, keep, raw, *launch)
    with pytest.raises(RuntimeError, match="shared memory"):
        extension.gdn_rule(keys, gates, values, state, starts, counts, slots, keep, raw, shape[0], 32, 1, 1, 4096)
    none = torch.empty(0, dtype=torch.long, device="cuda")
    extension.gdn_rule(keys[:0], gates[:0], values[:0], state, none, none, none, none, raw[:0], *launch)  # nothing to do


# --- inside a prefill step ------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_every_build_passes_the_check_at_load_at_the_9b_sizes(dtype):
    config = gdn_config(16, 2, 128, 128)
    for build in GDN_RULE_BUILDS:
        assert qwen35.gdn_prefill_matches(config, dtype, DEVICE, *GDN_PREFILL_BUILDS[0], rule=build), build
        assert qwen35.verified_gdn_rule_build(config, dtype, DEVICE, build) is True, build


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_step_with_either_rule_kernel_gives_the_same_values(dtype):
    """One step of three sequences at the 9B sizes through the prefill
    kernels, the delta rule as the Triton kernel and as each CUDA build: the
    convolution states bit for bit (not the rule's), the recurrent states and
    the output up to the order of the sums."""
    config = gdn_config(16, 2, 128, 128)
    triton_build = qwen35.verified_gdn_prefill_build(config, dtype, DEVICE)
    assert triton_build is not None
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 4, dtype, "cuda")
    weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    lens, slots = [200, 37, 129], torch.tensor([3, 0, 2], device="cuda")
    rows = qwen35.prefill_rows(lens, 0, slots, torch.tensor([False, True, False], device="cuda"), DEVICE)
    index = (rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep)
    proj = gdn_decode_proj(config, sum(lens), dtype, "cuda", seed=7)
    want_conv, want_state = conv.clone(), state.clone()
    want = gdn_prefill(proj, want_conv, want_state, *index, *weights, block_v=triton_build[0], num_warps=triton_build[1])
    for build in GDN_RULE_BUILDS:
        got_conv, got_state = conv.clone(), state.clone()
        got = gdn_prefill(
            proj, got_conv, got_state, *index, *weights, block_v=triton_build[0], num_warps=triton_build[1], rule=build
        )
        assert torch.equal(got_conv, want_conv), build
        torch.testing.assert_close(got_state, want_state, rtol=1e-3, atol=1e-5, msg=lambda m: f"{build}: {m}")
        if dtype == torch.float32:
            torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3, msg=lambda m: f"{build}: {m}")
        else:  # a last bit of the rule's fp32 output can round the other way
            assert (got.float() - want.float()).abs().mean() < 0.01 * want.float().abs().mean(), build


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_snapshots_through_the_rule_kernel_are_the_steps_bits(dtype):
    """tests/gpu/test_nano_vllm_qwen35_prefix_gpu.py's snapshot step with the
    delta rule as the CUDA kernel: the waves leave the bits of the step
    without snapshots, and a snapshot's slot the bits of a step that stops
    there."""
    config = gdn_config(16, 2, 128, 128)
    triton_build = qwen35.verified_gdn_prefill_build(config, dtype, DEVICE)
    assert triton_build is not None
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 8, dtype, "cuda")
    weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    lens, slots, fresh = [200, 37, 129], [4, 0, 6], [True, False, True]
    snapshots = [(0, 2, 1), (0, 160, 2), (2, 128, 3)]
    proj = gdn_decode_proj(config, sum(lens), dtype, "cuda", seed=10)

    def launch(conv, state, proj, lens, slots, fresh, build, snapshots=None):
        slots_t, fresh_t = torch.tensor(slots, device="cuda"), torch.tensor(fresh, device="cuda")
        rows = qwen35.prefill_rows(lens, 0, slots_t, fresh_t, DEVICE)
        plan = qwen35.prefill_waves(lens, 0, slots_t, fresh, snapshots, DEVICE) if snapshots else None
        return gdn_prefill(
            proj, conv, state, rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep, *weights,
            block_v=triton_build[0], num_warps=triton_build[1], rule=build,
            **({"snapshots": plan} if plan else {}),
        )

    for build in ((32, 1, 1, 8), (32, 2, 1, 16), (64, 2, 1, 16)):
        plain_conv, plain_state = conv.clone(), state.clone()
        want = launch(plain_conv, plain_state, proj, lens, slots, fresh, build)
        cut_conv, cut_state = conv.clone(), state.clone()
        got = launch(cut_conv, cut_state, proj, lens, slots, fresh, build, snapshots)
        assert torch.equal(got, want), build
        assert torch.equal(cut_state[slots], plain_state[slots]) and torch.equal(cut_conv[slots], plain_conv[slots])
        for seq, tokens, slot in snapshots:
            start = sum(lens[:seq])
            head_conv, head_state = conv.clone(), state.clone()
            launch(head_conv, head_state, proj[start : start + tokens], [tokens], [slots[seq]], [fresh[seq]], build)
            assert torch.equal(cut_state[slot], head_state[slots[seq]]), (build, seq, tokens)
            assert torch.equal(cut_conv[slot], head_conv[slots[seq]]), (build, seq, tokens)


# --- through the model ----------------------------------------------------------


def _load(path, dtype="float32"):
    model = NanoQwen35ForCausalLM.from_pretrained(
        path, device="cuda", dtype=dtype, attention_backend="torch", linear_backend="torch"
    )
    assert model.gdn_prefill_build is not None
    model.gdn_backend = model.gdn_prefill_backend = model.norm_backend = "triton"
    model.fuse_backend = "torch"
    return model


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_models_rule_tiers_reach_the_kernel(checkpoint, monkeypatch, dtype):
    """tiny_qwen35.GROUPED_PREFILL (five prefill sequences, then eight beside
    a decode row) with the delta rule as the CUDA kernel for every step, then
    for the steps of up to five sequences only: the logits and the states of
    the model on the Triton kernel."""
    model = _load(checkpoint, dtype)
    model.gdn_rule_tiers = ()  # the Triton kernel first, whatever the table gave the model
    build = (32, 1, 1, 8)
    assert qwen35.verified_gdn_rule_build(model.config, model.dtype, DEVICE, build)
    want_cache, prompts, want = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    rules = []

    def watching(proj, *args, **kwargs):
        rules.append(kwargs.get("rule"))
        return gdn_prefill(proj, *args, **kwargs)

    monkeypatch.setattr(qwen35, "gdn_prefill", watching)
    layers = len(model.config.linear_layers)

    def close(a, b):
        if dtype == "float32":
            torch.testing.assert_close(a.float(), b.float(), atol=2e-3, rtol=2e-3)
        else:  # a last bit of a layer's output rounds the other way, and the layers after it see that
            assert (a.float() - b.float()).abs().mean() < 0.05 * b.float().std()

    for tiers, expected in (
        (((1, build),), [build] * layers * 2),
        (((1, build), (6, None)), [build] * layers + [None] * layers),
    ):
        rules.clear()
        model.gdn_rule_tiers = tiers
        cache, _, got = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
        assert rules == expected
        for slot in prompts:
            close(got[slot], want[slot])
            assert (got[slot].argmax(-1) == want[slot].argmax(-1)).float().mean() > 0.9
        for layer in range(layers):
            close(cache.recurrent_states[layer][:-1], want_cache.recurrent_states[layer][:-1])
            close(cache.conv_states[layer][:-1], want_cache.conv_states[layer][:-1])


def test_a_model_takes_the_tables_tiers_that_pass_the_check(checkpoint, monkeypatch):
    """At load: the table's CUDA builds once checked, a None tier as it is,
    and no tier for a build the kernel lacks at the model's heads."""
    table = ((1, (32, 1, 1, 8)), (2, (8, 1, 1, 8)), (4, None), (9, (64, 2, 1, 16)))
    monkeypatch.setattr(qwen35, "GDN_RULE_TIERS", table)
    model = NanoQwen35ForCausalLM.from_pretrained(
        checkpoint, device="cuda", attention_backend="torch", linear_backend="torch"
    )
    assert model.gdn_rule_tiers == (table[0], table[2], table[3])


def test_the_step_kernels_take_the_rule_launch_alone():
    """kernels/gdn_prefill.py's launches one at a time, as a benchmark calls
    them: the third as the CUDA kernel fills the rows the Triton one does."""
    config = gdn_config(16, 2, 128, 128)
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 2, torch.bfloat16, "cuda")
    rows = qwen35.prefill_rows([70, 5], 0, torch.arange(2, device="cuda"), torch.zeros(2, dtype=torch.bool, device="cuda"), DEVICE)
    index = (rows.starts, rows.lens, rows.slots, rows.keep)
    proj = gdn_decode_proj(config, 75, torch.bfloat16, "cuda")
    sizes = (16, 2, 128, 128, config.linear_conv_kernel_dim)
    keys, gates, values = prefill_kernels.gdn_prefill_inputs(
        proj, conv, rows.token_seqs, *index, conv_weight, a_log, dt_bias, sizes
    )
    outs = []
    for rule in (None, (32, 1, 1, 8)):
        out, step_state = torch.empty(75, config.value_dim, dtype=torch.bfloat16, device="cuda"), state.clone()
        prefill_kernels.gdn_prefill_rule(
            keys, gates, values, proj, step_state, *index, norm_weight, 1e-6, out, sizes, *GDN_PREFILL_BUILDS[0], rule
        )
        outs.append(out.float())
    assert (outs[1] - outs[0]).abs().mean() < 0.01 * outs[0].abs().mean()
