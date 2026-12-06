"""GPU checks for the port of FLA's chunked delta rule (kernels/fla_gdn.py):
the kernels alone against the rule token by token in fp64, cuts at a chunk's
end, against vLLM's copy of FLA on the same inputs, inside
kernels/gdn_prefill.py's step against the reference, with snapshots, and
through the model.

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
from serving.nano_vllm.kernels.fla_gdn import FLA_CHUNK, GDN_FLA, fla_chunk_plan, fla_chunk_rule  # noqa: E402
from serving.nano_vllm.kernels.gdn_prefill import GDN_PREFILL_BUILDS, gdn_prefill  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402

DEVICE = torch.device("cuda")
# (key heads, value heads a key head, key head dim, value head dim): the 9B
# model's, and others FLA's kernels take (head dims up to 256, masked below 64).
SHAPES = ((16, 2, 128, 128), (2, 2, 64, 40), (1, 3, 32, 64), (2, 1, 256, 32))
SIZES = dict(
    vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
    num_attention_heads=8, num_key_value_heads=2, head_dim=64,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
)
BLOCK_SIZE = 16
# The kernels keep their intermediates in the model's dtype by design (FLA's):
# against fp64 from the same inputs, bf16 is about a percent off on average
# (the interpreter: output 1.1e-2, state 6.6e-3 of the mean size), fp16 about
# 30 times less. (output mean, output max, state mean, state max), the means
# against the mean size and the maxima against the largest value.
TOLERANCE = {torch.bfloat16: (2e-2, 1e-1, 1e-2, 5e-2), torch.float16: (2e-3, 1e-2, 1e-3, 5e-3)}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_fla_gpu") / "toy"
    write_toy_checkpoint(path, **SIZES)
    return path


def _inputs(shape, tokens, dtype, seed=0):
    """Random (keys, gates, values) as gdn_prefill_inputs leaves them for FLA's
    kernels: keys in ``dtype``, the log decay in the gates (some tokens forget
    the state at once)."""
    key_heads, repeat, kd, vd = shape
    heads = key_heads * repeat
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, key_heads, kd, generator=generator)
    k = torch.randn(tokens, key_heads, kd, generator=generator)
    q = q / q.norm(dim=-1, keepdim=True) * kd**-0.5
    k = k / k.norm(dim=-1, keepdim=True)
    keys = torch.cat((q.reshape(tokens, -1), k.reshape(tokens, -1)), dim=1).to(dtype)
    log_decay = torch.log(0.5 + 0.5 * torch.rand(tokens, heads, generator=generator))
    log_decay[torch.rand(tokens, heads, generator=generator) < 0.02] = -80.0
    beta = torch.rand(tokens, heads, generator=generator).to(dtype).float()
    gates = torch.cat((torch.zeros(tokens, key_heads), beta, log_decay), dim=1)
    values = torch.randn(tokens, heads * vd, generator=generator).to(dtype)
    return keys.cuda(), gates.cuda(), values.cuda()


def _reference(keys, gates, values, state, starts, lens, slots, keep, key_heads):
    """The rule token by token in fp64 from the kernels' own (rounded) inputs:
    (output [tokens, value dim], the state every stretch's slot is left with)."""
    _, heads, kd, vd = state.shape
    repeat, key_dim = heads // key_heads, key_heads * kd
    out = torch.zeros(values.shape, dtype=torch.float64, device=values.device)
    after = {}
    for start, count, slot, kept in zip(starts, lens, slots, keep):
        s = state[slot].double() if kept else torch.zeros(heads, kd, vd, dtype=torch.float64, device=state.device)
        for t in range(start, start + count):
            q = keys[t, :key_dim].double().view(key_heads, kd).repeat_interleave(repeat, dim=0)
            k = keys[t, key_dim:].double().view(key_heads, kd).repeat_interleave(repeat, dim=0)
            beta = gates[t, key_heads : key_heads + heads].double()[:, None]
            alpha = gates[t, key_heads + heads :].double().exp()[:, None]
            v = values[t].double().view(heads, vd)
            u = torch.einsum("hkv,hk->hv", s, k)
            w = torch.einsum("hkv,hk->hv", s, q)
            delta = beta * (v - alpha * u)
            s = alpha[:, :, None] * s + k[:, :, None] * delta[:, None, :]
            out[t] = (alpha * w + (q * k).sum(-1, keepdim=True) * delta).reshape(-1)
        after[slot] = s
    return out, after


def _launch(keys, gates, values, state, starts, lens, slots, keep, key_heads, raw=None):
    pairs, offsets, chunks = fla_chunk_plan(lens)
    raw = torch.full_like(values, float("nan")) if raw is None else raw
    as_tensor = lambda x: torch.tensor(x, dtype=torch.long, device="cuda")  # noqa: E731
    fla_chunk_rule(
        keys, gates, values, state, as_tensor(starts), as_tensor(lens), as_tensor(slots), as_tensor(keep), raw,
        key_heads, as_tensor(pairs), as_tensor(offsets), chunks,
    )
    return raw


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
def test_fla_is_the_rule_token_by_token(shape, dtype):
    """A wave's stretches (gaps between them, 1 to 130 tokens, one inside a
    chunk, one across three) from fresh and kept states: the outputs, the
    states the stretches leave, rows between stretches and slots no stretch
    names untouched, a fresh stretch's slot (NaN) not read."""
    key_heads, repeat, kd, vd = shape
    lens, gaps = [5, 1, 70, 64, 33, 130], [0, 3, 0, 2, 1, 0]
    starts, row = [], 0
    for gap, count in zip(gaps, lens):
        row += gap
        starts.append(row)
        row += count
    keys, gates, values = _inputs(shape, row + 2, dtype)
    heads = key_heads * repeat
    generator = torch.Generator().manual_seed(1)
    state = (torch.randn(len(lens) + 2, heads, kd, vd, generator=generator) * 0.3).cuda()
    slots = torch.randperm(len(lens) + 2, generator=generator)[: len(lens)].tolist()
    keep = [i % 2 for i in range(len(lens))]
    want, after = _reference(keys, gates, values, state, starts, lens, slots, keep, key_heads)
    got_state = state.clone()
    for slot, kept in zip(slots, keep):
        if not kept:
            got_state[slot] = float("nan")
    raw = _launch(keys, gates, values, got_state, starts, lens, slots, keep, key_heads)
    rows = torch.zeros(raw.shape[0], dtype=torch.bool, device="cuda")
    for start, count in zip(starts, lens):
        rows[start : start + count] = True
    out_mean, out_max, state_mean, state_max = TOLERANCE[dtype]
    diff = (raw[rows].double() - want[rows]).abs()
    assert diff.mean() <= out_mean * want[rows].abs().mean()
    assert diff.max() <= out_max * want[rows].abs().max()
    for slot, expected in after.items():
        d = (got_state[slot].double() - expected).abs()
        assert d.mean() <= state_mean * expected.abs().mean(), slot
        assert d.max() <= state_max * expected.abs().max(), slot
    assert torch.isnan(raw[~rows].float()).all()  # rows of no stretch keep what they held
    others = [slot for slot in range(state.shape[0]) if slot not in after]
    assert torch.equal(got_state[others], state[others])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_cut_at_a_chunks_end_leaves_the_bits_of_one_launch(dtype):
    """A sequence cut where one of its chunks ends goes through the same
    chunks: the same state and outputs, bit for bit; cut elsewhere, the same
    values up to rounding."""
    shape = (16, 2, 128, 128)
    tokens = 3 * FLA_CHUNK + 9
    keys, gates, values = _inputs(shape, tokens, dtype, seed=2)
    state = (torch.randn(1, 32, 128, 128) * 0.3).cuda()
    whole_state = state.clone()
    whole = _launch(keys, gates, values, whole_state, [0], [tokens], [0], [1], 16)
    for cut, same in ((FLA_CHUNK, True), (2 * FLA_CHUNK, True), (FLA_CHUNK + 5, False)):
        part_state = state.clone()
        raw = _launch(keys, gates, values, part_state, [0], [cut], [0], [1], 16)
        _launch(keys, gates, values, part_state, [cut], [tokens - cut], [0], [1], 16, raw=raw)
        if same:
            assert torch.equal(raw, whole) and torch.equal(part_state, whole_state), cut
        else:
            assert (part_state - whole_state).abs().mean() <= 1e-2 * whole_state.abs().mean()
            assert (raw.float() - whole.float()).abs().mean() <= 2e-2 * whole.float().abs().mean()


def test_fla_is_vllms_fla_on_the_same_inputs():
    """The port and vLLM's copy of FLA (what vLLM runs on the A100) on the
    same bf16 inputs, stretches one after the other: the same values up to the
    order of their sums (autotuned tiles may differ)."""
    ops = pytest.importorskip("vllm.third_party.flash_linear_attention.ops")
    shape, lens = (16, 2, 128, 128), [130, 64, 7, 300]
    starts = [sum(lens[:i]) for i in range(len(lens))]
    tokens = sum(lens)
    keys, gates, values = _inputs(shape, tokens, torch.bfloat16, seed=3)
    state = (torch.randn(len(lens), 32, 128, 128) * 0.3).cuda()
    keep = [1, 0, 1, 1]
    got_state = state.clone()
    raw = _launch(keys, gates, values, got_state, starts, lens, list(range(len(lens))), keep, 16)
    initial = (state * torch.tensor(keep, device="cuda").view(-1, 1, 1, 1)).transpose(-1, -2).contiguous()
    o, final = ops.chunk_gated_delta_rule(
        keys[:, : 16 * 128].reshape(1, tokens, 16, 128).contiguous(),
        keys[:, 16 * 128 :].reshape(1, tokens, 16, 128).contiguous(),
        values.view(1, tokens, 32, 128), gates[:, 48:].reshape(1, tokens, 32).contiguous(),
        gates[:, 16:48].reshape(1, tokens, 32).contiguous(), scale=1.0, initial_state=initial,
        output_final_state=True, cu_seqlens=torch.tensor([0, *(s + n for s, n in zip(starts, lens))],
                                                         dtype=torch.int32, device="cuda"),
    )
    theirs = o.reshape(tokens, -1).float()
    assert (raw.float() - theirs).abs().mean() <= 5e-3 * theirs.abs().mean()
    final = final.transpose(-1, -2)
    assert (got_state - final).abs().mean() <= 5e-3 * final.abs().mean()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_check_at_load_takes_fla_at_the_9b_sizes(dtype):
    config = gdn_config(16, 2, 128, 128)
    assert qwen35.gdn_prefill_matches(config, dtype, DEVICE, *GDN_PREFILL_BUILDS[0], chunk=GDN_FLA)
    assert qwen35.verified_gdn_chunk_build(config, dtype, DEVICE) == GDN_FLA
    assert qwen35.verified_gdn_chunk_build(config, torch.float32, DEVICE) is None  # FLA's kernels take no fp32


def test_snapshots_through_fla():
    """A step with snapshots where chunks end (counted from each sequence's
    first token of the step) through FLA's kernels: the waves leave the bits
    of the step without snapshots, and a snapshot's slot the bits of a step
    that stops there; one elsewhere the same values up to rounding."""
    config = gdn_config(16, 2, 128, 128)
    dtype = torch.bfloat16
    triton_build = qwen35.verified_gdn_prefill_build(config, dtype, DEVICE)
    assert triton_build is not None
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 8, dtype, "cuda")
    weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    lens, slots, fresh = [200, 37, 129], [4, 0, 6], [True, False, True]
    positions = [0, 50, 0]
    proj = gdn_decode_proj(config, sum(lens), dtype, "cuda", seed=10)

    def launch(conv, state, proj, lens, slots, fresh, positions, snapshots=None):
        slots_t, fresh_t = torch.tensor(slots, device="cuda"), torch.tensor(fresh, device="cuda")
        rows = qwen35.prefill_rows(lens, 0, slots_t, fresh_t, DEVICE, positions=positions)
        plan = (
            qwen35.prefill_waves(lens, 0, slots_t, fresh, snapshots, DEVICE, positions=positions) if snapshots else None
        )
        return gdn_prefill(
            proj, conv, state, rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep, *weights,
            block_v=triton_build[0], num_warps=triton_build[1], chunk=GDN_FLA, fla_plan=rows.fla_plan,
            **({"snapshots": plan} if plan else {}),
        )

    plain_conv, plain_state = conv.clone(), state.clone()
    want = launch(plain_conv, plain_state, proj, lens, slots, fresh, positions)
    aligned = [(0, FLA_CHUNK, 1), (0, 3 * FLA_CHUNK, 2), (2, FLA_CHUNK, 3)]
    cut_conv, cut_state = conv.clone(), state.clone()
    got = launch(cut_conv, cut_state, proj, lens, slots, fresh, positions, aligned)
    assert torch.equal(got, want)
    assert torch.equal(cut_state[slots], plain_state[slots]) and torch.equal(cut_conv[slots], plain_conv[slots])
    for seq, tokens, slot in aligned:
        start = sum(lens[:seq])
        head_conv, head_state = conv.clone(), state.clone()
        launch(
            head_conv, head_state, proj[start : start + tokens], [tokens], [slots[seq]], [fresh[seq]], [positions[seq]]
        )
        assert torch.equal(cut_state[slot], head_state[slots[seq]]), (seq, tokens)
        assert torch.equal(cut_conv[slot], head_conv[slots[seq]]), (seq, tokens)
    off_conv, off_state = conv.clone(), state.clone()
    off = launch(off_conv, off_state, proj, lens, slots, fresh, positions, [(0, 100, 1), (1, 3, 2)])
    assert (off.float() - want.float()).abs().mean() <= 2e-2 * want.float().abs().mean()
    assert (off_state[slots] - plain_state[slots]).abs().mean() <= 1e-2 * plain_state[slots].abs().mean()


def test_a_model_with_fla(checkpoint, monkeypatch):
    """tiny_qwen35.GROUPED_PREFILL (five prefill sequences, then eight beside
    a decode row, some continuing) in bf16 with FLA's kernels for every
    prefill step: "fla" and the plan reach gdn_prefill, and the logits and
    states are the token-by-token kernels' up to rounding."""
    monkeypatch.setenv(qwen35.GDN_CHUNK_ENV, "off")
    model = NanoQwen35ForCausalLM.from_pretrained(
        checkpoint, device="cuda", dtype="bfloat16", attention_backend="torch", linear_backend="torch"
    )
    assert model.gdn_prefill_build is not None and model.gdn_chunk_build is None  # NANO_GDN_CHUNK=off
    model.gdn_backend = model.gdn_prefill_backend = model.norm_backend = "triton"
    model.fuse_backend = "torch"
    model.gdn_rule_tiers = ()
    want_cache, prompts, want = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    model.gdn_chunk_build = qwen35.verified_gdn_chunk_build(model.config, model.dtype, DEVICE)
    model.gdn_chunk_min_tokens = 0
    assert model.gdn_chunk_build == GDN_FLA
    seen = []

    def watching(proj, *args, **kwargs):
        seen.append((kwargs.get("chunk"), kwargs.get("fla_plan")))
        return gdn_prefill(proj, *args, **kwargs)

    monkeypatch.setattr(qwen35, "gdn_prefill", watching)
    cache, _, got = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    layers = len(model.config.linear_layers)
    assert len(seen) == 2 * layers and all(chunk == GDN_FLA and plan is not None for chunk, plan in seen)
    for slot in prompts:
        diff = (got[slot].float() - want[slot].float()).abs()
        assert diff.mean() < 0.05 * want[slot].float().std()
        # The top token wherever the reference's top two logits are apart by more than the rounding (a random
        # toy model's often are not: S16a, 18 of 21 alike over every position).
        top2 = want[slot].float().topk(2, dim=-1).values
        clear = (top2[..., 0] - top2[..., 1]) > 4 * diff.mean()
        assert clear.any() and (got[slot].argmax(-1) == want[slot].argmax(-1))[clear].all()
    for layer in range(layers):
        a, b = cache.recurrent_states[layer][:-1], want_cache.recurrent_states[layer][:-1]
        assert (a - b).abs().mean() <= 3e-2 * b.abs().mean(), layer
        if layer == 0:  # the first layer's inputs are the embeddings: its conv states are the same bits
            assert torch.equal(cache.conv_states[layer][:-1], want_cache.conv_states[layer][:-1])
