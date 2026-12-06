"""GPU checks for the delta rule in chunks (kernels/gdn_chunk.py): the
kernel alone against the rule token by token, cuts at chunk boundaries,
inside kernels/gdn_prefill.py's step against the reference, with snapshots,
and through the model.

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
from serving.nano_vllm.kernels.gdn_chunk import CHUNK, GDN_CHUNK_BUILDS, chunk_phases, gdn_chunk_rule  # noqa: E402
from serving.nano_vllm.kernels.fla_gdn import GDN_FLA  # noqa: E402
from serving.nano_vllm.kernels.gdn_prefill import GDN_PREFILL_BUILDS, gdn_prefill  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402

DEVICE = torch.device("cuda")
# (key heads, value heads a key head, key head dim, value head dim): the 9B
# model's, and sizes below the tensor cores' tile or not a power of two.
SHAPES = ((16, 2, 128, 128), (2, 2, 64, 40), (1, 2, 128, 9), (3, 1, 32, 24))
SIZES = dict(
    vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
    num_attention_heads=8, num_key_value_heads=2, head_dim=64,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
)
BLOCK_SIZE = 16
# How close a build's values come to the rule's: products in fp32 (ieee,
# tf32x3) and in tf32 (10 bits of mantissa); the output then rounds to the
# model dtype.
TOLERANCE = {"ieee": 1e-4, "tf32x3": 1e-4, "tf32": 5e-3}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_chunk_gpu") / "toy"
    write_toy_checkpoint(path, **SIZES)
    return path


def _rule_inputs(shape, lens, dtype, seed=0):
    """Random inputs of the rule for stretches of ``lens`` tokens: (keys,
    gates, values, state pool, starts, lens, slots, keep). Every other stretch
    starts its sequence here, on a slot full of NaN the kernel must not read;
    the pool has two slots no stretch names. Some tokens forget the state at
    once (alpha 0)."""
    key_heads, repeat, kd, vd = shape
    heads, tokens, sequences = key_heads * repeat, sum(lens), len(lens)
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, key_heads, kd, generator=generator)
    k = torch.randn(tokens, key_heads, kd, generator=generator)
    q = q / q.norm(dim=-1, keepdim=True) * kd**-0.5
    k = k / k.norm(dim=-1, keepdim=True)
    keys = torch.cat((q.reshape(tokens, -1), k.reshape(tokens, -1)), dim=1)
    alpha = 0.5 + 0.5 * torch.rand(tokens, heads, generator=generator)
    alpha[torch.rand(tokens, heads, generator=generator) < 0.02] = 0.0
    gates = torch.cat(((q * k).sum(-1), torch.rand(tokens, heads, generator=generator), alpha), dim=1)
    values = torch.randn(tokens, heads * vd, generator=generator).to(dtype)
    state = torch.randn(sequences + 2, heads, kd, vd, generator=generator) * 0.3
    slots = torch.randperm(sequences + 2, generator=generator)[:sequences]
    keep = torch.arange(sequences) % 2
    state[slots[keep == 0]] = float("nan")
    starts = torch.tensor([sum(lens[:i]) for i in range(sequences)])
    return tuple(t.cuda() for t in (keys, gates, values, state, starts, torch.tensor(lens), slots, keep))


def _rule_reference(keys, gates, values, state, starts, lens, slots, keep, key_heads):
    """The rule token by token in fp64: (output [tokens, value dim], the
    state every stretch's slot is left with)."""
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


def _launch(keys, gates, values, state, starts, counts, positions, slots, keep, key_heads, build, raw=None):
    phases, most = chunk_phases(positions, counts.tolist())
    raw = torch.full_like(values, float("nan")) if raw is None else raw
    gdn_chunk_rule(
        keys, gates, values, state, starts, counts, torch.tensor(phases, device="cuda"), most, slots, keep, raw,
        key_heads, build,
    )
    return raw


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_chunked_rule_is_the_rule_token_by_token(shape, dtype):
    """Every build, stretches of 1 to 130 tokens from phases 0 to 63 (one
    inside a chunk, one across three): the output in the model dtype, the
    states the stretches leave, and nothing else of the pool."""
    lens, positions = [5, 1, 70, 16, 33, 130], [0, CHUNK - 1, 5, CHUNK, 17, 100]
    for build in GDN_CHUNK_BUILDS:
        keys, gates, values, state, starts, counts, slots, keep = _rule_inputs(shape, lens, dtype)
        before = state.clone()
        want, after = _rule_reference(keys, gates, values, state, starts, counts, slots, keep, shape[0])
        raw = _launch(keys, gates, values, state, starts, counts, positions, slots, keep, shape[0], build)
        tol = TOLERANCE[build[3]]
        out_tol = max(tol, 1e-2 if dtype == torch.bfloat16 else 2e-3 if dtype == torch.float16 else 0)
        scale = want.abs().max()
        assert (raw.double() - want).abs().max() <= out_tol * scale, build
        for slot, expected in after.items():
            assert (state[slot].double() - expected).abs().max() <= tol * expected.abs().max(), (build, slot)
        others = [slot for slot in range(state.shape[0]) if slot not in after]
        assert torch.equal(state[others], before[others]), build


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuts_at_chunk_boundaries_leave_the_bits_of_one_launch(dtype):
    """Stretches cut where a chunk ends go through the same chunks: the
    state and the outputs are the bits of one launch. A stretch wholly in the
    first launch leaves the second nothing to do (a stretch of 0 tokens)."""
    shape, lens = (16, 2, 128, 128), [300, 37, 129]
    head = [2 * CHUNK, 37, CHUNK]
    for build in GDN_CHUNK_BUILDS:
        keys, gates, values, state, starts, counts, slots, keep = _rule_inputs(shape, lens, dtype, seed=1)
        whole_state = state.clone()
        whole = _launch(keys, gates, values, whole_state, starts, counts, [0, 0, 0], slots, keep, shape[0], build)
        split_state = state.clone()
        first = torch.tensor(head, device="cuda")
        split = _launch(keys, gates, values, split_state, starts, first, [0, 0, 0], slots, keep, shape[0], build)
        _launch(
            keys, gates, values, split_state, starts + first, counts - first, head, slots, torch.ones_like(keep),
            shape[0], build, raw=split,
        )
        assert torch.equal(split, whole) and torch.equal(split_state[slots], whole_state[slots]), build
        assert torch.isfinite(whole.float()).all() and torch.isfinite(whole_state[slots]).all()


def test_the_kernel_rejects_what_it_cannot_take():
    shape = (2, 2, 64, 40)
    keys, gates, values, state, starts, counts, slots, keep = _rule_inputs(shape, [5, 3], torch.float32)
    raw = torch.empty_like(values)
    phases = torch.zeros(2, dtype=torch.long, device="cuda")
    with pytest.raises(ValueError, match="precision"):
        gdn_chunk_rule(keys, gates, values, state, starts, counts, phases, 1, slots, keep, raw, 2, (32, 4, 4, "fp16", 1))
    with pytest.raises(ValueError, match="phases"):
        gdn_chunk_rule(keys, gates, values, state, starts, counts, phases[:1], 1, slots, keep, raw, 2, GDN_CHUNK_BUILDS[0])
    with pytest.raises(ValueError, match="power of two"):
        gdn_chunk_rule(
            keys, gates, values, state, starts, counts, phases, 1, slots, keep, raw, 2, GDN_CHUNK_BUILDS[0], chunk=48
        )


# --- inside a prefill step ------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_every_build_passes_the_check_at_load_at_the_9b_sizes(dtype):
    """Every build in bf16 (the model's dtype). In fp32 the builds whose
    products are tf32 may miss the check's 1e-3 (S15a: they do, all three)
    and an fp32 model then gets the first that is as exact as fp32; the
    others must pass."""
    config = gdn_config(16, 2, 128, 128)
    passing = [
        build for build in GDN_CHUNK_BUILDS
        if qwen35.gdn_prefill_matches(config, dtype, DEVICE, *GDN_PREFILL_BUILDS[0], chunk=build)
    ]
    required = [build for build in GDN_CHUNK_BUILDS if dtype != torch.float32 or build[3] != "tf32"]
    assert set(required) <= set(passing), sorted(set(required) - set(passing))
    assert qwen35.verified_gdn_chunk_build(config, dtype, DEVICE, candidates=GDN_CHUNK_BUILDS) == passing[0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_snapshots_through_the_chunked_rule(dtype):
    """A step with snapshots at chunk boundaries (as state checkpoints are)
    through the chunked rule: the waves leave the bits of the step without
    snapshots, and a snapshot's slot the bits of a step that stops there; one
    off a boundary the same values up to rounding."""
    config = gdn_config(16, 2, 128, 128)
    triton_build = qwen35.verified_gdn_prefill_build(config, dtype, DEVICE)
    assert triton_build is not None
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 8, dtype, "cuda")
    weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    lens, slots, fresh = [200, 37, 129], [4, 0, 6], [True, False, True]
    positions = [0, 50, 0]
    proj = gdn_decode_proj(config, sum(lens), dtype, "cuda", seed=10)
    build = GDN_CHUNK_BUILDS[0]

    def launch(conv, state, proj, lens, slots, fresh, positions, snapshots=None):
        slots_t, fresh_t = torch.tensor(slots, device="cuda"), torch.tensor(fresh, device="cuda")
        rows = qwen35.prefill_rows(lens, 0, slots_t, fresh_t, DEVICE, positions=positions)
        plan = (
            qwen35.prefill_waves(lens, 0, slots_t, fresh, snapshots, DEVICE, positions=positions) if snapshots else None
        )
        return gdn_prefill(
            proj, conv, state, rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep, *weights,
            block_v=triton_build[0], num_warps=triton_build[1], chunk=build, phases=rows.phases,
            max_chunks=rows.max_chunks, **({"snapshots": plan} if plan else {}),
        )

    plain_conv, plain_state = conv.clone(), state.clone()
    want = launch(plain_conv, plain_state, proj, lens, slots, fresh, positions)
    aligned = [(0, CHUNK, 1), (0, 3 * CHUNK, 2), (2, CHUNK, 3)]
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
    assert (off.float() - want.float()).abs().mean() <= 1e-2 * want.float().abs().mean()
    torch.testing.assert_close(off_state[slots], plain_state[slots], rtol=1e-2, atol=1e-3)


# --- through the model ----------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_model_with_the_chunked_rule(checkpoint, monkeypatch, dtype):
    """tiny_qwen35.GROUPED_PREFILL (five prefill sequences, then eight beside
    a decode row, some continuing) with the chunked rule for every prefill
    step: the chunk argument and phases reach gdn_prefill, and the logits and
    states are the token-by-token kernel's up to rounding."""
    monkeypatch.setenv(qwen35.GDN_CHUNK_ENV, "off")
    model = NanoQwen35ForCausalLM.from_pretrained(
        checkpoint, device="cuda", dtype=dtype, attention_backend="torch", linear_backend="torch"
    )
    assert model.gdn_prefill_build is not None and model.gdn_chunk_build is None  # NANO_GDN_CHUNK=off
    model.gdn_backend = model.gdn_prefill_backend = model.norm_backend = "triton"
    model.fuse_backend = "torch"
    model.gdn_rule_tiers = ()
    want_cache, prompts, want = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    # Before watching: the check at load calls gdn_prefill too.
    model.gdn_chunk_build = qwen35.verified_gdn_chunk_build(
        model.config, model.dtype, DEVICE, candidates=GDN_CHUNK_BUILDS
    )
    model.gdn_chunk_min_tokens = 0
    assert model.gdn_chunk_build is not None
    seen = []

    def watching(proj, *args, **kwargs):
        seen.append((kwargs.get("chunk"), kwargs.get("phases")))
        return gdn_prefill(proj, *args, **kwargs)

    monkeypatch.setattr(qwen35, "gdn_prefill", watching)
    cache, _, got = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    layers = len(model.config.linear_layers)
    assert len(seen) == 2 * layers and all(chunk == model.gdn_chunk_build for chunk, _ in seen)
    assert seen[0][1].tolist() == [0] * 5  # the first batch's sequences all start at 0

    def close(a, b):
        if dtype == "float32":
            torch.testing.assert_close(a.float(), b.float(), atol=5e-3, rtol=5e-3)
        else:
            assert (a.float() - b.float()).abs().mean() < 0.05 * b.float().std()

    for slot in prompts:
        close(got[slot], want[slot])
        assert (got[slot].argmax(-1) == want[slot].argmax(-1)).float().mean() > 0.9
    for layer in range(layers):
        close(cache.recurrent_states[layer][:-1], want_cache.recurrent_states[layer][:-1])
        # The conv states hold a layer's inputs: the first layer's are the embeddings (the same bits); a
        # later layer's come through the layers before it, whose rule rounds differently (S15f).
        if layer == 0:
            assert torch.equal(cache.conv_states[layer][:-1], want_cache.conv_states[layer][:-1])
        else:
            close(cache.conv_states[layer][:-1], want_cache.conv_states[layer][:-1])


def test_a_model_loads_the_chunked_rule_only_when_asked(checkpoint, monkeypatch):
    """NANO_GDN_CHUNK: "off", no build is checked or used; a number, the first
    of qwen35.GDN_CHUNK_CANDIDATES that passes the check (FLA's kernels in
    bf16; none in fp32, which they do not take), for steps of that many
    prompt tokens on; unset, the same from GDN_CHUNK_DEFAULT_TOKENS on."""
    monkeypatch.setenv(qwen35.GDN_CHUNK_ENV, "off")
    model = NanoQwen35ForCausalLM.from_pretrained(checkpoint, device="cuda", attention_backend="torch", linear_backend="torch")
    assert (model.gdn_chunk_build, model.gdn_chunk_min_tokens) == (None, None)
    for setting, tokens in (("256", 256), (None, qwen35.GDN_CHUNK_DEFAULT_TOKENS)):
        if setting is None:
            monkeypatch.delenv(qwen35.GDN_CHUNK_ENV, raising=False)
        else:
            monkeypatch.setenv(qwen35.GDN_CHUNK_ENV, setting)
        for dtype, want in (("float32", None), ("bfloat16", GDN_FLA)):
            model = NanoQwen35ForCausalLM.from_pretrained(
                checkpoint, device="cuda", dtype=dtype, attention_backend="torch", linear_backend="torch"
            )
            assert (model.gdn_chunk_build, model.gdn_chunk_min_tokens) == (want, tokens), (setting, dtype)
