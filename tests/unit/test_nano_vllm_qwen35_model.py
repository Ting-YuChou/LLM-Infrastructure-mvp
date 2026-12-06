"""Qwen3.5's reference decoder (qwen35.py): against transformers where it
ships the model, and against itself across its paths everywhere."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_qwen35 import (  # noqa: E402
    GROUPED_PREFILL_SIZES,
    PagedDriver as Paged,
    build_tiny_qwen35,
    gdn_config,
    gdn_decode_inputs,
    gdn_decode_proj,
    gdn_decode_reference,
    grouped_prefill,
    qwen35_transformers_available,
    toy_weights,
    write_toy_checkpoint,
)

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels.gdn import gdn_decode  # noqa: E402
from serving.nano_vllm.kernels.gdn_prefill import GDN_PREFILL_BUILDS, gdn_prefill  # noqa: E402
from serving.nano_vllm.kernels.scaled_rmsnorm import (  # noqa: E402
    add_scaled_rms_norm,
    add_scaled_rms_norm_reference,
    scaled_rms_norm,
    scaled_rms_norm_reference,
)
from serving.nano_vllm.qwen35 import (  # noqa: E402
    HybridPagedCache,
    NanoQwen35ForCausalLM,
    Qwen35Config,
    gdn_chunks,
    gdn_step,
    gdn_prefill_reference,
    is_qwen35_checkpoint,
    load_text_weights,
    prefill_groups,
    prefill_rows,
)

needs_hf = pytest.mark.skipif(
    not qwen35_transformers_available(), reason="needs a transformers with Qwen3.5 (5.x)"
)
BLOCK_SIZE = 4


def _load(path, **kwargs):
    return NanoQwen35ForCausalLM.from_pretrained(path, device="cpu", attention_backend="torch", **kwargs)


def _toy(tmp_path, **overrides):
    write_toy_checkpoint(tmp_path / "toy", **overrides)
    return _load(tmp_path / "toy")


def _ids(count, vocab=40, seed=3):
    return torch.randint(0, vocab, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


# --- the delta rule -------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 5, 64, 65, 150])
def test_chunked_delta_rule_equals_the_token_by_token_rule(tokens):
    generator = torch.Generator().manual_seed(tokens)
    n, heads, dk, dv = 2, 3, 8, 6
    query = torch.randn(n, tokens, heads, dk, generator=generator, dtype=torch.float64) * 0.3
    key = torch.nn.functional.normalize(torch.randn(n, tokens, heads, dk, generator=generator, dtype=torch.float64), dim=-1)
    value = torch.randn(n, tokens, heads, dv, generator=generator, dtype=torch.float64)
    beta = torch.rand(n, tokens, heads, generator=generator, dtype=torch.float64)
    g = -torch.rand(n, tokens, heads, generator=generator, dtype=torch.float64)
    state = torch.randn(n, heads, dk, dv, generator=generator, dtype=torch.float64)

    step_state, outs = state, []
    for t in range(tokens):
        out, step_state = gdn_step(query[:, t], key[:, t], value[:, t], beta[:, t], g[:, t], step_state)
        outs.append(out)
    chunk_out, chunk_state = gdn_chunks(query, key, value, beta, g, state)

    torch.testing.assert_close(chunk_out, torch.stack(outs, dim=1), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(chunk_state, step_state, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("chunk", [64, 7])
def test_padding_tokens_leave_the_state_and_the_other_outputs_alone(chunk):
    """Tokens with beta 0 and g 0 after a sequence's own (how a batch pads
    its shorter sequences): the state and the real tokens' outputs are those
    of the sequence alone."""
    generator = torch.Generator().manual_seed(chunk)
    tokens, padding, heads, dk, dv = 20, 9, 3, 8, 6
    shape = (1, tokens + padding, heads)
    query = torch.randn(*shape, dk, generator=generator) * 0.3
    key = torch.nn.functional.normalize(torch.randn(*shape, dk, generator=generator), dim=-1)
    value = torch.randn(*shape, dv, generator=generator)
    beta = torch.rand(*shape, generator=generator)
    g = -torch.rand(*shape, generator=generator)
    beta[:, tokens:] = 0
    g[:, tokens:] = 0
    state = torch.randn(1, heads, dk, dv, generator=generator)

    alone_out, alone_state = gdn_chunks(
        query[:, :tokens], key[:, :tokens], value[:, :tokens], beta[:, :tokens], g[:, :tokens], state, chunk=chunk
    )
    padded_out, padded_state = gdn_chunks(query, key, value, beta, g, state, chunk=chunk)

    torch.testing.assert_close(padded_out[:, :tokens], alone_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(padded_state, alone_state, atol=1e-5, rtol=1e-5)


def test_delta_rule_step_writes_the_value_at_the_key():
    """beta 1 and no decay: after the step the state returns the value for
    the key it was written at."""
    key = torch.nn.functional.normalize(torch.randn(1, 1, 8), dim=-1)
    value = torch.randn(1, 1, 5)
    state = torch.randn(1, 1, 8, 5)
    out, new_state = gdn_step(key, key, value, torch.ones(1, 1), torch.zeros(1, 1), state)
    torch.testing.assert_close(out, value, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close((new_state * key.unsqueeze(-1)).sum(-2), value, atol=1e-5, rtol=1e-5)


# --- config and loading ---------------------------------------------------


def test_config_reads_the_nested_text_config(tmp_path):
    write_toy_checkpoint(tmp_path / "m", multimodal=True)
    config = Qwen35Config.from_pretrained(tmp_path / "m")
    assert config.layer_types == ("linear_attention",) * 3 + ("full_attention",)
    assert config.attention_layers == (3,) and config.linear_layers == (0, 1, 2)
    assert (config.head_dim, config.rotary_dim) == (16, 4)
    assert (config.key_dim, config.value_dim, config.conv_dim) == (16, 32, 64)
    assert config.rope_theta == 1e7 and not config.tie_word_embeddings
    assert is_qwen35_checkpoint(tmp_path / "m")


def test_config_fills_layer_types_from_the_interval(tmp_path):
    cfg, _ = write_toy_checkpoint(tmp_path / "m", multimodal=False, num_hidden_layers=6)
    data = json.loads((tmp_path / "m" / "config.json").read_text())
    del data["layer_types"]
    data["full_attention_interval"] = 3
    (tmp_path / "m" / "config.json").write_text(json.dumps(data))
    config = Qwen35Config.from_pretrained(tmp_path / "m")
    assert config.attention_layers == (2, 5)


def test_other_model_types_are_not_qwen35(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert not is_qwen35_checkpoint(tmp_path)
    assert not is_qwen35_checkpoint(tmp_path / "missing")
    with pytest.raises(ValueError, match="not a Qwen3.5 config"):
        Qwen35Config.from_pretrained(tmp_path)


def test_loader_keeps_the_decoder_and_skips_vision_and_mtp(tmp_path):
    _, weights = write_toy_checkpoint(tmp_path / "m", multimodal=True)
    loaded = load_text_weights(tmp_path / "m")
    assert set(loaded) == set(weights)
    torch.testing.assert_close(loaded["model.layers.0.linear_attn.A_log"], weights["model.layers.0.linear_attn.A_log"])


def test_both_checkpoint_layouts_load_the_same_model(tmp_path):
    write_toy_checkpoint(tmp_path / "multi", multimodal=True)
    write_toy_checkpoint(tmp_path / "text", multimodal=False)
    ids = torch.tensor([_ids(9)])
    a, b = _load(tmp_path / "multi"), _load(tmp_path / "text")
    torch.testing.assert_close(a.forward(ids, a.new_cache(1, 16)), b.forward(ids, b.new_cache(1, 16)))


def test_checkpoints_the_loader_cannot_read_are_rejected(tmp_path):
    write_toy_checkpoint(tmp_path / "m")
    data = json.loads((tmp_path / "m" / "config.json").read_text())
    data["quantization_config"] = {"quant_method": "compressed-tensors"}
    (tmp_path / "m" / "config.json").write_text(json.dumps(data))
    with pytest.raises(NotImplementedError, match="BF16"):
        _load(tmp_path / "m")


def test_missing_tensors_are_reported(tmp_path):
    cfg, weights = toy_weights()
    del weights["model.layers.0.linear_attn.dt_bias"]
    config = Qwen35Config(**{k: v for k, v in cfg.items() if k != "layer_types"}, layer_types=tuple(cfg["layer_types"]))
    with pytest.raises(ValueError, match="missing 1 tensors"):
        NanoQwen35ForCausalLM(config, weights, torch.device("cpu"), torch.float32)


def test_projections_are_stacked_at_load(tmp_path):
    model = _toy(tmp_path)
    gdn, attention = model.layers[0], model.layers[3]
    assert gdn.mixer.in_proj.shape == (64 + 32 + 4 + 4, 32)
    assert attention.mixer.in_proj.shape == (2 * 64 + 32 + 32, 32)
    assert gdn.gate_up.shape == (128, 32)
    assert (gdn.index, attention.index, model.num_kv_layers) == (0, 0, 1)


# --- the paths agree with each other --------------------------------------


def test_static_decode_continues_the_prefill(tmp_path):
    """Prefill then token-by-token decode gives the logits of one full pass
    (the chunked rule and the recurrent rule, the conv window and its state)."""
    model = _toy(tmp_path)
    ids = torch.tensor([_ids(90), _ids(90, seed=4)])
    full = model.forward(ids, model.new_cache(2, 128))
    cache = model.new_cache(2, 128)
    parts = [model.forward(ids[:, :70], cache)]
    for t in range(70, 90):
        parts.append(model.forward(ids[:, t : t + 1], cache, start_pos=t))
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=2e-4, rtol=2e-4)


def test_static_prefill_in_pieces_equals_one_pass(tmp_path):
    model = _toy(tmp_path)
    ids = torch.tensor([_ids(150)])
    full = model.forward(ids, model.new_cache(1, 160))
    cache = model.new_cache(1, 160)
    parts = [model.forward(ids[:, a:b], cache, start_pos=a) for a, b in ((0, 3), (3, 70), (70, 71), (71, 150))]
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=2e-4, rtol=2e-4)


def test_static_cache_is_cleared_by_a_new_prompt(tmp_path):
    model = _toy(tmp_path)
    ids = torch.tensor([_ids(12)])
    cache = model.new_cache(1, 32)
    model.forward(torch.tensor([_ids(20, seed=9)]), cache)
    torch.testing.assert_close(model.forward(ids, cache), model.forward(ids, model.new_cache(1, 32)))


def test_paged_prefill_and_decode_equal_the_static_path(tmp_path):
    model = _toy(tmp_path)
    ids = _ids(80)
    expected = model.forward(torch.tensor([ids]), model.new_cache(1, 96))[0]
    paged = Paged(model)
    parts = [paged.step([(0, ids[:66])])]
    for t in range(66, 80):
        parts.append(paged.step([(0, [ids[t]])]))
    torch.testing.assert_close(torch.cat(parts, dim=0), expected, atol=2e-4, rtol=2e-4)


def test_paged_chunked_prefill_equals_one_pass(tmp_path):
    model = _toy(tmp_path)
    ids = _ids(75)
    expected = model.forward(torch.tensor([ids]), model.new_cache(1, 96))[0]
    paged = Paged(model)
    parts = [paged.step([(2, ids[a:b])]) for a, b in ((0, 30), (30, 31), (31, 75))]
    torch.testing.assert_close(torch.cat(parts, dim=0), expected, atol=2e-4, rtol=2e-4)


def test_mixed_batch_decodes_and_prefills_in_one_forward(tmp_path):
    """Two decode rows and two prefill rows in one batch each get what they
    would alone; the rows use state slots in an order of their own."""
    model = _toy(tmp_path)
    prompts = {slot: _ids(n, seed=slot + 10) for slot, n in ((3, 21), (0, 9), (1, 70), (2, 5))}
    expected = {
        slot: model.forward(torch.tensor([ids]), model.new_cache(1, 96))[0] for slot, ids in prompts.items()
    }
    paged = Paged(model)
    first = paged.step([(3, prompts[3][:20]), (0, prompts[0][:8])])
    torch.testing.assert_close(first[:20], expected[3][:20], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(first[20:], expected[0][:8], atol=2e-4, rtol=2e-4)
    mixed = paged.step([(3, prompts[3][20:]), (0, prompts[0][8:]), (1, prompts[1]), (2, prompts[2])])
    torch.testing.assert_close(mixed[0], expected[3][20], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(mixed[1], expected[0][8], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(mixed[2:72], expected[1], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(mixed[72:], expected[2], atol=2e-4, rtol=2e-4)


def test_prefill_groups_pad_within_their_limit():
    cpu = torch.device("cpu")
    # Decode rows are left out; equally long neighbours need no padding.
    (group,) = prefill_groups([1, 1, 64, 64, 64], 2, cpu)
    assert (group.seqs.tolist(), group.length, group.span, group.lens) == ([2, 3, 4], 64, (2, 194), None)

    lens = [1, 70, 100, 100, 12, 96, 1]
    groups = prefill_groups(lens, 1, cpu)
    # 100, 100, 96 and 70 pad 34 of 400 token slots; 12 would make it 122 of
    # 500, and the last token 11 of 24 beside the 12.
    assert [g.seqs.tolist() for g in groups] == [[1, 2, 3, 5], [4], [6]]
    padded = groups[0]
    assert (padded.length, padded.span, padded.lens.tolist()) == (100, None, [70, 100, 100, 96])
    assert padded.rows.tolist() == list(range(1, 271)) + list(range(283, 379))
    assert padded.cells.tolist() == (
        list(range(70)) + list(range(100, 200)) + list(range(200, 300)) + list(range(300, 396))
    )
    assert [g.span for g in groups[1:]] == [(271, 283), (379, 380)]

    apart = prefill_groups(lens, 1, cpu, together=False)
    assert [g.seqs.tolist() for g in apart] == [[2], [3], [5], [1], [4], [6]]
    assert all(g.span is not None for g in apart)
    assert prefill_groups([1, 1, 1], 3, cpu) == []


@pytest.mark.parametrize("seed", range(20))
def test_prefill_groups_cover_every_token_once_within_the_limit(seed):
    generator = torch.Generator().manual_seed(seed)
    lens = torch.randint(1, 200, (int(torch.randint(1, 12, (1,), generator=generator)),), generator=generator)
    lens = [1, 1] + lens.tolist()
    rows, slots = [], 0
    for group in prefill_groups(lens, 2, torch.device("cpu")):
        count = group.seqs.shape[0]
        slots += count * group.length
        if group.span is not None:
            rows += range(*group.span)
            assert group.span[1] - group.span[0] == count * group.length
        else:
            rows += group.rows.tolist()
            assert group.cells.unique().shape == group.cells.shape and int(group.cells.max()) < count * group.length
    assert sorted(rows) == list(range(2, sum(lens)))
    assert slots <= (sum(lens) - 2) / (1 - qwen35.GDN_PREFILL_WASTE)


def test_prefill_sequences_of_a_batch_go_through_the_chunked_rule_together(tmp_path, monkeypatch):
    """Sequences of several lengths in a batch, some continuing an earlier
    batch, are padded into groups: each gets the static path's logits, and
    the logits and states of the same sequences taken one at a time."""
    model = _toy(tmp_path)
    sizes = []
    chunks = qwen35.gdn_chunks

    def recording(query, *rest, **kwargs):
        sizes.append(query.shape[0])
        return chunks(query, *rest, **kwargs)

    monkeypatch.setattr(qwen35, "gdn_chunks", recording)
    cache, prompts, logits = grouped_prefill(model, model.config.vocab_size)
    linear_layers = len(model.config.linear_layers)
    assert sizes == [n for batch in GROUPED_PREFILL_SIZES for _ in range(linear_layers) for n in batch]
    for slot, ids in prompts.items():
        expected = model.forward(torch.tensor([ids]), model.new_cache(1, 96))[0]
        torch.testing.assert_close(logits[slot], expected, atol=2e-4, rtol=2e-4)

    sizes.clear()
    model.gdn_prefill_together = False
    apart_cache, _, apart = grouped_prefill(model, model.config.vocab_size)
    assert set(sizes) == {1}
    for slot in prompts:
        torch.testing.assert_close(logits[slot], apart[slot], atol=1e-4, rtol=1e-4)
    # The first layer's convolution state holds inputs no delta rule touched.
    assert torch.equal(cache.conv_states[0][:-1], apart_cache.conv_states[0][:-1])
    for layer in range(linear_layers):
        torch.testing.assert_close(
            cache.conv_states[layer][:-1], apart_cache.conv_states[layer][:-1], atol=1e-5, rtol=1e-4
        )
        torch.testing.assert_close(
            cache.recurrent_states[layer][:-1], apart_cache.recurrent_states[layer][:-1], atol=1e-5, rtol=1e-4
        )


def test_a_reused_state_slot_starts_from_no_state(tmp_path):
    """A finished sequence leaves its states in the slot; the next sequence in
    that slot starts at position 0, which clears them, as a prefill row and as
    a one-token (decode-shaped) row."""
    model = _toy(tmp_path)
    paged = Paged(model)
    paged.step([(1, _ids(40, seed=5))])
    paged.release(1)
    ids = _ids(12, seed=6)
    expected = model.forward(torch.tensor([ids]), model.new_cache(1, 16))[0]
    torch.testing.assert_close(paged.step([(1, ids)]), expected, atol=2e-4, rtol=2e-4)
    paged.release(1)
    one = torch.cat([paged.step([(1, [token])]) for token in ids], dim=0)
    torch.testing.assert_close(one, expected, atol=2e-4, rtol=2e-4)


def test_the_decode_kernel_is_the_default_and_the_cpu_keeps_the_reference(tmp_path):
    write_toy_checkpoint(tmp_path / "toy")
    model = _load(tmp_path / "toy")
    assert model.gdn_backend == "triton"
    assert model.gdn_warps is None  # no build of the kernel was checked: there is no CUDA here
    assert (model.gdn_prefill_backend, model.gdn_prefill_build) == ("triton", None)  # nor of the prefill kernels
    assert _load(tmp_path / "toy", use_triton=False).gdn_backend == "torch"
    ids = _ids(30)
    logits = []
    for backend in ("triton", "torch"):
        model.gdn_backend = backend
        paged = Paged(model)
        logits.append(torch.cat([paged.step([(0, ids[:20])])] + [paged.step([(0, [t])]) for t in ids[20:]]))
    assert torch.equal(*logits)  # no CUDA: both are the reference operations


def test_decode_rows_reach_the_kernel_through_its_interface(tmp_path, monkeypatch):
    """On CUDA qwen35.py hands a layer's decode rows to kernels/gdn.py's
    gdn_decode. Here a stand-in with that signature (the reference
    operations) takes them on the CPU: a prefill batch gives it nothing, a
    mixed batch its two decode rows, decode-only batches every row, one of
    them a sequence that starts with a one-token row on a reused slot."""
    model = _toy(tmp_path)
    calls = []

    def stand_in(
        proj, conv_states, recurrent_states, slots, positions, conv_weight, a_log, dt_bias, norm_weight, eps,
        num_warps=None,
    ):
        assert num_warps == 2  # the build the model was told had passed its check
        calls.append(proj.shape[0])
        return gdn_decode_reference(
            model.config, proj, conv_states, recurrent_states, slots, positions, conv_weight, a_log, dt_bias,
            norm_weight, eps,
        )

    model.gdn_warps = 2
    monkeypatch.setattr(qwen35, "gdn_decode", stand_in)
    prompts = {slot: _ids(n, seed=slot + 10) for slot, n in ((3, 24), (0, 12), (1, 70), (2, 4))}
    expected = {
        slot: model.forward(torch.tensor([ids]), model.new_cache(1, 96))[0] for slot, ids in prompts.items()
    }
    layers = len(model.config.linear_layers)
    paged = Paged(model)
    first = paged.step([(3, prompts[3][:20]), (0, prompts[0][:8])])
    assert calls == []
    torch.testing.assert_close(first[:20], expected[3][:20], atol=2e-4, rtol=2e-4)
    mixed = paged.step([(3, prompts[3][20:21]), (0, prompts[0][8:9]), (1, prompts[1])])
    assert calls == [2] * layers
    torch.testing.assert_close(mixed[0], expected[3][20], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(mixed[1], expected[0][8], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(mixed[2:], expected[1], atol=2e-4, rtol=2e-4)
    paged.release(1)
    for step in range(3):
        # Slot 1's next sequence arrives one token at a time, from position 0.
        decode = paged.step([(3, [prompts[3][21 + step]]), (1, [prompts[2][step]]), (0, [prompts[0][9 + step]])])
        torch.testing.assert_close(decode[0], expected[3][21 + step], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(decode[1], expected[2][step], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(decode[2], expected[0][9 + step], atol=2e-4, rtol=2e-4)
    assert calls == [2] * layers + [3] * (3 * layers)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kernel_builds_are_checked_against_the_reference(monkeypatch, dtype):
    """verified_gdn_warps takes the first build that reproduces the reference
    and none when none does. The stand-in kernel here is the reference itself,
    except with the warp counts named in ``broken``."""
    config = gdn_config(2, 2, 8, 8)
    broken, launches = {}, []

    def stand_in(proj, conv_states, recurrent_states, slots, positions, *weights, num_warps=None):
        launches.append(num_warps)
        out = gdn_decode_reference(config, proj, conv_states, recurrent_states, slots, positions, *weights)
        fault = broken.get(num_warps)
        if fault == "raises":
            raise RuntimeError("no such build")
        if fault == "output":
            out = out * 1.5
        if fault == "state":
            recurrent_states[slots[0], 0, 0] += 0.5  # one row of one head's state
        if fault == "conv":
            conv_states[slots[0], 0, 0] += 0.01
        return out

    monkeypatch.setattr(qwen35, "gdn_decode", stand_in)
    monkeypatch.setattr(qwen35, "_VERIFIED_GDN_WARPS", {})
    cpu = torch.device("cpu")
    assert qwen35.verified_gdn_warps(config, dtype, cpu) == 4
    count = len(launches)
    assert qwen35.verified_gdn_warps(config, dtype, cpu) == 4 and len(launches) == count  # remembered
    for fault in ("output", "state", "conv", "raises"):
        broken.clear()
        broken[4] = fault
        monkeypatch.setattr(qwen35, "_VERIFIED_GDN_WARPS", {})
        assert qwen35.verified_gdn_warps(config, dtype, cpu) == 2, fault
        assert qwen35.verified_gdn_warps(config, dtype, cpu, candidates=(4,)) is None, fault
    broken.update({2: "state", 1: "output"})
    monkeypatch.setattr(qwen35, "_VERIFIED_GDN_WARPS", {})
    assert qwen35.verified_gdn_warps(config, dtype, cpu) is None


def test_prefill_rows_name_each_tokens_sequence():
    slots, fresh = torch.tensor([7, 2, 5, 0]), torch.tensor([False, False, True, False])
    rows = prefill_rows([1, 1, 5, 3], 2, slots, fresh, torch.device("cpu"))
    assert rows.token_seqs.tolist() == [0] * 5 + [1] * 3
    assert (rows.starts.tolist(), rows.lens.tolist()) == ([0, 5], [5, 3])
    assert (rows.slots.tolist(), rows.keep.tolist()) == ([5, 0], [0, 1])
    tensors = (rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep)
    assert all(t.dtype == torch.long and t.is_contiguous() for t in tensors)
    assert (rows.phases, rows.max_chunks, rows.fla_plan) == (None, 0, None)  # no positions: no chunked rule
    # With the sequences' first positions: each one's phase in a chunk of 64
    # and the most chunks one spans (the second: 3 tokens from 126, two chunks),
    # and FLA's plan: chunks counted from each sequence's first token.
    rows = prefill_rows([1, 1, 5, 3], 2, slots, fresh, torch.device("cpu"), positions=[0, 126])
    assert (rows.phases.tolist(), rows.max_chunks) == ([0, 62], 2)
    assert rows.phases.dtype == torch.long and rows.phases.is_contiguous()
    assert rows.token_seqs.tolist() == [0] * 5 + [1] * 3
    pairs, offsets, chunks = rows.fla_plan
    assert (pairs.tolist(), offsets.tolist(), chunks) == ([0, 0, 1, 0], [0, 1, 2], 2)
    rows = prefill_rows([130, 64, 1], 0, torch.tensor([0, 1, 2]), torch.tensor([True] * 3), torch.device("cpu"),
                        positions=[0, 0, 0])
    pairs, offsets, chunks = rows.fla_plan
    assert pairs.view(-1, 2).tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [2, 0]]
    assert (offsets.tolist(), chunks) == ([0, 3, 4, 5], 5)


@pytest.mark.parametrize("first", [0, 1, 2, 3, 7])
def test_prefill_rows_slots_start_on_a_16_byte_boundary(first):
    """Triton builds a kernel variant per pointer alignment: the prompts'
    slots after an odd number of decode rows are a copy, not a slice that
    starts 8 bytes into a 16-byte word (run s16c's mid-serving compiles)."""
    query_lens = [1] * first + [4, 3]
    slots = torch.arange(10, 10 + len(query_lens))  # one per sequence of the batch
    assert slots.data_ptr() % 16 == 0
    fresh = torch.tensor([False] * len(query_lens))
    for positions in (None, [5, 9]):
        rows = prefill_rows(query_lens, first, slots, fresh, torch.device("cpu"), positions=positions)
        assert rows.slots.tolist() == [10 + first, 11 + first]
        assert rows.slots.data_ptr() % 16 == 0
    # An aligned slice is used as it is, a misaligned one copied.
    slots = torch.arange(10, 20)
    assert qwen35.aligned_rows(slots[2:]).data_ptr() == slots[2:].data_ptr()
    assert qwen35.aligned_rows(slots[1:]).data_ptr() != slots[1:].data_ptr()
    assert qwen35.aligned_rows(slots[1:]).tolist() == slots[1:].tolist()


@pytest.mark.parametrize(
    "setting,tokens",
    [(None, qwen35.GDN_CHUNK_DEFAULT_TOKENS), ("", qwen35.GDN_CHUNK_DEFAULT_TOKENS), ("off", None), ("OFF", None),
     ("none", None), ("0", 0), (" 256 ", 256)],
)
def test_the_chunked_rule_starts_at_1024_prompt_tokens_unless_set(monkeypatch, setting, tokens):
    """FLA's kernels from 1,024 prompt tokens on by default (runs s16c, s16d);
    NANO_GDN_CHUNK=off keeps every step token by token, a number moves it."""
    assert qwen35.GDN_CHUNK_DEFAULT_TOKENS == 1024
    if setting is None:
        monkeypatch.delenv(qwen35.GDN_CHUNK_ENV, raising=False)
    else:
        monkeypatch.setenv(qwen35.GDN_CHUNK_ENV, setting)
    assert qwen35.gdn_chunk_min_tokens() == tokens


def _warm_up_batches(prefill_tiers=(), rule_tiers=(), chunk_build=None, chunk_min=None, max_seqs=64, max_tokens=2048):
    model = SimpleNamespace(
        gdn_prefill_tiers=prefill_tiers, gdn_rule_tiers=rule_tiers, gdn_chunk_build=chunk_build,
        gdn_chunk_min_tokens=chunk_min,
    )
    return NanoQwen35ForCausalLM.warm_up_batches(model, max_seqs, max_tokens)


def test_warm_up_batches_reach_every_prefill_build_and_the_chunked_rule():
    """A step of as many prompts as each tier starts from, after no decode
    row and after one; with the chunked rule a step of its threshold's
    prompt tokens, as one prompt and as two."""
    prefill_tiers = ((1, (4, 1)), (2, (8, 1)), (8, (16, 1)))
    rule_tiers = ((1, (16, 2, 1, 16)), (2, (32, 4, 1, 16)), (4, None))
    batches = _warm_up_batches(prefill_tiers, rule_tiers)
    assert batches == [
        [2], [2, 2], [2] * 4, [2] * 8,
        [1, 2], [1, 2, 2], [1] + [2] * 4, [1] + [2] * 8,
    ]
    with_fla = _warm_up_batches(prefill_tiers, rule_tiers, chunk_build="fla", chunk_min=1024)
    assert with_fla == batches + [[1024], [512, 512], [1, 1024], [1, 512, 512]]
    # Prompts of two tokens at least, as a prompt step's are.
    assert _warm_up_batches(chunk_build="fla", chunk_min=0)[2:] == [[4], [2, 2], [1, 4], [1, 2, 2]]
    assert _warm_up_batches(chunk_build="fla", chunk_min=1001)[2:] == [[1001], [501, 500], [1, 1001], [1, 501, 500]]


def test_warm_up_batches_fit_the_steps_limits():
    prefill_tiers = ((1, (4, 1)), (2, (8, 1)), (8, (16, 1)))
    # No more sequences than a step takes, no more tokens than its budget.
    assert _warm_up_batches(prefill_tiers, max_seqs=4) == [[2], [2, 2], [1, 2], [1, 2, 2]]
    assert _warm_up_batches(prefill_tiers, chunk_build="fla", chunk_min=2048, max_tokens=2048) == [
        [2], [2, 2], [2] * 8, [1, 2], [1, 2, 2], [1] + [2] * 8, [2048], [1024, 1024],
    ]
    # Without a checked chunked build or a threshold the rule stays token by token.
    assert _warm_up_batches(chunk_build=None, chunk_min=64) == [[2], [1, 2]]
    assert _warm_up_batches(chunk_build="fla", chunk_min=None) == [[2], [1, 2]]


@pytest.mark.parametrize("fused_decode", [False, True])
def test_prefill_rows_reach_the_kernels_through_their_interface(tmp_path, monkeypatch, fused_decode):
    """On CUDA qwen35.py hands a layer's prefill rows to
    kernels/gdn_prefill.py's gdn_prefill. Here a stand-in with that signature
    (the reference operations) takes them on the CPU, for batches whose
    sequences differ in length, continue earlier batches and sit beside a
    decode row (which the decode kernel's stand-in takes or the reference
    step): each sequence gets the static path's logits."""
    model = _toy(tmp_path)
    calls = []
    reference_group = qwen35.gdn_prefill_group

    def prefill_stand_in(
        proj, conv_states, recurrent_states, token_seqs, starts, lens, slots, keep, conv_weight, a_log, dt_bias,
        norm_weight, eps, out=None, block_v=None, num_warps=None, buffers=None, checked=False,
    ):
        assert (block_v, num_warps) == (16, 2)  # the build the model was told had passed its check
        assert token_seqs.shape[0] == proj.shape[0] == int(lens.sum()) == out.shape[0]
        calls.append(lens.tolist())
        monkeypatch.setattr(qwen35, "gdn_prefill_group", reference_group)
        out[:] = gdn_prefill_reference(
            model.config, proj, conv_states, recurrent_states, token_seqs, starts, lens, slots, keep, conv_weight,
            a_log, dt_bias, norm_weight, eps,
        )
        monkeypatch.setattr(qwen35, "gdn_prefill_group", None)  # the model itself does not reach for it
        return out

    def decode_stand_in(proj, conv_states, recurrent_states, slots, positions, *weights, num_warps=None):
        return gdn_decode_reference(model.config, proj, conv_states, recurrent_states, slots, positions, *weights)

    model.gdn_prefill_build = (16, 2)
    monkeypatch.setattr(qwen35, "gdn_prefill", prefill_stand_in)
    monkeypatch.setattr(qwen35, "gdn_prefill_group", None)
    if fused_decode:
        model.gdn_warps = 4
        monkeypatch.setattr(qwen35, "gdn_decode", decode_stand_in)
    _, prompts, logits = grouped_prefill(model, model.config.vocab_size)
    monkeypatch.undo()
    layers = len(model.config.linear_layers)
    # The second batch's first row is a decode row: not the prefill kernels'.
    assert calls == [[30, 20, 10, 10, 10]] * layers + [[60, 66, 5, 64, 3, 3, 2, 1]] * layers
    for slot, ids in prompts.items():
        expected = model.forward(torch.tensor([ids]), model.new_cache(1, 96))[0]
        torch.testing.assert_close(logits[slot], expected, atol=2e-4, rtol=2e-4)
    # "torch" keeps the kernels out even with a checked build.
    model.gdn_prefill_backend, model.gdn_warps = "torch", None
    monkeypatch.setattr(qwen35, "gdn_prefill", None)
    _, _, reference = grouped_prefill(model, model.config.vocab_size)
    for slot in prompts:
        torch.testing.assert_close(logits[slot], reference[slot], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_builds_are_checked_against_the_reference(monkeypatch, dtype):
    """verified_gdn_prefill_build takes the first build that reproduces the
    reference and none when none does. The stand-in here is the reference
    itself, except with the builds named in ``broken``."""
    config = gdn_config(2, 2, 8, 8)
    broken, launches = {}, []

    def stand_in(proj, conv_states, recurrent_states, token_seqs, starts, lens, slots, *rest, block_v=None, num_warps=None):
        launches.append((block_v, num_warps))
        out = gdn_prefill_reference(config, proj, conv_states, recurrent_states, token_seqs, starts, lens, slots, *rest)
        fault = broken.get((block_v, num_warps))
        if fault == "raises":
            raise RuntimeError("no such build")
        if fault == "output":
            out = out * 1.5
        if fault == "state":
            recurrent_states[slots[0], 0, 0] += 0.5  # one row of one head's state
        if fault == "conv":
            conv_states[slots[0], 0, 0] += 0.01
        return out

    monkeypatch.setattr(qwen35, "gdn_prefill", stand_in)
    monkeypatch.setattr(qwen35, "_VERIFIED_GDN_PREFILL", {})
    cpu = torch.device("cpu")
    first, second = GDN_PREFILL_BUILDS[:2]
    assert qwen35.verified_gdn_prefill_build(config, dtype, cpu) == first
    count = len(launches)
    assert qwen35.verified_gdn_prefill_build(config, dtype, cpu) == first and len(launches) == count  # remembered
    for fault in ("output", "state", "conv", "raises"):
        broken.clear()
        broken[first] = fault
        monkeypatch.setattr(qwen35, "_VERIFIED_GDN_PREFILL", {})
        assert qwen35.verified_gdn_prefill_build(config, dtype, cpu) == second, fault
        assert qwen35.verified_gdn_prefill_build(config, dtype, cpu, candidates=(first,)) is None, fault
    broken.update(dict.fromkeys(GDN_PREFILL_BUILDS, "state"))
    monkeypatch.setattr(qwen35, "_VERIFIED_GDN_PREFILL", {})
    assert qwen35.verified_gdn_prefill_build(config, dtype, cpu) is None


def test_prefill_kernels_check_their_arguments_before_launching():
    config = gdn_config(2, 2, 8, 8)
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 3, torch.float32)
    rows = prefill_rows([3, 2], 0, torch.arange(2), torch.tensor([True, False]), torch.device("cpu"))
    index = (rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep)
    proj = gdn_decode_proj(config, 5, torch.float32)
    args = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    with pytest.raises(ValueError, match="proj must hold"):
        gdn_prefill(proj[:, :-1], conv, state, *index, *args)
    with pytest.raises(ValueError, match="fp32"):
        gdn_prefill(proj, conv, state.double(), *index, *args)
    with pytest.raises(ValueError, match="int64"):
        gdn_prefill(proj, conv, state, rows.token_seqs.int(), *index[1:], *args)
    with pytest.raises(ValueError, match="per sequence"):
        gdn_prefill(proj, conv, state, rows.token_seqs[:4], *index[1:], *args)
    with pytest.raises(ValueError, match="conv_states"):
        gdn_prefill(proj, conv[:, :, :2], state, *index, *args)
    with pytest.raises(ValueError, match="out must be"):
        gdn_prefill(proj, conv, state, *index, *args, out=torch.empty(5, 3))
    with pytest.raises(ValueError, match="channels do not match"):
        gdn_prefill(proj, conv, state[:, :3], *index, *args)
    none = (rows.token_seqs[:0], *index[1:])
    assert gdn_prefill(proj[:0], conv, state, *none, *args).shape == (0, config.value_dim)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scaled_rms_norm_reference_is_the_models_norm(dtype):
    """kernels/scaled_rmsnorm.py's reference (what its kernels are tested
    against, and what they fall back to) is qwen35.py's zero-centered norm,
    for rows and for the heads of rows; the fused form adds first."""
    torch.manual_seed(0)
    scale = 1 + 0.3 * torch.randn(16)
    for shape in ((5, 16), (3, 4, 16)):
        x = torch.randn(*shape).to(dtype)
        expected = qwen35.zero_centered_rms_norm(x, scale, 1e-6)
        assert torch.equal(scaled_rms_norm_reference(x, scale, 1e-6), expected)
        assert torch.equal(scaled_rms_norm(x, scale, 1e-6, use_triton=True), expected)  # no CUDA: the reference
    x, residual = torch.randn(5, 16).to(dtype), torch.randn(5, 16).to(dtype)
    for normed, total in (
        add_scaled_rms_norm_reference(x, residual, scale, 1e-6),
        add_scaled_rms_norm(x, residual, scale, 1e-6, use_triton=True),
    ):
        assert torch.equal(total, residual + x)
        assert torch.equal(normed, qwen35.zero_centered_rms_norm(residual + x, scale, 1e-6))


def test_the_paged_path_norms_through_the_kernels_interface(tmp_path, monkeypatch):
    """With ``norm_backend`` "triton" the paged path asks
    kernels/scaled_rmsnorm.py for kernels: one norm of the embeddings, one
    fused add and norm after every sublayer (the last one is the final norm),
    and the attention layer's query and key norms, on views of its projection.
    With "torch" it asks for none. The logits are the static path's either
    way (no CUDA here: the calls fall back to the reference)."""
    model = _toy(tmp_path)
    assert model.norm_backend == "triton"
    assert _load(tmp_path / "toy", use_triton=False).norm_backend == "torch"
    calls = []

    def norm(x, scale, eps, use_triton=False):
        calls.append(("norm", tuple(x.shape), use_triton, x.stride(-1)))
        return scaled_rms_norm(x, scale, eps, use_triton=use_triton)

    def add_norm(x, residual, scale, eps, use_triton=False):
        calls.append(("add", tuple(x.shape), use_triton, 1))
        return add_scaled_rms_norm(x, residual, scale, eps, use_triton=use_triton)

    monkeypatch.setattr(qwen35, "scaled_rms_norm", norm)
    monkeypatch.setattr(qwen35, "add_scaled_rms_norm", add_norm)
    ids = _ids(12)
    expected = model.forward(torch.tensor([ids]), model.new_cache(1, 16))[0]
    config = model.config
    for backend in ("triton", "torch"):
        model.norm_backend = backend
        calls.clear()
        logits = Paged(model).step([(0, ids)])
        torch.testing.assert_close(logits, expected, atol=2e-4, rtol=2e-4)
        asked = backend == "triton"
        assert [call[0] for call in calls] == ["norm"] + ["add", "add"] * 3 + ["norm", "norm", "add", "add"]
        assert all(call[2] == asked and call[3] == 1 for call in calls)
        heads = [call[1] for call in calls if call[0] == "norm"][1:]
        assert heads == [
            (12, config.num_attention_heads, config.head_dim), (12, config.num_key_value_heads, config.head_dim)
        ]


def test_decode_kernel_checks_its_arguments_before_launching():
    config = gdn_config(2, 2, 8, 8)
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 3, torch.float32)
    slots, positions = torch.arange(2), torch.ones(2, dtype=torch.long)
    proj = gdn_decode_proj(config, 2, torch.float32)
    args = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    with pytest.raises(ValueError, match="proj must hold"):
        gdn_decode(proj[:, :-1], conv, state, slots, positions, *args)
    with pytest.raises(ValueError, match="fp32"):
        gdn_decode(proj, conv, state.double(), slots, positions, *args)
    with pytest.raises(ValueError, match="int64"):
        gdn_decode(proj, conv, state, slots.int(), positions, *args)
    with pytest.raises(ValueError, match="conv_states"):
        gdn_decode(proj, conv[:, :, :2], state, slots, positions, *args)
    with pytest.raises(ValueError, match="out must be"):
        gdn_decode(proj, conv, state, slots, positions, *args, out=torch.empty(2, 3))
    with pytest.raises(ValueError, match="channels do not match"):
        gdn_decode(proj, conv, state[:, :3], slots, positions, *args)
    empty = gdn_decode(proj[:0], conv, state, slots[:0], positions[:0], *args)
    assert empty.shape == (0, config.value_dim)


def test_forward_batch_returns_logits_for_the_last_token_of_each_sequence(tmp_path):
    model = _toy(tmp_path)
    a, b = _ids(7, seed=1), _ids(11, seed=2)
    paged = Paged(model)
    everything = paged.step([(0, a), (1, b)])
    last = Paged(model).step([(0, a), (1, b)], all_logits=False)
    torch.testing.assert_close(last, everything[[6, 17]])


def test_batches_without_state_slots_use_row_order(tmp_path):
    model = _toy(tmp_path)
    ids = _ids(10)
    cache = model.new_paged_cache(8, BLOCK_SIZE, num_state_slots=2)
    logits = model.forward_paged(
        input_ids=torch.tensor(ids), positions=torch.arange(10), cache=cache,
        slot_mapping=torch.arange(10), block_tables=torch.tensor([[0, 1, 2]]),
        context_lens=torch.tensor([10]), query_lens=[10], is_prefill=True,
    )
    expected = model.forward(torch.tensor([ids]), model.new_cache(1, 16))[0]
    torch.testing.assert_close(logits, expected, atol=2e-4, rtol=2e-4)
    assert cache.recurrent_states[0][0].abs().sum() > 0 and cache.recurrent_states[0][1].abs().sum() == 0


def test_hybrid_cache_holds_kv_for_attention_layers_and_states_for_the_rest(tmp_path):
    model = _toy(tmp_path)
    cache = model.new_paged_cache(6, BLOCK_SIZE, num_state_slots=3)
    assert isinstance(cache, HybridPagedCache)
    assert len(cache.keys) == 1 and cache.keys[0].shape == (7, BLOCK_SIZE, 2, 16)
    assert len(cache.recurrent_states) == 3 and cache.recurrent_states[0].shape == (4, 4, 8, 8)
    assert cache.recurrent_states[0].dtype == torch.float32
    assert cache.conv_states[0].shape == (4, 64, 3)
    assert cache.null_state_slot == 3
    assert model.state_bytes_per_slot == 3 * (4 * 8 * 8 * 4 + 64 * 3 * 4)


# --- against transformers -------------------------------------------------

HF_CASES = [
    {},
    {"num_hidden_layers": 6, "layer_types": ["linear_attention", "full_attention"] * 3},
    {"linear_num_key_heads": 4, "linear_num_value_heads": 4, "num_key_value_heads": 4},
    {"linear_conv_kernel_dim": 3, "head_dim": 24, "num_key_value_heads": 1},
]


def _hf(tmp_path, overrides):
    reference = build_tiny_qwen35(**overrides)
    reference.save_pretrained(tmp_path / "hf")
    return reference, _load(tmp_path / "hf")


@needs_hf
@pytest.mark.parametrize("overrides", HF_CASES)
def test_static_forward_matches_transformers(tmp_path, overrides):
    reference, model = _hf(tmp_path, overrides)
    ids = torch.tensor([_ids(150), _ids(150, seed=8)])
    with torch.no_grad():
        expected = reference(input_ids=ids).logits
    torch.testing.assert_close(model.forward(ids, model.new_cache(2, 160)), expected, atol=5e-4, rtol=5e-4)


@needs_hf
@pytest.mark.parametrize("overrides", HF_CASES[:2])
def test_static_decode_matches_transformers_with_its_cache(tmp_path, overrides):
    reference, model = _hf(tmp_path, overrides)
    ids = torch.tensor([_ids(40)])
    with torch.no_grad():
        out = reference(input_ids=ids[:, :30], use_cache=True)
        expected, past = [out.logits], out.past_key_values
        for t in range(30, 40):
            out = reference(input_ids=ids[:, t : t + 1], past_key_values=past, use_cache=True)
            expected.append(out.logits)
            past = out.past_key_values
    cache = model.new_cache(1, 48)
    got = [model.forward(ids[:, :30], cache)]
    got += [model.forward(ids[:, t : t + 1], cache, start_pos=t) for t in range(30, 40)]
    torch.testing.assert_close(torch.cat(got, dim=1), torch.cat(expected, dim=1), atol=5e-4, rtol=5e-4)


@needs_hf
@pytest.mark.parametrize("overrides", HF_CASES)
def test_paged_forward_matches_transformers(tmp_path, overrides):
    reference, model = _hf(tmp_path, overrides)
    ids = _ids(100)
    with torch.no_grad():
        expected = reference(input_ids=torch.tensor([ids])).logits[0]
    paged = Paged(model)
    parts = [paged.step([(0, ids[:70])])] + [paged.step([(0, [token])]) for token in ids[70:]]
    torch.testing.assert_close(torch.cat(parts, dim=0), expected, atol=5e-4, rtol=5e-4)


@needs_hf
def test_greedy_generation_matches_transformers(tmp_path):
    reference, model = _hf(tmp_path, {})
    prompt = _ids(12)
    with torch.no_grad():
        expected = reference.generate(
            torch.tensor([prompt]), max_new_tokens=48, do_sample=False, use_cache=True
        )[0, len(prompt):].tolist()
    paged = Paged(model)
    token = int(paged.step([(0, prompt)], all_logits=False)[0].argmax())
    got = [token]
    while len(got) < len(expected):
        token = int(paged.step([(0, [token])], all_logits=False)[0].argmax())
        got.append(token)
    assert got == expected
