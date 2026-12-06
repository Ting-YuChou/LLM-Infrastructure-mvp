"""Speculative decoding on Qwen3.5 (Q4): a DFlash drafter next to the hybrid
target, verify rows that leave the Gated DeltaNet states as they are, and the
commit that advances them by the accepted tokens.

The invariant every test here comes back to: a cycle's tokens are the ones
plain decode steps would produce, so a verify row's logits are the logits of
the decode steps over the same tokens, and the states after a commit of n
tokens are the states after those n decode steps.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_qwen35 import PagedDriver, write_toy_checkpoint  # noqa: E402

from serving.nano_vllm.dflash import DFlashConfig, DFlashDrafter  # noqa: E402
from serving.nano_vllm.metadata import build_batch  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402

VOCAB = 40
TAP_LAYERS = (0, 2)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35spec") / "toy"
    write_toy_checkpoint(path)
    return NanoQwen35ForCausalLM.from_pretrained(path, device="cpu", use_triton=False)


def _prompts(count, length=7):
    generator = torch.Generator().manual_seed(5)
    return [torch.randint(0, VOCAB, (length + 2 * i,), generator=generator).tolist() for i in range(count)]


def _clone_cache(cache):
    """A deep copy of a hybrid paged cache's KV and states."""
    import copy

    twin = copy.copy(cache)
    twin.keys = [k.clone() for k in cache.keys]
    twin.values = [v.clone() for v in cache.values]
    twin._recurrent = cache._recurrent.clone()
    twin._conv = cache._conv.clone()
    twin.recurrent_states = list(twin._recurrent.unbind(0))
    twin.conv_states = list(twin._conv.unbind(0))
    return twin


def _verify_batch(model, driver, slots, blocks):
    """A speculative step's verify rows: sequence ``slots[i]`` continues
    with the tokens ``blocks[i]`` (all one length), after what ``driver`` has
    computed for it. Returns (input_ids, positions, metadata)."""
    input_ids, positions, kv_slots, tables, contexts, queries = [], [], [], [], [], []
    block = len(blocks[0])
    size = driver.block_size
    for slot, tokens in zip(slots, blocks):
        table = list(driver.tables[slot])
        start = driver.lengths[slot]
        end = start + block
        while len(table) * size < end:
            table.append(driver.free.pop())
        driver.tables[slot] = table
        input_ids += tokens
        positions += range(start, end)
        kv_slots += [table[p // size] * size + p % size for p in range(start, end)]
        tables.append(table)
        contexts.append(end)
        queries.append(block)
    return build_batch(
        input_ids=input_ids, positions=positions, slots=kv_slots, block_tables=tables, context_lens=contexts,
        query_lens=queries, is_prefill=True, null_block=driver.cache.null_block,
        num_slots=driver.cache.total_slots, device=model.device, block_rows=len(slots),
        state_slots=list(slots),
    )


def test_verify_rows_are_decode_steps_and_leave_the_states(model):
    prompts = _prompts(3)
    driver = PagedDriver(model, num_blocks=64, num_state_slots=4, block_size=4)
    driver.step([(slot, prompt) for slot, prompt in enumerate(prompts)])
    block = 5
    generator = torch.Generator().manual_seed(9)
    blocks = [torch.randint(0, VOCAB, (block,), generator=generator).tolist() for _ in prompts]

    # One verify step on a copy of the cache, then plain decode steps.
    stepped = _clone_cache(driver.cache)
    lengths = dict(driver.lengths)
    input_ids, positions, metadata = _verify_batch(model, driver, [0, 1, 2], blocks)
    before = (driver.cache._recurrent.clone(), driver.cache._conv.clone())
    verify = model.forward_batch(input_ids, positions, driver.cache, metadata)
    assert torch.equal(driver.cache._recurrent, before[0]) and torch.equal(driver.cache._conv, before[1])

    driver.cache, verified = stepped, driver.cache
    driver.lengths = lengths
    decode = []
    states = []  # the states after each decode step
    for t in range(block):
        decode.append(driver.step([(slot, [blocks[slot][t]]) for slot in range(3)]))
        states.append((driver.cache._recurrent.clone(), driver.cache._conv.clone()))
    decode = torch.stack(decode, dim=1).reshape(-1, VOCAB)  # [seq * block + t]
    torch.testing.assert_close(verify, decode, rtol=1e-5, atol=1e-5)

    # The commit of n tokens leaves the states n decode steps leave.
    counts = torch.tensor([1, 3, 5])
    model.commit_verify(verified, torch.tensor([0, 1, 2]), counts)
    for slot, count in enumerate(counts.tolist()):
        recurrent, conv = states[count - 1]
        torch.testing.assert_close(verified._recurrent[:, slot], recurrent[:, slot], rtol=1e-5, atol=1e-6)
        # The convolution inputs come from in_proj over the verify rows: another GEMM shape, other rounding.
        torch.testing.assert_close(verified._conv[:, slot], conv[:, slot], rtol=1e-5, atol=1e-5)
    # A slot that was not verified is untouched.
    torch.testing.assert_close(verified._recurrent[:, 3], before[0][:, 3], rtol=0, atol=0)


def test_verify_rows_beside_prefill_rows(model):
    """A mixed speculative step: verify rows first, then prompt chunks (one
    of them continuing a prompt, one starting); every row's logits and the
    prompts' states are those of the two kinds of step run apart."""
    prompts = _prompts(4)
    driver = PagedDriver(model, num_blocks=96, num_state_slots=5, block_size=4)
    driver.step([(0, prompts[0]), (1, prompts[1]), (2, prompts[2][:4])])
    blocks = [[3, 9, 1], [7, 7, 2]]
    rest, fresh = prompts[2][4:], prompts[3]

    alone = _clone_cache(driver.cache)
    lengths, tables, free = dict(driver.lengths), {k: list(v) for k, v in driver.tables.items()}, list(driver.free)

    # Together: build the batch by hand (verify rows, then the two chunks).
    input_ids, positions, metadata = _verify_batch(model, driver, [0, 1], blocks)
    verify_ids, verify_pos = input_ids.tolist(), positions.tolist()
    kv = metadata.slot_mapping.tolist()
    rows_tables = [driver.tables[0], driver.tables[1]]
    contexts = metadata.context_lens.tolist()
    for slot, tokens in ((2, rest), (3, fresh)):
        table = driver.tables.setdefault(slot, [])
        start = driver.lengths.get(slot, 0)
        end = start + len(tokens)
        while len(table) * 4 < end:
            table.append(driver.free.pop())
        verify_ids += tokens
        verify_pos += range(start, end)
        kv += [table[p // 4] * 4 + p % 4 for p in range(start, end)]
        rows_tables.append(list(table))
        contexts.append(end)
    ids_t, pos_t, mixed = build_batch(
        input_ids=verify_ids, positions=verify_pos, slots=kv, block_tables=rows_tables, context_lens=contexts,
        query_lens=[3, 3, len(rest), len(fresh)], is_prefill=True, null_block=driver.cache.null_block,
        num_slots=driver.cache.total_slots, device=model.device, block_rows=2, state_slots=[0, 1, 2, 3],
    )
    together = model.forward_batch(ids_t, pos_t, driver.cache, mixed)
    together_states = (driver.cache._recurrent.clone(), driver.cache._conv.clone())

    # Apart: the verify rows, then the prompt chunks.
    driver.cache, driver.lengths, driver.tables, driver.free = alone, lengths, tables, free
    input_ids, positions, metadata = _verify_batch(model, driver, [0, 1], blocks)
    verify = model.forward_batch(input_ids, positions, driver.cache, metadata)
    prompt_logits = driver.step([(2, rest), (3, fresh)], all_logits=False)
    torch.testing.assert_close(together[:6], verify, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(together[6:], prompt_logits, rtol=1e-5, atol=1e-5)
    for slot in (2, 3):
        torch.testing.assert_close(together_states[0][:, slot], driver.cache._recurrent[:, slot], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(together_states[1][:, slot], driver.cache._conv[:, slot], rtol=1e-5, atol=1e-5)


def test_taps_are_the_residual_stream_after_the_tapped_layers(model):
    prompt = _prompts(1)[0]
    driver = PagedDriver(model, num_blocks=16, num_state_slots=2, block_size=4)
    captured = {}
    original = model._add_norm

    def spy(delta, residual, scale):
        x_norm, total = original(delta, residual, scale)
        captured.setdefault("sums", []).append(total)
        return x_norm, total

    ids, positions, metadata = build_batch(
        input_ids=prompt, positions=list(range(len(prompt))), slots=list(range(len(prompt))),
        block_tables=[[0, 1]], context_lens=[len(prompt)], query_lens=[len(prompt)], is_prefill=True,
        null_block=driver.cache.null_block, num_slots=driver.cache.total_slots, device=model.device,
        state_slots=[0],
    )
    model._add_norm = spy
    try:
        logits, taps = model.forward_batch_taps(ids, positions, driver.cache, metadata, TAP_LAYERS)
    finally:
        model._add_norm = original
    # Two sums a layer (after the mixer, after the MLP): the second is the stream after it.
    after = captured["sums"][1::2]
    torch.testing.assert_close(taps, torch.cat([after[layer] for layer in TAP_LAYERS], dim=-1))
    assert logits.shape == (1, VOCAB)
    with pytest.raises(ValueError, match="before the last"):
        model.check_tap_layers((len(model.layers) - 1,))


QWEN35_DRAFTER_CONFIG = {
    # z-lab/Qwen3.5-9B-DFlash's config.json (revision 5fc3b3d4), as published.
    "architectures": ["DFlashDraftModel"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "auto_map": {"AutoModel": "dflash.DFlashDraftModel"},
    "bos_token_id": None,
    "dflash_config": {"block_size": 16, "mask_token_id": 248077, "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29]},
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 12288,
    "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
    "max_position_embeddings": 262144,
    "max_window_layers": 6,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 6,
    "num_key_value_heads": 8,
    "num_target_layers": 32,
    "pad_token_id": None,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "sliding_window": 4096,
    "tie_word_embeddings": False,
    "transformers_version": "5.7.0",
    "use_cache": True,
    "use_sliding_window": True,
    "vocab_size": 248320,
}


def test_config_parses_the_qwen35_drafter(tmp_path):
    import json

    (tmp_path / "config.json").write_text(json.dumps(QWEN35_DRAFTER_CONFIG), encoding="utf-8")
    config = DFlashConfig.from_pretrained(tmp_path)
    assert config.block_size == 16 and config.num_draft_tokens == 15
    assert config.mask_token_id == 248077
    assert config.target_layer_ids == (1, 5, 9, 13, 17, 21, 25, 29)
    assert config.rope_theta == 1e7
    assert config.sliding_window == 4096 and config.sliding_layers == (0, 1, 2, 3, 4)
    # As in the reference (z-lab dflash/model.py): a sliding layer is causal, the full one is not.
    assert config.causal_layers == (0, 1, 2, 3, 4)
    assert (config.num_attention_heads, config.num_key_value_heads, config.head_dim) == (32, 8, 128)
    (tmp_path / "config.json").write_text(json.dumps({**QWEN35_DRAFTER_CONFIG, "is_causal": False}), encoding="utf-8")
    assert DFlashConfig.from_pretrained(tmp_path).causal_layers == ()


def _tiny_drafter_config():
    from test_nano_vllm_dflash import TINY_CONFIG

    return {
        **QWEN35_DRAFTER_CONFIG,
        **{key: TINY_CONFIG[key] for key in (
            "head_dim", "hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers",
            "num_key_value_heads",
        )},
        "dflash_config": {"block_size": 5, "mask_token_id": 3, "target_layer_ids": list(TAP_LAYERS)},
        "layer_types": ["sliding_attention", "full_attention"],
        "num_target_layers": 4,
        "vocab_size": VOCAB,
    }


def test_drafter_reads_a_qwen35_target(model, tmp_path):
    """The drafter shares the Qwen3.5 target's embedding and lm_head, and
    its draft is the dense reference forward of the Llama tests."""
    from test_nano_vllm_dflash import _drafter_state, _save_checkpoint

    config = _tiny_drafter_config()
    state = _drafter_state(config, seed=1)
    path = _save_checkpoint(tmp_path / "drafter", config, state)
    drafter = DFlashDrafter.from_pretrained(path, model)
    assert drafter.embed_tokens is model.embed_tokens
    assert drafter.config.sliding_window == 4096
    assert drafter.layer_masks == ((False, 0), (False, 0))
    logits, expected = _draft_and_reference(model, drafter, config, state, layer_masks=None)
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)


def test_drafter_attends_as_its_checkpoint_was_trained(model, tmp_path):
    """layer_attention: the sliding layer is causal and sees 4 positions back,
    the full layer the whole context and block (the reference's masks); the
    contexts here are longer than the window, so the drafts differ from the
    drafter that attends to everything."""
    from test_nano_vllm_dflash import _drafter_state, _save_checkpoint

    config = {**_tiny_drafter_config(), "sliding_window": 4}
    state = _drafter_state(config, seed=1)
    path = _save_checkpoint(tmp_path / "drafter", config, state)
    drafter = DFlashDrafter.from_pretrained(path, model, layer_attention=True)
    assert drafter.layer_masks == ((True, 4), (False, 0))
    logits, expected = _draft_and_reference(model, drafter, config, state, layer_masks=drafter.layer_masks)
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)
    unmasked, _ = _draft_and_reference(model, DFlashDrafter.from_pretrained(path, model), config, state, None)
    assert not torch.allclose(logits, unmasked, rtol=1e-3, atol=1e-3)


def _draft_and_reference(model, drafter, config, state, layer_masks):
    """The drafter's logits for two sequences with 6 and 9 context tokens
    and a block of 5, and the dense reference's with ``layer_masks``."""
    from test_nano_vllm_dflash import _dense

    hidden = model.config.hidden_size
    lens = [6, 9]
    taps = [torch.randn(n, len(TAP_LAYERS) * hidden, generator=torch.Generator().manual_seed(n)) for n in lens]
    cache = drafter.new_paged_cache(num_blocks=16, block_size=4)
    tables = [[0, 1, 2, 3], [4, 5, 6, 7]]
    for table, tap, n in zip(tables, taps, lens):
        drafter.write_context(tap, torch.arange(n), cache, torch.tensor([table[p // 4] * 4 + p % 4 for p in range(n)]))
    anchors = torch.tensor([7, 11])
    block = 5
    positions = torch.tensor([n + t for n in lens for t in range(block)])
    slots = torch.tensor([tables[b][(n + t) // 4] * 4 + (n + t) % 4 for b, n in enumerate(lens) for t in range(block)])
    logits = drafter.draft(
        anchors, positions, cache, torch.tensor(tables, dtype=torch.int32), torch.tensor(lens, dtype=torch.int32),
        slots,
    )

    class _Target:  # what _dense reads of a target
        def __init__(self, inner):
            self.weights = {"model.embed_tokens.weight": inner.embed_tokens}
            self.lm_head_weight = inner.lm_head_weight

    # The reference reads the RoPE base as rope_theta; this config has it in rope_parameters.
    dense_config = {**config, "rope_theta": config["rope_parameters"]["rope_theta"]}
    expected = _dense(
        state, _Target(model), taps, anchors.tolist(), lens, block - 1, config=dense_config, layer_masks=layer_masks,
    )
    return logits, expected.reshape(-1, VOCAB)


def test_verify_splits_by_the_steps_sequences(model, monkeypatch):
    """gdn_verify_splits (the CUDA-graph cycles' table) and
    gdn_verify_splits_eager: the tables, or NANO_GDN_VERIFY_SPLITS for both
    and NANO_GDN_VERIFY_SPLITS_EAGER for the eager one ("off", or
    rows:[c|p]columns[:warps][@min_block] entries, by rows and then the
    longest min_block); gdn_verify_split gives the kernels' arguments from
    the first entry of the step's table that holds its sequences and block
    length, whole heads past every entry."""
    from serving.nano_vllm import qwen35

    split = qwen35.VerifySplit
    for default in (qwen35.GDN_VERIFY_SPLITS, qwen35.GDN_VERIFY_SPLITS_EAGER):
        assert list(default) == sorted(default, key=lambda entry: (entry.rows, -entry.min_block))
    monkeypatch.delenv(qwen35.GDN_VERIFY_SPLITS_ENV, raising=False)
    monkeypatch.delenv(qwen35.GDN_VERIFY_SPLITS_EAGER_ENV, raising=False)
    assert qwen35.gdn_verify_splits() == qwen35.GDN_VERIFY_SPLITS
    assert qwen35.gdn_verify_splits_eager() == qwen35.GDN_VERIFY_SPLITS_EAGER
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "off")
    assert qwen35.gdn_verify_splits() == () == qwen35.gdn_verify_splits_eager()
    # The eager table: its own setting, else the one for both.
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "64:p32")
    assert qwen35.gdn_verify_splits() == (split(64, 32, prep=True),) == qwen35.gdn_verify_splits_eager()
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_EAGER_ENV, "64:c32@10,4:32")
    assert qwen35.gdn_verify_splits() == (split(64, 32, prep=True),)
    assert qwen35.gdn_verify_splits_eager() == (split(4, 32), split(64, 32, True, 0, 10))
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_EAGER_ENV, "off")
    assert qwen35.gdn_verify_splits_eager() == ()
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_EAGER_ENV, "4:p24")
    with pytest.raises(ValueError, match=qwen35.GDN_VERIFY_SPLITS_EAGER_ENV):
        qwen35.gdn_verify_splits_eager()
    monkeypatch.delenv(qwen35.GDN_VERIFY_SPLITS_EAGER_ENV)
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "64:32,4:16")
    assert qwen35.gdn_verify_splits() == (split(4, 16), split(64, 32))
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "64:c128:8, 2:c32")
    assert qwen35.gdn_verify_splits() == (split(2, 32, True), split(64, 128, True, 8))
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "4:32,64:c32:8@10,4:c32@6")
    assert qwen35.gdn_verify_splits() == (split(4, 32, True, 0, 6), split(4, 32), split(64, 32, True, 8, 10))
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "64:p32:2,16:p64@3")
    assert qwen35.gdn_verify_splits() == (split(16, 64, False, 0, 3, True), split(64, 32, False, 2, 0, True))
    for bad in ("4:24", "4:c32:6", "4", "4:x32", "4:32:4:4", "4:c32@x", "4:c32@-1", "4:p24", "4:pc32"):
        monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, bad)
        with pytest.raises(ValueError, match=qwen35.GDN_VERIFY_SPLITS_ENV):
            qwen35.gdn_verify_splits()
    saved = model.gdn_verify_splits, model.gdn_verify_splits_eager, model.gdn_verify_warps
    try:
        model.gdn_verify_warps = 4
        model.gdn_verify_splits = (
            split(4, 16, True, 0, 6), split(4, 16), split(64, 32, True, 8, 10), split(64, 32, False, 2, 0, True)
        )
        model.gdn_verify_splits_eager = (split(4, 16),)
        chunk16 = {"num_warps": 4, "split": 16, "chunk": True, "prep": False}
        split16 = {"num_warps": 4, "split": 16, "chunk": False, "prep": False}
        chunk32 = {"num_warps": 8, "split": 32, "chunk": True, "prep": False}
        prep32 = {"num_warps": 2, "split": 32, "chunk": False, "prep": True}
        whole = {"num_warps": 4, "split": 0, "chunk": False, "prep": False}
        cases = {
            (1, 16): chunk16, (4, 6): chunk16, (4, 5): split16, (1, 2): split16, (5, 16): chunk32, (64, 10): chunk32,
            (5, 9): prep32, (64, 3): prep32, (65, 16): whole,
        }
        assert {shape: model.gdn_verify_split(*shape, graph=True) for shape in cases} == cases
        # The graph table inside graph_verify_kernels(), the eager one outside.
        with model.graph_verify_kernels():
            assert {shape: model.gdn_verify_split(*shape) for shape in cases} == cases
        assert model.graph_verify is False
        eager = {(1, 16): split16, (4, 5): split16, (5, 16): whole, (64, 3): whole}
        assert {shape: model.gdn_verify_split(*shape) for shape in eager} == eager
        assert {shape: model.gdn_verify_split(*shape, graph=False) for shape in eager} == eager
        # The default tables (Q4t): the cycles' chunk for one sequence's blocks
        # of 6 or more and up to four sequences' of 10 or more, split for one
        # or two sequences' shorter blocks, prep for the rest; the eager steps'
        # as before Q4t.
        model.gdn_verify_splits, model.gdn_verify_splits_eager = qwen35.GDN_VERIFY_SPLITS, qwen35.GDN_VERIFY_SPLITS_EAGER
        chunk = {"num_warps": 4, "split": 32, "chunk": True, "prep": False}
        split32 = {"num_warps": 4, "split": 32, "chunk": False, "prep": False}
        prep = {"num_warps": 4, "split": 32, "chunk": False, "prep": True}
        graph = {
            (1, 16): chunk, (1, 6): chunk, (1, 4): split32, (2, 10): chunk, (2, 6): split32, (3, 16): chunk,
            (4, 10): chunk, (3, 6): prep, (4, 2): prep, (5, 16): prep, (16, 6): prep, (64, 10): prep,
        }
        assert {shape: model.gdn_verify_split(*shape, graph=True) for shape in graph} == graph
        eager = {
            (1, 16): chunk, (1, 4): split32, (4, 6): split32, (4, 10): chunk, (16, 6): whole, (64, 10): chunk,
            (64, 3): whole,
        }
        assert {shape: model.gdn_verify_split(*shape) for shape in eager} == eager
    finally:
        model.gdn_verify_splits, model.gdn_verify_splits_eager, model.gdn_verify_warps = saved
    # Nothing checked on the CPU: whole heads, in either mode.
    none = {"num_warps": None, "split": 0, "chunk": False, "prep": False}
    assert model.gdn_verify_split(1, 16) == none == model.gdn_verify_split(1, 16, graph=True)


# --- a cheaper drafter (Q4c): 4-bit projections in small calls, a quantized head ---

# Sizes whose projections quantize: inputs in multiples of the 128-wide groups.
WIDE_TARGET = dict(hidden_size=128, intermediate_size=256, num_attention_heads=2, num_key_value_heads=1, head_dim=64)
WIDE_DRAFTER = dict(hidden_size=128, intermediate_size=256, head_dim=32, num_attention_heads=4, num_key_value_heads=2)


@pytest.fixture(scope="module")
def wide_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35spec_wide") / "toy"
    write_toy_checkpoint(path, **WIDE_TARGET)
    return path, NanoQwen35ForCausalLM.from_pretrained(path, device="cpu", use_triton=False)


def _wide_drafter(tmp_path, seed=1):
    """(path, config, state) of a tiny drafter at WIDE_DRAFTER's sizes."""
    from test_nano_vllm_dflash import _drafter_state, _save_checkpoint

    config = {**_tiny_drafter_config(), **WIDE_DRAFTER}
    state = _drafter_state(config, seed=seed)
    return _save_checkpoint(tmp_path / f"wide_drafter{seed}", config, state), config, state


@pytest.mark.parametrize("mode", ["w8a16", "w4a16"])
@pytest.mark.parametrize("shape", [(384, 256), (200, 128)])  # the tiled layout, the row layout
def test_rows_quantized_in_chunks_are_the_whole_weights(mode, shape):
    from dataclasses import fields

    from serving.nano_vllm.dflash import quantize_rows
    from serving.nano_vllm.kernels import quantize_w4a16, quantize_w8a16
    from serving.nano_vllm.kernels.w4a16 import w4a16_tiled_supported

    weight = torch.randn(*shape, generator=torch.Generator().manual_seed(3))
    if mode == "w8a16":
        whole = quantize_w8a16(weight)
    else:
        whole = quantize_w4a16(weight, layout="tiled" if w4a16_tiled_supported(*shape) else "rows")
    got = quantize_rows(weight, mode, chunk_rows=128)
    assert type(got) is type(whole)
    for field in fields(whole):
        a, b = getattr(got, field.name), getattr(whole, field.name)
        assert torch.equal(a, b) if isinstance(b, torch.Tensor) else a == b, field.name


def _wide_logits(drafter, target, lens, anchors):
    """Each sequence's context written in a call of its own, then one draft
    of all of them, a block of 5: logits [B * 4, vocab]."""
    hidden = target.config.hidden_size
    block, page = 5, 4
    cache = drafter.new_paged_cache(num_blocks=32, block_size=page)
    tables = [[seq * 8 + i for i in range(8)] for seq in range(len(lens))]
    for table, n in zip(tables, lens):
        taps = torch.randn(n, len(TAP_LAYERS) * hidden, generator=torch.Generator().manual_seed(n))
        drafter.write_context(taps, torch.arange(n), cache, torch.tensor([table[p // page] * page + p % page for p in range(n)]))
    positions = torch.tensor([n + t for n in lens for t in range(block)])
    slots = torch.tensor([
        tables[b][(n + t) // page] * page + (n + t) % page for b, n in enumerate(lens) for t in range(block)
    ])
    return drafter.draft(
        torch.tensor(anchors), positions, cache, torch.tensor(tables, dtype=torch.int32),
        torch.tensor(lens, dtype=torch.int32), slots,
    )


def test_a_sized_drafter_reads_its_quantized_copies_only_in_small_calls(wide_model, tmp_path):
    """quant_max_rows 6 with 4-bit projections and an 8-bit head: calls of at
    most 6 rows are a drafter whose weights (fc and the head too) are the
    quantized ones rounded back; larger calls are the dense drafter."""
    from serving.nano_vllm.dflash import SizedWeight
    from serving.nano_vllm.kernels import W4A16Weight, dequantize_w4a16, dequantize_w8a16, quantize_w4a16, quantize_w8a16

    _, target = wide_model
    path, config, state = _wide_drafter(tmp_path)
    dense = DFlashDrafter.from_pretrained(path, target)
    sized = DFlashDrafter.from_pretrained(path, target, weight_quant="w4a16", quant_max_rows=6, head_quant="w8a16")
    assert isinstance(sized.fc, SizedWeight) and isinstance(sized.fc.small, W4A16Weight)
    assert torch.equal(sized.fc.large, dense.fc)
    assert isinstance(sized.layers[1].gate_up, SizedWeight) and sized.layers[1].gate_up.max_rows == 6
    assert sized.head.large is target.lm_head_weight and sized.head.max_rows == 6
    # Without quant_max_rows: the projections quantized, fc dense, the head the target's, as before.
    four = DFlashDrafter.from_pretrained(path, target, weight_quant="w4a16")
    assert isinstance(four.layers[0].q, W4A16Weight) and isinstance(four.fc, torch.Tensor)
    assert four.head is target.lm_head_weight

    rounded_state = {
        name: dequantize_w4a16(quantize_w4a16(t)).to(t.dtype)
        if name.endswith(("_proj.weight", "fc.weight")) else t
        for name, t in state.items()
    }
    rounded = DFlashDrafter(DFlashConfig.from_pretrained(path), rounded_state, target)
    rounded.head = dequantize_w8a16(quantize_w8a16(target.lm_head_weight))
    small = dict(lens=[5], anchors=[7])  # context calls of 5 rows, a draft of 5, a head of 4
    torch.testing.assert_close(_wide_logits(sized, target, **small), _wide_logits(rounded, target, **small))
    assert not torch.allclose(_wide_logits(sized, target, **small), _wide_logits(dense, target, **small))
    large = dict(lens=[7, 9], anchors=[7, 11])  # context calls of 7 and 9 rows, a draft of 10, a head of 8
    torch.testing.assert_close(_wide_logits(sized, target, **large), _wide_logits(dense, target, **large))


def test_draft_head_options_are_checked(wide_model, tmp_path):
    from serving.nano_vllm.config import NanoVLLMConfig

    _, target = wide_model
    path, _, _ = _wide_drafter(tmp_path)
    with pytest.raises(ValueError, match="head_quant"):
        DFlashDrafter.from_pretrained(path, target, head_quant="int4")
    with pytest.raises(ValueError, match="quant_max_rows"):
        DFlashDrafter.from_pretrained(path, target, quant_max_rows=-1)
    with pytest.raises(ValueError, match="speculative_head_quant"):
        NanoVLLMConfig(speculative_head_quant="int4")
    with pytest.raises(ValueError, match="speculative_quant_max_rows"):
        NanoVLLMConfig(speculative_quant_max_rows=-2)


def test_draft_quantization_settings_from_the_environment(monkeypatch):
    from serving.nano_vllm.config import NanoVLLMConfig

    config = NanoVLLMConfig.from_yaml(None)
    assert (config.speculative_quant_max_rows, config.speculative_head_quant) == (0, "none")
    monkeypatch.setenv("SPECULATIVE_QUANT_MAX_ROWS", "64")
    monkeypatch.setenv("SPECULATIVE_HEAD_QUANT", "w4a16")
    config = NanoVLLMConfig.from_yaml(None)
    assert (config.speculative_quant_max_rows, config.speculative_head_quant) == (64, "w4a16")


@pytest.mark.parametrize("head_quant", ["w8a16", "w4a16"])
def test_engine_tokens_with_a_quantized_drafter_are_the_static_paths(wide_model, tmp_path, head_quant):
    """A 4-bit drafter with dense copies past 4 rows and a quantized head:
    cycles of one sequence and of several, prompt chunks beside them; the
    tokens stay the target's own."""
    from test_nano_vllm_qwen35_engine import _greedy, _prompts as engine_prompts, _run

    path, _ = wide_model
    drafter, _, _ = _wide_drafter(tmp_path, seed=4)
    core = _core(
        path, max_num_batched_tokens=8, speculative_model=str(drafter), num_speculative_tokens=3,
        speculative_weight_quant="w4a16", speculative_quant_max_rows=4, speculative_head_quant=head_quant,
    )
    assert core.proposer.drafter.head_quant == head_quant
    prompts = engine_prompts(4)
    expected = [_greedy(core.model, prompt, 16) for prompt in prompts]
    assert _run(core, prompts, 16, arrivals=[0, 0, 3, 7]) == expected
    assert core.stats()["spec_num_drafts"] > 0


# --- through the engine -------------------------------------------------------


def _drafter_path(tmp_path, seed=1, **settings):
    from test_nano_vllm_dflash import _drafter_state, _save_checkpoint

    config = {**_tiny_drafter_config(), **settings}
    return str(_save_checkpoint(tmp_path / f"drafter{seed}", config, _drafter_state(config, seed=seed)))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35spec_engine") / "toy"
    write_toy_checkpoint(path)
    return path


def _core(checkpoint, proposer=None, graphs=None, **overrides):
    from test_nano_vllm_qwen35_engine import _config

    from serving.nano_vllm.core import EngineCore, load_model

    config = _config(checkpoint, **overrides)
    core = EngineCore(config, load_model(config), proposer=proposer)
    if graphs:
        core.model_runner.capture_spec_graphs(max_batch=graphs, max_model_len=config.max_model_len)
    return core


def test_spec_graphs_are_captured_with_the_graph_verify_kernels(checkpoint, tmp_path, monkeypatch):
    """Q4t: ModelRunner.capture_spec_graphs runs the cycles (on CUDA: the
    eager run that compiles them, then the capture) inside the model's
    graph_verify_kernels(): every verify and commit pick of the capture is
    the graph table's, and the model is back on the eager table after it."""
    core = _core(checkpoint, speculative_model=_drafter_path(tmp_path), num_speculative_tokens=2)
    model = core.model_runner.model
    modes = []
    pick = model.gdn_verify_split

    def spied(sequences, block, graph=None):
        modes.append(model.graph_verify if graph is None else graph)
        return pick(sequences, block, graph)

    monkeypatch.setattr(model, "gdn_verify_split", spied)
    core.model_runner.capture_spec_graphs(max_batch=2, max_model_len=core.config.max_model_len)
    assert modes and all(modes)
    assert model.graph_verify is False


def test_qwen35s_prompt_weight_is_4_unless_set(checkpoint, tmp_path):
    """Q4m: each waiting prompt counts as 4
    decode rows in a step with prompt rows; the setting overrides it."""
    drafter = _drafter_path(tmp_path)
    assert _core(checkpoint, speculative_model=drafter, num_speculative_tokens=2).spec_policy.prompt_weight == 4.0
    core = _core(checkpoint, speculative_model=drafter, num_speculative_tokens=2, speculative_prompt_weight=0.0)
    assert core.spec_policy.prompt_weight == 0.0


def test_qwen35s_core_latency_settings_are_on_unless_set(checkpoint):
    """Q4n: first_tokens_first,
    send_collected_early and drain_after_collect; each setting overrides."""
    settings = ("first_tokens_first", "send_collected_early", "drain_after_collect")
    assert [getattr(_core(checkpoint), name) for name in settings] == [True] * 3
    core = _core(checkpoint, **dict.fromkeys(settings, False))
    assert [getattr(core, name) for name in settings] == [False] * 3


def test_the_drafters_layer_attention_is_qwen35s_own_unless_set(checkpoint, tmp_path, monkeypatch):
    """speculative_layer_attention (Q7c):
    None is the model's own, on for Qwen3.5 (the drafter gets its
    checkpoint's causal and sliding layers); False, from the setting or
    SPECULATIVE_LAYER_ATTENTION, turns it off."""
    from serving.nano_vllm.config import NanoVLLMConfig
    from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM

    assert NanoQwen35ForCausalLM.speculative_layer_attention is True
    drafter = _drafter_path(tmp_path, sliding_window=4)
    core = _core(checkpoint, speculative_model=drafter, num_speculative_tokens=2)
    assert core.proposer.drafter.layer_masks == ((True, 4), (False, 0))
    core = _core(checkpoint, speculative_model=drafter, num_speculative_tokens=2, speculative_layer_attention=False)
    assert core.proposer.drafter.layer_masks == ((False, 0), (False, 0))
    assert NanoVLLMConfig.from_yaml(None).speculative_layer_attention is None
    monkeypatch.setenv("SPECULATIVE_LAYER_ATTENTION", "false")
    assert NanoVLLMConfig.from_yaml(None).speculative_layer_attention is False
    monkeypatch.setenv("SPECULATIVE_LAYER_ATTENTION", "true")
    assert NanoVLLMConfig.from_yaml(None).speculative_layer_attention is True


def test_block_launch_settings():
    """speculative_block_launch: off,
    the verify rows take the kernel's tier with at most
    BLOCK_ATTENTION_WIDE_ROWS rows a program, as before; on, the grid takes
    the row tiles first, the split count is halved at most once (twice the
    tier's splits from 4 sequences), the splits past a context are skipped
    and on the A100 the tile is 32 context tokens with 16 rows up to 3
    sequences and 32 from 4; not on another profile or narrow. The drafter's
    launch goes over its tier, still capped on narrow devices."""
    from serving.nano_vllm.dflash import drafter_block_config
    from serving.nano_vllm.kernels.block_attention import BLOCK_CONFIGS, NARROW_BLOCK_R, block_config
    from serving.nano_vllm.qwen35 import (
        BLOCK_ATTENTION_WIDE_ROWS,
        DRAFTER_BLOCK_LAUNCH,
        verify_block_launch,
    )

    tiles = {1: (16, 32), 3: (16, 32), 4: (32, 32), 16: (32, 32), 63: (32, 32), 64: (32, 32), 256: (32, 32)}
    for batch, tile in tiles.items():
        tier = dict(block_config(batch, "a100"))
        off = verify_block_launch(batch, "a100", False)
        assert off == {**tier, "block_r": min(tier.get("block_r", BLOCK_ATTENTION_WIDE_ROWS), BLOCK_ATTENTION_WIDE_ROWS)}
        on = verify_block_launch(batch, "a100", False, tuned=True)
        assert on["rows_first"] is True and on["skip_empty"] is True
        assert (on["block_r"], on["block_n"], on["num_warps"], on["num_stages"]) == (*tile, 4, 2)
        assert on["splits_shift"] == min(tier.get("splits_shift", 0), 1)
        for profile, narrow in (("sm120", False), ("a100", True)):  # the tier's tile, as before Q7j
            other = verify_block_launch(batch, profile, narrow, tuned=True)
            plain = verify_block_launch(batch, profile, narrow)
            assert (other["block_r"], other["block_n"], other["num_warps"]) == (
                plain["block_r"], plain["block_n"], plain["num_warps"],
            )
    assert [verify_block_launch(b, "a100", False, tuned=True)["splits_shift"] for b in (1, 4, 16, 64)] == [1, 1, 1, 0]
    for key in ("rows_first", "skip_empty"):  # the shared tiers are untouched
        assert all(key not in block_config(b, "a100") for b in (1, 4, 64))
    assert [c["block_n"] for _, c in BLOCK_CONFIGS] == [64, 64, 64]
    assert DRAFTER_BLOCK_LAUNCH == {"block_r": 64, "skip_empty": True}
    assert drafter_block_config(16, "a100", False, DRAFTER_BLOCK_LAUNCH) == {
        **block_config(16, "a100"), "block_r": 64, "skip_empty": True,
    }
    assert drafter_block_config(16, "a100", True, DRAFTER_BLOCK_LAUNCH)["block_r"] == NARROW_BLOCK_R


def test_the_block_launch_is_qwen35s_own_unless_set(checkpoint, tmp_path, monkeypatch):
    """speculative_block_launch: None is the model's own, on for Qwen3.5 since
    Q7h: the model takes the tuned verify launch and the drafter
    Qwen3.5's drafter_block_launch; False, from the setting or
    SPECULATIVE_BLOCK_LAUNCH, leaves both on the kernel's tiers."""
    from serving.nano_vllm.config import NanoVLLMConfig
    from serving.nano_vllm.qwen35 import DRAFTER_BLOCK_LAUNCH, NanoQwen35ForCausalLM

    assert NanoQwen35ForCausalLM.speculative_block_launch is True
    drafter = _drafter_path(tmp_path)
    core = _core(checkpoint, speculative_model=drafter, num_speculative_tokens=2)
    assert core.model.verify_launch_tuned is True
    assert core.proposer.drafter.block_launch == DRAFTER_BLOCK_LAUNCH
    core = _core(checkpoint, speculative_model=drafter, num_speculative_tokens=2, speculative_block_launch=False)
    assert core.model.verify_launch_tuned is False and core.proposer.drafter.block_launch is None
    assert NanoVLLMConfig(model_name="m").speculative_block_launch is None
    assert NanoVLLMConfig.from_yaml(None).speculative_block_launch is None
    monkeypatch.setenv("SPECULATIVE_BLOCK_LAUNCH", "true")
    assert NanoVLLMConfig.from_yaml(None).speculative_block_launch is True
    monkeypatch.setenv("SPECULATIVE_BLOCK_LAUNCH", "false")
    assert NanoVLLMConfig.from_yaml(None).speculative_block_launch is False
    monkeypatch.delenv("SPECULATIVE_BLOCK_LAUNCH")
    path = tmp_path / "config.yaml"
    path.write_text("engine:\n  speculative_block_launch: true\n", encoding="utf-8")
    assert NanoVLLMConfig.from_yaml(str(path)).speculative_block_launch is True


def test_block_launch_engine_tokens_are_the_static_paths(checkpoint, tmp_path):
    """With speculative_block_launch on (Qwen3.5's default since Q7h; the CPU
    takes the reference attention, so this checks the wiring, not the
    kernels): the tokens are the target's own."""
    from test_nano_vllm_qwen35_engine import _greedy, _prompts as engine_prompts, _run

    core = _core(
        checkpoint, max_num_batched_tokens=8, speculative_model=_drafter_path(tmp_path), num_speculative_tokens=3,
        speculative_block_launch=True,
    )
    prompts = engine_prompts(4)
    expected = [_greedy(core.model, prompt, 16) for prompt in prompts]
    assert _run(core, prompts, 16, arrivals=[0, 0, 0, 2]) == expected
    assert core.stats()["spec_num_drafts"] > 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_engine_tokens_with_a_windowed_drafter_are_the_static_paths(checkpoint, tmp_path, async_scheduling):
    """The drafter's sliding layer causal over a window of 4, shorter than
    every context here: the tokens are still the target's own."""
    from test_nano_vllm_qwen35_engine import _greedy, _prompts as engine_prompts, _run

    core = _core(
        checkpoint, async_scheduling=async_scheduling, max_num_batched_tokens=8,
        speculative_model=_drafter_path(tmp_path, sliding_window=4), num_speculative_tokens=3,
        speculative_layer_attention=True,
    )
    assert core.proposer.drafter.layer_masks == ((True, 4), (False, 0))
    prompts = engine_prompts(3)
    expected = [_greedy(core.model, prompt, 20) for prompt in prompts]
    assert _run(core, prompts, 20, arrivals=[0, 0, 3]) == expected
    assert core.stats()["spec_num_drafts"] > 0


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("scheduling", ["mixed", "prefill_first"])
@pytest.mark.parametrize("draft_tokens", [2, 4])
def test_engine_tokens_with_a_drafter_are_the_static_paths(checkpoint, tmp_path, scheduling, async_scheduling,
                                                          draft_tokens):
    """Requests arriving at different steps, prompts longer than a step's
    budget (chunks next to verify rows), a random drafter: the tokens are
    the target's own."""
    from test_nano_vllm_qwen35_engine import _greedy, _prompts as engine_prompts, _run

    core = _core(
        checkpoint, scheduling=scheduling, async_scheduling=async_scheduling, max_num_batched_tokens=8,
        speculative_model=_drafter_path(tmp_path), num_speculative_tokens=draft_tokens,
    )
    assert core.proposer is not None and core.proposer.num_draft_tokens == draft_tokens
    prompts = engine_prompts(4)
    expected = [_greedy(core.model, prompt, 20) for prompt in prompts]
    assert _run(core, prompts, 20, arrivals=[0, 0, 3, 7]) == expected
    assert core.stats()["spec_num_drafts"] > 0
    assert core.block_manager.num_free_state_slots == 4
    assert core.block_manager.num_free_blocks == core.block_manager.num_blocks


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_accepted_drafts_advance_the_states(checkpoint, async_scheduling):
    """An oracle right about most positions: cycles accept several drafts,
    in the eager cycle and in the cycle "graph" (on the CPU the graph's
    cycle run from its static buffers; async scheduling chains cycles),
    and the tokens stay the static path's, so each commit left the states
    the accepted tokens' decode steps would."""
    from test_nano_vllm_qwen35_engine import _greedy, _prompts as engine_prompts
    from test_nano_vllm_spec_graph import _Oracle, _run as run_graph

    from serving.nano_vllm.sampling import SamplingOptions

    prompt = engine_prompts(1)[0]
    reference = _core(checkpoint)
    expected = _greedy(reference.model, prompt, 24)
    sampling = SamplingOptions(max_tokens=24, temperature=0.0, top_p=1.0, top_k=-1)

    def run(graphs):
        core = _core(
            checkpoint, _Oracle(prompt + expected, num_draft_tokens=3, wrong_every=5), graphs,
            async_scheduling=async_scheduling, max_num_batched_tokens=64,
        )
        outputs, paths = run_graph(core, [prompt] * 3, sampling=sampling)
        return outputs, paths, core.stats()

    eager, eager_paths, eager_stats = run(None)
    graph, graph_paths, graph_stats = run(4)
    assert eager == graph == [expected] * 3
    assert eager_paths["graph"] == 0 and graph_paths["eager"] == 0 and graph_paths["graph"] > 0
    if async_scheduling:
        assert graph_paths["chained"] > 0
    assert graph_stats["spec_num_accepted_tokens"] > graph_stats["spec_num_drafts"]


@pytest.mark.parametrize("memory", ["slots", "kv"])
def test_prefix_cache_hits_with_a_drafter(checkpoint, tmp_path, memory):
    """State checkpoints on: the same prompts again start from checkpoints
    (and the drafter's KV of those blocks), with the same tokens. In KV
    blocks a checkpoint uses the drafter's bytes of its blocks too."""
    from test_nano_vllm_qwen35_engine import _greedy, _prompts as engine_prompts, _run

    core = _core(
        checkpoint, enable_prefix_cache=True, num_state_checkpoints=8, max_num_batched_tokens=8,
        speculative_model=_drafter_path(tmp_path), num_speculative_tokens=3, state_checkpoint_memory=memory,
    )
    if memory == "kv":
        assert core.proposer.cache.kv is not None
        alone = core.paged_cache.state_bytes_per_slot(core.model.config, core.model.dtype)
        assert core.block_manager.checkpoint_blocks < -(-alone // (core.paged_cache.kv[:, :, 0].numel() * 4))
    prompts = engine_prompts(3, length=13)
    expected = [_greedy(core.model, prompt, 12) for prompt in prompts]
    assert _run(core, prompts, 12) == expected
    hits = core.block_manager.checkpoint_hits
    assert _run(core, prompts, 12) == expected
    assert core.block_manager.checkpoint_hits > hits


# --- sampled requests -----------------------------------------------------------
# A token is drawn with noise that depends only on (seed, sequence, position), so a
# sampled request's tokens are the same with and without a drafter (spec.py). The
# settings are the model card's non-thinking ones that the spec workloads send.

SAMPLED = dict(temperature=0.7, top_p=0.8)


@pytest.mark.parametrize("graphs", [None, 4], ids=["eager", "graphs"])
@pytest.mark.parametrize("draft_temperature", [0.25, 1.0, 0.0], ids=["default", "coupled", "argmax drafts"])
def test_sampled_tokens_with_a_drafter_are_the_tokens_without(checkpoint, tmp_path, draft_temperature, graphs):
    """Sampled and greedy requests arriving every third step (verify rows
    beside prompt chunks), a random drafter whose drafts are drawn at any of
    the draft temperatures: the tokens of the engine without a drafter."""
    from test_nano_vllm_qwen35_engine import _prompts as engine_prompts
    from test_nano_vllm_spec_graph import _run as run_graph

    from serving.nano_vllm.sampling import SamplingOptions

    prompts = engine_prompts(4)
    sampling = [SamplingOptions(max_tokens=20, **SAMPLED)] * 3 + [SamplingOptions(max_tokens=20, temperature=0.0)]
    expected, _ = run_graph(_core(checkpoint, max_num_batched_tokens=8), prompts, arrive_every=3, sampling=sampling)
    greedy, _ = run_graph(
        _core(checkpoint, max_num_batched_tokens=8), prompts, arrive_every=3,
        sampling=SamplingOptions(max_tokens=20, temperature=0.0),
    )
    assert expected[:3] != greedy[:3] and expected[3] == greedy[3]
    core = _core(
        checkpoint, graphs=graphs, max_num_batched_tokens=8, speculative_model=_drafter_path(tmp_path),
        num_speculative_tokens=3, speculative_draft_temperature=draft_temperature,
    )
    outputs, paths = run_graph(core, prompts, arrive_every=3, sampling=sampling)
    assert outputs == expected
    assert (core.model_runner.draft_sampler is not None) == (draft_temperature > 0)
    assert core.stats()["spec_num_drafts"] > 0
    assert paths["eager"] > 0 and (paths["graph"] > 0) == bool(graphs)
    assert core.block_manager.num_free_state_slots == 4


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("graphs", [None, 4], ids=["eager", "graphs"])
def test_accepted_drafts_of_a_sampled_request_keep_its_stream(checkpoint, graphs, async_scheduling):
    """An oracle right about most positions of the sampled continuation:
    cycles accept several drafts, and the tokens stay the ones the engine
    samples without a drafter, so each commit left the states the accepted
    tokens' decode steps would."""
    from test_nano_vllm_qwen35_engine import _prompts as engine_prompts
    from test_nano_vllm_spec_graph import _Oracle, _run as run_graph

    from serving.nano_vllm.sampling import SamplingOptions

    prompt = engine_prompts(1)[0]
    sampling = SamplingOptions(max_tokens=24, **SAMPLED)
    (expected,), _ = run_graph(_core(checkpoint, max_num_batched_tokens=64), [prompt], sampling=sampling)
    core = _core(
        checkpoint, _Oracle(prompt + expected, num_draft_tokens=3, wrong_every=5), graphs,
        async_scheduling=async_scheduling, max_num_batched_tokens=64,
    )
    outputs, paths = run_graph(core, [prompt], sampling=sampling)
    assert outputs == [expected]
    assert (paths["graph"] > 0) == bool(graphs)
    stats = core.stats()
    assert stats["spec_num_accepted_tokens"] > stats["spec_num_drafts"]
