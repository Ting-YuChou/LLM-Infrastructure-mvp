"""GPU checks for Qwen3.5 (qwen35.py) and its kernels (kernels/gdn.py,
kernels/gdn_prefill.py, kernels/scaled_rmsnorm.py; the attention layer's small
kernels through the model, alone in test_nano_vllm_qwen35_fuse_gpu.py).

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
    GROUPED_PREFILL_SIZES,
    PagedDriver,
    gdn_config,
    gdn_decode_inputs,
    gdn_decode_proj,
    gdn_decode_reference,
    grouped_prefill,
    write_toy_checkpoint,
)

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.block_manager import BlockManager  # noqa: E402
from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.core import (  # noqa: E402
    EngineCore,
    EngineRequest,
    _hybrid_prefill_peak,
    load_model,
    size_kv_cache,
)
from serving.nano_vllm.kernels.gated_attention import qk_norm_rope, sigmoid_gate  # noqa: E402
from serving.nano_vllm.kernels.gdn import gdn_decode  # noqa: E402
from serving.nano_vllm.kernels.gdn_prefill import GDN_PREFILL_BUILDS, gdn_prefill  # noqa: E402
from serving.nano_vllm.kernels.scaled_rmsnorm import (  # noqa: E402
    add_scaled_rms_norm,
    add_scaled_rms_norm_reference,
    scaled_rms_norm,
    scaled_rms_norm_reference,
)
from serving.nano_vllm.model_runner import ModelRunner  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.sequence import Sequence  # noqa: E402
from serving.nano_vllm.state_pool import StatePool  # noqa: E402

# Big enough for the kernels' tiles: head_dim 64 (a power of two, 16 of it
# rotated), GQA groups of 4, value heads twice the key heads. The Gated
# DeltaNet heads are the 9B model's 128 x 128: the decode kernel's compiled
# builds are not right at every head size (kernels/gdn.py), and these tests are
# about the model using a build that passed its check, which at this size is
# known to exist.
SIZES = dict(
    vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
    num_attention_heads=8, num_key_value_heads=2, head_dim=64,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
)
BLOCK_SIZE = 16


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_gpu") / "toy"
    write_toy_checkpoint(path, **SIZES)
    return path


def _load(
    path, device="cuda", dtype="float32", attention_backend="torch", linear_backend="torch", gdn_backend="torch",
    norm_backend=None, fuse_backend="torch",
):
    """The reference operations unless a backend says otherwise (a model the
    engine loads takes this line's kernels by default). ``gdn_backend`` is
    for the decode and the prefill kernels alike; ``norm_backend`` follows it
    when not given; ``fuse_backend`` is the attention layers' small kernels."""
    model = NanoQwen35ForCausalLM.from_pretrained(
        path, device=device, dtype=dtype, attention_backend=attention_backend, linear_backend=linear_backend
    )
    assert model.gdn_warps == (4 if device == "cuda" else None)  # the build that passed the check at load
    assert (model.gdn_prefill_build is not None) == (device == "cuda")
    assert model.fused == (frozenset({"attention"}) if device == "cuda" else frozenset())
    model.gdn_backend = model.gdn_prefill_backend = gdn_backend
    model.norm_backend = norm_backend or gdn_backend
    model.fuse_backend = fuse_backend
    return model


def _ids(count, seed=0):
    return torch.randint(0, SIZES["vocab_size"], (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def _paged_logits(model):
    """Three sequences through prefill, a mixed step and decode steps: the
    logits of every token of each, in order."""
    prompts = {0: _ids(90, 1), 1: _ids(37, 2), 2: _ids(70, 3)}
    paged = PagedDriver(model, num_blocks=64, num_state_slots=4, block_size=BLOCK_SIZE)
    out = {slot: [] for slot in prompts}
    first = paged.step([(0, prompts[0][:80]), (1, prompts[1][:30])])
    out[0].append(first[:80])
    out[1].append(first[80:])
    mixed = paged.step([(0, [prompts[0][80]]), (1, [prompts[1][30]]), (2, prompts[2])])
    out[0].append(mixed[0:1])
    out[1].append(mixed[1:2])
    out[2].append(mixed[2:])
    for step in range(6):
        decode = paged.step([(0, [prompts[0][81 + step]]), (1, [prompts[1][31 + step]])])
        out[0].append(decode[0:1])
        out[1].append(decode[1:2])
    return prompts, {slot: torch.cat(parts) for slot, parts in out.items()}


def test_static_forward_on_cuda_matches_cpu(checkpoint):
    ids = torch.tensor([_ids(100, 5)])
    cpu = _load(checkpoint, device="cpu")
    gpu = _load(checkpoint)
    expected = cpu.forward(ids, cpu.new_cache(1, 128))
    got = gpu.forward(ids.cuda(), gpu.new_cache(1, 128)).cpu()
    torch.testing.assert_close(got, expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("attention_backend,linear_backend,gdn_backend", [
    ("torch", "torch", "torch"), ("torch", "torch", "triton"), ("triton", "torch", "torch"),
    ("torch", "triton", "torch"), ("triton", "triton", "triton"), ("triton", "cuda", "triton"),
])
def test_paged_path_matches_the_static_path(checkpoint, monkeypatch, attention_backend, linear_backend, gdn_backend):
    model = _load(
        checkpoint, attention_backend=attention_backend, linear_backend=linear_backend, gdn_backend=gdn_backend
    )
    reference = _load(checkpoint)
    launches = []
    monkeypatch.setattr(qwen35, "gdn_decode", lambda *args, **kwargs: launches.append(1) or gdn_decode(*args, **kwargs))
    prompts, logits = _paged_logits(model)
    # The kernel takes the decode rows of the mixed step and of the six decode
    # steps, in each of the three Gated DeltaNet layers, and only when asked.
    assert len(launches) == (7 * 3 if gdn_backend == "triton" else 0)
    for slot, ids in prompts.items():
        count = logits[slot].shape[0]
        expected = reference.forward(torch.tensor([ids[:count]]).cuda(), reference.new_cache(1, 128))[0]
        torch.testing.assert_close(logits[slot], expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_paged_path_with_only_the_norm_kernels(checkpoint, monkeypatch, dtype):
    """The norms and residual adds through kernels/scaled_rmsnorm.py, the
    rest reference operations: the logits of the model without them (the
    kernels round where the reference rounds, so bf16 stays close too), and
    the kernels are what ran."""
    launches = []
    monkeypatch.setattr(
        qwen35, "scaled_rms_norm",
        lambda *args, **kwargs: launches.append(kwargs["use_triton"]) or scaled_rms_norm(*args, **kwargs),
    )
    monkeypatch.setattr(
        qwen35, "add_scaled_rms_norm",
        lambda *args, **kwargs: launches.append(kwargs["use_triton"]) or add_scaled_rms_norm(*args, **kwargs),
    )
    _, expected = _paged_logits(_load(checkpoint, dtype=dtype))
    assert launches and not any(launches)
    launches.clear()
    _, got = _paged_logits(_load(checkpoint, dtype=dtype, norm_backend="triton"))
    # Eight steps, each: the embeddings' norm, two fused adds a layer, the
    # attention layer's query and key norms.
    assert launches == [True] * (8 * (1 + 2 * 4 + 2))
    for slot in expected:
        if dtype == "float32":
            torch.testing.assert_close(got[slot], expected[slot], atol=2e-4, rtol=2e-4)
        else:
            a, b = got[slot].float(), expected[slot].float()
            assert (a - b).abs().mean() < 0.05 * b.std()
            assert (a.argmax(-1) == b.argmax(-1)).float().mean() > 0.95


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_paged_path_with_only_the_attention_kernels(checkpoint, monkeypatch, dtype):
    """The attention layer's query and key norms, rotation, cache write and
    output gate through kernels/gated_attention.py, the rest reference
    operations: the logits of the model without them, and the kernels are
    what ran, once each a step in the model's one attention layer, with no
    per-head norm left to the norm kernels' interface."""
    calls = []
    monkeypatch.setattr(
        qwen35, "qk_norm_rope",
        lambda *args, **kwargs: calls.append(("inputs", kwargs["use_triton"])) or qk_norm_rope(*args, **kwargs),
    )
    monkeypatch.setattr(
        qwen35, "sigmoid_gate",
        lambda *args, **kwargs: calls.append(("gate", kwargs["use_triton"])) or sigmoid_gate(*args, **kwargs),
    )
    monkeypatch.setattr(
        qwen35, "scaled_rms_norm",
        lambda x, *args, **kwargs: calls.append(("norm", x.ndim)) or scaled_rms_norm(x, *args, **kwargs),
    )
    _, expected = _paged_logits(_load(checkpoint, dtype=dtype))
    assert [call for call in calls if call[0] != "norm"] == []
    assert [call[1] for call in calls] == [2, 3, 3] * 8  # the embeddings' norm, the queries', the keys'
    calls.clear()
    _, got = _paged_logits(_load(checkpoint, dtype=dtype, fuse_backend="triton"))
    assert calls == [("norm", 2), ("inputs", True), ("gate", True)] * 8
    for slot in expected:
        if dtype == "float32":
            torch.testing.assert_close(got[slot], expected[slot], atol=2e-4, rtol=2e-4)
        else:
            a, b = got[slot].float(), expected[slot].float()
            assert (a - b).abs().mean() < 0.05 * b.std()
            assert (a.argmax(-1) == b.argmax(-1)).float().mean() > 0.95


def test_a_model_without_checked_small_kernels_keeps_the_reference(checkpoint, monkeypatch):
    """A load whose check of the small kernels fails leaves ``fused`` empty:
    the paged path asks for none of them whatever ``fuse_backend`` says."""
    _, expected = _paged_logits(_load(checkpoint))
    monkeypatch.setattr(qwen35, "verified_fusions", lambda *args, **kwargs: frozenset())
    model = NanoQwen35ForCausalLM.from_pretrained(checkpoint, device="cuda", dtype="float32")
    assert model.fuse_backend == "triton" and model.fused == frozenset()
    calls = []
    monkeypatch.setattr(qwen35, "qk_norm_rope", lambda *args, **kwargs: calls.append(1))
    monkeypatch.setattr(qwen35, "sigmoid_gate", lambda *args, **kwargs: calls.append(1))
    model.gdn_backend = model.gdn_prefill_backend = model.norm_backend = "torch"
    _, got = _paged_logits(model)
    assert not calls
    for slot in expected:
        torch.testing.assert_close(got[slot], expected[slot], atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("gdn_backend", ["torch", "triton"])
def test_bf16_tracks_fp32(checkpoint, gdn_backend):
    """bf16 weights and activations (the recurrent state stays fp32): the
    logits stay near the fp32 model's."""
    _, expected = _paged_logits(_load(checkpoint))
    model = _load(
        checkpoint, dtype="bfloat16", attention_backend="triton", linear_backend="triton", gdn_backend=gdn_backend
    )
    assert model.dtype == torch.bfloat16
    _, got = _paged_logits(model)
    for slot in expected:
        a, b = got[slot].float(), expected[slot]
        assert (a - b).abs().mean() < 0.1 * b.std()
        assert (a.argmax(-1) == b.argmax(-1)).float().mean() > 0.9


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_prefill_sequences_together_match_one_at_a_time(checkpoint, monkeypatch, dtype):
    """Two batches whose prefill sequences differ in length (the second has
    a decode row, sequences that continue the first's, padded groups), with
    every kernel on: the sequences that go through the chunked rule in groups
    get the logits and states of the same sequences taken one at a time, and
    the fp32 static path's logits."""
    model = _load(checkpoint, dtype=dtype, attention_backend="triton", linear_backend="triton", gdn_backend="triton")
    model.gdn_prefill_backend = "torch"  # the chunked rule as operations; the other kernels stay on
    sizes = []
    chunks = qwen35.gdn_chunks
    monkeypatch.setattr(
        qwen35, "gdn_chunks", lambda query, *rest, **kwargs: sizes.append(query.shape[0]) or chunks(query, *rest, **kwargs)
    )
    cache, prompts, together = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    layers = len(model.config.linear_layers)
    assert sizes == [n for batch in GROUPED_PREFILL_SIZES for _ in range(layers) for n in batch]
    sizes.clear()
    model.gdn_prefill_together = False
    apart_cache, _, apart = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    assert set(sizes) == {1}

    def close(got, want, share):
        if dtype == "float32":
            torch.testing.assert_close(got.float(), want.float(), atol=2e-3, rtol=2e-3)
        else:  # the two round at other points
            assert (got.float() - want.float()).abs().mean() < share * want.float().std()

    reference = _load(checkpoint)
    same = []
    for slot, ids in prompts.items():
        expected = reference.forward(torch.tensor([ids]).cuda(), reference.new_cache(1, 128))[0]
        close(together[slot], apart[slot], 0.05)
        close(together[slot], expected, 0.1)
        same.append(together[slot].argmax(-1) == expected.argmax(-1))
    # Over all 285 tokens: a sequence of 13 has too few for a rate (bf16
    # against fp32 changed 2 of them on the A100).
    assert torch.cat(same).float().mean() > 0.9
    for layer in range(layers):
        close(cache.recurrent_states[layer][:-1], apart_cache.recurrent_states[layer][:-1], 0.05)
        close(cache.conv_states[layer][:-1], apart_cache.conv_states[layer][:-1], 0.05)


def _config(path, **overrides):
    settings = dict(
        model_name=str(path), device="cuda", dtype="float32", kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=64, max_num_seqs=4, max_num_batched_tokens=32, max_model_len=256,
        eager_load=False,
    )
    return NanoVLLMConfig(**{**settings, **overrides})


def _greedy(model, prompt, max_tokens):
    cache = model.new_cache(1, len(prompt) + max_tokens)
    logits = model.forward(torch.tensor([prompt]).cuda(), cache)
    tokens = []
    for step in range(max_tokens):
        tokens.append(int(logits[0, -1].argmax()))
        if step + 1 < max_tokens:
            logits = model.forward(torch.tensor([[tokens[-1]]]).cuda(), cache, start_pos=len(prompt) + step)
    return tokens


def _decode_runner(model, graph_batch):
    """A runner on a cache and state pool of its own (a decode step moves its
    sequences' states, so it cannot be run twice the way an attention-only
    model's can), with decode graphs up to ``graph_batch`` rows (0: none)."""
    Sequence.block_size = BLOCK_SIZE
    cache = model.new_paged_cache(96, BLOCK_SIZE, num_state_slots=4)
    manager = StatePool(BlockManager(num_blocks=96, block_size=BLOCK_SIZE, enable_prefix_cache=False), 4)
    runner = ModelRunner(model, cache, manager, max_rows=4)
    if graph_batch:
        runner.capture_decode_graphs(max_batch=graph_batch, max_model_len=256)
    return runner, manager


@pytest.mark.parametrize("backends", [
    ("torch", "torch", "torch"), ("torch", "torch", "triton"), ("triton", "triton", "triton"),
    ("triton", "cuda", "triton"), ("triton", "cuda", "triton", "triton"), ("torch", "torch", "torch", "triton"),
])
@pytest.mark.parametrize("batch,graph_batch", [(1, 4), (3, 4), (4, 4), (3, 2)])
def test_decode_graph_replay_matches_eager(checkpoint, backends, batch, graph_batch):
    """The same sequences on two runners, one replaying decode graphs: 20
    steps (block tables grow, a batch of three is padded to a graph of four
    or runs outside graphs of two) give the eager runner's logits. A fourth
    backend is ``fuse_backend``: the attention layer's small kernels in the graph."""
    model = _load(
        checkpoint, attention_backend=backends[0], linear_backend=backends[1], gdn_backend=backends[2],
        fuse_backend=backends[3] if len(backends) > 3 else "torch",
    )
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
        for seq in seqs:  # what the scheduler does once the prefill launches
            seq.num_cached_tokens, seq.num_scheduled_tokens, seq.is_prefill = len(seq), 0, False
        runners.append((runner, manager, seqs))
    assert runners[0][0]._graphs.longs.shape[0] == 6
    for _ in range(20):
        tokens = logits[1].argmax(-1).tolist()
        for index, (runner, manager, seqs) in enumerate(runners):
            for seq, token in zip(seqs, tokens):
                seq.append_token(token)
                manager.may_append(seq)
            logits[index] = runner.forward(seqs, is_prefill=False).float().cpu()
            for seq in seqs:
                seq.num_cached_tokens += 1
        torch.testing.assert_close(logits[0], logits[1], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("enforce_eager", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_engine_on_cuda_generates_the_static_paths_tokens(checkpoint, async_scheduling, enforce_eager):
    """The engine with its default backends (Triton attention and GEMV, the
    Gated DeltaNet decode kernel), warmed up as before serving (decode CUDA
    graphs unless enforce_eager),
    three requests, one arriving late and prefilling in chunks beside the
    others' decodes."""
    config = _config(checkpoint, async_scheduling=async_scheduling, enforce_eager=enforce_eager)
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    assert core.model_runner.model.gdn_backend == "triton" and core.model_runner.model.gdn_warps == 4
    assert core.model_runner.model.norm_backend == "triton"
    assert core.model_runner.model.fuse_backend == "triton" and core.model_runner.model.fused == {"attention"}
    assert (core.model_runner._graphs is None) == enforce_eager
    assert core.model_runner._pieces is None  # steps with prompt rows stay eager
    reference = _load(checkpoint)
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    expected = [_greedy(reference, prompt, 24) for prompt in prompts]
    tokens = {index: [] for index in range(3)}
    finished, step = set(), 0
    while len(finished) < 3:
        for index, prompt in enumerate(prompts):
            if step == (0, 0, 4)[index]:
                sampling = SamplingOptions(max_tokens=24, temperature=0.0)
                core.add_request(EngineRequest(index, prompt, sampling))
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
    assert [tokens[index] for index in range(3)] == expected
    assert core.block_manager.num_free_state_slots == 4


def test_kv_cache_sizing_takes_the_decode_graphs_pool_out_of_the_budget(checkpoint):
    """64 rows of the reference decode step's activations (states gathered,
    decayed, written) stay in the decode graphs' pool; an eager engine keeps
    them for KV."""
    model = _load(checkpoint)
    settings = dict(num_kvcache_blocks=0, max_num_seqs=64, cuda_graph_max_bs=64)
    size_kv_cache(_config(checkpoint, **settings), model)  # kernels compiled, workspaces made
    graphs = size_kv_cache(_config(checkpoint, **settings), model)
    eager = size_kv_cache(_config(checkpoint, enforce_eager=True, **settings), model)
    assert 0 < graphs < eager


def test_the_decode_kernel_leaves_the_states_copies_to_the_kv_cache(checkpoint):
    """Per row and layer the reference step holds several copies of a 256 KiB
    state in the decode graphs' pool; the kernel updates the state in place,
    so with it the same budget gives more KV blocks. (Triton attention for
    both: the reference attention's own peak would hide the difference.)"""
    settings = dict(num_kvcache_blocks=0, max_num_seqs=64, cuda_graph_max_bs=64)
    blocks = {}
    for gdn_backend in ("torch", "triton"):
        model = _load(checkpoint, attention_backend="triton", gdn_backend=gdn_backend)
        size_kv_cache(_config(checkpoint, **settings), model)
        blocks[gdn_backend] = size_kv_cache(_config(checkpoint, **settings), model)
    assert 0 < blocks["torch"] < blocks["triton"]


def test_kv_cache_sizing_measures_a_prefill_step_of_many_sequences(checkpoint):
    """The tokens of a prefill step as 64 sequences hold 64 states at a time
    in a Gated DeltaNet layer (256 KiB each here), as one sequence one: the
    step size_kv_cache measures for a hybrid model sees them."""
    model = _load(checkpoint)
    cache = model.new_paged_cache(num_blocks=16, block_size=BLOCK_SIZE)
    settings = dict(max_num_batched_tokens=128)
    one = _hybrid_prefill_peak(_config(checkpoint, max_num_seqs=1, **settings), model, cache, 128)
    many = _hybrid_prefill_peak(_config(checkpoint, max_num_seqs=64, **settings), model, cache, 128)
    assert many > one + 64 * 256 * 1024


def test_kv_cache_sizing_takes_the_state_pool_out_of_the_budget(checkpoint):
    model = _load(checkpoint)
    # The same decode graphs for both (four rows at most), so the same pool.
    # No state checkpoints: they would share what is left with the KV cache.
    settings = dict(num_kvcache_blocks=0, cuda_graph_max_bs=4, num_state_checkpoints=0)
    few = size_kv_cache(_config(checkpoint, max_num_seqs=4, **settings), model)
    many = size_kv_cache(_config(checkpoint, max_num_seqs=4096, **settings), model)
    per_block = 2 * model.num_kv_layers * BLOCK_SIZE * 2 * 64 * 4
    assert many > 0
    # 4092 more slots of state: that many bytes fewer for KV (other tests'
    # leftovers move the budget by far less than this).
    expected = 4092 * model.state_bytes_per_slot / per_block
    assert 0.9 * expected < few - many < 1.1 * expected


# --- kernels/gdn.py: one decode step of a Gated DeltaNet layer --------------------


def _gdn_case(dtype, rows, padding, seed=0):
    """The 9B model's Gated DeltaNet sizes: weights, two copies of the state
    pools (``rows`` + 1 slots and the null slot) and the rows' slots."""
    config = gdn_config(16, 2, 128, 128)
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, rows + 1, dtype, "cuda", seed)
    slots = torch.randperm(rows + 1, generator=torch.Generator().manual_seed(seed))[:rows].cuda()
    kernel_slots = torch.cat((slots, torch.full((padding,), rows + 1, device="cuda")))
    return config, (conv_weight, a_log, dt_bias, norm_weight), conv, state, slots, kernel_slots


def _gdn_positions(rows, padding, step, start):
    """Row ``start`` begins its sequence at the first step; padding rows sit
    at position 0, as the decode graphs' padding does."""
    positions = torch.full((rows,), 50 + step, device="cuda")
    positions[start] = step
    return positions, torch.cat((positions, torch.zeros(padding, dtype=torch.long, device="cuda")))


@pytest.mark.parametrize("rows,padding", [(1, 0), (5, 3), (64, 0)])
def test_gdn_decode_kernel_matches_the_reference(rows, padding):
    """Four steps in fp32: the kernel's output, recurrent state and
    convolution state against the reference operations. One row starts its
    sequence on a slot full of NaN, which the kernel must not read."""
    config, (conv_weight, a_log, dt_bias, norm_weight), conv, state, slots, kernel_slots = _gdn_case(
        torch.float32, rows, padding
    )
    kernel_conv, kernel_state = conv.clone(), state.clone()
    start = rows // 2
    conv[slots[start]] = 0
    state[slots[start]] = 0
    kernel_conv[slots[start]] = float("nan")
    kernel_state[slots[start]] = float("nan")
    for step in range(4):
        positions, kernel_positions = _gdn_positions(rows, padding, step, start)
        proj = gdn_decode_proj(config, rows + padding, torch.float32, "cuda", seed=step)
        want = gdn_decode_reference(
            config, proj[:rows], conv, state, slots, positions, conv_weight, a_log, dt_bias, norm_weight, 1e-6
        )
        got = gdn_decode(
            proj, kernel_conv, kernel_state, kernel_slots, kernel_positions, conv_weight, a_log, dt_bias,
            norm_weight, 1e-6,
        )
        torch.testing.assert_close(got[:rows], want, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(kernel_state[: rows + 1], state[: rows + 1], rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(kernel_conv[: rows + 1], conv[: rows + 1], rtol=0, atol=0)


@pytest.mark.parametrize("rows", [2, 64])
def test_gdn_decode_kernel_in_bf16_is_as_close_to_fp32_as_the_reference(rows):
    """bf16 activations, fp32 state: the kernel and the bf16 reference round
    in different places (the kernel convolves in fp32), so each is held
    against the fp32 reference on the same inputs. Over eight steps the
    kernel's output and state stay as near to it as the bf16 reference's."""
    config, weights, conv, state, slots, _ = _gdn_case(torch.bfloat16, rows, 0)
    conv_weight, a_log, dt_bias, norm_weight = weights
    kernel = (conv.clone(), state.clone())
    exact = (conv.float(), state.clone())
    errors = {"kernel": [], "reference": [], "kernel state": [], "reference state": []}
    for step in range(8):
        positions = torch.full((rows,), 50 + step, device="cuda")
        proj = gdn_decode_proj(config, rows, torch.bfloat16, "cuda", seed=step)
        want = gdn_decode_reference(
            config, proj.float(), *exact, slots, positions, conv_weight.float(), a_log, dt_bias,
            norm_weight.float(), 1e-6,
        )
        reference = gdn_decode_reference(
            config, proj, conv, state, slots, positions, conv_weight, a_log, dt_bias, norm_weight, 1e-6
        )
        got = gdn_decode(proj, *kernel, slots, positions, conv_weight, a_log, dt_bias, norm_weight, 1e-6)
        assert got.dtype == torch.bfloat16
        errors["kernel"].append(float((got.float() - want).abs().mean()))
        errors["reference"].append(float((reference.float() - want).abs().mean()))
        errors["kernel state"].append(float((kernel[1] - exact[1]).abs().mean()))
        errors["reference state"].append(float((state - exact[1]).abs().mean()))
        assert errors["kernel"][-1] < 0.02 * float(want.abs().mean())
    mean = {name: sum(values) / len(values) for name, values in errors.items()}
    assert mean["kernel"] <= 1.25 * mean["reference"], mean
    assert mean["kernel state"] <= 1.25 * mean["reference state"], mean


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_load_time_check_takes_four_warps_at_the_9b_sizes(dtype):
    assert qwen35.verified_gdn_warps(gdn_config(16, 2, 128, 128), dtype, torch.device("cuda")) == 4


@pytest.mark.parametrize("num_warps", [8, 16])
def test_the_load_time_check_rejects_the_builds_found_wrong(num_warps):
    """On the A100 with Triton 3.8.0 the kernel built with 8 or 16 warps is
    wrong at 128 x 128 heads (run k2a). The check has to see that. If this
    fails because a later Triton builds them right, GDN_DECODE_WARPS's
    comment and candidates are due for another look."""
    config = gdn_config(16, 2, 128, 128)
    assert not qwen35.gdn_kernel_matches(config, torch.float32, torch.device("cuda"), num_warps)
    assert qwen35.verified_gdn_warps(config, torch.float32, torch.device("cuda"), candidates=(num_warps,)) is None


def test_a_model_without_a_checked_build_keeps_the_reference(checkpoint, monkeypatch):
    model = _load(checkpoint, gdn_backend="triton")
    model.gdn_warps = None
    launches = []
    monkeypatch.setattr(qwen35, "gdn_decode", lambda *args, **kwargs: launches.append(1))
    reference = _load(checkpoint)
    prompts, logits = _paged_logits(model)
    assert not launches
    for slot, ids in prompts.items():
        count = logits[slot].shape[0]
        expected = reference.forward(torch.tensor([ids[:count]]).cuda(), reference.new_cache(1, 128))[0]
        torch.testing.assert_close(logits[slot], expected, atol=2e-3, rtol=2e-3)


# --- kernels/gdn_prefill.py: a prefill step of a Gated DeltaNet layer -----------


def _prefill_steps(dtype, steps, build, seed=0):
    """The 9B model's Gated DeltaNet sizes, random weights and states:
    ``steps`` (the sequences' token counts step by step, 0 for a sequence
    without rows) through the kernels and through the reference. Sequence 1
    starts in the first step on a slot full of NaN, which the kernels must
    not read. Yields (kernel output, reference output, kernel and reference
    states of the sequences' slots, recurrent then convolution)."""
    config = gdn_config(16, 2, 128, 128)
    sequences = len(steps[0])
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, sequences + 1, dtype, "cuda", seed)
    all_slots = torch.randperm(sequences + 1, generator=torch.Generator().manual_seed(seed))[:sequences].cuda()
    conv[all_slots[1]] = 0
    state[all_slots[1]] = 0
    kernel_conv, kernel_state = conv.clone(), state.clone()
    kernel_conv[all_slots[1]] = float("nan")
    kernel_state[all_slots[1]] = float("nan")
    weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    for step, lens in enumerate(steps):
        present = [i for i, count in enumerate(lens) if count]
        fresh = torch.tensor([step == 0 and i == 1 for i in present], device="cuda")
        rows = qwen35.prefill_rows([lens[i] for i in present], 0, all_slots[present], fresh, torch.device("cuda"))
        index = (rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep)
        proj = gdn_decode_proj(config, sum(lens), dtype, "cuda", seed=step)
        want = qwen35.gdn_prefill_reference(config, proj, conv, state, *index, *weights)
        got = gdn_prefill(proj, kernel_conv, kernel_state, *index, *weights, block_v=build[0], num_warps=build[1])
        yield got, want, kernel_state[all_slots], state[all_slots], kernel_conv[all_slots], conv[all_slots]


PREFILL_STEPS = ([5, 1, 100, 2, 64], [2, 3, 1, 70, 0], [1, 300, 0, 3, 129])


def test_gdn_prefill_kernels_match_the_reference():
    """Three steps in fp32, with the build a model takes at load: sequences
    of 1 to 300 tokens (shorter than the convolution's state, across the
    reference's chunks), some continuing, one starting. The kernels' output
    and recurrent states against the chunked rule's; the convolution states
    bit for bit."""
    build = qwen35.verified_gdn_prefill_build(gdn_config(16, 2, 128, 128), torch.float32, torch.device("cuda"))
    assert build is not None
    for got, want, kernel_state, state, kernel_conv, conv in _prefill_steps(torch.float32, PREFILL_STEPS, build):
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(kernel_state, state, rtol=1e-3, atol=1e-4)
        assert torch.equal(kernel_conv, conv)


def test_gdn_prefill_kernels_in_bf16_stay_near_the_reference():
    """bf16 activations: the kernels sum the convolution in fp32 and round
    once, the reference's conv1d does not, and 300 tokens of that end in the
    state. The differences stay a small share of the values, where a wrong
    build is off by their size."""
    build = qwen35.verified_gdn_prefill_build(gdn_config(16, 2, 128, 128), torch.bfloat16, torch.device("cuda"))
    assert build is not None
    for got, want, kernel_state, state, kernel_conv, conv in _prefill_steps(torch.bfloat16, PREFILL_STEPS, build):
        got, want = got.float(), want.float()
        assert (got - want).abs().mean() < 0.03 * want.abs().mean()
        assert (kernel_state - state).abs().mean() < 0.02 * state.abs().mean()
        assert (kernel_state - state).abs().max() < 0.05 * state.abs().max()
        assert torch.equal(kernel_conv, conv)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_load_time_check_takes_a_prefill_build_at_the_9b_sizes(dtype):
    """The first candidate, here: if this fails, GDN_PREFILL_BUILDS's order
    no longer says which build the A100 gets."""
    config = gdn_config(16, 2, 128, 128)
    assert qwen35.verified_gdn_prefill_build(config, dtype, torch.device("cuda")) == GDN_PREFILL_BUILDS[0]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_prefill_kernels_in_the_model_match_the_reference_path(checkpoint, monkeypatch, dtype):
    """tiny_qwen35.GROUPED_PREFILL with every kernel on: the prefill kernels
    take the sequences of both batches (the decode kernel the second's decode
    row) and give the logits and states of the path without them, and the
    fp32 static path's logits."""
    # Loaded before the kernels are watched: the check at load launches them too.
    model = _load(checkpoint, dtype=dtype, attention_backend="triton", linear_backend="triton", gdn_backend="triton")
    static = _load(checkpoint)
    launches = []
    monkeypatch.setattr(
        qwen35, "gdn_prefill", lambda proj, *args, **kwargs: launches.append(proj.shape[0]) or gdn_prefill(proj, *args, **kwargs)
    )
    cache, prompts, got = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    layers = len(model.config.linear_layers)
    assert launches == [80] * layers + [204] * layers  # the batches' prefill tokens
    launches.clear()
    model.gdn_prefill_backend = "torch"
    reference_cache, _, reference = grouped_prefill(model, SIZES["vocab_size"], block_size=BLOCK_SIZE)
    assert not launches

    def close(a, b, share):
        if dtype == "float32":
            torch.testing.assert_close(a.float(), b.float(), atol=2e-3, rtol=2e-3)
        else:  # the two round at other points
            assert (a.float() - b.float()).abs().mean() < share * b.float().std()

    same = []
    for slot, ids in prompts.items():
        expected = static.forward(torch.tensor([ids]).cuda(), static.new_cache(1, 128))[0]
        close(got[slot], reference[slot], 0.05)
        close(got[slot], expected, 0.1)
        same.append(got[slot].argmax(-1) == expected.argmax(-1))
    assert torch.cat(same).float().mean() > 0.9
    for layer in range(layers):
        close(cache.recurrent_states[layer][:-1], reference_cache.recurrent_states[layer][:-1], 0.05)
        close(cache.conv_states[layer][:-1], reference_cache.conv_states[layer][:-1], 0.05)


def test_a_model_without_a_checked_prefill_build_keeps_the_reference(checkpoint, monkeypatch):
    model = _load(checkpoint, gdn_backend="triton")
    reference = _load(checkpoint)
    model.gdn_prefill_build = None
    launches = []
    monkeypatch.setattr(qwen35, "gdn_prefill", lambda *args, **kwargs: launches.append(1))
    prompts, logits = _paged_logits(model)
    assert not launches
    for slot, ids in prompts.items():
        count = logits[slot].shape[0]
        expected = reference.forward(torch.tensor([ids[:count]]).cuda(), reference.new_cache(1, 128))[0]
        torch.testing.assert_close(logits[slot], expected, atol=2e-3, rtol=2e-3)


def test_gdn_prefill_kernels_reject_what_they_cannot_take():
    config = gdn_config(16, 2, 128, 128)
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 2, torch.float32, "cuda")
    rows = qwen35.prefill_rows([2, 1], 0, torch.arange(2).cuda(), torch.zeros(2, dtype=torch.bool).cuda(), torch.device("cuda"))
    index = (rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep)
    proj = gdn_decode_proj(config, 3, torch.float32, "cuda")
    args = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    with pytest.raises(ValueError, match="proj must hold"):
        gdn_prefill(proj[:, :-1], conv, state, *index, *args)
    with pytest.raises(ValueError, match="contiguous"):
        gdn_prefill(torch.cat((proj, proj), dim=1)[:, ::2], conv, state, *index, *args)  # every other column
    with pytest.raises(ValueError, match="int64"):
        gdn_prefill(proj, conv, state, *index[:3], rows.slots.int(), rows.keep, *args)
    with pytest.raises(ValueError, match="out must be"):
        gdn_prefill(proj, conv, state, *index, *args, out=torch.empty(3, 7, device="cuda"))


def test_gdn_decode_kernel_rejects_what_it_cannot_take():
    config, (conv_weight, a_log, dt_bias, norm_weight), conv, state, slots, _ = _gdn_case(torch.float32, 2, 0)
    positions = torch.ones(2, dtype=torch.long, device="cuda")
    proj = gdn_decode_proj(config, 2, torch.float32, "cuda")
    args = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    with pytest.raises(ValueError, match="proj must hold"):
        gdn_decode(proj[:, :-1], conv, state, slots, positions, *args)
    with pytest.raises(ValueError, match="fp32"):
        gdn_decode(proj, conv, state.half(), slots, positions, *args)
    with pytest.raises(ValueError, match="int64"):
        gdn_decode(proj, conv, state, slots.int(), positions, *args)
    with pytest.raises(ValueError, match="conv_states"):
        gdn_decode(proj, conv[:, :, :2], state, slots, positions, *args)
    empty = gdn_decode(proj[:0], conv, state, slots[:0], positions[:0], *args)
    assert empty.shape == (0, config.value_dim)


# --- kernels/scaled_rmsnorm.py: the zero-centered norms ------------------------


def _same_up_to_rounding(got, want, dtype):
    """fp32: the sums of squares differ in order only. Half precision: both
    round the same fp32 value, so nearly every element is bit-equal and none
    is more than a step of its format away."""
    if dtype == torch.float32:
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
        return
    assert got.dtype == want.dtype == dtype
    assert (got == want).float().mean() > 0.99
    torch.testing.assert_close(got.float(), want.float(), rtol=1e-2, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows,cols", [(1, 4096), (64, 4096), (2048, 4096), (5, 256), (3, 100)])
def test_scaled_rms_norm_kernels_match_the_reference(dtype, rows, cols):
    """The 9B model's hidden size at one row, a decode batch and a prefill
    batch, the toy model's, and a width that is no power of two."""
    generator = torch.Generator().manual_seed(rows + cols)
    scale = (1 + 0.3 * torch.randn(cols, generator=generator)).cuda()
    x = (torch.randn(rows, cols, generator=generator) * 3).to(dtype).cuda()
    _same_up_to_rounding(
        scaled_rms_norm(x, scale, 1e-6, use_triton=True), scaled_rms_norm_reference(x, scale, 1e-6), dtype
    )
    # x as rows of a wider tensor, the way a projection's output is sliced.
    wide = (torch.randn(rows, cols + 37, generator=generator) * 3).to(dtype).cuda()
    residual = torch.randn(rows, cols, generator=generator).to(dtype).cuda()
    delta = wide[:, 5 : 5 + cols]
    normed, total = add_scaled_rms_norm(delta, residual, scale, 1e-6, use_triton=True)
    want_normed, want_total = add_scaled_rms_norm_reference(delta, residual, scale, 1e-6)
    assert torch.equal(total, want_total)  # one fp32 add, rounded once, in both
    _same_up_to_rounding(normed, want_normed, dtype)
    assert torch.equal(residual + delta, want_total)  # the inputs are untouched


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 64, 300])
def test_scaled_rms_norm_of_heads_inside_a_projection(dtype, rows):
    """The 9B attention's per-head norms where the model takes them: queries
    are the first half of each of 16 heads' 512 values, keys the 4 heads of a
    slice after them."""
    heads, kv_heads, dim = 16, 4, 256
    generator = torch.Generator().manual_seed(rows)
    scale = (1 + 0.3 * torch.randn(dim, generator=generator)).cuda()
    proj = torch.randn(rows, 2 * heads * dim + 2 * kv_heads * dim, generator=generator).to(dtype).cuda()
    query = proj[:, : 2 * heads * dim].reshape(rows, heads, 2 * dim).chunk(2, dim=-1)[0]
    key = proj[:, 2 * heads * dim : (2 * heads + kv_heads) * dim].reshape(rows, kv_heads, dim)
    assert not query.is_contiguous()
    for x in (query, key):
        got = scaled_rms_norm(x, scale, 1e-6, use_triton=True)
        assert got.shape == x.shape and got.is_contiguous()
        _same_up_to_rounding(got, scaled_rms_norm_reference(x, scale, 1e-6), dtype)


def test_scaled_rms_norm_kernels_reject_what_they_cannot_take():
    scale = torch.ones(16, device="cuda")
    x = torch.randn(4, 16, device="cuda")
    with pytest.raises(ValueError, match="contiguous last dimension"):
        scaled_rms_norm(x.t().contiguous().t(), scale, 1e-6, use_triton=True)
    with pytest.raises(ValueError, match="scale must be"):
        scaled_rms_norm(x, scale.double(), 1e-6, use_triton=True)
    with pytest.raises(ValueError, match="scale must be"):
        add_scaled_rms_norm(x, x, scale[:8], 1e-6, use_triton=True)
    with pytest.raises(ValueError, match="one dtype"):
        add_scaled_rms_norm(x, x.half(), scale, 1e-6, use_triton=True)
    assert scaled_rms_norm(x[:0], scale, 1e-6, use_triton=True).shape == (0, 16)
    normed, total = add_scaled_rms_norm(x[:0], x[:0], scale, 1e-6, use_triton=True)
    assert normed.shape == total.shape == (0, 16)
    # Wider than a program holds: the reference operations.
    wide = torch.randn(2, 16384, device="cuda")
    wide_scale = torch.ones(16384, device="cuda")
    torch.testing.assert_close(
        scaled_rms_norm(wide, wide_scale, 1e-6, use_triton=True), scaled_rms_norm_reference(wide, wide_scale, 1e-6)
    )
