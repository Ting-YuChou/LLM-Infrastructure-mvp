"""GPU checks for the hybrid model's prefix cache (state_pool.py): state
snapshots through kernels/gdn_prefill.py's compiled kernels, the state pool's
copies, and the engine starting requests from checkpoints.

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

from tiny_qwen35 import PagedDriver, gdn_config, gdn_decode_inputs, gdn_decode_proj, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.core import EngineCore, EngineRequest, load_model, size_kv_cache  # noqa: E402
from serving.nano_vllm.kernels.gdn_prefill import gdn_prefill  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402

# tests/gpu/test_nano_vllm_qwen35_gpu.py's sizes: Gated DeltaNet heads of
# 128 x 128, where a build of each kernel is known to pass its check.
SIZES = dict(
    vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
    num_attention_heads=8, num_key_value_heads=2, head_dim=64,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
)
BLOCK_SIZE = 16
DEVICE = torch.device("cuda")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_prefix_gpu") / "toy"
    write_toy_checkpoint(path, **SIZES)
    return path


def _ids(count, seed=0):
    return torch.randint(0, SIZES["vocab_size"], (count,), generator=torch.Generator().manual_seed(seed)).tolist()


# --- snapshots through the compiled kernels -----------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_snapshots_through_the_prefill_kernels_are_the_steps_bits(dtype):
    """The 9B model's Gated DeltaNet sizes, the build a model takes at load.
    Two steps of sequences on slots 4, 0 and 6 with snapshots into other
    slots: two in one sequence (the first fewer tokens in than the
    convolution is wide), one a token before a sequence's end, and in the
    second step one a token into a sequence that continues. The output and
    the sequences' own states are the bits of the step without snapshots,
    and a snapshot's slot holds the bits a step that stops there leaves."""
    config = gdn_config(16, 2, 128, 128)
    build = qwen35.verified_gdn_prefill_build(config, dtype, DEVICE)
    assert build is not None
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(config, 8, dtype, "cuda")
    weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    steps = (
        ([200, 37, 129], [4, 0, 6], [True, False, True], [(0, 2, 1), (0, 160, 2), (2, 128, 3)]),
        ([40, 66], [4, 0], [False, False], [(1, 1, 5)]),
    )

    def launch(conv, state, proj, lens, slots, fresh, snapshots=None):
        slots_t, fresh_t = torch.tensor(slots, device="cuda"), torch.tensor(fresh, device="cuda")
        rows = qwen35.prefill_rows(lens, 0, slots_t, fresh_t, DEVICE)
        plan = qwen35.prefill_waves(lens, 0, slots_t, fresh, snapshots, DEVICE) if snapshots else None
        return gdn_prefill(
            proj, conv, state, rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep, *weights,
            block_v=build[0], num_warps=build[1], **({"snapshots": plan} if plan else {}),
        )

    for step, (lens, slots, fresh, snapshots) in enumerate(steps):
        proj = gdn_decode_proj(config, sum(lens), dtype, "cuda", seed=10 + step)
        plain_conv, plain_state = conv.clone(), state.clone()
        want = launch(plain_conv, plain_state, proj, lens, slots, fresh)
        cut_conv, cut_state = conv.clone(), state.clone()
        got = launch(cut_conv, cut_state, proj, lens, slots, fresh, snapshots)
        assert torch.equal(got, want)
        assert torch.equal(cut_state[slots], plain_state[slots]) and torch.equal(cut_conv[slots], plain_conv[slots])
        untouched = [slot for slot in range(9) if slot not in slots and slot not in [s for _, _, s in snapshots]]
        assert torch.equal(cut_state[untouched], state[untouched]) and torch.equal(cut_conv[untouched], conv[untouched])
        for seq, tokens, slot in snapshots:
            start = sum(lens[:seq])
            head_conv, head_state = conv.clone(), state.clone()
            launch(head_conv, head_state, proj[start : start + tokens], [tokens], [slots[seq]], [fresh[seq]])
            assert torch.equal(cut_state[slot], head_state[slots[seq]]), (step, seq, tokens)
            assert torch.equal(cut_conv[slot], head_conv[slots[seq]]), (step, seq, tokens)
        conv, state = plain_conv, plain_state


def _load(path, dtype="float32", gdn_backend="triton"):
    model = NanoQwen35ForCausalLM.from_pretrained(
        path, device="cuda", dtype=dtype, attention_backend="torch", linear_backend="torch"
    )
    assert model.gdn_prefill_build is not None
    model.gdn_backend = model.gdn_prefill_backend = model.norm_backend = gdn_backend
    model.fuse_backend = "torch"
    return model


def _near(got, want, dtype):
    """fp32: element by element. bf16: the two paths round differently (the
    kernels sum the convolution in fp32), so the differences are held to a
    small share of the values, where a wrong state is off by their size."""
    got, want = got.float(), want.float()
    if dtype == "float32":
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
    else:
        assert (got - want).abs().mean() < 0.05 * want.abs().mean()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_snapshots_in_the_model_kernels_against_the_reference_path(checkpoint, dtype):
    """A mixed step with snapshots through the model. With the prefill
    kernels its logits are the bits of the step without snapshots; the
    kernels' waves against the reference operations' (logits, and the states
    the snapshot slots hold); and a sequence started from a snapshot goes on
    to the logits of the whole prompt."""
    prompts = {0: _ids(90, 1), 1: _ids(70, 2), 2: _ids(37, 3)}
    snapshots = [(1, 2, 5), (1, 64, 6), (2, 30, 7)]  # sequence 2 has 32 tokens in the step
    outputs = {}
    for backend in ("torch", "triton"):
        model = _load(checkpoint, dtype, backend)
        logits = {}
        for cut in (False, True):
            driver = PagedDriver(model, num_blocks=64, num_state_slots=8, block_size=BLOCK_SIZE)
            driver.step([(0, prompts[0][:80]), (2, prompts[2][:5])])
            logits[cut] = driver.step(
                [(0, prompts[0][80:81]), (1, prompts[1]), (2, prompts[2][5:])], snapshots=snapshots if cut else None
            )
        if backend == "triton":
            assert torch.equal(logits[True], logits[False])
        else:
            _near(logits[True], logits[False], dtype)
        states = torch.stack([torch.stack([state[slot] for slot in (5, 6, 7)]) for state in driver.cache.recurrent_states])
        # Slot 4 starts from the snapshot of sequence 1 after 64 tokens, on that sequence's blocks.
        driver.cache.copy_states([6], [4])
        driver.tables[4] = driver.tables[1][:4]
        driver.lengths[4] = 64
        resumed = driver.step([(4, prompts[1][64:])])
        _near(resumed, logits[True][1 + 64 : 1 + 70], dtype)
        outputs[backend] = (logits[True], states)
    for got, want in zip(outputs["triton"], outputs["torch"]):
        _near(got, want, dtype)


def test_the_state_pool_copies_slots_on_the_device(checkpoint):
    model = _load(checkpoint)
    cache = model.new_paged_cache(8, BLOCK_SIZE, num_state_slots=6)
    for states in (*cache.recurrent_states, *cache.conv_states):
        states.copy_(torch.randn_like(states))
        assert states.is_contiguous()
    before = [states.clone() for states in (*cache.recurrent_states, *cache.conv_states)]
    cache.copy_states([1, 4], [0, 5])
    for states, old in zip((*cache.recurrent_states, *cache.conv_states), before):
        assert torch.equal(states[[0, 5]], old[[1, 4]])
        assert torch.equal(states[[1, 2, 3, 4, 6]], old[[1, 2, 3, 4, 6]])


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_the_cache_stores_states_in_kv_blocks_on_the_device(checkpoint, dtype):
    """State checkpoints in KV blocks: a slot's states into any
    blocks and back bit for bit, in 4-byte words, other blocks untouched, and
    the blocks zeroed for KV again."""
    model = _load(checkpoint, dtype=dtype)
    cache = model.new_paged_cache(400, BLOCK_SIZE, num_state_slots=4, single_tensor=True)
    blocks = cache.keep_checkpoints_in_blocks()
    per_block = cache.kv[:, :, 0].numel() * cache.kv.element_size()
    assert blocks == -(-model.state_bytes_per_slot // per_block) and cache._checkpoint_buffer.dtype == torch.int32
    for states in (*cache.recurrent_states, *cache.conv_states):
        states.copy_(torch.randn_like(states))
    cache.kv.copy_(torch.randn_like(cache.kv))
    before = cache.kv.clone()
    expected = [states[1].clone() for states in (*cache.recurrent_states, *cache.conv_states)]
    chosen = list(range(300, 300 - blocks, -1))
    cache.store_states(1, chosen)
    cache.load_states(chosen, 3)
    for states, want in zip((*cache.recurrent_states, *cache.conv_states), expected):
        assert torch.equal(states[3], want)
    others = [block for block in range(401) if block not in chosen]
    assert torch.equal(cache.kv[:, :, others], before[:, :, others])
    cache.zero_blocks(chosen)
    assert not cache.kv[:, :, chosen].any() and torch.equal(cache.kv[:, :, others], before[:, :, others])


# --- the engine --------------------------------------------------------------


def _config(path, **overrides):
    # Checkpoint slots of their own unless a test sets otherwise (Qwen3.5's
    # own is KV blocks since Q7e; _memory).
    settings = dict(
        model_name=str(path), device="cuda", dtype="float32", kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=96, max_num_seqs=4, max_num_batched_tokens=64, max_model_len=256,
        eager_load=False, num_state_checkpoints=6, state_checkpoint_interval=32, state_checkpoint_memory="slots",
    )
    return NanoVLLMConfig(**{**settings, **overrides})


def _memory(config, model, memory):
    """``config`` with its checkpoints in ``memory``: in KV blocks, with the
    blocks of its num_state_checkpoints added, so they hold as many."""
    if memory == "kv":
        per_block = 2 * model.num_kv_layers * BLOCK_SIZE * SIZES["num_key_value_heads"] * SIZES["head_dim"] * 4
        config.state_checkpoint_memory = "kv"
        config.num_kvcache_blocks += config.num_state_checkpoints * -(-model.state_bytes_per_slot // per_block)
    return config


def _greedy(model, prompt, max_tokens):
    cache = model.new_cache(1, len(prompt) + max_tokens)
    logits = model.forward(torch.tensor([prompt], device="cuda"), cache)
    tokens = []
    for step in range(max_tokens):
        tokens.append(int(logits[0, -1].argmax()))
        if step + 1 < max_tokens:
            logits = model.forward(torch.tensor([[tokens[-1]]], device="cuda"), cache, start_pos=len(prompt) + step)
    return tokens


def _run(core, prompts, max_tokens, first_id=0):
    tokens = {first_id + index: [] for index in range(len(prompts))}
    for index, prompt in enumerate(prompts):
        core.add_request(EngineRequest(first_id + index, prompt, SamplingOptions(max_tokens=max_tokens, temperature=0.0)))
    steps = 0
    while core.has_work():
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
        steps += 1
        assert steps < 3000
    return [tokens[first_id + index] for index in range(len(prompts))]


@pytest.mark.parametrize("memory", ["slots", "kv"])
@pytest.mark.parametrize("enforce_eager", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_the_engine_on_cuda_starts_repeats_from_checkpoints(checkpoint, async_scheduling, enforce_eager, memory):
    """The engine with its default backends and decode CUDA graphs: prompts
    run once, then again alone and together, then prompts that share a
    prefix and a turn that continues an answer. Every request's tokens are
    the static path's, and the repeats compute only what follows their
    checkpoints (in slots of their own or in KV blocks)."""
    config = _config(checkpoint, async_scheduling=async_scheduling, enforce_eager=enforce_eager)
    model = load_model(config)
    core = EngineCore(_memory(config, model, memory), model)
    core.capture_graphs()
    assert core.block_manager.enable_prefix_cache and core.block_manager.memory == memory
    assert core.paged_cache.num_state_slots == 4 + (16 if memory == "kv" else 6)
    assert core.model_runner.model.gdn_prefill_backend == "triton"
    reference = _load(checkpoint, gdn_backend="torch")
    prompts = [_ids(90, 7), _ids(41, 8), _ids(133, 9)]
    expected = [_greedy(reference, prompt, 12) for prompt in prompts]
    assert _run(core, prompts, 12) == expected
    assert core.stats()["prefix_hit_tokens"] == 0
    assert _run(core, prompts[:1], 12, first_id=10) == expected[:1]
    assert core.stats()["prefix_hit_tokens"] == 80  # 90 tokens: the checkpoint after 80
    assert _run(core, prompts, 12, first_id=20) == expected
    stats = core.stats()
    assert stats["prefix_hit_tokens"] == 80 + 80 + 32 + 128 and stats["state_checkpoint_hits"] == 4
    shared = prompts[2][:100]
    others = [shared + _ids(count, 30 + count) for count in (25, 60)]
    assert _run(core, others, 12, first_id=30) == [_greedy(reference, prompt, 12) for prompt in others]
    turn = prompts[0] + expected[0] + _ids(20, 50)
    assert _run(core, [turn], 12, first_id=40) == [_greedy(reference, turn, 12)]
    assert core.stats()["prefix_hit_tokens"] > stats["prefix_hit_tokens"]
    assert core.block_manager.num_free_state_slots == 4


@pytest.mark.parametrize("memory", ["slots", "kv"])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_steps_with_checkpoints_never_make_the_host_wait(checkpoint, async_scheduling, memory, monkeypatch):
    """Scheduling a step (which copies a checkpoint into the slot of a
    sequence that starts from it) and launching one (prompt chunks that stop
    at a checkpoint, checkpoints inside them) only queue work: no copy from
    pageable memory, no read of the device. Either makes the host wait for
    the GPU, and in run s10 a chunk ending at a checkpoint held the host for
    its whole step. torch.cuda.set_sync_debug_mode("error") raises on any
    synchronizing call; the tokens are those of the same run without it. In
    KV blocks the stores, loads and zeroing are queued the same way."""
    config = _config(checkpoint, async_scheduling=async_scheduling)
    prompts = [_ids(150, 61), _ids(97, 62)]  # past the 64-token budget, checkpoints every 32 tokens
    repeats = prompts + [prompts[0][:120] + _ids(30, 70)]
    plain = EngineCore(config, load_model(config))
    plain.capture_graphs()
    expected = _run(plain, prompts, 8) + _run(plain, repeats, 8, first_id=10)
    model = load_model(config)
    config = _memory(_config(checkpoint, async_scheduling=async_scheduling), model, memory)
    core = EngineCore(config, model)
    core.capture_graphs()
    first = _run(core, prompts, 8)  # every kernel these steps use is compiled by now
    for owner, name in ((core.model_runner, "launch"), (core.scheduler, "schedule")):
        original = getattr(owner, name)

        def strict(*args, _original=original, **kwargs):
            torch.cuda.set_sync_debug_mode("error")
            try:
                return _original(*args, **kwargs)
            finally:
                torch.cuda.set_sync_debug_mode("default")

        monkeypatch.setattr(owner, name, strict)
    assert first + _run(core, repeats, 8, first_id=10) == expected
    assert core.stats()["state_checkpoint_hits"] >= 3
    assert core.block_manager.num_free_state_slots == 4


def test_kv_cache_sizing_shares_the_budget_with_the_checkpoints(checkpoint):
    """With the prefix cache on and no number given, state checkpoints get
    state_checkpoint_fraction of what is left for the caches, KV the rest."""
    model = _load(checkpoint)
    settings = dict(num_kvcache_blocks=0, cuda_graph_max_bs=4, num_state_checkpoints=None)
    size_kv_cache(_config(checkpoint, enable_prefix_cache=False, **settings), model)  # kernels compiled
    alone = size_kv_cache(_config(checkpoint, enable_prefix_cache=False, **settings), model)
    config = _config(checkpoint, **settings)
    shared = size_kv_cache(config, model)
    per_block = 2 * model.num_kv_layers * BLOCK_SIZE * 2 * 64 * 4
    assert config.num_state_checkpoints > 0
    assert 0.45 * alone < shared < 0.55 * alone
    taken = config.num_state_checkpoints * model.state_bytes_per_slot / per_block
    assert 0.9 * taken < alone - shared < 1.1 * taken
    fixed = _config(checkpoint, **{**settings, "num_state_checkpoints": 8})
    assert size_kv_cache(fixed, model) > shared and fixed.num_state_checkpoints == 8
    # In KV blocks: everything but the 16 staging slots, the buffer and the block it rounds up to.
    in_blocks = _config(checkpoint, state_checkpoint_memory="kv", **settings)
    taken = 17 * model.state_bytes_per_slot / per_block + 1
    assert abs(alone - size_kv_cache(in_blocks, model) - taken) <= 2 and in_blocks.num_state_checkpoints is None
