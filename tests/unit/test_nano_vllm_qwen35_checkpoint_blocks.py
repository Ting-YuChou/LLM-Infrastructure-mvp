"""State checkpoints in KV blocks (state_pool.py, memory "kv").

Three layers, as test_nano_vllm_qwen35_prefix.py has them for checkpoint
slots: the pool's books (a checkpoint takes KV blocks, the tree's leaves and
the checkpoints give theirs up by age, a sequence preempts only when no
checkpoint is left), the cache storing a slot's states in blocks and loading
them back, and the engine, whose tokens stay the static path's.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from test_nano_vllm_qwen35_prefix import _config, _greedy, _ids, _run  # noqa: E402
from tiny_qwen35 import write_toy_checkpoint  # noqa: E402

from serving.nano_vllm.block_manager import BlockManager  # noqa: E402
from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.core import EngineCore, load_model  # noqa: E402
from serving.nano_vllm.kv_cache import PagedKVCache  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.scheduler import Scheduler  # noqa: E402
from serving.nano_vllm.sequence import Sequence  # noqa: E402
from serving.nano_vllm.state_pool import StatePool  # noqa: E402

BS = 4


# --- the pool's books --------------------------------------------------------


def _seq(tokens, max_tokens=4):
    return Sequence(list(tokens), SamplingOptions(max_tokens=max_tokens))


def _pool(num_blocks=40, slots=3, checkpoints=None, interval=0, staging=2, checkpoint_blocks=3, **kwargs):
    """A pool with checkpoints of ``checkpoint_blocks`` blocks, and the
    device operations it asks for, in order."""
    Sequence.block_size = BS
    ops = []
    pool = StatePool(
        BlockManager(num_blocks=num_blocks, block_size=BS, enable_prefix_cache=True), slots, checkpoints, interval,
        memory="kv", staging=staging, **kwargs,
    )
    pool.keep_in_blocks(
        checkpoint_blocks,
        store_states=lambda slot, blocks: ops.append(("store", slot, list(blocks))),
        load_states=lambda blocks, slot: ops.append(("load", list(blocks), slot)),
        zero_blocks=lambda blocks: ops.append(("zero", list(blocks))),
    )
    return pool, ops


def _prefill(pool, seq, chunk=None):
    """Admit ``seq`` and run its prompt through the pool as the scheduler and
    the model runner would, ``chunk`` tokens a step (the stores after each
    step's forward pass): the copies each step stopped partway for."""
    hits = pool.can_allocate(seq)
    assert hits >= 0
    pool.allocate(seq, hits)
    taken = []
    while seq.num_cached_tokens < seq.num_tokens:
        start = seq.num_cached_tokens
        end = min(seq.num_tokens, start + (chunk or seq.num_tokens))
        taken += pool.checkpoints_for_step(seq, start, end)
        pool.store_checkpoints()
        seq.num_cached_tokens = end
        pool.commit(seq, end)
    return hits, taken


def test_a_checkpoint_takes_kv_blocks_and_a_repeat_loads_them():
    pool, ops = _pool()
    seq = _seq(range(11))
    assert _prefill(pool, seq) == (0, [(8, 3)])  # partway through the step: staging slot 3
    (store,) = ops
    assert store[:2] == ("store", 3) and len(store[2]) == 3
    assert pool.num_state_checkpoints == 1 and pool.stats_dict()["state_checkpoint_blocks"] == 3
    # The sequence's 3 blocks and the checkpoint's 3; the checkpoint's count as free.
    assert pool.block_manager.num_free_blocks == 40 - 6 and pool.num_free_blocks == 40 - 3
    assert pool.free_staging_slots == [4, 3]
    pool.deallocate(seq)
    again = _seq(range(11))
    assert _prefill(pool, again)[0] == 2
    assert ops[-1] == ("load", store[2], again.state_slot)
    assert pool.checkpoint_hits == 1


def test_a_copy_where_a_step_ends_is_stored_from_the_sequences_slot():
    pool, ops = _pool()
    seq = _seq(range(11))
    assert _prefill(pool, seq, chunk=8) == (0, [])
    assert ops == [("store", seq.state_slot, ops[0][2])]
    assert pool.num_state_checkpoints == 1


def test_without_a_staging_slot_a_copy_partway_is_left_out():
    """Two prompts in one step, one staging slot: the second prompt's copy
    partway through is not taken; the slot is free again after the step."""
    pool, ops = _pool(staging=1)
    first, second = _seq(range(11)), _seq(range(100, 111))
    for seq in (first, second):
        pool.allocate(seq, pool.can_allocate(seq))
    assert pool.checkpoints_for_step(first, 0, 11) == [(8, 3)]
    assert pool.checkpoints_for_step(second, 0, 11) == []
    stats = pool.stats_dict()
    assert stats["state_checkpoints_skipped_no_staging"] == 1 and stats["state_checkpoints_skipped_no_room"] == 0
    pool.store_checkpoints()
    assert len(ops) == 1 and pool.free_staging_slots == [3]
    for seq in (first, second):
        pool.commit(seq, 11)
    assert pool.num_state_checkpoints == 1


def test_a_copy_without_blocks_to_be_had_is_left_out_and_counted():
    """Four blocks and a prompt that holds three: its checkpoint (three more)
    finds nothing to reclaim, is not taken, and gives its staging slot back."""
    pool, ops = _pool(num_blocks=4)
    seq = _seq(range(11))
    pool.allocate(seq, pool.can_allocate(seq))
    assert pool.checkpoints_for_step(seq, 0, 11) == []
    stats = pool.stats_dict()
    assert stats["state_checkpoints_skipped_no_room"] == 1 and stats["state_checkpoints_skipped_no_staging"] == 0
    assert pool.free_staging_slots == [4, 3] and not ops


def test_a_released_sequence_gives_its_copies_blocks_back():
    """Released before its step is committed: a stored copy's blocks are
    zeroed and freed; one its step never stored only freed (with its staging
    slot)."""
    pool, ops = _pool()
    seq = _seq(range(11))
    pool.allocate(seq, pool.can_allocate(seq))
    pool.checkpoints_for_step(seq, 0, 11)
    pool.store_checkpoints()
    blocks = ops[0][2]
    pool.deallocate(seq)
    assert ops[-1] == ("zero", blocks) and pool.num_state_checkpoints == 0
    assert pool.block_manager.num_free_blocks == 40 and pool.free_staging_slots == [4, 3]
    seq = _seq(range(11))
    pool.allocate(seq, pool.can_allocate(seq))
    pool.checkpoints_for_step(seq, 0, 11)
    pool.deallocate(seq)
    assert len(ops) == 2  # nothing stored, nothing to zero
    assert pool.block_manager.num_free_blocks == 40 and sorted(pool.free_staging_slots) == [3, 4]


def _finished(pool, tokens):
    """A request whose prompt left its checkpoint and whose blocks the tree keeps."""
    seq = _seq(tokens)
    _prefill(pool, seq)
    pool.deallocate(seq)
    return seq


def test_the_least_recently_used_of_tree_leaves_and_checkpoints_goes_first():
    """Two finished prompts (2 tree blocks and a checkpoint of 3 each) and 4
    free blocks. A request for 6 takes the first prompt's tree blocks (the
    oldest); one for 2 more then takes the first prompt's checkpoint, not
    the second prompt's blocks, which are younger."""
    pool, ops = _pool(num_blocks=14)
    _finished(pool, range(11))
    _finished(pool, range(100, 111))
    assert pool.block_manager.num_cached_blocks == 4 and pool.num_state_checkpoints == 2
    assert len(pool.block_manager.free_block_ids) == 4
    a = _seq(range(200, 224))  # 6 blocks
    pool.allocate(a, pool.can_allocate(a))
    assert pool.num_state_checkpoints == 2 and not [op for op in ops if op[0] == "zero"]
    assert [key[2] for key in pool.block_manager.tree_dump()] == [tuple(range(100, 108))]
    b = _seq(range(300, 308))  # 2 blocks: the tree alone could give them
    pool.allocate(b, pool.can_allocate(b))
    assert pool.num_state_checkpoints == 1 and pool.checkpoints_evicted == 1
    assert ops[-1][0] == "zero" and ops[-1][1] == ops[0][2]  # the first prompt's checkpoint
    assert pool.block_manager.num_cached_blocks == 2


def test_decodes_take_the_checkpoints_blocks_before_anyone_is_preempted():
    """Checkpoints of earlier prompts hold most blocks; running sequences
    then grow until they need every block: no preemption until the last
    checkpoint has given its blocks up."""
    pool, ops = _pool(num_blocks=30, slots=4)
    for start in range(0, 400, 100):
        _finished(pool, range(start, start + 11))
    assert pool.num_state_checkpoints == 4  # 12 blocks, and 8 in the tree
    scheduler = Scheduler(pool, 4, 64, policy="mixed")
    seqs = [Sequence(_ids(5, seed=s), SamplingOptions(max_tokens=24), ignore_eos=True) for s in range(4)]
    for seq in seqs:
        scheduler.add(seq)
    while not all(seq.is_finished for seq in seqs):
        batch, _ = scheduler.schedule()
        scheduler.postprocess(batch, [7] * len(batch))
    # 4 sequences of 5 + 24 tokens: 8 blocks each, the 30 blocks less 2.
    assert scheduler.num_preemptions == 0
    assert pool.num_state_checkpoints == 0 and pool.checkpoints_evicted == 4
    assert sum(op[0] == "zero" for op in ops) == 4


def test_a_sequence_loads_its_checkpoint_before_its_blocks_are_zeroed():
    """So little room that allocating the repeat gives up the checkpoint it
    starts from: the load comes first, so it reads the states."""
    pool, ops = _pool(num_blocks=8)
    first = _finished(pool, range(11))
    assert pool.num_state_checkpoints == 1  # 3 blocks, 2 in the tree, 3 free
    again = _seq([*first.token_ids, *range(50, 61)])  # 22 tokens: 2 cached, 4 more
    hits = pool.can_allocate(again)
    assert hits == 2
    pool.allocate(again, hits)
    kinds = [op[0] for op in ops]
    assert kinds == ["store", "load", "zero"] and ops[1][0] == "load" and ops[2][1] == ops[1][1]


def test_at_most_num_checkpoints_at_a_time():
    pool, ops = _pool(checkpoints=1)
    _finished(pool, range(11))
    _finished(pool, range(100, 111))
    assert pool.num_checkpoints == 1 and pool.num_state_checkpoints == 1 and pool.checkpoints_evicted == 1
    assert [op[0] for op in ops] == ["store", "zero", "store"] and ops[1] == ("zero", ops[0][2])


def test_resetting_the_prefix_cache_frees_every_checkpoint():
    pool, ops = _pool()
    _finished(pool, range(11))
    _finished(pool, range(100, 111))
    assert pool.reset_prefix_cache() == 6 + 4
    assert pool.num_state_checkpoints == 0 and pool.block_manager.num_free_blocks == 40
    assert [op[0] for op in ops].count("zero") == 2


def test_kv_memory_needs_the_python_block_manager():
    class CppLike:
        enable_prefix_cache = True
        block_size = BS
        num_blocks = 8

    with pytest.raises(ValueError, match="Python block manager"):
        StatePool(CppLike(), 2, None, memory="kv", staging=1)
    with pytest.raises(ValueError, match="memory 'kv'"):
        StatePool(BlockManager(8, BS, enable_prefix_cache=True), 2, None)
    with pytest.raises(ValueError, match="state_checkpoint_memory"):
        NanoVLLMConfig(state_checkpoint_memory="cpu")
    with pytest.raises(ValueError, match="prefix_cache_backend"):
        NanoVLLMConfig(state_checkpoint_memory="kv", prefix_cache_backend="cpp")


def test_config_reads_the_memory_and_staging(monkeypatch, tmp_path):
    assert NanoVLLMConfig.from_yaml(None).state_checkpoint_memory is None
    assert NanoVLLMConfig.from_yaml(None).state_checkpoint_staging == 16
    monkeypatch.setenv("STATE_CHECKPOINT_MEMORY", "kv")
    monkeypatch.setenv("STATE_CHECKPOINT_STAGING", "5")
    config = NanoVLLMConfig.from_yaml(None)
    assert config.state_checkpoint_memory == "kv" and config.state_checkpoint_staging == 5
    monkeypatch.delenv("STATE_CHECKPOINT_MEMORY")
    monkeypatch.delenv("STATE_CHECKPOINT_STAGING")
    path = tmp_path / "config.yaml"
    path.write_text("engine:\n  state_checkpoint_memory: kv\n  state_checkpoint_staging: 4\n", encoding="utf-8")
    config = NanoVLLMConfig.from_yaml(str(path))
    assert config.state_checkpoint_memory == "kv" and config.state_checkpoint_staging == 4


# --- the cache: a slot's states in blocks and back ----------------------------


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_checkpoint_blocks") / "toy"
    write_toy_checkpoint(path)
    return NanoQwen35ForCausalLM.from_pretrained(path, device="cpu", dtype="float32")


def _fill(cache, slot, seed):
    generator = torch.Generator().manual_seed(seed)
    for state in (*cache.recurrent_states, *cache.conv_states):
        state[slot] = torch.randn(state[slot].shape, generator=generator)


def _states(cache, slot):
    return [state[slot].clone() for state in (*cache.recurrent_states, *cache.conv_states)]


@pytest.mark.parametrize("with_drafter", [False, True])
def test_the_cache_stores_a_slots_states_in_blocks_and_loads_them(model, with_drafter):
    cache = model.new_paged_cache(num_blocks=40, block_size=BS, num_state_slots=3, single_tensor=True)
    drafter = PagedKVCache(
        num_layers=2, num_blocks=40, block_size=BS, num_key_value_heads=2, head_dim=8, dtype=torch.float32,
        device="cpu", single_tensor=True,
    )
    blocks = cache.keep_checkpoints_in_blocks((drafter,) if with_drafter else ())
    state = cache.state_bytes_per_slot(model.config, torch.float32)
    block = cache.kv[:, :, 0].numel() * 4 + (drafter.kv[:, :, 0].numel() * 4 if with_drafter else 0)
    assert blocks == -(-state // block)
    for kv in (cache.kv, drafter.kv):
        kv.normal_()
    before = [kv.clone() for kv in (cache.kv, drafter.kv)]
    _fill(cache, 1, seed=1)
    expected = _states(cache, 1)
    chosen = list(range(30, 30 - blocks, -1))  # any blocks, in any order
    cache.store_states(1, chosen)
    _fill(cache, 1, seed=2)
    cache.load_states(chosen, 2)
    assert all(torch.equal(a, b) for a, b in zip(_states(cache, 2), expected))
    # Only the chosen blocks changed, in every layer of both pools (the drafter's when it holds part).
    others = [block for block in range(41) if block not in chosen]
    for kv, old in zip((cache.kv, drafter.kv), before):
        assert torch.equal(kv[:, :, others], old[:, :, others])
    drafter_changed = not torch.equal(drafter.kv[:, :, chosen], before[1][:, :, chosen])
    assert drafter_changed == with_drafter
    cache.zero_blocks(chosen)
    assert not cache.kv[:, :, chosen].any()
    assert drafter.kv[:, :, chosen].any() != with_drafter
    with pytest.raises(ValueError, match="takes"):
        cache.store_states(1, chosen[:-1])


# --- the engine --------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_checkpoint_blocks_engine") / "toy"
    write_toy_checkpoint(path)
    return path


def _kv_config(path, **overrides):
    return _config(path, **{"state_checkpoint_memory": "kv", "num_state_checkpoints": None, **overrides})


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("budget", [16, 64])
def test_a_repeated_prompt_starts_from_a_checkpoint_in_blocks(checkpoint, async_scheduling, budget):
    config = _kv_config(checkpoint, async_scheduling=async_scheduling, max_num_batched_tokens=budget)
    model = load_model(config)
    core = EngineCore(config, model)
    pool = core.block_manager
    assert pool.memory == "kv" and core.paged_cache.num_state_slots == 4 + 16
    assert pool.num_checkpoints == 96 // pool.checkpoint_blocks
    prompts = [_ids(count, seed=20 + count) for count in (23, 9, 34)]
    expected = [_greedy(model, prompt, 6) for prompt in prompts]
    assert _run(core, prompts, 6) == expected
    assert core.stats()["state_checkpoints_written"] == 3
    assert _run(core, prompts, 6, first_id=20) == expected
    stats = core.stats()
    assert stats["prefix_hit_tokens"] == 20 + 8 + 32 and stats["state_checkpoint_hits"] == 3
    assert stats["state_slots_used"] == 0 and len(pool.free_staging_slots) == 16


def test_prompts_that_share_a_prefix_find_checkpoints_in_blocks(checkpoint):
    config = _kv_config(checkpoint, state_checkpoint_interval=8)
    model = load_model(config)
    core = EngineCore(config, model)
    shared = _ids(21, seed=7)
    prompts = [shared + _ids(count, seed=40 + count) for count in (6, 11, 9)]
    for index, prompt in enumerate(prompts):
        assert _run(core, [prompt], 5, first_id=index) == [_greedy(model, prompt, 5)]
    assert core.stats()["prefix_hit_tokens"] == 16 + 20


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_long_requests_take_the_checkpoints_blocks_instead_of_preempting(checkpoint, async_scheduling):
    """Short prompts leave checkpoints in most of the blocks; then requests
    whose whole lengths need nearly every block. With checkpoints in their
    own slots there would be room as well; in blocks they give it up, and
    nobody is preempted."""
    config = _kv_config(checkpoint, num_kvcache_blocks=40, max_num_batched_tokens=64, async_scheduling=async_scheduling)
    model = load_model(config)
    core = EngineCore(config, model)
    preempted = []
    preempt = core.scheduler.preempt
    core.scheduler.preempt = lambda seq: (preempted.append(seq.seq_id), preempt(seq))[1]
    shorts = [_ids(11, seed=80 + i) for i in range(4)]
    assert _run(core, shorts, 2) == [_greedy(model, prompt, 2) for prompt in shorts]
    assert core.block_manager.num_state_checkpoints == 4
    longs = [_ids(count, seed=90 + count) for count in (18, 22, 19)]
    # 18-22 prompt tokens and 30 more: 12-13 blocks each, 38 of the 40.
    assert _run(core, longs, 30, first_id=10) == [_greedy(model, prompt, 30) for prompt in longs]
    assert not preempted
    stats = core.stats()
    assert stats["state_checkpoints_evicted"] >= 4 and stats["state_slots_used"] == 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_preemption_with_checkpoints_in_blocks_keeps_the_tokens(checkpoint, async_scheduling):
    config = _kv_config(
        checkpoint, num_kvcache_blocks=24, max_num_batched_tokens=64, async_scheduling=async_scheduling,
        scheduling="mixed",
    )
    model = load_model(config)
    core = EngineCore(config, model)
    prompts = [_ids(count, seed=60 + count) for count in (18, 22, 19)]
    assert _run(core, prompts, 20) == [_greedy(model, prompt, 20) for prompt in prompts]
    stats = core.stats()
    assert stats["state_slots_used"] == 0 and stats["state_checkpoints_used"] == stats["state_checkpoint_blocks"] // (
        core.block_manager.checkpoint_blocks
    )
    assert core.block_manager.block_manager.num_free_blocks + stats["state_checkpoint_blocks"] == 24


def test_qwen35s_checkpoints_are_in_kv_blocks_unless_set(checkpoint):
    """state_checkpoint_memory None is the model's own: Qwen3.5's is "kv" (Q7e),
    "slots" with the C++ block manager; set, it is the setting."""
    config = _config(checkpoint, state_checkpoint_memory=None)
    model = load_model(config)
    assert NanoQwen35ForCausalLM.state_checkpoint_memory == "kv"
    core = EngineCore(config, model)
    assert core.block_manager.memory == "kv" and core.paged_cache.num_state_slots == 4 + 16
    assert core.paged_cache.kv is not None and core.paged_cache.keys[0].data_ptr() == core.paged_cache.kv[0, 0].data_ptr()
    assert core.block_manager.num_checkpoints == 6  # num_state_checkpoints: the most at a time
    core = EngineCore(_config(checkpoint), model)  # "slots", set
    assert core.block_manager.memory == "slots" and core.block_manager.checkpoint_blocks == 0
    assert core.paged_cache.num_state_slots == 4 + 6
    # The cache as before: a K and a V tensor per layer, and the tree evicts on its own.
    assert core.paged_cache.kv is None and core.block_manager.block_manager.reclaim is None
    try:
        core = EngineCore(_config(checkpoint, state_checkpoint_memory=None, prefix_cache_backend="cpp"), model)
    except Exception as exc:  # no compiler for the extension here
        pytest.skip(f"the C++ radix tree did not build: {exc}")
    assert core.block_manager.memory == "slots"
