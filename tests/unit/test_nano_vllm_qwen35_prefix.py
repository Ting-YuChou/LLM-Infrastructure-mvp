"""The prefix cache of a hybrid model (Qwen3.5): state checkpoints.

Three layers: state_pool.StatePool's books (where checkpoints are taken, which
one a sequence starts from, who gives up a slot), the model copying a
sequence's states partway through a prefill step, and the engine core, where
a request that repeats or continues an earlier one's tokens starts from a
checkpoint and still produces an undisturbed greedy decode's tokens.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_qwen35 import PagedDriver, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.block_manager import BlockManager  # noqa: E402
from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.core import EngineCore, EngineRequest, load_model  # noqa: E402
from serving.nano_vllm.kernels.fla_gdn import GDN_FLA  # noqa: E402
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM, prefill_groups, prefill_waves  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.sequence import Sequence  # noqa: E402
from serving.nano_vllm.state_pool import StatePool  # noqa: E402

GREEDY = dict(temperature=0.0, top_p=1.0, top_k=-1)
BS = 4


# --- the pool's books --------------------------------------------------------


def _seq(tokens, max_tokens=4):
    return Sequence(list(tokens), SamplingOptions(max_tokens=max_tokens))


def _pool(num_blocks=64, slots=3, checkpoints=4, interval=0, **kwargs):
    Sequence.block_size = BS
    copies = []
    pool = StatePool(
        BlockManager(num_blocks=num_blocks, block_size=BS, enable_prefix_cache=True), slots, checkpoints, interval,
        copy_states=lambda src, dst: copies.append((list(src), list(dst))), **kwargs,
    )
    return pool, copies


def _prefill(pool, seq, chunk=None):
    """Admit ``seq`` and run its prompt through the pool as the scheduler and
    the model runner would, ``chunk`` tokens a step: the checkpoints each step
    took, as (tokens, slot)."""
    hits = pool.can_allocate(seq)
    assert hits >= 0
    pool.allocate(seq, hits)
    taken = []
    while seq.num_cached_tokens < seq.num_tokens:
        start = seq.num_cached_tokens
        end = min(seq.num_tokens, start + (chunk or seq.num_tokens))
        taken += pool.checkpoints_for_step(seq, start, end)
        seq.num_cached_tokens = end  # the scheduler's launched()
        pool.commit(seq, end)
    return hits, taken


def test_a_prompt_leaves_a_checkpoint_before_its_last_token():
    pool, copies = _pool()
    first = _seq(range(1, 19))  # 18 tokens: blocks of 4, the last whole block before token 17 ends at 16
    hits, taken = _prefill(pool, first)
    assert hits == 0 and taken == [(16, 3)] and first.state_slot == 0
    assert pool.num_state_checkpoints == 1 and not copies
    pool.deallocate(first)
    # The same tokens again: the tree's hit is four blocks, and a checkpoint is that deep.
    again = _seq(range(1, 19))
    hits, taken = _prefill(pool, again)
    assert hits == 4 and again.block_table[:4] == first_blocks(pool, again)
    assert copies == [([3], [again.state_slot])]
    assert taken == []  # it has that checkpoint already
    assert pool.stats_dict()["state_checkpoint_hits"] == 1
    assert pool.stats_dict()["prefix_hit_tokens"] == 16


def first_blocks(pool, seq):
    return pool.path_blocks(seq.radix_node)[:4]


def test_a_prompt_of_whole_blocks_keeps_its_last_block_to_compute():
    pool, _ = _pool()
    seq = _seq(range(1, 17))  # 16 tokens: the checkpoint is after 12
    assert _prefill(pool, seq)[1] == [(12, 3)]
    pool.deallocate(seq)
    assert _prefill(pool, _seq(range(1, 17)))[0] == 3


def test_a_longer_prompt_starts_from_the_shorter_ones_checkpoint():
    pool, copies = _pool()
    short = _seq(range(1, 19))
    _prefill(pool, short)
    pool.deallocate(short)
    longer = _seq(range(1, 40))  # the same 18 tokens and 21 more
    hits, taken = _prefill(pool, longer)
    # The tree holds four of its blocks (the short prompt's whole ones) and the checkpoint is there.
    assert hits == 4 and copies == [([3], [longer.state_slot])]
    assert taken == [(36, 4)]


def test_without_a_checkpoint_the_trees_blocks_are_computed_again():
    pool, copies = _pool(checkpoints=1)
    a = _seq(range(1, 19))
    _prefill(pool, a)
    pool.deallocate(a)
    other = _seq(range(100, 118))  # takes the only checkpoint slot
    _prefill(pool, other)
    pool.deallocate(other)
    assert pool.stats_dict()["state_checkpoints_evicted"] == 1
    again = _seq(range(1, 19))
    assert pool.block_manager.can_allocate(again) == 4  # the KV is still the tree's
    hits, taken = _prefill(pool, again)
    assert hits == 0 and not copies
    assert again.num_shared_blocks == 4  # computed again, then swapped for the tree's copies
    assert taken == [(16, 3)]  # the other prompt's checkpoint made room


def test_a_copy_with_every_slot_in_flight_is_left_out_and_counted():
    """One checkpoint slot and two prompts in one step: the first's copy takes
    the slot, the second's finds none free and is counted."""
    pool, _ = _pool(checkpoints=1)
    first, second = _seq(range(1, 19)), _seq(range(100, 118))
    for seq in (first, second):
        pool.allocate(seq, pool.can_allocate(seq))
    assert pool.checkpoints_for_step(first, 0, 18) == [(16, 3)]
    assert pool.checkpoints_for_step(second, 0, 18) == []
    stats = pool.stats_dict()
    assert stats["state_checkpoints_skipped_no_room"] == 1 and stats["state_checkpoints_skipped_no_staging"] == 0


def test_checkpoints_inside_a_long_prompt_and_where_prompts_part():
    pool, _ = _pool(checkpoints=8, interval=8)
    a = _seq(range(1, 31))  # 30 tokens
    assert _prefill(pool, a, chunk=11)[1] == [(8, 3), (16, 4), (24, 5), (28, 6)]
    pool.deallocate(a)
    # 22 tokens shared with it, then others: the tree gives 5 blocks, the deepest checkpoint inside is at 16.
    b = _seq([*range(1, 23), *range(200, 220)])
    hits, taken = _prefill(pool, b)
    assert hits == 4
    # Where the two prompts part (20), every 8 tokens, and before its last token (40).
    assert taken == [(20, 7), (24, 8), (32, 9), (40, 10)]
    pool.deallocate(b)
    c = _seq([*range(1, 23), *range(300, 320)])
    assert _prefill(pool, c)[0] == 5  # the third prompt with that prefix starts where they part


def test_a_released_sequence_takes_its_uncommitted_copies_with_it():
    pool, _ = _pool(checkpoints=2)
    seq = _seq(range(1, 19))
    pool.allocate(seq, pool.can_allocate(seq))
    assert pool.checkpoints_for_step(seq, 0, 18) == [(16, 3)]
    assert pool.stats_dict()["state_checkpoints_used"] == 1 and pool.num_state_checkpoints == 0
    pool.deallocate(seq)  # preempted or aborted before the step was committed
    assert pool.stats_dict()["state_checkpoints_used"] == 0 and pool.num_state_checkpoints == 0
    # Two sequences computing the same prefix: one copy.
    a, b = _seq(range(1, 19)), _seq(range(1, 19))
    pool.allocate(a, pool.can_allocate(a))
    pool.allocate(b, pool.can_allocate(b))
    assert pool.checkpoints_for_step(a, 0, 18) == [(16, 3)]
    assert pool.checkpoints_for_step(b, 0, 18) == []


def test_the_least_recently_used_checkpoint_gives_up_its_slot():
    pool, _ = _pool(checkpoints=2)
    prompts = [list(range(base, base + 18)) for base in (1, 100, 200)]
    for tokens in prompts[:2]:
        seq = _seq(tokens)
        _prefill(pool, seq)
        pool.deallocate(seq)
    seq = _seq(prompts[0])  # a hit: the first prompt's checkpoint is now the most recent
    assert _prefill(pool, seq)[0] == 4
    pool.deallocate(seq)
    seq = _seq(prompts[2])
    _prefill(pool, seq)
    pool.deallocate(seq)
    assert _prefill(pool, _seq(prompts[0]))[0] == 4
    assert _prefill(pool, _seq(prompts[1]))[0] == 0
    assert pool.reset_prefix_cache() >= 0 and pool.num_state_checkpoints == 0


def _through(pool, tokens):
    """One prompt through the pool and out again: the blocks it started from."""
    seq = _seq(tokens)
    hits, _ = _prefill(pool, seq)
    pool.deallocate(seq)
    return hits


def _held(pool, tokens):
    """The depths, in blocks, of the checkpoints the pool holds for a prompt's tokens."""
    seq = _seq(tokens)
    return [blocks for blocks in range(1, len(tokens) // BS + 1) if pool._find(seq, blocks) is not None]


def test_a_deeper_start_sends_the_unused_checkpoints_before_it_out_first():
    """A prompt of 34 tokens leaves checkpoints after 8, 16, 24 and 32. Once
    another prompt starts from the one after 24, the ones after 8 and 16 give
    their slots to the next new checkpoints, before an older prompt's."""
    for eviction, kept in (("reuse", [6]), ("lru", [4, 6])):
        pool, _ = _pool(checkpoints=6, interval=8, eviction=eviction)
        old = list(range(500, 510))  # two blocks and two tokens: one checkpoint, the oldest of all
        shared = list(range(1, 25))
        assert _through(pool, old) == 0 and _through(pool, shared + list(range(100, 110))) == 0
        assert _held(pool, shared) == [2, 4, 6]
        assert _through(pool, shared + list(range(200, 210))) == 6  # starts after 24 tokens; leaves one checkpoint
        # Six held: old's, 8, 16, 24, and the two prompts' last ones. Two more arrive.
        for base in (600, 700):
            assert _through(pool, list(range(base, base + 10))) == 0
        assert _held(pool, shared) == kept
        assert (_through(pool, old) == 2) == (eviction == "reuse")  # under lru the oldest went first


def test_a_checkpoint_sequences_start_from_is_not_sent_out_by_a_deeper_start():
    """Prompts that share 8 tokens start from the checkpoint after them; a
    prompt that starts deeper on the same tokens leaves that one alone."""
    pool, _ = _pool(checkpoints=6, interval=8)
    shared = list(range(1, 25))
    _through(pool, shared + list(range(100, 110)))
    assert _through(pool, shared[:8] + list(range(300, 310))) == 2  # the checkpoint after 8 is used
    assert _through(pool, shared + list(range(200, 210))) == 6
    for base in (600, 700):  # two new checkpoints: the unused one after 16 goes, and the oldest unused
        _through(pool, list(range(base, base + 10)))
    assert 2 in _held(pool, shared) and 4 not in _held(pool, shared)
    assert _through(pool, shared[:8] + list(range(400, 410))) == 2


def test_a_used_checkpoint_goes_round_once_more_and_only_once():
    used = list(range(1, 11))

    def pool_after(eviction, others):
        """Three slots: a prompt, the same prompt again (it starts from its
        checkpoint), then ``others`` prompts of their own, a checkpoint each."""
        pool, _ = _pool(checkpoints=3, eviction=eviction)
        assert _through(pool, used) == 0 and _through(pool, used) == 2
        for index in range(others):
            _through(pool, list(range(100 * (index + 1), 100 * (index + 1) + 10)))
        return pool

    # The third new checkpoint finds the used one at the head of the queue.
    assert _through(pool_after("lru", 3), used) == 0
    assert _through(pool_after("reuse", 3), used) == 2
    # Not started from again, it is at the head a second time two checkpoints later, and goes.
    assert _through(pool_after("reuse", 4), used) == 2
    assert _through(pool_after("reuse", 5), used) == 0


def test_prefixes_that_return_find_their_checkpoints():
    """W2b in small: eight prefixes of 32 tokens, each prompt with an end of
    its own. A prompt leaves five checkpoints and the next ones want one of
    them. Each prefix comes twice, then all of them again: 20 slots are
    enough when the checkpoints nobody wanted go first (16 are; one queue by
    last use needs 47)."""
    prefixes = [list(range(1000 * p, 1000 * p + 32)) for p in range(1, 9)]
    found = {}
    for eviction in ("lru", "reuse"):
        pool, _ = _pool(num_blocks=512, checkpoints=20, interval=8, eviction=eviction)
        ends = iter(range(50000, 90000, 10))

        def prompt(prefix):
            base = next(ends)
            return prefix + list(range(base, base + 6))

        for prefix in prefixes:
            assert _through(pool, prompt(prefix)) == 0 and _through(pool, prompt(prefix)) == 8
        found[eviction] = [_through(pool, prompt(prefix)) for prefix in prefixes]
    assert found == {"lru": [0] * 8, "reuse": [8] * 8}


def test_the_eviction_is_checked_and_reaches_the_pool():
    with pytest.raises(ValueError, match="eviction"):
        _pool(eviction="newest")
    with pytest.raises(ValueError, match="state_checkpoint_eviction"):
        NanoVLLMConfig(state_checkpoint_eviction="newest")
    assert NanoVLLMConfig().state_checkpoint_eviction == "reuse"
    assert _pool()[0].eviction == "reuse" and _pool(eviction="lru")[0].eviction == "lru"


def test_blocks_computed_again_need_room_of_their_own():
    pool, _ = _pool(num_blocks=9, checkpoints=1)
    a = _seq(range(1, 19))  # five blocks
    _prefill(pool, a)
    pool.deallocate(a)
    other = _seq(range(100, 106))  # evicts the checkpoint, holds two blocks
    _prefill(pool, other)
    again = _seq(range(1, 19))
    # The tree would give four of its five blocks, but without the checkpoint all five are its own.
    assert pool.block_manager.can_allocate(again) == 4
    assert pool.can_allocate(again) == 0
    held = _seq(range(300, 312))  # three more blocks in use
    pool.allocate(held, pool.can_allocate(held))
    assert pool.can_allocate(again) == -1


# --- the model: states copied partway through a step --------------------------


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_prefix") / "toy"
    write_toy_checkpoint(path)
    return NanoQwen35ForCausalLM.from_pretrained(path, device="cpu", dtype="float32")


def _ids(count, seed):
    return torch.randint(0, 40, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def _states(cache, slot):
    return [state[slot].clone() for state in (*cache.recurrent_states, *cache.conv_states)]


def test_prefill_groups_take_stretches(model):
    """Stretches that are not the rows after one another go as indexed blocks; adjacent equal ones as a span."""
    device = torch.device("cpu")
    groups = prefill_groups([4, 4], 0, device, starts=[10, 14])
    assert [group.span for group in groups] == [(10, 18)]
    groups = prefill_groups([4, 4], 0, device, starts=[10, 20])
    assert groups[0].span is None and groups[0].rows.tolist() == [10, 11, 12, 13, 20, 21, 22, 23]
    assert prefill_groups([5], 0, device, starts=[7])[0].span == (7, 12)
    # The default is the sequences one after the other, as before.
    assert [group.span for group in prefill_groups([1, 6, 6], 1, device)] == [(1, 13)]


def test_prefill_waves_cut_sequences_at_their_snapshots():
    slots = torch.tensor([9, 4, 2, 7])
    plan = prefill_waves(
        [1, 10, 6, 3], 1, slots, [True, False, True], [(1, 4, 20), (1, 8, 21), (2, 1, 22)], torch.device("cpu"),
        grouped=True,
    )
    first, second, third = plan.waves
    assert (first.starts.tolist(), first.lens.tolist()) == ([0, 10, 16], [4, 1, 3])
    assert (first.slots.tolist(), first.keep.tolist()) == ([4, 2, 7], [0, 1, 0])
    assert (first.copy_src.tolist(), first.copy_dst.tolist()) == ([4, 2], [20, 22])
    assert (second.starts.tolist(), second.lens.tolist(), second.keep.tolist()) == ([4, 11], [4, 5], [1, 1])
    assert (second.copy_src.tolist(), second.copy_dst.tolist()) == ([4], [21])
    assert (third.starts.tolist(), third.lens.tolist(), third.slots.tolist()) == ([8], [2], [4])
    assert third.copy_src is None and third.copy_dst is None
    # The groups' rows are the whole batch's: one decode row comes first.
    assert sorted(row for group in first.groups for row in _rows(group)) == [1, 2, 3, 4, 11, 17, 18, 19]
    assert (plan.conv_starts.tolist(), plan.conv_lens.tolist()) == ([0, 0, 10], [4, 8, 1])
    assert (plan.conv_slots.tolist(), plan.conv_keep.tolist(), plan.conv_src.tolist()) == ([20, 21, 22], [0, 0, 1], [4, 4, 2])
    for bad in ([(0, 1, 20)], [(1, 10, 20)], [(1, 0, 20)], [(1, 4, 20), (1, 4, 21)]):
        with pytest.raises(ValueError, match="snapshot"):
            prefill_waves([1, 10, 6, 3], 1, slots, [True, False, True], bad, torch.device("cpu"))


def _rows(group):
    return range(*group.span) if group.span is not None else group.rows.tolist()


def test_a_step_copies_states_partway_through_its_prompts(model):
    """Snapshots in a mixed step: a sequence that starts here (two of them,
    one fewer tokens in than the convolution is wide), one that continues an
    earlier step (one token in), beside a decode row and a sequence without
    any. Each snapshot slot holds the states a step that stops there leaves,
    and the step's logits are the ones without snapshots."""
    prompts = {slot: _ids(count, seed=slot) for slot, count in ((0, 9), (1, 27), (2, 19), (3, 12))}
    rows = [(0, prompts[0][8:9]), (1, prompts[1]), (2, prompts[2][5:]), (3, prompts[3])]
    snapshots = [(1, 2, 5), (1, 17, 6), (2, 1, 7)]

    def start():
        driver = PagedDriver(model, num_blocks=64, num_state_slots=8, block_size=BS)
        driver.step([(0, prompts[0][:8]), (2, prompts[2][:5])])
        return driver

    cut = start()
    logits = cut.step(rows, snapshots=snapshots)
    whole = start()
    torch.testing.assert_close(logits, whole.step(rows), atol=2e-5, rtol=2e-5)
    for slot in range(4):  # the sequences' own states are the step's, with or without snapshots
        for got, want in zip(_states(cut.cache, slot), _states(whole.cache, slot)):
            torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
    # A step that ends where a snapshot is taken leaves those states in the sequence's slot.
    for row, tokens, slot in snapshots:
        stopped = start()
        source, ids = rows[row]
        stopped.step([(source, ids[:tokens])])
        for got, want in zip(_states(cut.cache, slot), _states(stopped.cache, source)):
            torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
    assert all(bool(state.abs().sum() > 0) for state in _states(cut.cache, 7))


def test_a_sequence_started_from_a_snapshot_continues_the_prompt(model):
    """The states a snapshot holds and the KV of the tokens before it are
    what a sequence needs to go on from there: its logits are the whole
    prompt's."""
    prompt = _ids(26, seed=5)
    driver = PagedDriver(model, num_blocks=64, num_state_slots=4, block_size=BS)
    logits = driver.step([(0, prompt)], snapshots=[(0, 16, 3)])
    driver.cache.copy_states([3], [1])
    # Slot 1 shares the first 16 tokens' blocks and goes on with blocks of its own.
    driver.tables[1] = driver.tables[0][:4]
    driver.lengths[1] = 16
    torch.testing.assert_close(driver.step([(1, prompt[16:])]), logits[16:], atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="none in both"):
        driver.cache.copy_states([1, 2], [2, 3])
    with pytest.raises(ValueError, match="as many"):
        driver.cache.copy_states([1], [2, 3])


def test_snapshots_reach_the_prefill_kernels_wrapper(model, monkeypatch):
    """With a checked build the model hands the step's waves to
    kernels/gdn_prefill.py's gdn_prefill (``snapshots``), and leaves the
    argument out of a step without any."""
    seen = []

    def stand_in(proj, conv_states, recurrent_states, *args, out=None, block_v=None, num_warps=None, **kwargs):
        seen.append(kwargs.get("snapshots"))
        out.zero_()
        return out

    monkeypatch.setattr(model, "gdn_prefill_build", (16, 2))
    monkeypatch.setattr(model, "gdn_prefill_backend", "triton")
    monkeypatch.setattr(qwen35, "gdn_prefill", stand_in)
    driver = PagedDriver(model, num_blocks=64, num_state_slots=4, block_size=BS)
    driver.step([(0, _ids(9, seed=1))])
    assert seen and all(snapshots is None for snapshots in seen)
    seen.clear()
    driver.step([(1, _ids(9, seed=2))], snapshots=[(0, 4, 3)])
    layers = len(model.config.linear_layers)
    assert len(seen) == layers and all(snapshots is seen[0] for snapshots in seen)
    assert [wave.lens.tolist() for wave in seen[0].waves] == [[4], [5]]
    assert seen[0].waves[0].groups == ()  # the kernels take the stretches as they are


def test_the_chunked_rule_gets_each_stretchs_phase(model, monkeypatch):
    """With a checked build of kernels/gdn_chunk.py and NANO_GDN_CHUNK's
    threshold met, the model asks gdn_prefill for the chunked rule and gives
    it each sequence's phase (its first position here mod 64) and the most
    chunks one spans; with snapshots each wave's stretches carry theirs.
    Below the threshold the argument stays out."""
    seen = []

    def stand_in(proj, conv_states, recurrent_states, *args, out=None, block_v=None, num_warps=None, **kwargs):
        seen.append(kwargs)
        out.zero_()
        return out

    build = (32, 4, 4, "tf32", 1)
    monkeypatch.setattr(model, "gdn_prefill_build", (16, 2))
    monkeypatch.setattr(model, "gdn_prefill_backend", "triton")
    monkeypatch.setattr(model, "gdn_chunk_build", build)
    monkeypatch.setattr(model, "gdn_chunk_min_tokens", 0)
    monkeypatch.setattr(qwen35, "gdn_prefill", stand_in)
    driver = PagedDriver(model, num_blocks=64, num_state_slots=4, block_size=BS)
    layers = len(model.config.linear_layers)

    driver.step([(0, _ids(9, seed=1)), (1, _ids(5, seed=2))])
    assert len(seen) == layers and all(k["chunk"] == build for k in seen)
    assert (seen[0]["phases"].tolist(), seen[0]["max_chunks"]) == ([0, 0], 1)
    seen.clear()
    driver.step([(0, _ids(70, seed=3)), (1, _ids(3, seed=4))])  # from positions 9 and 5
    assert (seen[0]["phases"].tolist(), seen[0]["max_chunks"]) == ([9, 5], 2)
    seen.clear()
    driver.step([(2, _ids(9, seed=5))], snapshots=[(0, 4, 3)])
    waves = seen[0]["snapshots"].waves
    assert [(wave.phases.tolist(), wave.max_chunks) for wave in waves] == [([0], 1), ([4], 1)]
    seen.clear()
    # FLA's kernels: the plan of the step's stretches (and each wave's), chunks from each one's first token.
    monkeypatch.setattr(model, "gdn_chunk_build", GDN_FLA)
    driver.step([(0, _ids(70, seed=7)), (1, _ids(3, seed=8))])
    assert all(k["chunk"] == GDN_FLA for k in seen)
    pairs, offsets, chunks = seen[0]["fla_plan"]
    assert (pairs.view(-1, 2).tolist(), offsets.tolist(), chunks) == ([[0, 0], [0, 1], [1, 0]], [0, 2, 3], 3)
    seen.clear()
    driver.step([(3, _ids(9, seed=9))], snapshots=[(0, 4, 2)])
    waves = seen[0]["snapshots"].waves
    assert [(w.fla_plan[0].tolist(), w.fla_plan[1].tolist(), w.fla_plan[2]) for w in waves] == [
        ([0, 0], [0, 1], 1), ([0, 0], [0, 1], 1)
    ]
    seen.clear()
    monkeypatch.setattr(model, "gdn_chunk_min_tokens", 10)  # a step of 4 prompt tokens stays token by token
    driver.step([(0, _ids(4, seed=6))])
    assert seen and all("chunk" not in k for k in seen)


# --- the engine --------------------------------------------------------------


def _config(path, **overrides):
    # Checkpoint slots of their own (Qwen3.5 keeps them in KV blocks unless set:
    # test_nano_vllm_qwen35_checkpoint_blocks.py).
    settings = dict(
        model_name=str(path), device="cpu", kvcache_block_size=BS, num_kvcache_blocks=96, max_num_seqs=4,
        max_num_batched_tokens=16, max_model_len=256, attention_backend="torch", linear_backend="torch",
        eager_load=False, num_state_checkpoints=6, state_checkpoint_interval=0, state_checkpoint_memory="slots",
    )
    return NanoVLLMConfig(**{**settings, **overrides})


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_prefix_engine") / "toy"
    write_toy_checkpoint(path)
    return path


def _greedy(model, prompt, max_tokens):
    cache = model.new_cache(1, len(prompt) + max_tokens)
    logits = model.forward(torch.tensor([prompt]), cache)
    tokens = []
    for step in range(max_tokens):
        tokens.append(int(logits[0, -1].argmax()))
        if step + 1 < max_tokens:
            logits = model.forward(torch.tensor([[tokens[-1]]]), cache, start_pos=len(prompt) + step)
    return tokens


def _run(core, prompts, max_tokens, first_id=0):
    tokens = {first_id + index: [] for index in range(len(prompts))}
    for index, prompt in enumerate(prompts):
        core.add_request(EngineRequest(first_id + index, prompt, SamplingOptions(max_tokens=max_tokens, **GREEDY)))
    steps = 0
    while core.has_work():
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
        steps += 1
        assert steps < 3000, "the engine stopped making progress"
    return [tokens[first_id + index] for index in range(len(prompts))]


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("budget", [16, 64])
def test_a_repeated_prompt_starts_from_a_checkpoint(checkpoint, async_scheduling, budget):
    """The same prompts twice, the second time alone and together: every
    request's tokens are the static path's, and the repeats compute only
    what follows their checkpoints (budget 16: prompts in chunks, so
    checkpoints are taken inside and at the end of steps)."""
    config = _config(checkpoint, async_scheduling=async_scheduling, max_num_batched_tokens=budget)
    model = load_model(config)
    core = EngineCore(config, model)
    assert core.block_manager.enable_prefix_cache and core.stats()["state_checkpoints"] == 6
    assert core.paged_cache.num_state_slots == 4 + 6
    prompts = [_ids(count, seed=20 + count) for count in (23, 9, 34)]
    expected = [_greedy(model, prompt, 6) for prompt in prompts]
    assert _run(core, prompts, 6) == expected
    stats = core.stats()
    assert stats["prefix_hit_tokens"] == 0 and stats["state_checkpoints_written"] == 3
    assert _run(core, prompts[:1], 6, first_id=10) == expected[:1]
    assert core.stats()["prefix_hit_tokens"] == 20  # 23 tokens: the checkpoint after 20
    assert _run(core, prompts, 6, first_id=20) == expected
    stats = core.stats()
    assert stats["prefix_hit_tokens"] == 20 + 20 + 8 + 32
    assert stats["state_checkpoint_hits"] == 4 and stats["state_checkpoints_written"] == 3
    assert stats["state_slots_used"] == 0


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_prompts_that_share_a_prefix_and_turns_of_a_conversation(checkpoint, backend):
    """Prompts with a common start and different ends, and a prompt that
    continues an earlier request's prompt and answer: both radix tree
    backends, since the checkpoints only use their interface."""
    if backend == "cpp":
        pytest.importorskip("nanobind")
    config = _config(checkpoint, prefix_cache_backend=backend, state_checkpoint_interval=8, num_state_checkpoints=12)
    model = load_model(config)
    try:
        core = EngineCore(config, model)
    except Exception as exc:  # no compiler for the extension here
        if backend == "cpp":
            pytest.skip(f"the C++ radix tree did not build: {exc}")
        raise
    shared = _ids(21, seed=7)
    prompts = [shared + _ids(count, seed=40 + count) for count in (6, 11, 9)]
    for index, prompt in enumerate(prompts):
        assert _run(core, [prompt], 5, first_id=index) == [_greedy(model, prompt, 5)]
    # The first leaves checkpoints at 8, 16 (every 8) and 24; the second finds the one at 16 inside the
    # 20 tokens of blocks they share and leaves one where they part; the third starts there.
    assert core.stats()["prefix_hit_tokens"] == 16 + 20
    answer = _greedy(model, prompts[0], 5)
    turn = prompts[0] + answer + _ids(7, seed=9)
    assert _run(core, [turn], 5, first_id=10) == [_greedy(model, turn, 5)]
    # Its first 27 tokens are the first request's prompt: the checkpoint before that prompt's last token.
    assert core.stats()["prefix_hit_tokens"] == 16 + 20 + 24


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_preemption_under_pressure_keeps_the_tokens(checkpoint, async_scheduling):
    """Too few KV blocks for every request's whole length: decodes preempt,
    the victims' blocks and uncommitted copies are released, and whatever
    the cache still holds when they come back, their tokens are right."""
    config = _config(
        checkpoint, num_kvcache_blocks=24, max_num_batched_tokens=64, async_scheduling=async_scheduling,
        scheduling="mixed",
    )
    model = load_model(config)
    core = EngineCore(config, model)
    preempted = []
    preempt = core.scheduler.preempt
    core.scheduler.preempt = lambda seq: (preempted.append(seq.seq_id), preempt(seq))[1]
    prompts = [_ids(count, seed=60 + count) for count in (18, 22, 19)]
    assert _run(core, prompts, 20) == [_greedy(model, prompt, 20) for prompt in prompts]
    assert preempted
    stats = core.stats()
    assert stats["state_slots_used"] == 0
    assert stats["state_checkpoints_used"] == core.block_manager.num_state_checkpoints <= 6


def test_a_preempted_sequence_comes_back_through_its_checkpoint(checkpoint):
    """Preempted while decoding with room to spare: its prompt's blocks are
    still the tree's, so it starts again from its own checkpoint."""
    config = _config(checkpoint, max_num_batched_tokens=64, async_scheduling=False)
    model = load_model(config)
    core = EngineCore(config, model)
    prompt = _ids(23, seed=70)
    core.add_request(EngineRequest(0, prompt, SamplingOptions(max_tokens=12, **GREEDY)))
    tokens = []
    for step in range(200):
        if step == 5:
            victim = core.scheduler.running[0]
            core.scheduler.running.remove(victim)
            core.scheduler.preempt(victim)
        tokens += [output.token_id for output in core.step() if output.token_id is not None]
        if not core.has_work():
            break
    assert tokens == _greedy(model, prompt, 12)
    stats = core.stats()
    # 23 prompt tokens: the checkpoint after 20. The tokens decoded since have blocks in the tree but no state.
    assert stats["recompute_hit_tokens"] == 20 and stats["state_checkpoint_hits"] == 1


def test_checkpoints_are_sized_with_the_engine(checkpoint):
    config = _config(checkpoint, num_state_checkpoints=None)
    core = EngineCore(config, load_model(config))
    assert config.num_state_checkpoints == config.max_num_seqs == core.block_manager.num_checkpoints
    with pytest.raises(ValueError, match="num_state_checkpoints"):
        _config(checkpoint, num_state_checkpoints=-1)
    with pytest.raises(ValueError, match="state_checkpoint_fraction"):
        _config(checkpoint, state_checkpoint_fraction=1.0)
    with pytest.raises(ValueError, match="state_checkpoint_interval"):
        _config(checkpoint, state_checkpoint_interval=-8)
    # The interval is whole blocks.
    assert StatePool(BlockManager(8, BS, enable_prefix_cache=True), 1, 1, checkpoint_interval=6).checkpoint_interval == 8


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("interval", [0, 16])
def test_prompts_sharing_a_steps_budget_give_the_same_tokens(checkpoint, async_scheduling, interval):
    """share_prefill_budget: long prompts advance side by side in half-budget
    chunks (cut anywhere, checkpoints inside them included) with short ones
    beside them; every request's tokens are the static path's, and a repeat
    still starts from its checkpoint."""
    config = _config(
        checkpoint, async_scheduling=async_scheduling, share_prefill_budget=True, state_checkpoint_interval=interval,
        num_state_checkpoints=12,
    )
    model = load_model(config)
    core = EngineCore(config, model)
    assert core.scheduler.share_prefill_budget
    prompts = [_ids(count, seed=40 + count) for count in (61, 7, 45, 13, 50)]
    expected = [_greedy(model, prompt, 6) for prompt in prompts]
    assert _run(core, prompts, 6) == expected
    assert core.stats()["prefix_hit_tokens"] == 0
    assert _run(core, prompts, 6, first_id=10) == expected
    stats = core.stats()
    assert stats["prefix_hit_tokens"] == 60 + 4 + 44 + 12 + 48  # each prompt's last checkpoint
    assert stats["state_slots_used"] == 0
