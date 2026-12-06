import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from serving.nano_vllm.block_manager import BlockManager  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.scheduler import Scheduler  # noqa: E402
from serving.nano_vllm.sequence import Sequence, SequenceStatus  # noqa: E402


def _seq(tokens, max_tokens=2, block_size=4):
    Sequence.block_size = block_size
    return Sequence(tokens, SamplingOptions(max_tokens=max_tokens), eos_token_id=99)


def test_block_manager_allocates_releases_and_reuses_prefix_cache():
    manager = BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=True)
    seq = _seq([1, 2, 3, 4, 5])

    cached = manager.can_allocate(seq)
    manager.allocate(seq, cached)
    seq.num_scheduled_tokens = 5
    manager.commit(seq)

    assert cached == 0
    assert len(seq.block_table) == 2
    first_block = seq.block_table[0]
    manager.deallocate(seq)

    clone = _seq([1, 2, 3, 4, 9])
    cached_clone = manager.can_allocate(clone)
    manager.allocate(clone, cached_clone)

    assert cached_clone == 1
    assert clone.block_table[0] == first_block
    assert manager.num_cached_blocks == 0  # the hit is locked by clone again


def test_scheduler_chunked_prefill_and_decode_batching():
    manager = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=4, max_num_batched_tokens=3)
    seq = _seq([1, 2, 3, 4, 5])
    scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()

    assert is_prefill is True
    assert scheduled == [seq]
    assert seq.num_scheduled_tokens == 3
    scheduler.postprocess(scheduled, [7], is_prefill)
    assert seq.status == SequenceStatus.WAITING

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True
    assert seq.num_scheduled_tokens == 2
    scheduler.postprocess(scheduled, [8], is_prefill)
    assert seq.status == SequenceStatus.RUNNING
    assert seq.completion_token_ids == [8]

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is False
    assert scheduled == [seq]
    assert seq.num_scheduled_tokens == 1


def test_scheduler_rejects_sequence_that_can_never_fit_in_kv_cache():
    # Previously this sequence was admitted and then preempted forever
    # (prompt + max_tokens = 6 slots, but the cache holds 1 block * 2 slots).
    manager = BlockManager(num_blocks=1, block_size=2, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=1, max_num_batched_tokens=4)
    seq = _seq([1, 2], max_tokens=4, block_size=2)

    with pytest.raises(ValueError, match="KV cache"):
        scheduler.add(seq)
    assert scheduler.is_finished()


def test_scheduler_preempts_youngest_when_decode_needs_block_without_capacity():
    manager = BlockManager(num_blocks=2, block_size=2, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=2, max_num_batched_tokens=4)
    older = _seq([1, 2], max_tokens=2, block_size=2)
    younger = _seq([3, 4], max_tokens=2, block_size=2)
    scheduler.add(older)
    scheduler.add(younger)
    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True and scheduled == [older, younger]
    scheduler.postprocess(scheduled, [5, 6], is_prefill)
    assert manager.num_free_blocks == 0

    # Both need a new block for decode; only the older one can get it.
    scheduled, is_prefill = scheduler.schedule()

    assert is_prefill is False
    assert scheduled == [older]
    assert younger.status == SequenceStatus.WAITING
    assert younger.block_table == []
    assert list(scheduler.waiting) == [younger]
    assert scheduler.num_preemptions == 1


def _tree(node):
    return [
        (child.key, list(child.blocks), child.lock_ref, _tree(child))
        for child in node.children.values()
    ]


def _blocks_snapshot(manager):
    return (
        list(manager.free_block_ids),
        manager.num_cached_blocks,
        manager.stats_dict(),
        _tree(manager.root),
    )


def _fill_prefix_cache(manager):
    """Leave blocks 0/1 cached in the tree for tokens 1..8 but unlocked."""
    cached = _seq([1, 2, 3, 4, 5, 6, 7, 8, 9])
    manager.allocate(cached, manager.can_allocate(cached))
    cached.num_scheduled_tokens = cached.num_tokens
    manager.commit(cached)
    manager.deallocate(cached)
    other = _seq([50])
    manager.allocate(other, manager.can_allocate(other))
    return other


def test_can_allocate_counts_free_listed_prefix_hits():
    manager = BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=True)
    _fill_prefix_cache(manager)
    assert manager.num_free_blocks == 3
    # 2 prefix hits that still sit in the free list + 2 fresh blocks = 4 > 3.
    seq = _seq([1, 2, 3, 4, 5, 6, 7, 8, 40, 41, 42, 43, 44])

    assert manager.can_allocate(seq) == -1

    fits = _seq([1, 2, 3, 4, 5, 6, 7, 8, 40])
    assert manager.can_allocate(fits) == 2
    manager.allocate(fits, 2)
    assert manager.num_free_blocks == 0


def test_allocate_failure_leaves_block_manager_unchanged():
    manager = BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=True)
    _fill_prefix_cache(manager)
    before = _blocks_snapshot(manager)
    seq = _seq([1, 2, 3, 4, 5, 6, 7, 8, 40, 41, 42, 43, 44])

    with pytest.raises(RuntimeError):
        manager.allocate(seq, 2)

    assert seq.block_table == []
    assert _blocks_snapshot(manager) == before


def test_scheduler_enforces_max_num_seqs_across_steps():
    manager = BlockManager(num_blocks=16, block_size=4, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=2, max_num_batched_tokens=64)
    seqs = [_seq([index + 1], max_tokens=4) for index in range(3)]
    for seq in seqs:
        scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True and scheduled == seqs[:2]
    scheduler.postprocess(scheduled, [7, 7], is_prefill)

    # The third request must wait: two sequences are already running.
    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is False
    assert scheduled == seqs[:2]
    assert len(scheduler.running) == 2
    assert seqs[2].block_table == []

    scheduler.abort(seqs[0])
    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill is True and scheduled == [seqs[2]]


def test_decode_scheduling_is_round_robin_under_token_budget():
    manager = BlockManager(num_blocks=16, block_size=4, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=3, max_num_batched_tokens=2)
    seqs = [_seq([index + 1], max_tokens=8) for index in range(3)]
    for seq in seqs:
        scheduler.add(seq)
    while scheduler.waiting:
        scheduled, is_prefill = scheduler.schedule()
        assert is_prefill is True
        scheduler.postprocess(scheduled, [7] * len(scheduled), is_prefill)

    counts = {seq.seq_id: 0 for seq in seqs}
    for _ in range(3):
        scheduled, is_prefill = scheduler.schedule()
        assert is_prefill is False and len(scheduled) == 2
        for seq in scheduled:
            counts[seq.seq_id] += 1
        scheduler.postprocess(scheduled, [7] * len(scheduled), is_prefill)

    assert sorted(counts.values()) == [2, 2, 2]


def test_decode_allocates_a_block_per_token_when_block_size_is_one():
    manager = BlockManager(num_blocks=4, block_size=1, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=1, max_num_batched_tokens=4)
    seq = _seq([1, 2], max_tokens=2, block_size=1)
    scheduler.add(seq)
    scheduled, is_prefill = scheduler.schedule()
    scheduler.postprocess(scheduled, [3], is_prefill)

    scheduled, is_prefill = scheduler.schedule()

    assert scheduled == [seq] and is_prefill is False
    assert len(seq.block_table) == 3
    assert manager.slot_for_position(seq, 2) == seq.block_table[2]


def test_postprocess_reports_only_appended_tokens():
    manager = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=4, max_num_batched_tokens=3)
    seq = _seq([1, 2, 3, 4])  # 3-token chunk leaves exactly one prompt token
    scheduler.add(seq)

    scheduled, is_prefill = scheduler.schedule()
    assert scheduler.postprocess(scheduled, [7], is_prefill) == []
    assert seq.completion_token_ids == []

    scheduled, is_prefill = scheduler.schedule()
    assert scheduler.postprocess(scheduled, [8], is_prefill) == [(seq, 8)]
    assert seq.completion_token_ids == [8]


def test_scheduler_abort_frees_blocks_and_dequeues():
    manager = BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=2, max_num_batched_tokens=8)
    seq = _seq([1, 2, 3])
    scheduler.add(seq)
    scheduler.schedule()

    scheduler.abort(seq)

    assert seq.status == SequenceStatus.FINISHED
    assert seq.finish_reason == "abort"
    assert manager.num_free_blocks == 4
    assert scheduler.is_finished()


def test_sequence_finish_reasons_cover_eos_lists_stop_ids_and_length():
    Sequence.block_size = 4
    seq = Sequence(
        [1],
        SamplingOptions(max_tokens=3, stop_token_ids=[42]),
        eos_token_id=[128001, 128009],
    )
    seq.append_token(128009)
    assert seq.should_finish(128009) and seq.finish_reason == "stop"

    seq = Sequence([1], SamplingOptions(max_tokens=3, stop_token_ids=[42]))
    seq.append_token(42)
    assert seq.should_finish(42) and seq.finish_reason == "stop"

    seq = Sequence([1], SamplingOptions(max_tokens=1), eos_token_id=[5])
    seq.append_token(4)
    assert seq.should_finish(4) and seq.finish_reason == "length"


def test_mixed_policy_decodes_first_and_fills_the_budget_with_prefill_chunks():
    manager = BlockManager(num_blocks=16, block_size=4, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=4, max_num_batched_tokens=6, policy="mixed")
    a = _seq([1, 2, 3], max_tokens=8)
    scheduler.add(a)
    scheduled, has_prefill = scheduler.schedule()
    assert scheduled == [a] and has_prefill
    scheduler.postprocess(scheduled, [7])

    b = _seq([10, 11, 12, 13, 14, 15, 16, 17], max_tokens=8)
    scheduler.add(b)
    scheduled, has_prefill = scheduler.schedule()
    # a decodes (1 token); b gets the other 5 tokens of the budget.
    assert scheduled == [a, b] and has_prefill
    assert (a.is_prefill, a.num_scheduled_tokens) == (False, 1)
    assert (b.is_prefill, b.num_scheduled_tokens) == (True, 5)
    assert scheduler.postprocess(scheduled, [8, 99]) == [(a, 8)]  # b's chunk samples nothing

    scheduled, has_prefill = scheduler.schedule()
    assert scheduled == [a, b] and has_prefill and b.num_scheduled_tokens == 3
    assert scheduler.postprocess(scheduled, [9, 20]) == [(a, 9), (b, 20)]

    scheduled, has_prefill = scheduler.schedule()
    assert scheduled == [a, b] and not has_prefill


@pytest.mark.parametrize("policy", ["mixed", "prefill_first"])
def test_fill_prefill_budget_cuts_the_last_prompt_instead_of_stopping(policy):
    def steps(fill):
        manager = BlockManager(num_blocks=16, block_size=4, enable_prefix_cache=False)
        scheduler = Scheduler(
            manager, max_num_seqs=4, max_num_batched_tokens=8, policy=policy,
            fill_prefill_budget=fill,
        )
        a, b, c = _seq([1] * 5, max_tokens=4), _seq([2] * 6, max_tokens=4), _seq([3] * 2, max_tokens=4)
        for seq in (a, b, c):
            scheduler.add(seq)
        scheduled, _ = scheduler.schedule()
        first = [(seq, seq.num_scheduled_tokens) for seq in scheduled]
        appended = scheduler.postprocess(scheduled, [7] * len(scheduled))
        return first, appended, scheduler, (a, b, c)

    first, appended, scheduler, (a, b, c) = steps(fill=False)
    assert first == [(a, 5)]  # b's 6 tokens do not fit in the 3 left: the step stops
    assert list(scheduler.waiting) == [b, c] and not b.block_table

    first, appended, scheduler, (a, b, c) = steps(fill=True)
    assert first == [(a, 5), (b, 3)]  # b's first 3 tokens use up the budget
    assert appended == [(a, 7)]  # b's partial chunk samples nothing
    assert list(scheduler.waiting) == [b, c] and b.num_cached_tokens == 3

    scheduled, has_prefill = scheduler.schedule()
    assert has_prefill
    rows = [(seq, seq.is_prefill, seq.num_scheduled_tokens) for seq in scheduled]
    if policy == "mixed":  # a decodes, b finishes its prompt, c fits whole
        assert rows == [(a, False, 1), (b, True, 3), (c, True, 2)]
    else:  # prefill steps stall a; b finishes, c fits whole
        assert rows == [(b, True, 3), (c, True, 2)]
    assert scheduler.postprocess(scheduled, [8] * len(scheduled))[-2:] == [(b, 8), (c, 8)]
    assert not scheduler.waiting


def test_decode_frees_a_partial_prefill_before_preempting_running_sequences():
    manager = BlockManager(num_blocks=5, block_size=2, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=2, max_num_batched_tokens=3, policy="mixed")
    a = _seq([1, 2], max_tokens=8, block_size=2)
    scheduler.add(a)
    scheduler.postprocess(scheduler.schedule()[0], [3])  # a: 3 tokens, 2 blocks at decode
    b = _seq([4, 5, 6, 7, 8, 9], max_tokens=2, block_size=2)
    scheduler.add(b)
    scheduler.postprocess(scheduler.schedule()[0], [10, 0])  # b admitted: 3 blocks, none free
    scheduler.postprocess(scheduler.schedule()[0], [11, 0])  # a now has 5 tokens
    assert manager.num_free_blocks == 0 and b.block_table

    scheduled, _ = scheduler.schedule()  # a needs a third block

    assert scheduled == [a] and a.status == SequenceStatus.RUNNING
    assert b.block_table == [] and b.num_cached_tokens == 0
    assert list(scheduler.waiting) == [b]


def _shared(budget=8, policy="mixed", **kwargs):
    manager = BlockManager(num_blocks=32, block_size=4, enable_prefix_cache=False)
    return Scheduler(
        manager, max_num_seqs=4, max_num_batched_tokens=budget, policy=policy, fill_prefill_budget=True,
        share_prefill_budget=True, **kwargs,
    )


def _chunks(scheduler):
    scheduled, _ = scheduler.schedule()
    chunks = [(seq.seq_id, seq.is_prefill, seq.num_scheduled_tokens) for seq in scheduled]
    scheduler.postprocess(scheduled, [7] * len(scheduled))
    return chunks


def test_a_long_first_prompt_shares_the_step_with_the_prompts_behind_it():
    scheduler = _shared()
    a, b, c = _seq([1] * 20), _seq([2] * 3), _seq([3] * 10)
    for seq in (a, b, c):
        scheduler.add(seq)
    # Half for a; b whole; c's first token uses the budget up.
    assert _chunks(scheduler) == [(a.seq_id, True, 4), (b.seq_id, True, 3), (c.seq_id, True, 1)]
    # b decodes; a takes half of the 7 left, c the rest.
    assert _chunks(scheduler) == [(b.seq_id, False, 1), (a.seq_id, True, 3), (c.seq_id, True, 4)]
    assert (a.num_cached_tokens, c.num_cached_tokens) == (7, 5)


def test_a_prompt_with_nothing_behind_it_takes_the_whole_budget():
    scheduler = _shared()
    a = _seq([1] * 20)
    scheduler.add(a)
    assert _chunks(scheduler) == [(a.seq_id, True, 8)]
    # A short first prompt is not cut either.
    scheduler = _shared()
    a, b = _seq([1] * 4), _seq([2] * 20)
    scheduler.add(a)
    scheduler.add(b)
    assert _chunks(scheduler) == [(a.seq_id, True, 4), (b.seq_id, True, 4)]


def test_what_the_prompts_behind_leave_goes_back_to_the_first():
    scheduler = _shared()
    a, b = _seq([1] * 20), _seq([2] * 2)
    scheduler.add(a)
    scheduler.add(b)
    assert _chunks(scheduler) == [(a.seq_id, True, 6), (b.seq_id, True, 2)]
    assert list(scheduler.waiting) == [a] and a.num_cached_tokens == 6

    # The part that comes back may finish the first prompt: it then runs, and samples.
    scheduler = _shared()
    a, b = _seq([1] * 9), _seq([2] * 1)
    scheduler.add(a)
    scheduler.add(b)
    assert _chunks(scheduler) == [(a.seq_id, True, 7), (b.seq_id, True, 1)]
    c = _seq([3] * 1)
    scheduler.add(c)
    scheduled, has_prefill = scheduler.schedule()  # b decodes: 7 left, a's last 2 fit whole
    assert has_prefill and [(seq, seq.num_scheduled_tokens) for seq in scheduled] == [(b, 1), (a, 2), (c, 1)]
    scheduler.postprocess(scheduled, [7, 7, 7])
    scheduler = _shared(budget=8)
    a, b = _seq([1] * 6), _seq([2] * 1)
    scheduler.add(a)
    scheduler.add(b)
    scheduled, has_prefill = scheduler.schedule()  # a fits in the budget: not cut
    assert has_prefill and [(seq, seq.num_scheduled_tokens) for seq in scheduled] == [(a, 6), (b, 1)]
    assert not scheduler.waiting and a.status == b.status == SequenceStatus.RUNNING
    assert scheduler.postprocess(scheduled, [8, 9]) == [(a, 8), (b, 9)]


def test_a_prompt_that_cannot_be_admitted_leaves_the_first_its_budget():
    """The one behind has no room (max_num_seqs): nothing is given up for it."""
    manager = BlockManager(num_blocks=32, block_size=4, enable_prefix_cache=False)
    scheduler = Scheduler(
        manager, max_num_seqs=1, max_num_batched_tokens=8, policy="mixed", fill_prefill_budget=True,
        share_prefill_budget=True,
    )
    a, b = _seq([1] * 20), _seq([2] * 3)
    scheduler.add(a)
    scheduler.add(b)
    assert _chunks(scheduler) == [(a.seq_id, True, 8)]


def test_sharing_is_off_by_default():
    manager = BlockManager(num_blocks=32, block_size=4, enable_prefix_cache=False)
    scheduler = Scheduler(manager, max_num_seqs=4, max_num_batched_tokens=8, policy="mixed", fill_prefill_budget=True)
    a, b = _seq([1] * 20), _seq([2] * 3)
    scheduler.add(a)
    scheduler.add(b)
    assert _chunks(scheduler) == [(a.seq_id, True, 8)]


def _backlog(threshold, big, policy="mixed"):
    manager = BlockManager(num_blocks=64, block_size=4, enable_prefix_cache=False)
    return Scheduler(
        manager, max_num_seqs=8, max_num_batched_tokens=8, policy=policy, fill_prefill_budget=True,
        backlog_prefill_tokens=threshold, backlog_max_num_batched_tokens=big,
    )


@pytest.mark.parametrize("policy", ["mixed", "prefill_first"])
def test_a_backlog_of_prompts_gets_the_larger_budget_until_it_shrinks(policy):
    """NanoVLLMConfig.backlog_prefill_tokens: 30 prompt tokens waiting (>= 24)
    take steps of 20; once fewer than 24 are left, steps of 8 again."""
    scheduler = _backlog(24, 20, policy)
    for _ in range(3):
        scheduler.add(_seq([1] * 10, max_tokens=8))
    first = _chunks(scheduler)
    assert sum(n for _, prefill, n in first if prefill) == 20 and scheduler.backlog_steps == 1
    # 10 tokens left: the usual budget, beside the two decode rows.
    second = _chunks(scheduler)
    assert sum(n for _, prefill, n in second if prefill) == (6 if policy == "mixed" else 8)
    assert scheduler.backlog_steps == 1


def test_without_a_backlog_setting_the_budget_never_grows():
    for threshold, big in ((0, 20), (24, 0), (24, 8)):
        scheduler = _backlog(threshold, big)
        for _ in range(3):
            scheduler.add(_seq([1] * 10))
        assert sum(n for _, _, n in _chunks(scheduler)) == 8 and scheduler.backlog_steps == 0
