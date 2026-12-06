"""State slots for hybrid models, handed out with a sequence's KV blocks, and
the state checkpoints that let such a model use the prefix cache.

A hybrid model (qwen35.py) keeps per-sequence recurrent states next to the
paged KV cache: a fixed number of slots, one per sequence that holds blocks.
:class:`StatePool` wraps the engine's block manager so the scheduler needs no
change: a sequence gets its slot when its blocks are allocated and gives it
back when they are released (finish, abort, preemption). A released slot
keeps its old contents; the model clears a slot when a sequence's first token
(position 0) arrives.

The prefix cache. KV blocks another request left in the radix tree are only
half of what a sequence needs to start past position 0: the recurrent states
after exactly those tokens are the other half, and a state cannot be rebuilt
from the KV. So the pool keeps checkpoints: copies of a sequence's states
after a whole number of blocks (with none the wrapped manager's prefix cache
must be off). A checkpoint belongs to a token prefix, not to a tree node: it
is found by the prefix's tokens, so the wrapped manager (either backend) is
used as it is. A sequence then starts from the deepest checkpoint inside the
blocks the tree can give it, and computes the rest again.

Where checkpoints are taken, for a sequence admitted with n tokens:

* after the last whole block before its last token (the most a request that
  repeats these tokens, or continues them, can reuse);
* after every ``checkpoint_interval`` tokens before that (prompts that share
  a long prefix and differ after it);
* where the tree's blocks for these tokens end, when that is past the
  checkpoint it started from: another prompt shared that much, so the next
  one may too.

The model copies the states at those points as it computes the step that
passes them (:meth:`checkpoints_for_step`); a copy becomes a checkpoint when
that step's blocks are committed, and the least recently used checkpoint
gives its place to a new one.

Where checkpoints live (``memory``):

* "slots": in state slots of their own behind the sequences'
  (``num_checkpoints`` of them), a fixed share of the memory
  (core.size_kv_cache). A long-output workload without shared prefixes
  needs that memory for KV and cannot have it: Q7a's W4 c64 preempted 25
  times with half the memory in 231 checkpoints.
* "kv": in KV blocks, ``checkpoint_blocks`` of them each (bytes of the
  attention layers' K/V, the drafter's too: HybridPagedCache.store_states).
  Blocks go where they are wanted: a new checkpoint and a sequence that
  needs blocks take them from the free list, and when it is empty the least
  recently used of the tree's unlocked leaves and the checkpoints gives its
  blocks up (the block manager's ``reclaim`` hook). Every checkpoint counts
  as free for the scheduler, so it preempts only when none is left. A copy
  partway through a step's prompts stops in one of ``staging`` state slots
  (the prefill kernels write slots) and is stored in its blocks after the
  step's forward pass (:meth:`store_checkpoints`), as is one where a step
  ends, from the sequence's slot. A checkpoint's blocks are zeroed when they
  go back to KV. ``num_checkpoints``: the most at a time, None for as many
  as the blocks hold. Needs the Python block manager.

Which one goes (``eviction``). Most checkpoints are never used: a prompt of
4,352 tokens leaves five, and the prompts that share its first 4,096 tokens
start from one of them. In one queue by last use ("lru") that one waits its
turn behind the four beside it and every other prefix's five, and may be
gone when its prefix returns. "reuse", the default, changes two things:

* when a sequence starts from a checkpoint, the checkpoints of the same
  tokens before it that nothing has started from are the next to go: a
  prompt that shares that much takes the deeper one, so they only serve a
  prompt that shares less, and none has asked (in KV blocks they go before
  the tree's leaves, too);
* a checkpoint a sequence has started from since it last reached the head of
  the queue goes round once more instead of giving up its place. Only once:
  one that is not used again leaves on its next turn, so checkpoints an
  earlier workload used do not hold their places.

These came from benchmarks/qwen35/checkpoint_replay.py's replay of W2b (48
prefixes of 4,096 tokens, 6 seeds): 27 prompts in 864 found their checkpoint
gone under "lru", none under "reuse".
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Optional
from weakref import WeakKeyDictionary

from .sequence import Sequence

NO_STATE_SLOT = -1
CHECKPOINT_EVICTIONS = ("reuse", "lru")
CHECKPOINT_MEMORIES = ("slots", "kv")
# What a block manager offers checkpoints in KV blocks (block_manager.BlockManager).
_KV_BLOCK_METHODS = (
    "tick", "allocation_need", "blocks_to_append", "oldest_cached", "evict_oldest", "take_blocks", "return_blocks",
)


class _Checkpoint:
    __slots__ = ("slot", "tokens", "used", "blocks", "stamp")

    def __init__(
        self, slot: int, tokens: tuple[int, ...], blocks: Optional[list[int]] = None, stamp: int = 0
    ) -> None:
        self.slot = slot
        self.tokens = tokens  # the prefix whose states the slot holds
        self.used = False  # a sequence has started from it
        self.blocks = blocks  # memory "kv": the KV blocks that hold the states
        self.stamp = stamp  # memory "kv": when it was last written or used, on the block manager's clock


class _Copy:
    """A copy of a sequence's states a launched step makes: a checkpoint once
    the step's blocks are committed."""

    __slots__ = ("tokens", "slot", "key", "blocks", "source", "stored")

    def __init__(
        self, tokens: int, slot: int, key: tuple[int, int], blocks: Optional[list[int]] = None,
        source: int = NO_STATE_SLOT,
    ) -> None:
        self.tokens = tokens
        # memory "slots": the checkpoint's slot. "kv": the staging slot of a
        # copy partway through a step's prompt, NO_STATE_SLOT where it ends.
        self.slot = slot
        self.key = key
        self.blocks = blocks  # memory "kv": where store_checkpoints stores it
        self.source = source  # memory "kv": the slot it is stored from
        self.stored = False  # memory "kv": store_checkpoints has stored it


class StatePool:
    """A block manager that also assigns ``seq.state_slot`` and keeps state
    checkpoints for the prefix cache.

    Everything but allocation, appending and commit is the wrapped manager's
    (``__getattr__``). ``copy_states(src, dst)`` copies state slots on the
    device (HybridPagedCache.copy_states); with checkpoints in KV blocks
    :meth:`keep_in_blocks` takes the device's store, load and zero functions
    instead. The engine sets them; a pool without them only keeps the books
    (tests).
    """

    def __init__(
        self,
        block_manager,
        num_slots: int,
        num_checkpoints: Optional[int] = 0,
        checkpoint_interval: int = 0,
        copy_states: Optional[Callable[[list[int], list[int]], None]] = None,
        eviction: str = "reuse",
        memory: str = "slots",
        staging: int = 0,
        checkpoint_blocks: int = 0,
    ) -> None:
        if num_slots <= 0:
            raise ValueError("num_slots must be positive")
        if memory not in CHECKPOINT_MEMORIES:
            raise ValueError(f"memory must be one of {CHECKPOINT_MEMORIES}, got {memory!r}")
        in_blocks = memory == "kv"
        if num_checkpoints is None and not in_blocks:
            raise ValueError("num_checkpoints None (as many as the KV blocks hold) is for memory 'kv'")
        if (num_checkpoints or 0) < 0 or checkpoint_interval < 0 or staging < 0:
            raise ValueError("num_checkpoints, checkpoint_interval and staging cannot be negative")
        if eviction not in CHECKPOINT_EVICTIONS:
            raise ValueError(f"eviction must be one of {CHECKPOINT_EVICTIONS}, got {eviction!r}")
        cached = getattr(block_manager, "enable_prefix_cache", False)
        if cached and num_checkpoints == 0:
            raise ValueError(
                "a state pool without checkpoints needs the prefix cache off: cached KV has no state to go with it"
            )
        self.block_manager = block_manager
        self.memory = memory
        self.num_state_slots = num_slots
        # Popped from the end, so slot 0 goes first and a released slot is the
        # next one handed out.
        self.free_state_slots = list(range(num_slots - 1, -1, -1))
        # Checkpoints in KV blocks (memory "kv" with the prefix cache on).
        self._in_blocks = in_blocks and cached
        if self._in_blocks:
            missing = [name for name in _KV_BLOCK_METHODS if not hasattr(block_manager, name)]
            if missing:
                raise ValueError(
                    f"state checkpoints in KV blocks need the Python block manager (missing {', '.join(missing)})"
                )
        # Memory "slots": checkpoints live in the slots after the sequences'.
        # Memory "kv": copies partway through a step stop in staging slots there.
        self.num_checkpoints = 0 if self._in_blocks else (num_checkpoints if cached else 0)
        self.num_staging_slots = staging if self._in_blocks else 0
        behind = self.num_staging_slots if self._in_blocks else self.num_checkpoints
        free_behind = list(range(num_slots + behind - 1, num_slots - 1, -1))
        self.free_checkpoint_slots = [] if self._in_blocks else free_behind
        self.free_staging_slots = free_behind if self._in_blocks else []
        self._checkpoint_cap = num_checkpoints
        self.checkpoint_blocks = 0  # memory "kv": blocks a checkpoint takes (keep_in_blocks)
        self._held_blocks = 0  # memory "kv": blocks the checkpoints hold
        self.store_states: Optional[Callable[[int, list[int]], None]] = None
        self.load_states: Optional[Callable[[list[int], int], None]] = None
        self.zero_blocks: Optional[Callable[[list[int]], None]] = None
        block_size = block_manager.block_size
        self.checkpoint_interval = -(-checkpoint_interval // block_size) * block_size
        self.copy_states = copy_states
        self.eviction = eviction
        # (blocks, hash of the prefix) -> checkpoint, least recently used first.
        self._checkpoints: OrderedDict[tuple[int, int], _Checkpoint] = OrderedDict()
        self._depths: dict[int, int] = {}  # blocks -> checkpoints that deep
        # Copies a launched step makes, until its blocks are committed.
        self._pending: dict[int, list[_Copy]] = {}  # by seq_id
        self._pending_keys: set[tuple[int, int]] = set()
        self._plans: dict[int, list[int]] = {}  # seq_id -> token counts still to checkpoint
        # hash of a sequence's first i blocks, for every i computed so far.
        self._chains: WeakKeyDictionary[Sequence, list[int]] = WeakKeyDictionary()
        self._tree_hits: tuple[Optional[Sequence], int] = (None, 0)  # the last can_allocate's
        self.checkpoint_hits = 0
        self.checkpoints_written = 0
        self.checkpoints_evicted = 0
        # Copies a step planned and did not take (stats_dict says why).
        self.checkpoints_skipped_no_staging = 0
        self.checkpoints_skipped_no_room = 0
        if self._in_blocks and checkpoint_blocks:
            self.keep_in_blocks(checkpoint_blocks)

    def __getattr__(self, name: str):
        return getattr(self.block_manager, name)

    def keep_in_blocks(
        self,
        checkpoint_blocks: int,
        store_states: Optional[Callable[[int, list[int]], None]] = None,
        load_states: Optional[Callable[[list[int], int], None]] = None,
        zero_blocks: Optional[Callable[[list[int]], None]] = None,
    ) -> None:
        """Memory "kv": a checkpoint takes ``checkpoint_blocks`` KV blocks;
        the device's functions (HybridPagedCache.store_states, load_states and
        zero_blocks) store a slot's states in blocks, load them into a slot
        and zero blocks for KV."""
        if not self._in_blocks:
            raise ValueError("checkpoints go in KV blocks with memory 'kv' and the prefix cache on")
        if checkpoint_blocks <= 0:
            raise ValueError("a checkpoint takes at least one block")
        self.checkpoint_blocks = checkpoint_blocks
        most = self.block_manager.num_blocks // checkpoint_blocks
        cap = self._checkpoint_cap
        self.num_checkpoints = most if cap is None else min(cap, most)
        self.store_states, self.load_states, self.zero_blocks = store_states, load_states, zero_blocks
        self.block_manager.reclaim = self._reclaim

    @property
    def num_free_state_slots(self) -> int:
        return len(self.free_state_slots)

    @property
    def num_state_checkpoints(self) -> int:
        """Checkpoints a sequence can start from."""
        return len(self._checkpoints)

    @property
    def num_free_blocks(self) -> int:
        """Blocks an allocation can get: the block manager's, and the checkpoints' in KV blocks."""
        return self.block_manager.num_free_blocks + self._held_blocks

    # --- allocation ---------------------------------------------------------

    def can_allocate(self, seq: Sequence) -> int:
        """As the block manager's, and -1 as well when no state slot is free.
        With checkpoints: the blocks of the deepest checkpoint inside the
        tree's hit (the tree's blocks past it are computed again)."""
        if not self.free_state_slots:
            return -1
        if self._in_blocks:
            hits, need = self.block_manager.allocation_need(seq)
            if need > self.num_free_blocks:
                return -1
        else:
            hits = self.block_manager.can_allocate(seq)
        if hits <= 0:
            return hits
        self._tree_hits = (seq, hits)
        depth = self._deepest(seq, hits)
        # The blocks computed again are the sequence's own until they are
        # committed. Counting every one of its blocks is more than it can
        # need, and what an idle engine always has.
        if depth < hits and self.num_free_blocks < seq.num_blocks:
            return -1
        return depth

    def allocate(self, seq: Sequence, num_cached_blocks: int = 0) -> None:
        if not self.free_state_slots:
            raise RuntimeError("No free state slot available")
        checkpoint = None
        if num_cached_blocks:
            checkpoint = self._find(seq, num_cached_blocks)
            if checkpoint is None:
                raise RuntimeError("state checkpoints changed since can_allocate()")
        if self._in_blocks:
            self._allocate_in_blocks(seq, num_cached_blocks, checkpoint)
        else:
            self.block_manager.allocate(seq, num_cached_blocks)
            if seq.num_cached_tokens != num_cached_blocks * self.block_manager.block_size:
                self.block_manager.deallocate(seq)
                raise RuntimeError("a sequence with a state slot starts where its state checkpoint ends")
            seq.state_slot = self.free_state_slots.pop()
            if checkpoint is not None:
                self._started_from(seq, num_cached_blocks, checkpoint)
                if self.copy_states is not None:
                    self.copy_states([checkpoint.slot], [seq.state_slot])
        if self.num_checkpoints:
            tree_seq, tree_hits = self._tree_hits
            self._plans[seq.seq_id] = self._plan(seq, tree_hits if tree_seq is seq else num_cached_blocks)
        self._tree_hits = (None, 0)

    def _allocate_in_blocks(self, seq: Sequence, num_cached_blocks: int, checkpoint: Optional[_Checkpoint]) -> None:
        slot = self.free_state_slots.pop()
        if checkpoint is not None:
            # Loaded before this allocation can make room: blocks it takes
            # from checkpoints are zeroed after the load (one stream), this
            # checkpoint's too.
            if self.load_states is not None:
                self.load_states(checkpoint.blocks, slot)
            self._started_from(seq, num_cached_blocks, checkpoint)
        try:
            _, need = self.block_manager.allocation_need(seq, num_cached_blocks)
            # Checkpoints go first only once the tree has too little to give.
            while self.block_manager.num_free_blocks < need and self._checkpoints:
                self._drop(self._oldest_key())
            self.block_manager.allocate(seq, num_cached_blocks)
        except Exception:
            self.free_state_slots.append(slot)
            raise
        if seq.num_cached_tokens != num_cached_blocks * self.block_manager.block_size:
            self.block_manager.deallocate(seq)
            self.free_state_slots.append(slot)
            raise RuntimeError("a sequence with a state slot starts where its state checkpoint ends")
        seq.state_slot = slot

    def _started_from(self, seq: Sequence, blocks: int, checkpoint: _Checkpoint) -> None:
        self._touch((blocks, self._chain(seq, blocks)))
        checkpoint.used = True
        if self.eviction == "reuse":
            self._demote_shallower(seq, blocks)
        self.checkpoint_hits += 1

    def deallocate(self, seq: Sequence) -> None:
        self.block_manager.deallocate(seq)
        if seq.state_slot != NO_STATE_SLOT:
            self.free_state_slots.append(seq.state_slot)
            seq.state_slot = NO_STATE_SLOT
        # Copies whose step was not committed are nobody's.
        for copy in self._pending.pop(seq.seq_id, ()):
            self._pending_keys.discard(copy.key)
            self._give_up(copy)
        self._plans.pop(seq.seq_id, None)

    def can_append(self, seq: Sequence, lookahead: int = 0) -> bool:
        if not self._in_blocks:
            return self.block_manager.can_append(seq, lookahead)
        return self.num_free_blocks >= self.block_manager.blocks_to_append(seq, lookahead)

    def may_append(self, seq: Sequence, lookahead: int = 0) -> None:
        if self._in_blocks:
            need = self.block_manager.blocks_to_append(seq, lookahead)
            while self.block_manager.num_free_blocks < need and self._checkpoints:
                self._drop(self._oldest_key())
        self.block_manager.may_append(seq, lookahead)

    # --- checkpoints --------------------------------------------------------

    def checkpoints_for_step(self, seq: Sequence, start: int, end: int) -> list[tuple[int, int]]:
        """(tokens, slot) for every checkpoint the step that computes tokens
        ``start`` to ``end`` of ``seq`` takes: the sequence's states after
        that many tokens go to that slot, as part of the step. They become
        checkpoints when the step's blocks are committed.

        In KV blocks only the copies partway through the step are named (their
        staging slots); :meth:`store_checkpoints` stores them and the one
        where the step ends (from the sequence's slot) after the forward pass."""
        plan = self._plans.get(seq.seq_id)
        if not plan:
            return []
        block_size = self.block_manager.block_size
        taken: list[tuple[int, int]] = []
        rest: list[int] = []
        for tokens in plan:
            if tokens > end:
                rest.append(tokens)
                continue
            if tokens <= start:
                continue
            blocks = tokens // block_size
            key = (blocks, self._chain(seq, blocks))
            if key in self._pending_keys:
                continue  # another sequence is computing the same prefix
            if self._find(seq, blocks) is not None:
                self._touch(key)
                continue
            if self._in_blocks:
                copy = self._copy_to_blocks(seq, tokens, end, key)
                if copy is None:
                    continue  # no staging slot or no blocks to be had (counted there)
            else:
                slot = self._take_checkpoint_slot()
                if slot is None:
                    self.checkpoints_skipped_no_room += 1
                    continue  # every slot is another step's copy in flight
                copy = _Copy(tokens, slot, key)
            self._pending.setdefault(seq.seq_id, []).append(copy)
            self._pending_keys.add(key)
            if copy.slot != NO_STATE_SLOT:
                taken.append((tokens, copy.slot))
        self._plans[seq.seq_id] = rest
        return taken

    def store_checkpoints(self) -> None:
        """After the forward pass of a step whose copies checkpoints_for_step
        planned: in KV blocks, store each (from its staging slot, or where the
        step ends from the sequence's slot) and free the staging slots. With
        checkpoint slots the model runner copies them; nothing to do here."""
        if not self._in_blocks:
            return
        for copies in self._pending.values():
            for copy in copies:
                if copy.stored:
                    continue
                if self.store_states is not None:
                    self.store_states(copy.source, copy.blocks)
                copy.stored = True
                if copy.slot != NO_STATE_SLOT:
                    self.free_staging_slots.append(copy.slot)

    def commit(self, seq: Sequence, num_computed_tokens: Optional[int] = None) -> None:
        """As the block manager's; the copies the committed steps made become
        checkpoints (their blocks are the tree's from here on)."""
        if num_computed_tokens is None:
            num_computed_tokens = seq.num_cached_tokens + seq.num_scheduled_tokens
        self.block_manager.commit(seq, num_computed_tokens)
        pending = self._pending.get(seq.seq_id)
        if not pending:
            return
        waiting = []
        for copy in pending:
            if copy.tokens > num_computed_tokens:
                waiting.append(copy)
                continue
            self._pending_keys.discard(copy.key)
            # A key already kept cannot happen while pending keys are unique; a
            # copy in blocks its step never stored holds nothing.
            if copy.key in self._checkpoints or (self._in_blocks and not copy.stored):
                self._give_up(copy)
                continue
            if self._in_blocks:
                self._checkpoints[copy.key] = _Checkpoint(
                    NO_STATE_SLOT, tuple(seq.token_ids[: copy.tokens]), copy.blocks, self.block_manager.tick()
                )
                self._held_blocks += len(copy.blocks)
            else:
                self._checkpoints[copy.key] = _Checkpoint(copy.slot, tuple(seq.token_ids[: copy.tokens]))
            self._depths[copy.key[0]] = self._depths.get(copy.key[0], 0) + 1
            self.checkpoints_written += 1
        if waiting:
            self._pending[seq.seq_id] = waiting
        else:
            del self._pending[seq.seq_id]

    def reset_prefix_cache(self) -> int:
        """Evict every unlocked tree block and every checkpoint; returns the
        blocks freed (the checkpoints' in KV blocks among them)."""
        held = self._held_blocks
        while self._checkpoints:
            self._drop_oldest(spare_used=False)
        return held + self.block_manager.reset_prefix_cache()

    def stats_dict(self) -> dict:
        used = (
            len(self._checkpoints) + len(self._pending_keys)
            if self._in_blocks
            else self.num_checkpoints - len(self.free_checkpoint_slots)
        )
        return {
            **self.block_manager.stats_dict(),
            "state_slots": self.num_state_slots,
            "state_slots_used": self.num_state_slots - len(self.free_state_slots),
            "state_checkpoints": self.num_checkpoints,
            "state_checkpoints_used": used,
            "state_checkpoint_hits": self.checkpoint_hits,
            "state_checkpoints_written": self.checkpoints_written,
            "state_checkpoints_evicted": self.checkpoints_evicted,
            # Copies a step planned and did not take. No staging: in KV blocks,
            # every staging slot held another copy partway through the step. No
            # room: no checkpoint slot free of a copy in flight; in KV blocks,
            # num_checkpoints already planned, or blocks that could not be reclaimed.
            "state_checkpoints_skipped_no_staging": self.checkpoints_skipped_no_staging,
            "state_checkpoints_skipped_no_room": self.checkpoints_skipped_no_room,
            "state_checkpoint_blocks": self._held_blocks,
        }

    # --- internals ----------------------------------------------------------

    def _chain(self, seq: Sequence, blocks: int) -> int:
        """A hash of the sequence's first ``blocks`` blocks of tokens."""
        chain = self._chains.get(seq)
        if chain is None:
            chain = self._chains[seq] = [0]
        block_size = self.block_manager.block_size
        tokens = seq.token_ids
        while len(chain) <= blocks:
            start = (len(chain) - 1) * block_size
            chain.append(hash((chain[-1], tuple(tokens[start : start + block_size]))))
        return chain[blocks]

    def _find(self, seq: Sequence, blocks: int) -> Optional[_Checkpoint]:
        """The checkpoint after exactly the sequence's first ``blocks`` blocks."""
        checkpoint = self._checkpoints.get((blocks, self._chain(seq, blocks)))
        if checkpoint is None:
            return None
        tokens = blocks * self.block_manager.block_size
        # The hash only finds it: the states must be these tokens'.
        if checkpoint.tokens != tuple(seq.token_ids[:tokens]):
            return None
        return checkpoint

    def _deepest(self, seq: Sequence, max_blocks: int) -> int:
        """Blocks of the deepest checkpoint of ``seq``'s tokens within its first ``max_blocks``; 0 for none."""
        for blocks in sorted((depth for depth in self._depths if depth <= max_blocks), reverse=True):
            if self._find(seq, blocks) is not None:
                return blocks
        return 0

    def _plan(self, seq: Sequence, tree_blocks: int) -> list[int]:
        """Token counts past the sequence's cached ones after which its
        states are worth a checkpoint, in order (see the module docstring).
        ``tree_blocks``: the blocks the tree holds for its tokens."""
        block_size = self.block_manager.block_size
        start = seq.num_cached_tokens
        last = (seq.num_tokens - 1) // block_size * block_size
        points = {last, tree_blocks * block_size}
        if self.checkpoint_interval:
            first = (start // self.checkpoint_interval + 1) * self.checkpoint_interval
            points.update(range(first, last, self.checkpoint_interval))
        return sorted(tokens for tokens in points if start < tokens <= last)

    def _touch(self, key: tuple[int, int]) -> None:
        """A checkpoint was wanted: last in the queue (and, in KV blocks, on the clock)."""
        self._checkpoints.move_to_end(key)
        if self._in_blocks:
            self._checkpoints[key].stamp = self.block_manager.tick()

    def _demote_shallower(self, seq: Sequence, blocks: int) -> None:
        """A sequence starts ``blocks`` blocks in: the checkpoints of the same
        tokens before that, if no sequence has started from them, are the
        next to give up their places (the shallowest last; in KV blocks
        before the tree's leaves)."""
        for depth in sorted(depth for depth in self._depths if depth < blocks):
            key = (depth, self._chain(seq, depth))
            checkpoint = self._checkpoints.get(key)
            if checkpoint is not None and not checkpoint.used:
                self._checkpoints.move_to_end(key, last=False)
                checkpoint.stamp = 0

    def _take_checkpoint_slot(self) -> Optional[int]:
        if self.free_checkpoint_slots:
            return self.free_checkpoint_slots.pop()
        if self._checkpoints:
            self._drop_oldest()
            return self.free_checkpoint_slots.pop()
        return None

    def _copy_to_blocks(self, seq: Sequence, tokens: int, end: int, key: tuple[int, int]) -> Optional[_Copy]:
        """A copy into KV blocks of the sequence's states after ``tokens`` of
        a step that ends at ``end``; None when it cannot be had."""
        staging = NO_STATE_SLOT
        if tokens < end:
            if not self.free_staging_slots:
                self.checkpoints_skipped_no_staging += 1
                return None  # nowhere to stop partway through the step
            staging = self.free_staging_slots.pop()
        if len(self._checkpoints) + len(self._pending_keys) >= self.num_checkpoints and self._checkpoints:
            self._drop(self._oldest_key())
        missing = self.checkpoint_blocks - len(self.block_manager.free_block_ids)
        if len(self._checkpoints) + len(self._pending_keys) >= self.num_checkpoints or (
            missing > 0 and not self._reclaim(missing)
        ):
            if staging != NO_STATE_SLOT:
                self.free_staging_slots.append(staging)
            self.checkpoints_skipped_no_room += 1
            return None
        blocks = self.block_manager.take_blocks(self.checkpoint_blocks)
        return _Copy(tokens, staging, key, blocks, staging if staging != NO_STATE_SLOT else seq.state_slot)

    def _give_up(self, copy: _Copy) -> None:
        """A copy that will not be a checkpoint: its slot or its blocks go back."""
        if not self._in_blocks:
            self.free_checkpoint_slots.append(copy.slot)
            return
        if not copy.stored and copy.slot != NO_STATE_SLOT:
            self.free_staging_slots.append(copy.slot)
        # Blocks off the free list hold zeros or another sequence's KV until a store writes them.
        self._release_blocks(copy.blocks, zero=copy.stored)

    def _release_blocks(self, blocks: list[int], zero: bool = True) -> None:
        if zero and self.zero_blocks is not None:
            self.zero_blocks(blocks)
        self.block_manager.return_blocks(blocks)

    def _reclaim(self, missing: int) -> bool:
        """The block manager's ``reclaim``: free ``missing`` more blocks, the
        least recently used of the tree's unlocked leaves and the checkpoints
        going first, again and again. False when both run out first."""
        manager = self.block_manager
        goal = len(manager.free_block_ids) + missing
        while len(manager.free_block_ids) < goal:
            leaf = manager.oldest_cached()
            key = self._oldest_key() if self._checkpoints else None
            if key is not None and (leaf is None or self._checkpoints[key].stamp <= leaf):
                self._drop(key)
            elif leaf is not None:
                manager.evict_oldest(goal - len(manager.free_block_ids))
            else:
                return False
        return True

    def _oldest_key(self, spare_used: bool = True) -> tuple[int, int]:
        """The checkpoint to give up its place next."""
        if spare_used and self.eviction == "reuse":
            # A checkpoint a sequence started from since it last came up goes round once more.
            for _ in range(len(self._checkpoints)):
                key, checkpoint = next(iter(self._checkpoints.items()))
                if not checkpoint.used:
                    break
                checkpoint.used = False
                self._checkpoints.move_to_end(key)
                if self._in_blocks:
                    checkpoint.stamp = self.block_manager.tick()
        return next(iter(self._checkpoints))

    def _drop(self, key: tuple[int, int]) -> None:
        checkpoint = self._checkpoints.pop(key)
        blocks = key[0]
        self._depths[blocks] -= 1
        if not self._depths[blocks]:
            del self._depths[blocks]
        if checkpoint.blocks is not None:
            self._held_blocks -= len(checkpoint.blocks)
            self._release_blocks(checkpoint.blocks)
        else:
            self.free_checkpoint_slots.append(checkpoint.slot)
        self.checkpoints_evicted += 1

    def _drop_oldest(self, spare_used: bool = True) -> None:
        self._drop(self._oldest_key(spare_used))
