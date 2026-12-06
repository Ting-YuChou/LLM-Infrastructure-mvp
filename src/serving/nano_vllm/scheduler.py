"""Continuous batching scheduler for nano-vLLM."""

from __future__ import annotations

from contextlib import suppress
from collections import deque
from dataclasses import dataclass
from typing import Optional

from .block_manager import BlockManager
from .sequence import Sequence, SequenceStatus


SCHEDULING_POLICIES = ("prefill_first", "mixed")


@dataclass
class Row:
    """One sequence's part of a launched step."""

    seq: Sequence
    samples: bool  # the step samples a token for it (decode, or the last prompt chunk)
    num_computed_tokens: int  # KV computed once the step finishes
    epoch: int  # the block table it wrote into (see Sequence.epoch)
    # A speculative row: the step yields 1 to drafted + 1 tokens, and how
    # much KV it computed is known only then (num_computed_tokens is the KV
    # the host knew of at its launch).
    spec: bool = False
    drafted: int = 0


class Scheduler:
    """Continuous batching with chunked prefill and recompute preemption.

    ``prefill_first``: a step is either all prefill chunks or all decodes, so
    every prefill stalls the running decodes. ``mixed`` (chunked prefill as in
    vLLM v1 and Sarathi): every step decodes all running sequences first and
    fills the rest of the max_num_batched_tokens budget with prefill chunks.

    With ``num_draft_tokens`` K > 0 a decode row is a speculative one: it
    runs K + 1 tokens (the last accepted token and K drafts, see spec.py),
    so it costs K + 1 of the token budget and needs KV slots for K positions
    past the token being decoded. :meth:`schedule` can ask for fewer drafts
    for its step, down to 0: plain decode rows.

    With ``chain_cycles`` a cycle may be scheduled for a sequence whose
    previous cycle is still in flight (the model runner starts it from where
    that one ends, on the device). The host then knows the sequence's length
    only up to that cycle's drafts, so the row's KV slots reach as many
    positions further, and a row whose sequence the cycle in flight turns
    out to finish is discarded when it lands.

    A step's prefill chunks: the first waiting prompt gets as much of the
    budget as it needs. With ``fill_prefill_budget`` every later prompt
    does too, so the last one may be a partial chunk and the budget is
    used up (vLLM's chunked prefill); without it the step stops at the
    first later prompt that does not fit whole. With
    ``share_prefill_budget`` a first prompt longer than the budget takes
    at most half of it while others wait behind it, and what they leave
    goes back to it: a short prompt is not held up for the steps a long one takes, and
    two long ones advance side by side (a kernel that walks a sequence
    token by token takes two in the time of one).
    """

    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        policy: str = "prefill_first",
        num_draft_tokens: int = 0,
        chain_cycles: bool = False,
        fill_prefill_budget: bool = False,
        share_prefill_budget: bool = False,
        backlog_prefill_tokens: int = 0,
        backlog_max_num_batched_tokens: int = 0,
    ) -> None:
        if policy not in SCHEDULING_POLICIES:
            raise ValueError(f"scheduling policy must be one of {SCHEDULING_POLICIES}")
        self.block_manager = block_manager
        self.max_num_seqs = max(1, max_num_seqs)
        self.max_num_batched_tokens = max(1, max_num_batched_tokens)
        self.policy = policy
        self.fill_prefill_budget = fill_prefill_budget
        self.share_prefill_budget = share_prefill_budget
        # NanoVLLMConfig.backlog_prefill_tokens: past that many prompt tokens
        # waiting, a step's budget is the larger backlog one (0: never).
        self.backlog_prefill_tokens = backlog_prefill_tokens
        self.backlog_max_num_batched_tokens = backlog_max_num_batched_tokens
        self.backlog_steps = 0  # steps scheduled on the backlog budget
        self.num_preemptions = 0  # running sequences sent back to recompute (preempt())
        self.num_draft_tokens = num_draft_tokens  # the most a step drafts per row
        self.step_draft_tokens = num_draft_tokens  # what the step being scheduled does
        # KV slots a sequence may need past its last token: a cycle's
        # drafts, twice with one cycle behind another in flight.
        self.max_lookahead = num_draft_tokens * (2 if chain_cycles else 1)
        # Speculative cycles completed, their drafts, and the ones the target accepted.
        self.spec_cycles = 0
        self.spec_draft_tokens = 0
        self.spec_accepted_tokens = 0
        # Speculative rows that landed after their sequence had finished.
        self.spec_discarded = 0
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def add(self, seq: Sequence) -> None:
        # A sequence that can never fit would wait (or be preempted) forever.
        max_tokens = seq.num_prompt_tokens + seq.sampling.max_tokens + self.max_lookahead
        capacity = self.block_manager.num_blocks * self.block_manager.block_size
        if max_tokens > capacity:
            raise ValueError(
                f"Request needs up to {max_tokens} KV slots (prompt + max_tokens"
                f"{' + draft tokens' if self.num_draft_tokens else ''}) "
                f"but the KV cache holds only {capacity}"
            )
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.waiting.append(seq)

    def abort(self, seq: Sequence, finish_reason: str = "abort") -> None:
        """Drop ``seq`` from the queues and free its KV blocks."""
        seq.status = SequenceStatus.FINISHED
        if seq.finish_reason is None:
            seq.finish_reason = finish_reason
        self.block_manager.deallocate(seq)
        with suppress(ValueError):
            self.running.remove(seq)
        with suppress(ValueError):
            self.waiting.remove(seq)

    def schedule(self, draft_tokens: Optional[int] = None) -> tuple[list[Sequence], bool]:
        """The next batch and whether it has prefill rows (decode rows come first).

        ``draft_tokens``: the drafts per decode row of this step, 0 to
        ``num_draft_tokens`` (the default).
        """
        if draft_tokens is None:
            draft_tokens = self.num_draft_tokens
        if not 0 <= draft_tokens <= self.num_draft_tokens:
            raise ValueError(f"a step drafts 0 to {self.num_draft_tokens} tokens per row")
        self.step_draft_tokens = draft_tokens
        budget = self._step_budget()
        if self.policy == "mixed":
            decodes = self._schedule_decode()
            prefills = self._schedule_prefill(
                token_budget=budget - len(decodes) * (draft_tokens + 1),
                seq_budget=self.max_num_seqs - len(decodes),
            )
            return decodes + prefills, bool(prefills)
        prefill_batch = self._schedule_prefill(token_budget=budget)
        if prefill_batch:
            return prefill_batch, True
        return self._schedule_decode(), False

    def _step_budget(self) -> int:
        """max_num_batched_tokens, or the backlog budget while the waiting
        prompts have at least backlog_prefill_tokens tokens left to compute
        (cached prefixes not known yet count as computed later)."""
        if self.backlog_prefill_tokens <= 0 or self.backlog_max_num_batched_tokens <= self.max_num_batched_tokens:
            return self.max_num_batched_tokens
        waiting = 0
        for seq in self.waiting:
            waiting += seq.num_tokens - seq.num_cached_tokens
            if waiting >= self.backlog_prefill_tokens:
                self.backlog_steps += 1
                return self.backlog_max_num_batched_tokens
        return self.max_num_batched_tokens

    def postprocess(
        self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool = False
    ) -> list[tuple[Sequence, int]]:
        """Apply a finished model step; return the tokens actually appended."""
        del is_prefill  # each row knows from its own counters
        return self.complete(self.launched(seqs), token_ids)

    def launched(self, seqs: list[Sequence]) -> list[Row]:
        """Advance the scheduled sequences as their step launches.

        The KV of the scheduled tokens counts as computed from now on (later
        steps on the same stream see it), and a sampled token is in flight
        until :meth:`complete` brings its value.
        """
        rows = []
        drafted = self.step_draft_tokens
        for seq in seqs:
            if drafted and not seq.is_prefill:
                # How many of its tokens stand is known when it completes.
                seq.num_scheduled_tokens = 0
                seq.num_inflight += 1
                seq.inflight_drafts += drafted
                rows.append(
                    Row(seq, True, seq.num_cached_tokens, seq.epoch, spec=True, drafted=drafted)
                )
                continue
            end = seq.num_cached_tokens + seq.num_scheduled_tokens
            # A prefill chunk that leaves prompt tokens unprocessed samples
            # a meaningless logit.
            samples = end >= seq.num_tokens
            seq.num_cached_tokens = end
            seq.num_scheduled_tokens = 0
            if samples:
                seq.num_inflight += 1
            rows.append(Row(seq, samples, end, seq.epoch))
        return rows

    def complete(
        self, rows: list[Row], token_ids: list[int | list[int]]
    ) -> list[tuple[Sequence, int]]:
        """Apply a finished step's sampled tokens; return the ones appended.

        A speculative row brings a list: the drafts the target accepted and
        its own next token (spec.py).
        """
        emitted: list[tuple[Sequence, int]] = []
        for row, token_id in zip(rows, token_ids):
            seq = row.seq
            if seq.is_finished:
                # Finished or aborted while its step was running: release it.
                self.abort(seq)
                self.spec_discarded += row.spec
                continue
            if row.spec:
                self._complete_spec(row, token_id, emitted)
                continue
            if row.epoch == seq.epoch:  # still the blocks this step wrote
                self.block_manager.commit(seq, row.num_computed_tokens)
            if not row.samples:
                continue
            # A preempted sequence keeps the token: the step that sampled it
            # read valid KV, and the recompute prefills it with the rest.
            seq.num_inflight -= 1
            seq.append_token(token_id)
            emitted.append((seq, token_id))
            if seq.should_finish(token_id):
                self._finish(seq)
        return emitted

    def _complete_spec(
        self, row: Row, tokens: list[int], emitted: list[tuple[Sequence, int]]
    ) -> None:
        """Append a speculative row's tokens up to the one that ends the
        sequence, then count the KV behind them as computed.

        The step ran [anchor, drafts]; with ``len(tokens) - 1`` drafts
        accepted, the KV of the anchor and of those drafts stands. Each
        accepted draft is the token appended at its position, so the blocks
        handed to the prefix cache hold exactly the appended tokens.
        """
        seq = row.seq
        seq.num_inflight -= 1
        seq.inflight_drafts -= row.drafted
        self.spec_cycles += 1
        self.spec_draft_tokens += row.drafted
        self.spec_accepted_tokens += len(tokens) - 1
        finished = False
        for token_id in tokens:
            seq.append_token(token_id)
            emitted.append((seq, token_id))
            if seq.should_finish(token_id):
                finished = True
                break
        if row.epoch == seq.epoch:  # still the blocks this step wrote
            # From the KV computed when the row landed (a cycle that was in
            # flight when this one launched has moved it since). Cut short
            # by a finish: only the appended tokens' KV counts.
            computed = min(seq.num_cached_tokens + len(tokens), seq.num_tokens)
            self.block_manager.commit(seq, computed)
            seq.num_cached_tokens = computed
        if finished:
            self._finish(seq)

    def _finish(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.FINISHED
        self.block_manager.deallocate(seq)
        with suppress(ValueError):
            self.running.remove(seq)
        with suppress(ValueError):
            self.waiting.remove(seq)

    def preempt(self, seq: Sequence) -> None:
        self.num_preemptions += 1
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def unschedulable_head(self) -> Optional[Sequence]:
        """Return the head waiting sequence if nothing can ever free room for it.

        Only meaningful right after schedule() returned nothing: with no running
        sequences and no partially prefilled ones holding blocks, the free pool
        cannot grow, so the head would otherwise wait forever.
        """
        if self.running or not self.waiting:
            return None
        if any(seq.block_table for seq in self.waiting):
            return None
        return self.waiting[0]

    def _num_active(self) -> int:
        # Running sequences plus admitted ones still mid chunked-prefill.
        return len(self.running) + sum(1 for seq in self.waiting if seq.block_table)

    def _schedule_prefill(
        self, token_budget: Optional[int] = None, seq_budget: Optional[int] = None
    ) -> list[Sequence]:
        token_budget = self.max_num_batched_tokens if token_budget is None else token_budget
        seq_budget = self.max_num_seqs if seq_budget is None else seq_budget
        scheduled: list[Sequence] = []
        num_batched_tokens = 0
        held: Optional[Sequence] = None  # the first prompt, cut to half the budget
        for seq in list(self.waiting):
            if len(scheduled) >= seq_budget:
                break
            if seq.num_inflight:
                # Preempted with a token still in flight: it can prefill once
                # that token's value is known.
                continue
            remaining = token_budget - num_batched_tokens
            if remaining <= 0:
                break

            if not seq.block_table:
                if self._num_active() >= self.max_num_seqs:
                    break
                cached_blocks = self.block_manager.can_allocate(seq)
                if cached_blocks == -1:
                    break
                num_tokens = (
                    seq.num_tokens - cached_blocks * self.block_manager.block_size
                )
            else:
                cached_blocks = 0
                num_tokens = seq.num_tokens - seq.num_cached_tokens

            if remaining < num_tokens and scheduled and not self.fill_prefill_budget:
                break

            if not seq.block_table:
                self.block_manager.allocate(seq, cached_blocks)

            seq.num_scheduled_tokens = min(num_tokens, remaining)
            half = max(1, token_budget // 2)
            if (
                # Only a prompt this step would not finish anyway: the cut then costs it no step now.
                self.share_prefill_budget and not scheduled and num_tokens > remaining > half
                and any(other is not seq and not other.num_inflight for other in self.waiting)
            ):
                seq.num_scheduled_tokens = half
                held = seq
            seq.is_prefill = True
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.remove(seq)
                self.running.append(seq)
            scheduled.append(seq)
        if held is not None:
            # What the prompts behind it did not take.
            spare = min(
                token_budget - num_batched_tokens,
                held.num_tokens - held.num_cached_tokens - held.num_scheduled_tokens,
            )
            if spare > 0:
                held.num_scheduled_tokens += spare
                if held.num_cached_tokens + held.num_scheduled_tokens == held.num_tokens:
                    held.status = SequenceStatus.RUNNING
                    self.waiting.remove(held)
                    self.running.append(held)
        return scheduled

    def _schedule_decode(self) -> list[Sequence]:
        """Round-robin decode: scheduled sequences rotate to the back.

        When the batch is capped (max_num_seqs or max_num_batched_tokens), the
        sequences skipped this step sit at the front and go first next step.
        """
        scheduled: list[Sequence] = []
        done: list[Sequence] = []
        lookahead = self.step_draft_tokens
        budget = min(self.max_num_seqs, max(1, self.max_num_batched_tokens // (lookahead + 1)))
        current: Optional[Sequence] = None
        try:
            while self.running and len(scheduled) < budget:
                seq = current = self.running.popleft()
                if seq.num_completion_tokens + seq.num_inflight >= seq.sampling.max_tokens:
                    # Its last token is in flight; it finishes when it lands.
                    done.append(seq)
                    current = None
                    continue
                # A cycle in flight leaves the row's anchor up to its drafts
                # further on.
                reach = lookahead + seq.inflight_drafts
                while not self.block_manager.can_append(seq, reach):
                    # Free a partly prefilled request's blocks first (it has
                    # produced nothing yet and stays queued), else preempt the
                    # youngest running one (vLLM's recompute policy); it may be
                    # ``seq`` itself. Already scheduled ones are off-limits.
                    partial = [item for item in self.waiting if item.block_table]
                    if partial:
                        self.block_manager.deallocate(max(partial, key=lambda item: item.seq_id))
                        continue
                    victim = max([seq, *self.running], key=lambda item: item.seq_id)
                    if victim is seq:
                        self.preempt(seq)
                        seq = current = None
                        break
                    self.running.remove(victim)
                    self.preempt(victim)
                if seq is None:
                    continue
                seq.num_scheduled_tokens = lookahead + 1
                seq.is_prefill = False
                self.block_manager.may_append(seq, reach)
                scheduled.append(seq)
                current = None
        finally:
            # Never drop popped sequences, even if a step above raised, so the
            # engine can still find (and fail) them.
            if current is not None:
                self.running.appendleft(current)
            self.running.extendleft(reversed(done))
            self.running.extend(scheduled)
        return scheduled
