"""The engine core: scheduler, KV blocks and model runner, stepped synchronously.

EngineCore knows nothing about text or asyncio. A frontend submits requests
as token ids (:class:`EngineRequest`), and each :meth:`EngineCore.step` returns
the tokens produced (:class:`RequestOutput`). Requests and aborts go through a
thread-safe inbox drained at the start of every step, so a frontend on
another thread (the in-process engine runs steps in a worker thread) or in
another process (:func:`run_core_process`) never touches scheduler state
while a step runs.

With ``async_scheduling`` a step launches the next batch before collecting
the previous one, so the host schedules, prepares and launches step N+1
while the GPU runs step N (vLLM's async scheduling, SGLang's overlap
scheduler). Tokens still in flight feed the next step on the device
(ModelRunner's ``sampled`` buffer); finish checks run one step late, so a
request that just hit EOS may run one extra, discarded, step.

With a proposer (speculative decoding, spec.py) every step drafts as many
tokens per decode row as :class:`~.spec.SpecPolicy` chooses; a step that
drafts none is a plain step, overlapped as above. How far a cycle moves a
sequence is known only when it is collected, but a cycle that ran as one
CUDA graph leaves that on the device, so with ``async_scheduling`` the next
cycle is launched behind it as well (:meth:`EngineCore._chains`): the
scheduler gives its rows KV slots for wherever the cycle in flight may end,
and a row whose sequence that cycle finishes is discarded. Any other step
after a cycle (a plain one, one with prompt rows) waits for its tokens.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Optional

import torch

from .block_manager import BlockManager
from .compile_log import log_compiles_from_now
from .config import NanoVLLMConfig
from .kv_cache import PagedKVCache
from .metadata import build_batch
from .model_runner import ModelRunner, StepHandle
from .nvtx import nvtx_range
from .sampling import SamplingOptions
from .scheduler import Row, Scheduler
from .sequence import Sequence, SequenceStatus
from .spec import DFlashProposer, Proposer, SpecPolicy

logger = logging.getLogger(__name__)

# num_kvcache_blocks: 0 on CPU (nothing to profile).
CPU_KV_BLOCKS = 1024
# GPU memory kept out of the KV budget for the decode CUDA graphs' pool, the
# sampler's buffers (fp32 logits and a sort on its PyTorch path) and
# cuBLAS/Triton workspaces.
KV_RESERVE_BYTES = 512 * 1024**2
# The host goes from one step's tokens to the next step's launch in well under
# this; a longer gap means the engine waited for requests.
IDLE_GAP_S = 0.005
# A file the engine core appends a JSON line to for every request it takes in,
# every step it launches (its decode rows and prompt chunks) and every step it
# collects, with wall-clock times; the frontend writes its own events to the
# same name + ".frontend". Unset: nothing is written.
STEP_TRACE_ENV = "NANO_STEP_TRACE"
# "after:count": the core starts the CUDA profiler (cudaProfilerStart, which
# nsys --capture-range=cudaProfilerApi waits for) at the first step after it
# has taken in `after` requests, and stops it `count` steps later. Unset: never.
PROFILE_WINDOW_ENV = "NANO_PROFILE_WINDOW"
# A file the core writes cProfile's statistics of the host's launch of steps
# with prompt rows to (the model runner's and the model's Python), every
# PYTHON_PROFILE_DUMP_EVERY of them; small ones (up to PYTHON_PROFILE_SMALL
# prompt tokens) go to this name, larger ones to it + ".large". Unset: none.
PYTHON_PROFILE_ENV = "NANO_PYTHON_PROFILE"
PYTHON_PROFILE_SMALL = 256
PYTHON_PROFILE_DUMP_EVERY = 20


@dataclass
class EngineRequest:
    """A request as the core sees it: token ids, no text or stop strings."""

    req_id: int
    prompt_token_ids: list[int]
    sampling: SamplingOptions  # max_tokens resolved; stop strings stay in the frontend
    eos_token_ids: tuple[int, ...] = ()


@dataclass
class RequestOutput:
    """One request's result of a step: a new token, the end, or an error."""

    req_id: int
    token_id: Optional[int] = None
    finish_reason: Optional[str] = None  # set on the request's last output
    error: Optional[BaseException] = None

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None or self.error is not None


def _model_default(value: Optional[bool], model, name: str) -> bool:
    """A setting left at None takes the model's class attribute of that name
    (off without one)."""
    return bool(getattr(model, name, False)) if value is None else bool(value)


def _checkpoints_in_blocks(config: NanoVLLMConfig, model) -> bool:
    """A hybrid model with the prefix cache keeps its state checkpoints in KV
    blocks (state_pool.py, memory "kv"): config.state_checkpoint_memory, or
    when that is None the model's own (``state_checkpoint_memory``; "slots"
    without one), which the C++ block manager cannot take."""
    if not (getattr(model, "is_hybrid", False) and config.enable_prefix_cache):
        return False
    if config.state_checkpoint_memory is not None:
        return config.state_checkpoint_memory == "kv"
    return getattr(model, "state_checkpoint_memory", "slots") == "kv" and config.prefix_cache_backend == "python"


def _first_tokens_first(outputs: list[RequestOutput], firsts: set[int]) -> None:
    """config.first_tokens_first: the outputs of the requests in ``firsts``
    (their first token is among them) before the rest. Stable, and by
    request: each request's tokens keep their order."""
    if len(outputs) > 1:
        outputs.sort(key=lambda output: output.req_id not in firsts)


class EngineCore:
    """Continuous batching over one model; drive it with :meth:`step`."""

    def __init__(
        self, config: NanoVLLMConfig, model, proposer: Optional[Proposer] = None
    ) -> None:
        """``proposer``: draft tokens for speculative decoding from something
        other than config.speculative_model (tests script one)."""
        self.config = config
        self.model = model
        # A hybrid model (qwen35.py) keeps per-sequence states beside the KV
        # cache: a state slot per running sequence. KV reused from another
        # request would come without its state, so its prefix cache works
        # from checkpoints of the states (state_pool.py) and is off without
        # any.
        hybrid = getattr(model, "is_hybrid", False)
        # The model's own block attention launches for speculative steps
        # (config.speculative_block_launch; Qwen3.5's), set before any cycle
        # runs or is captured.
        if hasattr(model, "verify_launch_tuned"):
            model.verify_launch_tuned = _model_default(
                config.speculative_block_launch, model, "speculative_block_launch"
            )
        drafter = None
        if proposer is None and config.speculative_model:
            drafter = load_drafter(config, model)
        if config.num_kvcache_blocks == 0:
            config.num_kvcache_blocks = size_kv_cache(config, model, drafter)
        checkpoints: Optional[int] = 0
        # State checkpoints in KV blocks: num_state_checkpoints is the most at
        # a time (None: as many as the blocks hold), and the state slots past
        # the sequences' are staging slots.
        in_blocks = _checkpoints_in_blocks(config, model)
        if hybrid and config.enable_prefix_cache:
            if config.num_state_checkpoints is None and not in_blocks:  # not sized with the KV cache
                config.num_state_checkpoints = config.max_num_seqs
            checkpoints = config.num_state_checkpoints
            if checkpoints == 0:
                logger.info("nano-vLLM: prefix cache off (hybrid model without state checkpoints)")
        in_blocks = in_blocks and checkpoints != 0
        if drafter is not None:
            proposer = DFlashProposer(
                drafter,
                # Checkpoints in KV blocks use the drafter's bytes of a block too.
                drafter.new_paged_cache(config.num_kvcache_blocks, config.kvcache_block_size, single_tensor=in_blocks),
                config.num_speculative_tokens,
            )
        self.proposer = proposer
        num_draft_tokens = proposer.num_draft_tokens if proposer is not None else 0
        # The verify lengths a step can run: the whole block, and under the
        # adaptive policy the configured shorter ones (1: no drafts).
        verify_lens = {num_draft_tokens + 1}
        if config.speculative_policy == "adaptive":
            verify_lens.update(
                length for length in config.speculative_verify_lens if length <= num_draft_tokens
            )
        prompt_weight = config.speculative_prompt_weight
        if prompt_weight is None:  # the model's own: Qwen3.5 4, the rest 0
            prompt_weight = float(getattr(model, "speculative_prompt_weight", 0.0))
        self.spec_policy = (
            SpecPolicy(
                tuple(verify_lens),
                prompt_weight=prompt_weight,
                cost_per_length=_model_default(
                    config.speculative_cost_per_length, model, "speculative_cost_per_length"
                ),
            )
            if proposer is not None else None
        )
        # Decode rows run at each verify length (a row per sequence and step).
        self.spec_rows = dict.fromkeys(sorted(verify_lens), 0) if proposer is not None else {}
        # Steps and their milliseconds (as the policy times them) by kind:
        # plain, cycle, prompt (no decode rows), and the first two with
        # prompt rows (_mixed) or outside the graphs (_eager).
        self.spec_steps: dict[str, tuple[int, float]] = {}
        # A cycle can follow one still in flight when both are one graph.
        chain_cycles = (
            config.async_scheduling
            and config.speculative_chain
            and getattr(proposer, "device_only", False)
        )
        if (proposer is not None or hybrid) and hasattr(model, "extend_rope_table"):
            # The table covers every position a sequence reaches: up to
            # max_model_len, and with a proposer a verify pass's
            # num_draft_tokens past its anchor, which a cycle in flight leaves
            # up to as many past the last token the host knows. A hybrid
            # model loaded for fewer positions than this engine's
            # max_model_len (nano_q35.py loads one model for engines of
            # several lengths) would otherwise read past the table's end:
            # Q7a's offline decode at 8k-32k.
            model.extend_rope_table(config.max_model_len + 2 * num_draft_tokens)
            if drafter is not None:
                drafter.extend_rope_table(config.max_model_len + 2 * num_draft_tokens)
        Sequence.block_size = config.kvcache_block_size
        manager_cls = BlockManager
        if config.prefix_cache_backend == "cpp":
            from .radix_cpp import CppBlockManager as manager_cls
        self.block_manager = manager_cls(
            num_blocks=config.num_kvcache_blocks,
            block_size=config.kvcache_block_size,
            enable_prefix_cache=config.enable_prefix_cache and (not hybrid or checkpoints != 0),
        )
        if hybrid:
            from .state_pool import StatePool

            self.block_manager = StatePool(
                self.block_manager, config.max_num_seqs, checkpoints, config.state_checkpoint_interval,
                eviction=config.state_checkpoint_eviction,
                **({"memory": "kv", "staging": config.state_checkpoint_staging} if in_blocks else {}),
            )
        self.scheduler = Scheduler(
            block_manager=self.block_manager,
            max_num_seqs=config.max_num_seqs,
            max_num_batched_tokens=config.max_num_batched_tokens,
            policy=config.scheduling,
            num_draft_tokens=num_draft_tokens,
            chain_cycles=chain_cycles,
            fill_prefill_budget=config.fill_prefill_budget,
            share_prefill_budget=config.share_prefill_budget,
            backlog_prefill_tokens=config.backlog_prefill_tokens,
            backlog_max_num_batched_tokens=config.backlog_max_num_batched_tokens,
        )
        behind = (config.state_checkpoint_staging if in_blocks else checkpoints) if hybrid else 0
        self.paged_cache = model.new_paged_cache(
            num_blocks=config.num_kvcache_blocks,
            block_size=config.kvcache_block_size,
            # The sequences' state slots, then the checkpoints' (or the staging slots).
            **({"num_state_slots": config.max_num_seqs + behind} if hybrid else {}),
            **({"single_tensor": True} if in_blocks else {}),
        )
        if hybrid:
            self.block_manager.copy_states = self.paged_cache.copy_states
        if in_blocks:
            drafter_cache = getattr(proposer, "cache", None)
            others = (drafter_cache,) if getattr(drafter_cache, "kv", None) is not None else ()
            cache = self.paged_cache
            self.block_manager.keep_in_blocks(
                cache.keep_checkpoints_in_blocks(others), cache.store_states, cache.load_states, cache.zero_blocks
            )
            logger.info(
                "nano-vLLM state checkpoints in KV blocks: %d blocks each, at most %d; %d staging slots",
                self.block_manager.checkpoint_blocks, self.block_manager.num_checkpoints,
                config.state_checkpoint_staging,
            )
        self.model_runner = ModelRunner(
            model,
            self.paged_cache,
            self.block_manager,
            max_rows=config.max_num_seqs,
            seed=config.seed,
            proposer=proposer,
            draft_temperature=config.speculative_draft_temperature,
            verify_lens=tuple(verify_lens),
        )
        self.async_scheduling = config.async_scheduling
        self.chain_cycles = chain_cycles
        # Settings left at None are the model's own (qwen35.py: on; Llama: off).
        self.first_tokens_first = _model_default(config.first_tokens_first, model, "first_tokens_first")
        self._first_tokens: set[int] = set()  # sequences whose first token this step() returns
        self.drain_after_collect = _model_default(config.drain_after_collect, model, "drain_after_collect")
        self.send_collected_early = _model_default(config.send_collected_early, model, "send_collected_early")
        # Where the tokens a step collects before its launch go at once
        # (send_collected_early; run_core_process sets it). None: step()
        # returns them with the step's other outputs.
        self.output_sink: Optional[Callable[[list[RequestOutput]], None]] = None
        self.requests: dict[int, Sequence] = {}
        self._inbox: deque[tuple[str, object]] = deque()
        # The launched step not collected yet: its handle, rows and launch time.
        self._inflight: Optional[tuple[StepHandle, list[Row], float]] = None
        self._last_collected = 0.0  # when the last step's tokens arrived
        self._step_count = 0
        trace = os.environ.get(STEP_TRACE_ENV)
        self._trace = open(trace, "a", buffering=1) if trace else None  # one line per event
        self._trace_lock = threading.Lock()  # the core process's pipe reader writes events too
        window = os.environ.get(PROFILE_WINDOW_ENV, "").strip()
        self._profile: Optional[dict] = None
        if window:
            after, count = (int(part) for part in window.split(":"))
            self._profile = {"after": after, "count": count, "adds": 0, "stop_at": None}
        # PYTHON_PROFILE_ENV: a profile and a count by kind (small, large); made at the first such step.
        self._python_profile_path = os.environ.get(PYTHON_PROFILE_ENV) or None
        self._python_profiles: dict[str, list] = {}

    def _trace_event(self, event: str, **fields) -> None:
        if self._trace is not None:
            line = json.dumps({"t": time.time(), "ev": event, **fields}) + "\n"
            with self._trace_lock:
                self._trace.write(line)

    def capture_graphs(self) -> None:
        """Before serving on CUDA: compile the eager step's kernel variants,
        then capture the decode CUDA graphs, with a proposer the speculative
        cycle's, and the piecewise graphs for the other steps (unless
        enforce_eager). The speculative policy gets each graph's step time."""
        if self.model.device.type != "cuda":
            return
        self.model_runner.warm_up_eager(self.config.max_num_seqs, self.config.max_step_tokens)
        if self.config.enforce_eager:
            return
        max_batch = min(self.config.max_num_seqs, self.config.cuda_graph_max_bs)
        # With a proposer: only if a step may run without drafts.
        if self.spec_policy is None or 1 in self.spec_policy.verify_lens:
            self.model_runner.capture_decode_graphs(
                max_batch=max_batch, max_model_len=self.config.max_model_len
            )
        # Steps with prompt rows stay eager on a hybrid model: the piecewise
        # graphs cut a forward pass at every layer's attention, which three
        # layers in four of a hybrid model do not have.
        max_tokens = min(self.config.cuda_graph_max_tokens, self.config.max_num_batched_tokens)
        if max_tokens > 0 and not getattr(self.model, "is_hybrid", False):
            self.model_runner.capture_piecewise_graphs(max_tokens, max_rows=self.config.max_num_seqs)
        if self.proposer is not None:
            self.model_runner.capture_spec_graphs(
                max_batch=max_batch, max_model_len=self.config.max_model_len
            )
            if len(self.spec_policy.verify_lens) > 1:
                self.spec_policy.set_times(self.model_runner.profile_graphs())

    # --- frontend side (any thread) ------------------------------------------

    def add_request(self, request: EngineRequest) -> None:
        self._inbox.append(("add", request))

    def abort_requests(self, req_ids: list[int]) -> None:
        self._inbox.append(("abort", list(req_ids)))

    def has_work(self) -> bool:
        return (
            bool(self._inbox)
            or not self.scheduler.is_finished()
            or self._inflight is not None
        )

    # --- the step (one thread at a time) --------------------------------------

    def step(self) -> list[RequestOutput]:
        """Apply queued requests and aborts, then run one schedule -> launch ->
        collect -> postprocess round (async: launch this batch, collect the
        previous one). Never raises: failures become error outputs."""
        self._step_count += 1
        if self._profile is not None:
            self._profile_window()
        self._first_tokens.clear()
        with nvtx_range(f"engine_step_{self._step_count}"):
            outputs = self._drain_inbox()
            outputs += self._step()
        if self._first_tokens:
            # Also before the tokens of a step collected earlier in this call.
            _first_tokens_first(outputs, self._first_tokens)
        return outputs

    def _profile_window(self) -> None:
        profile = self._profile
        if profile["stop_at"] is None:
            if profile["adds"] >= profile["after"]:
                torch.cuda.profiler.start()
                profile["stop_at"] = self._step_count + profile["count"]
                logger.info("nano-vLLM: profiler on from step %d to %d", self._step_count, profile["stop_at"])
        elif self._step_count >= profile["stop_at"]:
            torch.cuda.profiler.stop()
            self._profile = None
            logger.info("nano-vLLM: profiler off at step %d", self._step_count)

    def _drain_inbox(self) -> list[RequestOutput]:
        outputs = []
        while self._inbox:
            kind, payload = self._inbox.popleft()
            if kind == "abort":
                for req_id in payload:
                    seq = self.requests.pop(req_id, None)
                    if seq is not None:
                        self.scheduler.abort(seq, "abort")
                continue
            request = payload
            seq = Sequence(
                prompt_token_ids=list(request.prompt_token_ids),
                sampling=request.sampling,
                eos_token_id=request.eos_token_ids,
                ignore_eos=request.sampling.ignore_eos,
                seq_id=request.req_id,
            )
            try:
                self.scheduler.add(seq)
            except ValueError as exc:  # can never fit in the KV cache
                outputs.append(RequestOutput(request.req_id, error=exc))
                continue
            self.requests[request.req_id] = seq
            if self._profile is not None:
                self._profile["adds"] += 1
            self._trace_event("add", req=request.req_id, prompt=len(request.prompt_token_ids))
        return outputs

    def _step(self) -> list[RequestOutput]:
        outputs: list[RequestOutput] = []
        draft_tokens, step = 0, {}
        chained = False
        if self.spec_policy is not None:
            # The decode rows the step will have, but for a preemption.
            decode_rows = min(len(self.scheduler.running), self.config.max_num_seqs)
            # Prompts waiting: the step will most likely have their rows too
            # (how many: the policy may weigh their wait).
            draft_tokens = self.spec_policy.choose(decode_rows, len(self.scheduler.waiting)) - 1
            step = {"draft_tokens": draft_tokens}
            cycle_inflight = self._inflight is not None and self._inflight[0].spec_seqs > 0
            chained = bool(draft_tokens) and cycle_inflight and self._chains(decode_rows, draft_tokens + 1)
            if (draft_tokens or cycle_inflight) and not chained:
                # A cycle starts from tokens the host knows, unless it
                # follows one in flight on the device; a plain step never
                # follows a cycle in flight.
                outputs += self._collect_inflight()
                if outputs and self.output_sink is not None:
                    # Not held through this step's launch (send_collected_early).
                    self.output_sink(outputs)
                    outputs = []
                if self.drain_after_collect and self._inbox:
                    # Requests that came while the step in flight ran: they
                    # can join this step, whose length is chosen again.
                    waiting = len(self.scheduler.waiting)
                    outputs += self._drain_inbox()
                    if len(self.scheduler.waiting) != waiting:
                        decode_rows = min(len(self.scheduler.running), self.config.max_num_seqs)
                        draft_tokens = self.spec_policy.choose(decode_rows, len(self.scheduler.waiting)) - 1
                        step = {"draft_tokens": draft_tokens}
        overlap = self.async_scheduling and (not draft_tokens or chained)
        try:
            with nvtx_range("schedule"):
                seqs, has_prefill = self.scheduler.schedule(**step)
        except Exception as exc:
            # Scheduler state for queued requests can't be trusted anymore.
            logger.exception("nano-vLLM schedule() failed; failing queued requests")
            return outputs + self._collect_inflight() + self._fail(
                [*self.scheduler.running, *self.scheduler.waiting], exc
            )
        launched = None
        if seqs:
            launched, failed = self._launch(seqs, has_prefill, draft_tokens, overlap)
            outputs += failed
        elif self._inflight is None:
            stuck = self.scheduler.unschedulable_head()
            if stuck is not None:
                outputs += self._fail(
                    [stuck],
                    RuntimeError(
                        "Request cannot be scheduled: it needs more KV blocks "
                        "than are free with nothing left to release"
                    ),
                )
        if overlap:
            outputs += self._collect_inflight()
            self._inflight = launched
        elif launched is not None:
            if self.chain_cycles and launched[0].chains:
                # Nothing is in flight: the next cycle may follow this one.
                self._inflight = launched
            else:
                outputs += self._complete(*launched)
        return outputs

    def _chains(self, decode_rows: int, block: int) -> bool:
        """Whether a cycle of ``block`` for up to ``decode_rows`` sequences
        can be launched behind the cycle in flight: it must be one graph (no
        prompt rows, which need the host's token ids, and a size the graphs
        cover), and it is not worth a GPU step when every row of the cycle
        in flight may be its sequence's last."""
        if not self.chain_cycles or self.scheduler.waiting:
            return False
        if not self.model_runner.has_spec_graph(decode_rows, block):
            return False
        return not all(
            row.seq.is_finished
            or row.seq.num_completion_tokens + row.drafted + 1 >= row.seq.sampling.max_tokens
            for row in self._inflight[1]
        )

    def _launch(
        self, seqs: list[Sequence], has_prefill: bool, draft_tokens: int = 0, overlap: bool = False
    ) -> tuple[Optional[tuple[StepHandle, list[Row], float]], list[RequestOutput]]:
        # A decode row whose input token is still in flight reads it from the
        # previous step's row on the device (a cycle's row: where the cycle
        # in flight leaves its sequence).
        gather = None
        if overlap:
            gather = [
                seq.pending_row if not seq.is_prefill and seq.num_inflight else -1
                for seq in seqs
            ]
        start = time.perf_counter()
        started = time.time() if self._trace is not None else 0.0
        prompt_tokens = sum(seq.num_scheduled_tokens for seq in seqs if seq.is_prefill)
        profile = None
        if self._python_profile_path is not None and prompt_tokens:
            profile = self._python_profile("small" if prompt_tokens <= PYTHON_PROFILE_SMALL else "large")
        try:
            if profile is not None:
                profile[0].enable()
            try:
                handle = self.model_runner.launch(
                    seqs, has_prefill, gather, draft_tokens if self.proposer is not None else None
                )
            finally:
                if profile is not None:
                    profile[0].disable()
                    self._python_profile_done(profile)
        except Exception as exc:
            logger.exception("nano-vLLM model step failed")
            return None, self._fail(seqs, exc)
        handle.prompt_tokens = prompt_tokens
        if self._trace is not None:
            # Before launched() moves the prompt rows' counters past this step.
            handle.trace_step = self._step_count
            self._trace_event(
                "launch", step=self._step_count, started=started, overlap=overlap,
                decode=sum(not seq.is_prefill for seq in seqs), draft=draft_tokens,
                chunks=[[seq.seq_id, seq.num_cached_tokens, seq.num_scheduled_tokens] for seq in seqs if seq.is_prefill],
            )
        rows = self.scheduler.launched(seqs)
        for index, row in enumerate(rows):
            if row.samples:
                row.seq.pending_row = index
        if self.proposer is not None:
            self.spec_rows[draft_tokens + 1] += sum(not seq.is_prefill for seq in seqs)
        return (handle, rows, start), []

    def _python_profile(self, kind: str) -> list:
        """[cProfile.Profile, steps profiled, file] for this kind of step (PYTHON_PROFILE_ENV)."""
        if kind not in self._python_profiles:
            import cProfile

            path = self._python_profile_path + ("" if kind == "small" else ".large")
            self._python_profiles[kind] = [cProfile.Profile(), 0, path]
        return self._python_profiles[kind]

    @staticmethod
    def _python_profile_done(profile: list) -> None:
        profile[1] += 1
        if profile[1] % PYTHON_PROFILE_DUMP_EVERY == 0:
            profile[0].dump_stats(profile[2])

    def _collect_inflight(self) -> list[RequestOutput]:
        if self._inflight is None:
            return []
        inflight, self._inflight = self._inflight, None
        return self._complete(*inflight)

    def _complete(self, handle: StepHandle, rows: list[Row], launched: float) -> list[RequestOutput]:
        try:
            token_ids = self.model_runner.collect(handle)
            self._trace_event("collect", step=getattr(handle, "trace_step", None))
            if self.spec_policy is not None:
                self._observe_step(handle, rows, token_ids, launched)
            with nvtx_range("postprocess"):
                emitted = self.scheduler.complete(rows, token_ids)
        except Exception as exc:
            logger.exception("nano-vLLM model step failed")
            return self._fail([row.seq for row in rows if not row.seq.is_finished], exc)
        outputs = []
        # A speculative row emits several tokens: the finish goes on the last.
        last = {seq.seq_id: index for index, (seq, _) in enumerate(emitted)}
        for index, (seq, token_id) in enumerate(emitted):
            ends = seq.is_finished and last[seq.seq_id] == index
            finish = seq.finish_reason if ends else None
            outputs.append(RequestOutput(seq.seq_id, token_id, finish))
            if finish is not None:
                self.requests.pop(seq.seq_id, None)
        if self.first_tokens_first:
            firsts = {seq.seq_id for seq, _ in emitted if seq.num_completion_tokens == 1}
            if firsts:
                self._first_tokens.update(firsts)
                _first_tokens_first(outputs, firsts)
        return outputs

    def _observe_step(
        self, handle: StepHandle, rows: list[Row], token_ids: list, launched: float
    ) -> None:
        """What a collected step tells the speculative policy: the drafts
        each cycle accepted (but for the rows about to be discarded, which
        ran past their sequence's end), and what a step that was one graph,
        or had prompt rows next to its decode rows, took.

        A step's time runs from the collection of the step before it: an
        overlapped step starts on the GPU then, and for the others it adds
        the host's work between two steps (finishing one, scheduling the
        next), which a cycle pays once for all its tokens. After an idle
        spell it runs from the launch.
        """
        now = time.perf_counter()
        idle = launched - self._last_collected > IDLE_GAP_S
        started, self._last_collected = (launched if idle else self._last_collected), now
        policy = self.spec_policy
        if handle.spec_seqs:
            policy.update(
                handle.block - 1,
                [
                    len(tokens) - 1
                    for row, tokens in zip(rows, token_ids[: handle.spec_seqs])
                    if not row.seq.is_finished
                ],
            )
        milliseconds = (now - started) * 1e3
        if handle.graph_size:
            policy.record(handle.graph_size, handle.block, milliseconds)
        elif handle.mixed:
            bucket = policy.bucket(handle.decode_seqs, handle.block)
            if bucket is not None:
                policy.record(
                    bucket, handle.block, milliseconds, mixed=True, prompt_tokens=handle.prompt_tokens
                )
        kind = "cycle" if handle.spec_seqs else "plain" if handle.decode_seqs else "prompt"
        if handle.mixed:
            kind += "_mixed"
        elif handle.decode_seqs and not handle.graph_size:
            kind += "_eager"
        count, total = self.spec_steps.get(kind, (0, 0.0))
        self.spec_steps[kind] = (count + 1, total + milliseconds)

    def _fail(self, seqs: list[Sequence], exc: BaseException) -> list[RequestOutput]:
        outputs = []
        for seq in seqs:
            try:
                self.scheduler.abort(seq, finish_reason="error")
            except Exception:  # still report the failure below
                logger.exception("Failed to release nano-vLLM sequence %s", seq.seq_id)
                seq.status = SequenceStatus.FINISHED
            self.requests.pop(seq.seq_id, None)
            outputs.append(RequestOutput(seq.seq_id, error=exc))
        return outputs

    def fail_all(self, exc: BaseException) -> list[RequestOutput]:
        self._drain_inbox()
        outputs = self._collect_inflight()
        return outputs + self._fail([*self.scheduler.running, *self.scheduler.waiting], exc)

    # --- utilities -------------------------------------------------------------

    def stats(self) -> dict:
        """KV block usage, prefix-cache counters and queue lengths."""
        active = [*self.scheduler.running, *(s for s in self.scheduler.waiting if s.block_table)]
        allocated = sum(len(seq.block_table) for seq in active) * self.block_manager.block_size
        filled = sum(min(seq.num_tokens, len(seq.block_table) * seq.block_size) for seq in active)
        spec = {}
        if self.proposer is not None:
            # As vLLM counts them: cycles, and the drafts the target accepted.
            spec = {
                "spec_num_drafts": self.scheduler.spec_cycles,
                "spec_num_draft_tokens": self.scheduler.spec_draft_tokens,
                "spec_num_accepted_tokens": self.scheduler.spec_accepted_tokens,
                # Cycles launched behind one that turned out to end their sequence.
                "spec_num_discarded": self.scheduler.spec_discarded,
                # Decode rows by the verify length of their step (1: no drafts).
                **{f"spec_rows_len_{length}": rows for length, rows in self.spec_rows.items()},
                **{f"spec_steps_{kind}": count for kind, (count, _) in self.spec_steps.items()},
                **{f"spec_step_ms_{kind}": round(ms, 1) for kind, (_, ms) in self.spec_steps.items()},
            }
        return {
            **self.block_manager.stats_dict(),
            **spec,
            # Allocated slots no token occupies: the tail of each last block.
            "kv_internal_fragmentation": 1 - filled / allocated if allocated else 0.0,
            **({"backlog_steps": self.scheduler.backlog_steps} if self.scheduler.backlog_prefill_tokens > 0 else {}),
            "num_running": len(self.scheduler.running),
            "num_waiting": len(self.scheduler.waiting),
            "num_preemptions": self.scheduler.num_preemptions,
        }

    @staticmethod
    def start_profile() -> None:
        """Open the cudaProfilerApi capture range (nsys/ncu); no-op off CUDA."""
        if torch.cuda.is_available():
            torch.cuda.cudart().cudaProfilerStart()

    @staticmethod
    def stop_profile() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()


def _hybrid_decode_peak(config: NanoVLLMConfig, model, cache) -> int:
    """Bytes a hybrid model's decode step allocates at its peak, for the
    largest batch a decode CUDA graph takes: one eager step of that many rows
    on ``cache``, all of them on its first block and state slot. The block
    tables are as wide as the graphs' (max_model_len): the PyTorch attention
    gathers a table's whole width."""
    rows = min(config.max_num_seqs, config.cuda_graph_max_bs)
    width = -(-config.max_model_len // config.kvcache_block_size)
    input_ids, positions, metadata = build_batch(
        input_ids=[0] * rows,
        positions=[1] * rows,
        slots=[1] * rows,
        block_tables=[[0] * width] * rows,
        context_lens=[2] * rows,
        query_lens=[1] * rows,
        is_prefill=False,
        null_block=cache.null_block,
        num_slots=cache.total_slots,
        device=model.device,
        state_slots=[0] * rows,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    model.forward_batch(input_ids, positions, cache, metadata)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


def _hybrid_prefill_peak(config: NanoVLLMConfig, model, cache, tokens: int) -> int:
    """Bytes a hybrid model's prefill step allocates at its peak when the
    step's tokens belong to many sequences: they go through the Gated DeltaNet
    layers as padded blocks of at most ``model.prefill_padding`` times the
    tokens, with a state per sequence. One eager step of max_num_seqs equally
    long sequences that fill that many token slots, all of them on ``cache``'s
    first blocks and state slot."""
    rows = min(config.max_num_seqs, tokens)
    length = -(-int(tokens * model.prefill_padding) // rows)
    blocks = -(-length // config.kvcache_block_size)
    input_ids, positions, metadata = build_batch(
        input_ids=[0] * (rows * length),
        positions=list(range(length)) * rows,
        slots=list(range(length)) * rows,
        block_tables=[list(range(blocks))] * rows,
        context_lens=[length] * rows,
        query_lens=[length] * rows,
        is_prefill=True,
        null_block=cache.null_block,
        num_slots=cache.total_slots,
        device=model.device,
        state_slots=[0] * rows,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    model.forward_batch(input_ids, positions, cache, metadata)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


@torch.inference_mode()
def size_kv_cache(config: NanoVLLMConfig, model, drafter=None) -> int:
    """KV blocks that fit in gpu_memory_utilization of the GPU.

    With a ``drafter`` (already loaded) every block also holds its layers'
    K/V in the drafter's pool.

    One eager prefill of max_num_batched_tokens tokens on a scratch cache
    measures the activation peak (and JIT-compiles the prefill kernels); the
    KV cache gets what is left of the budget after everything already on the
    GPU, that peak and KV_RESERVE_BYTES.

    A hybrid model with the prefix cache on shares what is left with its
    state checkpoints: config.num_state_checkpoints of them, or, when that is
    None, as many as fit in config.state_checkpoint_fraction of it while one
    max_model_len sequence still has its blocks (the number is written to
    config.num_state_checkpoints). With its checkpoints in KV blocks the
    blocks get all of it but the staging slots and the buffer a checkpoint
    passes through.
    """
    if model.device.type != "cuda":
        return CPU_KV_BLOCKS
    block_size = config.kvcache_block_size
    tokens = min(config.max_step_tokens, config.max_model_len)
    scratch_blocks = -(-tokens // block_size)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    cache = model.new_paged_cache(num_blocks=scratch_blocks, block_size=block_size)
    with_cache = torch.cuda.memory_allocated()
    input_ids, positions, metadata = build_batch(
        input_ids=[0] * tokens,
        positions=list(range(tokens)),
        slots=list(range(tokens)),
        block_tables=[list(range(scratch_blocks))],
        context_lens=[tokens],
        query_lens=[tokens],
        is_prefill=True,
        null_block=cache.null_block,
        num_slots=cache.total_slots,
        device=model.device,
    )
    model.forward_batch(input_ids, positions, cache, metadata)
    torch.cuda.synchronize()
    activation_peak = torch.cuda.max_memory_allocated() - with_cache
    graph_pool = decode_peak = 0
    if getattr(model, "is_hybrid", False):
        if config.max_num_seqs > 1:
            # The same tokens as several sequences: padded blocks, more states.
            activation_peak = max(activation_peak, _hybrid_prefill_peak(config, model, cache, tokens))
        # A decode step holds a few copies of every row's states at a time
        # (megabytes a row and layer). The decode CUDA graphs keep the largest
        # batch's in their pool for good; an eager step needs them while it runs.
        decode_peak = _hybrid_decode_peak(config, model, cache)
        activation_peak = max(activation_peak, decode_peak)
        graph_pool = 0 if config.enforce_eager else decode_peak
    del cache, input_ids, positions, metadata
    if drafter is not None:
        # A speculative cycle has logits for every verify and draft row. The
        # cycle's CUDA graphs keep one cycle's activations in their pool for
        # good; a step they do not cover needs the same again while it runs.
        spec_peak = _spec_cycle_peak(config, model, drafter)
        activation_peak = max(activation_peak, spec_peak)
        if config.enforce_eager:
            graph_pool = 0
        elif getattr(model, "is_hybrid", False):
            # A hybrid model's decode graphs keep their pool beside the cycles'.
            graph_pool += spec_peak
        else:
            graph_pool = spec_peak
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    # A hybrid model's state pool (a slot per sequence and the null slot)
    # comes out of the budget first, and only its attention layers hold KV.
    # With checkpoints in KV blocks the staging slots, and a checkpoint's
    # bytes for its buffer (the block it rounds up to is taken below), too.
    per_slot = getattr(model, "state_bytes_per_slot", 0)
    in_blocks = bool(per_slot) and _checkpoints_in_blocks(config, model) and config.num_state_checkpoints != 0
    staging = config.state_checkpoint_staging + 1 if in_blocks else 0
    state_pool = per_slot * (config.max_num_seqs + 1 + staging)
    budget = (
        config.gpu_memory_utilization * total
        - (total - free) - activation_peak - graph_pool - KV_RESERVE_BYTES - state_pool
    )
    per_block = PagedKVCache.bytes_per_block(
        getattr(model, "num_kv_layers", model.config.num_hidden_layers),
        block_size,
        model.config.num_key_value_heads,
        model.config.head_dim,
        model.dtype,
        model.kv_cache_dtype,
    )
    if drafter is not None:
        per_block += PagedKVCache.bytes_per_block(
            drafter.config.num_hidden_layers,
            block_size,
            drafter.config.num_key_value_heads,
            drafter.config.head_dim,
            drafter.dtype,
            drafter.kv_cache_dtype,
        )
    needed = -(-config.max_model_len // block_size)
    if state_pool and in_blocks:
        budget -= per_block
        logger.info(
            "nano-vLLM state pool: %d slots and %d staging slots, %.2f GiB with a checkpoint's buffer; state "
            "checkpoints in KV blocks; a decode step's peak %.2f GiB (%s)",
            config.max_num_seqs,
            config.state_checkpoint_staging,
            (state_pool + per_block) / 1024**3,
            decode_peak / 1024**3,
            "eager" if config.enforce_eager else "kept by the decode graphs",
        )
    elif state_pool:
        checkpoints = 0
        if config.enable_prefix_cache:
            checkpoints = config.num_state_checkpoints
            if checkpoints is None:
                share = min(config.state_checkpoint_fraction * budget, budget - needed * per_block)
                checkpoints = config.num_state_checkpoints = max(0, int(share // per_slot))
        budget -= checkpoints * per_slot
        logger.info(
            "nano-vLLM state pool: %d slots, %.2f GiB; %d state checkpoints, %.2f GiB; "
            "a decode step's peak %.2f GiB (%s)",
            config.max_num_seqs,
            state_pool / 1024**3,
            checkpoints,
            checkpoints * per_slot / 1024**3,
            decode_peak / 1024**3,
            "eager" if config.enforce_eager else "kept by the decode graphs",
        )
    num_blocks = int(budget // per_block)
    if num_blocks < needed:
        # What took the budget, so a failed run's log says (the INFO lines below come after this).
        gib = 1024**3
        raise RuntimeError(
            f"Only {max(num_blocks, 0)} KV blocks fit in gpu_memory_utilization="
            f"{config.gpu_memory_utilization} but one max_model_len sequence needs "
            f"{needed}; raise gpu_memory_utilization or lower max_model_len "
            f"(of {total / gib:.2f} GiB: {(total - free) / gib:.2f} already on the GPU, "
            f"PyTorch allocated {torch.cuda.memory_allocated() / gib:.2f}, reserved "
            f"{torch.cuda.memory_reserved() / gib:.2f}; activation peak {activation_peak / gib:.2f} "
            f"for {tokens} tokens, graph pool {graph_pool / gib:.2f}, decode peak {decode_peak / gib:.2f}, "
            f"state pool {state_pool / gib:.2f}, reserve {KV_RESERVE_BYTES / gib:.2f})"
        )
    # Of what is already on the GPU, PyTorch holds the reserved part; reserved
    # but not allocated is cached blocks in segments empty_cache could not release.
    logger.info(
        "nano-vLLM KV cache: %d blocks (%d tokens, %.2f GiB); %.2f GiB already on the "
        "GPU of %.2f GiB (PyTorch reserved %.2f, allocated %.2f), activation peak %.2f GiB "
        "for %d tokens (allocated before: %.2f GiB)",
        num_blocks,
        num_blocks * block_size,
        num_blocks * per_block / 1024**3,
        (total - free) / 1024**3,
        total / 1024**3,
        torch.cuda.memory_reserved() / 1024**3,
        torch.cuda.memory_allocated() / 1024**3,
        activation_peak / 1024**3,
        tokens,
        before / 1024**3,
    )
    return num_blocks


def _spec_cycle_peak(config: NanoVLLMConfig, model, drafter) -> int:
    """Peak activation bytes of one eager speculative cycle of max_num_seqs
    sequences, on scratch caches (it also compiles that cycle's kernels)."""
    block_size = config.kvcache_block_size
    proposer = DFlashProposer(
        drafter, drafter.new_paged_cache(1, block_size), config.num_speculative_tokens
    )
    runner = ModelRunner(
        model, model.new_paged_cache(num_blocks=1, block_size=block_size), None,
        max_rows=config.max_num_seqs, proposer=proposer,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    runner.null_spec_cycle(config.max_num_seqs)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


def load_model(config: NanoVLLMConfig):
    from .model import NanoLlamaForCausalLM
    from .qwen35 import NanoQwen35ForCausalLM, is_qwen35_checkpoint

    model_cls = NanoQwen35ForCausalLM if is_qwen35_checkpoint(config.model_name) else NanoLlamaForCausalLM
    return model_cls.from_pretrained(
        config.model_name,
        dtype=config.dtype,
        device=config.device,
        use_triton=config.use_triton,
        attention_backend=config.attention_backend,
        max_model_len=config.max_model_len,
        linear_backend=config.linear_backend,
        weight_quant=config.weight_quant,
        kv_cache_dtype=config.kv_cache_dtype,
        lm_head_quant=config.lm_head_quant,
    )


def load_drafter(config: NanoVLLMConfig, model):
    """config.speculative_model next to the loaded target ``model``."""
    from .dflash import DFlashDrafter

    tuned = _model_default(config.speculative_block_launch, model, "speculative_block_launch")
    drafter = DFlashDrafter.from_pretrained(
        config.speculative_model, model, weight_quant=config.speculative_weight_quant,
        quant_max_rows=config.speculative_quant_max_rows, head_quant=config.speculative_head_quant,
        layer_attention=_model_default(config.speculative_layer_attention, model, "speculative_layer_attention"),
        # A target without its own drafter launch (Llama) leaves the tiers alone.
        block_launch=getattr(model, "drafter_block_launch", None) if tuned else None,
    )
    model.check_tap_layers(tuple(drafter.config.target_layer_ids))
    return drafter


# --- the core in its own process ---------------------------------------------
#
# Frontend -> core: ("add", EngineRequest), ("abort", [req_id]),
#                   ("utility", call_id, name), ("shutdown",)
# Core -> frontend: ("ready", {"num_blocks": n, "lookahead": k, "fast_stream_output": b}),
#                   ("outputs", [RequestOutput], stats | None),
#                   ("utility", call_id, result), ("dead", traceback text)

STATS_INTERVAL_S = 0.25


def run_core_process(config: NanoVLLMConfig, inbox, outbox) -> None:
    """Entry point of the engine-core process (multiprocessing spawn target).

    A busy loop: drain the pipe (blocking only when idle), step, send the
    step's outputs. Ctrl-C goes to the frontend, which shuts the core down;
    the core also exits when the frontend's end of the pipe closes.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s - core[{os.getpid()}] %(name)s - %(levelname)s - %(message)s",
    )
    try:
        core = EngineCore(config, load_model(config))
        core.capture_graphs()
        log_compiles_from_now()
        if core.send_collected_early:
            core.output_sink = lambda outputs: _send_outputs(core, outbox, outputs, None, early=True)
        outbox.send((
            "ready",
            {
                "num_blocks": core.block_manager.num_blocks,
                "lookahead": core.scheduler.max_lookahead,
                # A frontend setting the model decides (the frontend has no model).
                "fast_stream_output": _model_default(config.fast_stream_output, core.model, "fast_stream_output"),
            },
        ))
        if config.core_reader_thread:
            _serve_with_reader(core, inbox, outbox)
            return
        last_stats = 0.0
        while True:
            # Block for the next message only when there is nothing to step.
            while inbox.poll(0 if core.has_work() else None):
                message = inbox.recv()
                kind = message[0]
                if kind == "add":
                    core._trace_event("inbox", req=message[1].req_id)
                    core.add_request(message[1])
                elif kind == "abort":
                    core.abort_requests(message[1])
                elif kind == "utility":
                    outbox.send(("utility", message[1], _utility(core, message[2])))
                elif kind == "shutdown":
                    return
            if not core.has_work():
                continue
            outputs = core.step()
            now = time.monotonic()
            idle = not core.has_work()
            stats = None
            if idle or now - last_stats >= STATS_INTERVAL_S:
                stats, last_stats = core.stats(), now
            if outputs or stats is not None:
                _send_outputs(core, outbox, outputs, stats)
    except (EOFError, BrokenPipeError):
        return  # the frontend went away
    except BaseException:
        try:
            outbox.send(("dead", traceback.format_exc()))
        except Exception:
            pass
        raise


def _serve_with_reader(core: EngineCore, inbox, outbox) -> None:
    """run_core_process's loop with config.core_reader_thread: a thread reads
    the pipe as messages come and puts requests and aborts straight into the
    core's inbox (EngineCore.add_request takes them from any thread), so the
    frontend's sends never wait for a step to end. Utility calls and the
    shutdown go to this loop, which runs them between steps as before."""
    control: deque[tuple] = deque()
    wake = threading.Event()

    def read() -> None:
        try:
            while True:
                message = inbox.recv()
                kind = message[0]
                if kind == "add":
                    core._trace_event("inbox", req=message[1].req_id)
                    core.add_request(message[1])
                elif kind == "abort":
                    core.abort_requests(message[1])
                else:
                    control.append(message)
                wake.set()
                if kind == "shutdown":
                    return
        except (EOFError, OSError):  # the frontend went away
            control.append(("shutdown",))
        except BaseException:
            control.append(("failed", traceback.format_exc()))
        wake.set()

    threading.Thread(target=read, name="nano-vllm-core-pipe", daemon=True).start()
    last_stats = 0.0
    while True:
        while control:
            message = control.popleft()
            kind = message[0]
            if kind == "shutdown":
                return
            if kind == "failed":
                raise RuntimeError(f"reading the frontend's pipe failed:\n{message[1]}")
            if kind == "utility":
                outbox.send(("utility", message[1], _utility(core, message[2])))
        if not core.has_work():
            # Cleared before has_work is asked again: a message that lands
            # after that sets it, and this wait returns at once.
            wake.wait()
            wake.clear()
            continue
        outputs = core.step()
        now = time.monotonic()
        stats = None
        if not core.has_work() or now - last_stats >= STATS_INTERVAL_S:
            stats, last_stats = core.stats(), now
        if outputs or stats is not None:
            _send_outputs(core, outbox, outputs, stats)


def _send_outputs(core: EngineCore, outbox, outputs: list[RequestOutput], stats, early: bool = False) -> None:
    """One ("outputs", ...) message; ``early``: tokens a step collected
    before its launch (EngineCore.output_sink)."""
    for output in outputs:
        if output.error is not None:  # a plain exception survives pickling
            output.error = RuntimeError(f"{type(output.error).__name__}: {output.error}")
    core._trace_event("send", n=len(outputs), early=early)
    outbox.send(("outputs", outputs, stats))


def _utility(core: EngineCore, name: str):
    if name == "stats":
        return core.stats()
    if name == "start_profile":
        core.start_profile()
    elif name == "stop_profile":
        core.stop_profile()
    elif name == "reset_prefix_cache":
        return core.block_manager.reset_prefix_cache()
    return None


def request_from_sequence(seq: Sequence) -> EngineRequest:
    """The core's copy of a frontend sequence (stop strings stay behind)."""
    return EngineRequest(
        req_id=seq.seq_id,
        prompt_token_ids=list(seq.prompt_token_ids),
        sampling=replace(seq.sampling, stop=None),
        eos_token_ids=tuple(sorted(seq.eos_token_ids)),
    )
