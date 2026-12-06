#!/usr/bin/env python3
"""Where W2b's time goes: the engine's own scheduler on W2b, with a clock from measured step costs (no GPU).

W2b (vLLM's prefix_repetition: 48 prefixes of 4,096 tokens, four prompts each with 256 tokens of
their own, 128 output tokens, 16 clients in a closed loop) goes through the Scheduler, BlockManager
and StatePool as checkpoint_replay.py does it, and each step is given the time the A100 took for
such a step (COSTS, from runs s7 and s9). That gives the steps the server ran, how long each kind
took, and the clients' TTFT and inter-token latency, for the server's settings and for others.

The cost of a step, ms (every number from the A100):
- decode rows alone: 5.9 + 0.12 a row + 2.1e-5 per token of context they attend to (ITL p50 of
  W1 c=1, W1 c=16 and W2b in s7: 6.12, 8.04, 9.16);
- a step with prefill rows: the 4-bit products of all its rows (kbench in s9: gemm_w4g32 to 896
  rows, about 70 us a row; past them dequantize + cuBLAS, 21.1 ms + 49.3 us a row), 9.4 ms of the
  rest of the pass, 18.6 us a prefill token for everything else (Gated DeltaNet, norms), and
  3.9 ns for each pair of prefill token and token it attends to; the decode rows' attention as
  above. Fitted to s9's prefill of 1 x 1,024 (0.100 s) and 16 x 1,024 in steps of 8,192 (0.587 s
  a step); it gives 16 x 1,024 in steps of 2,048 within 3%, and 1 x 4,352 in three steps 5% high.

    python benchmarks/qwen35/w2b_replay.py [--pipelined]

--pipelined replays the engine as S13 served it (async scheduling, the core in its own process):
a host timeline beside the GPU's. The host schedules and launches step N+1 (a decode step's graph
in HOST.decode; a prompt step's eager kernels in HOST.prompt_base + HOST.prompt_row a row of
Python) while the GPU runs step N, then collects N's tokens; the GPU starts N+1 when N is done and
its first kernels are there. A launch waits while the queue is full: it ends no sooner than when
the GPU has HOST.queue_share of the step's work left (S13's trace: a 2,048-row step launches in
134 ms of ~175 on the GPU, an 8,192-row one in 389 of ~526). A request reaches the scheduler
HOST.frontend after the frontend has tokenized it (HOST.tokenize, one prompt after another) and
sent it down the pipe to the core, which the core reads only between steps: with HOST.pipe_bytes
a send that does not fit waits for that, and the frontend with it (three W2b requests fill
Linux's 64 KB; S13's trace has four reaching the core at each step and the frontend receiving
nothing meanwhile). pipe_bytes=0 is the core reading its pipe on a thread of its own;
batch_tokenize=P the frontend tokenizing every request that has come in as one batch on a worker
thread (the tokenizer's batch call runs P prompts at a time and leaves the event loop free);
tokenize_threads=K each request tokenized as it comes in on one of K worker threads. A
token reaches the client HOST.collect after its step is collected. Its variants are the policies
for the time cache hits lose in S13: collect_first (collect a step in flight that finishes
prompts before launching a large step behind it, whose launch would hold their first tokens), the
frontend's tokenizing and pipe, and cheaper prefill steps. (Short prompts first in the budget was
tried with a scheduler option and dropped.)
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from serving.nano_vllm.block_manager import BlockManager  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.scheduler import Scheduler  # noqa: E402
from serving.nano_vllm.sequence import Sequence  # noqa: E402
from serving.nano_vllm.state_pool import StatePool  # noqa: E402

BLOCK = 16


@dataclass(frozen=True)
class Costs:
    decode_base: float = 5.9  # ms
    decode_row: float = 0.12
    context: float = 2.1e-5  # a decode row's token of context
    small_gemm_row: float = 0.0696  # gemm_w4g32, up to kernel_rows rows
    kernel_rows: int = 896
    dequantize: float = 21.1  # dequantize + cuBLAS: its fixed part
    cublas_row: float = 0.0493
    pass_rest: float = 9.4
    prefill_token: float = 0.0186
    attention_pair: float = 3.9e-6

    def gemm(self, rows: int) -> float:
        if rows <= self.kernel_rows:
            return self.small_gemm_row * rows
        return self.dequantize + self.cublas_row * rows


COSTS = Costs()


@dataclass
class Step:
    decode_rows: int
    decode_context: int
    chunks: list[tuple[int, int]]  # (first position, tokens) of each prefill chunk
    ms: float = 0.0
    parts: dict = field(default_factory=dict)


def step_ms(step: Step, costs: Costs) -> tuple[float, dict]:
    attend = costs.context * step.decode_context
    if not step.chunks:
        parts = {"decode": costs.decode_base + costs.decode_row * step.decode_rows + attend}
        return sum(parts.values()), parts
    tokens = sum(n for _, n in step.chunks)
    rows = tokens + step.decode_rows
    gemm = costs.gemm(rows)
    fixed = costs.dequantize if rows > costs.kernel_rows else 0.0
    parts = {
        "dequantize (fixed)": fixed,
        "products": gemm - fixed,
        "rest of the pass (fixed)": costs.pass_rest,
        "prefill tokens": costs.prefill_token * tokens,
        "attention": costs.attention_pair * sum(n * (start + n / 2) for start, n in step.chunks) + attend,
    }
    return sum(parts.values()), parts


def replay(
    seed: int = 0, budget: int = 2048, fill: bool = True, share: bool = False, costs: Costs = COSTS,
    checkpoints: int = 241, interval: int = 1024, blocks: int = 23755, prefixes: int = 48, repeats: int = 4,
    prefix_len: int = 4096, suffix_len: int = 256, clients: int = 16, warm: int = 300, output: int = 128,
) -> dict:
    rng = random.Random(seed)
    Sequence.block_size = BLOCK
    pool = StatePool(
        BlockManager(num_blocks=blocks, block_size=BLOCK, enable_prefix_cache=True), 64, checkpoints, interval,
    )
    scheduler = Scheduler(pool, 64, budget, policy="mixed", fill_prefill_budget=fill, share_prefill_budget=share)

    def tokens(count: int) -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(count)]

    heads = [tokens(prefix_len) for _ in range(prefixes)]
    before = [tokens(1024) for _ in range(warm)]
    workload = [heads[p] + tokens(suffix_len) for p in range(prefixes) for _ in range(repeats)]
    rng.shuffle(workload)
    jobs = [(False, p) for p in before] + [(True, p) for p in workload]
    live: dict[int, Sequence] = {}
    arrived = 0
    clock = 0.0
    start = None
    steps: list[Step] = []
    ttft: list[float] = []
    itl: list[float] = []

    def arrive() -> None:
        nonlocal arrived
        timed, prompt = jobs[arrived]
        arrived += 1
        seq = Sequence(list(prompt), SamplingOptions(max_tokens=output), ignore_eos=True)
        seq.timed, seq.arrival, seq.last = timed, clock, None
        live[seq.seq_id] = seq
        scheduler.add(seq)

    for _ in range(clients):
        arrive()
    while live:
        if start is None and jobs[arrived - 1][0]:
            start = clock  # the first W2b prompt has arrived
        seqs, _ = scheduler.schedule()
        decodes = [seq for seq in seqs if not seq.is_prefill]
        chunks = []
        for seq in seqs:
            if seq.is_prefill:
                first = seq.num_cached_tokens
                chunks.append((first, seq.num_scheduled_tokens))
                pool.checkpoints_for_step(seq, first, first + seq.num_scheduled_tokens)
        step = Step(len(decodes), sum(seq.num_tokens for seq in decodes), chunks)
        step.ms, step.parts = step_ms(step, costs)
        clock += step.ms
        if start is not None:
            steps.append(step)
        for seq, _token in scheduler.postprocess(seqs, [5] * len(seqs)):
            if seq.timed:
                if seq.last is None:
                    ttft.append(clock - seq.arrival)
                else:
                    itl.append(clock - seq.last)
            seq.last = clock
            if seq.is_finished:
                del live[seq.seq_id]
                if arrived < len(jobs):
                    arrive()
    seconds = (clock - start) / 1e3
    prefill_steps = [s for s in steps if s.chunks]
    parts: dict[str, float] = {}
    for s in steps:
        for key, value in s.parts.items():
            parts[key] = parts.get(key, 0.0) + value / 1e3
    itl.sort()
    return {
        "seconds": seconds,
        "tok_s": len(workload) * output / seconds,
        "steps": len(steps),
        "prefill_steps": len(prefill_steps),
        "past_kernel_rows": sum(1 for s in prefill_steps if sum(n for _, n in s.chunks) + s.decode_rows > costs.kernel_rows),
        "prefill_tokens": sum(n for s in prefill_steps for _, n in s.chunks),
        "ttft_p50": statistics.median(ttft),
        "ttft_mean": statistics.fmean(ttft),
        "itl_p50": itl[len(itl) // 2],
        "itl_mean": statistics.fmean(itl),
        "itl_p99": itl[int(len(itl) * 0.99)],
        "parts": parts,
        "sizes": sorted(sum(n for _, n in s.chunks) for s in prefill_steps),
    }


@dataclass(frozen=True)
class Host:
    decode: float = 1.3  # ms: schedule and launch a decode step (its graph)
    prompt_base: float = 35.5  # ms: an eager prompt step's Python
    prompt_row: float = 0.0065
    queue_share: float = 0.25  # the GPU work of a step still queued when its launch returns
    collect: float = 1.0  # ms from a step's tokens on the host to the client (and the next step)
    tokenize: float = 26.0  # ms the frontend takes to tokenize a W2b prompt, one prompt at a time
    tokenize_warm: float = 6.0  # a warm-up prompt (1,024 tokens)
    frontend: float = 5.0  # ms more from a tokenized request to the scheduler (HTTP, the pipe)
    batch_tokenize: int = 0  # P > 0: the frontend tokenizes what has come in as one batch, P at a time, off its loop
    tokenize_threads: int = 0  # K > 0: each request tokenized as it comes in, on one of K threads (off the loop)
    pipe_bytes: int = 65536  # the pipe to the core (Linux's default); 0: the core reads it all the time
    request_byte: float = 4.5  # pickled bytes a prompt token (19.5 KB for W2b's 4,352)


HOST = Host()


def replay_pipelined(
    seed: int = 0, budget: int = 2048, fill: bool = True, costs: Costs = COSTS, host: Host = HOST,
    collect_first: int = 0, log: list | None = None,
    checkpoints: int = 241, interval: int = 1024, blocks: int = 23755, prefixes: int = 48, repeats: int = 4,
    prefix_len: int = 4096, suffix_len: int = 256, clients: int = 16, warm: int = 300, output: int = 128,
) -> dict:
    """collect_first R > 0: when the step in flight finishes a prompt and the next step would have
    more than R rows, collect the step in flight before scheduling the next one. ``warm`` prompts
    of 1,024 tokens run first (what the server served before W2b: W1 and W1u on the 2,048 server
    in S13, 452 prompts, nothing on the 8,192 one); W2b's clients then all start at once, as
    vllm bench serve starts them, which makes its prompts arrive in waves."""
    rng = random.Random(seed)
    Sequence.block_size = BLOCK
    pool = StatePool(
        BlockManager(num_blocks=blocks, block_size=BLOCK, enable_prefix_cache=True), 64, checkpoints, interval,
    )
    scheduler = Scheduler(pool, 64, budget, policy="mixed", fill_prefill_budget=fill)

    def prompt_left(seq: Sequence) -> int:
        if seq.block_table:
            return seq.num_tokens - seq.num_cached_tokens
        cached = pool.can_allocate(seq)
        return 0 if cached == -1 else seq.num_tokens - cached * BLOCK

    def tokens(count: int) -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(count)]

    heads = [tokens(prefix_len) for _ in range(prefixes)]
    before = [tokens(1024) for _ in range(warm)]
    workload = [heads[p] + tokens(suffix_len) for p in range(prefixes) for _ in range(repeats)]
    rng.shuffle(workload)
    jobs = [(False, p) for p in before] + [(True, p) for p in workload]
    sent: dict[int, float] = {}
    queue: list[int] = []  # jobs the clients sent, the frontend's queue
    pipe: list[tuple[float, int]] = []  # (when it is in the pipe, job)
    blocked: list[int] = []  # the job whose send waits for the core to read the pipe
    live: dict[int, Sequence] = {}
    next_job = 0
    ttft: list[float] = []
    itl: list[float] = []
    hits: list[float] = []
    launches: dict[str, list[float]] = {"decode": [], "prompt <= 896": [], "prompt > 896": []}
    start = None
    early = 0  # collect_first's early collections

    frontend_free = 0.0
    threads = [0.0] * max(1, host.tokenize_threads)

    def send(at: float) -> None:
        nonlocal next_job
        if next_job < len(jobs):
            sent[next_job] = at
            queue.append(next_job)
            next_job += 1

    def size(job: int) -> float:
        return host.request_byte * len(jobs[job][1])

    def frontend(until: float) -> None:
        """The frontend tokenizes and sends what it can by ``until``."""
        nonlocal frontend_free
        if host.tokenize_threads:
            while queue:
                job = queue[0]
                begin = max(min(threads), sent[job])
                done = begin + (host.tokenize if jobs[job][0] else host.tokenize_warm)
                if done > until:
                    return
                queue.pop(0)
                threads[threads.index(min(threads))] = done
                pipe.append((done + host.frontend, job))
            return
        if host.batch_tokenize:
            while queue:
                begin = max(frontend_free, sent[queue[0]])
                batch = [job for job in queue if sent[job] <= begin]
                each = max(host.tokenize if jobs[job][0] else host.tokenize_warm for job in batch)
                done = begin + each * -(-len(batch) // host.batch_tokenize)
                if done > until:
                    return
                del queue[:len(batch)]
                frontend_free = done
                pipe.extend((done + host.frontend, job) for job in batch)
            return
        while queue and not blocked:
            job = queue[0]
            done = max(frontend_free, sent[job]) + (host.tokenize if jobs[job][0] else host.tokenize_warm)
            if done > until:
                return
            queue.pop(0)
            frontend_free = done
            if host.pipe_bytes and sum(size(j) for _, j in pipe) + size(job) > host.pipe_bytes:
                blocked.append(job)
                return
            pipe.append((done + host.frontend, job))

    def read(at: float) -> list[int]:
        """The core reads its pipe at ``at``: what is in it by then, and a send that waited."""
        nonlocal frontend_free
        frontend(at)
        jobs_now = [job for t, job in pipe if t <= at]
        pipe[:] = [(t, job) for t, job in pipe if t > at]
        if blocked:
            jobs_now.append(blocked.pop())
            frontend_free = max(frontend_free, at)
        return jobs_now

    def waiting_work() -> bool:
        return bool(queue or pipe or blocked)

    def next_arrival() -> float:
        frontend(float("inf")) if not blocked else None
        return min(t for t, _ in pipe) if pipe else frontend_free

    def collect(flight: dict, at: float) -> float:
        """The step in flight's tokens reach the clients at ``at`` + collect; when the host goes on."""
        nonlocal start
        done = at + host.collect
        for seq, _token in scheduler.complete(flight["rows"], [5] * len(flight["rows"])):
            if seq.timed:
                if start is None:
                    start = seq.sent
                if seq.last is None:
                    ttft.append(done - seq.sent)
                    if seq.hit:
                        hits.append(done - seq.sent)
                else:
                    itl.append(done - seq.last)
            seq.last = done
            if seq.is_finished:
                del live[seq.seq_id]
                if next_job < len(jobs) and jobs[next_job][0] == seq.timed:  # the same phase
                    send(done)
        return done

    for _ in range(clients):
        send(0.0)
    h = gpu_end = 0.0
    flight = None
    while live or waiting_work() or flight is not None or next_job < len(jobs):
        if not live and not waiting_work() and flight is None:
            # The warm-up is done: W2b's clients start together.
            for _ in range(clients):
                send(h)
            continue
        for job in read(h):
            timed, prompt = jobs[job]
            seq = Sequence(list(prompt), SamplingOptions(max_tokens=output), ignore_eos=True)
            seq.timed, seq.sent, seq.last = timed, sent[job], None
            seq.hit = pool.can_allocate(seq) > 0
            live[seq.seq_id] = seq
            scheduler.add(seq)
            if log is not None and timed:
                log.append((h, "add", seq.seq_id, seq.hit))
        if collect_first and flight is not None and flight["first"]:
            ahead = len(scheduler.running) + sum(map(prompt_left, scheduler.waiting))
            if min(ahead, budget) > collect_first:
                h = collect(flight, max(h, flight["gpu_end"]))
                flight = None
                early += 1
                continue
        seqs, _ = scheduler.schedule()
        if not seqs:
            if flight is not None:
                h = collect(flight, max(h, flight["gpu_end"]))
                flight = None
            elif waiting_work():
                h = max(h, next_arrival())
            continue
        decodes = [seq for seq in seqs if not seq.is_prefill]
        chunks, first = [], False
        for seq in seqs:
            if seq.is_prefill:
                begin = seq.num_cached_tokens
                chunks.append((begin, seq.num_scheduled_tokens))
                pool.checkpoints_for_step(seq, begin, begin + seq.num_scheduled_tokens)
                first |= begin + seq.num_scheduled_tokens == seq.num_tokens
        step = Step(len(decodes), sum(seq.num_tokens for seq in decodes), chunks)
        gpu, _ = step_ms(step, costs)
        rows = len(decodes) + sum(n for _, n in chunks)
        python = host.decode if not chunks else host.prompt_base + host.prompt_row * rows
        end = max(max(gpu_end, h + 0.5) + gpu, h + python + 0.5)
        launch_end = h + python if not chunks else max(h + python, end - host.queue_share * gpu)
        if start is not None:
            kind = "decode" if not chunks else ("prompt <= 896" if rows <= costs.kernel_rows else "prompt > 896")
            launches[kind].append(launch_end - h)
        if log is not None and start is not None:
            log.append((h, "step", len(decodes), [(seq.seq_id, seq.num_cached_tokens, seq.num_scheduled_tokens)
                                                for seq in seqs if seq.is_prefill], launch_end - h, gpu))
        gpu_end = end
        launched = {"rows": scheduler.launched(seqs), "gpu_end": end, "first": first}
        if flight is not None:
            h = collect(flight, max(launch_end, flight["gpu_end"]))
        else:
            h = launch_end
        flight = launched
    seconds = (gpu_end - start) / 1e3
    itl.sort()
    return {
        "seconds": seconds,
        "tok_s": len(workload) * output / seconds,
        "ttft_p50": statistics.median(ttft),
        "ttft_mean": statistics.fmean(ttft),
        "hit_p50": statistics.median(hits),
        "hit_p90": sorted(hits)[int(0.9 * len(hits))],
        "itl_p50": itl[len(itl) // 2],
        "itl_p99": itl[int(len(itl) * 0.99)],
        "early": early,
        "launch_p50": {k: statistics.median(v) for k, v in launches.items() if v},
    }


_TOK3 = replace(HOST, tokenize=3.0)
PIPELINED = {
    "2,048": {"warm": 452},
    "2,048, collect first": {"warm": 452, "collect_first": 896},
    "2,048, the core reads its pipe on a thread": {"warm": 452, "host": replace(HOST, pipe_bytes=0)},
    "2,048, 16 tokenizer threads": {"warm": 452, "host": replace(HOST, tokenize_threads=16, pipe_bytes=0)},
    "2,048, tokenizing 3 ms": {"warm": 452, "host": _TOK3},
    "2,048, prefill cheaper (no dequantize, GEMM rows -20%, prefill tokens -30%)": {
        "warm": 452, "costs": replace(COSTS, dequantize=0.0, cublas_row=COSTS.cublas_row * 0.8,
                                      prefill_token=COSTS.prefill_token * 0.7)},
    "8,192": {"budget": 8192, "warm": 0},
    "8,192, collect first": {"budget": 8192, "warm": 0, "collect_first": 896},
}
MEASURED = {"2,048": (656.4, 309.3, 676.7, 183.3), "8,192": (666.9, 309.7, 980.0, 214.2)}  # S13, nano mp


VARIANTS = {
    "budget 2,048 (served in s7)": {},
    "budget 4,096": {"budget": 4096},
    "budget 8,192": {"budget": 8192},
    "budget 8,192, a prompt waits for the next step": {"budget": 8192, "fill": False},
    "budget 8,192, shared": {"budget": 8192, "share": True},
    "budget 2,048, no dequantization": {"costs": Costs(dequantize=0.0)},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--pipelined", action="store_true", help="the async engine's two timelines (S13)")
    args = parser.parse_args()
    if args.pipelined:
        print("| variant | tok/s | TTFT p50 / mean ms | hits' TTFT p50 / p90 ms | ITL p50 / p99 ms | early collects | "
              "launch p50 ms: decode / prompt <= 896 / > 896 |")
        print("|---|---|---|---|---|---|---|")
        for name, (tok_s, p50, mean, itl99) in MEASURED.items():
            print(f"| S13 measured, {name} | {tok_s} | {p50:.0f} / {mean:.0f} | | - / {itl99:.0f} | | |")
        for name, variant in PIPELINED.items():
            runs = [replay_pipelined(seed, **variant) for seed in range(args.seeds)]

            def avg(key: str) -> float:
                return statistics.fmean(run[key] for run in runs)

            launch = " / ".join(f"{statistics.fmean(r['launch_p50'].get(k, 0) for r in runs):.0f}"
                                for k in ("decode", "prompt <= 896", "prompt > 896"))
            print(f"| {name} | {avg('tok_s'):.1f} | {avg('ttft_p50'):.0f} / {avg('ttft_mean'):.0f} | "
                  f"{avg('hit_p50'):.0f} / {avg('hit_p90'):.0f} | {avg('itl_p50'):.2f} / {avg('itl_p99'):.0f} | "
                  f"{avg('early'):.0f} | {launch} |", flush=True)
        return
    print("| variant | s | tok/s | steps | with prefill | past 896 rows | TTFT p50 / mean ms | ITL p50 / mean / p99 ms | "
          "prefill steps' fixed costs s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, variant in VARIANTS.items():
        runs = [replay(seed, **variant) for seed in range(args.seeds)]

        def avg(key: str) -> float:
            return statistics.fmean(run[key] for run in runs)

        fixed = statistics.fmean(run["parts"].get("dequantize (fixed)", 0) + run["parts"].get("rest of the pass (fixed)", 0)
                                 for run in runs)
        print(
            f"| {name} | {avg('seconds'):.2f} | {avg('tok_s'):.1f} | {avg('steps'):.0f} | {avg('prefill_steps'):.0f} | "
            f"{avg('past_kernel_rows'):.0f} | {avg('ttft_p50'):.0f} / {avg('ttft_mean'):.0f} | "
            f"{avg('itl_p50'):.2f} / {avg('itl_mean'):.1f} / {avg('itl_p99'):.0f} | {fixed:.2f} |",
            flush=True,
        )
    run = replay(0)
    print("\nbudget 2,048, seed 0, seconds by part:", {key: round(value, 2) for key, value in run["parts"].items()})


if __name__ == "__main__":
    main()
