#!/usr/bin/env python3
"""State checkpoints in slots of their own against checkpoints in KV blocks, without a GPU.

The engine's own Scheduler, BlockManager and StatePool with real token ids; only the model is
missing (closed loops need no clock), as in checkpoint_replay.py. The memory is the A100's with
Qwen3.5-9B AWQ, no drafter and max_model_len 20,480 (run q7a):

- slots: 22,827 KV blocks of 16 tokens and 231 checkpoint slots (the default: half of what is left
  for both), 49.1 MiB each;
- kv: the same bytes as KV blocks, less 16 staging slots and a checkpoint's buffer: 43,851 blocks,
  99 of them a checkpoint.

Workloads, each on a fresh server unless said:

- W4 c64 after its warm-up (64 prompts of 1,024 random tokens and 32 output tokens): 64 prompts of
  1,024 random tokens and 8,192 output tokens, all at once. Preemptions, and the tokens computed
  again for them (a preempted sequence starts over from its deepest checkpoint);
- W2b (checkpoint_replay.py: 48 prefixes of 4,096 tokens, four prompts each with 256 of their own,
  16 clients, 128 output tokens, after 300 prompts of 1,024): the prompts whose prefix had been
  sent before and that started from no checkpoint, and the prompt tokens skipped;
- W2b after W4 c64, on the server W4 c64 left;
- W2b at c64 with 4,096 output tokens: 64 sequences' own 4,352 tokens (17,408 blocks) beside the
  48 prefixes of 4,096 (12,288 blocks), more than the slots' 22,827 blocks hold.

    python benchmarks/qwen35/memory_replay.py [--seeds 2]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from serving.nano_vllm.block_manager import BlockManager  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.scheduler import Scheduler  # noqa: E402
from serving.nano_vllm.sequence import Sequence  # noqa: E402
from serving.nano_vllm.state_pool import StatePool  # noqa: E402

BLOCK = 16
SEQS = 64
BUDGET = 1536  # Qwen's default max_num_batched_tokens (S18)
MEMORY = {
    "slots": {"blocks": 22827, "checkpoints": 231},
    "kv": {"blocks": 43851, "checkpoint_blocks": 99, "staging": 16},
}


def server(memory: str, interval: int = 1024) -> tuple[StatePool, Scheduler]:
    Sequence.block_size = BLOCK
    spec = MEMORY[memory]
    manager = BlockManager(num_blocks=spec["blocks"], block_size=BLOCK, enable_prefix_cache=True)
    if memory == "slots":
        pool = StatePool(manager, SEQS, spec["checkpoints"], interval)
    else:
        pool = StatePool(
            manager, SEQS, None, interval, memory="kv", staging=spec["staging"],
            checkpoint_blocks=spec["checkpoint_blocks"],
        )
    return pool, Scheduler(pool, SEQS, BUDGET, policy="mixed", fill_prefill_budget=True)


def serve(pool: StatePool, scheduler: Scheduler, jobs: list[tuple], clients: int) -> dict:
    """Run ``jobs`` ((prefix id or None, prompt, output tokens)) with ``clients`` in a closed loop."""
    live: dict[int, Sequence] = {}
    seen: set[int] = set()
    arrived = 0
    result = {"returning": 0, "missed": 0, "skipped": 0, "steps": 0}
    preempted = scheduler.num_preemptions
    recompute = pool.stats_dict()["recompute_query_tokens"] - pool.stats_dict()["recompute_hit_tokens"]

    def arrive() -> None:
        nonlocal arrived
        prefix, prompt, output = jobs[arrived]
        arrived += 1
        seq = Sequence(list(prompt), SamplingOptions(max_tokens=output), ignore_eos=True)
        seq.prefix, seq.counted = prefix, False
        live[seq.seq_id] = seq
        scheduler.add(seq)

    for _ in range(min(clients, len(jobs))):
        arrive()
    while live:
        seqs, _ = scheduler.schedule()
        result["steps"] += 1
        for seq in seqs:
            if not seq.is_prefill:
                continue
            start = seq.num_cached_tokens
            if seq.prefix is not None and not seq.counted:
                seq.counted = True
                if seq.prefix in seen:
                    result["returning"] += 1
                    result["missed"] += start == 0
                    result["skipped"] += start
                seen.add(seq.prefix)
            pool.checkpoints_for_step(seq, start, start + seq.num_scheduled_tokens)
        pool.store_checkpoints()  # the model runner, after the step's forward pass
        for seq, _token in scheduler.postprocess(seqs, [5] * len(seqs)):
            if seq.is_finished:
                del live[seq.seq_id]
                if arrived < len(jobs):
                    arrive()
    stats = pool.stats_dict()
    result["preemptions"] = scheduler.num_preemptions - preempted
    result["recomputed"] = stats["recompute_query_tokens"] - stats["recompute_hit_tokens"] - recompute
    result["checkpoints"] = pool.num_state_checkpoints
    return result


def w4_c64(rng: random.Random) -> list[list[tuple]]:
    def prompt() -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(1024)]

    return [[(None, prompt(), 32) for _ in range(64)], [(None, prompt(), 8192) for _ in range(64)]]


def w2b(rng: random.Random, output: int = 128) -> list[tuple]:
    def tokens(count: int) -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(count)]

    heads = [tokens(4096) for _ in range(48)]
    before = [(None, tokens(1024), 128) for _ in range(300)]
    workload = [(p, heads[p] + tokens(256), output) for p in range(48) for _ in range(4)]
    rng.shuffle(workload)
    return before + workload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=2)
    args = parser.parse_args()
    print("| case | memory | seed | preemptions | tokens computed again | returning prompts | from no checkpoint "
          "| prompt tokens skipped | checkpoints at the end | steps |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for seed in range(args.seeds):
        for memory in ("slots", "kv"):
            cases = []
            pool, scheduler = server(memory)
            warm, level = w4_c64(random.Random(seed))
            serve(pool, scheduler, warm, 64)
            cases.append(("W4 c64", serve(pool, scheduler, level, 64)))
            cases.append(("W2b after W4 c64", serve(pool, scheduler, w2b(random.Random(100 + seed)), 16)))
            pool, scheduler = server(memory)
            cases.append(("W2b", serve(pool, scheduler, w2b(random.Random(100 + seed)), 16)))
            pool, scheduler = server(memory)
            cases.append(("W2b c64, 4,096 out", serve(pool, scheduler, w2b(random.Random(100 + seed), 4096), 64)))
            for name, r in cases:
                print(f"| {name} | {memory} | {seed} | {r['preemptions']} | {r['recomputed']:,} | {r['returning']} | "
                      f"{r['missed']} | {r['skipped']:,} | {r['checkpoints']} | {r['steps']:,} |", flush=True)


if __name__ == "__main__":
    main()
