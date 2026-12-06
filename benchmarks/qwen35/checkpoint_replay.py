#!/usr/bin/env python3
"""Which prompts of a prefix-sharing workload find a state checkpoint to start from (no GPU).

W2b (48 prefixes of 4,096 tokens, four prompts each with 256 tokens of their own, 16 clients in a
closed loop) goes through the engine's own Scheduler, BlockManager and StatePool with real token
ids; only the model is missing (a closed loop needs no clock: a client sends its next prompt when
its last one finishes, whatever a step takes). Before it the server has run other
prompts, which fill the checkpoints: 300 of 1,024 tokens, each once (--warm once) or each twice
(--warm twice, as W1's repeated prompts: half of them start from a checkpoint).

For each case and state_checkpoint_eviction, over --seeds shuffles: the prompts whose prefix had
been sent before and that started from nothing, the prompt tokens they could have skipped, and
the checkpoints written.

    python benchmarks/qwen35/checkpoint_replay.py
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
from serving.nano_vllm.state_pool import CHECKPOINT_EVICTIONS, StatePool  # noqa: E402

BLOCK = 16


def replay(
    seed: int, eviction: str, checkpoints: int = 241, interval: int = 1024, blocks: int = 23755, budget: int = 2048,
    prefixes: int = 48, repeats: int = 4, prefix_len: int = 4096, suffix_len: int = 256, clients: int = 16,
    warm: int = 300, warm_twice: bool = False, output: int = 128,
) -> dict:
    rng = random.Random(seed)
    Sequence.block_size = BLOCK
    pool = StatePool(
        BlockManager(num_blocks=blocks, block_size=BLOCK, enable_prefix_cache=True), 64, checkpoints, interval,
        eviction=eviction,
    )
    scheduler = Scheduler(pool, 64, budget, policy="mixed", fill_prefill_budget=True)

    def tokens(count: int) -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(count)]

    heads = [tokens(prefix_len) for _ in range(prefixes)]
    before = [(None, tokens(1024)) for _ in range(warm)]
    if warm_twice:
        before += [(None, list(prompt)) for _, prompt in before]
        rng.shuffle(before)
    workload = [(p, heads[p] + tokens(suffix_len)) for p in range(prefixes) for _ in range(repeats)]
    rng.shuffle(workload)
    jobs = before + workload
    live: dict[int, Sequence] = {}
    seen: set[int] = set()
    arrived = 0
    result = {"returning": 0, "missed": 0, "skipped": 0, "possible": 0}
    base = None

    def arrive() -> None:
        nonlocal arrived
        prefix, prompt = jobs[arrived]
        arrived += 1
        seq = Sequence(list(prompt), SamplingOptions(max_tokens=output), ignore_eos=True)
        seq.prefix, seq.counted = prefix, False
        live[seq.seq_id] = seq
        scheduler.add(seq)

    for _ in range(clients):
        arrive()
    while live:
        if base is None and arrived > len(before):
            base = dict(pool.stats_dict())
        seqs, _ = scheduler.schedule()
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
                    result["possible"] += prefix_len // BLOCK * BLOCK
                seen.add(seq.prefix)
            pool.checkpoints_for_step(seq, start, start + seq.num_scheduled_tokens)
        for seq, _token in scheduler.postprocess(seqs, [5] * len(seqs)):
            if seq.is_finished:
                del live[seq.seq_id]
                if arrived < len(jobs):
                    arrive()
    stats = pool.stats_dict()
    result["written"] = stats["state_checkpoints_written"] - base["state_checkpoints_written"]
    return result


CASES = {
    "W2b": {},
    "W2b after repeated prompts": {"warm_twice": True},
    "W2b, 32 clients": {"clients": 32},
    "W2b, 120 checkpoints": {"checkpoints": 120},
    "prefixes of 4,000 tokens": {"prefix_len": 4000},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=6)
    args = parser.parse_args()
    print("| case | eviction | returning prompts | started from nothing | prompt tokens skipped | of | checkpoints written |")
    print("|---|---|---|---|---|---|---|")
    for name, case in CASES.items():
        for eviction in reversed(CHECKPOINT_EVICTIONS):
            runs = [replay(seed, eviction, **case) for seed in range(args.seeds)]
            total = {key: sum(run[key] for run in runs) for key in runs[0]}
            print(
                f"| {name} | {eviction} | {total['returning']} | {total['missed']} | {total['skipped']:,} | "
                f"{total['possible']:,} | {total['written']} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
