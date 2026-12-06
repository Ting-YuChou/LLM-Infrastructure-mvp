#!/usr/bin/env python3
"""Offline vLLM decode steps for Qwen3.5-9B (Q0).

benchmarks/phase0/vllm_offline.py with what this model needs: the vision
tower left out, several batch sizes on one loaded model (--runs), and a way to
time a step when the engine no longer exposes one. The step loop itself
(run_steps: engine.step() timed one by one, the profiler range and NVTX step
ranges of the profiled pass) is phase 0's.

  python vllm_offline_q35.py --model <dir> --label vllm_bf16 \
      --runs 1:128:256,16:1024:256,64:1024:256 --out offline/vllm_bf16.json
  nsys profile --capture-range=cudaProfilerApi ... python vllm_offline_q35.py \
      --model <dir> --label vllm_bf16_b1 --runs 1:128:256 --profile-steps 64 --out r.json

Each run prints "Q35_OFFLINE {json}". With --profile-steps the last run gets a
second pass whose decode steps sit between cudaProfilerStart/Stop.
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase0"))

import vllm  # noqa: E402
from vllm import LLM  # noqa: E402
from vllm_offline import run_steps, sampling  # noqa: E402

# How to leave the vision tower out, newest spelling first; {} loads it.
TEXT_ONLY = (
    {"language_model_only": True},
    {"limit_mm_per_prompt": {"image": 0, "video": 0}},
    {},
)


def load(args, max_len: int):
    kwargs = dict(
        model=args.model,
        enforce_eager=args.eager,
        max_model_len=max(4096, max_len + 16),
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=0,
        **json.loads(args.llm_kwargs),
    )
    error = None
    for text_only in TEXT_ONLY:
        try:
            return LLM(**kwargs, **text_only), text_only
        except TypeError as e:  # this vLLM does not know the argument
            error = e
            print(f"LLM() refused {text_only}: {e}", flush=True)
    raise error


def timed_generate(llm, prompts, output_len: int) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    llm.generate(prompts, sampling(output_len), use_tqdm=False)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def one_run(llm, batch: int, input_len: int, output_len: int, profile_steps: int) -> dict:
    rng = random.Random(0)
    prompts = [
        {"prompt_token_ids": [rng.randrange(1000, 100000) for _ in range(input_len)]}
        for _ in range(batch)
    ]
    llm.generate(prompts, sampling(output_len), use_tqdm=False)  # warm-up
    result = {"batch": batch, "input_len": input_len, "output_len": output_len}
    try:
        timing = run_steps(llm, prompts, output_len)
        # Pure decode steps: every request has its first token; the last step
        # (requests finishing, outputs flushed) is left out.
        decode = [r["s"] for r in timing if r["decode"]][:-1]
        prefill = [r["s"] for r in timing if not r["decode"]]
        result.update(
            method="engine_step",
            prefill_steps=len(prefill),
            prefill_s=sum(prefill),
            decode_steps=len(decode),
            decode_ms_per_step=statistics.fmean(decode) * 1e3,
            decode_ms_p50=statistics.median(decode) * 1e3,
        )
        if profile_steps:
            profiled = run_steps(llm, prompts, output_len, profile_steps=profile_steps)
            result["profiled_decode_ms_per_step"] = statistics.fmean(r["s"] for r in profiled if r["decode"]) * 1e3
    except (AttributeError, NotImplementedError) as e:
        # No engine.step() to drive: two generations that differ only in their
        # output length differ by (long - short) decode steps.
        print(f"engine.step() unavailable ({e!r}); timing by output-length difference", flush=True)
        short = max(8, output_len // 4)
        t_short = min(timed_generate(llm, prompts, short) for _ in range(2))
        t_long = min(timed_generate(llm, prompts, output_len) for _ in range(2))
        result.update(
            method="generate_difference",
            decode_steps=output_len - short,
            decode_ms_per_step=(t_long - t_short) / (output_len - short) * 1e3,
            generate_s={"short": t_short, "long": t_long, "short_len": short},
        )
        if profile_steps:  # the whole of a short generation, its prefill included
            torch.cuda.profiler.start()
            torch.cuda.nvtx.range_push("measured")
            timed_generate(llm, prompts, min(output_len, profile_steps))
            torch.cuda.nvtx.range_pop()
            torch.cuda.profiler.stop()
    result["decode_tok_per_s"] = batch / (result["decode_ms_per_step"] / 1e3)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--runs", default="1:128:256", help="batch:input_len:output_len,...")
    parser.add_argument("--eager", action="store_true", help="disable CUDA graphs")
    parser.add_argument("--profile-steps", type=int, default=0, help="profile this many decode steps of the last run")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--llm-kwargs", default="{}", help="JSON of extra LLM() arguments")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    runs = [tuple(int(x) for x in spec.split(":")) for spec in args.runs.split(",")]
    start = time.perf_counter()
    llm, text_only = load(args, max(i + o for _, i, o in runs))
    load_s = time.perf_counter() - start
    try:
        quantization = llm.llm_engine.model_config.quantization
    except AttributeError:
        quantization = None
    common = {
        "engine": "vllm",
        "vllm": vllm.__version__,
        "label": args.label,
        "model": os.path.basename(args.model.rstrip("/")),
        "quantization": quantization,
        "cuda_graphs": not args.eager,
        "text_only": text_only,
        "load_s": round(load_s, 1),
    }
    results = []
    for index, (batch, input_len, output_len) in enumerate(runs):
        last = index == len(runs) - 1
        try:
            row = one_run(llm, batch, input_len, output_len, args.profile_steps if last else 0)
        except Exception as e:  # e.g. out of memory at a large batch: the other runs still count
            traceback.print_exc()
            row = {"batch": batch, "input_len": input_len, "output_len": output_len, "error": repr(e)[:300]}
        row = {**common, **row}
        results.append(row)
        print("Q35_OFFLINE " + json.dumps(row), flush=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    if any("error" in r for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
