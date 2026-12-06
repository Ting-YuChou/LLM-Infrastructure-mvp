#!/usr/bin/env python3
"""nano_vllm on Qwen3.5-9B: is it the same model, and how fast is its decode step (Q1, Q2).

Commands, each on one loaded BF16 checkpoint:

  parity   transformers' model and nano_vllm on the same wikitext chunks, one
           after the other on the GPU: top-1 agreement and logit differences
           over every position, then a greedy continuation from transformers,
           nano's static path and nano's engine (paged path). Prints
           "Q35_PARITY {json}".
  quality  wikitext-2 perplexity through nano's static path (--engine hf:
           through transformers; paged: through the paths the engine serves
           with, the first --backends entry, in prompt batches of
           --prefill-chunk tokens and, for the last --tail positions, decode
           batches of a token; the static path keeps full-precision KV, so
           an 8-bit KV cache, --kv-cache-dtype fp8 (int8 codes unless
           NANO_KV_CODEC=fp8), is only measured there) on the chunks
           quality_vllm_q35.py scored (same <out>/chunks.pt), added to the
           same quality.json: the top-1 agreement is against vLLM's row when
           that ran first. Prints
           "Q35_QUALITY {json}".
  top1     the share of positions where two quality runs' top-1 tokens agree,
           for every pair of the given <out>/top1/<label>.pt files (runs that
           scored the same chunks; needs no model).
  decode   the engine core's decode ms/step per batch (--runs b:in:out,...) for
           each --backends entry, each of --modes: graph (the decode CUDA
           graphs, K1) or eager, and each of --scheduling: async (a step is
           launched before the one before it is collected, the engine's
           default and vLLM's; the host's work hides behind the GPU's) or
           sync (K1 to K4's rows: the host's work adds to every step). A row
           has the host's own time per step (host_ms_per_step: the step
           without its wait for the GPU) and, with graphs, the graph's replay
           alone, back to back, on the inputs of a step that decoded every
           prompt (graph_replay_ms: the GPU's time for the model, at the
           run's context lengths, without the sampler). --temperature,
           --top-p and --top-k sample instead of taking the argmax. Prints
           "Q35_OFFLINE {json}" rows like vLLM's. A combination that fails is
           reported and the next one runs. Each combination runs in a process
           of its own, which loads the model again: the engines of one process
           share PyTorch's caching allocator, and in run q6c the one after
           b=128 found 19.9 GiB that empty_cache() could not return and no KV
           block for b=256; --same-process runs them all in this
           one. --profile-steps N runs the last
           combination once more with N of its decode steps between
           cudaProfilerStart/Stop, for nsys --capture-range=cudaProfilerApi
           (--profile-replay: N replays of its graph instead, as K1 to K4
           profiled).

  prefill  the engine core's prefill time for --runs b:in (b prompts of ``in``
           tokens, or of lo-hi tokens each, and one output token, so every
           step is a prefill step), for each --budgets entry
           (max_num_batched_tokens) and each of --variants, how a step's
           sequences go through the Gated DeltaNet layers (kernel:
           kernels/gdn_prefill.py, its own delta rule; rule: the same with
           the delta rule as kernels/gdn_rule.py's CUDA kernel in the steps
           --rule-tiers names, the model's own tiers by default;
           large[@rows[:ahead]]: rule, with the 4-bit products of steps past
           `rows` rows through kernels/csrc/w4a16_g32_large.cu's kernel, its
           loads `ahead` tiles ahead, instead of the dequantized weight; groups: the
           chunked rule as PyTorch operations, sequences in padded groups;
           single: the same, one sequence at a time): seconds and tokens/s,
           the faster of two passes, then one
           more pass with the model's stages timed between synchronizes (where
           the time goes; a stage's time includes the stages it calls). The
           first --backends entry. Prints "Q35_PREFILL {json}".

  head     K5's go / no-go, before any kernel is written: wikitext chunks through
           nano's static path, the inputs of the lm_head at every position
           kept, then for coarse copies of the head (int8 a row, as
           kernels/w8a16.py quantizes it; int8 by 128; int4 by 32 and by
           128): how many vocab rows a provable bound keeps per position.
           The bound: |x . W_v - x . W'_v| <= |x| (|W_v - W'_v| + c |W_v|)
           (Cauchy-Schwarz on the coarse copy W'; c covers two fp32 sums of
           K terms with an error of 2^-23 an add), and a row v is dropped
           when its coarse logit plus its bound is below the largest coarse
           logit minus its bound, less two bf16 ulps there. Also whether
           the full head's token (bf16 logits, the first of equal ones)
           always stays among them, how loose the bound is at that token,
           and the full head against the int8 and 4-bit heads' products at
           1, 16 and 64 rows (CUDA graph replays). Prints "Q35_HEAD {json}".

  head2    K5's gate with the kernels (kernels/two_stage_head.py): --positions
           positions of wikitext (--split, train by default: about 2.4M
           tokens) through nano's static path a chunk at a time, the
           lm_head's inputs in blocks of 16 rows (a cycle's) through the
           bf16 head (kernels/linear.py's GEMV) and the two-stage head,
           all greedy: the argmax must be the same at every position and
           each candidate's logit the same bits. Also the candidates per
           position, the rows past the capacity (they take the full head),
           the load-time check, and both heads' times at 1 and 16 rows on
           the first chunk's inputs (CUDA graph replays; greedy, and with a
           sampled row, which takes the full head). Prints "Q35_HEAD2 {json}".

  longctx  Q7's check of positions past 8,192, through the paths
           the engine serves with (the first --backends entry, default
           triton:cuda), never nano's static path, whose attention holds an
           L x L score matrix (17 GB a layer at 16k). --chunks wikitext
           chunks of --length tokens, each in prompt batches of
           --prefill-chunk tokens with the cache holding what came before
           (as chunked prefill runs them): the next token's NLL and argmax
           at every position, the perplexity by --buckets of positions
           (written as quality_vllm_q35.py's rows, for the same table as
           vLLM's at --length); then for the first --decode-chunks chunks
           the same tokens with the last --tail positions as one decode
           batch each (the decode kernel's splits over the long context):
           their argmax and logits against the prompt batches'. Last, an
           engine with its decode CUDA graphs and one without greedy-decode
           --greedy-tokens tokens after the first chunk's first
           length - tail tokens: the first token where they differ. Prints
           "Q35_LONGCTX {json}".

A --backends entry is attention:linear[:gdn[:norm[:fuse]]]: the attention and
linear backends of the engine config; "triton" (the Gated DeltaNet decode
kernel, K2) or "torch" (the reference operations) for the Gated DeltaNet
layers' decode rows; "triton" (the fused norm kernels) or "torch" for the
norms and residual adds; "triton" (K8: the attention layers' query and key
norms, rotation, cache write and gate, and the BF16 rows of a 4-bit
projection, as kernels), "attention" (those without the dense rows kernel) or
"torch" for those. Left out, gdn follows attention, norm follows gdn and fuse
follows norm.

  python nano_q35.py parity --model <bf16 dir> --out results/nano
  python nano_q35.py parity --model <w4a dir> --reference dequant --name parity_w4a --out results/nano
  python nano_q35.py quality --model <bf16 dir> --label nano_bf16 --out results/quality
  python nano_q35.py decode --model <bf16 dir> --runs 1:128:128,16:1024:128 --out results/offline/nano.json
  python nano_q35.py longctx --model <w4a dir> --tokenizer <bf16 dir> --length 16384 --out results/quality/long16k
Needs this repo on PYTHONPATH (src.serving.nano_vllm).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import random
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from quality_vllm_q35 import chunks, position_buckets, record  # noqa: E402

from src.serving.nano_vllm import NanoVLLMConfig, SamplingOptions  # noqa: E402
from src.serving.nano_vllm.core import EngineCore, EngineRequest  # noqa: E402
from src.serving.nano_vllm.qwen35 import (  # noqa: E402
    HybridPagedCache,
    NanoQwen35ForCausalLM,
    check_kv_pairs,
    verified_gdn_chunk_build,
    verified_gdn_rule_build,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_nano(args) -> NanoQwen35ForCausalLM:
    start = time.perf_counter()
    model = NanoQwen35ForCausalLM.from_pretrained(
        args.model, dtype=args.dtype, device=DEVICE, attention_backend="torch", linear_backend="torch",
        max_model_len=args.max_model_len, kv_cache_dtype=args.kv_cache_dtype,
    )
    print(f"nano loaded in {time.perf_counter() - start:.1f} s; {gpu_gb():.2f} GiB allocated", flush=True)
    return model


def gpu_gb() -> float:
    return torch.cuda.memory_allocated() / 1024**3 if DEVICE == "cuda" else 0.0


def synchronize() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def free_gpu() -> None:
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# --- transformers -----------------------------------------------------------


def load_hf(model_dir: str, dtype: torch.dtype):
    """transformers' model: the text-only class when it loads this checkpoint,
    else the multimodal one (called with input_ids only)."""
    import transformers

    errors = []
    # The released checkpoint is the multimodal one; a text-only save loads as the causal LM.
    for name in ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM", "AutoModelForImageTextToText"):
        cls = getattr(transformers, name, None)
        if cls is None:
            errors.append(f"{name}: not in transformers {transformers.__version__}")
            continue
        try:
            try:
                model, info = cls.from_pretrained(model_dir, dtype=dtype, output_loading_info=True)
            except TypeError:  # transformers 4 spells it torch_dtype
                model, info = cls.from_pretrained(model_dir, torch_dtype=dtype, output_loading_info=True)
        except Exception as exc:  # the next class may fit the checkpoint
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        missing = [key for key in info["missing_keys"] if "visual" not in key]
        missing += [str(key) for key in info.get("mismatched_keys", ())]
        if missing:
            errors.append(f"{name}: {len(missing)} missing or mismatched keys, e.g. {missing[:3]}")
            del model
            continue
        print(f"transformers {transformers.__version__}: {name}", flush=True)
        return model.to(DEVICE).eval(), name
    raise RuntimeError("no transformers class loads this checkpoint: " + "; ".join(errors))


@torch.inference_mode()
def hf_reference(args, data: list[list[int]], prompt: list[int]) -> dict:
    model, name = load_hf(args.model, torch.bfloat16 if DEVICE == "cuda" else torch.float32)
    logits = []
    start = time.perf_counter()
    for chunk in data:
        ids = torch.tensor([chunk], device=DEVICE)
        logits.append(model(input_ids=ids).logits[0].float().cpu())
    forward_s = time.perf_counter() - start
    generated = model.generate(
        torch.tensor([prompt], device=DEVICE), max_new_tokens=args.greedy_tokens, do_sample=False, use_cache=True
    )[0, len(prompt) :].tolist()
    del model
    free_gpu()
    return {"class": name, "logits": logits, "greedy": generated, "forward_s": forward_s}


# --- nano ---------------------------------------------------------------------


@torch.inference_mode()
def dequant_reference(model, args, data: list[list[int]], prompt: list[int]) -> dict:
    """A quantized checkpoint's reference: nano itself with every 4-bit product
    through the dequantized weight and cuBLAS (kernels/w4a16_g32.py's path for
    what its kernel does not take). transformers does not load these
    checkpoints as the engines run them, and what is in question is the kernel."""
    from src.serving.nano_vllm.kernels import w4a16_g32

    saved = w4a16_g32.W4G32_CONFIG["max_rows"]
    w4a16_g32.W4G32_CONFIG["max_rows"] = 0
    try:
        cache = model.new_cache(1, args.length)
        start = time.perf_counter()
        logits = [model.forward(torch.tensor([chunk], device=model.device), cache)[0].float().cpu() for chunk in data]
        forward_s = time.perf_counter() - start
        greedy = static_greedy(model, prompt, args.greedy_tokens)
    finally:
        w4a16_g32.W4G32_CONFIG["max_rows"] = saved
    return {"class": "nano, dequantized weights", "logits": logits, "greedy": greedy, "forward_s": forward_s}


@torch.inference_mode()
def static_greedy(model, prompt: list[int], max_tokens: int) -> list[int]:
    cache = model.new_cache(1, len(prompt) + max_tokens)
    logits = model.forward(torch.tensor([prompt], device=model.device), cache)
    tokens = []
    for step in range(max_tokens):
        tokens.append(int(logits[0, -1].argmax()))
        if step + 1 < max_tokens:
            logits = model.forward(
                torch.tensor([[tokens[-1]]], device=model.device), cache, start_pos=len(prompt) + step
            )
    return tokens


def engine_config(args, max_num_seqs: int, **overrides) -> NanoVLLMConfig:
    settings = dict(
        model_name=args.model, dtype=args.dtype, device=DEVICE, max_model_len=args.max_model_len,
        max_num_seqs=max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization, async_scheduling=False, eager_load=False,
        # Every prompt here is new: no state checkpoints, as in the runs before the hybrid prefix cache.
        enable_prefix_cache=False, kv_cache_dtype=args.kv_cache_dtype,
    )
    return NanoVLLMConfig(**{**settings, **overrides})


def drive(
    core: EngineCore,
    prompts: list[list[int]],
    max_tokens: int,
    first_id: int = 0,
    sampling: dict | None = None,
    profile_steps: int = 0,
    inputs: dict | None = None,
) -> tuple[list[list[int]], list[dict]]:
    """Run ``prompts`` to ``max_tokens`` each (EOS ignored; ``sampling``:
    SamplingOptions fields, default greedy); the tokens per request and one
    record per model step: rows, prefill or not, seconds of the core.step()
    call that collected it and of that call's wait for the GPU (collect_s).
    With async scheduling a call launches one step and collects the one
    before it, and it lasts as long as the collected step ran on the GPU
    behind the step before that: the time is that step's, not the launched
    one's.

    ``profile_steps``: that many core.step() calls sit between
    cudaProfilerStart/Stop, from the fourth step on that decodes every
    prompt, the GPU drained before each of the two (so the range holds the
    kernels of exactly the steps launched in it). ``inputs``: gets the decode
    graphs' staged inputs of one step in 32 that decodes every prompt (the
    last such copy stays), for :func:`graph_replay_ms`.
    """
    runner = core.model_runner
    launch, collect = runner.launch, runner.collect
    inflight: dict[int, dict] = {}  # launched, not collected yet, by handle
    collected: list[dict] = []
    waited = [0.0]
    full_steps = [0]

    def recording_launch(seqs, is_prefill, *rest, **kwargs):
        handle = launch(seqs, is_prefill, *rest, **kwargs)
        full = not is_prefill and len(seqs) == len(prompts)
        inflight[id(handle)] = {"prefill": is_prefill, "seqs": len(seqs), "full": full}
        if full:
            if inputs is not None and handle.graph_size and full_steps[0] % 32 == 0:
                graphs = runner._graphs
                inputs["longs"] = graphs.host_longs[handle.slot].clone()
                inputs["ints"] = graphs.host_ints[handle.slot].clone()
            full_steps[0] += 1
        return handle

    def timed_collect(handle):
        start = time.perf_counter()
        try:
            return collect(handle)
        finally:
            waited[0] += time.perf_counter() - start
            collected.append(inflight.pop(id(handle)))

    runner.launch, runner.collect = recording_launch, timed_collect
    options = SamplingOptions(max_tokens=max_tokens, ignore_eos=True, **{"temperature": 0.0, **(sampling or {})})
    for index, prompt in enumerate(prompts):
        core.add_request(EngineRequest(req_id=first_id + index, prompt_token_ids=prompt, sampling=options))
    tokens: list[list[int]] = [[] for _ in prompts]
    steps: list[dict] = []
    profiled = -1  # steps inside the profiler range so far; -1 before it opens
    try:
        while core.has_work():
            if profile_steps and profiled < 0 and full_steps[0] >= 4:
                synchronize()
                torch.cuda.profiler.start()
                profiled = 0
            collected.clear()
            waited[0] = 0.0
            start = time.perf_counter()
            outputs = core.step()
            elapsed = time.perf_counter() - start
            steps += [
                {**item, "step_s": elapsed, "collect_s": waited[0], "profiled": 0 <= profiled < profile_steps}
                for item in collected
            ]
            if 0 <= profiled < profile_steps:
                profiled += 1
                if profiled == profile_steps:
                    synchronize()
                    torch.cuda.profiler.stop()
            for output in outputs:
                if output.error is not None:
                    raise output.error
                if output.token_id is not None:
                    tokens[output.req_id - first_id].append(output.token_id)
    finally:
        runner.launch, runner.collect = launch, collect
        if 0 <= profiled < profile_steps:  # the requests ended before the range was full
            torch.cuda.profiler.stop()
    return tokens, steps


@torch.inference_mode()
def paged_logits(model, chunk: list[int], prefill: int, block_size: int = 16) -> torch.Tensor:
    """Every position's logits of ``chunk`` through the paged path: one prefill
    batch of ``prefill`` tokens, then one decode batch per token."""
    from src.serving.nano_vllm.metadata import build_batch

    blocks = -(-len(chunk) // block_size)
    cache = model.new_paged_cache(blocks, block_size, 1)
    parts = []
    for start, end in [(0, prefill)] + [(t, t + 1) for t in range(prefill, len(chunk))]:
        ids, positions, metadata = build_batch(
            input_ids=chunk[start:end], positions=list(range(start, end)), slots=list(range(start, end)),
            block_tables=[list(range(-(-end // block_size)))], context_lens=[end], query_lens=[end - start],
            is_prefill=end - start > 1, null_block=cache.null_block, num_slots=cache.total_slots,
            device=model.device, all_logits=True, state_slots=[0],
        )
        parts.append(model.forward_batch(ids, positions, cache, metadata).float().cpu())
    return torch.cat(parts)


def first_difference(a: list[int], b: list[int]) -> int:
    """Index of the first token that differs; len(a) when none does."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@torch.inference_mode()
def parity(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = [chunk[: args.length] for chunk in chunks(out, args.model, 2048, 64)[: args.chunks]]
    prompt = data[0][: args.prompt_len]
    if args.reference == "dequant":
        model = load_nano(args)
        if model.weight_quant == "none":
            raise SystemExit("--reference dequant is for a quantized checkpoint")
        hf = dequant_reference(model, args, data, prompt)
    else:
        hf = hf_reference(args, data, prompt)
        model = load_nano(args)

    agree = total = 0
    max_diff = sum_diff = kl = 0.0
    cache = model.new_cache(1, args.length)
    start = time.perf_counter()
    for chunk, expected in zip(data, hf["logits"]):
        got = model.forward(torch.tensor([chunk], device=model.device), cache)[0].float().cpu()
        agree += int((got.argmax(-1) == expected.argmax(-1)).sum())
        total += got.shape[0]
        diff = (got - expected).abs()
        max_diff = max(max_diff, float(diff.max()))
        sum_diff += float(diff.mean()) * got.shape[0]
        log_p, log_q = expected.log_softmax(-1), got.log_softmax(-1)
        kl += float((log_p.exp() * (log_p - log_q)).sum())
    forward_s = time.perf_counter() - start
    static = static_greedy(model, prompt, args.greedy_tokens)
    row = {
        "model": Path(args.model).name,
        "reference": args.reference,
        "hf_class": hf["class"],
        "dtype": str(model.dtype).removeprefix("torch."),
        "positions": total,
        "top1_agreement": agree / total,
        "max_abs_logit_diff": max_diff,
        "mean_abs_logit_diff": sum_diff / total,
        "kl_hf_to_nano": kl / total,
        "hf_forward_s": round(hf["forward_s"], 2),
        "nano_forward_s": round(forward_s, 2),
        "greedy_tokens": args.greedy_tokens,
        "greedy_static_same_as_hf": first_difference(static, hf["greedy"]),
    }
    model.attention_backend = model.linear_backend = "torch"
    for entry in backends(args.backends):
        attention, linear = entry[:2]
        # The paged path teacher-forced on the first chunk: three quarters of
        # it as one prefill batch, the rest as decode steps.
        label = f"paged_{backend_label(*entry)}"
        try:
            set_backends(model, *entry)
            expected = hf["logits"][0]
            split = 3 * args.length // 4
            got = paged_logits(model, data[0], split)
            same = got.argmax(-1) == expected.argmax(-1)
            row[label + "_prefill_top1"] = float(same[:split].float().mean())
            row[label + "_decode_top1"] = float(same[split:].float().mean())
            row[label + "_mean_abs_logit_diff"] = float((got - expected).abs().mean())
            row[label + "_decode_mean_abs_logit_diff"] = float((got[split:] - expected[split:]).abs().mean())
        except Exception as exc:
            traceback.print_exc()
            row[label] = f"{type(exc).__name__}: {str(exc)[:200]}"
        label = f"greedy_engine_{backend_label(*entry)}_same_as_static"
        try:
            core = EngineCore(engine_config(args, 4, attention_backend=attention, linear_backend=linear), model)
            core.capture_graphs()
            paged, _ = drive(core, [prompt], args.greedy_tokens)
            row[label] = first_difference(paged[0], static)
        except Exception as exc:
            traceback.print_exc()
            row[label] = f"{type(exc).__name__}: {str(exc)[:200]}"
        finally:
            core = None
            free_gpu()
    (out / f"{args.name}.json").write_text(json.dumps(row, indent=2))
    print("Q35_PARITY " + json.dumps(row), flush=True)


@torch.inference_mode()
def quality(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = chunks(out, args.tokenizer or args.model, args.length, args.max_chunks)
    length = len(data[0])
    start = time.perf_counter()
    if args.engine == "paged":
        quality_paged(args, out, data, start)
        return
    if args.engine == "hf":
        model, _ = load_hf(args.model, torch.bfloat16 if DEVICE == "cuda" else torch.float32)

        def forward(ids: torch.Tensor) -> torch.Tensor:
            return model(input_ids=ids).logits[0]
    else:
        model = load_nano(args)
        cache = model.new_cache(1, length)

        def forward(ids: torch.Tensor) -> torch.Tensor:
            return model.forward(ids, cache)[0]

    load_s = time.perf_counter() - start
    nll, count, top1 = 0.0, 0, []
    start = time.perf_counter()
    for chunk in data:
        ids = torch.tensor([chunk], device=DEVICE)
        logits = forward(ids)
        # Position p's token is scored by the logits of position p - 1, in
        # pieces: fp32 log-softmax over 248k tokens is 1 GB per 1024 positions.
        for begin in range(0, length - 1, 256):
            piece = logits[begin : min(begin + 256, length - 1)].float()
            targets = ids[0, begin + 1 : begin + 1 + piece.shape[0]]
            nll -= float(piece.log_softmax(-1).gather(1, targets[:, None]).sum())
            top1 += piece.argmax(-1).tolist()
            count += piece.shape[0]
    record(out, args.label, args.model, nll, count, top1, load_s, time.perf_counter() - start)


def quality_paged(args, out: Path, data: list[list[int]], start: float) -> None:
    """quality on the paged path: each chunk in prompt batches and its last --tail positions as decode batches."""
    model = load_nano(args)
    entry = backends(args.backends)[0]
    set_backends(model, *entry)
    load_s = time.perf_counter() - start
    length = len(data[0])
    nll_sum, count, top_all, tail_nll = 0.0, 0, [], 0.0
    start = time.perf_counter()
    for chunk in data:
        nll, top, _ = long_paged(model, chunk, args.prefill_chunk, length - args.tail)
        nll_sum += float(nll.double().sum())
        tail_nll += float(nll[length - args.tail :].double().sum())
        count += nll.numel()
        top_all += top.tolist()
    tail_positions = len(data) * max(0, args.tail - 1)
    record(out, args.label, args.model, nll_sum, count, top_all, load_s, time.perf_counter() - start, extra={
        "engine": "paged", "backends": backend_label(*entry), "kv": args.kv_cache_dtype,
        "kv_codec": model.kv_codec if args.kv_cache_dtype != "auto" else None, "tail": args.tail,
        "tail_ppl": math.exp(tail_nll / tail_positions) if tail_positions else None,
    })


def score_rows(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's NLL of its target and its argmax, in pieces of 256 rows: fp32
    log-softmax over 248k tokens is 1 GB per 1024 rows."""
    nll, top = [], []
    for begin in range(0, targets.shape[0], 256):
        piece = logits[begin : begin + 256].float()
        nll.append(-piece.log_softmax(-1).gather(1, targets[begin : begin + 256, None]).squeeze(1))
        top.append(piece.argmax(-1))
    return torch.cat(nll), torch.cat(top)


def long_paged(
    model, chunk: list[int], prefill_chunk: int, decode_from: int, keep_from: Optional[int] = None,
    block_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``chunk`` through the paged path as the engine steps it: prompt batches
    of ``prefill_chunk`` tokens up to ``decode_from`` (each after the cached
    ones, its Gated DeltaNet state carried in the slot), then one decode batch
    a token. Every position's NLL of the next token and its argmax (CPU), and
    from ``keep_from`` on the logits too (bf16, CPU)."""
    from src.serving.nano_vllm.metadata import build_batch

    cache = model.new_paged_cache(-(-len(chunk) // block_size), block_size, 1)
    ids_all = torch.tensor(chunk, device=model.device)
    spans = [(s, min(s + prefill_chunk, decode_from)) for s in range(0, decode_from, prefill_chunk)]
    spans += [(t, t + 1) for t in range(decode_from, len(chunk) - 1)]
    nll, top, kept = [], [], []
    for start, end in spans:
        ids, positions, metadata = build_batch(
            input_ids=chunk[start:end], positions=list(range(start, end)), slots=list(range(start, end)),
            block_tables=[list(range(-(-end // block_size)))], context_lens=[end], query_lens=[end - start],
            is_prefill=end - start > 1, null_block=cache.null_block, num_slots=cache.total_slots,
            device=model.device, all_logits=True, state_slots=[0],
        )
        logits = model.forward_batch(ids, positions, cache, metadata)
        targets = ids_all[start + 1 : end + 1]  # the chunk's last position has no next token
        rows = logits[: targets.shape[0]]
        a, b = score_rows(rows, targets)
        nll.append(a.cpu())
        top.append(b.cpu())
        if keep_from is not None and end > keep_from:
            kept.append(rows[max(0, keep_from - start) :].to(torch.bfloat16).cpu())
    return torch.cat(nll), torch.cat(top), (torch.cat(kept) if kept else None)


def longctx(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = chunks(out, args.tokenizer or args.model, args.length, args.chunks)
    length = len(data[0])
    if length != args.length:
        raise SystemExit(f"{out}/chunks.pt holds chunks of {length} tokens, not --length {args.length}")
    args.max_model_len = max(args.max_model_len, length + 16)
    model = load_nano(args)
    entry = backends(args.backends)[0]
    set_backends(model, *entry)
    edges = [int(b) for b in args.buckets.split(",")] + [length]
    tail_from = length - args.tail
    nll_sum, count, top_all, sums = 0.0, 0, [], torch.zeros(length - 1, dtype=torch.float64)
    row = {"model": Path(args.model).name, "backends": backend_label(*entry), "length": length,
           "chunks": len(data), "prefill_chunk": args.prefill_chunk, "tail": args.tail}
    agree = compared = 0
    max_diff = sum_diff = kl = 0.0
    start = time.perf_counter()
    for index, chunk in enumerate(data):
        decoded = index < args.decode_chunks
        nll, top, kept = long_paged(model, chunk, args.prefill_chunk, length, tail_from if decoded else None)
        nll_sum += float(nll.double().sum())
        count += nll.numel()
        top_all += top.tolist()
        sums += nll.double()
        if decoded:
            # The same tokens, the tail as decode steps: positions tail_from - 1 on are decode rows' logits.
            _, top_d, kept_d = long_paged(model, chunk, args.prefill_chunk, tail_from, tail_from)
            n = min(kept.shape[0], kept_d.shape[0])
            a, b = kept[:n].float(), kept_d[:n].float()
            agree += int((top[tail_from : tail_from + n] == top_d[tail_from : tail_from + n]).sum())
            compared += n
            diff = (a - b).abs()
            max_diff = max(max_diff, float(diff.max()))
            sum_diff += float(diff.mean()) * n
            log_p, log_q = a.log_softmax(-1), b.log_softmax(-1)
            kl += float((log_p.exp() * (log_p - log_q)).sum())
        free_gpu()
    eval_s = time.perf_counter() - start
    mean_nll = sums / len(data)
    row.update(
        ppl=math.exp(nll_sum / count),
        positions=count,
        ppl_by_position=position_buckets(mean_nll, edges),
        decode_vs_prefill_top1=agree / compared if compared else None,
        decode_vs_prefill_positions=compared,
        decode_vs_prefill_max_abs_logit_diff=max_diff,
        decode_vs_prefill_mean_abs_logit_diff=sum_diff / compared if compared else None,
        decode_vs_prefill_kl=kl / compared if compared else None,
        eval_s=round(eval_s, 1),
    )
    record(out, args.label, args.model, nll_sum, count, top_all, 0.0, eval_s,
           extra={"ppl_by_position": row["ppl_by_position"]})
    # Graph decode against eager decode, both through the kernels, past the long prompt.
    prompt = data[0][:tail_from]
    greedy = {}
    for name, eager in (("graphs", False), ("eager", True)):
        core = None
        try:
            config = engine_config(args, 1, attention_backend=entry[0], linear_backend=entry[1],
                                   max_model_len=length + args.greedy_tokens + 16, enforce_eager=eager)
            core = EngineCore(config, model)
            if not eager:
                core.capture_graphs()
            greedy[name], _ = drive(core, [prompt], args.greedy_tokens)
        except Exception as exc:
            traceback.print_exc()
            row[f"greedy_{name}"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        finally:
            core = None
            free_gpu()
    if len(greedy) == 2:
        row["greedy_prompt_tokens"] = len(prompt)
        row["greedy_tokens"] = args.greedy_tokens
        row["greedy_graphs_same_as_eager"] = first_difference(greedy["graphs"][0], greedy["eager"][0])
    (out / f"{args.label}_longctx.json").write_text(json.dumps(row, indent=2))
    print("Q35_LONGCTX " + json.dumps(row), flush=True)


def top1(args) -> None:
    runs = {Path(path).stem: torch.load(path) for path in args.files}
    labels = list(runs)
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            if runs[a].shape != runs[b].shape:
                raise SystemExit(f"{a} and {b} scored different numbers of positions")
            same = float((runs[a] == runs[b]).float().mean())
            print(f"{a} vs {b}: {same * 100:.2f}% of {runs[a].numel()} positions")


# Coarse copies of the head for `head`: bits and the group along K (0: the whole row).
HEAD_FORMATS = {"int8_row": (8, 0), "int8_g128": (8, 128), "int4_g32": (4, 32), "int4_g128": (4, 128)}
# Two fp32 sums of K products (the coarse one and the exact one), each add off by at most 2^-23 of the
# running sum, so by at most K * 2^-23 * sum |x_i W_vi| <= K * 2^-23 |x| |W_v| (the products of bf16
# values are exact in fp32).
HEAD_SUM_SLACK = 2 * 2.0**-23


def head_coarse(weight: torch.Tensor, bits: int, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A block of the head's rows [n, K] quantized symmetrically (scale =
    largest |w| / qmax per row or per group, round to nearest): the coarse
    copy in fp32 [n, K] and |W - W'| per row in float64 [n]."""
    n, k = weight.shape
    qmax = 2 ** (bits - 1) - 1
    w = weight.double().view(n, -1, group if group else k)
    scale = (w.abs().amax(-1, keepdim=True) / qmax).float().double()  # fp32 scales, as quantize_w8a16 keeps them
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    coarse = (torch.round(w / scale).clamp(-qmax, qmax) * scale).view(n, k)
    return coarse.float(), (weight.double() - coarse).norm(dim=1)


def head_replay_ms(step, repeats: int = 30) -> float:
    """Milliseconds of one replay of ``step``'s launches as a CUDA graph."""
    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    graph.replay()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


@torch.inference_mode()
def head(args) -> None:
    from src.serving.nano_vllm.dflash import quantize_rows
    from src.serving.nano_vllm.kernels import linear as kernel_linear

    torch.backends.cuda.matmul.allow_tf32 = False  # the fp32 products below are fp32's
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = chunks(out, args.tokenizer or args.model, args.length, args.max_chunks)
    model = load_nano(args)
    weight = model.lm_head_weight
    cache = model.new_cache(1, len(data[0]))
    captured = []
    plain = model._linear

    def keep(x, w, *rest, **kwargs):
        if w is weight:
            captured.append(x.reshape(-1, x.shape[-1]).clone())
        return plain(x, w, *rest, **kwargs)

    model._linear = keep
    for chunk in data:
        model.forward(torch.tensor([chunk], device=DEVICE), cache)
    model._linear = plain
    x = torch.cat(captured)[:: args.stride]  # [positions, K] bf16: the head's inputs
    positions, k = x.shape
    vocab = weight.shape[0]
    print(f"{positions} positions of {len(data)} chunks", flush=True)
    xf, x_norm = x.float(), x.float().norm(dim=1)  # [P]

    # The full head's tokens, as a verify block of 16 rows gets them (bf16 logits, the first of equal ones).
    full_tokens = torch.cat([
        kernel_linear(x[i : i + 16], weight, backend="triton").argmax(dim=-1) for i in range(0, positions, 16)
    ])
    rows_per_block = args.vocab_block
    w_norm = torch.cat([weight[v : v + rows_per_block].double().norm(dim=1) for v in range(0, vocab, rows_per_block)])
    results = []
    for name, (bits, group) in HEAD_FORMATS.items():
        start = time.perf_counter()
        residual = torch.empty(vocab, dtype=torch.float64, device=DEVICE)
        lower_max = torch.full((positions,), -float("inf"), device=DEVICE)
        # Pass 1: each position's largest lower bound; how loose the bound is at the full head's token.
        top_ratio = torch.zeros(positions, device=DEVICE)
        for v in range(0, vocab, rows_per_block):
            coarse, res = head_coarse(weight[v : v + rows_per_block], bits, group)
            residual[v : v + coarse.shape[0]] = res
            slack = (res + HEAD_SUM_SLACK * k * w_norm[v : v + coarse.shape[0]]).float()  # [n]
            for p in range(0, positions, args.position_block):
                xb = xf[p : p + args.position_block]
                approx = xb @ coarse.T  # [b, n]
                bound = x_norm[p : p + xb.shape[0], None] * slack[None, :]
                lower_max[p : p + xb.shape[0]] = torch.maximum(
                    lower_max[p : p + xb.shape[0]], (approx - bound).amax(dim=1)
                )
                tokens = full_tokens[p : p + xb.shape[0]]
                inside = (tokens >= v) & (tokens < v + coarse.shape[0])
                if inside.any():
                    rows = inside.nonzero().view(-1)
                    cols = tokens[rows] - v
                    exact = (xb[rows] * weight[v + cols].float()).sum(dim=1)
                    top_ratio[p + rows] = (exact - approx[rows, cols]).abs() / bound[rows, cols]
            del coarse
        # Two bf16 ulps of the largest lower bound (|M| in [2^(e-1), 2^e): an ulp is 2^(e-8)), so a
        # dropped row's bf16 logit is below the token's.
        _, exponent = torch.frexp(lower_max.abs())
        floor = lower_max - 2 * torch.ldexp(torch.ones_like(lower_max), exponent - 8)
        # Pass 2: the rows whose upper bound reaches the floor.
        counts = torch.zeros(positions, dtype=torch.long, device=DEVICE)
        kept_token = torch.zeros(positions, dtype=torch.bool, device=DEVICE)
        for v in range(0, vocab, rows_per_block):
            coarse, _ = head_coarse(weight[v : v + rows_per_block], bits, group)
            slack = (residual[v : v + coarse.shape[0]] + HEAD_SUM_SLACK * k * w_norm[v : v + coarse.shape[0]]).float()
            for p in range(0, positions, args.position_block):
                xb = xf[p : p + args.position_block]
                upper = xb @ coarse.T + x_norm[p : p + xb.shape[0], None] * slack[None, :]
                keep_rows = upper >= floor[p : p + xb.shape[0], None]
                counts[p : p + xb.shape[0]] += keep_rows.sum(dim=1)
                tokens = full_tokens[p : p + xb.shape[0]]
                inside = (tokens >= v) & (tokens < v + coarse.shape[0])
                if inside.any():
                    rows = inside.nonzero().view(-1)
                    kept_token[p + rows] = keep_rows[rows, tokens[rows] - v]
            del coarse
        ordered = counts.sort().values.cpu()

        def quantile(q: float) -> int:
            return int(ordered[min(len(ordered) - 1, int(q * len(ordered)))])

        code_bytes = vocab * k * bits // 8
        scale_bytes = vocab * (k // group if group else 1) * (4 if not group else 2)
        row = {
            "format": name, "bits": bits, "group": group, "positions": positions,
            "coarse_gb": round((code_bytes + scale_bytes) / 1e9, 3),
            "kept_p50": quantile(0.5), "kept_p90": quantile(0.9), "kept_p99": quantile(0.99),
            "kept_p999": quantile(0.999), "kept_max": int(ordered[-1]),
            "share_over": {str(n): float((counts > n).float().mean()) for n in (16, 64, 256, 1024, 4096)},
            "token_dropped": int((~kept_token).sum()),
            "bound_use_at_token_p50": float(top_ratio.median()), "bound_use_at_token_max": float(top_ratio.max()),
            "residual_over_row_norm_p50": float((residual / w_norm).median()),
            "seconds": round(time.perf_counter() - start, 1),
        }
        results.append(row)
        print("Q35_HEAD " + json.dumps(row), flush=True)

    # The products alone: the full head (Triton GEMV to 16 rows, cuBLAS past them, as the model runs it)
    # against the int8 head (kernels/w8a16.py) and the drafter's 4-bit head (quantize_rows' w4a16).
    copies = {"bf16": weight, "w8a16": quantize_rows(weight, "w8a16"), "w4a16": quantize_rows(weight, "w4a16")}
    for rows in (1, 16, 64) if DEVICE == "cuda" else ():
        xr = x[:rows].contiguous()
        row = {"rows": rows}
        for name, copy in copies.items():
            try:
                row[f"{name}_ms"] = round(head_replay_ms(lambda copy=copy: kernel_linear(xr, copy, backend="triton")), 4)
            except Exception as exc:  # a path that cannot run here
                row[f"{name}_ms"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        results.append(row)
        print("Q35_HEAD " + json.dumps(row), flush=True)
    (out / "head.json").write_text(json.dumps(results, indent=2))


def wikitext_ids(out: Path, tokenizer_dir: str, split: str) -> list[int]:
    """wikitext-2-raw-v1's ``split`` as token ids, cached in ``out``."""
    path = out / f"wikitext_{split}.pt"
    if path.exists():
        return torch.load(path).tolist()
    from datasets import load_dataset
    from tokenizers import Tokenizer

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"])
    ids = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    torch.save(torch.tensor(ids, dtype=torch.int32), path)
    print(f"wikitext {split}: {len(ids)} tokens", flush=True)
    return ids


@torch.inference_mode()
def head2(args) -> None:
    from src.serving.nano_vllm.kernels import linear as kernel_linear
    from src.serving.nano_vllm.kernels.two_stage_head import TwoStageHead, check_two_stage_head

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = wikitext_ids(out, args.tokenizer or args.model, args.split)
    data = [ids[i : i + args.length] for i in range(0, len(ids) - args.length + 1, args.length)]
    data = data[: -(-args.positions // args.length)]
    model = load_nano(args)
    weight = model.lm_head_weight

    def full(x):
        return kernel_linear(x, weight, backend="triton")

    start = time.perf_counter()
    head = TwoStageHead(weight)
    built_s = time.perf_counter() - start
    failure = check_two_stage_head(head, full) if head.split_k == 1 else f"the GEMV splits K {head.split_k} ways"
    print(f"two-stage head built in {built_s:.1f} s, {head.nbytes() / 1e9:.2f} GB; check: {failure or 'ok'}", flush=True)
    rows = 16
    greedy = torch.zeros(rows, device=DEVICE)
    cache = model.new_cache(1, args.length)
    captured = []
    plain = model._linear

    def keep(x, w, *rest, **kwargs):
        if w is weight:
            captured.append(x.reshape(-1, x.shape[-1]))
        return plain(x, w, *rest, **kwargs)

    positions = 0
    token_mismatch = torch.zeros((), dtype=torch.long, device=DEVICE)
    bit_mismatch = torch.zeros((), dtype=torch.long, device=DEVICE)
    counts = []
    first_x = None
    start = time.perf_counter()
    model._linear = keep
    try:
        for index, chunk in enumerate(data):
            captured.clear()
            model.forward(torch.tensor([chunk], device=DEVICE), cache)
            x = captured[-1]
            if first_x is None:
                first_x = x[:rows].clone()
            for i in range(0, x.shape[0], rows):
                xb = x[i : i + rows]
                expected = full(xb)
                logits = head(xb, greedy, full)
                counts.append(head.count[: xb.shape[0]].clone())
                kept = logits != -float("inf")
                token_mismatch += (logits.argmax(dim=-1) != expected.argmax(dim=-1)).sum()
                bits = {2: torch.int16, 4: torch.int32}[logits.element_size()]
                bit_mismatch += ((logits.view(bits) != expected.view(bits)) & kept).sum()
            positions += x.shape[0]
            if (index + 1) % 64 == 0:
                print(f"{positions} positions, {time.perf_counter() - start:.0f} s", flush=True)
    finally:
        model._linear = plain
    ordered = torch.cat(counts).sort().values.cpu()

    def quantile(q: float) -> int:
        return int(ordered[min(len(ordered) - 1, int(q * len(ordered)))])

    result = {
        "split": args.split, "positions": positions, "check": failure or "ok", "build_s": round(built_s, 1),
        "extra_gb": round(head.nbytes() / 1e9, 3), "capacity": head.capacity,
        "token_mismatch": int(token_mismatch), "candidate_bit_mismatch": int(bit_mismatch),
        "kept_p50": quantile(0.5), "kept_p90": quantile(0.9), "kept_p99": quantile(0.99),
        "kept_p999": quantile(0.999), "kept_max": int(ordered[-1]),
        "over_capacity": int((ordered > head.capacity).sum()),
        "seconds": round(time.perf_counter() - start, 1),
    }
    # Times on real inputs: the bf16 head, the two-stage head greedy, and with
    # its last row sampling (every program of the full launch works).
    sampled = torch.zeros(rows, device=DEVICE)
    for count in (1, 16) if DEVICE == "cuda" else ():
        xr = first_x[:count].contiguous()
        sampled.zero_()
        sampled[count - 1] = 0.7
        result[f"bf16_ms_{count}"] = round(head_replay_ms(lambda: full(xr)), 4)
        result[f"two_stage_ms_{count}"] = round(head_replay_ms(lambda: head(xr, greedy, full)), 4)
        result[f"sampled_ms_{count}"] = round(head_replay_ms(lambda: head(xr, sampled, full)), 4)
    print("Q35_HEAD2 " + json.dumps(result), flush=True)
    (out / "head2.json").write_text(json.dumps(result, indent=2))


def backends(spec: str) -> list[tuple[str, str, str, str, str]]:
    """(attention, linear, gdn, norm, fuse) per attention:linear[:gdn[:norm[:fuse]]] entry."""
    entries = []
    for entry in spec.split(","):
        if not entry:
            continue
        attention, linear, *rest = entry.split(":")
        gdn = rest[0] if rest else attention
        norm = rest[1] if len(rest) > 1 else gdn
        fuse = rest[2] if len(rest) > 2 else norm
        if {gdn, norm} - {"torch", "triton"} or fuse not in ("torch", "triton", "attention") or len(rest) > 3:
            raise SystemExit(
                "--backends entries are attention:linear[:gdn[:norm[:fuse]]], gdn and norm torch or triton, "
                f"fuse torch, triton or attention; not {entry}"
            )
        entries.append((attention, linear, gdn, norm, fuse))
    return entries


SMALL_STEPS = {"triton": "kernels", "attention": "kernels but the dense rows", "torch": "reference"}


def backend_label(attention: str, linear: str, gdn: str, norm: str, fuse: str) -> str:
    label = f"{attention}_{linear}" + ("" if gdn == attention else f"_gdn{gdn}")
    return label + ("" if norm == gdn else f"_norm{norm}") + ("" if fuse == norm else f"_fuse{fuse}")


def set_backends(model, attention: str, linear: str, gdn: str, norm: str, fuse: str) -> None:
    model.attention_backend, model.linear_backend = attention, linear
    if attention == "triton" and model.kv_cache_dtype != "auto" and model.device.type == "cuda":
        check_kv_pairs(model.config, model.dtype, model.device, model.kv_codec)  # as a load with this backend does
    model.gdn_backend, model.norm_backend = gdn, norm
    # fuse "attention": the small kernels the model checked at load, without the dense rows kernel.
    if not hasattr(model, "checked_fusions"):
        model.checked_fusions = model.fused
    model.fuse_backend = "torch" if fuse == "torch" else "triton"
    model.fused = model.checked_fusions - {"dense"} if fuse == "attention" else model.checked_fusions


def graph_replay_ms(core: EngineCore, batch: int, repeats: int = 30, inputs: dict | None = None) -> float | None:
    """Milliseconds of the decode graph a batch of ``batch`` replays, run
    ``repeats`` times back to back (nothing is running: the states and KV it
    writes belong to finished requests). None when no graph takes the batch.

    ``inputs``: the staged inputs of a step that decoded every prompt
    (:func:`drive`), so every row reads its own state slot and a KV context
    as long as the run's. Without them the graph runs on what its last step
    left in the static buffers: the requests of a run end at different times,
    so mostly padding rows with a context of one token, each put on a state
    slot of its own here (K1 to K4 measured that: the Gated DeltaNet layers
    at their real cost, the attention layers at almost none)."""
    graphs = core.model_runner._graphs
    bucket = graphs.bucket(batch) if graphs is not None else None
    if bucket is None:
        return None
    replay = graphs.graphs[bucket]
    with torch.inference_mode():  # the buffers are inference tensors
        if inputs:
            graphs.longs.copy_(inputs["longs"])
            graphs.ints.copy_(inputs["ints"])
            graphs.longs[3].fill_(-1)  # every row's token from the buffer, none from a step in flight
        elif graphs.longs.shape[0] > 5 and getattr(core.model_runner.cache, "num_state_slots", 0) >= bucket:
            graphs.longs[5, :bucket] = torch.arange(bucket, device=graphs.longs.device)
        replay()
        synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            replay()
        synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


def decode_row(
    args, entry: tuple[str, ...], mode: str, scheduling: str, batch: int, input_len: int, output_len: int
) -> dict:
    """What a decode row says about its combination, before any result."""
    attention, linear, gdn, norm, fuse = entry
    eager, sampled = mode == "eager", args.temperature > 0
    return {
        "label": f"{args.label}_{backend_label(*entry)}" + ("_eager" if eager else "")
        + ("_sync" if scheduling == "sync" else "") + ("_sampled" if sampled else ""),
        "model": Path(args.model).name,
        "batch": batch, "input_len": input_len, "output_len": output_len,
        "method": f"nano {'eager' if eager else 'decode CUDA graphs'}, {scheduling} scheduling, "
        f"attention {attention}, linear {linear}, "
        f"GDN {'decode kernel' if gdn == 'triton' else 'reference'}, "
        f"norms {'kernels' if norm == 'triton' else 'reference'}, "
        f"small steps {SMALL_STEPS[fuse]}"
        + (f", temperature {args.temperature}, top-p {args.top_p}, top-k {args.top_k}" if sampled else ""),
        "async_scheduling": scheduling == "async",
    }


def decode_in_processes(args, combinations: list) -> None:
    """:func:`decode` with each combination in a process of its own, which
    loads the model again. The engines of one process share PyTorch's caching
    allocator, and memory one engine leaves cached can be more than
    empty_cache() returns: in run q6c, after b=128 the allocator kept 19.9
    GiB reserved (about that engine's 16 KV segments) and b=256 found no KV
    block. A child prints its Q35_OFFLINE row as it ends; one that ends
    without a row gets an error row here. The rows go to --out in order."""
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for index, (entry, mode, scheduling, run) in enumerate(combinations):
            out = Path(tmp) / f"{index}.json"
            command = [
                sys.executable, str(Path(__file__).resolve()), "decode", "--same-process",
                "--model", args.model, "--dtype", args.dtype, "--max-model-len", str(args.max_model_len),
                "--max-num-batched-tokens", str(args.max_num_batched_tokens),
                "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                "--backends", ":".join(entry), "--label", args.label, "--runs", ":".join(map(str, run)),
                "--modes", mode, "--scheduling", scheduling, "--temperature", str(args.temperature),
                "--top-p", str(args.top_p), "--top-k", str(args.top_k), "--out", str(out),
            ]
            if args.profile_steps and index == len(combinations) - 1:  # as in one process: the last one
                command += ["--profile-steps", str(args.profile_steps)]
                command += ["--profile-replay"] if args.profile_replay else []
            code = subprocess.run(command).returncode
            rows = json.loads(out.read_text()) if out.exists() else []
            if not rows:
                row = decode_row(args, entry, mode, scheduling, *run)
                row["error"] = f"its process exited with code {code} and no result"
                print("Q35_OFFLINE " + json.dumps(row), flush=True)
                rows = [row]
            results += rows
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def decode(args) -> None:
    # size_kv_cache's INFO lines (state pool, decode peak, KV blocks, activation peak) in the log.
    logging.basicConfig(format="%(levelname)s:%(name)s:%(message)s")
    logging.getLogger("src.serving.nano_vllm.core").setLevel(logging.INFO)
    runs = [tuple(int(v) for v in run.split(":")) for run in args.runs.split(",")]
    modes = [mode for mode in args.modes.split(",") if mode]
    if set(modes) - {"graph", "eager"}:
        raise SystemExit(f"--modes takes graph and eager, not {args.modes}")
    schedulings = [name for name in args.scheduling.split(",") if name]
    if set(schedulings) - {"async", "sync"}:
        raise SystemExit(f"--scheduling takes async and sync, not {args.scheduling}")
    combinations = [
        (entry, mode, scheduling, run)
        for entry in backends(args.backends) for mode in modes for scheduling in schedulings for run in runs
    ]
    if len(combinations) > 1 and not args.same_process:
        decode_in_processes(args, combinations)
        return
    model = load_nano(args)
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k}
    vocab = model.config.vocab_size
    results = []
    for index, (entry, mode, scheduling, (batch, input_len, output_len)) in enumerate(combinations):
        attention, linear, gdn, norm, fuse = entry
        rng = random.Random(0)  # every combination decodes the same prompts
        eager = mode == "eager"
        row = decode_row(args, entry, mode, scheduling, batch, input_len, output_len)
        core = None
        try:
            set_backends(model, *entry)
            row["fused"] = sorted(model.fused) if fuse != "torch" else []
            config = engine_config(
                args, batch, attention_backend=attention, linear_backend=linear,
                max_model_len=max(args.max_model_len, input_len + output_len + 16),
                enforce_eager=eager, cuda_graph_max_bs=batch, async_scheduling=scheduling == "async",
            )
            # What this run's engine starts from: an earlier run's engine left alive (its caches
            # still referenced, or their memory still held) shows here, before size_kv_cache.
            row["live_caches_before"] = sum(isinstance(obj, HybridPagedCache) for obj in gc.get_objects())
            if DEVICE == "cuda":
                free, total = torch.cuda.mem_get_info()
                row.update(
                    gpu_free_gib_before=round(free / 1024**3, 2),
                    gpu_used_gib_before=round((total - free) / 1024**3, 2),
                    allocated_gib_before=round(torch.cuda.memory_allocated() / 1024**3, 2),
                    reserved_gib_before=round(torch.cuda.memory_reserved() / 1024**3, 2),
                )
            core = EngineCore(config, model)
            start = time.perf_counter()
            core.capture_graphs()
            warm_s = time.perf_counter() - start
            low = min(1000, vocab // 2)
            prompts = [[rng.randrange(low, min(100000, vocab)) for _ in range(input_len)] for _ in range(batch)]
            drive(core, prompts[:1], 4, sampling=sampling)  # the first steps pay for lazy initialization
            inputs: dict = {}
            tokens, steps = drive(core, prompts, output_len, first_id=1, sampling=sampling, inputs=inputs)
            assert all(len(t) == output_len for t in tokens), "a request stopped early"
            decoded = [s for s in steps if s["full"]]
            full = sorted(s["step_s"] for s in decoded)
            mean = statistics.fmean(full)
            row.update(
                decode_ms_per_step=mean * 1e3,
                decode_ms_p50=full[len(full) // 2] * 1e3,
                decode_ms_p90=full[len(full) * 9 // 10] * 1e3,
                decode_ms_max=full[-1] * 1e3,
                decode_tok_per_s=batch / mean,
                decode_steps_measured=len(full),
                # The step without its wait for the GPU: scheduling, staging, launching, postprocessing.
                host_ms_per_step=statistics.fmean(s["step_s"] - s["collect_s"] for s in decoded) * 1e3,
                prefill_s=sum(s["step_s"] for s in steps if s["prefill"]),
                warm_up_s=round(warm_s, 1),
                kv_blocks=core.block_manager.num_blocks,
                gpu_gib=round(gpu_gb(), 2),
            )
            if not eager:
                # On the CPU a "graph" is the step run from the static buffers: the same code path.
                row["graph_replay_ms"] = graph_replay_ms(core, batch, inputs=inputs)
                row["graph_replay_inputs"] = "a full step's" if inputs else "the last step's"
            if args.profile_steps and index == len(combinations) - 1 and DEVICE == "cuda":
                if args.profile_replay and not eager:
                    torch.cuda.profiler.start()
                    graph_replay_ms(core, batch, args.profile_steps - 1, inputs=inputs)  # and the replay that warms it up
                    torch.cuda.profiler.stop()
                    row["profiled"] = "graph replays"
                else:
                    _, again = drive(
                        core, prompts, output_len, first_id=1 + batch, sampling=sampling,
                        profile_steps=args.profile_steps,
                    )
                    inside = [s for s in again if s["profiled"]]
                    row["profiled"] = "engine steps"
                    row["profiled_full_steps"] = sum(s["full"] for s in inside)
                    row["profiled_decode_ms_per_step"] = statistics.fmean(s["step_s"] for s in inside) * 1e3
                row["profiled_steps"] = args.profile_steps
        except Exception as exc:
            traceback.print_exc()
            # 700: all of size_kv_cache's breakdown when the KV cache does not fit.
            row["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
        finally:
            core = None
            free_gpu()
        results.append(row)
        print("Q35_OFFLINE " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


class StageTimer:
    """Wall time inside the model's stages while it is active, each call
    between two synchronizes, by the path of stages the call came through
    ("forward/gdn/chunks/solve"): a path's time includes the paths under it."""

    def __init__(self, model) -> None:
        import src.serving.nano_vllm.kernels.gdn_prefill as gdn_prefill_kernels
        import src.serving.nano_vllm.kernels.w4a16_g32 as w4a16_g32
        import src.serving.nano_vllm.qwen35 as qwen35

        self.targets = [
            ("forward", model, "forward_batch"), ("gdn", model, "_gdn_paged"),
            ("attention", model, "_attention_paged"), ("paged_attention", model, "_paged_attention"),
            ("mlp", model, "_mlp_normed"),
            ("linear", model, "_linear"), ("norm", model, "_paged_norm"), ("add_norm", model, "_add_norm"),
            ("conv", qwen35.F, "conv1d"), ("inputs", qwen35, "gdn_inputs"), ("chunks", qwen35, "gdn_chunks"),
            ("solve", torch.linalg, "solve_triangular"),
            ("kernel_inputs", gdn_prefill_kernels, "gdn_prefill_inputs"),
            ("kernel_rule", gdn_prefill_kernels, "gdn_prefill_rule"),
            # A 4-bit weight a step has too many rows for: dequantized, inside its linear's time.
            ("dequantize", w4a16_g32, "dequantize_w4g32"),
        ]
        self.stack: list[str] = []
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.saved: list[tuple] = []

    def timed(self, name: str, fn):
        def wrapper(*args, **kwargs):
            self.stack.append(name)
            path = "/".join(self.stack)
            synchronize()
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                synchronize()
                self.seconds[path] = self.seconds.get(path, 0.0) + time.perf_counter() - start
                self.calls[path] = self.calls.get(path, 0) + 1
                self.stack.pop()

        return wrapper

    def __enter__(self) -> "StageTimer":
        for name, owner, attr in self.targets:
            # A method is patched on the instance; the patch is deleted again.
            self.saved.append((owner, attr, getattr(owner, attr), attr in vars(owner)))
            setattr(owner, attr, self.timed(name, getattr(owner, attr)))
        return self

    def __exit__(self, *exc) -> None:
        for owner, attr, original, own in reversed(self.saved):
            if own:
                setattr(owner, attr, original)
            else:
                delattr(owner, attr)
        self.saved.clear()

    def stages(self) -> dict[str, dict]:
        return {
            path: {"ms": round(seconds * 1e3, 2), "calls": self.calls[path]}
            for path, seconds in sorted(self.seconds.items())
        }


def rule_tiers(text: str) -> tuple:
    """"1=32:1:1:8,4=none" -> ((1, (32, 1, 1, 8)), (4, None)): the delta
    rule's CUDA build (rows:warps:movers:tokens) from that many prefill
    sequences a step on, none for the Triton kernel."""
    tiers = []
    for entry in text.split(","):
        fewest, _, build = entry.partition("=")
        tiers.append((int(fewest), None if build == "none" else tuple(int(v) for v in build.split(":"))))
    return tuple(tiers)


def prefill(args) -> None:
    import src.serving.nano_vllm.kernels.w4a16_g32 as w4a16_g32
    from src.serving.nano_vllm.kernels.cuda_ext import load_cuda_extension

    model = load_nano(args)
    loaded_w4 = dict(w4a16_g32.W4G32_CONFIG)
    loaded_tiers = model.gdn_rule_tiers
    loaded_chunk = (model.gdn_chunk_build, model.gdn_chunk_min_tokens)
    tiers = rule_tiers(args.rule_tiers) if args.rule_tiers else loaded_tiers
    entry = backends(args.backends)[0]
    attention, linear = entry[:2]
    set_backends(model, *entry)
    vocab = model.config.vocab_size
    low = min(1000, vocab // 2)
    results = []
    for run in args.runs.split(","):
        batch, _, lengths = run.partition(":")
        shortest, _, longest = lengths.partition("-")
        batch, shortest, longest = int(batch), int(shortest), int(longest or shortest)
        rng = random.Random(0)  # every budget and grouping prefills the same prompts
        prompts = [
            [rng.randrange(low, min(100000, vocab)) for _ in range(rng.randint(shortest, longest))]
            for _ in range(batch)
        ]
        tokens = sum(len(prompt) for prompt in prompts)
        for budget in (int(value) for value in args.budgets.split(",")):
            for variant in args.variants.split(","):
                row = {
                    "label": f"{args.label}_{backend_label(*entry)}",
                    "model": Path(args.model).name, "batch": batch, "input_len": lengths, "tokens": tokens,
                    "max_num_batched_tokens": budget, "variant": variant,
                }
                core = None
                try:
                    # large[@rows[:ahead]]: rule, with the 4-bit products past `rows` rows through
                    # csrc/w4a16_g32_large.cu's kernel instead of the dequantized weight.
                    variant, _, option = variant.partition("@")
                    if variant not in ("kernel", "rule", "chunk", "large", "groups", "single") or (
                        option and variant not in ("large", "chunk")
                    ):
                        raise ValueError(
                            "--variants takes kernel, rule, chunk[@tokens], large[@rows[:ahead]], groups and single, "
                            f"not {row['variant']}"
                        )
                    chunked = variant == "chunk"
                    if chunked:
                        # rule, with steps of `tokens` prompt tokens or more (default every one) through
                        # the chunked rule (qwen35.GDN_CHUNK_CANDIDATES: FLA's kernels).
                        build = verified_gdn_chunk_build(model.config, model.dtype, model.device)
                        if build is None:
                            raise RuntimeError("no build of the chunked rule passed its check")
                        model.gdn_chunk_build, model.gdn_chunk_min_tokens = build, int(option or 0)
                        row["chunk"] = {
                            "build": build if isinstance(build, str) else list(build),
                            "min_tokens": model.gdn_chunk_min_tokens,
                        }
                        variant = "rule"
                    else:
                        model.gdn_chunk_build, model.gdn_chunk_min_tokens = None, None
                    w4 = dict(loaded_w4)
                    if variant == "large":
                        rows_from, _, ahead = option.partition(":")
                        w4["large"] = True
                        w4["max_rows"] = int(rows_from) if rows_from else loaded_w4["max_rows"]
                        w4["large_ahead"] = int(ahead) if ahead else loaded_w4["large_ahead"]
                        if load_cuda_extension(w4a16_g32.W4G32_LARGE_EXTENSION) is None:
                            raise RuntimeError("building kernels/csrc/w4a16_g32_large.cu failed (see the log)")
                        row["w4_large"] = {"max_rows": w4["max_rows"], "ahead": w4["large_ahead"]}
                        variant = "rule"
                    w4a16_g32.W4G32_CONFIG.update(w4)
                    kernels = variant in ("kernel", "rule")
                    if kernels and model.gdn_prefill_build is None:
                        raise RuntimeError("no build of the prefill kernels passed the check at load")
                    if variant == "rule":
                        if not tiers:
                            raise RuntimeError("no tiers for the delta rule's CUDA kernel: --rule-tiers")
                        failed = [
                            build for _, build in tiers
                            if build is not None
                            and not verified_gdn_rule_build(model.config, model.dtype, model.device, build)
                        ]
                        if failed:
                            raise RuntimeError(f"the delta rule's CUDA kernel built as {failed} did not pass its check")
                        row["rule_tiers"] = [[fewest, build and list(build)] for fewest, build in tiers]
                    model.gdn_prefill_backend = "triton" if kernels else "torch"
                    model.gdn_rule_tiers = tiers if variant == "rule" else ()
                    model.gdn_prefill_together = variant != "single"
                    if kernels:
                        row["build"] = list(model.gdn_prefill_build)
                    core = EngineCore(
                        engine_config(
                            args, batch, attention_backend=attention, linear_backend=linear,
                            max_num_batched_tokens=budget, enforce_eager=True,
                            max_model_len=max(args.max_model_len, longest + 16),
                        ),
                        model,
                    )
                    drive(core, prompts, 1)  # kernels compiled, workspaces made
                    passes = []
                    for index in range(2):
                        synchronize()
                        _, steps = drive(core, prompts, 1, first_id=(index + 1) * batch)
                        assert all(step["prefill"] for step in steps)
                        passes.append((sum(step["step_s"] for step in steps), len(steps)))
                    seconds, steps_taken = min(passes)
                    with StageTimer(model) as timer:
                        start = time.perf_counter()
                        drive(core, prompts, 1, first_id=3 * batch)
                        staged = time.perf_counter() - start
                    row.update(
                        prefill_s=seconds, tokens_per_s=tokens / seconds, steps=steps_taken,
                        kv_blocks=core.block_manager.num_blocks, gpu_gib=round(gpu_gb(), 2),
                        staged_s=staged, stages=timer.stages(),
                    )
                except Exception as exc:
                    traceback.print_exc()
                    row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                finally:
                    core = None
                    w4a16_g32.W4G32_CONFIG.update(loaded_w4)
                    model.gdn_chunk_build, model.gdn_chunk_min_tokens = loaded_chunk
                    free_gpu()
                results.append(row)
                print("Q35_PREFILL " + json.dumps(row), flush=True)
    model.gdn_prefill_backend, model.gdn_prefill_together = "triton", True
    model.gdn_rule_tiers = loaded_tiers
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--model", required=True)
        p.add_argument("--dtype", default="auto")
        p.add_argument("--max-model-len", type=int, default=4096)
        p.add_argument("--max-num-batched-tokens", type=int, default=2048)
        p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
        p.add_argument("--backends", default="torch:torch,triton:triton",
                       help="attention:linear[:gdn[:norm[:fuse]]] backends, comma-separated")
        p.add_argument("--kv-cache-dtype", choices=("auto", "fp8"), default="auto",
                       help="fp8: an 8-bit KV cache on the paged path (its codec: NANO_KV_CODEC, int8 when unset)")

    p = sub.add_parser("parity")
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--chunks", type=int, default=4)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--greedy-tokens", type=int, default=128)
    p.add_argument("--reference", choices=("hf", "dequant"), default="hf",
                   help="hf: transformers; dequant: nano on the dequantized weights (a quantized checkpoint)")
    p.add_argument("--name", default="parity", help="the result goes to <out>/<name>.json")
    p.set_defaults(run=parity)

    p = sub.add_parser("quality")
    common(p)
    p.add_argument("--tokenizer")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--max-chunks", type=int, default=64)
    p.add_argument("--engine", choices=("nano", "hf", "paged"), default="nano")
    p.add_argument("--prefill-chunk", type=int, default=1536, help="paged: tokens a prompt batch (the serving budget)")
    p.add_argument("--tail", type=int, default=0, help="paged: the last positions of a chunk as decode batches")
    p.set_defaults(run=quality)

    p = sub.add_parser("longctx")
    common(p)
    p.add_argument("--tokenizer")
    p.add_argument("--label", default="nano_longctx")
    p.add_argument("--out", required=True, help="its own directory: chunks.pt there is reused")
    p.add_argument("--length", type=int, default=16384)
    p.add_argument("--chunks", type=int, default=4)
    p.add_argument("--prefill-chunk", type=int, default=1536, help="tokens a prompt batch (the serving budget)")
    p.add_argument("--decode-chunks", type=int, default=2)
    p.add_argument("--tail", type=int, default=1024)
    p.add_argument("--buckets", default="0,2048,4096,8192", help="position bucket starts (the last ends at --length)")
    p.add_argument("--greedy-tokens", type=int, default=256)
    p.set_defaults(run=longctx, backends="triton:cuda")

    p = sub.add_parser("head")
    common(p)
    p.add_argument("--tokenizer")
    p.add_argument("--out", required=True)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--max-chunks", type=int, default=8)
    p.add_argument("--stride", type=int, default=1, help="keep every stride-th position")
    p.add_argument("--vocab-block", type=int, default=16384, help="head rows quantized at a time")
    p.add_argument("--position-block", type=int, default=2048, help="positions multiplied at a time")
    p.set_defaults(run=head)

    p = sub.add_parser("head2")
    common(p)
    p.add_argument("--tokenizer")
    p.add_argument("--out", required=True)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--positions", type=int, default=1 << 20)
    p.add_argument("--split", default="train", choices=("train", "validation", "test"))
    p.set_defaults(run=head2)

    p = sub.add_parser("top1")
    p.add_argument("files", nargs="+")
    p.set_defaults(run=top1)

    p = sub.add_parser("decode")
    common(p)
    p.add_argument("--label", default="nano_bf16")
    p.add_argument("--runs", default="1:128:128,16:1024:128,64:1024:128")
    p.add_argument("--modes", default="graph", help="graph, eager or both, comma-separated")
    p.add_argument("--scheduling", default="async", help="async, sync or both, comma-separated")
    p.add_argument("--temperature", type=float, default=0.0, help="0: greedy")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--profile-steps", type=int, default=0,
                   help="this many decode steps of the last combination inside the CUDA profiler range")
    p.add_argument("--profile-replay", action="store_true",
                   help="profile replays of the graph alone instead of engine steps")
    p.add_argument("--same-process", action="store_true",
                   help="every combination in this process (default: one process each, run q6c)")
    p.add_argument("--out")
    p.set_defaults(run=decode)

    p = sub.add_parser("prefill")
    common(p)
    p.add_argument("--label", default="nano_bf16")
    p.add_argument("--runs", default="1:1024,16:1024,64:1024,64:256-1024", help="batch:tokens or batch:lo-hi,...")
    p.add_argument("--budgets", default="2048,8192", help="max_num_batched_tokens values, comma-separated")
    p.add_argument(
        "--variants", default="kernel,groups",
        help="kernel, rule, chunk[@tokens] (rule with steps of `tokens` prompt tokens or more, default all, through "
        "the chunked rule), large[@rows[:ahead]] (rule with the 4-bit products past `rows` rows through the kernel "
        "of prefill-sized batches, its loads `ahead` tiles ahead), groups or single, comma-separated",
    )
    p.add_argument(
        "--rule-tiers", default="",
        help="the rule variant's tiers, sequences=rows:warps:movers:tokens or sequences=none, comma-separated "
        "(default: the tiers the model loaded with)",
    )
    p.add_argument("--out")
    p.set_defaults(run=prefill)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
