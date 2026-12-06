#!/usr/bin/env python3
"""Kernels of the Qwen3.5-9B line alone, at the 9B model's sizes (Q2).

  gdn   kernels/gdn.py's decode step of a Gated DeltaNet layer: the 24 layers'
        launches of one decode step, captured in a CUDA graph and replayed
        (in the engine they run inside the decode graph, without Python
        between them), per batch size and num_warps. Each layer has state
        pools of its own, as in the model, so a step touches the bytes a real
        one does: 2 MiB of fp32 recurrent state per row and layer, read once
        and written once. The state traffic is reported against the A100's
        1555 GB/s.

        num_warps above 4 is timed only on request: at these sizes the kernel
        then computes wrong values (kernels/gdn.py), and this script checks
        no values.

  check which builds of that kernel reproduce the reference operations on this
        GPU, per head size (key and value head dim alike), num_warps and dtype:
        the check a model makes at load (qwen35.gdn_kernel_matches), as a
        table. Prints "Q35_KCHECK {json}" per head size.

  chunks the pieces of one Gated DeltaNet layer's prefill, as the PyTorch
        operations qwen35.py runs eagerly, for n sequences of T tokens
        (--shapes n:T,...): the depthwise convolution (F.conv1d, and the same
        sum as one multiply-add per tap, with their largest difference),
        gdn_inputs, gdn_chunks and, of that, the two triangular solves (also
        as one solve of both right-hand sides). Milliseconds between
        synchronizes, the mean of --repeats calls after one to warm up.
        Prints "Q35_KCHUNKS {json}" per shape.

  prefill kernels/gdn_prefill.py, a layer's prefill step: for each build of
        the delta rule's kernel (--builds columns:warps,...) whether the
        kernels reproduce the reference in fp32 and bf16
        (qwen35.gdn_prefill_matches), then for n sequences of T tokens
        (--shapes) the milliseconds of one layer's launches, eager: the
        inputs (convolution, norms, gates, convolution state; the same for
        every build) and the rule with its output norm per build. The same
        for the builds of the rule's CUDA kernel (--rules
        rows:warps:movers:tokens,..., kernels/gdn_rule.py; "cuda ..." among a
        shape's rule_ms), for the chunked rule's builds (--chunk-builds
        columns:prep warps:scan warps:precision,..., kernels/gdn_chunk.py;
        "chunk ..." among rule_ms, and chunk_vs_rule: each build's output
        and state against the first Triton build's in bf16, mean and largest
        difference over the mean size), and the output norm's launch alone.
        Prints "Q35_KPREFILL {json}" per build and per shape.

  w4    kernels/w4a16_g32.py's product, one call per projection of the 9B
        model as nano stacks them (the Gated DeltaNet in_proj with its 64
        rows kept in bf16) and batch size, replayed as a CUDA graph: the
        kernel as the model launches it ("nano"; past a launch's 512 rows, in
        the launches they take), every tile built for the
        rows at one and two blocks per SM, vLLM's Marlin on the same codes
        and scales (loaded the way its MarlinLinearKernel loads a
        pack-quantized linear; plus F.linear for the bf16 rows), the
        dequantized weight through cuBLAS with and without the time to
        dequantize it. Also how far nano's outputs are from Marlin's, and
        what a decode step's 128 products add up to. Prints "Q35_KW4 {json}"
        per projection and batch, and per batch.

  verify kernels/gdn_verify.py's verify and commit, the 24 layers' launches
        as one CUDA graph each, by sequences and block length, whole heads
        against the split kernels (Q4d) and the chunk kernels (Q4e, by dot
        precision). Prints "Q35_KVERIFY {json}".

  verify_profile one layer's verify and commit at each of --shapes n:Q with
        the kernels the model picks there (qwen35's GDN_VERIFY_SPLITS), each
        call once inside the CUDA profiler range, for ncu (run_qwen35.sh's
        Q35_NCU_TARGET=verify, read by verify_ncu.py). Prints
        "Q35_KVERIFYPROF {json}", the launches in order.

  draft the DFlash drafter's products (its layers, fc, its head), dense
        against 4-bit and (head) 8-bit copies, per row count (Q4c). Prints
        "Q35_KDRAFT {json}" per row count.

  attention kernels/paged_attention.py's prefill kernel at the 9B model's
        attention sizes (16 query heads on 4 key and value heads, 256 wide,
        blocks of 16 tokens), per launch setting (--configs
        rows:keys:warps[:stages],..., the query rows and context tokens a
        program takes at a time; "kernel": the kernel's own setting, "model":
        qwen35.ATTENTION_PREFILL_CONFIGS' for this GPU): whether it reproduces
        the reference (qwen35.attention_prefill_matches), then for n
        sequences of T new tokens after P cached ones (--shapes n:T[:P],...)
        the 8 attention layers' launches of one step as a CUDA graph, each
        layer with queries and a cache of its own. Prints "Q35_KATTN {json}"
        per setting and per shape.

  block kernels/block_attention.py's block attention of a speculative step at
        the 9B model's sizes: the target's 8 verify layers (16 query heads
        on 4 kv heads of 256, causal) and the DFlash drafter's 6 (32 on 8 of
        128: 5 causal within 4,096 tokens, 1 over the whole context), for n
        sequences with blocks of Q tokens and L tokens of context
        (--shapes / --drafter-shapes n:Q:L[:s], s: contexts spread from L/2
        to 3L/2), each launch (--configs / --drafter-configs: "model", what
        the model launches, or rows:keys:warps[:splits shift]) in each grid
        order (--orders batch,rows: rows is block_attention's rows_first)
        as one CUDA graph of the layers' launches, each layer with queries
        and a cache of its own. kv_mb is what the layers have to read once,
        gbps that over the time. Checks each launch's output against the
        first launch's and that one against the reference. Prints
        "Q35_KBLOCK {json}" per shape.

  kv8   the 8 attention layers with an 8-bit KV cache (kernels/kv_pairs.py)
        against the bf16 one, at the 9B model's sizes: decode rows
        (--decode-shapes n:L[:s], n sequences of L tokens of context, s as in
        block), verify rows (--verify-shapes n:Q:L[:s]), prompts
        (--prefill-shapes n:T[:P], T new tokens after P cached ones) and the
        cache write (--write-shapes tokens), each as one CUDA graph of the
        layers' launches, each layer with queries and a cache of its own.
        Variants: bf16 (what the model launches with a bf16 cache), fp8.py
        (the fp8 cache and kernels of the Llama line, --fp8py), and each of
        --codecs in each launch of --decode-tiles (block_n:warps:stages),
        --verify-tiles (block_r:block_n:warps:stages) and --prefill-tiles
        (block_m:block_n:warps:stages), "model" being the launch tables'.
        Timed like block (--passes); ratio is a variant's time over bf16's
        and err an 8-bit kernel's output against its reference over the
        reference's size. Prints "Q35_KKV8 {json}" per shape.

  block_profile one layer's block attention (the target's verify layer, the
        drafter's sliding and full layers) at each shape and launch, each
        call once inside the CUDA profiler range, for ncu (run_qwen35.sh's
        Q35_NCU_TARGET=block, read by block_ncu.py). Prints
        "Q35_KBLOCKPROF {json}", the launches in order.

  python kbench_qwen35.py gdn --batches 1,16,64 --warps 1,2,4 --out results/kbench/gdn.json
  python kbench_qwen35.py check --out results/kbench/gdn_check.json
Prints "Q35_KBENCH {json}" per row. Needs this repo on PYTHONPATH and a GPU.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.serving.nano_vllm.kernels import gdn_prefill as prefill_kernels
from src.serving.nano_vllm.kernels.fla_gdn import GDN_FLA
from src.serving.nano_vllm.kernels.gdn_chunk import GDN_CHUNK_BUILDS
from src.serving.nano_vllm.kernels.gdn_rule import GDN_RULE_BUILDS
from src.serving.nano_vllm.kernels.gdn import GDN_DECODE_WARPS, gdn_decode
from src.serving.nano_vllm.qwen35 import (
    GDN_CHUNK,
    Qwen35Config,
    gdn_chunks,
    gdn_inputs,
    gdn_kernel_matches,
    gdn_prefill_matches,
    prefill_rows,
)

A100_BANDWIDTH_GBS = 1555.0
# Qwen3.5-9B: 16 key heads, 32 value heads, head dims 128, convolution kernel 4.
KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, TAPS, LAYERS = 16, 32, 128, 128, 4, 24


def replay_seconds(step, repeats: int) -> float:
    """Seconds of one replay of ``step``'s launches as a CUDA graph."""
    step()  # compiles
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
    return (time.perf_counter() - start) / repeats


def gdn(args) -> None:
    device = "cuda"
    dtype = torch.bfloat16
    conv_dim = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM
    value_dim = VALUE_HEADS * VALUE_DIM
    generator = torch.Generator().manual_seed(0)

    def rand(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    weights = [
        (rand(conv_dim, TAPS, scale=0.5, dtype=dtype), rand(VALUE_HEADS, scale=0.5), rand(VALUE_HEADS),
         rand(VALUE_DIM, scale=0.2, dtype=dtype) + 1)
        for _ in range(LAYERS)
    ]
    results = []
    for batch in [int(b) for b in args.batches.split(",")]:
        conv = [rand(batch + 1, conv_dim, TAPS - 1, scale=0.5, dtype=dtype) for _ in range(LAYERS)]
        state = [rand(batch + 1, VALUE_HEADS, KEY_DIM, VALUE_DIM, scale=0.3) for _ in range(LAYERS)]
        proj = [rand(batch, conv_dim + value_dim + 2 * VALUE_HEADS, dtype=dtype) for _ in range(LAYERS)]
        out = torch.empty(batch, value_dim, dtype=dtype, device=device)
        slots = torch.randperm(batch, generator=generator).to(device)
        positions = torch.full((batch,), 100, device=device)
        state_bytes = LAYERS * batch * 2 * state[0][0].numel() * 4  # read once, written once
        for warps in [int(w) for w in args.warps.split(",")]:
            row = {"kernel": "gdn_decode", "batch": batch, "num_warps": warps, "default": warps == GDN_DECODE_WARPS[0]}
            try:
                seconds = replay_seconds(
                    lambda: [
                        gdn_decode(
                            proj[layer], conv[layer], state[layer], slots, positions, *weights[layer], 1e-6,
                            out=out, num_warps=warps,
                        )
                        for layer in range(LAYERS)
                    ],
                    args.repeats,
                )
                row.update(
                    ms_per_step=seconds * 1e3,
                    us_per_launch=seconds / LAYERS * 1e6,
                    state_gb_per_s=state_bytes / seconds / 1e9,
                    share_of_bandwidth=state_bytes / seconds / 1e9 / A100_BANDWIDTH_GBS,
                    finite=bool(torch.isfinite(out.float()).all() and torch.isfinite(state[0]).all()),
                )
            except Exception as exc:  # a num_warps the compiler refuses: report it, try the next
                row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            results.append(row)
            print("Q35_KBENCH " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def verify(args) -> None:
    """kernels/gdn_verify.py's verify and commit (Q4d): the 24 layers'
    verify launches of a speculative step, then their commits of every
    token, each as one CUDA graph, for n sequences of blocks of Q tokens
    (--shapes n:Q,...), per build (--builds [c|p]split:warps[:dot],...; split
    0: a program per key head, the whole value heads; c: the chunk kernels,
    split 0 their whole heads, with tl.dot precision dot, gdn_verify.CHUNK_DOT
    when not given; p: the prep kernels, each token's inputs once and then
    the walk in programs of split columns, 0 the whole head). Each layer has
    state pools of its own, as in the model.
    Every build is first checked against the references at the 9B sizes in
    bf16 (qwen35.gdn_verify_kernels_match). Prints "Q35_KVERIFY {json}" per
    build and shape."""
    from src.serving.nano_vllm.kernels import gdn_verify as kernels
    from src.serving.nano_vllm.kernels.gdn_verify import gdn_commit, gdn_verify
    from src.serving.nano_vllm.qwen35 import gdn_verify_kernels_match

    device, dtype = "cuda", torch.bfloat16
    conv_dim = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM
    value_dim = VALUE_HEADS * VALUE_DIM
    generator = torch.Generator().manual_seed(0)

    def rand(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    def parse(item):
        fields = item.split(":")
        kind = fields[0][:1] if fields[0][:1] in ("c", "p") else ""
        chunk = kind == "c"
        dot = (fields[2] if len(fields) > 2 else kernels.CHUNK_DOT) if chunk else None
        return chunk, int(fields[0][len(kind):]), int(fields[1]), dot, kind == "p"

    builds = [parse(item) for item in args.builds.split(",")]
    default_dot = kernels.CHUNK_DOT

    def precision(dot):  # the chunk kernels read gdn_verify.CHUNK_DOT at each launch
        kernels.CHUNK_DOT = dot or default_dot

    config = layer_config()
    checks = {}
    for build in builds:
        chunk, split, warps, dot, prep = build
        precision(dot)
        try:
            checks[build] = bool(
                gdn_verify_kernels_match(config, dtype, torch.device(device), warps, split, chunk, prep)
            )
        except Exception as exc:  # a build the compiler refuses
            checks[build] = f"{type(exc).__name__}: {str(exc)[:160]}"
    weights = [
        (rand(conv_dim, TAPS, scale=0.5, dtype=dtype), rand(VALUE_HEADS, scale=0.5), rand(VALUE_HEADS),
         rand(VALUE_DIM, scale=0.2, dtype=dtype) + 1)
        for _ in range(LAYERS)
    ]
    results = []
    for shape in args.shapes.split(","):
        n, block = (int(v) for v in shape.split(":"))
        conv = [rand(n + 1, conv_dim, TAPS - 1, scale=0.5, dtype=dtype) for _ in range(LAYERS)]
        state = [rand(n + 1, VALUE_HEADS, KEY_DIM, VALUE_DIM, scale=0.3) for _ in range(LAYERS)]
        proj = [rand(n * block, conv_dim + value_dim + 2 * VALUE_HEADS, dtype=dtype) for _ in range(LAYERS)]
        saved = [torch.empty(n * block, conv_dim + 2 * VALUE_HEADS, dtype=dtype, device=device) for _ in range(LAYERS)]
        slots = torch.randperm(n, generator=generator).to(device)
        counts = torch.full((n,), block, dtype=torch.long, device=device)  # every token committed
        for build in builds:
            chunk, split, warps, dot, prep = build
            precision(dot)
            row = {
                "sequences": n, "block": block, "split": split, "num_warps": warps, "chunk": chunk, "dot": dot,
                "prep": prep, "check": checks[build],
            }
            if checks[build] is not True:
                results.append(row)
                print("Q35_KVERIFY " + json.dumps(row), flush=True)
                continue

            def run_verify(split=split, warps=warps, chunk=chunk, prep=prep):
                for layer in range(LAYERS):
                    conv_weight, a_log, dt_bias, norm = weights[layer]
                    gdn_verify(proj[layer], conv[layer], state[layer], slots, conv_weight, a_log, dt_bias, norm,
                               1e-6, saved[layer], num_warps=warps, split=split, chunk=chunk, prep=prep)

            def run_commit(split=split, warps=warps, chunk=chunk, prep=prep):
                for layer in range(LAYERS):
                    conv_weight, a_log, dt_bias, _ = weights[layer]
                    gdn_commit(saved[layer], counts, conv[layer], state[layer], slots, conv_weight, a_log, dt_bias,
                               num_warps=warps, split=split, chunk=chunk, prep=prep)

            try:
                row["verify_us_per_layer"] = replay_seconds(run_verify, args.repeats) / LAYERS * 1e6
                row["commit_us_per_layer"] = replay_seconds(run_commit, args.repeats) / LAYERS * 1e6
                row["finite"] = bool(all(torch.isfinite(s).all() for s in state))
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            results.append(row)
            print("Q35_KVERIFY " + json.dumps(row), flush=True)
    precision(None)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def verify_cases(shapes: str, splits=None, warps: int = GDN_DECODE_WARPS[0]) -> list[dict]:
    """For each n:Q of ``shapes``, the verify and commit kernels the model
    picks for a step of n sequences with blocks of Q tokens: the first entry
    of qwen35.gdn_verify_splits() (``splits``) that holds it, as the model's
    gdn_verify_split does, else the whole-head kernels with the decode
    kernel's warps (``warps``, the first candidate the model checks); with
    the kernels each call launches, in order (verify_ncu.py names ncu's rows
    by them)."""
    from src.serving.nano_vllm.qwen35 import gdn_verify_splits

    table = gdn_verify_splits() if splits is None else splits
    cases = []
    for shape in shapes.split(","):
        n, block = (int(v) for v in shape.split(":"))
        entry = next((e for e in table if n <= e.rows and block >= e.min_block), None)
        if entry is None:
            pick = {"num_warps": warps, "split": 0, "chunk": False, "prep": False}
            build, kind = f"whole heads, {warps} warps", None
        else:
            pick = {"num_warps": entry.warps or warps, "split": entry.columns, "chunk": entry.chunk, "prep": entry.prep}
            kind = "chunk" if entry.chunk else "prep" if entry.prep else "split"
            build = f"{kind} {entry.columns} columns, {pick['num_warps']} warps"
        if kind == "prep":
            verify_kernels = ["_gdn_verify_prep_kernel", "_gdn_verify_walk_kernel", "_gdn_gated_norm_kernel"]
            commit_kernels = ["_gdn_commit_prep_kernel", "_gdn_commit_walk_kernel", "_gdn_conv_shift_kernel"]
        elif kind:
            verify_kernels = [f"_gdn_verify_{kind}_kernel", "_gdn_gated_norm_kernel"]
            commit_kernels = [f"_gdn_commit_{kind}_kernel", "_gdn_conv_shift_kernel"]
        else:
            verify_kernels, commit_kernels = ["_gdn_verify_kernel"], ["_gdn_commit_kernel"]
        cases.append({
            "sequences": n, "block": block, "build": build, **pick,
            "verify_kernels": verify_kernels, "commit_kernels": commit_kernels,
        })
    return cases


def verify_profile(args) -> None:
    """One layer's Gated DeltaNet verify and commit for each of --shapes
    (n:Q), with the kernels the model picks there (verify_cases), each call
    once inside the CUDA profiler range (run under ncu --profile-from-start
    off), every token of each block committed, as kbench verify does. Writes
    the order of the launches (--out) for verify_ncu.py to name ncu's rows
    by, with the state bytes each call moves: verify reads the n states,
    commit reads and writes them (2 MiB of fp32 a sequence)."""
    from src.serving.nano_vllm.kernels.gdn_verify import gdn_commit, gdn_verify

    device, dtype = "cuda", torch.bfloat16
    conv_dim = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM
    value_dim = VALUE_HEADS * VALUE_DIM
    generator = torch.Generator().manual_seed(0)

    def rand(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    conv_weight, a_log, dt_bias = rand(conv_dim, TAPS, scale=0.5, dtype=dtype), rand(VALUE_HEADS, scale=0.5), rand(VALUE_HEADS)
    norm = rand(VALUE_DIM, scale=0.2, dtype=dtype) + 1
    calls = []
    for case in verify_cases(args.shapes):
        n, block = case["sequences"], case["block"]
        conv = rand(n + 1, conv_dim, TAPS - 1, scale=0.5, dtype=dtype)
        state = rand(n + 1, VALUE_HEADS, KEY_DIM, VALUE_DIM, scale=0.3)
        proj = rand(n * block, conv_dim + value_dim + 2 * VALUE_HEADS, dtype=dtype)
        saved = torch.empty(n * block, conv_dim + 2 * VALUE_HEADS, dtype=dtype, device=device)
        slots = torch.randperm(n, generator=generator).to(device)
        counts = torch.full((n,), block, dtype=torch.long, device=device)
        pick = {key: case[key] for key in ("num_warps", "split", "chunk", "prep")}

        def run_verify(proj=proj, conv=conv, state=state, slots=slots, saved=saved, pick=pick):
            gdn_verify(proj, conv, state, slots, conv_weight, a_log, dt_bias, norm, 1e-6, saved, **pick)

        def run_commit(saved=saved, counts=counts, conv=conv, state=state, slots=slots, pick=pick):
            gdn_commit(saved, counts, conv, state, slots, conv_weight, a_log, dt_bias, **pick)

        run_verify()  # compiled
        run_commit()
        state_bytes = n * VALUE_HEADS * KEY_DIM * VALUE_DIM * 4
        calls.append((case, "verify", run_verify, state_bytes))
        calls.append((case, "commit", run_commit, 2 * state_bytes))
    torch.cuda.synchronize()
    plan = []
    torch.cuda.cudart().cudaProfilerStart()
    for case, call, fn, state_bytes in calls:
        fn()
        torch.cuda.synchronize()
        plan.append({
            "shape": f"{case['sequences']}x{case['block']}", "sequences": case["sequences"], "block": case["block"],
            "build": case["build"], "call": call, "kernels": case[f"{call}_kernels"], "state_bytes": state_bytes,
        })
    torch.cuda.cudart().cudaProfilerStop()
    print("Q35_KVERIFYPROF " + json.dumps(plan), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(plan, indent=2))


def eager_ms(fn, repeats: int) -> float:
    """Milliseconds of one eager call of ``fn``."""
    synchronize = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    fn()
    synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


def conv_by_taps(window: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """F.conv1d(window, weight[:, None], groups=channels) as a multiply-add
    per tap: window [n, channels, tokens + taps - 1], weight [channels, taps]."""
    tokens = window.shape[-1] - weight.shape[1] + 1
    out = window[:, :, :tokens] * weight[:, 0, None]
    for tap in range(1, weight.shape[1]):
        out = torch.addcmul(out, window[:, :, tap : tap + tokens], weight[:, tap, None])
    return out


def chunk_row(config: Qwen35Config, n: int, tokens: int, rand, repeats: int) -> dict:
    """The pieces' milliseconds for ``n`` sequences of ``tokens`` tokens."""
    dtype = torch.bfloat16
    conv1d = torch.nn.functional.conv1d
    weight = rand(config.conv_dim, TAPS, scale=0.5, dtype=dtype)
    a_log, dt_bias = rand(VALUE_HEADS, scale=0.5), rand(VALUE_HEADS)
    window = rand(n, config.conv_dim, tokens + TAPS - 1, dtype=dtype)
    beta_logits, decay_logits = rand(n, tokens, VALUE_HEADS, dtype=dtype), rand(n, tokens, VALUE_HEADS, dtype=dtype)
    state = rand(n, VALUE_HEADS, KEY_DIM, VALUE_DIM, scale=0.3)
    row = {"sequences": n, "tokens": tokens}
    row["conv1d_ms"] = eager_ms(lambda: conv1d(window, weight.unsqueeze(1), groups=config.conv_dim), repeats)
    row["conv_taps_ms"] = eager_ms(lambda: conv_by_taps(window, weight), repeats)
    conv = conv1d(window, weight.unsqueeze(1), groups=config.conv_dim)
    row["conv_taps_max_diff"] = float((conv_by_taps(window, weight).float() - conv.float()).abs().max())
    conv_out = torch.nn.functional.silu(conv).transpose(1, 2)
    row["inputs_ms"] = eager_ms(
        lambda: gdn_inputs(config, conv_out, beta_logits, decay_logits, a_log, dt_bias), repeats
    )
    inputs = gdn_inputs(config, conv_out, beta_logits, decay_logits, a_log, dt_bias)
    row["chunks_ms"] = eager_ms(lambda: gdn_chunks(*inputs, state), repeats)
    if torch.cuda.is_available():
        # The same products on tensor cores: fp32 inputs rounded to TF32 (10 bits of mantissa).
        exact = gdn_chunks(*inputs, state)[0]
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            row["chunks_tf32_ms"] = eager_ms(lambda: gdn_chunks(*inputs, state), repeats)
            row["chunks_tf32_max_diff"] = float((gdn_chunks(*inputs, state)[0] - exact).abs().max() / exact.abs().max())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = False
    # The systems of that call: unit lower triangular, one per chunk and head.
    count = n * VALUE_HEADS * -(-tokens // GDN_CHUNK)
    system = rand(count, GDN_CHUNK, GDN_CHUNK, scale=0.1).tril(-1)
    writes, reads = rand(count, GDN_CHUNK, VALUE_DIM), rand(count, GDN_CHUNK, KEY_DIM)
    solve = torch.linalg.solve_triangular
    row["two_solves_ms"] = eager_ms(
        lambda: (
            solve(system, writes, upper=False, unitriangular=True),
            solve(system, reads, upper=False, unitriangular=True),
        ),
        repeats,
    )
    both = torch.cat((writes, reads), dim=-1)
    row["one_solve_ms"] = eager_ms(lambda: solve(system, both, upper=False, unitriangular=True), repeats)
    return {key: round(value, 3) if isinstance(value, float) else value for key, value in row.items()}


def layer_config() -> Qwen35Config:
    """A config with the 9B model's Gated DeltaNet sizes."""
    return Qwen35Config(
        vocab_size=16, hidden_size=4096, intermediate_size=8, num_hidden_layers=1, num_attention_heads=16,
        num_key_value_heads=4, head_dim=256, layer_types=("linear_attention",), linear_num_key_heads=KEY_HEADS,
        linear_num_value_heads=VALUE_HEADS, linear_key_head_dim=KEY_DIM, linear_value_head_dim=VALUE_DIM,
        linear_conv_kernel_dim=TAPS,
    )


def prefill(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # the CPU: Triton's interpreter
    dtype = torch.bfloat16
    config = layer_config()
    builds = [tuple(int(v) for v in build.split(":")) for build in args.builds.split(",")]
    # The delta rule's CUDA kernel: rows a thread, computing warps, moving warps, tokens a slot.
    rules = [] if args.rules == "none" else [tuple(int(v) for v in rule.split(":")) for rule in args.rules.split(",")]
    # The chunked rule: "fla" (kernels/fla_gdn.py, the port of FLA's kernels), or a kernels/gdn_chunk.py
    # build, columns a scan program:prep warps:scan warps:precision:scan stages.
    chunk_builds = [] if args.chunk_builds == "none" else [
        GDN_FLA if build == GDN_FLA else
        (*(int(v) for v in build.split(":")[:3]), build.split(":")[3], int(build.split(":")[4]))
        for build in args.chunk_builds.split(",")
    ]
    results = []
    usable = []
    usable_rules = []
    usable_chunks = []
    for block_v, warps in builds:
        row = {"kernel": "gdn_prefill", "columns": block_v, "num_warps": warps}
        for name, check in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            try:
                row["matches_" + name] = gdn_prefill_matches(config, check, device, block_v, warps)
            except Exception as exc:  # a build the compiler refuses
                row["matches_" + name] = f"{type(exc).__name__}: {str(exc)[:200]}"
        if row["matches_fp32"] is True and row["matches_bf16"] is True:
            usable.append((block_v, warps))
        results.append(row)
        print("Q35_KPREFILL " + json.dumps(row), flush=True)
    for rule in rules:
        row = {"kernel": "gdn_rule", "rows": rule[0], "num_warps": rule[1], "movers": rule[2], "slot_tokens": rule[3]}
        for name, check in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            try:
                row["matches_" + name] = gdn_prefill_matches(
                    config, check, device, *prefill_kernels.GDN_PREFILL_BUILDS[0], rule=rule
                )
            except Exception as exc:  # no such build, or the extension did not compile
                row["matches_" + name] = f"{type(exc).__name__}: {str(exc)[:200]}"
        if row["matches_fp32"] is True and row["matches_bf16"] is True:
            usable_rules.append(rule)
        results.append(row)
        print("Q35_KPREFILL " + json.dumps(row), flush=True)
    for build in chunk_builds:
        if build == GDN_FLA:
            row = {"kernel": "gdn_chunk", "build": GDN_FLA}
        else:
            row = {"kernel": "gdn_chunk", "columns": build[0], "prep_warps": build[1], "scan_warps": build[2],
                   "precision": build[3], "scan_stages": build[4]}
        for name, check in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            try:
                row["matches_" + name] = gdn_prefill_matches(
                    config, check, device, *prefill_kernels.GDN_PREFILL_BUILDS[0], chunk=build
                )
            except Exception as exc:  # a build the compiler refuses
                row["matches_" + name] = f"{type(exc).__name__}: {str(exc)[:200]}"
        if row["matches_bf16"] is True:  # the model's dtype; fp32 is reported
            usable_chunks.append(build)
        results.append(row)
        print("Q35_KPREFILL " + json.dumps(row), flush=True)

    generator = torch.Generator().manual_seed(0)

    def rand(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    heads = VALUE_HEADS
    conv_weight = rand(config.conv_dim, TAPS, scale=0.5, dtype=dtype)
    a_log, dt_bias = rand(heads, scale=0.5), rand(heads)
    norm_weight = rand(VALUE_DIM, scale=0.2, dtype=dtype) + 1
    for shape in args.shapes.split(","):
        n, tokens = (int(v) for v in shape.split(":"))
        row = {"kernel": "gdn_prefill", "sequences": n, "tokens": tokens}
        try:
            conv = rand(n, config.conv_dim, TAPS - 1, scale=0.5, dtype=dtype)
            state = rand(n, heads, KEY_DIM, VALUE_DIM, scale=0.3)
            proj = rand(n * tokens, config.conv_dim + config.value_dim + 2 * heads, dtype=dtype)
            rows = prefill_rows(
                [tokens] * n, 0, torch.arange(n, device=device), torch.zeros(n, dtype=torch.bool, device=device), device,
                positions=[0] * n,
            )
            index = (rows.starts, rows.lens, rows.slots, rows.keep)
            sizes = (KEY_HEADS, heads // KEY_HEADS, KEY_DIM, VALUE_DIM, TAPS)
            inputs = lambda: prefill_kernels.gdn_prefill_inputs(  # noqa: E731
                proj, conv, rows.token_seqs, *index, conv_weight, a_log, dt_bias, sizes
            )
            row["inputs_ms"] = round(eager_ms(inputs, args.repeats), 3)
            keys, gates, values = inputs()
            out = torch.empty(n * tokens, config.value_dim, dtype=dtype, device=device)
            row["rule_ms"] = {}
            for block_v, warps in usable:
                rule = lambda: prefill_kernels.gdn_prefill_rule(  # noqa: E731
                    keys, gates, values, proj, state, *index, norm_weight, 1e-6, out, sizes, block_v, warps
                )
                row["rule_ms"][f"{block_v}:{warps}"] = round(eager_ms(rule, args.repeats), 3)
            for build in usable_rules:
                rule = lambda: prefill_kernels.gdn_prefill_rule(  # noqa: E731
                    keys, gates, values, proj, state, *index, norm_weight, 1e-6, out, sizes,
                    *prefill_kernels.GDN_PREFILL_BUILDS[0], build,
                )
                row["rule_ms"]["cuda " + ":".join(str(v) for v in build)] = round(eager_ms(rule, args.repeats), 3)
            if usable_chunks:
                # The token-by-token rule's output and state from this state, to hold each chunk build's against.
                base_state = state.clone()
                want_state = state.clone()
                want = prefill_kernels.gdn_prefill_rule(
                    keys, gates, values, proj, want_state, *index, norm_weight, 1e-6, out.clone(), sizes,
                    *(usable[0] if usable else prefill_kernels.GDN_PREFILL_BUILDS[0]),
                ).float()
                row["chunk_vs_rule"] = {}
            if GDN_FLA in usable_chunks:
                # FLA's kernels take the keys in the model's dtype and the decay's log (inputs with fla=True).
                inputs_fla = lambda: prefill_kernels.gdn_prefill_inputs(  # noqa: E731
                    proj, conv, rows.token_seqs, *index, conv_weight, a_log, dt_bias, sizes, fla=True
                )
                row["inputs_fla_ms"] = round(eager_ms(inputs_fla, args.repeats), 3)
                fla_keys, fla_gates, _ = inputs_fla()
            for build in usable_chunks:
                fla = build == GDN_FLA
                name = "chunk " + (GDN_FLA if fla else ":".join(str(v) for v in build))
                rule_keys, rule_gates = (fla_keys, fla_gates) if fla else (keys, gates)
                rule = lambda: prefill_kernels.gdn_prefill_rule(  # noqa: E731
                    rule_keys, rule_gates, values, proj, state, *index, norm_weight, 1e-6, out, sizes,
                    *prefill_kernels.GDN_PREFILL_BUILDS[0], None, build, rows.phases, rows.max_chunks, rows.fla_plan,
                )
                row["rule_ms"][name] = round(eager_ms(rule, args.repeats), 3)
                got_state = base_state.clone()
                got = prefill_kernels.gdn_prefill_rule(
                    rule_keys, rule_gates, values, proj, got_state, *index, norm_weight, 1e-6, out.clone(), sizes,
                    *prefill_kernels.GDN_PREFILL_BUILDS[0], None, build, rows.phases, rows.max_chunks, rows.fla_plan,
                ).float()
                row["chunk_vs_rule"][name] = {
                    "out_mean": round(((got - want).abs().mean() / want.abs().mean()).item(), 6),
                    "out_max": round(((got - want).abs().max() / want.abs().mean()).item(), 5),
                    "state_mean": round(((got_state - want_state).abs().mean() / want_state.abs().mean()).item(), 6),
                    "state_max": round(((got_state - want_state).abs().max() / want_state.abs().mean()).item(), 5),
                }
            if args.fla:
                fla_row(row, keys, gates, values, state, rows, n, tokens, args.repeats)
            # The output norm's launch, which every rule_ms above includes.
            raw = torch.empty_like(values)
            norm = lambda: prefill_kernels._launch_norm(raw.copy_(values), proj, norm_weight, 1e-6, out, sizes)  # noqa: E731
            copy = lambda: raw.copy_(values)  # noqa: E731
            row["norm_ms"] = round(eager_ms(norm, args.repeats) - eager_ms(copy, args.repeats), 3)
            row["finite"] = bool(torch.isfinite(out.float()).all() and torch.isfinite(state).all())
        except Exception as exc:  # out of memory at a large shape: the others still count
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        results.append(row)
        print("Q35_KPREFILL " + json.dumps(row), flush=True)
    if GDN_FLA in usable_chunks:
        # The candidate the autotuner kept for each of kernels/fla_gdn.py's kernels on this GPU.
        from src.serving.nano_vllm.kernels import fla_gdn

        row = {"kernel": "fla_configs"}
        for name in ("_fla_kkt_kernel", "_fla_solve_tril_kernel", "_fla_w_u_kernel", "_fla_states_kernel",
                     "_fla_output_kernel"):
            best = getattr(getattr(fla_gdn, name), "best_config", None)
            row[name.strip("_")] = None if best is None else {
                **best.kwargs, "num_warps": best.num_warps, "num_stages": best.num_stages,
            }
        results.append(row)
        print("Q35_KPREFILL " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def fla_row(row, keys, gates, values, state, rows, n, tokens, repeats) -> None:
    """vLLM's chunked delta rule (its copy of FLA's chunk_gated_delta_rule, the
    kernels vLLM runs for a Qwen3.5 prefill on the A100) on the same inputs:
    row["rule_ms"]["fla (vLLM)"] (the rule alone: no output norm, so a little
    less work than the other entries) and row["fla_vs_rule"], its final states
    against the token-by-token rule's from the same start. A missing vLLM or
    another signature is reported in row["fla"] and the rest still counts."""
    chunk_gated_delta_rule = None
    errors = []
    for module in ("vllm.third_party.flash_linear_attention.ops", "vllm.model_executor.layers.fla.ops"):
        try:  # vLLM 0.34 keeps its copy of FLA under third_party; earlier versions under layers.fla
            chunk_gated_delta_rule = importlib.import_module(module).chunk_gated_delta_rule
            row["fla_module"] = module
            break
        except Exception as exc:  # no vLLM in this venv, or it moved again
            errors.append(f"{module}: {type(exc).__name__}: {str(exc)[:120]}")
    if chunk_gated_delta_rule is None:
        row["fla"] = "; ".join(errors)
        return
    try:
        total = keys.shape[0]
        key_dim = KEY_HEADS * KEY_DIM
        q = keys[:, :key_dim].reshape(1, total, KEY_HEADS, KEY_DIM).to(torch.bfloat16)
        k = keys[:, key_dim:].reshape(1, total, KEY_HEADS, KEY_DIM).to(torch.bfloat16)
        beta = gates[:, KEY_HEADS : KEY_HEADS + VALUE_HEADS].reshape(1, total, VALUE_HEADS).float().contiguous()
        alpha = gates[:, KEY_HEADS + VALUE_HEADS :].reshape(1, total, VALUE_HEADS).float()
        g = torch.log(alpha).clamp_min(-60.0).contiguous()
        v = values.reshape(1, total, VALUE_HEADS, VALUE_DIM).to(torch.bfloat16)
        cu = torch.arange(0, (n + 1) * tokens, tokens, dtype=torch.int32, device=keys.device)
        # FLA's states are [N, heads, value dim, key dim]: the transpose of nano's.
        start = torch.zeros(n, VALUE_HEADS, VALUE_DIM, KEY_DIM, dtype=torch.float32, device=keys.device)

        def call(q, k):
            return chunk_gated_delta_rule(
                q, k, v, g, beta, scale=1.0, initial_state=start, output_final_state=True, cu_seqlens=cu,
            )

        try:
            call(q, k)
            row["fla_heads"] = "grouped"
        except Exception:  # a version that wants as many query/key heads as value heads
            repeat = VALUE_HEADS // KEY_HEADS
            q, k = q.repeat_interleave(repeat, dim=2), k.repeat_interleave(repeat, dim=2)
            call(q, k)
            row["fla_heads"] = "repeated"
        row["rule_ms"]["fla (vLLM)"] = round(eager_ms(lambda: call(q, k), repeats), 3)
        _, final = call(q, k)
        want_state = _token_rule_states(keys, gates, values, rows, n)  # from zero states, as the call starts
        final = final.transpose(-1, -2).float()
        row["fla_vs_rule"] = {
            "state_mean": round(((final - want_state).abs().mean() / want_state.abs().mean()).item(), 6),
            "state_max": round(((final - want_state).abs().max() / want_state.abs().mean()).item(), 5),
        }
    except Exception as exc:  # another signature: the other rows still count
        row["fla"] = f"{type(exc).__name__}: {str(exc)[:300]}"


def _token_rule_states(keys, gates, values, rows, n):
    """The states the token-by-token Triton rule leaves from zero states (fresh sequences)."""
    state = torch.zeros(n, VALUE_HEADS, KEY_DIM, VALUE_DIM, dtype=torch.float32, device=keys.device)
    raw = torch.empty_like(values)
    fresh = torch.zeros(n, dtype=rows.keep.dtype, device=keys.device)
    sizes = (KEY_HEADS, VALUE_HEADS // KEY_HEADS, KEY_DIM, VALUE_DIM, TAPS)
    prefill_kernels._launch_rule(
        keys, gates, values, state, rows.starts, rows.lens, torch.arange(n, device=keys.device), fresh, raw, sizes,
        *prefill_kernels.GDN_PREFILL_BUILDS[0],
    )
    return state


def chunks(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = layer_config()
    generator = torch.Generator().manual_seed(0)

    def rand(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    results = []
    for shape in args.shapes.split(","):
        n, tokens = (int(v) for v in shape.split(":"))
        try:
            row = chunk_row(config, n, tokens, rand, args.repeats)
        except Exception as exc:  # out of memory at a large shape: the others still count
            row = {"sequences": n, "tokens": tokens, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        if device == "cuda":
            torch.cuda.empty_cache()
        results.append(row)
        print("Q35_KCHUNKS " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def check(args) -> None:
    results = []
    for dim in [int(d) for d in args.dims.split(",")]:
        config = Qwen35Config(
            vocab_size=8, hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1,
            num_key_value_heads=1, head_dim=8, layer_types=("linear_attention",), linear_num_key_heads=4,
            linear_num_value_heads=8, linear_key_head_dim=dim, linear_value_head_dim=dim, linear_conv_kernel_dim=TAPS,
        )
        row = {"key_head_dim": dim, "value_head_dim": dim}
        for dtype in [getattr(torch, name) for name in args.dtypes.split(",")]:
            for warps in [int(w) for w in args.warps.split(",")]:
                name = f"{str(dtype).removeprefix('torch.')}_w{warps}"
                try:
                    row[name] = gdn_kernel_matches(config, dtype, torch.device("cuda"), warps)
                except Exception as exc:
                    row[name] = f"{type(exc).__name__}: {str(exc)[:120]}"
        results.append(row)
        print("Q35_KCHECK " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


# The 9B model's quantized projections as nano stacks them (and vLLM runs
# them: 128 Marlin launches a decode step): quantized rows, inputs, rows the
# checkpoint keeps in bf16, calls a step. The last entry is no call of the
# model (0 calls: a step's sums leave it out): the Gated DeltaNet in_proj's
# quantized rows alone, to tell its 4-bit product from its bf16 rows (at 16
# rows run k4a measured the stacked in_proj at 678 GB/s, attention's
# in_proj at 1,213).
W4_SHAPES = {
    "gdn in_proj": (12288, 4096, 64, 24),
    "gdn out_proj": (4096, 4096, 0, 24),
    "attention in_proj": (10240, 4096, 0, 8),
    "attention o_proj": (4096, 4096, 0, 8),
    "gate_up": (24576, 4096, 0, 32),
    "down": (4096, 12288, 0, 32),
    "gdn in_proj 4-bit rows alone": (12288, 4096, 0, 0),
}


def marlin_call(codes: torch.Tensor, scales: torch.Tensor, dense, x: torch.Tensor):
    """vLLM's Marlin on the same weight, as MarlinLinearKernel (0.34) prepares a
    pack-quantized linear: weight_packed transposed to GPTQ's layout and
    repacked, the scales permuted, no zero points, type uint4b8. The call also
    makes the bf16 rows' outputs, so it does the work of nano's."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
    from vllm.scalar_type import scalar_types

    from src.serving.nano_vllm.kernels.w4a16_g32 import compressed_pack

    n, k = codes.shape
    qweight = ops.gptq_marlin_repack(compressed_pack(codes).t().contiguous(), size_k=k, size_n=n, num_bits=4)
    weight_scale = mu.marlin_permute_scales(scales.t().contiguous(), size_k=k, size_n=n, group_size=32)
    zero_points = mu.marlin_make_empty(x.device)

    def call():
        out = mu.apply_gptq_marlin_linear(
            input=x, weight=qweight, weight_scale=weight_scale, weight_zp=zero_points, workspace=None,
            wtype=scalar_types.uint4b8, output_size_per_partition=n, input_size_per_partition=k,
        )
        return out if dense is None else (out, F.linear(x, dense))

    return call


def w4_projection(
    name: str, spec: tuple, batches: list[int], repeats: int, step_us: dict, large_from: int = 0
) -> list[dict]:
    """One projection's rows; its calls' microseconds join ``step_us`` (rows -> impl -> a step's sum).
    ``large_from``: the rows from which gemm_w4g32_large is timed too (0: never)."""
    from src.serving.nano_vllm.kernels import w4a16_g32 as g32
    from src.serving.nano_vllm.kernels.w4a16 import W4A16_TILED_TILES, tiled_chunk_rows

    n, k, dense_rows, calls = spec
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 16, (n, k), generator=generator, dtype=torch.uint8).cuda()
    scales = (torch.rand(n, k // 32, generator=generator) * (2 / 15) * k**-0.5).to(torch.bfloat16).cuda()
    dense = None
    if dense_rows:
        dense = (torch.randn(dense_rows, k, generator=generator) * k**-0.5).to(torch.bfloat16).cuda()
    weight = g32.pack_w4g32(codes, scales, dense)
    full = g32.dequantize_w4g32(weight)
    dequantize_us = eager_ms(lambda: g32.dequantize_w4g32(weight), repeats) * 1e3
    out = []
    for rows in batches:
        x = torch.randn(rows, k, generator=generator).to(torch.bfloat16).cuda()
        row = {"shape": name, "n": n, "k": k, "dense": dense_rows, "calls": calls, "rows": rows,
               "dequantize_us": dequantize_us}
        try:
            impls = {}
            if rows <= g32.W4G32_MAX_ROWS:
                tile_k, tile_n, _ = g32.w4g32_launch_config(rows, n, k, g32.W4G32_CONFIG, sm_count)
                row["auto_tile"] = f"{tile_k}x{tile_n}"
                impls["nano"] = lambda x=x: g32.w4g32_linear(x, weight)
                for tile in g32.W4G32_TILES_BY_MT[tiled_chunk_rows(rows)[1] // 16]:
                    tile_k, tile_n = W4A16_TILED_TILES[tile]
                    if n % tile_n or k % tile_k:
                        continue
                    for per_sm in (1, 2):
                        config = {"tile": tile, "blocks_per_sm": per_sm}
                        impls[f"nano {tile} x{per_sm}"] = lambda x=x, config=config: g32.w4g32_linear(x, weight, config)
            else:  # past a launch's rows: the kernel in w4g32_launches' launches
                row["launches"] = g32.w4g32_launches(rows)
                impls["nano"] = lambda x=x, rows=rows: g32.w4g32_linear(x, weight, {"max_rows": rows})
            impls["dequantize + cublas"] = lambda x=x: g32.w4g32_linear(x, weight, {"max_rows": 0})
            impls["cublas bf16"] = lambda x=x: F.linear(x, full)
            if large_from and rows >= large_from:
                # gemm_w4g32_large: as w4g32_linear would launch it, with its loads one
                # tile ahead instead of two, in the chunks it did not pick, and with
                # the other budgets of x a launch (none: up to eight chunks) where
                # they launch otherwise.
                on = {"large": True, "max_rows": 0}
                budget = g32.W4G32_CONFIG["large_x_bytes"]
                row["large_launches"] = g32.w4g32_large_launches(rows, k=k, x_bytes=budget)
                impls["large"] = lambda x=x: g32.w4g32_linear(x, weight, on)
                impls["large ahead 1"] = lambda x=x: g32.w4g32_linear(x, weight, {**on, "large_ahead": 1})
                for other in (24 << 20, 0):
                    if g32.w4g32_large_launches(rows, k=k, x_bytes=other) != row["large_launches"]:
                        impls[f"large x {other >> 20} MiB" if other else "large x unlimited"] = (
                            lambda x=x, other=other: g32.w4g32_linear(x, weight, {**on, "large_x_bytes": other})
                        )
                picked = {chunk for _, chunk in row["large_launches"]}
                for chunk in g32.W4G32_LARGE_CHUNK_ROWS:
                    if picked != {chunk}:
                        impls[f"large chunk {chunk}"] = lambda x=x, chunk=chunk: g32.w4g32_linear(
                            x, weight, {**on, "large_chunk": chunk}
                        )
                theirs = impls["cublas bf16"]()[:, :n].float()
                mine = impls["large"]()[:, :n].float()
                row["large_max_diff_of_rms"] = float((mine - theirs).abs().max() / theirs.square().mean().sqrt())
                row["large_same_bits"] = float((mine == theirs).float().mean())
            try:
                marlin = marlin_call(codes, scales, dense, x)
                theirs = marlin()
                theirs = (theirs[0] if dense is not None else theirs).float()
                mine = impls["nano"]()[:, :n].float()
                row["marlin_max_diff_of_rms"] = float((mine - theirs).abs().max() / theirs.square().mean().sqrt())
                row["marlin_same_bits"] = float((mine == theirs).float().mean())
                impls["marlin"] = marlin
            except Exception as exc:  # another vLLM, or none: the other rows still count
                row["marlin_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            us = {impl: replay_seconds(fn, repeats) * 1e6 for impl, fn in impls.items()}
            row["us"] = us
            tiles = {impl: value for impl, value in us.items() if impl.startswith("nano ")}
            larges = {impl: value for impl, value in us.items() if impl.startswith("large")}
            if larges:
                row["best_large"] = min(larges, key=larges.get)
                row["large_tflops"] = 2e-6 * rows * n * k / us["large"]
                row["cublas_tflops"] = 2e-6 * rows * n * k / us["cublas bf16"]
            if tiles:
                row["best_tile"] = min(tiles, key=tiles.get).removeprefix("nano ")
                traffic = weight.nbytes() + 2 * rows * (k + n + dense_rows)
                row["nano_gb_per_s"] = traffic / us["nano"] * 1e-3
                row["share_of_bandwidth"] = row["nano_gb_per_s"] / A100_BANDWIDTH_GBS
            sums = step_us[rows]
            for key, value in (
                ("nano", us["nano"]),
                ("best tile", min(tiles.values()) if tiles else us["nano"]),
                ("dequantize + cublas", us["dequantize + cublas"]),
                ("marlin", us.get("marlin")),
                ("cublas bf16", us["cublas bf16"]),
                ("large", us.get("large")),
                ("best large", min(larges.values()) if larges else None),
            ):
                if value is None or (key in sums and sums[key] is None):
                    sums[key] = None  # a projection without it: no sum
                else:
                    sums[key] = sums.get(key, 0.0) + calls * value
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        out.append(row)
        print("Q35_KW4 " + json.dumps(row), flush=True)
    return out


def w4(args) -> None:
    from src.serving.nano_vllm.kernels.cuda_ext import load_cuda_extension
    from src.serving.nano_vllm.kernels.w4a16_g32 import W4G32_EXTENSION, W4G32_LARGE_EXTENSION

    if load_cuda_extension(W4G32_EXTENSION) is None:
        raise SystemExit("building kernels/csrc/w4a16_g32.cu failed (see the log)")
    if args.large_from and load_cuda_extension(W4G32_LARGE_EXTENSION) is None:
        raise SystemExit("building kernels/csrc/w4a16_g32_large.cu failed (see the log)")
    batches = [int(v) for v in args.batches.split(",")]
    results = []
    step_us: dict[int, dict] = {rows: {} for rows in batches}
    for name, spec in W4_SHAPES.items():
        results += w4_projection(name, spec, batches, args.repeats, step_us, args.large_from)
        torch.cuda.empty_cache()
    for rows in batches:
        row = {"rows": rows, "step_ms": {key: None if value is None else value * 1e-3 for key, value in step_us[rows].items()}}
        results.append(row)
        print("Q35_KW4 " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def w4step(args) -> None:
    """A prefill-sized step's 128 4-bit products in the order the 9B model's
    forward pass runs them (8 times: three Gated DeltaNet layers, then an
    attention layer; each in_proj, out_proj, gate_up, down), eager, for each
    of --rows: every weight dequantized right before its product on the one
    stream (w4g32_linear past max_rows, what nano runs), with the next weight
    dequantized on a side stream meanwhile (W4G32Prefetch, NANO_W4_PREFETCH),
    cuBLAS on weights already in bf16 (no dequantize at all: the floor), and
    the dequantize kernels alone. Each call has a weight object of its own
    over a shared copy of its shape's codes, as the prefetch keys them. Also
    whether the prefetch's products are w4g32_linear's bits. Milliseconds per
    step, the mean of --repeats after one to warm up. Prints "Q35_KW4STEP {json}"
    per row count."""
    import dataclasses

    from src.serving.nano_vllm.kernels import w4a16_g32 as g32
    from src.serving.nano_vllm.kernels.cuda_ext import load_cuda_extension

    if load_cuda_extension(g32.W4G32_EXTENSION) is None:
        raise SystemExit("building kernels/csrc/w4a16_g32.cu failed (see the log)")
    generator = torch.Generator().manual_seed(0)
    packed, full = {}, {}
    for name, (n, k, dense_rows, _) in W4_SHAPES.items():
        codes = torch.randint(0, 16, (n, k), generator=generator, dtype=torch.uint8).cuda()
        scales = (torch.rand(n, k // 32, generator=generator) * (2 / 15) * k**-0.5).to(torch.bfloat16).cuda()
        dense = (torch.randn(dense_rows, k, generator=generator) * k**-0.5).to(torch.bfloat16).cuda() if dense_rows else None
        packed[name] = g32.pack_w4g32(codes, scales, dense)
        full[name] = g32.dequantize_w4g32(packed[name])
    layers = (["gdn in_proj", "gdn out_proj"] * 3 + ["attention in_proj", "attention o_proj"])
    names = []
    for block in range(8):
        for layer in range(4):
            mixer = layers[2 * layer : 2 * layer + 2]
            names += [*mixer, "gate_up", "down"]
    assert len(names) == 128
    calls = [(name, dataclasses.replace(packed[name])) for name in names]
    prefetch = g32.W4G32Prefetch([weight for _, weight in calls], torch.device("cuda"))
    off = {"max_rows": 0}
    results = []
    for rows in [int(v) for v in args.rows.split(",")]:
        xs = {k: torch.randn(rows, k, generator=generator).to(torch.bfloat16).cuda() for k in {4096, 12288}}

        def plain():
            for name, weight in calls:
                g32.w4g32_linear(xs[weight.shape[1]], weight, off)

        def prefetched():
            for name, weight in calls:
                prefetch.linear(xs[weight.shape[1]], weight, off)

        def bf16():
            for name, weight in calls:
                F.linear(xs[weight.shape[1]], full[name])

        def dequantize():
            for name, weight in calls:
                g32.dequantize_w4g32(weight)

        same = all(
            torch.equal(prefetch.linear(xs[w.shape[1]], w, off), g32.w4g32_linear(xs[w.shape[1]], w, off))
            for _, w in calls
        )
        row = {"rows": rows, "same_bits": same, "ms": {}}
        for impl, fn in (("dequantize + cublas", plain), ("prefetch", prefetched), ("cublas bf16", bf16),
                         ("dequantize alone", dequantize)):
            row["ms"][impl] = eager_ms(fn, args.repeats)
        ms = row["ms"]
        hidden = ms["dequantize + cublas"] - ms["prefetch"]
        row["saved_ms"] = hidden
        row["share_of_dequantize_hidden"] = hidden / max(ms["dequantize + cublas"] - ms["cublas bf16"], 1e-9)
        results.append(row)
        print("Q35_KW4STEP " + json.dumps(row), flush=True)
        xs = None  # the inputs go before the next row count's
        torch.cuda.empty_cache()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def gemm_profile(args) -> None:
    """The 4-bit products of a prefill-sized step, each path once inside the
    CUDA profiler range (run under ncu --profile-from-start off): for each of
    --shapes, gemm_w4g32 as w4g32_linear launches it (launches of up to 512
    rows), gemm_w4g32_large with its loads two and one tiles ahead (and in
    launches of up to eight chunks where large_x_bytes splits them further),
    the dequantize kernel and cuBLAS on the dequantized weight. Writes the order
    of the launches (--out) for gemm_ncu.py to name ncu's rows by."""
    from src.serving.nano_vllm.kernels import w4a16_g32 as g32
    from src.serving.nano_vllm.kernels.cuda_ext import load_cuda_extension

    for name in (g32.W4G32_EXTENSION, g32.W4G32_LARGE_EXTENSION):
        if load_cuda_extension(name) is None:
            raise SystemExit(f"building kernels/csrc/{name}.cu failed (see the log)")
    rows = args.rows
    generator = torch.Generator().manual_seed(0)
    cases = []
    for shape in args.shapes.split(","):
        n, k = (W4_SHAPES[shape][0], W4_SHAPES[shape][1])
        codes = torch.randint(0, 16, (n, k), generator=generator, dtype=torch.uint8).cuda()
        scales = (torch.rand(n, k // 32, generator=generator) * (2 / 15) * k**-0.5).to(torch.bfloat16).cuda()
        weight = g32.pack_w4g32(codes, scales)
        x = torch.randn(rows, k, generator=generator).to(torch.bfloat16).cuda()
        full = g32.dequantize_w4g32(weight)
        on = {"large": True, "max_rows": 0}
        launches = len(g32.w4g32_large_launches(rows, k=k, x_bytes=g32.W4G32_CONFIG["large_x_bytes"]))
        impls = [
            ("gemm_w4g32", len(g32.w4g32_launches(rows)), lambda x=x, w=weight: g32.w4g32_linear(x, w, {"max_rows": rows})),
            ("large, 2 ahead", launches, lambda x=x, w=weight: g32.w4g32_linear(x, w, {**on, "large_ahead": 2})),
            ("large, 1 ahead", launches, lambda x=x, w=weight: g32.w4g32_linear(x, w, {**on, "large_ahead": 1})),
        ]
        if launches != len(g32.w4g32_large_launches(rows)):  # the x budget splits them: the launch it replaced too
            impls.append(("large, x unlimited", len(g32.w4g32_large_launches(rows)),
                          lambda x=x, w=weight: g32.w4g32_linear(x, w, {**on, "large_x_bytes": 0})))
        impls += [
            ("dequantize", 1, lambda w=weight: g32.dequantize_w4g32(w)),
            ("cublas", None, lambda x=x, full=full: F.linear(x, full)),
        ]
        for impl, launches, fn in impls:
            fn()  # compiled, workspaces made, cuBLAS's heuristics settled
        torch.cuda.synchronize()
        cases.append((shape, n, k, impls))
    plan = []
    torch.cuda.cudart().cudaProfilerStart()
    for shape, n, k, impls in cases:
        for impl, launches, fn in impls:
            fn()
            torch.cuda.synchronize()
            plan.append({"shape": shape, "n": n, "k": k, "rows": rows, "impl": impl, "launches": launches})
    torch.cuda.cudart().cudaProfilerStop()
    print("Q35_KGEMMPROF " + json.dumps(plan), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(plan, indent=2))


def mma(args) -> None:
    """mma_probe.cu: a loop of nothing but mma, by accumulators a thread, integer
    instructions after each mma, and blocks of 4 warps an SM is given. TFLOPS
    of the whole device; the A100's bf16 peak is 312."""
    from torch.utils.cpp_extension import load

    from src.serving.nano_vllm.kernels.cuda_ext import max_smem_per_block

    major, minor = torch.cuda.get_device_capability(0)
    extension = load(
        name=f"q35_mma_probe_sm{major}{minor}", sources=[str(Path(__file__).with_name("mma_probe.cu"))],
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-DNANO_MAX_SMEM_BYTES={max_smem_per_block(0)}"], verbose=False,
    )
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    one = torch.tensor(1.0, dtype=torch.bfloat16).view(torch.int16).item() & 0xFFFF
    operands = torch.full((20,), one | one << 16, dtype=torch.int32, device="cuda")
    results = []
    for acc in (32, 16, 8):
        for fill in (0, 4, 12):
            for per_sm in [int(v) for v in args.blocks.split(",")]:
                grid = sm_count * per_sm
                iters = max(1, args.mmas // (per_sm * acc))  # about as many mmas an SM whatever the setting
                out = torch.empty(grid * 128, dtype=torch.float32, device="cuda")
                row = {"acc": acc, "fill": fill, "blocks_per_sm": per_sm, "warps_per_sm": 4 * per_sm, "iters": iters}
                try:
                    ms = eager_ms(lambda: extension.mma_probe(operands, out, acc, fill, grid, iters), args.repeats)
                    row["ms"] = ms
                    row["tflops"] = grid * 4 * iters * acc * 4096 / ms * 1e-9
                    row["cycles_per_mma_and_warp"] = ms * 1e-3 * 1.41e9 / (iters * acc)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                results.append(row)
                print("Q35_KMMA " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def dense(args) -> None:
    """The BF16 rows stacked under a Gated DeltaNet layer's 4-bit input
    projection (64 x 4096 for the 9B model), 24 layers' launches as one CUDA
    graph: cuBLAS and a copy into the stacked output's last columns, and
    kernels/dense_rows.py's kernel at each --blocks setting."""
    from src.serving.nano_vllm.kernels.dense_rows import dense_rows

    generator = torch.Generator().manual_seed(0)
    n, k, wide = 64, 4096, 12288 + 64
    weights = [(torch.randn(n, k, generator=generator) * 0.05).to(torch.bfloat16).cuda() for _ in range(LAYERS)]
    settings = [tuple(int(v) for v in item.split("x")) for item in args.blocks.split(",")]
    results = []
    for rows in [int(b) for b in args.batches.split(",")]:
        xs = [torch.randn(rows, k, generator=generator).to(torch.bfloat16).cuda() for _ in range(LAYERS)]
        outs = [torch.zeros(rows, wide, dtype=torch.bfloat16, device="cuda") for _ in range(LAYERS)]

        def cublas():
            for x, weight, out in zip(xs, weights, outs):
                out[:, wide - n :] = F.linear(x, weight)

        row = {"rows": rows, "layers": LAYERS, "cublas_us": replay_seconds(cublas, args.repeats) / LAYERS * 1e6}
        want = torch.stack([F.linear(x.float(), weight.float()) for x, weight in zip(xs, weights)])
        for blocks in settings:
            def kernel(blocks=blocks):
                for x, weight, out in zip(xs, weights, outs):
                    dense_rows(x, weight, out[:, wide - n :], use_triton=True, blocks=blocks)

            name = "x".join(str(v) for v in blocks)
            try:
                row[f"kernel_{name}_us"] = replay_seconds(kernel, args.repeats) / LAYERS * 1e6
                got = torch.stack([out[:, wide - n :].float() for out in outs])
                row[f"kernel_{name}_error"] = float((got - want).abs().mean() / want.abs().mean())
            except Exception as exc:  # a setting the compiler refuses
                row[f"kernel_{name}_us"] = None
                row[f"kernel_{name}_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        results.append(row)
        print("Q35_KDENSE " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


# The 9B DFlash drafter (z-lab/Qwen3.5-9B-DFlash): six layers of these products, fc over the
# eight tapped layers' residuals, and the target's lm_head as its head.
DRAFT_PROJECTIONS = {"q": (4096, 4096), "kv": (2048, 4096), "o": (4096, 4096), "gate_up": (24576, 4096), "down": (4096, 12288)}
DRAFT_LAYERS = 6
DRAFT_FC = (4096, 8 * 4096)
DRAFT_HEAD = (248320, 4096)


def draft(args) -> None:
    """The DFlash drafter's products as dflash.py calls them (kernels.linear
    with the triton backend), dense bf16 against the copies Q4c's options
    make (dflash.quantize_rows): its six layers' projections and fc in 4 bits,
    its head (the target's lm_head) in 8 and 4 bits, per row count, each
    group's launches replayed as one CUDA graph. Each layer has weights of
    its own, so the bytes come from HBM as in the model. The row count where
    a quantized copy stops beating the dense weight is the drafter's
    speculative_quant_max_rows. Prints "Q35_KDRAFT {json}" per row count."""
    from src.serving.nano_vllm.dflash import quantize_rows
    from src.serving.nano_vllm.kernels import linear
    from src.serving.nano_vllm.kernels.w4a16 import w4a16_workspace

    generator = torch.Generator(device="cuda").manual_seed(0)

    def weight(n, k):
        return (torch.randn(n, k, generator=generator, device="cuda") * k**-0.5).to(torch.bfloat16)

    def nbytes(w):
        return w.numel() * w.element_size() if isinstance(w, torch.Tensor) else w.nbytes()

    layers = [weight(*shape) for _ in range(DRAFT_LAYERS) for shape in DRAFT_PROJECTIONS.values()]
    fc, head = weight(*DRAFT_FC), weight(*DRAFT_HEAD)
    groups = {
        "layers": {"dense": layers, "w4a16": [quantize_rows(w, "w4a16") for w in layers]},
        "fc": {"dense": [fc], "w4a16": [quantize_rows(fc, "w4a16")]},
        "head": {"dense": [head], "w8a16": [quantize_rows(head, "w8a16")], "w4a16": [quantize_rows(head, "w4a16")]},
    }
    w4a16_workspace(torch.device("cuda"), DRAFT_HEAD[0])
    results = []
    for rows in [int(b) for b in args.batches.split(",")]:
        row = {"rows": rows}
        for group, forms in groups.items():
            xs = [
                torch.randn(rows, w.shape[1], generator=generator, device="cuda").to(torch.bfloat16)
                for w in forms["dense"]
            ]
            for form, weights in forms.items():
                def step(weights=weights):
                    for x, w in zip(xs, weights):
                        linear(x, w, backend="triton")

                try:
                    seconds = replay_seconds(step, args.repeats)
                    row[f"{group}_{form}_us"] = seconds * 1e6
                    row[f"{group}_{form}_gbs"] = sum(nbytes(w) for w in weights) / seconds / 1e9
                except Exception as exc:  # a launch the kernel refuses
                    row[f"{group}_{form}_us"] = None
                    row[f"{group}_{form}_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        results.append(row)
        print("Q35_KDRAFT " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def attention(args) -> None:
    from src.serving.nano_vllm.kernels.device import device_profile
    from src.serving.nano_vllm.kernels.paged_attention import paged_prefill_attention, prefill_config
    from src.serving.nano_vllm.qwen35 import ATTENTION_PREFILL_CONFIGS, attention_prefill_matches

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # the CPU: the reference, for a dry run
    dtype = torch.bfloat16
    config = layer_config()
    heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    layers, block_size, scale = 8, 16, head_dim**-0.5
    profile = device_profile(torch.cuda.current_device()) if device.type == "cuda" else "a100"
    settings: dict[str, dict | None] = {}
    for item in args.configs.split(","):
        if item == "kernel":
            settings[item] = None
        elif item == "model":
            if (profile, head_dim) in ATTENTION_PREFILL_CONFIGS:
                settings[item] = dict(ATTENTION_PREFILL_CONFIGS[profile, head_dim])
        else:
            block_m, block_n, warps, *stages = (int(v) for v in item.split(":"))
            settings[item] = {
                "block_m": block_m, "block_n": block_n, "num_warps": warps, "num_stages": stages[0] if stages else 2,
            }
    results = []
    usable = {}
    for name, launch in settings.items():
        row = {"kernel": "attention_prefill", "config": name, "launch": launch or prefill_config(profile)}
        start = time.perf_counter()
        try:
            row["matches"] = attention_prefill_matches(config, dtype, device, launch)
        except Exception as exc:  # a build the compiler or the device refuses
            row["matches"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        row["check_s"] = round(time.perf_counter() - start, 1)  # mostly the compile
        if row["matches"] is True:
            usable[name] = launch
        results.append(row)
        print("Q35_KATTN " + json.dumps(row), flush=True)

    generator = torch.Generator(device=device).manual_seed(0)
    for shape in args.shapes.split(","):
        n, tokens, *cached = (int(v) for v in shape.split(":"))
        cached = cached[0] if cached else 0
        context = tokens + cached
        blocks = -(-context // block_size)
        # Token pairs a layer attends over, 4 flops a pair, head and channel (the two products).
        pairs = n * (tokens * cached + tokens * (tokens + 1) // 2)
        row = {
            "kernel": "attention_prefill", "sequences": n, "tokens": tokens, "cached": cached, "layers": layers,
            "tflop": round(layers * pairs * heads * head_dim * 4 / 1e12, 3), "ms_step": {},
        }
        try:
            rand = lambda *size: torch.randn(*size, generator=generator, device=device, dtype=dtype)  # noqa: E731
            queries = [rand(n * tokens, heads, head_dim) for _ in range(layers)]
            keys = [rand(n * blocks, block_size, kv_heads, head_dim) for _ in range(layers)]
            values = [rand(n * blocks, block_size, kv_heads, head_dim) for _ in range(layers)]
            outs = [torch.empty_like(query) for query in queries]
            tables = torch.randperm(n * blocks, device=device).view(n, blocks).to(torch.int32)
            cu_seqlens = (torch.arange(n + 1, device=device) * tokens).to(torch.int32)
            context_lens = torch.full((n,), context, dtype=torch.int32, device=device)

            def step(launch):
                for query, key, value, out in zip(queries, keys, values, outs):
                    paged_prefill_attention(
                        query, key, value, tables, cu_seqlens, context_lens, [tokens] * n, [context] * n, scale,
                        use_triton=True, config=launch, out=out,
                    )

            for name, launch in usable.items():
                try:
                    row["ms_step"][name] = round(replay_seconds(lambda: step(launch), args.repeats) * 1e3, 3)
                except Exception as exc:  # e.g. more shared memory than a block may take
                    row["ms_step"][name] = f"{type(exc).__name__}: {str(exc)[:120]}"
            timed = {name: ms for name, ms in row["ms_step"].items() if isinstance(ms, float)}
            if timed:
                row["best"] = min(timed, key=timed.get)
                row["best_tflops"] = round(row["tflop"] / timed[row["best"]] * 1e3, 1)
        except Exception as exc:  # out of memory at a large shape: the others still count
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        queries = keys = values = outs = None
        torch.cuda.empty_cache()
        results.append(row)
        print("Q35_KATTN " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


# A speculative step's block attention (kernels/block_attention.py) at Qwen3.5-9B's sizes: (query heads, kv
# heads, head_dim) and the (causal, window) of each layer. The target's 8 verify layers are causal; the DFlash
# drafter's 6 layers are 5 sliding ones (causal within 4,096 tokens) and 1 over the whole context both ways.
BLOCK_PARTS = {
    "target": ((16, 4, 256), ((True, 0),) * 8),
    "drafter": ((32, 8, 128), ((True, 4096),) * 5 + ((False, 0),)),
}
BLOCK_PAGE = 16


def block_launches(part: str, n: int, configs: str, orders: str, profile: str) -> dict[str, dict]:
    """Launch settings by name, "config/order": each of ``configs`` ("model": the kernel's tiers for n
    sequences, as the model launches them without speculative_block_launch; "tuned": what it launches with
    it, Qwen3.5's default since Q7h; rows:keys:warps[:shift]: block_r, block_n, num_warps and splits_shift,
    the shift of the model's tier when left out; a "+e" suffix adds block_attention's skip_empty, "-e"
    takes it out) in each of ``orders`` (batch: the grid as the kernel has always run it; rows:
    block_attention's rows_first)."""
    from src.serving.nano_vllm.dflash import drafter_block_config
    from src.serving.nano_vllm.kernels.block_attention import block_config
    from src.serving.nano_vllm.qwen35 import (
        BLOCK_ATTENTION_WIDE_HEAD,
        BLOCK_ATTENTION_WIDE_ROWS,
        DRAFTER_BLOCK_LAUNCH,
        verify_block_launch,
    )

    head_dim = BLOCK_PARTS[part][0][2]
    tier = dict(block_config(n, profile))
    if part == "target" and head_dim > BLOCK_ATTENTION_WIDE_HEAD:  # qwen35.py's _paged_attention
        tier["block_r"] = min(tier.get("block_r", BLOCK_ATTENTION_WIDE_ROWS), BLOCK_ATTENTION_WIDE_ROWS)
    launches = {}
    for item in configs.split(","):
        spec, flag = (item[:-2], item[-2:]) if item[-2:] in ("+e", "-e") else (item, "")
        if spec == "model":
            launch = dict(tier)
        elif spec == "tuned":
            launch = (dict(verify_block_launch(n, profile, False, tuned=True)) if part == "target"
                      else drafter_block_config(n, profile, False, DRAFTER_BLOCK_LAUNCH))
        else:
            rows, keys, warps, *shift = (int(v) for v in spec.split(":"))
            launch = {"block_r": rows, "block_n": keys, "num_warps": warps, "num_stages": tier["num_stages"],
                      "splits_shift": shift[0] if shift else tier.get("splits_shift", 0)}
        if flag == "+e":
            launch["skip_empty"] = True
        elif flag == "-e":
            launch.pop("skip_empty", None)
        for order in orders.split(","):
            launches[f"{item}/{order}"] = dict(launch, rows_first=order == "rows")
    return launches


def block_grid(part: str, n: int, q: int, launch: dict, device) -> dict:
    """The splits, row tiles and programs a launch takes (as _paged_block_attention_triton picks them)."""
    from src.serving.nano_vllm.kernels.paged_attention import decode_num_splits, decode_splits

    (heads, kv_heads, _), _ = BLOCK_PARTS[part]
    rows = q * heads // kv_heads
    # The CPU (a dry run through the reference): the A100's 108 SMs.
    splits = decode_num_splits(n, kv_heads, device) if device.type == "cuda" else decode_splits(n, kv_heads, 108)
    splits = max(1, splits >> launch.get("splits_shift", 0))
    block_r = min(max(16, 1 << (rows - 1).bit_length()), launch.get("block_r", 1 << 30))
    row_tiles = -(-rows // block_r)
    return {"splits": splits, "block_r": block_r, "row_tiles": row_tiles, "programs": n * kv_heads * splits * row_tiles}


def block_shapes(text: str) -> list[tuple[int, int, int, bool]]:
    """n:Q:L[:s],... -> (sequences, block, context, spread): n sequences with a block of Q tokens each and L
    tokens of context counting the block; with s the contexts spread evenly from L/2 to 3L/2."""
    shapes = []
    for item in text.split(","):
        n, q, context, *rest = item.split(":")
        shapes.append((int(n), int(q), int(context), rest == ["s"]))
    return shapes


def block_inputs(part: str, n: int, q: int, context: int, spread: bool, layers: int, generator, device,
                 device_generator=None) -> dict:
    """Queries and a KV cache per layer, each sequence's pages at random ids (a null page pads the table). With
    ``device_generator`` the values are drawn on the GPU (drawing gigabytes on the host left the
    GPU idle, and the first launch timed after it slower)."""
    (heads, kv_heads, head_dim), _ = BLOCK_PARTS[part]
    contexts = [context] * n if not spread or n == 1 else [round(context * (0.5 + i / (n - 1))) for i in range(n)]
    contexts = [max(c, q) for c in contexts]
    need = [-(-c // BLOCK_PAGE) for c in contexts]
    pages = sum(need)
    ids = torch.randperm(pages, generator=generator).tolist()
    table, start = [], 0
    for count in need:
        table.append(ids[start:start + count] + [pages] * (max(need) - count))
        start += count

    def rand(*size):
        if device_generator is not None:
            return torch.randn(*size, generator=device_generator, device=device, dtype=torch.bfloat16)
        return torch.randn(*size, generator=generator).to(torch.bfloat16).to(device)

    return {
        "contexts": contexts,
        "queries": [rand(n * q, heads, head_dim) for _ in range(layers)],
        "keys": [rand(pages + 1, BLOCK_PAGE, kv_heads, head_dim) for _ in range(layers)],
        "values": [rand(pages + 1, BLOCK_PAGE, kv_heads, head_dim) for _ in range(layers)],
        "table": torch.tensor(table, dtype=torch.int32, device=device),
        "context_lens": torch.tensor(contexts, dtype=torch.int32, device=device),
    }


def block_kv_bytes(part: str, contexts: list[int], q: int, masks) -> int:
    """The KV bytes the layers have to read once: each sequence's context, or its window's part of it."""
    (_, kv_heads, head_dim), _ = BLOCK_PARTS[part]
    tokens = sum(min(c, window + q - 1) if window else c for _, window in masks for c in contexts)
    return tokens * kv_heads * head_dim * 2 * 2  # K and V, bf16


def cpu_seconds(step, repeats: int) -> float:
    """Seconds of one eager call of ``step`` on the CPU (block's dry run)."""
    start = time.perf_counter()
    for _ in range(repeats):
        step()
    return (time.perf_counter() - start) / repeats


def block(args) -> None:
    """Each --parts part's block attention layers of one step (target: 8, drafter: 6) as a CUDA graph, for each
    --shapes shape and launch (block_launches), each layer with queries and a cache of its own. Every launch is
    timed --passes times (default 3): the launches in order, in reverse, then rotated by half, and the smallest
    time counts (ms_passes keeps each pass's). In two passes the last launch of the list is timed last and
    then first, its readings next to each other in time, and a slow stretch of the GPU can take both;
    the rotated pass times it in the middle. Compare two launches within a pass. Checks each launch's
    first layer against the first launch's and that one against the reference, and (same_bits) against the
    first launch that differs from it only in rows_first and skip_empty."""
    from src.serving.nano_vllm.kernels.block_attention import paged_block_attention, paged_block_attention_reference
    from src.serving.nano_vllm.kernels.device import device_profile

    device = torch.device(args.device)  # the CPU: a dry run through the reference
    cuda = device.type == "cuda"
    profile = device_profile(torch.cuda.current_device()) if cuda else "a100"
    timer = replay_seconds if cuda else cpu_seconds
    generator = torch.Generator().manual_seed(0)
    device_generator = torch.Generator(device=device).manual_seed(0) if cuda else None
    results = []
    for part in args.parts.split(","):
        (_, _, head_dim), masks = BLOCK_PARTS[part]
        scale = head_dim**-0.5
        for n, q, context, spread in block_shapes(args.shapes if part == "target" else args.drafter_shapes):
            launches = block_launches(part, n, args.configs if part == "target" else args.drafter_configs,
                                      args.orders, profile)
            row = {"part": part, "sequences": n, "block": q, "context": context, "spread": spread,
                   "layers": len(masks), "ms_step": {}, "ms_passes": {}, "grid": {}, "max_diff": {},
                   "same_bits": {}}
            groups = {}  # the launch without rows_first and skip_empty -> the first output of such a launch
            try:
                data = block_inputs(part, n, q, context, spread, len(masks), generator, device, device_generator)
                row["kv_mb"] = round(block_kv_bytes(part, data["contexts"], q, masks) / 1e6, 1)
                outs = [torch.empty_like(query) for query in data["queries"]]

                def step(launch, data=data, outs=outs, q=q, scale=scale, masks=masks):
                    for (causal, window), query, key, value, out in zip(
                        masks, data["queries"], data["keys"], data["values"], outs
                    ):
                        paged_block_attention(
                            query, key, value, data["table"], data["context_lens"], None, q, scale, causal,
                            use_triton=True, config=launch, out=out, window=window,
                        )

                names = list(launches)
                for name in names:
                    row["grid"][name] = block_grid(part, n, q, launches[name], device)
                    row["ms_passes"][name] = []
                half = len(names) // 2
                sweeps = [names, names[::-1], names[half:] + names[:half]][:max(1, args.passes)] if cuda else [names]
                for sweep in sweeps:
                    for name in sweep:
                        if isinstance(row["ms_step"].get(name), str):
                            continue  # failed in the first sweep
                        try:
                            ms = round(timer(lambda: step(launches[name]), args.repeats) * 1e3, 4)
                            row["ms_passes"][name].append(ms)
                            row["ms_step"][name] = min(row["ms_passes"][name])
                        except Exception as exc:  # e.g. more shared memory than a block may take
                            row["ms_step"][name] = f"{type(exc).__name__}: {str(exc)[:160]}"
                first = None
                for name, launch in launches.items():
                    if isinstance(row["ms_step"].get(name), str):
                        continue
                    try:
                        step(launch)
                        if cuda:
                            torch.cuda.synchronize()
                        if first is None:
                            first = outs[0].float().clone()
                            causal, window = masks[0]
                            ref = paged_block_attention_reference(
                                data["queries"][0], data["keys"][0], data["values"][0], data["table"],
                                data["context_lens"], None, q, scale, causal, window=window,
                            )
                            row["ref_err"] = float((first - ref.float()).abs().max())
                            ref = None
                        row["max_diff"][name] = float((outs[0].float() - first).abs().max())
                        key = tuple(sorted((k, v) for k, v in launch.items() if k not in ("rows_first", "skip_empty")))
                        if key in groups:
                            row["same_bits"][name] = bool(torch.equal(outs[0], groups[key]))
                        else:
                            groups[key] = outs[0].clone()
                    except Exception as exc:  # e.g. more shared memory than a block may take
                        row["ms_step"][name] = f"{type(exc).__name__}: {str(exc)[:160]}"
                timed = {name: ms for name, ms in row["ms_step"].items() if isinstance(ms, float)}
                if timed:
                    row["best"] = min(timed, key=timed.get)
                    row["gbps"] = {name: round(row["kv_mb"] / ms, 1) for name, ms in timed.items()}
            except Exception as exc:  # out of memory at a large shape: the others still count
                row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            data = outs = first = groups = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            results.append(row)
            print("Q35_KBLOCK " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def block_profile(args) -> None:
    """One layer's block attention for each --parts part, --shapes shape and launch (block_launches), each call
    once inside the CUDA profiler range (run under ncu --profile-from-start off): the target's verify layer,
    the drafter's sliding and full layers. Writes the launches in order (--out) for block_ncu.py, with the KV
    bytes each call has to read once."""
    from src.serving.nano_vllm.kernels.block_attention import paged_block_attention
    from src.serving.nano_vllm.kernels.device import device_profile

    device = torch.device(args.device)  # the CPU: a dry run through the reference
    cuda = device.type == "cuda"
    profile = device_profile(torch.cuda.current_device()) if cuda else "a100"
    generator = torch.Generator().manual_seed(0)
    calls = []
    for part in args.parts.split(","):
        (_, _, head_dim), masks = BLOCK_PARTS[part]
        kinds = {"verify": masks[0]} if part == "target" else {"sliding": masks[0], "full": masks[-1]}
        scale = head_dim**-0.5
        for n, q, context, spread in block_shapes(args.shapes if part == "target" else args.drafter_shapes):
            data = block_inputs(part, n, q, context, spread, 1, generator, device)
            out = torch.empty_like(data["queries"][0])
            launches = block_launches(part, n, args.configs if part == "target" else args.drafter_configs,
                                      args.orders, profile)
            for kind, (causal, window) in kinds.items():
                for name, launch in launches.items():
                    # Everything bound now: the calls run after the loops, inside the profiler range.
                    def call(data=data, out=out, launch=launch, causal=causal, window=window, q=q, scale=scale):
                        paged_block_attention(
                            data["queries"][0], data["keys"][0], data["values"][0], data["table"],
                            data["context_lens"], None, q, scale, causal, use_triton=True, config=launch, out=out,
                            window=window,
                        )

                    call()  # compiled
                    grid = block_grid(part, n, q, launch, device)
                    calls.append((call, {
                        "part": part, "layer": kind, "shape": f"{n}x{q}@{context}" + ("s" if spread else ""),
                        "config": name, **grid,
                        "kernels": ["_paged_block_split_kernel"] + (["_paged_block_reduce_kernel"] if grid["splits"] > 1 else []),
                        "kv_bytes": block_kv_bytes(part, data["contexts"], q, ((causal, window),)),
                    }))
    plan = []
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
    for call, entry in calls:
        call()
        if cuda:
            torch.cuda.synchronize()
        plan.append(entry)
    if cuda:
        torch.cuda.cudart().cudaProfilerStop()
    print("Q35_KBLOCKPROF " + json.dumps([{k: e[k] for k in ("part", "layer", "shape", "config")} for e in plan]),
          flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(plan, indent=2))


# The 8-bit KV cache (kernels/kv_pairs.py) against the bf16 one: kv8's parts and their shapes.
KV8_PARTS = ("decode", "verify", "prefill", "write")


def kv8_tiles(text: str, keys: tuple[str, ...], base: dict) -> dict[str, dict | None]:
    """Launch settings by name: "model" (None: the launch tables' own) or the values of ``keys`` joined by
    colons, over ``base``."""
    tiles: dict[str, dict | None] = {}
    for item in text.split(","):
        tiles[item] = None if item == "model" else {**base, **dict(zip(keys, (int(v) for v in item.split(":")), strict=True))}
    return tiles


def kv8_copies(caches: list[torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Each bf16 cache as (bytes, scales): the fp8 codec's, which the int8 kernels and fp8.py's read too (any
    byte is a code of theirs, and a kernel's time does not depend on the values)."""
    from src.serving.nano_vllm.kernels.kv_pairs import kv_pairs_quantize_reference

    copies = []
    for cache in caches:
        parts = [kv_pairs_quantize_reference(part) for part in cache.split(2048)]
        copies.append((torch.cat([codes for codes, _ in parts]), torch.cat([scales for _, scales in parts])))
    return copies


def kv8_attention(part: str, shape: str, args, device, generator, device_generator):
    """(row, {variant: (its step, its first layer's output, its reference or None)}) of an attention part's shape."""
    from src.serving.nano_vllm.kernels import kv_pairs as KP
    from src.serving.nano_vllm.kernels.block_attention import paged_block_attention
    from src.serving.nano_vllm.kernels.device import device_profile
    from src.serving.nano_vllm.kernels.paged_attention import paged_decode_attention, paged_prefill_attention
    from src.serving.nano_vllm.qwen35 import ATTENTION_PREFILL_CONFIGS, verify_block_launch

    (_, _, head_dim), _ = BLOCK_PARTS["target"]
    layers, scale = args.layers, head_dim**-0.5
    profile = device_profile(torch.cuda.current_device()) if device.type == "cuda" else "a100"
    n, *rest = shape.split(":")
    n, spread = int(n), rest[-1] == "s"
    sizes = [int(v) for v in rest if v != "s"]
    if part == "decode":
        q, context = 1, sizes[0]
    elif part == "verify":
        q, context = sizes
    else:
        q, context = sizes[0], sum(sizes)
    data = block_inputs("target", n, q, context, spread, layers, generator, device, device_generator)
    keys8, values8 = kv8_copies(data["keys"]), kv8_copies(data["values"])
    outs = [torch.empty_like(query) for query in data["queries"]]
    table, lens, contexts = data["table"], data["context_lens"], data["contexts"]
    cu_seqlens = (torch.arange(n + 1, device=device) * q).to(torch.int32)
    tokens = sum(contexts)
    row = {
        "part": part, "shape": shape, "sequences": n, "queries": q, "context": context, "layers": layers,
        "kv_mb": {"bf16": round(tokens * layers * 4096 / 1e6, 1), "8-bit": round(tokens * layers * 2080 / 1e6, 1)},
    }

    def run(layer, variant, launch, use_triton=True, out=None):
        query = data["queries"][layer]
        if variant in ("bf16", "fp8.py"):
            kv, scales = (data["keys"][layer], data["values"][layer]), {}
            if variant == "fp8.py":
                kv = (keys8[layer][0], values8[layer][0])
                scales = dict(key_scales=keys8[layer][1], value_scales=values8[layer][1])
            if part == "decode":
                return paged_decode_attention(query, *kv, table, lens, scale, use_triton=True, out=out, **scales)
            if part == "verify":
                launch = verify_block_launch(n, profile, False, tuned=True)
                return paged_block_attention(
                    query, *kv, table, lens, None, q, scale, True, use_triton=True, config=launch, out=out, **scales
                )
            return paged_prefill_attention(
                query, *kv, table, cu_seqlens, lens, [q] * n, contexts, scale, use_triton=True,
                config=ATTENTION_PREFILL_CONFIGS.get((profile, head_dim)), out=out, **scales,
            )
        kv = (keys8[layer][0], values8[layer][0], keys8[layer][1], values8[layer][1])
        how = dict(codec=variant, use_triton=use_triton, config=launch, out=out)
        if part == "decode":
            return KP.paged_decode_attention_pairs(query, *kv, table, lens, scale, **how)
        if part == "verify":
            return KP.paged_block_attention_pairs(query, *kv, table, lens, q, scale, **how)
        return KP.paged_prefill_attention_pairs(
            query, *kv, table, cu_seqlens, lens, [q] * n, contexts, scale, **how
        )

    tiles = {
        "decode": kv8_tiles(args.decode_tiles, ("block_n", "num_warps", "num_stages"), {}),
        "verify": kv8_tiles(args.verify_tiles, ("block_r", "block_n", "num_warps", "num_stages"), KP._VERIFY_GRID),
        "prefill": kv8_tiles(args.prefill_tiles, ("block_m", "block_n", "num_warps", "num_stages"), {}),
    }[part]
    plan = [("bf16", "bf16", None)] + ([("fp8.py", "fp8.py", None)] if args.fp8py else [])
    plan += [(f"{codec}/{name}", codec, launch) for codec in args.codecs.split(",") for name, launch in tiles.items()]
    references: dict[str, torch.Tensor] = {}

    def variant(codec, launch):
        def step():
            for layer, out in enumerate(outs):
                run(layer, codec, launch, out=out)

        def reference():
            if codec not in references:
                references[codec] = run(0, codec, None, use_triton=False).float()
            return references[codec]

        checked = codec not in ("bf16", "fp8.py") and tokens <= args.check_tokens
        return step, outs[0], reference if checked else None

    return row, {name: variant(codec, launch) for name, codec, launch in plan}


def kv8_write(shape: str, args, device, generator):
    """kv8's cache write: the layers' qk_norm_rope (bf16) or qk_norm_rope_pairs of one step."""
    from src.serving.nano_vllm.kernels import rope_cos_sin
    from src.serving.nano_vllm.kernels.gated_attention import qk_norm_rope
    from src.serving.nano_vllm.kernels.kv_pairs import qk_norm_rope_pairs

    (heads, kv_heads, head_dim), _ = BLOCK_PARTS["target"]
    tokens, rotary, dtype = int(shape), 64, torch.bfloat16
    pages = -(-tokens // BLOCK_PAGE) + 64
    projections = [
        (torch.randn(tokens, (2 * heads + 2 * kv_heads) * head_dim, generator=generator) * 2).to(dtype).to(device)
        for _ in range(args.layers)
    ]
    norms = (1 + 0.3 * torch.randn(2, head_dim, generator=generator)).to(device)
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, rotary, 2, dtype=torch.float32, device=device) / rotary))
    cos, sin = rope_cos_sin(inv_freq, 8192, dtype)
    positions = torch.randint(0, 8192, (tokens,), generator=generator).to(device)
    slots = torch.randperm(pages * BLOCK_PAGE, generator=generator)[:tokens].to(device)
    shape_kv = (pages, BLOCK_PAGE, kv_heads, head_dim)
    full = [[torch.zeros(shape_kv, dtype=dtype, device=device) for _ in range(2)] for _ in range(args.layers)]
    small = [
        [torch.zeros(shape_kv, dtype=torch.uint8, device=device) for _ in range(2)]
        + [torch.zeros(shape_kv[:3], device=device) for _ in range(2)]
        for _ in range(args.layers)
    ]
    row = {"part": "write", "shape": shape, "tokens": tokens, "layers": args.layers}

    def variant(codec):
        def step():
            for proj, kv16, kv8 in zip(projections, full, small):
                if codec == "bf16":
                    qk_norm_rope(proj, norms, cos, sin, positions, slots, *kv16, heads, 1e-6, use_triton=True)
                else:
                    qk_norm_rope_pairs(proj, norms, cos, sin, positions, slots, *kv8, heads, 1e-6, codec, use_triton=True)

        return step, None, None

    return row, {codec: variant(codec) for codec in ("bf16", *args.codecs.split(","))}


def kv8(args) -> None:
    device = torch.device(args.device)  # the CPU: a dry run through the references
    cuda = device.type == "cuda"
    timer = replay_seconds if cuda else cpu_seconds
    generator = torch.Generator().manual_seed(0)
    device_generator = torch.Generator(device=device).manual_seed(0) if cuda else None
    results = []
    for part in args.parts.split(","):
        for shape in getattr(args, f"{part}_shapes").split(","):
            row = {"part": part, "shape": shape}
            variants = {}
            try:
                if part == "write":
                    row, variants = kv8_write(shape, args, device, generator)
                else:
                    row, variants = kv8_attention(part, shape, args, device, generator, device_generator)
                row.update(ms_step={}, ms_passes={name: [] for name in variants}, err={})
                names = list(variants)
                half = len(names) // 2
                sweeps = [names, names[::-1], names[half:] + names[:half]][:max(1, args.passes)] if cuda else [names]
                for sweep in sweeps:
                    for name in sweep:
                        if isinstance(row["ms_step"].get(name), str):
                            continue  # failed in an earlier sweep
                        try:
                            row["ms_passes"][name].append(round(timer(variants[name][0], args.repeats) * 1e3, 4))
                            row["ms_step"][name] = min(row["ms_passes"][name])
                        except Exception as exc:  # e.g. more shared memory than a block may take
                            row["ms_step"][name] = f"{type(exc).__name__}: {str(exc)[:160]}"
                for name, (step, out, reference) in variants.items():
                    if reference is None or isinstance(row["ms_step"].get(name), str):
                        continue
                    step()
                    want = reference()
                    row["err"][name] = float((out.float() - want).abs().mean() / want.abs().mean())
                timed = {name: ms for name, ms in row["ms_step"].items() if isinstance(ms, float)}
                if "bf16" in timed:
                    row["ratio"] = {name: round(ms / timed["bf16"], 3) for name, ms in timed.items()}
                row["best"] = {
                    codec: min((name for name in timed if name.split("/")[0] == codec), key=timed.get, default=None)
                    for codec in args.codecs.split(",")
                }
            except Exception as exc:  # out of memory at a large shape: the others still count
                row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            variants = step = out = reference = want = None
            if cuda:
                torch.cuda.empty_cache()
            results.append(row)
            print("Q35_KKV8 " + json.dumps(row), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("w4")
    p.add_argument("--batches", default="1,16,64,128,256,512")
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--large-from", type=int, default=0,
                   help="rows from which csrc/w4a16_g32_large.cu's kernel is timed too (0: never)")
    p.add_argument("--out")
    p.set_defaults(run=w4)
    p = sub.add_parser("w4step")
    p.add_argument("--rows", default="1024,2048,4096")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out")
    p.set_defaults(run=w4step)
    p = sub.add_parser("gemm_profile")
    p.add_argument("--shapes", default="gate_up,down", help=f"of {', '.join(W4_SHAPES)}, comma-separated")
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--out")
    p.set_defaults(run=gemm_profile)
    p = sub.add_parser("mma")
    p.add_argument("--blocks", default="1,2,3,4,5,6,8,12,16", help="blocks of 4 warps an SM is given, comma-separated")
    p.add_argument("--mmas", type=int, default=4_000_000, help="mmas a thread of a one-block-per-SM launch runs")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out")
    p.set_defaults(run=mma)
    p = sub.add_parser("dense")
    p.add_argument("--batches", default="1,16,64,128,256")
    p.add_argument("--blocks", default="1x4096,2x2048,4x1024,8x1024,16x512", help="outputs x inputs a program [x warps], comma-separated")
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--out")
    p.set_defaults(run=dense)
    p = sub.add_parser("draft")
    p.add_argument("--batches", default="1,2,4,8,15,16,30,32,48,64,96,128,192,256,512")
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--out")
    p.set_defaults(run=draft)
    p = sub.add_parser("verify")
    p.add_argument("--shapes", default="1:2,1:6,1:16,2:16,4:16,8:16,16:4,16:16,32:4,64:3,64:6")
    p.add_argument(
        "--builds", default="0:4,32:4,c16:4,c32:4,c32:8,c64:4,c64:8,c128:8,c32:4:tf32,c32:8:tf32x3",
        help="[c|p]split:warps[:dot], comma-separated (split 0: whole heads; c: the chunk kernels, dot their tl.dot "
        "precision; p: the prep kernels)",
    )
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--out")
    p.set_defaults(run=verify)
    p = sub.add_parser("verify_profile")
    p.add_argument("--shapes", default="16:4,16:6,64:2,64:6", help="n:Q, comma-separated: n sequences, blocks of Q tokens")
    p.add_argument("--out")
    p.set_defaults(run=verify_profile)
    p = sub.add_parser("gdn")
    p.add_argument("--batches", default="1,16,64")
    p.add_argument("--warps", default="1,2,4")
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--out")
    p.set_defaults(run=gdn)
    p = sub.add_parser("check")
    p.add_argument("--dims", default="16,32,64,128")
    p.add_argument("--warps", default="1,2,4,8")
    p.add_argument("--dtypes", default="float32")
    p.add_argument("--out")
    p.set_defaults(run=check)
    p = sub.add_parser("prefill")
    p.add_argument("--builds", default="8:1,16:1,32:1,32:2,64:1,64:2,64:4,128:1,128:2,128:4")
    p.add_argument(
        "--rules", default=",".join(":".join(str(v) for v in build) for build in GDN_RULE_BUILDS),
        help="builds of the delta rule's CUDA kernel, rows:warps:movers:tokens, comma-separated; none: skip it",
    )
    p.add_argument(
        "--chunk-builds", default=GDN_FLA,
        help="builds of the chunked rule, comma-separated: fla (kernels/fla_gdn.py), or a kernels/gdn_chunk.py "
        "build as columns:prep warps:scan warps:precision:scan stages (theirs: "
        + ",".join(":".join(str(v) for v in build) for build in GDN_CHUNK_BUILDS) + "); none: skip it",
    )
    p.add_argument(
        "--no-fla", dest="fla", action="store_false",
        help="skip vLLM's chunk_gated_delta_rule (FLA) on the same inputs",
    )
    p.add_argument("--shapes", default="1:1024,2:1024,8:1024,64:128")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--out")
    p.set_defaults(run=prefill)
    p = sub.add_parser("chunks")
    p.add_argument("--shapes", default="1:1024,2:1024,8:1024,64:128")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--out")
    p.set_defaults(run=chunks)
    p = sub.add_parser("attention")
    p.add_argument(
        "--configs",
        default="kernel,model,16:32:4,32:16:8,32:32:4,32:32:8,32:64:8,64:16:8,64:32:8,64:32:16,64:64:8,64:64:16,128:32:8,128:32:16",
        help="rows:keys:warps[:stages] a program, comma-separated; kernel and model: the settings in the code",
    )
    p.add_argument("--shapes", default="1:1024,8:1024,1:4352,4:4352,1:2048:2048,1:272:4096,8:272:4096")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--out")
    p.set_defaults(run=attention)
    for name, run, shapes, drafter_shapes, configs, drafter_configs in (
        # The steps of Q7c's long reasoning at c16 by their mean context: 16 rows verifying 16
        # at 7,122 tokens and 6 or fewer at 2,860, 8 rows at 10,624, 4 at 12,864, 1 at 14,136; 64 tokens: the
        # empty context of the startup table; then even contexts, and c64-sized steps.
        ("block", block,
         "16:16:7168:s,16:6:2880:s,8:16:10624:s,4:16:12864:s,1:16:14136,16:16:64,16:16:8192,16:6:8192,"
         "16:16:4096,32:16:4096,64:6:2048",
         "16:16:7168:s,16:6:2880:s,8:16:10624:s,1:16:14136,16:16:64,16:16:8192,64:6:2048",
         "model,16:64:4:1,16:32:8,32:32:8,64:32:8", "model,64:64:8,32:64:8,64:64:4"),
        ("block_profile", block_profile, "16:16:8192,16:16:7168:s,16:6:2880:s,1:16:14136", "16:16:7168:s",
         "model,16:32:8,32:32:8,64:32:8", "model,64:64:8,32:64:8"),
    ):
        p = sub.add_parser(name)
        p.add_argument("--parts", default="target,drafter", help="target (8 verify layers), drafter (6 layers)")
        p.add_argument("--shapes", default=shapes, help="the target's n:Q:L[:s], comma-separated")
        p.add_argument("--drafter-shapes", default=drafter_shapes, help="the drafter's n:Q:L[:s], comma-separated")
        p.add_argument("--configs", default=configs,
                       help="the target's launches: model, or rows:keys:warps[:splits shift], comma-separated")
        p.add_argument("--drafter-configs", default=drafter_configs, help="the drafter's launches, as --configs")
        p.add_argument("--orders", default="batch,rows", help="grid orders: batch (as always), rows (rows_first)")
        p.add_argument("--device", default="cuda", help="cpu: a dry run through the reference")
        p.add_argument("--repeats", type=int, default=20)
        p.add_argument("--passes", type=int, default=3,
                       help="block: timings of every launch, 1 to 3 (in order, in reverse, rotated by half)")
        p.add_argument("--out")
        p.set_defaults(run=run)
    p = sub.add_parser("kv8")
    p.add_argument("--parts", default=",".join(KV8_PARTS))
    # 64 sequences at 4,096 tokens is the gate's decode shape; the verify shapes are block's.
    p.add_argument("--decode-shapes", default="1:1024,1:8192,4:4096,16:1024,16:4096,16:16384,64:1024,64:4096,64:8192")
    p.add_argument("--verify-shapes", default="16:16:7168:s,16:6:2880:s,4:16:12864:s,1:16:14136,16:16:512,64:16:2048,64:6:2048")
    p.add_argument("--prefill-shapes", default="1:1024,8:1024,1:2048:2048,16:272:1024,1:272:4096")
    p.add_argument("--write-shapes", default="1,16,64,256,2048")
    p.add_argument("--codecs", default="fp8,int8")
    p.add_argument("--decode-tiles", default="model,32:4:2,64:4:2,64:4:3,64:8:1,128:4:3,128:8:2",
                   help="block_n:warps:stages, comma-separated; model: the launch table's")
    p.add_argument("--verify-tiles", default="model,16:32:4:2,32:32:4:2,32:64:4:2,64:32:8:2",
                   help="block_r:block_n:warps:stages")
    p.add_argument("--prefill-tiles", default="model,64:32:4:2,64:32:8:2,64:64:8:2,128:32:8:2",
                   help="block_m:block_n:warps:stages")
    p.add_argument("--fp8py", action="store_true", help="time kernels/fp8.py's cache and kernels too")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--check-tokens", type=int, default=150_000,
                   help="the largest shape (tokens of context in all) whose outputs are checked against the references")
    p.add_argument("--device", default="cuda", help="cpu: a dry run through the references")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--passes", type=int, default=3, help="timings of every variant, 1 to 3 (as block's)")
    p.add_argument("--out")
    p.set_defaults(run=kv8)
    args = parser.parse_args()
    with torch.inference_mode():
        args.run(args)


if __name__ == "__main__":
    main()
