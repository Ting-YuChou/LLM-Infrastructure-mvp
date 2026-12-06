"""The attention kernels at Qwen3.5-9B's heads past 8,192 tokens, under TRITON_INTERPRET=1 on the CPU (Q7).

macOS has no Triton wheel, so this runs in a linux container (the image of
benchmarks/phase1/interp plus pyyaml, safetensors and pytest):

  docker build -t nano-triton-interp benchmarks/phase1/interp
  docker build -t nano-q35-interp benchmarks/qwen35/interp
  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_long_attention.py

INTERP_ONLY=<text> (docker run -e) runs only the cases whose name holds it, e.g. "window".

The decode kernel (one query a sequence, the split count the A100 takes for
the batch: 32, 8 or 2), the target's verify blocks (causal, at most 16 query
rows a program for 256-wide heads, as qwen35.py launches them) and the DFlash
drafter's blocks (bidirectional, 32 heads on 8 of 128; since Q7c also causal
within a sliding window, as the drafter's sliding layers run) over contexts
of up to 32,769 tokens, against the references; tests/gpu/test_nano_vllm_qwen35_long_gpu.py
runs the same on a GPU in bf16. The interpreter's bf16 tl.dot is wrong
(benchmarks/phase1/interp/dot_check.py), so the cases are fp32 and fp16. The
container has about 5 GB, so the caches stay under 2 GB. It catches indexing,
masking and split-merging bugs at long contexts; it says nothing about speed.
"""

import importlib.util
import math
import os
import sys
import time
import traceback

import torch

ROOT = "/repo/src/serving/nano_vllm/kernels"
spec = importlib.util.spec_from_file_location("kernels", f"{ROOT}/__init__.py", submodule_search_locations=[ROOT])
K = importlib.util.module_from_spec(spec)
sys.modules["kernels"] = K
spec.loader.exec_module(K)
PA, BA = sys.modules["kernels.paged_attention"], sys.modules["kernels.block_attention"]
assert PA.TRITON_AVAILABLE, "triton not importable"

A100_SMS = 108
QWEN_9B = (16, 4, 256)
DRAFTER = (32, 8, 128)
WIDE_ROWS = 16  # qwen35.BLOCK_ATTENTION_WIDE_ROWS: query rows a program for heads wider than 128
PAGE = 16
results = []


def case(ctxs, heads, rows, dtype, cache_blocks=0, seed=0):
    """A cache with each sequence's blocks at random ids (padding: the null block) and the queries."""
    torch.manual_seed(seed)
    qh, kvh, d = heads
    need = [-(-c // PAGE) for c in ctxs]
    blocks = max(cache_blocks, sum(need) + 2)
    shape = (blocks + 1, PAGE, kvh, d)
    k, v = torch.randn(shape).to(dtype), torch.randn(shape).to(dtype)
    ids = torch.randperm(blocks)[: sum(need)].tolist()
    table, start = [], 0
    for count in need:
        table.append(ids[start : start + count] + [blocks] * (max(need) - count))
        start += count
    q = torch.randn(len(ctxs) * rows, qh, d).to(dtype)
    return q, k, v, torch.tensor(table, dtype=torch.int32), torch.tensor(ctxs, dtype=torch.int32)


def check(name, out, ref, dtype, seconds):
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    err = (out.float() - ref.float()).abs()
    ok = bool((err <= tol + tol * ref.float().abs()).all())
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: max err {float(err.max()):.3g} ({seconds:.0f} s)", flush=True)


def decode(batch, ctx, dtype, cache_blocks=0):
    ctxs = [max(1, ctx - (i * 37) % 300) for i in range(batch)]
    q, k, v, t, lens = case(ctxs, QWEN_9B, 1, dtype, cache_blocks)
    splits = PA.decode_splits(batch, QWEN_9B[1], A100_SMS)
    scale = 1 / math.sqrt(QWEN_9B[2])
    start = time.perf_counter()
    out = PA._paged_decode_attention_triton(q, k, v, t, lens, scale, splits, PA.decode_config(batch))
    seconds = time.perf_counter() - start
    ref = PA.paged_decode_attention_reference(q, k, v, t, lens, scale)
    blocks = f", ids up to {int(t.max())}" if cache_blocks else ""
    check(f"decode b={batch} ctx~{ctx} S={splits} {dtype}{blocks}", out, ref, dtype, seconds)


REAL_EMPTY = torch.empty


def nan_empty(*args, **kwargs):
    """torch.empty with every floating tensor NaN: a partial result the split kernel never stored poisons the
    output wherever the reduce kernel reads it."""
    out = REAL_EMPTY(*args, **kwargs)
    if out.is_floating_point():
        out.fill_(float("nan"))
    return out


def block(heads, batch, ctx, q_max, causal, dtype, window=0, rows_first=False, launch=None, skip_empty=False):
    """``launch``: settings over the tier's (block_r, block_n, num_warps, splits_shift); ``rows_first``:
    the grid with the row tiles first; ``skip_empty``: the splits past a context store nothing, with the
    kernels' scratch buffers NaN. Checked against the reference and, bit for bit, the batch-first grid
    without skip_empty."""
    ctxs = [ctx - (i * 53) % 200 for i in range(batch)]
    q, k, v, t, lens = case(ctxs, heads, q_max, dtype, seed=1)
    config = dict(BA.block_config(batch))
    if heads[2] > 128:
        config["block_r"] = min(config.get("block_r", WIDE_ROWS), WIDE_ROWS)
    config.update(launch or {})
    splits = max(1, PA.decode_splits(batch, heads[1], A100_SMS) >> config.get("splits_shift", 0))
    scale = 1 / math.sqrt(heads[2])
    start = time.perf_counter()
    torch.empty = nan_empty if skip_empty else REAL_EMPTY
    try:
        out = BA._paged_block_attention_triton(
            q, k, v, t, lens, None, q_max, scale, causal, splits,
            dict(config, rows_first=rows_first, skip_empty=skip_empty), None, None, None, window,
        )
    finally:
        torch.empty = REAL_EMPTY
    seconds = time.perf_counter() - start
    ref = BA.paged_block_attention_reference(q, k, v, t, lens, None, q_max, scale, causal, window=window)
    kind = ("drafter" if heads == DRAFTER else "verify") + (" causal" if causal else "") + (f" window={window}" if window else "")
    rows = max(16, 1 << (q_max * heads[0] // heads[1] - 1).bit_length())
    rows = min(rows, config.get("block_r", rows))
    name = (f"{kind} heads={heads} b={batch} ctx~{ctx} Q={q_max} S={splits} {dtype}"
            + (f" rows first (block_r {rows}, {config['num_warps']} warps)" if rows_first else "")
            + (" skip empty" if skip_empty else ""))
    check(name, out, ref, dtype, seconds)
    if rows_first or skip_empty:
        base = BA._paged_block_attention_triton(
            q, k, v, t, lens, None, q_max, scale, causal, splits, config, None, None, None, window
        )
        same = torch.equal(out, base)
        results.append((f"{name}: same bits as batch first without skip empty", same))
        print(f"{'OK  ' if same else 'FAIL'} {name}: same bits as batch first without skip empty", flush=True)


CASES = [
    ("decode b1 32k", lambda: decode(1, 32769, torch.float32)),
    ("decode b1 8k fp16", lambda: decode(1, 8193, torch.float16)),
    ("decode b4 16k", lambda: decode(4, 16384, torch.float32)),
    ("decode b16 8k", lambda: decode(16, 8192, torch.float32)),
    ("decode b64 2k", lambda: decode(64, 2048, torch.float32)),  # 2 splits; 4k does not fit in 5 GB
    ("decode b2 16k, 20k-block cache", lambda: decode(2, 16384, torch.float16, cache_blocks=20000)),
    ("verify b1 16k", lambda: block(QWEN_9B, 1, 16400, 16, True, torch.float32)),
    ("verify b4 16k", lambda: block(QWEN_9B, 4, 16384, 16, True, torch.float32)),
    ("verify b1 32k Q7", lambda: block(QWEN_9B, 1, 32768, 7, True, torch.float32)),
    ("drafter b1 16k", lambda: block(DRAFTER, 1, 16400, 16, False, torch.float32)),
    # Q7c: the drafter's sliding layers (causal, a window of 4,096) and windows that cut a split,
    # a page and the block itself, causal or not.
    ("drafter causal window b1 16k", lambda: block(DRAFTER, 1, 16400, 16, True, torch.float32, 4096)),
    ("drafter causal window b2 32k", lambda: block(DRAFTER, 2, 32768, 16, True, torch.float32, 4096)),
    ("drafter causal window b1 3k (window past the start)", lambda: block(DRAFTER, 1, 3000, 16, True, torch.float32, 4096)),
    ("drafter window b2 8k not causal", lambda: block(DRAFTER, 2, 8193, 16, False, torch.float32, 4096)),
    ("drafter causal window 37 b3 2k", lambda: block(DRAFTER, 3, 2048, 16, True, torch.float32, 37)),
    ("drafter window 9 b1 1k not causal", lambda: block(DRAFTER, 1, 1000, 16, False, torch.float32, 9)),
    ("drafter causal window 4096 b16 8k fp16", lambda: block(DRAFTER, 16, 8192, 16, True, torch.float16, 4096)),
    # The grid with the row tiles first (block_attention's "rows_first"): 2 and 4 row tiles, 1 to 16 splits,
    # windows, a block of 64 rows for the drafter and of 32 for the target.
    ("verify rows first b4 4k Q16", lambda: block(QWEN_9B, 4, 4096, 16, True, torch.float32, rows_first=True)),
    ("verify rows first b16 2k Q6", lambda: block(QWEN_9B, 16, 2048, 6, True, torch.float32, rows_first=True)),
    ("verify rows first b1 16k Q7", lambda: block(QWEN_9B, 1, 16400, 7, True, torch.float32, rows_first=True)),
    ("verify rows first b16 1k Q16 one split", lambda: block(
        QWEN_9B, 16, 1024, 16, True, torch.float32, rows_first=True, launch={"splits_shift": 3})),
    ("verify rows first b8 2k Q16 block_r 32 8 warps", lambda: block(
        QWEN_9B, 8, 2048, 16, True, torch.float32, rows_first=True,
        launch={"block_r": 32, "block_n": 32, "num_warps": 8})),
    ("drafter rows first causal window 37 b3 2k", lambda: block(
        DRAFTER, 3, 2048, 16, True, torch.float32, 37, rows_first=True)),
    ("drafter rows first b2 3k not causal", lambda: block(DRAFTER, 2, 3000, 16, False, torch.float32, rows_first=True)),
    ("drafter rows first causal window 4096 b16 6k fp16 block_r 64 8 warps", lambda: block(
        DRAFTER, 16, 6000, 16, True, torch.float16, 4096, rows_first=True,
        launch={"block_r": 64, "num_warps": 8})),
    # The splits past a short context store nothing (block_attention's "skip_empty"), as
    # speculative_block_launch launches them: 1 to 3 of 16 splits used, a split empty for some sequences of a
    # batch only, a window that leaves one split, the batch-first grid, fp16.
    ("verify skip empty b1 300 Q16 3 of 16 splits", lambda: block(
        QWEN_9B, 1, 300, 16, True, torch.float32, rows_first=True, skip_empty=True)),
    ("verify skip empty b4 400 Q16 16 splits", lambda: block(
        QWEN_9B, 4, 400, 16, True, torch.float32, rows_first=True, launch={"splits_shift": 1}, skip_empty=True)),
    ("verify skip empty b16 300 Q6 1 to 3 of 4 splits used", lambda: block(
        QWEN_9B, 16, 300, 6, True, torch.float32, rows_first=True, launch={"splits_shift": 1}, skip_empty=True)),
    ("verify skip empty b4 400 Q16 batch first", lambda: block(
        QWEN_9B, 4, 400, 16, True, torch.float32, launch={"splits_shift": 1}, skip_empty=True)),
    ("verify skip empty b8 700 Q16 fp16", lambda: block(
        QWEN_9B, 8, 700, 16, True, torch.float16, rows_first=True, launch={"splits_shift": 1}, skip_empty=True)),
    ("drafter skip empty causal window 4096 b4 260 block_r 64", lambda: block(
        DRAFTER, 4, 260, 16, True, torch.float32, 4096, rows_first=True, launch={"block_r": 64}, skip_empty=True)),
    ("drafter skip empty window 9 b2 1k not causal", lambda: block(
        DRAFTER, 2, 1000, 16, False, torch.float32, 9, rows_first=True, launch={"block_r": 64}, skip_empty=True)),
    # Q7j: the tuned verify launch's tile, 32 context tokens a tile with 16 rows a program up to 3
    # sequences and 32 from 4: splits of 64 tokens or more, a block of 6 in one row tile, fp16, batch first.
    ("verify tuned tile b1 16k Q16 16 rows", lambda: block(
        QWEN_9B, 1, 16400, 16, True, torch.float32, rows_first=True, launch={"block_n": 32}, skip_empty=True)),
    ("verify tuned tile b4 4k Q16 32 rows", lambda: block(
        QWEN_9B, 4, 4096, 16, True, torch.float32, rows_first=True,
        launch={"block_r": 32, "block_n": 32, "splits_shift": 1}, skip_empty=True)),
    ("verify tuned tile b16 200 Q6 32 rows, 1 to 4 of 4 splits used", lambda: block(
        QWEN_9B, 16, 200, 6, True, torch.float32, rows_first=True,
        launch={"block_r": 32, "block_n": 32, "splits_shift": 1}, skip_empty=True)),
    ("verify tuned tile b3 2k Q6 16 rows fp16", lambda: block(
        QWEN_9B, 3, 2048, 6, True, torch.float16, rows_first=True, launch={"block_n": 32}, skip_empty=True)),
    ("verify tuned tile b4 400 Q16 32 rows batch first", lambda: block(
        QWEN_9B, 4, 400, 16, True, torch.float32,
        launch={"block_r": 32, "block_n": 32, "splits_shift": 1}, skip_empty=True)),
]

ONLY = os.environ.get("INTERP_ONLY", "")  # run only the cases whose name holds this text
for name, run in CASES:
    if ONLY not in name:
        continue
    try:
        run()
    except Exception:
        traceback.print_exc()
        results.append((name, False))
        print(f"FAIL {name}: exception", flush=True)

failed = [name for name, ok in results if not ok]
print(f"{len(results) - len(failed)}/{len(results)} passed" + (f"; failed: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
