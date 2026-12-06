#!/usr/bin/env python3
"""Kernel micro-benchmarks for Phase 1.

Each kernel registers a shape sweep, an input builder, implementations, a
reference and a bytes (memory-bound) or FLOPs (compute-bound) formula; see
Kernel and the registrations at the bottom. For every shape:
  1. each implementation runs once on fresh inputs and is checked against the
     reference (bf16 tolerance unless the kernel sets its own);
  2. it is timed by replaying a CUDA graph of many calls, so CPU launch
     overhead stays out of the number. Inputs under 2x the L2 (40 MB on an
     A100) are rotated through copies adding up to ~512 MiB (8x the L2 where
     that is more: 1 GiB behind an RTX PRO 6000 Blackwell's 128 MiB), as
     phase0/bandwidth.py does, so the kernel reads HBM rather than L2. "Inputs"
     means what a call reads: Kernel.rotate_bytes where that differs from the
     input tensors (W4A16 reads a 4-bit weight built from a bf16 one);
  3. us/call becomes GB/s (or TFLOPs), % of peak (1,555 GB/s and 312 TFLOPs on
     an A100 40GB; on another GPU only with --peak-gbps / --peak-tflops) and
     % of the copy bandwidth measured on this GPU.
Writes <out>/kbench.json and <out>/kbench.md; exits 1 if any check failed or,
on the GPU, any implementation could not run.

  python kbench.py --out results/kbench                 # every kernel
  python kbench.py --kernels rms_norm,linear --out d     # a subset
  python kbench.py --kernels linear --shapes "M=1 " --out d  # shapes whose label matches
  python kbench.py --list                                # name<TAB>ncu --kernel-name regex
  python kbench.py --ncu-mode --kernels rms_norm         # a few plain calls per shape and
                                                         # impl in cudaProfilerStart/Stop
  python kbench.py --device cpu --out d                  # checks only, no timing (no GPU here)
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import re
import statistics
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks" / "phase0"))

from bandwidth import SHAPES as LINEAR_SHAPES  # noqa: E402
from bandwidth import copy_bandwidth  # noqa: E402
# By module: kernels/__init__.py re-exports silu_mul the function over the submodule.
from src.serving.nano_vllm.kernels.rmsnorm import TRITON_AVAILABLE  # noqa: E402
from src.serving.nano_vllm.kernels.linear import linear, load_cuda_extension  # noqa: E402
from src.serving.nano_vllm.kernels.fp8 import fp8_quantize_reference  # noqa: E402
from src.serving.nano_vllm.kernels.block_attention import (  # noqa: E402
    paged_block_attention,
    paged_block_attention_reference,
)
from src.serving.nano_vllm.kernels.paged_attention import (  # noqa: E402
    paged_decode_attention,
    paged_decode_attention_reference,
    paged_prefill_attention,
    paged_prefill_attention_reference,
)
from src.serving.nano_vllm.kernels.rmsnorm import (  # noqa: E402
    fused_add_rms_norm,
    fused_add_rms_norm_reference,
    rms_norm,
    rms_norm_reference,
)
from src.serving.nano_vllm.kernels.rope_cache import (  # noqa: E402
    norm_rope_and_cache_write,
    norm_rope_and_cache_write_reference,
    rope_and_cache_write,
    rope_and_cache_write_reference,
)
from src.serving.nano_vllm.kernels.silu_mul import (  # noqa: E402
    silu_and_mul,
    silu_and_mul_reference,
    silu_mul,
    silu_mul_reference,
)
from src.serving.nano_vllm.kernels.sampler import sampler_extension  # noqa: E402
from src.serving.nano_vllm.sampling import (  # noqa: E402
    Sampler,
    SamplingOptions,
    encode_options,
    keep_mask,
    sample_rows,
)
from src.serving.nano_vllm.kernels.w8a16 import (  # noqa: E402
    dequantize_w8a16,
    quantize_w8a16,
    w8a16_linear,
    w8a16_linear_reference,
)
from src.serving.nano_vllm.kernels.w4a16 import (  # noqa: E402
    AWQ_PACK_ORDER,
    W4A16_CONFIG,
    W4A16_LARGE_TILES,
    W4A16_TILED_MAX_ROWS,
    awq_unpack,
    dequantize_w4a16,
    pack_w4a16,
    w4a16_linear,
    w4a16_linear_reference,
)

BF16 = torch.bfloat16
PEAK_TFLOPS = 312.0  # A100 dense bf16
ROTATE_BYTES = 512 * 1024**2  # working set for small inputs, as in bandwidth.py
MAX_COPIES = 4096  # tiny inputs: 4096 copies already outgrow L2
MIN_CALLS = 100  # calls per captured graph
REPLAYS = 20


class Unavailable(Exception):
    """An implementation cannot run here (no Triton, no GPU)."""


class NotApplicable(Unavailable):
    """An implementation is left out of this shape on purpose (too slow to time,
    outside its row limit); unlike Unavailable it does not fail a GPU run."""


@dataclass
class Kernel:
    """One op to benchmark.

    shapes     the sweep; each shape is a dict of named sizes (a str value is a label).
    inputs     (shape, device) -> dict of the tensors (and scalars) of one call.
    impls      name -> factory(inputs) -> zero-arg callable returning the output
               (a tensor or a tuple). The factory does per-input setup (output
               buffers, repacked weights) outside the timed region and raises
               Unavailable when it cannot run here. The first impl is the baseline.
    reference  inputs -> expected output, compared in fp32.
    bytes      shape -> bytes one call must move (memory-bound kernels), or
    flops      shape -> FLOPs of one call (compute-bound kernels).
    rotate_bytes  shape -> bytes of the inputs one call reads, when that is not the
               size of `inputs` (W4A16: the 4-bit weight, not the bf16 one it is
               quantized from). Sets how many copies the timing rotates through.
    ncu        regex for ncu --kernel-name: the kernels the ncu step profiles.
    check      (outputs, reference outputs) -> {"ok": ...}, for outputs that the
               atol/rtol comparison cannot judge (sampled tokens); default compare.
    """

    name: str
    shapes: list[dict]
    inputs: Callable[[dict, str], dict]
    impls: dict[str, Callable[[dict], Callable[[], object]]]
    reference: Callable[[dict], object]
    bytes: Callable[[dict], float] | None = None
    flops: Callable[[dict], float] | None = None
    rotate_bytes: Callable[[dict], float] | None = None
    ncu: str = "."
    atol: float = 2e-2
    rtol: float = 2e-2
    check: Callable[[tuple, tuple], dict] | None = None


KERNELS: dict[str, Kernel] = {}


def register(kernel: Kernel) -> None:
    if (kernel.bytes is None) == (kernel.flops is None):
        raise ValueError(f"{kernel.name}: give exactly one of bytes and flops")
    KERNELS[kernel.name] = kernel


def op_impl(op: Callable[[dict], object]):
    """Factory for an implementation that is just a call on the inputs."""
    return lambda inputs: lambda: op(inputs)


def triton_impl(op: Callable[[dict], object]):
    """Like op_impl, but Unavailable without Triton or off the GPU, where the
    nano_vllm wrappers would silently fall back to their torch reference."""

    def factory(inputs: dict):
        if not TRITON_AVAILABLE or not any(t.is_cuda for t in tensors(inputs)):
            raise Unavailable("needs Triton and a GPU")
        return lambda: op(inputs)

    return factory


def tensors(inputs: dict) -> list[torch.Tensor]:
    return [v for v in inputs.values() if torch.is_tensor(v)]


def as_tuple(out) -> tuple:
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def label(shape: dict) -> str:
    return " ".join(v if isinstance(v, str) else f"{k}={v}" for k, v in shape.items())


def make_inputs(kernel: Kernel, shape: dict, device: str, seed: int | None = None) -> dict:
    if seed is not None:  # the reference and every impl's check see the same values
        torch.manual_seed(seed)
    return kernel.inputs(shape, device)


def compare(outs: tuple, expected: tuple, atol: float, rtol: float) -> dict:
    if len(outs) != len(expected):
        return {"ok": False, "error": f"{len(outs)} outputs, reference has {len(expected)}"}
    ok, worst = True, 0.0
    for out, exp in zip(outs, expected):
        if tuple(out.shape) != tuple(exp.shape):
            return {"ok": False, "error": f"shape {tuple(out.shape)}, reference {tuple(exp.shape)}"}
        out, exp = out.float(), exp.float().to(out.device)
        err = (out - exp).abs()
        ok &= bool((err <= atol + rtol * exp.abs()).all())  # NaN fails
        worst = max(worst, float(err.max()) if err.numel() else 0.0)
    return {"ok": ok, "max_abs_err": worst if math.isfinite(worst) else str(worst)}


def time_us(fns: list[Callable[[], object]]) -> tuple[float, str, int]:
    """us per call: replay a CUDA graph of `calls` calls cycling through fns.
    Falls back to a plain launch loop when an impl cannot be captured."""
    calls = len(fns) * math.ceil(MIN_CALLS / len(fns))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm up (Triton JIT, cuBLAS workspace) off the capture stream
        for fn in fns:
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    def loop():
        for c in range(calls):
            fns[c % len(fns)]()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            loop()
        run, mode = graph.replay, "graph"
    except Exception as e:  # e.g. a host sync in the impl
        torch.cuda.synchronize()
        run, mode = loop, f"eager ({type(e).__name__}: {str(e).splitlines()[0][:80]})"
    run()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(REPLAYS):
        start.record()
        run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / calls)
    del graph
    return statistics.median(times), mode, calls


def copies_for(input_bytes: int, l2_bytes: int) -> int:
    if input_bytes >= 2 * l2_bytes:
        return 1
    rotate = max(ROTATE_BYTES, 8 * l2_bytes)  # ROTATE_BYTES on an A100 (40 MiB of L2)
    return min(MAX_COPIES, math.ceil(rotate / max(input_bytes, 1)))


def timing_copies(kernel: Kernel, shape: dict, input_bytes: int, l2_bytes: int) -> int:
    """Copies to rotate through so every call reads HBM: by the bytes a call
    reads (rotate_bytes) where the inputs hold more than that."""
    read = kernel.rotate_bytes(shape) if kernel.rotate_bytes else input_bytes
    return copies_for(int(read), l2_bytes)


def bench_kernel(kernel: Kernel, device: str, env: dict) -> list[dict]:
    rows = []
    baseline = next(iter(kernel.impls))
    for shape in kernel.shapes:
        try:
            expected = as_tuple(kernel.reference(make_inputs(kernel, shape, device, seed=0)))
        except Exception as e:
            traceback.print_exc()
            expected = e
        base_us = None
        for impl, factory in kernel.impls.items():
            row = {"kernel": kernel.name, "impl": impl, "shape": shape, "label": label(shape)}
            inputs = fns = None
            try:
                if isinstance(expected, Exception):
                    raise RuntimeError(f"reference failed: {expected}")
                inputs = make_inputs(kernel, shape, device, seed=0)
                outs = as_tuple(factory(inputs)())
                if kernel.check is not None:
                    row.update(kernel.check(outs, expected))
                else:
                    row.update(compare(outs, expected, kernel.atol, kernel.rtol))
                outs = None
                input_bytes = sum(t.nbytes for t in tensors(inputs))
                inputs = None
                if device == "cuda" and row["ok"]:
                    copies = timing_copies(kernel, shape, input_bytes, env["l2_bytes"])
                    fns = [factory(make_inputs(kernel, shape, device)) for _ in range(copies)]
                    us, mode, calls = time_us(fns)
                    row.update(us=us, timing=mode, copies=copies, calls=calls)
                    if kernel.bytes:
                        gbps = kernel.bytes(shape) / (us * 1e-6) / 1e9
                        row.update(
                            GBps=gbps,
                            pct_peak=100 * gbps / env["peak_GBps"] if env["peak_GBps"] else None,
                            pct_copy=100 * gbps / env["copy_GBps"],
                        )
                    else:
                        tflops = kernel.flops(shape) / (us * 1e-6) / 1e12
                        peak = env["peak_TFLOPs"]
                        row.update(TFLOPs=tflops, pct_peak=100 * tflops / peak if peak else None)
                    if impl == baseline:
                        base_us = us
                    if base_us:
                        row["x_base"] = base_us / us
            except Unavailable as e:
                row["skipped"] = str(e)
                if isinstance(e, NotApplicable):
                    row["by_design"] = True
            except Exception as e:
                traceback.print_exc()
                row.update(ok=False, error=f"{type(e).__name__}: {str(e).splitlines()[0][:200]}")
            inputs = fns = None  # free this impl's copies before the next one allocates
            if device == "cuda":
                torch.cuda.empty_cache()
            print("KBENCH " + json.dumps(row), flush=True)
            rows.append(row)
    return rows


def ncu_mode(kernels: list[Kernel], reps: int) -> int:
    """A few plain calls of every impl per shape, each batch between
    cudaProfilerStart/Stop in an NVTX range kernel/impl/shape, for
    ncu --profile-from-start off. Inputs, warm-up and references stay outside."""
    failed = 0
    for kernel in kernels:
        for shape in kernel.shapes:
            for impl, factory in kernel.impls.items():
                name = f"{kernel.name}/{impl}/{label(shape)}"
                fn = None
                try:
                    fn = factory(make_inputs(kernel, shape, "cuda"))
                    fn()  # Triton JIT, cuBLAS heuristics
                    torch.cuda.synchronize()
                    torch.cuda.profiler.start()
                    with torch.cuda.nvtx.range(name):
                        for _ in range(reps):
                            fn()
                    torch.cuda.synchronize()
                    torch.cuda.profiler.stop()
                    print(f"KBENCH_NCU {name} x{reps}", flush=True)
                except NotApplicable as e:  # left out on purpose, as in the timed run
                    print(f"KBENCH_NCU {name} skipped: {e}", flush=True)
                except Exception as e:
                    failed += 1
                    print(f"KBENCH_NCU {name} failed: {type(e).__name__}: {e}", flush=True)
                fn = None
                torch.cuda.empty_cache()
    return failed


def fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def markdown(rows: list[dict], env: dict) -> str:
    lines = [f"# kbench on {env['device']}", ""]
    if env["device_type"] == "cuda":
        lines += [
            f"Peak {fmt(env['peak_GBps'], ',.0f')} GB/s and {fmt(env['peak_TFLOPs'], '.0f')} TFLOPs bf16; "
            f"measured copy {env['copy_GBps']:,.0f} GB/s. Time per call from CUDA-graph replay, "
            "inputs rotated past L2. x base: speed relative to the first impl.",
            "",
        ]
    else:
        lines += ["CPU: correctness checks only, no timing.", ""]
    for name in dict.fromkeys(r["kernel"] for r in rows):
        kernel = KERNELS[name]
        bound = "GB/s" if kernel.bytes else "TFLOPs"
        lines += [
            f"## {name}",
            "",
            f"| shape | impl | check | us | {bound} | % peak |"
            + (" % copy |" if kernel.bytes else "")
            + " x base |",
            "|---|---|---|---:|---:|---:|" + ("---:|" if kernel.bytes else "") + "---:|",
        ]
        for r in (r for r in rows if r["kernel"] == name):
            if "skipped" in r:
                check = f"skipped: {r['skipped']}"
            elif r.get("error"):
                check = f"error: {r['error']}"
            else:
                err = r.get("max_abs_err")
                err = f"{err:.1e}" if isinstance(err, float) else err
                check = f"{'ok' if r['ok'] else 'FAIL'} ({err})"
            if r.get("timing", "graph") != "graph":
                check += f", {r['timing']}"
            cells = [
                r["label"], r["impl"], check, fmt(r.get("us"), ".1f"),
                fmt(r.get("GBps") if kernel.bytes else r.get("TFLOPs"), ",.0f" if kernel.bytes else ".1f"),
                fmt(r.get("pct_peak"), ".0f"),
            ]
            if kernel.bytes:
                cells.append(fmt(r.get("pct_copy"), ".0f"))
            cells.append(fmt(r.get("x_base"), ".2f"))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernels", default="", help="comma-separated names (default: all)")
    parser.add_argument("--shapes", default="", help="regex on the shape label (default: all)")
    parser.add_argument("--out", type=Path, help="directory for kbench.json and kbench.md")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--list", action="store_true", help="print name<TAB>ncu regex and exit")
    parser.add_argument("--ncu-mode", action="store_true", help="plain calls for ncu, no timing")
    parser.add_argument("--ncu-reps", type=int, default=3)
    parser.add_argument("--bandwidth-json", type=Path, help="phase0 bandwidth.json for copy_GBps")
    parser.add_argument(
        "--peak-gbps", type=float, help="default: 2,039 on an 80GB A100, 1,555 on a 40GB one, none elsewhere"
    )
    parser.add_argument("--peak-tflops", type=float, help="default: 312 (dense bf16) on an A100, none elsewhere")
    parser.add_argument("--awq-model", type=Path, help="AWQ checkpoint whose layer 0 awq_dequant checks")
    args = parser.parse_args()
    global AWQ_MODEL
    AWQ_MODEL = args.awq_model

    names = [n for n in args.kernels.split(",") if n] or list(KERNELS)
    unknown = [n for n in names if n not in KERNELS]
    if unknown:
        parser.error(f"unknown kernels {unknown}; known: {', '.join(KERNELS)}")
    kernels = [KERNELS[n] for n in names]
    if args.shapes:
        pattern = re.compile(args.shapes)
        kernels = [
            dataclasses.replace(k, shapes=[s for s in k.shapes if pattern.search(label(s))])
            for k in kernels
        ]
    if args.list:
        for kernel in kernels:
            print(f"{kernel.name}\t{kernel.ncu}")
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("no CUDA device; use --device cpu to run the checks only")
    if args.ncu_mode:
        if args.device != "cuda":
            parser.error("--ncu-mode needs the GPU")
        sys.exit(1 if ncu_mode(kernels, args.ncu_reps) else 0)
    if args.out is None:
        parser.error("--out is required")

    env = {"device_type": args.device, "torch": torch.__version__}
    try:
        import triton

        env["triton"] = triton.__version__
    except ImportError:
        env["triton"] = None
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(0)
        env.update(
            device=props.name,
            l2_bytes=getattr(props, "L2_cache_size", 40 * 1024**2),
            # The A100's peaks; another GPU's must be given, or "% peak" stays empty.
            peak_GBps=args.peak_gbps
            or (2039.0 if "80GB" in props.name else 1555.0 if "A100" in props.name else None),
            peak_TFLOPs=args.peak_tflops or (PEAK_TFLOPS if "A100" in props.name else None),
            copy_GBps=(
                json.loads(args.bandwidth_json.read_text())["copy_GBps"]
                if args.bandwidth_json
                else copy_bandwidth()
            ),
        )
        torch.cuda.empty_cache()
    else:
        env["device"] = "cpu"

    rows = []
    for kernel in kernels:
        rows += bench_kernel(kernel, args.device, env)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "kbench.json").write_text(json.dumps({"env": env, "rows": rows}, indent=2))
    text = markdown(rows, env)
    (args.out / "kbench.md").write_text(text + "\n")
    print(text)
    # On the GPU every impl must run, like the tests step's no-skip rule.
    failed = [
        r
        for r in rows
        if ("skipped" in r and args.device == "cuda" and not r.get("by_design"))
        or not r.get("ok", True)
    ]
    for r in failed:
        print(f"FAILED {r['kernel']} {r['impl']} {r['label']}: {r.get('error') or r.get('skipped') or 'mismatch'}")
    sys.exit(1 if failed else 0)


# --- registrations -----------------------------------------------------------
# Llama 3.1 8B: hidden 4096, intermediate 14336, rms_norm_eps 1e-5.
HIDDEN, INTER, EPS = 4096, 14336, 1e-5
TOKENS = [1, 16, 64, 256, 2048]  # decode batches and one prefill chunk


def randn(*shape: int, device: str, scale: float = 1.0) -> torch.Tensor:
    return torch.randn(*shape, device=device, dtype=BF16).mul_(scale)


register(
    Kernel(
        name="rms_norm",
        shapes=[{"M": m, "N": HIDDEN} for m in TOKENS],
        inputs=lambda s, dev: {
            "x": randn(s["M"], s["N"], device=dev),
            "w": randn(s["N"], device=dev, scale=0.1).add_(1),
        },
        impls={
            "torch": op_impl(lambda i: rms_norm_reference(i["x"], i["w"], EPS)),
            "triton": triton_impl(lambda i: rms_norm(i["x"], i["w"], EPS, use_triton=True)),
        },
        reference=lambda i: rms_norm_reference(i["x"], i["w"], EPS),
        bytes=lambda s: 2 * (2 * s["M"] * s["N"] + s["N"]),  # read x and w, write y
        ncu="_rms_norm_kernel",
    )
)

register(
    Kernel(
        name="silu_mul",
        shapes=[{"M": m, "N": INTER} for m in TOKENS],
        inputs=lambda s, dev: {
            "gate": randn(s["M"], s["N"], device=dev),
            "up": randn(s["M"], s["N"], device=dev),
        },
        impls={
            "torch": op_impl(lambda i: silu_mul_reference(i["gate"], i["up"])),
            "triton": triton_impl(lambda i: silu_mul(i["gate"], i["up"], use_triton=True)),
        },
        reference=lambda i: silu_mul_reference(i["gate"], i["up"]),
        bytes=lambda s: 2 * 3 * s["M"] * s["N"],  # read gate and up, write out
        ncu="_silu_mul_kernel",
    )
)

# The GEMV baseline: cuBLAS through F.linear at the fused decode shapes of
# phase0/bandwidth.py. Weights scaled by 1/sqrt(K) keep outputs O(1), so the
# bf16 tolerance means the same thing for every K.
register(
    Kernel(
        name="linear",
        shapes=[
            {"layer": layer, "M": m, "N": n, "K": k}
            for layer, (n, k) in LINEAR_SHAPES.items()
            for m in (1, 2, 4, 8, 16)
        ],
        inputs=lambda s, dev: {
            "x": randn(s["M"], s["K"], device=dev),
            "w": randn(s["N"], s["K"], device=dev, scale=s["K"] ** -0.5),
        },
        impls={
            "cublas": op_impl(lambda i: F.linear(i["x"], i["w"])),
            "triton": triton_impl(lambda i: linear(i["x"], i["w"], backend="triton")),
            "cuda": lambda i: _cuda_gemv(i),
        },
        reference=lambda i: i["x"].float() @ i["w"].float().t(),
        bytes=lambda s: 2 * (s["N"] * s["K"] + s["M"] * s["K"] + s["M"] * s["N"]),
    )
)

def _cuda_gemv(i: dict):
    if not i["x"].is_cuda:
        raise Unavailable("needs a GPU")
    if i["x"].shape[0] > 8:
        raise NotApplicable("the CUDA GEMV takes up to 8 rows")
    extension = load_cuda_extension()
    if extension is None:
        raise RuntimeError("building kernels/csrc/gemv_bf16.cu failed (see the log)")
    return lambda: extension.gemv_bf16(i["x"], i["w"])


register(
    Kernel(
        name="fused_add_rms_norm",
        shapes=[{"M": m, "N": HIDDEN} for m in TOKENS],
        inputs=lambda s, dev: {
            "x": randn(s["M"], s["N"], device=dev),
            "residual": randn(s["M"], s["N"], device=dev, scale=4.0),
            "w": randn(s["N"], device=dev, scale=0.1).add_(1),
        },
        impls={
            "torch": op_impl(
                lambda i: fused_add_rms_norm_reference(i["x"], i["residual"], i["w"], EPS)
            ),
            "triton": triton_impl(
                lambda i: fused_add_rms_norm(i["x"], i["residual"], i["w"], EPS, use_triton=True)
            ),
        },
        reference=lambda i: fused_add_rms_norm_reference(i["x"], i["residual"], i["w"], EPS),
        # read x, residual and w; write the normed output and the new residual
        bytes=lambda s: 2 * (4 * s["M"] * s["N"] + s["N"]),
        ncu="_fused_add_rms_norm_kernel",
    )
)

register(
    Kernel(
        name="silu_and_mul",
        shapes=[{"M": m, "N": INTER} for m in TOKENS],
        inputs=lambda s, dev: {"gate_up": randn(s["M"], 2 * s["N"], device=dev)},
        impls={
            "torch": op_impl(lambda i: silu_and_mul_reference(i["gate_up"])),
            "triton": triton_impl(lambda i: silu_and_mul(i["gate_up"], use_triton=True)),
        },
        reference=lambda i: silu_and_mul_reference(i["gate_up"]),
        bytes=lambda s: 2 * 3 * s["M"] * s["N"],  # read gate and up, write out
        ncu="_silu_and_mul_kernel",
    )
)

# --- attention and the KV cache (Llama 3.1 8B: 32 q heads, 8 kv heads, 128) ---
Q_HEADS, KV_HEADS, HEAD_DIM, PAGE = 32, 8, 128, 16
SCALE = HEAD_DIM**-0.5


def _rope_inputs(s: dict, dev: str) -> dict:
    n = s["tokens"]
    num_blocks = max(64, 2 * n // PAGE + 1)
    shape = (num_blocks + 1, PAGE, KV_HEADS, HEAD_DIM)
    slots = torch.randperm(num_blocks * PAGE, device=dev)[:n]
    # Real cos/sin rows: both halves equal, which the kernel relies on (it
    # reads the first half only, like rope_cos_sin's tables).
    angles = torch.rand(n, HEAD_DIM // 2, device=dev) * 1000
    angles = torch.cat((angles, angles), dim=-1)
    return {
        "qkv": randn(n, (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM, device=dev),
        "cos": angles.cos().to(BF16),
        "sin": angles.sin().to(BF16),
        "k_cache": torch.zeros(shape, dtype=BF16, device=dev),
        "v_cache": torch.zeros(shape, dtype=BF16, device=dev),
        "slots": slots,
    }


def _rope_call(fn, **kwargs):
    def call(i):
        q = fn(i["qkv"], i["cos"], i["sin"], i["k_cache"], i["v_cache"], i["slots"],
               Q_HEADS, KV_HEADS, **kwargs)
        flat = KV_HEADS * HEAD_DIM
        # The cache writes are outputs too: compare the written rows.
        return q, i["k_cache"].view(-1, flat)[i["slots"]], i["v_cache"].view(-1, flat)[i["slots"]]
    return call


register(
    Kernel(
        name="rope_cache_write",
        shapes=[{"tokens": n} for n in TOKENS],
        inputs=_rope_inputs,
        impls={
            "torch": op_impl(_rope_call(rope_and_cache_write_reference)),
            "triton": triton_impl(_rope_call(rope_and_cache_write, use_triton=True)),
        },
        reference=_rope_call(rope_and_cache_write_reference),
        # read qkv, cos, sin, slots; write q, k, v
        bytes=lambda s: s["tokens"] * (
            2 * (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM + 2 * 2 * HEAD_DIM + 8
            + 2 * (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM
        ),
        ncu="_rope_cache_write_kernel",
    )
)


def _paged_inputs(batch: int, context: int, query_lens: list[int], dev: str) -> dict:
    """Uniform contexts over shuffled blocks, as after allocation churn."""
    blocks_per_seq = (context + PAGE - 1) // PAGE
    num_blocks = batch * blocks_per_seq
    shape = (num_blocks + 1, PAGE, KV_HEADS, HEAD_DIM)
    order = torch.randperm(num_blocks, device=dev, dtype=torch.int32)
    tables = order.view(batch, blocks_per_seq)
    return {
        "q": randn(sum(query_lens), Q_HEADS, HEAD_DIM, device=dev),
        "k_cache": randn(*shape, device=dev),
        "v_cache": randn(*shape, device=dev),
        "tables": tables,
        "context_lens": torch.full((batch,), context, dtype=torch.int32, device=dev),
        "cu_seqlens": torch.tensor([0] + query_lens, device=dev).cumsum(0).to(torch.int32),
        "query_lens": query_lens,
        "context": context,
    }


def _vllm_flash_attn(i: dict, max_query_len: int):
    """vLLM's FA2 fork, called the way vLLM's FlashAttention backend calls it."""
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
    except Exception as e:  # not installed / built for another GPU
        raise Unavailable(f"vllm_flash_attn: {type(e).__name__}: {e}")
    if not i["q"].is_cuda:
        raise Unavailable("needs a GPU")
    kwargs = dict(
        q=i["q"], k=i["k_cache"], v=i["v_cache"],
        max_seqlen_q=max_query_len, cu_seqlens_q=i["cu_seqlens"],
        max_seqlen_k=i["context"], seqused_k=i["context_lens"],
        softmax_scale=SCALE, causal=True, block_table=i["tables"],
    )
    try:
        flash_attn_varlen_func(**kwargs, fa_version=2)
        return lambda: flash_attn_varlen_func(**kwargs, fa_version=2)
    except TypeError:  # older signature without fa_version
        flash_attn_varlen_func(**kwargs)
        return lambda: flash_attn_varlen_func(**kwargs)


def _small_only(op, too_big: Callable[[dict], bool]):
    """The fp32 PyTorch reference as an impl, skipped where timing it would take
    minutes (it still checks every shape as the reference)."""

    def factory(inputs: dict):
        if too_big(inputs):
            raise NotApplicable("reference too slow to time at this size")
        return lambda: op(inputs)

    return factory


def _decode_bytes(s: dict) -> float:
    return 2 * 2 * s["B"] * s["ctx"] * KV_HEADS * HEAD_DIM  # read K and V once


register(
    Kernel(
        name="paged_decode_attention",
        shapes=[{"B": b, "ctx": c} for b in (1, 16, 64, 128) for c in (128, 1024, 4096)],
        inputs=lambda s, dev: _paged_inputs(s["B"], s["ctx"], [1] * s["B"], dev),
        impls={
            "vllm_fa2": lambda i: _vllm_flash_attn(i, 1),
            "torch": _small_only(
                lambda i: paged_decode_attention_reference(
                    i["q"], i["k_cache"], i["v_cache"], i["tables"], i["context_lens"], SCALE),
                lambda i: i["q"].shape[0] * i["context"] > 64 * 1024,
            ),
            "triton": triton_impl(lambda i: paged_decode_attention(
                i["q"], i["k_cache"], i["v_cache"], i["tables"], i["context_lens"], SCALE,
                use_triton=True)),
        },
        reference=lambda i: paged_decode_attention_reference(
            i["q"], i["k_cache"], i["v_cache"], i["tables"], i["context_lens"], SCALE),
        bytes=_decode_bytes,
        ncu="_paged_decode|flash_fwd",
    )
)


def _fp8_paged_inputs(batch: int, context: int, dev: str) -> dict:
    """_paged_inputs with the caches as e4m3 codes and per-vector scales."""
    inputs = _paged_inputs(batch, context, [1] * batch, dev)
    inputs["k_cache"], inputs["k_scales"] = fp8_quantize_reference(inputs["k_cache"])
    inputs["v_cache"], inputs["v_scales"] = fp8_quantize_reference(inputs["v_cache"])
    return inputs


def _fp8_decode(i: dict, use_triton: bool):
    return paged_decode_attention(
        i["q"], i["k_cache"], i["v_cache"], i["tables"], i["context_lens"], SCALE,
        use_triton=use_triton, key_scales=i["k_scales"], value_scales=i["v_scales"],
    )


# The bf16 kernel above at the same shapes is the comparison: GB/s here
# counts the codes and scales (132 bytes per 128 values), half of bf16's.
register(
    Kernel(
        name="paged_decode_attention_fp8",
        shapes=[{"B": b, "ctx": c} for b in (1, 16, 64, 128) for c in (1024, 4096)],
        inputs=lambda s, dev: _fp8_paged_inputs(s["B"], s["ctx"], dev),
        impls={"triton": triton_impl(lambda i: _fp8_decode(i, use_triton=True))},
        reference=lambda i: _fp8_decode(i, use_triton=False),
        bytes=lambda s: 2 * s["B"] * s["ctx"] * KV_HEADS * (HEAD_DIM + 4),
        ncu="_paged_decode",
    )
)


def _prefill_flops(s: dict) -> float:
    q = s["qlen"]  # causal: half of the q x k score matrix, QK^T and PV
    return s["seqs"] * 2 * 2 * (q * (q + 1) / 2) * HEAD_DIM * Q_HEADS


register(
    Kernel(
        name="paged_prefill_attention",
        shapes=[
            {"seqs": n, "qlen": q}
            for n, q in ((1, 512), (1, 1024), (1, 4096), (4, 1024), (16, 256))
        ],
        inputs=lambda s, dev: _paged_inputs(s["seqs"], s["qlen"], [s["qlen"]] * s["seqs"], dev),
        impls={
            "vllm_fa2": lambda i: _vllm_flash_attn(i, max(i["query_lens"])),
            "torch": _small_only(
                lambda i: paged_prefill_attention_reference(
                    i["q"], i["k_cache"], i["v_cache"], i["tables"], i["query_lens"],
                    [i["context"]] * len(i["query_lens"]), SCALE),
                lambda i: len(i["query_lens"]) * i["context"] ** 2 > 2 * 1024**2,
            ),
            "triton": triton_impl(lambda i: paged_prefill_attention(
                i["q"], i["k_cache"], i["v_cache"], i["tables"], i["cu_seqlens"],
                i["context_lens"], i["query_lens"], [i["context"]] * len(i["query_lens"]),
                SCALE, use_triton=True)),
        },
        reference=lambda i: paged_prefill_attention_reference(
            i["q"], i["k_cache"], i["v_cache"], i["tables"], i["query_lens"],
            [i["context"]] * len(i["query_lens"]), SCALE),
        flops=_prefill_flops,
        ncu="_paged_prefill|flash_fwd",
    )
)


# A speculative step's verify rows (Phase 3): Q tokens after each sequence's
# context, causal. "decode" is the baseline, the decode kernel on the first
# token of each block: what the attention of a plain decode step costs at the
# same context. "prefill" is nano's varlen kernel on the same rows (a program
# per query head), "block" the block kernel (a program per kv head and split).
def _block_decode(i: dict):
    if not TRITON_AVAILABLE or not i["q"].is_cuda:
        raise Unavailable("needs Triton and a GPU")
    q_max = i["query_lens"][0]
    first = i["q"][::q_max].contiguous()
    lens = i["context_lens"] - (q_max - 1)
    return lambda: paged_decode_attention(
        first, i["k_cache"], i["v_cache"], i["tables"], lens, SCALE, use_triton=True)


def _block_check(outs: tuple, expected: tuple) -> dict:
    out, want = outs[0], expected[0]
    if out.shape[0] != want.shape[0]:  # the decode baseline: one row per block
        want = want[:: want.shape[0] // out.shape[0]]
    return compare((out,), (want,), 2e-2, 2e-2)


def _block_reference(i: dict) -> torch.Tensor:
    return paged_block_attention_reference(
        i["q"], i["k_cache"], i["v_cache"], i["tables"], i["context_lens"], None,
        i["query_lens"][0], SCALE, True)


register(
    Kernel(
        name="paged_block_attention",
        shapes=[{"B": b, "Q": 10, "ctx": c} for b in (1, 4, 16, 64) for c in (256, 1024, 4096)]
        + [{"B": b, "Q": q, "ctx": 1024} for b in (1, 16, 64) for q in (3, 5)],
        inputs=lambda s, dev: _paged_inputs(s["B"], s["ctx"], [s["Q"]] * s["B"], dev),
        impls={
            "decode": _block_decode,
            "vllm_fa2": lambda i: _vllm_flash_attn(i, i["query_lens"][0]),
            "prefill": triton_impl(lambda i: paged_prefill_attention(
                i["q"], i["k_cache"], i["v_cache"], i["tables"], i["cu_seqlens"],
                i["context_lens"], i["query_lens"], [i["context"]] * len(i["query_lens"]),
                SCALE, use_triton=True)),
            "block": triton_impl(lambda i: paged_block_attention(
                i["q"], i["k_cache"], i["v_cache"], i["tables"], i["context_lens"], None,
                i["query_lens"][0], SCALE, True, use_triton=True)),
        },
        reference=_block_reference,
        bytes=lambda s: 2 * 2 * s["B"] * s["ctx"] * KV_HEADS * HEAD_DIM,  # read K and V once
        ncu="_paged_block|_paged_decode|_paged_prefill|flash_fwd",
        check=_block_check,
    )
)


def _norm_rope_inputs(s: dict, dev: str) -> dict:
    i = _rope_inputs(s, dev)
    n = s["tokens"]
    qkv = i.pop("qkv")
    i["query"] = qkv[:, : Q_HEADS * HEAD_DIM].contiguous() if s["query"] else None
    i["kv"] = qkv[:, Q_HEADS * HEAD_DIM :].contiguous()
    i["q_norm"] = 1 + randn(HEAD_DIM, device=dev, scale=0.1)
    i["k_norm"] = 1 + randn(HEAD_DIM, device=dev, scale=0.1)
    assert i["kv"].shape == (n, 2 * KV_HEADS * HEAD_DIM)
    return i


def _norm_rope_call(fn, **kwargs):
    def call(i):
        q = fn(i["query"], i["kv"], i["q_norm"], i["k_norm"], 1e-6, i["cos"], i["sin"],
               i["k_cache"], i["v_cache"], i["slots"], Q_HEADS, KV_HEADS, **kwargs)
        flat = KV_HEADS * HEAD_DIM
        written = (i["k_cache"].view(-1, flat)[i["slots"]], i["v_cache"].view(-1, flat)[i["slots"]])
        return written if q is None else (q, *written)
    return call


# The DFlash drafter's layers: RMSNorm over head_dim on each query and key
# head, RoPE, KV write. query=0 is a context token (K/V only), query=1 a
# block token. The bf16 reference rotates op by op in bf16; the kernel
# computes in fp32, so the tolerance is wider than a rounding.
register(
    Kernel(
        name="norm_rope_cache_write",
        shapes=[{"tokens": n, "query": q} for q in (1, 0) for n in (1, 10, 160, 640)],
        inputs=_norm_rope_inputs,
        impls={
            "torch": op_impl(_norm_rope_call(norm_rope_and_cache_write_reference)),
            "triton": triton_impl(_norm_rope_call(norm_rope_and_cache_write, use_triton=True)),
        },
        reference=_norm_rope_call(norm_rope_and_cache_write_reference),
        # read q, kv, cos, sin, slots; write q, k, v
        bytes=lambda s: s["tokens"] * (
            2 * 2 * (s["query"] * Q_HEADS + 2 * KV_HEADS) * HEAD_DIM + 2 * 2 * HEAD_DIM + 8
        ),
        ncu="_norm_rope_cache_write_kernel",
        atol=5e-2,
        rtol=5e-2,
    )
)


# W4A16 (M7; AWQ since round 6). Every impl multiplies by the same
# asymmetric 4-bit codes, zero points and scales, as an AWQ checkpoint holds
# them: nano packs them into its tiled layout, vLLM into awq_marlin's
# (awq_marlin_repack of the AutoAWQ words, the path vLLM 0.19.1 serves AWQ
# checkpoints with). GB/s counts the 4-bit weight, its scales and zero
# points, x and y, so the cublas_bf16 row (F.linear on the dequantized bf16
# weight) reads as the bandwidth W4A16 would need to match it.
AWQ_MODEL: Path | None = None  # --awq-model: awq_dequant reads layer 0 of this checkpoint


def _awq_inputs(s: dict, dev: str) -> dict:
    n, k = s["N"], s["K"]
    return {
        "x": randn(s.get("M", 1), k, device=dev),
        "codes": torch.randint(0, 16, (n, k), dtype=torch.uint8, device=dev),
        "zeros": torch.randint(0, 16, (n, k // 128), dtype=torch.uint8, device=dev),
        "scales": (torch.rand(n, k // 128, device=dev) * (2 / 15) * k**-0.5).to(BF16),
    }


def _awq_weight(i: dict):
    """nano's tiled weight of the inputs' codes."""
    return pack_w4a16(i["codes"], i["scales"], i["zeros"], layout="tiled")


def _awq_pack(values: torch.Tensor) -> torch.Tensor:
    """uint8 [R, N] -> AutoAWQ's int32 [R, N / 8] (nibble p: column 8j + AWQ_PACK_ORDER[p])."""
    v = values.to(torch.int32).view(values.shape[0], -1, 8)
    out = torch.zeros(v.shape[:2], dtype=torch.int32, device=values.device)
    for p, column in enumerate(AWQ_PACK_ORDER):
        out |= v[..., column] << (4 * p)
    return out


def _need_w4a16(i: dict, max_rows: int, what: str) -> None:
    if not i["x"].is_cuda:
        raise Unavailable("needs a GPU")
    if i["x"].shape[0] > max_rows:
        raise NotApplicable(f"{what} takes up to {max_rows} rows")
    if load_cuda_extension("w4a16") is None:
        raise RuntimeError("building kernels/csrc/w4a16.cu failed (see the log)")


def _nano_tiled(max_rows: int):
    def factory(i: dict):
        _need_w4a16(i, max_rows, "gemm_w4a16_tiled")
        x, weight = i["x"], _awq_weight(i)
        return lambda: w4a16_linear(x, weight, config={"tiled_max_rows": max_rows})

    return factory


def _nano_large(tile: str):
    """gemm_w4a16_large at any row count (tiled_max_rows 0), past 64 rows only:
    below that a chunk would be mostly padding."""
    def factory(i: dict):
        if i["x"].shape[0] < 64:
            raise NotApplicable("gemm_w4a16_large is timed from 64 rows")
        _need_w4a16(i, 1 << 30, "gemm_w4a16_large")
        x, weight = i["x"], _awq_weight(i)
        return lambda: w4a16_linear(x, weight, config={"tiled_max_rows": 0, "large": True, "large_tile": tile})

    return factory


def _vllm_awq_marlin(i: dict):
    """vLLM 0.19.1's AWQMarlinLinearMethod: repack at load, apply per call."""
    if not i["x"].is_cuda:
        raise Unavailable("needs a GPU")
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
    from vllm.scalar_type import scalar_types

    x = i["x"]
    n, k = i["codes"].shape
    qweight = ops.awq_marlin_repack(_awq_pack(i["codes"].t().contiguous()), size_k=k, size_n=n, num_bits=4)
    scales = mu.marlin_permute_scales(i["scales"].t().contiguous(), size_k=k, size_n=n, group_size=128)
    zeros = mu.awq_to_marlin_zero_points(_awq_pack(i["zeros"].t().contiguous()), size_k=k // 128, size_n=n, num_bits=4)
    workspace = mu.marlin_make_workspace_new(x.device)
    empty = mu.marlin_make_empty_g_idx(x.device)
    return lambda: mu.apply_awq_marlin_linear(
        x, qweight, scales, zeros, empty, empty, workspace, scalar_types.uint4, n, k
    )


def _w4a16_weight_bytes(shape: dict) -> int:
    """The 4-bit weight, its scales and zero points: what a W4A16 call reads.
    The inputs hold the codes a byte each (twice that), which alone would keep
    down_proj's 30 MB weight to one copy, L2-resident across the timed calls."""
    return shape["N"] * shape["K"] // 2 + 3 * shape["N"] * shape["K"] // 128


def _dequant_cublas(i: dict):
    """What nano runs past tiled_max_rows today: dequantize, then cuBLAS."""
    if not i["x"].is_cuda:
        raise Unavailable("needs a GPU")
    x, weight = i["x"], _awq_weight(i)
    return lambda: F.linear(x, dequantize_w4a16(weight))


def _cublas_dequantized(i: dict):
    x, weight = i["x"], dequantize_w4a16(_awq_weight(i))
    return lambda: F.linear(x, weight)


register(
    Kernel(
        name="w4a16_linear",
        shapes=[
            {"layer": layer, "M": m, "N": n, "K": k}
            for layer, (n, k) in LINEAR_SHAPES.items()
            if layer != "lm_head"  # stays bf16 in AWQ checkpoints
            # past 256: prefill chunks (gemm_w4a16_large, or dequantize + cuBLAS before)
            for m in (1, 4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 2048)
        ],
        inputs=_awq_inputs,
        impls={
            "vllm_awq_marlin": _vllm_awq_marlin,
            "cuda_tiled": _nano_tiled(W4A16_CONFIG["tiled_max_rows"]),
            "cuda_tiled_512": _nano_tiled(W4A16_TILED_MAX_ROWS),
            **{f"cuda_large_{tile}": _nano_large(tile) for tile in W4A16_LARGE_TILES},
            "dequant_cublas": _dequant_cublas,
            "cublas_bf16": _cublas_dequantized,
        },
        reference=lambda i: w4a16_linear_reference(i["x"], _awq_weight(i)),
        bytes=lambda s: _w4a16_weight_bytes(s) + 2 * s["M"] * (s["K"] + s["N"]),
        rotate_bytes=_w4a16_weight_bytes,
        ncu="gemm_w4a16|Marlin|marlin|dequantize_w4a16",
    )
)


# Prefill batches (> tiled_max_rows rows) dequantize the whole weight before
# F.linear. Bytes: the 4-bit weight, scales and zero points read, the bf16
# weight written.
def _w4a16_dequant(i: dict):
    if not i["codes"].is_cuda:
        raise Unavailable("needs a GPU")
    weight = _awq_weight(i)
    return lambda: dequantize_w4a16(weight)


register(
    Kernel(
        name="w4a16_dequant",
        shapes=[
            {"layer": layer, "N": n, "K": k}
            for layer, (n, k) in LINEAR_SHAPES.items()
            if layer != "lm_head"
        ],
        inputs=_awq_inputs,
        impls={"tiled": _w4a16_dequant},
        reference=lambda i: dequantize_w4a16(_awq_weight({k: v.cpu() for k, v in i.items()}), BF16).to(
            i["codes"].device
        ),
        bytes=lambda s: _w4a16_weight_bytes(s) + 2 * s["N"] * s["K"],
        rotate_bytes=_w4a16_weight_bytes,
        ncu="dequantize_w4a16",
    )
)


# The AWQ checkpoint itself, bit for bit: layer 0 of --awq-model (q/k/v and
# gate/up concatenated along N while packed, as nano loads them), or random
# AutoAWQ tensors without it. nano unpacks and dequantizes in fp16 (the
# checkpoint's dtype); vLLM's awq_dequantize_triton reads the same words.
# Both must equal the reference written from AutoAWQ's definition, exactly:
# (q - z) is exact and one fp16 rounding of (q - z) * s is the only one.
AWQ_LAYER_PARTS = {
    "qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "o_proj": ("self_attn.o_proj",),
    "gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
    "down_proj": ("mlp.down_proj",),
}


def _awq_layer(s: dict, dev: str) -> dict:
    if AWQ_MODEL is None:
        i = _awq_inputs(s, dev)
        return {
            "qweight": _awq_pack(i["codes"].t().contiguous()),
            "qzeros": _awq_pack(i["zeros"].t().contiguous()),
            "scales": i["scales"].t().contiguous().half(),
        }
    from safetensors import safe_open

    names = {f"model.layers.0.{part}.{suffix}": None for part in AWQ_LAYER_PARTS[s["layer"]]
             for suffix in ("qweight", "qzeros", "scales")}
    for path in sorted(AWQ_MODEL.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for name in names.keys() & set(f.keys()):
                names[name] = f.get_tensor(name)
    missing = [name for name, t in names.items() if t is None]
    if missing:
        raise KeyError(f"{AWQ_MODEL} lacks {missing}")
    return {
        suffix: torch.cat([names[f"model.layers.0.{part}.{suffix}"] for part in AWQ_LAYER_PARTS[s["layer"]]], dim=1)
        .contiguous().to(dev)
        for suffix in ("qweight", "qzeros", "scales")
    }


def _awq_reference(i: dict) -> torch.Tensor:
    """AutoAWQ's definition: column 8j + AWQ_PACK_ORDER[p] at nibble p, w = (q - z) * s."""
    def unpack(words: torch.Tensor) -> torch.Tensor:
        out = torch.empty(words.shape[0], words.shape[1] * 8, dtype=torch.float32, device=words.device)
        for p, column in enumerate(AWQ_PACK_ORDER):
            out[:, column::8] = ((words >> (4 * p)) & 0xF).float()
        return out

    q, z = unpack(i["qweight"]), unpack(i["qzeros"]).repeat_interleave(128, dim=0)
    s = i["scales"].float().repeat_interleave(128, dim=0)
    return ((q - z) * s).half().t()


def _nano_awq_dequant(i: dict):
    if not i["qweight"].is_cuda:
        raise Unavailable("needs a GPU")
    codes, zeros, scales = awq_unpack(i["qweight"], i["qzeros"], i["scales"])
    weight = pack_w4a16(codes, scales, zeros, layout="tiled")  # fp16 scales: an fp16 weight
    return lambda: dequantize_w4a16(weight)


def _vllm_awq_dequant(i: dict):
    if not i["qweight"].is_cuda:
        raise Unavailable("needs a GPU")
    from vllm.model_executor.layers.quantization.awq_triton import awq_dequantize_triton

    return lambda: awq_dequantize_triton(i["qweight"], i["scales"], i["qzeros"]).t()


register(
    Kernel(
        name="awq_dequant",
        shapes=[{"layer": layer, "N": n, "K": k} for layer, (n, k) in LINEAR_SHAPES.items() if layer != "lm_head"],
        inputs=_awq_layer,
        impls={"vllm_triton": _vllm_awq_dequant, "nano": _nano_awq_dequant},
        reference=_awq_reference,
        bytes=lambda s: _w4a16_weight_bytes(s) + 2 * s["N"] * s["K"],
        rotate_bytes=_w4a16_weight_bytes,
        ncu="dequantize|awq",
        atol=0.0,
        rtol=0.0,
    )
)


# lm_head (Llama 3: 128,256 x 4,096), bf16 as nano runs it today (the Triton
# GEMV up to 16 rows, cuBLAS past that) against int8 with a scale per row
# (kernels/w8a16.py). The bf16 weight is the int8 one dequantized, so every
# impl multiplies the same numbers. GB/s counts the int8 weight: the bf16
# rows read twice that.
def _lm_head_inputs(s: dict, dev: str) -> dict:
    w = randn(s["N"], s["K"], device=dev, scale=s["K"] ** -0.5)
    return {"x": randn(s["M"], s["K"], device=dev), "w": dequantize_w8a16(quantize_w8a16(w))}


def _lm_head_int8(config: dict | None = None):
    def factory(i: dict):
        if not TRITON_AVAILABLE or not i["x"].is_cuda:
            raise Unavailable("needs Triton and a GPU")
        x, weight = i["x"], quantize_w8a16(i["w"])
        return lambda: w8a16_linear(x, weight, config=config)

    return factory


register(
    Kernel(
        name="lm_head",
        shapes=[
            {"M": m, "N": n, "K": k} for m in (1, 4, 16, 32, 64, 128, 256) for n, k in [LINEAR_SHAPES["lm_head"]]
        ],
        inputs=_lm_head_inputs,
        impls={
            "bf16_nano": triton_impl(lambda i: linear(i["x"], i["w"], backend="triton")),
            "int8": _lm_head_int8(),
            "int8_m64_n256_w8": _lm_head_int8(
                {"block_m": 64, "block_n": 256, "block_k": 64, "num_warps": 8, "num_stages": 3}
            ),
            "int8_m128_n256_w8": _lm_head_int8(
                {"block_m": 128, "block_n": 256, "block_k": 64, "num_warps": 8, "num_stages": 3}
            ),
            "int8_m128_k128_w8": _lm_head_int8(
                {"block_m": 128, "block_n": 128, "block_k": 128, "num_warps": 8, "num_stages": 3}
            ),
            "int8_m64_k128": _lm_head_int8(
                {"block_m": 64, "block_n": 128, "block_k": 128, "num_warps": 4, "num_stages": 3}
            ),
            "cublas_bf16": op_impl(lambda i: F.linear(i["x"], i["w"])),
        },
        reference=lambda i: w8a16_linear_reference(i["x"], quantize_w8a16(i["w"])),
        bytes=lambda s: s["N"] * s["K"] + 4 * s["N"] + 2 * s["M"] * (s["K"] + s["N"]),
        ncu="_gemv_kernel|_w8a16_kernel|gemm|gemv",
    )
)


# Sampling one token per row of [B, 128256] bf16 logits, as after Llama 3's
# lm_head. "peaked" rows look like a model's (N(0, 2.5) plus a few tokens 10-14
# higher: top-p 0.9 keeps a handful), "flat" ones are N(0, 1) (it keeps tens of
# thousands, the worst case for a cutoff search). Each impl is checked by
# membership: every token it draws must be one the float64 keep_mask keeps
# (greedy: the argmax). vLLM's impl is its v0.19.1 sampler path for these
# settings: fp32 copy, temperature, apply_top_k_top_p (Triton from 8 rows,
# else a full sort), softmax, random_sample; greedy is argmax of the fp32 copy.
SAMPLER_VOCAB = 128256
SAMPLER_SETTINGS = {  # mode -> (temperature, top_p, top_k)
    "greedy": (0.0, 1.0, 0),
    "t0.7p0.9": (0.7, 0.9, 0),  # the nano server's default
    "t1": (1.0, 1.0, 0),  # vLLM's default: a plain draw
    "t0.7p0.9k50": (0.7, 0.9, 50),
}


def _sampler_inputs(s: dict, dev: str) -> dict:
    temperature, top_p, top_k = SAMPLER_SETTINGS[s["mode"]]
    rows = s["B"]
    if s["dist"] == "flat":
        logits = torch.randn(rows, SAMPLER_VOCAB, device=dev)
    else:
        logits = 2.5 * torch.randn(rows, SAMPLER_VOCAB, device=dev)
        spikes = torch.randint(0, SAMPLER_VOCAB, (rows, 8), device=dev)
        logits.scatter_add_(1, spikes, 10 + 4 * torch.rand(rows, 8, device=dev))
    return {"logits": logits.to(BF16), "temperature": temperature, "top_p": top_p, "top_k": top_k}


def _sampler_reference(i: dict) -> torch.Tensor:
    logits = i["logits"]
    rows = logits.shape[0]
    if i["temperature"] <= 0:
        return torch.zeros_like(logits, dtype=torch.bool).scatter_(1, logits.argmax(-1, keepdim=True), True)
    full = functools.partial(torch.full, (rows,), device=logits.device)
    # A hair of slack on top_p: fp32 masses may keep a token whose float64 mass
    # above it is just past the cutoff.
    top_p = min(1.0, i["top_p"] * (1 + 1e-4)) if i["top_p"] < 1 else 1.0
    return keep_mask(
        logits.double(),
        full(i["temperature"], dtype=torch.float64),
        full(top_p, dtype=torch.float64),
        full(i["top_k"], dtype=torch.int32),
    )


def _sampled_in_mask(outs: tuple, expected: tuple) -> dict:
    tokens, mask = outs[0].long().view(-1), expected[0].to(outs[0].device)
    if tokens.numel() != mask.shape[0]:
        return {"ok": False, "error": f"{tokens.numel()} tokens for {mask.shape[0]} rows"}
    return {"ok": bool(mask.gather(1, tokens.view(-1, 1)).all())}


def _sampler_options(i: dict) -> list[SamplingOptions]:
    option = SamplingOptions(temperature=i["temperature"], top_p=i["top_p"], top_k=i["top_k"] or -1)
    return [option] * i["logits"].shape[0]


def _vllm_sampler(i: dict):
    logits = i["logits"]
    if not logits.is_cuda:
        raise Unavailable("needs a GPU")
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p, random_sample

    if i["temperature"] <= 0:
        return lambda: logits.to(torch.float32).argmax(dim=-1)
    rows = logits.shape[0]
    temperature = torch.full((rows,), i["temperature"], device=logits.device)
    top_p = torch.full((rows,), i["top_p"], device=logits.device) if i["top_p"] < 1 else None
    top_k = torch.full((rows,), i["top_k"], dtype=torch.int32, device=logits.device) if i["top_k"] else None

    def run():
        x = logits.to(torch.float32)
        x.div_(temperature.unsqueeze(1))
        x = apply_top_k_top_p(x, top_k, top_p)
        return random_sample(x.softmax(dim=-1, dtype=torch.float32), {})

    return run


def _nano_sampler_torch(i: dict):
    """sampling.sample_rows with the settings uploaded once, as Sampler does (a
    pinned upload per call cannot be captured in the timing graph)."""
    logits, rows = i["logits"], i["logits"].shape[0]
    if i["temperature"] <= 0:
        return lambda: logits.argmax(dim=-1)
    temperature, top_p, top_k = (
        torch.tensor(values, dtype=dtype, device=logits.device)
        for values, dtype in zip(
            encode_options(_sampler_options(i), SAMPLER_VOCAB), (torch.float32, torch.float32, torch.int32)
        )
    )
    return lambda: sample_rows(logits, temperature, top_p, top_k)


def _nano_sampler_cuda(i: dict):
    logits = i["logits"]
    if not logits.is_cuda:
        raise Unavailable("needs a GPU")
    if sampler_extension() is None:
        raise RuntimeError("building kernels/csrc/sampler.cu failed (see the log)")
    rows = logits.shape[0]
    sampler = Sampler(rows, logits.device)
    options, seq_ids, positions = _sampler_options(i), list(range(rows)), [0] * rows
    out = torch.empty(rows, dtype=torch.long, device=logits.device)

    def run():
        sampler.sample(logits, options, seq_ids, positions, out)
        return out

    return run


register(
    Kernel(
        name="sampler",
        shapes=[
            {"dist": dist, "mode": mode, "B": rows}
            for dist in ("peaked", "flat")
            for mode in SAMPLER_SETTINGS
            if not (mode == "greedy" and dist == "flat")
            for rows in (1, 4, 8, 16, 32, 64, 128, 256)
        ],
        inputs=_sampler_inputs,
        impls={"vllm": _vllm_sampler, "nano_torch": _nano_sampler_torch, "nano_cuda": _nano_sampler_cuda},
        reference=_sampler_reference,
        bytes=lambda s: 2 * s["B"] * SAMPLER_VOCAB,
        check=_sampled_in_mask,
        ncu="sample_(stats|hist|refine)_kernel|top_k_top_p",
    )
)


if __name__ == "__main__":
    main()
