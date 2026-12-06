"""kernels/two_stage_head.py's four launches compiled for the A100 (sm_80) without a GPU.

  docker run --rm -e TRITON_INTERPRET=0 -v "$PWD":/repo:ro -w /repo nano-q35-interp \
      python benchmarks/qwen35/interp/smem_head.py

At the 9B model's settings (bf16, the coarse launch's kernels/w8a16.py settings up to 16 rows, the
bf16 head's kernels/linear.py GEMV settings): the shared memory each asks, and from ptxas -v the
registers a thread uses and the bytes it spills. The exact and full launches must be the GEMV's
arithmetic: each one's tensor-core instructions are listed next to kernels/linear.py's
_gemv_kernel's (the same kinds and count per K block; the GPU tests compare the logits bit for bit).
The coarse launch's K loop must be kernels/w8a16.py's: as many barriers (run q4g: |x| summed in
the loop added four to it and made the launch 1.10 against 0.75 ms). Exit 1 when one does not fit or these differ.
"""

import collections
import inspect
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, "/repo/src")

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from serving.nano_vllm.kernels import two_stage_head as head2  # noqa: E402
from serving.nano_vllm.kernels.gdn_chunk import SM80_SHARED_LIMIT  # noqa: E402
from serving.nano_vllm.kernels.linear import GEMV_CONFIG, _gemv_kernel  # noqa: E402
from serving.nano_vllm.kernels.w8a16 import _w8a16_kernel  # noqa: E402

TARGET = GPUTarget("cuda", 80, 32)
MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
PTXAS = __import__("os").path.join(__import__("os").path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")


def compile_kernel(kernel, types, constants, warps, stages):
    signature, constexprs = {}, {}
    for i, name in enumerate(inspect.signature(kernel.fn).parameters):
        if name in constants:
            signature[name] = "constexpr"
            constexprs[(i,)] = constants[name]
        else:
            signature[name] = types.get(name, "i32")
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs), target=TARGET, options={"num_warps": warps, "num_stages": stages}
    )
    ptx = compiled.asm["ptx"]
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as handle:
        handle.write(ptx)
    info = subprocess.run(
        [PTXAS, "-v", "--gpu-name", "sm_80", handle.name, "-o", "/dev/null"], capture_output=True, text=True
    ).stderr
    registers = re.search(r"Used (\d+) registers", info)
    spills = re.search(r"(\d+) bytes spill stores", info)
    mma = collections.Counter(re.findall(r"\bmma\.sync\.aligned\.[\w.]+", ptx))
    # Barriers inside the K loop: from its header to the first branch after it.
    lines = ptx.splitlines()
    header = next((i for i, line in enumerate(lines) if "Inner Loop Header" in line), None)
    if header is not None:
        end = next(i for i in range(header, len(lines)) if re.search(r"\bbra(\.uni)?\s", lines[i]))
        mma["loop bar.sync"] = sum("bar.sync" in line for line in lines[header:end])
    return (
        compiled.metadata.shared,
        int(registers.group(1)) if registers else -1,
        int(spills.group(1)) if spills else -1,
        mma,
    )


def main():
    failed = 0
    gemv = dict(BLOCK_M=head2.MAX_ROWS, BLOCK_N=GEMV_CONFIG["block_n"], BLOCK_K=GEMV_CONFIG["block_k"], EVEN_K=True)
    coarse = head2.COARSE_CONFIG
    launches = [
        ("gemv (the bf16 head)", _gemv_kernel,
         dict(x_ptr="*bf16", w_ptr="*bf16", out_ptr="*bf16", part_ptr="*bf16"),
         dict(gemv, SPLIT_K=1), GEMV_CONFIG["num_warps"], GEMV_CONFIG["num_stages"]),
        ("int8 head (kernels/w8a16.py)", _w8a16_kernel,
         dict(x_ptr="*bf16", w_ptr="*i8", s_ptr="*fp32", out_ptr="*bf16"),
         dict(BLOCK_M=head2.MAX_ROWS, BLOCK_N=coarse["block_n"], BLOCK_K=coarse["block_k"], EVEN_K=True),
         coarse["num_warps"], coarse["num_stages"]),
        ("prepare", head2._prepare_kernel,
         dict(x_ptr="*bf16", norm_ptr="*fp32", best_ptr="*fp32", count_ptr="*i32"),
         dict(BLOCK_K=head2.PREPARE_BLOCK, NORM_SLACK=head2.NORM_SLACK), 4, 3),
        ("coarse", head2._coarse_kernel,
         dict(x_ptr="*bf16", q_ptr="*i8", s_ptr="*fp32", b_ptr="*fp32", t_ptr="*fp32", norm_ptr="*fp32",
              upper_ptr="*fp32", best_ptr="*fp32"),
         dict(BLOCK_M=head2.MAX_ROWS, BLOCK_N=coarse["block_n"], BLOCK_K=coarse["block_k"], EVEN_K=True,
              RADIUS_SLACK=head2.RADIUS_SLACK, COARSE_SLACK=head2.COARSE_SLACK),
         coarse["num_warps"], coarse["num_stages"]),
        ("select", head2._select_kernel,
         dict(upper_ptr="*fp32", best_ptr="*fp32", count_ptr="*i32", cand_ptr="*i32", t_ptr="*fp32", out_ptr="*bf16"),
         dict(BLOCK_M=head2.MAX_ROWS, BLOCK=head2.SELECT_BLOCK, CAPACITY=head2.CAPACITY,
              MARGIN_SHIFT=head2.MARGIN_SHIFT, FLOOR_SLACK=head2.FLOOR_SLACK), 4, 3),
        ("exact", head2._exact_kernel,
         dict(x_ptr="*bf16", w_ptr="*bf16", cand_ptr="*i32", count_ptr="*i32", t_ptr="*fp32", out_ptr="*bf16"),
         dict(gemv, CAPACITY=head2.CAPACITY), GEMV_CONFIG["num_warps"], GEMV_CONFIG["num_stages"]),
        ("full", head2._full_kernel,
         dict(x_ptr="*bf16", w_ptr="*bf16", count_ptr="*i32", t_ptr="*fp32", out_ptr="*bf16"),
         dict(gemv, CAPACITY=head2.CAPACITY), GEMV_CONFIG["num_warps"], GEMV_CONFIG["num_stages"]),
    ]
    mmas = {}
    for name, kernel, types, constants, warps, stages in launches:
        try:
            shared, registers, spills, mma = compile_kernel(kernel, types, constants, warps, stages)
            mmas[name] = mma
            ok = shared <= SM80_SHARED_LIMIT and spills == 0
            detail = f"shared {shared} B, {registers} registers, {spills} B spilled, mma {dict(mma)}"
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name} warps {warps} stages {stages}: {detail}", flush=True)
    reference = mmas.get("gemv (the bf16 head)")
    for name in ("exact", "full"):
        same = reference is not None and mmas.get(name, {}).get(MMA) == reference.get(MMA) > 0
        failed += not same
        print(f"{'ok  ' if same else 'FAIL'} {name}'s tensor-core instructions are the GEMV's", flush=True)
    # The coarse launch's loop is the int8 head's: as many barriers.
    int8 = mmas.get("int8 head (kernels/w8a16.py)", {})
    same = bool(int8) and mmas.get("coarse", {}).get("loop bar.sync") == int8.get("loop bar.sync")
    failed += not same
    print(f"{'ok  ' if same else 'FAIL'} the coarse launch's K loop has the int8 head's barriers", flush=True)
    print(f"{failed} failed (shared limit {SM80_SHARED_LIMIT} B)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
