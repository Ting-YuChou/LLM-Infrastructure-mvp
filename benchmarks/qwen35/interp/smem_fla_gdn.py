"""Every autotune candidate of kernels/fla_gdn.py compiled for the A100 (sm_80) without a GPU.

  docker run --rm -e TRITON_INTERPRET=0 -v "$PWD":/repo:ro -w /repo nano-q35-interp \
      python benchmarks/qwen35/interp/smem_fla_gdn.py

At the 9B sizes (16 key heads, 32 value heads, head dims 128, bf16): each candidate's shared memory
(a launch past 166,912 bytes is refused; the autotuner skips such a candidate) and, from ptxas -v,
its registers and spilled bytes (spills make a kernel slow, S15a). Exit 1 when a kernel has no
candidate that fits: it could not run at all.
"""

import inspect
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, "/repo/src")

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.backends.nvidia import compiler as nvidia  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from serving.nano_vllm.kernels import fla_gdn  # noqa: E402

TARGET = GPUTarget("cuda", 80, 32)
LIMIT = 166912
PTXAS = os.path.join(os.path.dirname(nvidia.__file__), "bin", "ptxas")
SIZES = dict(H=32, Hg=16, K=128, V=128, BT=fla_gdn.FLA_CHUNK)
P16, P32, I64 = "*bf16", "*fp32", "*i64"
KERNELS = {
    "kkt": (fla_gdn._fla_kkt_kernel, dict(
        keys=P16, gates=P32, gcum=P32, A=P32, starts=I64, lens=I64, chunk_index=I64, stride_keys="i64",
        stride_gates="i64"), {}),
    "solve_tril": (fla_gdn._fla_solve_tril_kernel, dict(
        A=P32, Ai=P16, starts=I64, lens=I64, chunk_index=I64), {"DOT_PRECISION": fla_gdn.TRIL_PRECISION}),
    "w_u": (fla_gdn._fla_w_u_kernel, dict(
        keys=P16, gates=P32, values=P16, gcum=P32, Ai=P16, w=P16, u=P16, starts=I64, lens=I64, chunk_index=I64,
        stride_keys="i64", stride_gates="i64"), {"BK": 64, "BV": 64}),
    "states": (fla_gdn._fla_states_kernel, dict(
        keys=P16, w=P16, u=P16, gcum=P32, h=P16, states=P32, starts=I64, lens=I64, slots=I64, keep=I64,
        chunk_offsets=I64, stride_keys="i64", stride_state="i64"), {}),
    "output": (fla_gdn._fla_output_kernel, dict(
        keys=P16, u=P16, h=P16, gcum=P32, out=P16, starts=I64, lens=I64, chunk_index=I64, stride_keys="i64"), {}),
}


def compile_one(fn, types, constants, warps, stages):
    signature, constexprs = {}, {}
    for i, name in enumerate(inspect.signature(fn.fn).parameters):
        if name in constants:
            signature[name] = "constexpr"
            constexprs[(i,)] = constants[name]
        elif name in types:
            signature[name] = types[name]
    compiled = triton.compile(
        ASTSource(fn, signature, constexprs), target=TARGET, options={"num_warps": warps, "num_stages": stages}
    )
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(compiled.asm["ptx"])
    report = subprocess.run(
        [PTXAS, "-v", "--gpu-name", "sm_80", f.name, "-o", os.devnull], capture_output=True, text=True
    ).stderr
    regs = int(re.search(r"Used (\d+) registers", report).group(1))
    spill = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", report)
    return compiled.metadata.shared, regs, int(spill.group(1)) if spill else 0


def main():
    failed = 0
    for name, (tuner, types, fixed) in KERNELS.items():
        fits = 0
        for config in tuner.configs:
            constants = {**SIZES, **fixed, **config.kwargs}
            label = f"{name} {config.kwargs} warps {config.num_warps} stages {config.num_stages}"
            try:
                smem, regs, spill = compile_one(tuner.fn, types, constants, config.num_warps, config.num_stages)
            except Exception as exc:  # a candidate the compiler refuses
                print(f"     {label}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                continue
            ok = smem <= LIMIT
            fits += ok
            print(f"{'ok  ' if ok else 'big '} {label}: smem {smem} B, {regs} registers, spills {spill} B", flush=True)
        failed += fits == 0
        print(f"== {name}: {fits} of {len(tuner.configs)} candidates fit", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
