"""Every build of kernels/gdn_chunk.py compiled for the A100 (sm_80) without a GPU: its shared memory.

  docker run --rm -e TRITON_INTERPRET=0 -v "$PWD":/repo:ro -w /repo nano-q35-interp \
      python benchmarks/qwen35/interp/smem_gdn_chunk.py

The interpreter (interp_gdn_chunk.py) checks the kernels' arithmetic and says nothing about what the
compiled kernels ask of the device. Triton compiles to PTX and through ptxas for any target on a host
without a GPU, and the shared memory a program asks is known then: the size a launch on the A100
refuses past 166,912 bytes (S15a: Triton's default 3 pipeline stages made the scan ask 279-361 KB, which
this reproduces to the byte). Each build at the 9B sizes (the largest any caller uses: head dims 128),
values and outputs in bf16 and in fp32; exit 1 when one does not fit.
"""

import inspect
import sys

sys.path.insert(0, "/repo/src")

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from serving.nano_vllm.kernels import gdn_chunk  # noqa: E402

TARGET = GPUTarget("cuda", 80, 32)
SIZES = dict(KEY_HEADS=16, REPEAT=2, KD=128, VD=128, C=gdn_chunk.CHUNK, BLOCK_K=128)


def shared(kernel, types, constants, warps, stages):
    signature, constexprs = {}, {}
    for i, name in enumerate(inspect.signature(kernel.fn).parameters):
        if name in constants:
            signature[name] = "constexpr"
            constexprs[(i,)] = constants[name]
        else:
            signature[name] = types[name]
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs), target=TARGET, options={"num_warps": warps, "num_stages": stages}
    )
    return compiled.metadata.shared


def main():
    failed = 0
    for io in ("bf16", "fp32"):
        f32, rows = "*fp32", "*i64"
        prep_types = dict(
            keys_ptr=f32, gates_ptr=f32, values_ptr="*" + io, starts_ptr=rows, lens_ptr=rows, phases_ptr=rows,
            w_ptr=f32, u_ptr=f32, within_ptr=f32, cum_ptr=f32, min_log_decay="fp32",
        )
        scan_types = dict(
            keys_ptr=f32, w_ptr=f32, u_ptr=f32, within_ptr=f32, cum_ptr=f32, state_ptr=f32, starts_ptr=rows,
            lens_ptr=rows, phases_ptr=rows, slots_ptr=rows, keep_ptr=rows, out_ptr="*" + io, stride_state="i64",
        )
        for build in gdn_chunk.GDN_CHUNK_BUILDS:
            block_v, prep_warps, scan_warps, precision, scan_stages = build
            try:
                prep = shared(gdn_chunk._gdn_chunk_prep_kernel, prep_types,
                              dict(SIZES, BLOCK_V=SIZES["VD"], PRECISION=precision), prep_warps, 1)
                scan = shared(gdn_chunk._gdn_chunk_scan_kernel, scan_types,
                              dict(SIZES, BLOCK_V=block_v, PRECISION=precision), scan_warps, scan_stages)
                ok = max(prep, scan) <= gdn_chunk.SM80_SHARED_LIMIT
                detail = f"prep {prep} B, scan {scan} B"
            except Exception as exc:  # a build that does not compile at all
                ok, detail = False, f"{type(exc).__name__}: {str(exc)[:200]}"
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {build} values {io}: {detail}", flush=True)
    total = 2 * len(gdn_chunk.GDN_CHUNK_BUILDS)
    print(f"{total - failed} fit, {failed} do not (limit {gdn_chunk.SM80_SHARED_LIMIT} B)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
