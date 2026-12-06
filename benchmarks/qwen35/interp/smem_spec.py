"""The kernels of a Qwen3.5 speculative step compiled for the A100 (sm_80) without a GPU.

  docker run --rm -e TRITON_INTERPRET=0 -v "$PWD":/repo:ro -w /repo nano-q35-interp \
      python benchmarks/qwen35/interp/smem_spec.py

kernels/gdn_verify.py's verify and commit kernels at the 9B model's sizes (16 key heads of 128, two
value heads each, a kernel of 4) for blocks of 2, 8 and 16 tokens, their split versions (16, 32 and 64
value columns a program) with the gated norm and convolution shift launches, the chunk kernels (Q4e:
16, 32, 64 and 128 columns, blocks of 8 and 16 in 16 rows, 4 and 8 warps), and kernels/block_attention.py's
split kernel at the attention layers' sizes (head_dim 256, four query heads per kv head) for verify
blocks of 8 and 16, with each launch setting its tiers give (block_attention.BLOCK_CONFIGS): the
shared memory each asks (a launch on the A100 refuses past 166,912 bytes) and, from ptxas -v, the
registers a thread uses and the bytes it spills. Exit 1 when one does not fit.
"""

import inspect
import itertools
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, "/repo/src")

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from serving.nano_vllm.kernels import block_attention, gdn_verify  # noqa: E402
from serving.nano_vllm.kernels.gdn_chunk import SM80_SHARED_LIMIT  # noqa: E402

TARGET = GPUTarget("cuda", 80, 32)
# The chunk kernels' dot precisions to compile: gdn_verify.CHUNK_DOT, or Q35_CHUNK_DOTS (comma-separated).
CHUNK_DOTS = tuple(os.environ.get("Q35_CHUNK_DOTS", "").split(",")) if os.environ.get("Q35_CHUNK_DOTS") else (
    gdn_verify.CHUNK_DOT,
)
PTXAS = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")


def compile_kernel(kernel, types, constants, warps, stages=1):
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
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as handle:
        handle.write(compiled.asm["ptx"])
    info = subprocess.run(
        [PTXAS, "-v", "--gpu-name", "sm_80", handle.name, "-o", os.devnull], capture_output=True, text=True
    ).stderr
    registers = re.search(r"Used (\d+) registers", info)
    spills = re.search(r"(\d+) bytes spill stores", info)
    return compiled.metadata.shared, int(registers.group(1)) if registers else -1, int(spills.group(1)) if spills else -1


def main():
    failed = 0
    gdn_sizes = dict(KEY_HEADS=16, REPEAT=2, KD=128, VD=128, BLOCK_K=128, BLOCK_V=128, TAPS=4)
    verify_types = dict(
        proj_ptr="*bf16", conv_ptr="*bf16", state_ptr="*fp32", slots_ptr="*i64", weight_ptr="*bf16",
        a_log_ptr="*fp32", dt_bias_ptr="*fp32", norm_ptr="*bf16", out_ptr="*bf16", saved_ptr="*bf16",
        eps="fp32", l2_eps="fp32", query_scale="fp32",
    )
    commit_types = dict(
        saved_ptr="*bf16", counts_ptr="*i64", conv_ptr="*bf16", state_ptr="*fp32", slots_ptr="*i64",
        weight_ptr="*bf16", a_log_ptr="*fp32", dt_bias_ptr="*fp32", l2_eps="fp32",
    )
    for warps in (4, 2):
        for block in (2, 8, 16):
            for name, kernel, types in (
                ("verify", gdn_verify._gdn_verify_kernel, verify_types),
                ("commit", gdn_verify._gdn_commit_kernel, commit_types),
            ):
                try:
                    shared, registers, spills = compile_kernel(kernel, types, dict(gdn_sizes, BLOCK=block), warps)
                    ok = shared <= SM80_SHARED_LIMIT
                    detail = f"shared {shared} B, {registers} registers, {spills} B spilled"
                except Exception as exc:
                    ok, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
                failed += not ok
                print(f"{'ok  ' if ok else 'FAIL'} gdn {name} block {block} warps {warps}: {detail}", flush=True)

    # The split kernels (Q4d): a program per sequence, value head and COLUMNS value columns.
    split_sizes = {key: value for key, value in gdn_sizes.items() if key not in ("BLOCK_V",)}
    norm_types = dict(out_ptr="*bf16", proj_ptr="*bf16", norm_ptr="*bf16", eps="fp32")
    shift_types = dict(saved_ptr="*bf16", counts_ptr="*i64", conv_ptr="*bf16", slots_ptr="*i64")
    for warps in (4, 2):
        for columns in (16, 32, 64):
            for block in (2, 16):
                for name, kernel, types in (
                    ("verify split", gdn_verify._gdn_verify_split_kernel, verify_types),
                    ("commit split", gdn_verify._gdn_commit_split_kernel, commit_types),
                ):
                    try:
                        shared, registers, spills = compile_kernel(
                            kernel, types, dict(split_sizes, COLUMNS=columns, BLOCK=block), warps
                        )
                        ok = shared <= SM80_SHARED_LIMIT
                        detail = f"shared {shared} B, {registers} registers, {spills} B spilled"
                    except Exception as exc:
                        ok, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
                    failed += not ok
                    print(f"{'ok  ' if ok else 'FAIL'} gdn {name} columns {columns} block {block} warps {warps}: {detail}",
                          flush=True)
    # The chunk kernels (Q4e): the split's programs, the block's tokens at once.
    for dot, warps, columns, block in itertools.product(
        CHUNK_DOTS, (4, 8), (16, 32, 64, 128), (16,) if len(CHUNK_DOTS) > 1 else (8, 16)
    ):
        pad = max(16, triton.next_power_of_2(block))
        for name, kernel, types in (
            ("verify chunk", gdn_verify._gdn_verify_chunk_kernel, verify_types),
            ("commit chunk", gdn_verify._gdn_commit_chunk_kernel, commit_types),
        ):
            constants = dict(
                split_sizes, COLUMNS=columns, BLOCK=block, PAD=pad, SQUARINGS=pad.bit_length() - 2, DOT=dot
            )
            try:
                shared, registers, spills = compile_kernel(kernel, types, constants, warps)
                ok = shared <= SM80_SHARED_LIMIT
                detail = f"shared {shared} B, {registers} registers, {spills} B spilled"
            except Exception as exc:
                ok, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} gdn {name} {dot} columns {columns} block {block} warps {warps}: "
                  f"{detail}", flush=True)
    # The prep kernels (B1): each token's inputs once (a program per token and key head), then the
    # walk in programs of COLUMNS value columns, nothing but a KD x COLUMNS tile of the state held.
    prep_types = dict(verify_types, prep_ptr="*fp32")
    commit_prep_types = dict(commit_types, prep_ptr="*fp32")
    walk_types = dict(prep_ptr="*fp32", state_ptr="*fp32", slots_ptr="*i64", out_ptr="*bf16")
    commit_walk_types = dict(prep_ptr="*fp32", counts_ptr="*i64", state_ptr="*fp32", slots_ptr="*i64")
    for name, kernel, types in (
        ("verify prep", gdn_verify._gdn_verify_prep_kernel, prep_types),
        ("commit prep", gdn_verify._gdn_commit_prep_kernel, commit_prep_types),
    ):
        try:
            shared, registers, spills = compile_kernel(kernel, types, dict(gdn_sizes, BLOCK=16), gdn_verify.PREP_WARPS)
            ok = shared <= SM80_SHARED_LIMIT
            detail = f"shared {shared} B, {registers} registers, {spills} B spilled"
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} gdn {name} warps {gdn_verify.PREP_WARPS}: {detail}", flush=True)
    for warps, columns, block in itertools.product((2, 4, 8), (16, 32, 64, 128), (2, 6, 16)):
        for name, kernel, types in (
            ("verify walk", gdn_verify._gdn_verify_walk_kernel, walk_types),
            ("commit walk", gdn_verify._gdn_commit_walk_kernel, commit_walk_types),
        ):
            try:
                shared, registers, spills = compile_kernel(
                    kernel, types, dict(split_sizes, COLUMNS=columns, BLOCK=block), warps
                )
                ok = shared <= SM80_SHARED_LIMIT
                detail = f"shared {shared} B, {registers} registers, {spills} B spilled"
            except Exception as exc:
                ok, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} gdn {name} columns {columns} block {block} warps {warps}: {detail}",
                  flush=True)
    for name, kernel, types, constants, warps in (
        ("gated norm", gdn_verify._gdn_gated_norm_kernel, norm_types, dict(VD=128, BLOCK_V=128),
         gdn_verify.GATED_NORM_WARPS),
        ("conv shift", gdn_verify._gdn_conv_shift_kernel, shift_types,
         dict(CHANNELS=gdn_verify.CONV_SHIFT_CHANNELS, TAPS=4, BLOCK=16), gdn_verify.GATED_NORM_WARPS),
    ):
        try:
            shared, registers, spills = compile_kernel(kernel, types, constants, warps)
            ok = shared <= SM80_SHARED_LIMIT
            detail = f"shared {shared} B, {registers} registers, {spills} B spilled"
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} gdn {name} warps {warps}: {detail}", flush=True)

    attention_types = dict(
        q_ptr="*bf16", k_cache_ptr="*bf16", v_cache_ptr="*bf16", block_tables_ptr="*i32", context_lens_ptr="*i32",
        q_lens_ptr="*i32", out_ptr="*bf16", part_out_ptr="*fp32", part_lse_ptr="*fp32", k_scale_ptr="*fp32",
        v_scale_ptr="*fp32", scale_log2e="fp32",
    )
    group, head_dim = 4, 256
    for q_max in (8, 16):
        for smallest, config in block_attention.BLOCK_CONFIGS:
            block_r = max(16, triton.next_power_of_2(q_max * group))
            block_r = min(block_r, config.get("block_r", block_r))
            constants = dict(
                Q_MAX=q_max, GROUP=group, BLOCK_R=block_r, ROW_TILES=triton.cdiv(q_max * group, block_r),
                HEAD_DIM=head_dim, PAGE_SIZE=16, BLOCK_N=config["block_n"], NUM_SPLITS=2, CAUSAL=True, VARLEN=False,
                INPUT_PRECISION="tf32", KV_FP8=False,
            )
            try:
                shared, registers, spills = compile_kernel(
                    block_attention._paged_block_split_kernel, attention_types, constants, config["num_warps"],
                    config["num_stages"],
                )
                ok = shared <= SM80_SHARED_LIMIT
                detail = f"shared {shared} B, {registers} registers, {spills} B spilled"
            except Exception as exc:
                ok, detail = False, f"{type(exc).__name__}: {str(exc)[:300]}"
            failed += not ok
            print(
                f"{'ok  ' if ok else 'FAIL'} block attention head 256 q_max {q_max} from {smallest} sequences "
                f"(block_r {block_r}, block_n {config['block_n']}): {detail}", flush=True,
            )
    print(f"{failed} do not fit (limit {SM80_SHARED_LIMIT} B)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
