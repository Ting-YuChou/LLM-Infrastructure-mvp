"""kernels/kv_pairs.py compiled for the A100 (sm_80) without a GPU, next to the bf16 and fp8.py kernels it replaces.

  docker run --rm -e TRITON_INTERPRET=0 -v "$PWD":/repo:ro -w /repo nano-q35-interp \
      python benchmarks/qwen35/interp/smem_kv8.py [--sass] [--sweep]

Every launch Qwen3.5-9B makes of them (256-wide heads, 16 query heads over 4 kv heads): shared memory, registers,
spills, blocks an SM holds, and the instructions of the loop over the context (the SASS loop with the most HMMAs).
A launch past sm_80's shared memory, a spill in a bf16 launch, or one that does not compile exits 1. ``--sass`` also
prints the loops' opcodes, ``--sweep`` other tiles (kbench_qwen35.py kv8's candidates).

The pointers and strides compile as 16-byte aligned, as they are at a launch (without that Triton copies the operands
through shared memory a byte at a time, and the numbers are of another kernel).
"""

import collections
import inspect
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, "/repo/src")

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from serving.nano_vllm.kernels import block_attention, gated_attention, kv_pairs, paged_attention  # noqa: E402

BIN = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
PTXAS, NVDISASM = os.path.join(BIN, "ptxas"), os.path.join(BIN, "nvdisasm")
SM80_SHARED_LIMIT = 166_912
SM_SHARED, BLOCK_RESERVED, SM_REGS, SM_WARPS, SM_BLOCKS = 167_936, 1_024, 65_536, 64, 32
HEAD_DIM, Q_HEADS, KV_HEADS, GROUP, PAGE = 256, 16, 4, 4, 16
A100_SMS = 108  # the split counts serving takes there (paged_attention.decode_splits)
SASS, SWEEP = "--sass" in sys.argv, "--sweep" in sys.argv

# Arguments that are not multiples of 16 at a launch (or are floats).
UNALIGNED = {"scale_log2e", "score_factor", "out_factor", "eps", "max_code", "stride_lh", "stride_sb", "stride_st",
             "stride_scale_slot"}


def argument_types(io, cache="*u8"):
    return dict(
        q_ptr="*" + io, k_ptr="*u16", v_ptr="*u16", k_cache_ptr=cache, v_cache_ptr=cache, block_tables_ptr="*i32",
        context_lens_ptr="*i32", q_lens_ptr="*i32", cu_seqlens_ptr="*i32", cu_seqlens_q_ptr="*i32", out_ptr="*" + io,
        part_out_ptr="*fp32", part_lse_ptr="*fp32", k_scale_ptr="*fp32", v_scale_ptr="*fp32", scale_log2e="fp32",
        score_factor="fp32", out_factor="fp32", proj_ptr="*" + io, scale_ptr="*fp32", cos_ptr="*" + io,
        sin_ptr="*" + io, positions_ptr="*i64", slots_ptr="*i64", query_ptr="*" + io, key_ptr=cache, value_ptr=cache,
        eps="fp32", max_code="fp32",
    )


def compile_kernel(kernel, types, constants, warps, stages):
    """(shared memory, registers, spilled bytes, SASS) of one launch."""
    signature, constexprs, attrs = {}, {}, {}
    for i, name in enumerate(inspect.signature(kernel.fn).parameters):
        if name in constants:
            signature[name] = "constexpr"
            constexprs[(i,)] = constants[name]
        else:
            signature[name] = types.get(name, "i32")
            if name not in UNALIGNED:
                attrs[(i,)] = [["tt.divisibility", 16]]
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs, attrs), target=GPUTarget("cuda", 80, 32),
        options={"num_warps": warps, "num_stages": stages},
    )
    with tempfile.TemporaryDirectory() as folder:
        ptx, cubin = os.path.join(folder, "kernel.ptx"), os.path.join(folder, "kernel.cubin")
        with open(ptx, "w") as handle:
            handle.write(compiled.asm["ptx"])
        done = subprocess.run([PTXAS, "-v", "--gpu-name", "sm_80", ptx, "-o", cubin], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr[-500:])
        sass = subprocess.run([NVDISASM, "-c", cubin], capture_output=True, text=True).stdout
    registers = int(re.findall(r"Used (\d+) registers", done.stderr)[-1])
    spills = re.findall(r"(\d+) bytes spill stores", done.stderr)
    return compiled.metadata.shared, registers, int(spills[-1]) if spills else 0, sass


def opcode(instruction):
    instruction = re.sub(r"^@!?U?P\w+\s+", "", instruction)
    return instruction.split()[0].split(".")[0]


def context_loop(sass):
    """The opcodes of the backward branch's range with the most tensor-core instructions (None: no loop)."""
    labels, instructions = {}, []
    for line in sass.splitlines():
        label = re.match(r"\s*\.(L_x_\d+):", line)
        if label:
            labels[label.group(1)] = len(instructions)
            continue
        found = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*?);", line)
        if found:
            instructions.append(found.group(2).strip())
    best = None
    for i, instruction in enumerate(instructions):
        target = re.search(r"\bBRA\b.*?`\(\.(L_x_\d+)\)", instruction)
        if target and labels.get(target.group(1), i + 1) <= i:
            body = [opcode(x) for x in instructions[labels[target.group(1)] : i + 1]]
            mma = sum(x in ("HMMA", "IMMA") for x in body)
            if mma and (best is None or mma > best[0] or (mma == best[0] and len(body) < len(best[1]))):
                best = (mma, body)
    return best[1] if best else None


def blocks_per_sm(shared, registers, warps):
    per_warp = -(-(-(-registers // 8) * 8 * 32) // 256) * 256
    return min(SM_SHARED // (shared + BLOCK_RESERVED), SM_REGS // per_warp // warps, SM_WARPS // warps, SM_BLOCKS)


class Report:
    def __init__(self):
        self.failed = 0

    def __call__(self, label, kernel, types, constants, config, must_not_spill=False):
        warps, stages = config["num_warps"], config.get("num_stages", 1)
        try:
            shared, registers, spilled, sass = compile_kernel(kernel, types, constants, warps, stages)
        except Exception as exc:
            self.failed += 1
            print(f"FAIL {label}: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
            return
        ok = shared <= SM80_SHARED_LIMIT and not (must_not_spill and spilled)
        self.failed += not ok
        body = context_loop(sass)
        loop = f", loop {len(body)} instructions ({sum(x == 'HMMA' for x in body)} HMMA)" if body else ""
        print(
            f"{'ok  ' if ok else 'FAIL'} {label}: w{warps} s{stages}, shared {shared / 1024:.1f} KB, {registers} registers"
            f"{f', {spilled} B spilled' if spilled else ''}, {blocks_per_sm(shared, registers, warps)} blocks an SM{loop}",
            flush=True,
        )
        if body and SASS:
            print("       " + ", ".join(f"{op} {n}" for op, n in collections.Counter(body).most_common(16)), flush=True)


def precision(io):
    return "ieee" if io == "fp32" else "tf32"


def dtype_of(io):
    import torch

    return torch.float32 if io == "fp32" else torch.bfloat16


def pair_constants(io, codec, q_max, config, splits):
    block_r = min(max(16, kv_pairs.pow2(q_max * GROUP)), config.get("block_r", 1 << 30))  # as _split_attention
    return dict(
        Q_MAX=q_max, GROUP=GROUP, BLOCK_R=block_r, ROW_TILES=-(-(q_max * GROUP) // block_r), HALF_DIM=HEAD_DIM // 2,
        PAGE_SIZE=PAGE, BLOCK_N=config["block_n"], NUM_SPLITS=splits, INPUT_PRECISION=precision(io),
        INT8=codec == "int8", ROWS_FIRST=config.get("rows_first", False), SKIP_EMPTY=config.get("skip_empty", False),
    )


def tile(config):
    rows = f"r{config['block_r']} " if "block_r" in config else ""
    return f"{rows}n{config['block_n']}"


def decode(report, io):
    print(f"== decode, {io} queries")
    for codec in kv_pairs.KV_CODECS:
        for batch, _ in kv_pairs.PAIRS_DECODE_CONFIGS:
            config = kv_pairs.pairs_config(kv_pairs.PAIRS_DECODE_CONFIGS, batch, dtype_of(io))
            splits = paged_attention.decode_splits(batch, KV_HEADS, A100_SMS)
            report(f"{codec} pairs, {batch} sequences, {tile(config)}", kv_pairs._pairs_split_kernel, argument_types(io),
                   pair_constants(io, codec, 1, config, splits), config, io == "bf16")
    if io == "fp32":
        return
    for name, cache, tiers in (("bf16", "*bf16", paged_attention.DECODE_CONFIGS),
                               ("fp8.py", "*u8", paged_attention.DECODE_CONFIGS_FP8)):
        for (batch, config), splits in zip(tiers, (32, 8, 1)):
            report(f"{name}, {batch} sequences, {tile(config)}", paged_attention._paged_decode_split_kernel,
                   argument_types(io, cache),
                   dict(GROUP=GROUP, BLOCK_H=16, HEAD_DIM=HEAD_DIM, PAGE_SIZE=PAGE, BLOCK_N=config["block_n"],
                        NUM_SPLITS=splits, INPUT_PRECISION="tf32", KV_FP8=cache == "*u8"), config)


def verify(report, io):
    print(f"== verify, blocks of 16 (6 for an entry of one row tile), {io} queries")
    for codec in kv_pairs.KV_CODECS:
        for batch, _, entry in kv_pairs.PAIRS_VERIFY_CONFIGS:
            q_max = next(q for q in (16, 6) if kv_pairs.pairs_verify_config(batch, q * GROUP) is entry)
            config = kv_pairs.pairs_verify_config(batch, q_max * GROUP, dtype_of(io))
            for splits in (1, 8):
                report(f"{codec} pairs, {batch} sequences of {q_max}, {tile(config)}, {splits} splits",
                       kv_pairs._pairs_split_kernel, argument_types(io), pair_constants(io, codec, q_max, config, splits),
                       config, io == "bf16")
    if io == "bf16":
        for name, cache in (("bf16", "*bf16"), ("fp8.py", "*u8")):
            for _, _, config in kv_pairs.PAIRS_VERIFY_CONFIGS:
                constants = pair_constants(io, "fp8", 16, config, 8)
                for key in ("HALF_DIM", "INT8"):
                    constants.pop(key)
                report(f"{name}, {tile(config)}, 8 splits", block_attention._paged_block_split_kernel, argument_types(io, cache),
                       dict(constants, HEAD_DIM=HEAD_DIM, CAUSAL=True, VARLEN=False, KV_FP8=cache == "*u8", WINDOW=0), config)
    for splits in (2, 32):
        report(f"reduce, {splits} splits", block_attention._paged_block_reduce_kernel, argument_types(io),
               dict(GROUP=GROUP, GROUP_P2=GROUP, HEAD_DIM=HEAD_DIM, NUM_SPLITS=splits, SKIP_EMPTY=True),
               dict(num_warps=4, num_stages=1))


def prefill(report, io, config=None):
    config = config or kv_pairs.pairs_prefill_config(dtype_of(io))
    size = f"{config['block_m']} x {config['block_n']}"
    tiles = dict(GROUP=GROUP, PAGE_SIZE=PAGE, BLOCK_M=config["block_m"], BLOCK_N=config["block_n"],
                 INPUT_PRECISION=precision(io))
    for codec in kv_pairs.KV_CODECS:
        report(f"{codec} pairs, {size}", kv_pairs._pairs_prefill_kernel, argument_types(io),
               dict(tiles, HALF_DIM=HEAD_DIM // 2, INT8=codec == "int8"), config, io == "bf16" and not SWEEP)
    if io == "bf16":
        for name, cache in (("bf16", "*bf16"), ("fp8.py", "*u8")):
            report(f"{name}, {size}", paged_attention._paged_prefill_kernel, argument_types(io, cache),
                   dict(tiles, HEAD_DIM=HEAD_DIM, KV_FP8=cache == "*u8"), config)


def write(report, io):
    print(f"== the cache write, {io} model")
    one = dict(num_warps=4, num_stages=1)
    for codec in kv_pairs.KV_CODECS:
        report(f"{codec} pairs", kv_pairs._qk_norm_rope_pairs_kernel, argument_types(io, "*u16"),
               dict(Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS, HALF_DIM=HEAD_DIM // 2, ROTARY=64, BLOCK=HEAD_DIM // 2,
                    INT8=codec == "int8"), one, True)
    report("gated_attention", gated_attention._qk_norm_rope_kernel, argument_types(io, "*" + io),
           dict(Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS, D=HEAD_DIM, ROTARY=64, BLOCK=HEAD_DIM), one)


def sweep(report):
    print("== other tiles, bf16 queries")
    for codec in kv_pairs.KV_CODECS:
        for block_n, warps, stages in ((32, 4, 1), (32, 4, 2), (32, 4, 3), (64, 4, 1), (64, 4, 2), (64, 4, 3), (64, 8, 1),
                                       (128, 4, 2), (128, 4, 3), (128, 8, 2), (256, 8, 2)):
            config = dict(block_n=block_n, num_warps=warps, num_stages=stages)
            report(f"decode {codec} n{block_n}", kv_pairs._pairs_split_kernel, argument_types("bf16"),
                   pair_constants("bf16", codec, 1, config, 1), config)
        for block_r, block_n, warps, stages in ((16, 32, 4, 2), (16, 64, 4, 2), (32, 32, 4, 1), (32, 32, 4, 2), (32, 64, 4, 2),
                                                (64, 32, 4, 2), (64, 32, 8, 2), (64, 64, 8, 2)):
            config = dict(block_r=block_r, block_n=block_n, num_warps=warps, num_stages=stages, **kv_pairs._VERIFY_GRID)
            report(f"verify {codec} r{block_r} n{block_n}", kv_pairs._pairs_split_kernel, argument_types("bf16"),
                   pair_constants("bf16", codec, 16, config, 8), config)
    for block_m, block_n, warps, stages in ((32, 32, 4, 2), (64, 32, 4, 2), (64, 32, 8, 2), (64, 64, 8, 2), (128, 32, 8, 2)):
        prefill(report, "bf16", dict(block_m=block_m, block_n=block_n, num_warps=warps, num_stages=stages))


def main():
    report = Report()
    if SWEEP:
        sweep(report)
    else:
        for io in ("bf16", "fp32"):
            decode(report, io)
            verify(report, io)
            print(f"== prefill, {io} queries")
            prefill(report, io)
            write(report, io)
    print(f"{report.failed} failed" if report.failed else "all compile and fit")
    sys.exit(1 if report.failed else 0)


if __name__ == "__main__":
    main()
