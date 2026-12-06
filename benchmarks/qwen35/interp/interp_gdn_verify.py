"""kernels/gdn_verify.py (a speculative step's verify rows and commit) under TRITON_INTERPRET=1 on the CPU.

  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_gdn_verify.py

Three kinds of cases: the load-time check a model makes (qwen35.gdn_verify_kernels_match: two
cycles, a padding row on the null slot, commits of 1, 3 and 5 tokens) at several head sizes and
convolution widths in fp32 and bf16; the kernels against the references for every commit count of a
block, blocks shorter than the convolution's state among them; and a toy checkpoint through the engine
with a random DFlash drafter, the kernels switched in, against the static path's greedy tokens. Each
also with the split kernels (a program per sequence, value head and slice of value columns; Q4d), the
chunk kernels (the block's tokens at once; Q4e, heads of 16 or more for tl.dot) and the prep kernels
(each token's inputs once, then the walk in programs of a slice of columns; B1). It catches
indexing, masking and formula bugs before a GPU run; it says nothing about speed.
"""

import sys
import tempfile
import traceback
from pathlib import Path

import torch

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/tests/unit")

from tiny_qwen35 import gdn_config, gdn_decode_inputs, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import gdn_verify  # noqa: E402

results = []


def report(name, ok, detail=""):
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name} {detail}", flush=True)


def kind(chunk, prep):
    return " chunk" if chunk else " prep" if prep else ""


def check_case(key_heads, repeat, key_dim, value_dim, taps, dtype, split=0, chunk=False, prep=False):
    cfg = gdn_config(key_heads, repeat, key_dim, value_dim, taps)
    ok = qwen35.gdn_verify_kernels_match(cfg, dtype, torch.device("cpu"), 4, split, chunk, prep)
    report(f"check heads={key_heads}x{repeat} dims={key_dim}/{value_dim} taps={taps} {dtype} split={split}"
           f"{kind(chunk, prep)}", ok)


def counts_case(block, taps, dtype=torch.float32, split=0, chunk=False, dims=8, prep=False):
    """Every count 1..block in one commit (a row each), from slots in no
    particular order: states and convolution states against the reference."""
    cfg = gdn_config(2, 2, dims, dims, taps)
    rows = block
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(cfg, rows + 1, dtype)
    slots = torch.randperm(rows + 1, generator=torch.Generator().manual_seed(3))[:rows]
    heads = cfg.linear_num_value_heads
    proj = torch.randn(rows * block, cfg.conv_dim + cfg.value_dim + 2 * heads, generator=torch.Generator().manual_seed(4))
    proj[:, -heads:] *= 3
    proj = proj.to(dtype)
    saved = torch.empty(rows * block, cfg.conv_dim + 2 * heads, dtype=dtype)
    kernel_conv, kernel_state = conv.clone(), state.clone()
    gdn_verify.gdn_verify(
        proj, kernel_conv, kernel_state, slots, conv_weight, a_log, dt_bias, norm_weight, 1e-6, saved, split=split,
        chunk=chunk, prep=prep,
    )
    counts = torch.arange(1, block + 1)
    qwen35.gdn_commit_reference(cfg, saved, counts, conv, state, slots, conv_weight, a_log, dt_bias)
    gdn_verify.gdn_commit(
        saved, counts, kernel_conv, kernel_state, slots, conv_weight, a_log, dt_bias, split=split, chunk=chunk,
        prep=prep,
    )
    conv_ok = torch.equal(kernel_conv, conv)
    err = (kernel_state - state).abs().max().item()
    report(f"commit counts 1..{block} taps={taps} dims={dims} {dtype} split={split}{kind(chunk, prep)}",
           conv_ok and err <= 1e-5, f"(conv equal {conv_ok}, state err {err:.3g})")


def engine_case(async_scheduling, splits=(), dims=8):
    """The engine with a random drafter, verify rows and commits through the
    kernels: greedy tokens equal the static path's."""
    from test_nano_vllm_qwen35_engine import _greedy, _prompts, _run
    import test_nano_vllm_qwen35_spec as spec

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_toy_checkpoint(tmp / "toy", linear_key_head_dim=dims, linear_value_head_dim=dims)
        core = spec._core(
            tmp / "toy", scheduling="mixed", async_scheduling=async_scheduling, max_num_batched_tokens=8,
            speculative_model=spec._drafter_path(tmp), num_speculative_tokens=3,
        )
        model = core.model
        model.gdn_verify_warps = 4  # what prepare_speculation sets on CUDA once the check passes
        # Both tables: on the CPU every step is eager (no CUDA graphs).
        model.gdn_verify_splits = model.gdn_verify_splits_eager = splits
        calls = {"verify": 0, "commit": 0, "verify_split": 0, "commit_split": 0}
        verify, commit = gdn_verify.gdn_verify, gdn_verify.gdn_commit

        def count(name, fn):
            def wrapped(*args, **kwargs):
                calls[name] += 1
                calls[name + "_split"] += (
                    kwargs.get("split", 0) > 0 or kwargs.get("chunk", False) or kwargs.get("prep", False)
                )
                return fn(*args, **kwargs)
            return wrapped

        qwen35.gdn_verify, qwen35.gdn_commit = count("verify", verify), count("commit", commit)
        try:
            prompts = _prompts(4)
            expected = [_greedy(model, prompt, 16) for prompt in prompts]
            got = _run(core, prompts, 16, arrivals=[0, 0, 3, 7])
        finally:
            qwen35.gdn_verify, qwen35.gdn_commit = verify, commit
    report(f"engine async={async_scheduling} splits={splits}: tokens of the static path",
           got == expected and calls["verify"] > 0 and (calls["commit_split"] > 0) == bool(splits),
           f"(kernel calls {calls})")


CASES = [
    lambda: check_case(2, 2, 8, 8, 4, torch.float32),
    lambda: check_case(2, 2, 8, 8, 4, torch.bfloat16),
    lambda: check_case(1, 4, 16, 8, 4, torch.float32),
    lambda: check_case(2, 1, 8, 16, 2, torch.float32),
    lambda: check_case(4, 2, 32, 32, 4, torch.bfloat16),
    lambda: counts_case(5, 4),
    lambda: counts_case(2, 4),  # a block shorter than the convolution's state
    lambda: counts_case(6, 3),
    lambda: engine_case(False),
    lambda: engine_case(True),
    # The split kernels (columns below the value head's width).
    lambda: check_case(2, 2, 8, 8, 4, torch.float32, split=4),
    lambda: check_case(2, 2, 8, 8, 4, torch.bfloat16, split=2),
    lambda: check_case(1, 4, 16, 8, 4, torch.float32, split=4),
    lambda: check_case(2, 1, 8, 16, 2, torch.float32, split=8),
    lambda: check_case(4, 2, 32, 32, 4, torch.bfloat16, split=8),
    lambda: counts_case(5, 4, split=4),
    lambda: counts_case(2, 4, split=2),
    lambda: counts_case(6, 3, split=4),
    lambda: engine_case(False, splits=(qwen35.VerifySplit(2, 4),)),  # split up to two sequences, whole heads past
    lambda: engine_case(True, splits=(qwen35.VerifySplit(8, 2),)),
    # The chunk kernels: whole heads (0) and slices of 16 columns; blocks of 5 (PAD 16) and 17 (PAD 32).
    lambda: check_case(2, 2, 16, 16, 4, torch.float32, chunk=True),
    lambda: check_case(2, 2, 16, 16, 4, torch.bfloat16, chunk=True),
    lambda: check_case(1, 2, 16, 32, 4, torch.float32, split=16, chunk=True),
    lambda: check_case(2, 1, 32, 16, 2, torch.float32, chunk=True),
    lambda: check_case(2, 2, 16, 24, 3, torch.float32, chunk=True),  # a value head of 24 in 32 columns
    lambda: counts_case(5, 4, chunk=True, dims=16),
    lambda: counts_case(2, 4, chunk=True, dims=16),
    lambda: counts_case(16, 4, chunk=True, dims=16),
    lambda: counts_case(17, 3, chunk=True, dims=16),
    lambda: engine_case(False, splits=(qwen35.VerifySplit(2, 16, True), qwen35.VerifySplit(64, 16, True, 8)), dims=16),
    lambda: engine_case(True, splits=(qwen35.VerifySplit(8, 16, True),), dims=16),
    # The prep kernels: whole heads (0, or columns of the head's width) and slices of 2 to 8 columns.
    lambda: check_case(2, 2, 8, 8, 4, torch.float32, prep=True),
    lambda: check_case(2, 2, 8, 8, 4, torch.bfloat16, split=4, prep=True),
    lambda: check_case(1, 4, 16, 8, 4, torch.float32, split=2, prep=True),
    lambda: check_case(2, 1, 8, 16, 2, torch.float32, split=8, prep=True),
    lambda: check_case(4, 2, 32, 32, 4, torch.bfloat16, split=8, prep=True),
    lambda: check_case(2, 2, 16, 24, 3, torch.float32, prep=True),  # a value head of 24 in 32 columns
    lambda: counts_case(5, 4, prep=True),
    lambda: counts_case(2, 4, split=2, prep=True),  # a block shorter than the convolution's state
    lambda: counts_case(6, 3, split=4, prep=True),
    lambda: engine_case(False, splits=(qwen35.VerifySplit(8, 4, prep=True),)),
    lambda: engine_case(True, splits=(qwen35.VerifySplit(2, 2, prep=True), qwen35.VerifySplit(8, 8, prep=True))),
]

for case in CASES:
    try:
        case()
    except Exception:
        traceback.print_exc()
        results.append(("exception", False))

failed = [name for name, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
