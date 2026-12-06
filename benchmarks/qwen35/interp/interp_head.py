"""kernels/two_stage_head.py (Qwen3.5's two-stage lm_head, K5) under TRITON_INTERPRET=1 on the CPU.

  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_head.py

The interpreter's bf16 tl.dot is wrong (run s16), so the kernels run in fp16 (16-bit inputs, fp32
sums, like bf16 on the GPU) and fp32. Cases: the load-time check (check_two_stage_head: 16, 1 and 5
rows, greedy and with a sampled row) at hidden sizes that are and are not multiples of the launches'
K blocks; the kernels' candidates against the PyTorch path's and their logits bit for bit against
kernels/linear.py's GEMV run the same way; rows with more candidates than the capacity, a NaN row,
calls of different row counts one after another (the counters each launch resets for the next);
and a toy checkpoint through the engine with the kernels on, against the static path's greedy
tokens. It catches indexing, masking and bookkeeping bugs before a GPU run; it says nothing about
speed, nor about the GPU's tensor-core sums (the GPU tests check those).
"""

import importlib
import sys
import tempfile
import traceback
from pathlib import Path

import torch

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/tests/unit")

from tiny_qwen35 import write_toy_checkpoint  # noqa: E402

from serving.nano_vllm.kernels.two_stage_head import TwoStageHead, check_inputs, check_two_stage_head  # noqa: E402

linear = importlib.import_module("serving.nano_vllm.kernels.linear")
results = []


def report(name, ok, detail=""):
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name} {detail}", flush=True)


def head_weight(vocab, hidden, dtype, seed=0):
    generator = torch.Generator().manual_seed(seed)
    scale = torch.rand(vocab, 1, generator=generator) * 0.05 + 0.005
    return (torch.randn(vocab, hidden, generator=generator) * scale).to(dtype)


def gemv(weight):
    """The bf16 head as the model runs it on CUDA: the Triton GEMV, one split."""
    return lambda x: linear._gemv_triton(x, weight, 1, linear.GEMV_CONFIG)


def bits(t):
    return t.contiguous().view({2: torch.int16, 4: torch.int32}[t.element_size()])


def check_case(vocab, hidden, dtype, capacity=256):
    weight = head_weight(vocab, hidden, dtype)
    head = TwoStageHead(weight, capacity=capacity, kernels=True)
    failure = check_two_stage_head(head, gemv(weight))
    report(f"check vocab={vocab} hidden={hidden} {dtype} capacity={capacity}", failure is None, failure or "")


def candidates_case(vocab, hidden, dtype, rows=16):
    """The kernels' candidates are the PyTorch path's, up to rows within the
    bounds' roundings of the floor; their logits are the GEMV's bit for bit."""
    weight = head_weight(vocab, hidden, dtype, seed=1)
    head = TwoStageHead(weight, kernels=True)
    full = gemv(weight)
    x = check_inputs(weight, rows, 9)
    temperature = torch.zeros(16)
    logits = head(x, temperature, full)
    counts = head.count[:rows].tolist()
    kept = logits != float("-inf")
    expected = full(x)
    same_bits = torch.equal(bits(logits[kept]), bits(expected[kept]))
    same_argmax = torch.equal(logits.float().argmax(-1), expected.float().argmax(-1))
    reference = head.keep(x)
    differ = int((kept != reference).sum())
    ok = same_bits and same_argmax and kept.sum(-1).tolist() == counts and differ <= rows
    report(f"candidates vocab={vocab} hidden={hidden} {dtype}", ok,
           f"(counts {counts}, rows differing from the PyTorch path's {differ})")


def overflow_case(dtype):
    """A hundred tied rows with a capacity of 64: that row gets every logit,
    as do the others of its call; a NaN row too."""
    weight = head_weight(400, 256, dtype)
    weight[100:200] = weight[7]
    head = TwoStageHead(weight, capacity=64, kernels=True)
    full = gemv(weight)
    temperature = torch.zeros(16)
    x = check_inputs(weight, 3, 2)
    x[1] = (weight[7].float() * 50).to(dtype)
    tied = torch.equal(bits(head(x, temperature, full)), bits(full(x)))
    x = check_inputs(weight, 3, 3)
    x[2, 5] = float("nan")
    logits, expected = head(x, temperature, full), full(x)
    nan = torch.equal(logits.isnan(), expected.isnan()) and torch.equal(
        bits(logits[:2]), bits(expected[:2])
    )
    after = check_two_stage_head(head, full)  # the counters are back to normal after both
    report(f"overflow {dtype}: tied rows, a NaN row, then the check", tied and nan and after is None,
           f"(tied {tied}, nan {nan}, after {after})")


def engine_case(async_scheduling, drafter=False):
    """A toy checkpoint (fp32 on the CPU) through the engine with the
    kernels switched in: greedy tokens equal the static path's."""
    from test_nano_vllm_qwen35_engine import _greedy, _prompts, _run
    import test_nano_vllm_qwen35_head as head_tests
    import test_nano_vllm_qwen35_spec as spec

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_toy_checkpoint(tmp / "toy")
        extra = dict(speculative_model=spec._drafter_path(tmp), num_speculative_tokens=3) if drafter else {}
        core = head_tests._core(
            tmp / "toy", lm_head_quant="two_stage", async_scheduling=async_scheduling, max_num_batched_tokens=8,
            **extra,
        )
        model = core.model
        model.head2.kernels = True  # what the model does on CUDA
        launches = []
        launch = model.head2._launch

        def counted(x, temperature):
            logits = launch(x, temperature)
            launches.append(model.head2.count[: x.shape[0]].tolist())
            return logits

        model.head2._launch = counted
        prompts = _prompts(4)
        expected = [_greedy(model, prompt, 16) for prompt in prompts]
        got = _run(core, prompts, 16, arrivals=[0, 0, 3, 7])
    report(f"engine async={async_scheduling} drafter={drafter}: tokens of the static path",
           got == expected and len(launches) > 0, f"(launches {len(launches)})")


CASES = [
    lambda: check_case(1000, 512, torch.float16),
    lambda: check_case(3001, 384, torch.float16),  # hidden not a multiple of the coarse launch's 256
    lambda: check_case(777, 320, torch.float16),  # nor of the GEMV's 128
    lambda: check_case(1000, 256, torch.float32),
    lambda: check_case(1000, 512, torch.float16, capacity=32),
    lambda: candidates_case(5000, 512, torch.float16),
    lambda: candidates_case(2048, 320, torch.float16, rows=5),
    lambda: overflow_case(torch.float16),
    lambda: overflow_case(torch.float32),
    lambda: engine_case(False),
    lambda: engine_case(True),
    lambda: engine_case(False, drafter=True),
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
