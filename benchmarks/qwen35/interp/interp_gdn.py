"""The Gated DeltaNet decode kernel under TRITON_INTERPRET=1 on the CPU, against qwen35.py's reference.

macOS has no Triton wheel, so this runs in a linux container (the image of
benchmarks/phase1/interp plus pyyaml, safetensors and pytest):

  docker build -t nano-triton-interp benchmarks/phase1/interp
  docker build -t nano-q35-interp benchmarks/qwen35/interp
  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_gdn.py

Two kinds of cases: the kernel alone on random inputs over several steps
(shapes, dtypes, a row that starts its sequence on a slot full of NaN, padding
rows on one slot), and a toy checkpoint's paged path with the kernel switched
in after the check a model makes at load (decode rows beside a prefill row,
then decode-only steps; and batches whose prefill sequences go through the
chunked rule in padded groups, beside a decode row the kernel takes). It catches
indexing, masking and formula bugs before a GPU run; it says nothing about
speed.
"""

import sys
import tempfile
import traceback
from pathlib import Path

import torch

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/tests/unit")

from tiny_qwen35 import (  # noqa: E402
    TINY,
    PagedDriver,
    gdn_config,
    gdn_decode_inputs,
    gdn_decode_proj,
    gdn_decode_reference,
    grouped_prefill,
    write_toy_checkpoint,
)

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import gdn  # noqa: E402

assert gdn.TRITON_AVAILABLE, "triton not importable"
results = []


def close(name, got, want, tol, half=False):
    """Element by element within ``tol`` (absolute and relative). ``half``
    (bf16 and fp16 runs): against the size of the whole tensor instead, 6% of
    its largest value at worst and 2.5% of its mean on average. The
    interpreter truncates fp32 to bf16 where the GPU and PyTorch round to
    nearest, which alone doubles the rounding error against the reference;
    the GPU tests hold the kernel to the reference's own distance from fp32."""
    want = want.float()
    err = (got.float() - want).abs()
    if half:
        ok = bool(err.max() <= 0.06 * want.abs().max() and err.mean() <= 0.025 * want.abs().mean())
    else:
        ok = bool((err <= tol + tol * want.abs()).all())
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: max err {float(err.max()):.3g}, mean {float(err.mean()):.3g}", flush=True)


def kernel_case(key_heads, repeat, key_dim, value_dim, taps, dtype, rows=3, steps=3, padding=0):
    name = f"kernel heads={key_heads}x{repeat} dims={key_dim}/{value_dim} taps={taps} {dtype} rows={rows}+{padding}"
    cfg = gdn_config(key_heads, repeat, key_dim, value_dim, taps)
    num_slots = rows + 2
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(cfg, num_slots, dtype)
    kernel_conv, kernel_state = conv.clone(), state.clone()
    # Rows on slots in no particular order. The middle row starts its sequence
    # at the first step, on a slot whose old contents must not be read: NaN
    # for the kernel, zeros for the reference (which multiplies them by 0).
    slots = torch.randperm(num_slots, generator=torch.Generator().manual_seed(1))[:rows]
    start = rows // 2
    conv[slots[start]] = 0
    state[slots[start]] = 0
    kernel_conv[slots[start]] = float("nan")
    kernel_state[slots[start]] = float("nan")
    kernel_slots = torch.cat((slots, torch.full((padding,), num_slots)))
    for step in range(steps):
        positions = torch.full((rows,), 7 + step)
        positions[start] = step
        proj = gdn_decode_proj(cfg, rows + padding, dtype, seed=step)
        want = gdn_decode_reference(
            cfg, proj[:rows], conv, state, slots, positions, conv_weight, a_log, dt_bias, norm_weight, 1e-6
        )
        got = gdn.gdn_decode(
            proj, kernel_conv, kernel_state, kernel_slots,
            torch.cat((positions, torch.zeros(padding, dtype=torch.long))),
            conv_weight, a_log, dt_bias, norm_weight, 1e-6,
        )
        half = dtype != torch.float32
        close(f"{name} step {step} out", got[:rows], want, 2e-4, half)
        close(f"{name} step {step} state", kernel_state[:num_slots], state[:num_slots], 2e-4, half)
        close(f"{name} step {step} conv", kernel_conv[:num_slots], conv[:num_slots], 1e-6)


def model_case():
    """A toy checkpoint's paged path through the reference and through the
    kernel, on the same tokens: a prefill batch, decode rows beside a third
    sequence's prefill, then decode-only steps."""
    with tempfile.TemporaryDirectory() as tmp:
        write_toy_checkpoint(Path(tmp) / "toy")
        model = qwen35.NanoQwen35ForCausalLM.from_pretrained(Path(tmp) / "toy", device="cpu", dtype="float32")
    vocab = TINY["vocab_size"]
    prompts = [[(7 * i + 3 * s + 1) % vocab for i in range(n)] for s, n in enumerate((14, 9, 12))]
    # The check a model makes on CUDA before it uses the kernel, here on the
    # interpreter: the first candidate passes.
    model.gdn_warps = qwen35.verified_gdn_warps(model.config, model.dtype, model.device)
    results.append(("model: the load-time check takes the first build", model.gdn_warps == 4))
    print(f"{'OK  ' if model.gdn_warps == 4 else 'FAIL'} model: the load-time check chose {model.gdn_warps} warps", flush=True)
    logits = {}
    for backend in ("torch", "triton"):
        model.gdn_backend = backend
        driver = PagedDriver(model, num_blocks=32, num_state_slots=3)
        parts = [driver.step([(2, prompts[0][:8]), (0, prompts[1][:5])])]
        parts.append(driver.step([(2, prompts[0][8:9]), (0, prompts[1][5:6]), (1, prompts[2])]))
        for step in range(3):
            parts.append(driver.step([(2, [prompts[0][9 + step]]), (0, [prompts[1][6 + step]]), (1, [step + 2])]))
        logits[backend] = torch.cat(parts)
    close("model: prefill, mixed and decode steps, kernel against reference", logits["triton"], logits["torch"], 2e-4)


def grouped_case():
    """tiny_qwen35.GROUPED_PREFILL: prefill sequences in padded groups, with
    the kernel on the decode row beside them, against the same sequences one
    at a time through the reference operations."""
    with tempfile.TemporaryDirectory() as tmp:
        write_toy_checkpoint(Path(tmp) / "toy")
        model = qwen35.NanoQwen35ForCausalLM.from_pretrained(Path(tmp) / "toy", device="cpu", dtype="float32")
    model.gdn_warps = qwen35.verified_gdn_warps(model.config, model.dtype, model.device)
    model.gdn_backend, model.gdn_prefill_together = "torch", False
    _, _, want = grouped_prefill(model, TINY["vocab_size"])
    model.gdn_backend, model.gdn_prefill_together = "triton", True
    _, _, got = grouped_prefill(model, TINY["vocab_size"])
    for slot in want:
        close(f"model: grouped prefill, sequence {slot}", got[slot], want[slot], 2e-4)


def run(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Exception:
        traceback.print_exc()
        results.append((f"{fn.__name__}{args}", False))
        print(f"FAIL {fn.__name__}{args}: exception", flush=True)


for dtype in (torch.float32, torch.bfloat16, torch.float16):
    run(kernel_case, 2, 2, 8, 8, 4, dtype)
run(kernel_case, 2, 2, 32, 32, 4, torch.bfloat16)
run(kernel_case, 2, 2, 128, 128, 4, torch.float32, rows=2, steps=2)  # the 9B model's heads
run(kernel_case, 3, 1, 12, 20, 4, torch.float32)  # not powers of two; a value head per key head
run(kernel_case, 1, 3, 16, 8, 2, torch.float32)  # three value heads a key head; the shortest convolution
run(kernel_case, 2, 2, 8, 16, 3, torch.float32, rows=1, padding=3)  # padding rows share the null slot
run(model_case)
run(grouped_case)

failed = [name for name, ok in results if not ok]
print(f"{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
