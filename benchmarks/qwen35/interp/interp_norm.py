"""The scaled RMSNorm kernels under TRITON_INTERPRET=1 on the CPU, against their references.

Runs in the image of interp_gdn.py:

  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_norm.py

The kernels alone (rows and heads of rows, widths that are and are not powers
of two, inputs that are views into wider tensors, the fused add) and a toy
checkpoint's paged path with them switched in. The interpreter truncates fp32
to bf16 where the GPU rounds to nearest, so half-precision cases are held to
the size of the tensor, not element by element.
"""

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/tests/unit")

from tiny_qwen35 import TINY, PagedDriver, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import scaled_rmsnorm as SR  # noqa: E402

assert SR.TRITON_AVAILABLE, "triton not importable"
# The wrappers take the kernels on CUDA only; here the interpreter takes CPU tensors.
SR.scaled_rms_norm_available = lambda x: True
results = []
torch.manual_seed(0)


def close(name, got, want, half):
    want = want.float()
    err = (got.float() - want).abs()
    if half:
        ok = bool(err.max() <= 0.02 * want.abs().max() and err.mean() <= 0.01 * want.abs().mean())
    else:
        ok = bool((err <= 1e-5 + 1e-5 * want.abs()).all())
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: max err {float(err.max()):.3g}, mean {float(err.mean()):.3g}", flush=True)


for dtype in (torch.float32, torch.bfloat16, torch.float16):
    half = dtype != torch.float32
    for rows, cols in ((1, 4096), (5, 256), (3, 100), (2, 32)):
        scale = 1 + 0.3 * torch.randn(cols)
        x = (torch.randn(rows, cols) * 3).to(dtype)
        close(f"norm {rows}x{cols} {dtype}", SR.scaled_rms_norm(x, scale, 1e-6, True),
              SR.scaled_rms_norm_reference(x, scale, 1e-6), half)
        # Rows of a wider tensor, as a slice of a projection's output is.
        wide = (torch.randn(rows, cols + 37) * 3).to(dtype)
        residual = torch.randn(rows, cols).to(dtype)
        got = SR.add_scaled_rms_norm(wide[:, 5 : 5 + cols], residual, scale, 1e-6, True)
        want = SR.add_scaled_rms_norm_reference(wide[:, 5 : 5 + cols], residual, scale, 1e-6)
        close(f"add+norm {rows}x{cols} {dtype}: norm", got[0], want[0], half)
        close(f"add+norm {rows}x{cols} {dtype}: sum", got[1], want[1], half)
    # The attention's per-head norms: queries are every other half of
    # [rows, heads, 2 * dim], keys the heads of a slice.
    rows, heads, dim = 3, 4, 16
    scale = 1 + 0.3 * torch.randn(dim)
    proj = torch.randn(rows, 2 * heads * dim + 2 * dim + 9).to(dtype)
    query = proj[:, : 2 * heads * dim].reshape(rows, heads, 2 * dim).chunk(2, dim=-1)[0]
    key = proj[:, 2 * heads * dim : 2 * heads * dim + 2 * dim].reshape(rows, 2, dim)
    assert not query.is_contiguous()
    for name, x in (("queries", query), ("keys", key)):
        close(f"norm of {name} in place {dtype}", SR.scaled_rms_norm(x, scale, 1e-6, True),
              SR.scaled_rms_norm_reference(x, scale, 1e-6), half)

with tempfile.TemporaryDirectory() as tmp:
    write_toy_checkpoint(Path(tmp) / "toy")
    model = qwen35.NanoQwen35ForCausalLM.from_pretrained(Path(tmp) / "toy", device="cpu", dtype="float32")
vocab = TINY["vocab_size"]
prompts = [[(7 * i + 3 * s + 1) % vocab for i in range(n)] for s, n in enumerate((14, 9, 12))]
logits = {}
for backend in ("torch", "triton"):
    model.norm_backend = backend
    driver = PagedDriver(model, num_blocks=32, num_state_slots=3)
    parts = [driver.step([(2, prompts[0][:8]), (0, prompts[1][:5])])]
    parts.append(driver.step([(2, prompts[0][8:9]), (0, prompts[1][5:6]), (1, prompts[2])]))
    parts += [driver.step([(2, [prompts[0][9 + step]]), (0, [prompts[1][6 + step]])], all_logits=False) for step in range(3)]
    logits[backend] = torch.cat(parts)
close("model: prefill, mixed and decode steps, norm kernels against reference", logits["triton"], logits["torch"], False)

failed = [name for name, ok in results if not ok]
print(f"{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
