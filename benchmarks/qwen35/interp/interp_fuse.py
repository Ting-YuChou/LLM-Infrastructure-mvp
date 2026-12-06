"""The attention layer's small kernels and the dense rows kernel under TRITON_INTERPRET=1 on the CPU.

Runs in the image of interp_gdn.py:

  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_fuse.py

kernels/gated_attention.py's two kernels and kernels/dense_rows.py's against
their references (the 9B model's sizes, a toy's, sizes that are not powers of
two, projections wider than the layer's), a toy checkpoint's paged path
with the attention kernels switched in, and kernels/paged_attention.py's
prefill kernel at the 9B model's heads with other tiles than its own (the
check qwen35.py makes of ATTENTION_PREFILL_CONFIGS' entries at load; the
interpreter has no warps, so this covers the tiles' arithmetic only). The interpreter truncates fp32 to bf16
where the GPU rounds to nearest, so half-precision cases are held to the size
of the tensor, not element by element.
"""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/tests/unit")

from tiny_qwen35 import TINY, PagedDriver, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import dense_rows as DR  # noqa: E402
from serving.nano_vllm.kernels import gated_attention as GA  # noqa: E402
from serving.nano_vllm.kernels import paged_attention as PA  # noqa: E402
from serving.nano_vllm.kernels import rope_cos_sin  # noqa: E402

assert GA.TRITON_AVAILABLE and DR.TRITON_AVAILABLE, "triton not importable"
# The wrappers take the kernels on CUDA only; here the interpreter takes CPU tensors.
GA.gated_attention_available = lambda proj, head_dim: True
DR.dense_rows_available = lambda x: True
results = []
torch.manual_seed(0)


def close(name, got, want, half):
    want = want.float()
    err = (got.float() - want).abs()
    if half:
        ok = bool(err.max() <= 0.03 * want.abs().max() and err.mean() <= 0.01 * want.abs().mean())
    else:
        ok = bool((err <= 1e-5 + 1e-5 * want.abs()).all())
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: max err {float(err.max()):.3g}, mean {float(err.mean()):.3g}", flush=True)


def same(name, got, want):
    ok = torch.equal(got, want)
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: bit-equal {ok}", flush=True)


# heads, kv heads, head dim, rotary: the 9B model's, the toy's, sizes that are not powers of two.
SIZES = ((16, 4, 256, 64), (4, 2, 16, 4), (3, 1, 24, 8), (2, 2, 20, 20))
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    half = dtype != torch.float32
    for heads, kv_heads, dim, rotary in SIZES:
        for tokens, extra in ((1, 0), (5, 7)):
            label = f"{heads}/{kv_heads} x {dim} (rotary {rotary}), {tokens} tokens, {dtype}"
            proj = (torch.randn(tokens, (2 * heads + 2 * kv_heads) * dim + extra) * 2).to(dtype)
            scales = (1 + 0.3 * torch.randn(2, dim)).contiguous()
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rotary, 2, dtype=torch.float32) / rotary))
            cos, sin = rope_cos_sin(inv_freq, 48, dtype)
            positions = torch.randperm(48)[:tokens]
            slots = torch.randperm(20)[:tokens]
            caches = [torch.zeros(5, 4, kv_heads, dim, dtype=dtype) for _ in range(4)]
            want = GA.qk_norm_rope_reference(proj, scales, cos, sin, positions, slots, caches[0], caches[1], heads, 1e-6)
            got = GA.qk_norm_rope(proj, scales, cos, sin, positions, slots, caches[2], caches[3], heads, 1e-6, True)
            close(f"queries {label}", got, want, half)
            close(f"keys in the cache {label}", caches[2], caches[0], half)
            same(f"values in the cache {label}", caches[3], caches[1])
            attn = torch.randn(tokens, heads, dim).to(dtype)
            close(f"gate {label}", GA.sigmoid_gate(attn, proj, True), GA.sigmoid_gate_reference(attn, proj), half)
    # rows, outputs, inputs: the 9B model's gate rows, the packed toy's, sizes off the blocks,
    # rows enough for the default's wider programs.
    for rows, n, k in ((1, 64, 4096), (5, 64, 4096), (3, 8, 128), (2, 20, 1000), (4, 16, 1024), (17, 7, 128)):
        weight = (torch.randn(n, k) * 0.05).to(dtype)
        x = torch.randn(rows, k).to(dtype)
        out = torch.full((rows, n + 6), 3.0, dtype=dtype)
        for blocks in (None, (16, 512), (4, 1024), (2, 4096, 8)):
            out = torch.full((rows, n + 6), 3.0, dtype=dtype)
            DR.dense_rows(x, weight, out[:, 6:], True, blocks=blocks)
            label = f"dense rows {rows} x {n} of {k} {dtype}, blocks {blocks or 'default'}"
            close(label, out[:, 6:], F.linear(x.float(), weight.float()), half)
            same(f"{label}: columns before them", out[:, :6], torch.full((rows, 6), 3.0, dtype=dtype))

with tempfile.TemporaryDirectory() as tmp:
    write_toy_checkpoint(Path(tmp) / "toy")
    model = qwen35.NanoQwen35ForCausalLM.from_pretrained(Path(tmp) / "toy", device="cpu", dtype="float32")
vocab = TINY["vocab_size"]
prompts = [[(7 * i + 3 * s + 1) % vocab for i in range(n)] for s, n in enumerate((14, 9, 12))]
logits, caches = {}, {}
for fused in (frozenset(), frozenset({"attention"})):
    model.fused = fused
    driver = PagedDriver(model, num_blocks=32, num_state_slots=3)
    parts = [driver.step([(2, prompts[0][:8]), (0, prompts[1][:5])])]
    parts.append(driver.step([(2, prompts[0][8:9]), (0, prompts[1][5:6]), (1, prompts[2])]))
    parts += [driver.step([(2, [prompts[0][9 + step]]), (0, [prompts[1][6 + step]])], all_logits=False) for step in range(3)]
    logits[bool(fused)] = torch.cat(parts)
    caches[bool(fused)] = driver.cache
close("model: prefill, mixed and decode steps, attention kernels against reference", logits[True], logits[False], False)
for layer in range(model.num_kv_layers):
    close(f"model: keys of attention layer {layer}", caches[True].keys[layer], caches[False].keys[layer], False)
    close(f"model: values of attention layer {layer}", caches[True].values[layer], caches[False].values[layer], False)



def interpreted_prefill(
    query, key_cache, value_cache, block_tables, cu_seqlens_q, context_lens, query_lens, context_lens_host, scale,
    use_triton=False, config=None, out=None,
):
    """paged_prefill_attention's kernel on CPU tensors (the wrapper takes it on CUDA only)."""
    return PA._paged_prefill_attention_triton(
        query, key_cache, value_cache, block_tables, cu_seqlens_q, context_lens, max(query_lens), scale,
        config or PA.PREFILL_CONFIG, out,
    )


qwen35.paged_prefill_attention = interpreted_prefill
heads_9b = SimpleNamespace(num_attention_heads=16, num_key_value_heads=4, head_dim=256)
tiles = [None, *({"block_m": m, "block_n": n, "num_warps": 4, "num_stages": 2}
                 for m, n in ((16, 32), (32, 16), (32, 32), (32, 64), (64, 16), (64, 32), (64, 64), (128, 64)))]
tiles += list(qwen35.ATTENTION_PREFILL_CONFIGS.values())
# Not bf16: the interpreter misreads this kernel's bf16 operands (its own tiles give 1e9 there too).
for dtype in (torch.float32, torch.float16):
    for launch in tiles:
        name = "the kernel's own" if launch is None else f"{launch['block_m']} x {launch['block_n']}"
        ok = qwen35.attention_prefill_matches(heads_9b, dtype, torch.device("cpu"), launch)
        results.append((f"prefill attention {name} {dtype}", ok))
        print(f"{'OK  ' if ok else 'FAIL'} prefill attention at the 9B heads, tiles {name}, {dtype}", flush=True)

failed = [name for name, ok in results if not ok]
print(f"{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
