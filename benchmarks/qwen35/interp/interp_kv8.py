"""kernels/kv_pairs.py (the 8-bit KV cache in code pairs) under TRITON_INTERPRET=1 on the CPU.

Runs in the image of interp_gdn.py:

  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_kv8.py

INTERP_ONLY=<text> (docker run -e) runs only the cases whose name holds it, e.g. "verify".

Both codecs, fp32 (the interpreter's bf16 tl.dot is wrong, benchmarks/phase1/interp/dot_check.py, and it runs no PTX:
the packed decode of bf16 queries is checked by tests/unit/test_nano_vllm_qwen35_kv8.py's emulation of its text and by
tests/gpu/test_nano_vllm_qwen35_kv8_gpu.py): the cache write, and the decode, verify and prefill kernels at Qwen3.5-9B's
heads and at narrower ones against the references, over shuffled blocks, with the split counts the A100 takes, with
splits past a context (skip_empty, the kernels' scratch buffers NaN) and with sequences without any context (padding);
and a toy checkpoint's batches (prompts, decode rows, verify rows, mixes of them) through the kernels.
"""

import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/tests/unit")

from tiny_qwen35 import write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import gated_attention as GA  # noqa: E402
from serving.nano_vllm.kernels import kv_pairs as KP  # noqa: E402
from serving.nano_vllm.kernels import paged_attention as PA  # noqa: E402
from serving.nano_vllm.kernels import rope_cos_sin  # noqa: E402

assert KP.TRITON_AVAILABLE, "triton not importable"
A100_SMS = 108
QWEN_9B = (16, 4, 256)
PAGE = 16
FP32 = torch.float32
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"{'OK  ' if ok else 'FAIL'} {name}{': ' if detail else ''}{detail}", flush=True)


def close(name, out, ref, seconds=0.0):
    err = (out.float() - ref.float()).abs()
    ok = bool((err <= 1e-4 + 1e-4 * ref.float().abs()).all())
    check(name, ok, f"max err {float(err.max()):.3g} ({seconds:.0f} s)")


def case(codec, ctxs, heads, rows, seed=0):
    """A pairs cache with each sequence's blocks at random ids (padding: the null block) and the queries."""
    torch.manual_seed(seed)
    qh, kvh, d = heads
    need = [-(-c // PAGE) for c in ctxs]
    blocks = sum(need) + 2
    k, v = torch.randn(blocks + 1, PAGE, kvh, d), torch.randn(blocks + 1, PAGE, kvh, d) * 3
    (kc, ks), (vc, vs) = KP.kv_pairs_quantize_reference(k, codec), KP.kv_pairs_quantize_reference(v, codec)
    ids = torch.randperm(blocks)[: sum(need)].tolist()
    table, start = [], 0
    for count in need:
        table.append(ids[start : start + count] + [blocks] * (max(max(need), 1) - count))
        start += count
    q = torch.randn(len(ctxs) * rows, qh, d)
    return q, kc, vc, ks, vs, torch.tensor(table, dtype=torch.int32), torch.tensor(ctxs, dtype=torch.int32)


REAL_EMPTY = torch.empty


def nan_empty(*args, **kwargs):
    """torch.empty with every floating tensor NaN: a partial result the split kernel never stored poisons the
    output wherever the reduce kernel reads it."""
    out = REAL_EMPTY(*args, **kwargs)
    if out.is_floating_point():
        out.fill_(float("nan"))
    return out


def split(kind, codec, heads, ctxs, q_max, splits=None, launch=None):
    """Decode rows (q_max 1) or verify rows, with the launch the module takes and ``launch`` over it."""
    batch = len(ctxs)
    q, kc, vc, ks, vs, t, lens = case(codec, ctxs, heads, q_max, seed=1)
    if q_max == 1:
        base = KP.pairs_config(KP.PAIRS_DECODE_CONFIGS, batch)
    else:
        base = KP.pairs_verify_config(batch, q_max * (heads[0] // heads[1]))
    config = {**base, **(launch or {})}
    if splits is None:
        splits = max(1, PA.decode_splits(batch, heads[1], A100_SMS) >> config.get("splits_shift", 0))
    scale = heads[2] ** -0.5
    start = time.perf_counter()
    torch.empty = nan_empty
    try:
        out = KP._split_attention(q, kc, vc, ks, vs, t, lens, q_max, scale, codec, splits, config, None)
    finally:
        torch.empty = REAL_EMPTY
    seconds = time.perf_counter() - start
    keys, values, tables = KP._dense(kc, vc, ks, vs, t, codec)
    ref = KP.paged_block_attention_reference(q, keys, values, tables, lens, None, q_max, scale, causal=True)
    tile = f"n{config['block_n']}" + (f" r{config['block_r']}" if "block_r" in config and q_max > 1 else "")
    name = f"{kind} {codec} heads={heads} b={batch} ctx {min(ctxs)}-{max(ctxs)} Q={q_max} S={splits} {tile}"
    close(name, out, ref, seconds)
    if q_max == 1:
        close(f"{name}: the decode reference's", out,
              KP.paged_decode_attention_pairs(q, kc, vc, ks, vs, t, lens, scale, codec))


def prefill(codec, heads, lens, launch=None):
    """``lens``: (new tokens, cached ones before them) a sequence."""
    news, ctxs = [new for new, _ in lens], [new + old for new, old in lens]
    q, kc, vc, ks, vs, t, _ = case(codec, ctxs, heads, 1, seed=2)
    torch.manual_seed(3)
    q = torch.randn(sum(news), heads[0], heads[2])
    cu = torch.tensor([sum(news[:i]) for i in range(len(news) + 1)], dtype=torch.int32)
    config = {**KP.PAIRS_PREFILL_CONFIG, **(launch or {})}
    scale = heads[2] ** -0.5
    start = time.perf_counter()
    out = KP._prefill_attention(
        q, kc, vc, ks, vs, t, cu, torch.tensor(ctxs, dtype=torch.int32), max(news), scale, codec, config, None
    )
    seconds = time.perf_counter() - start
    ref = KP.paged_prefill_attention_pairs(
        q, kc, vc, ks, vs, t, cu, torch.tensor(ctxs, dtype=torch.int32), news, ctxs, scale, codec
    )
    close(f"prefill {codec} heads={heads} {lens} {config['block_m']} x {config['block_n']}", out, ref, seconds)


def write(codec, heads, rotary, tokens, extra):
    qh, kvh, d = heads
    torch.manual_seed(4)
    proj = torch.randn(tokens, (2 * qh + 2 * kvh) * d + extra) * 2
    scales = (1 + 0.3 * torch.randn(2, d)).contiguous()
    cos, sin = rope_cos_sin(1.0 / (10000.0 ** (torch.arange(0, rotary, 2, dtype=FP32) / rotary)), 48, FP32)
    positions, slots = torch.randperm(48)[:tokens], torch.randperm(20)[:tokens]
    proj[0, 2 * qh * d : 2 * qh * d + d] = 0.0  # an all-zero key
    caches = [torch.zeros(5, 4, kvh, d, dtype=torch.float8_e4m3fn) for _ in range(4)]
    vector_scales = [torch.full((5, 4, kvh), 7.0) for _ in range(4)]
    want = KP.qk_norm_rope_pairs_reference(
        proj, scales, cos, sin, positions, slots, caches[0], caches[1], vector_scales[0], vector_scales[1], qh, 1e-6, codec
    )
    got = KP._qk_norm_rope_pairs(
        proj, scales, cos, sin, positions, slots, caches[2], caches[3], vector_scales[2], vector_scales[3], qh, 1e-6, codec
    )
    label = f"write {codec} {qh}/{kvh} x {d} (rotary {rotary}), {tokens} tokens"
    close(f"{label}: queries", got, want)
    for name, i in (("keys", 0), ("values", 1)):
        close(f"{label}: {name}' scales", vector_scales[i + 2], vector_scales[i])
        a, b = (KP.unpair_codes(c.view(torch.uint8), codec) for c in (caches[i + 2], caches[i]))
        # As integers the codes of one sign are ordered, so a rounding either way is one apart.
        signed = [(c & 0x7F).int() * torch.where(c >= 0x80, -1, 1) for c in (a, b)]
        off = (signed[0] - signed[1]).abs()
        check(f"{label}: {name}' codes", int(off.max()) <= 1 and float((off != 0).float().mean()) < 1e-3,
              f"{int((off != 0).sum())} of {off.numel()} off by one")


def on_the_kernels():
    """The model's attention functions as the kernels run them on CUDA (they take CUDA tensors only)."""
    real_splits = PA.decode_splits

    def decode(q, kc, vc, ks, vs, t, lens, scale, codec, use_triton, out=None):
        config = KP.pairs_config(KP.PAIRS_DECODE_CONFIGS, q.shape[0], q.dtype)
        splits = real_splits(q.shape[0], kc.shape[2], A100_SMS)
        return KP._split_attention(q, kc, vc, ks, vs, t, lens, 1, scale, codec, splits, config, out)

    def block(q, kc, vc, ks, vs, t, lens, q_max, scale, codec, use_triton, out=None):
        config = KP.pairs_verify_config(t.shape[0], q_max * (q.shape[1] // kc.shape[2]), q.dtype)
        splits = max(1, real_splits(t.shape[0], kc.shape[2], A100_SMS) >> config["splits_shift"])
        return KP._split_attention(q, kc, vc, ks, vs, t, lens, q_max, scale, codec, splits, config, out)

    def prompt(q, kc, vc, ks, vs, t, cu, lens, query_lens, context_lens, scale, codec, use_triton, out=None):
        return KP._prefill_attention(
            q, kc, vc, ks, vs, t, cu, lens, max(query_lens), scale, codec, KP.pairs_prefill_config(q.dtype), out
        )

    def write(proj, scales, cos, sin, positions, slots, *rest, use_triton):
        return KP._qk_norm_rope_pairs(proj, scales, cos, sin, positions, slots, *rest)

    return {
        "paged_decode_attention_pairs": decode, "paged_block_attention_pairs": block,
        "paged_prefill_attention_pairs": prompt, "qk_norm_rope_pairs": write,
    }


def model(codec):
    """The toy model's batches of test_nano_vllm_qwen35_kv8.py with every pairs kernel in its place, against the same
    model on the references (head_dim 64, 16 rotated dimensions)."""
    from test_nano_vllm_qwen35_kv8 import _logits

    os.environ[qwen35.KV_CODEC_ENV] = codec
    with tempfile.TemporaryDirectory() as tmp:
        write_toy_checkpoint(Path(tmp) / "toy", head_dim=64)
        toy = qwen35.NanoQwen35ForCausalLM.from_pretrained(
            Path(tmp) / "toy", device="cpu", use_triton=False, kv_cache_dtype="fp8"
        )
    want, want_cache = _logits(toy)
    saved = {name: getattr(qwen35, name) for name in on_the_kernels()}
    GA.gated_attention_available, available = (lambda proj, head_dim: True), GA.gated_attention_available
    start = time.perf_counter()
    try:
        for name, function in on_the_kernels().items():
            setattr(qwen35, name, function)
        toy.fused, toy.fuse_backend, toy.attention_backend = frozenset({"attention"}), "triton", "triton"
        got, cache = _logits(toy)
    finally:
        GA.gated_attention_available = available
        for name, function in saved.items():
            setattr(qwen35, name, function)
    close(f"model {codec}: logits of every kind of batch", got, want, time.perf_counter() - start)
    for name in ("keys", "values"):
        a, b = (getattr(c, name)[0].view(torch.uint8) for c in (cache, want_cache))
        check(f"model {codec}: {name} in the cache", float((a != b).float().mean()) < 2e-3,
              f"{int((a != b).sum())} of {int((b != 0).sum())} bytes differ")


CASES = []
for codec in KP.KV_CODECS:
    CASES.append((f"model {codec}", lambda c=codec: model(c)))
    CASES += [
        (f"write {codec} 9B", lambda c=codec: write(c, QWEN_9B, 64, 5, 64)),
        (f"write {codec} 9B, one token", lambda c=codec: write(c, QWEN_9B, 64, 1, 0)),
        (f"write {codec} toy", lambda c=codec: write(c, (4, 2, 32), 16, 7, 3)),
        (f"write {codec} odd sizes", lambda c=codec: write(c, (3, 1, 24), 8, 4, 0)),
        (f"decode {codec} b1", lambda c=codec: split("decode", c, QWEN_9B, [4000], 1)),
        (f"decode {codec} b1 short", lambda c=codec: split("decode", c, QWEN_9B, [77], 1)),
        (f"decode {codec} b4 with a padded row", lambda c=codec: split("decode", c, QWEN_9B, [1000, 0, 300, 17], 1)),
        (f"decode {codec} b16", lambda c=codec: split("decode", c, QWEN_9B, [900 - 41 * i for i in range(16)], 1)),
        (f"decode {codec} b64", lambda c=codec: split("decode", c, QWEN_9B, [300 - 4 * i for i in range(64)], 1)),
        (f"decode {codec} narrow heads", lambda c=codec: split("decode", c, (4, 2, 32), [500, 33, 1], 1, splits=4)),
        (f"decode {codec} one split", lambda c=codec: split("decode", c, (6, 2, 64), [130, 64], 1, splits=1)),
        (f"verify {codec} b1 Q16", lambda c=codec: split("verify", c, QWEN_9B, [2100], 16)),
        (f"verify {codec} b1 Q6 short", lambda c=codec: split("verify", c, QWEN_9B, [90], 6)),
        (f"verify {codec} b4 Q16, a padded sequence", lambda c=codec: split("verify", c, QWEN_9B, [800, 0, 300, 40], 16)),
        (f"verify {codec} b16 Q6", lambda c=codec: split("verify", c, QWEN_9B, [400 - 20 * i for i in range(16)], 6)),
        (f"verify {codec} one split, batch first", lambda c=codec: split(
            "verify", c, QWEN_9B, [300, 200], 16, splits=1, launch={"rows_first": False, "skip_empty": False})),
        (f"verify {codec} splits, batch first, r64", lambda c=codec: split(
            "verify", c, QWEN_9B, [300, 100], 16, splits=4,
            launch={"rows_first": False, "block_r": 64, "block_n": 64, "skip_empty": False})),
        (f"verify {codec} narrow heads", lambda c=codec: split("verify", c, (6, 2, 64), [200, 31], 7, splits=2)),
        (f"prefill {codec} 9B", lambda c=codec: prefill(c, QWEN_9B, ((150, 70), (97, 0), (1, 300)))),
        (f"prefill {codec} 9B long", lambda c=codec: prefill(c, QWEN_9B, ((272, 600),))),
        (f"prefill {codec} 64 x 32", lambda c=codec: prefill(c, QWEN_9B, ((150, 70), (5, 40)), {"block_m": 64})),
        (f"prefill {codec} fp32 tile", lambda c=codec: prefill(c, QWEN_9B, ((50, 70), (5, 0)), KP.PAIRS_FP32_PREFILL_CONFIG)),
        (f"prefill {codec} narrow heads", lambda c=codec: prefill(c, (4, 2, 32), ((33, 1), (64, 64)))),
    ]

ONLY = os.environ.get("INTERP_ONLY", "")
for name, run in CASES:
    if ONLY not in name:
        continue
    try:
        run()
    except Exception:
        traceback.print_exc()
        results.append((name, False))
        print(f"FAIL {name}: exception", flush=True)

# The fp32 path decodes and rounds in fp32, so the compiled write (GA's checks aside) is the CUDA tests'.
assert GA.TRITON_AVAILABLE
failed = [name for name, ok in results if not ok]
print(f"{len(results) - len(failed)}/{len(results)} passed" + (f"; failed: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
