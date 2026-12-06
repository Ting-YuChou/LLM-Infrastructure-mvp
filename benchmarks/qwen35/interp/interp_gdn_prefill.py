"""The Gated DeltaNet prefill kernels under TRITON_INTERPRET=1 on the CPU, against qwen35.py's reference.

  docker build -t nano-triton-interp benchmarks/phase1/interp
  docker build -t nano-q35-interp benchmarks/qwen35/interp
  docker run --rm -v "$PWD":/repo:ro -w /repo nano-q35-interp python benchmarks/qwen35/interp/interp_gdn_prefill.py

Two kinds of cases, as interp_gdn.py: the kernels alone on random inputs
(two steps of several sequences: lengths below and above the convolution's
state and a chunk of the reference, a sequence that starts on a slot full of
NaN, sequences that continue; head sizes, dtypes, convolution lengths, value
columns a program), and a toy checkpoint's paged path with the kernels
switched in after the check a model makes at load; and the same kernels
with state snapshots (a sequence's states copied to another slot partway
through its tokens, for the prefix cache), against steps without them and
steps that stop where a snapshot is taken. It catches indexing,
masking and formula bugs before a GPU run; it says nothing about speed, nor
about what the compiler makes of the kernels.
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
    grouped_prefill,
    write_toy_checkpoint,
)

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import gdn_prefill  # noqa: E402

assert gdn_prefill.TRITON_AVAILABLE, "triton not importable"
results = []


def close(name, got, want, tol, half=False):
    """As interp_gdn.close: element by element within ``tol``, or (``half``)
    against the size of the whole tensor, since the interpreter truncates
    fp32 to bf16 where the GPU and PyTorch round to nearest."""
    want = want.float()
    err = (got.float() - want).abs()
    if half:
        ok = bool(err.max() <= 0.06 * want.abs().max() and err.mean() <= 0.025 * want.abs().mean())
    else:
        ok = bool((err <= tol + tol * want.abs()).all())
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: max err {float(err.max()):.3g}, mean {float(err.mean()):.3g}", flush=True)


def kernel_case(key_heads, repeat, key_dim, value_dim, taps, dtype, steps, block_v=8):
    """``steps``: the sequences' token counts, step by step (0: the sequence
    has no row in that step). Sequence 1 starts in the first step, on a slot
    whose old contents must not be read; the others continue states."""
    name = f"kernels heads={key_heads}x{repeat} dims={key_dim}/{value_dim} taps={taps} {dtype} cols={block_v} {steps}"
    cfg = gdn_config(key_heads, repeat, key_dim, value_dim, taps)
    sequences = len(steps[0])
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(cfg, sequences + 2, dtype)
    all_slots = torch.randperm(sequences + 2, generator=torch.Generator().manual_seed(1))[:sequences]
    conv[all_slots[1]] = 0
    state[all_slots[1]] = 0
    kernel_conv, kernel_state = conv.clone(), state.clone()
    kernel_conv[all_slots[1]] = float("nan")
    kernel_state[all_slots[1]] = float("nan")
    half = dtype != torch.float32
    for step, lens in enumerate(steps):
        present = [i for i, count in enumerate(lens) if count]
        slots = all_slots[present]
        fresh = torch.tensor([step == 0 and i == 1 for i in present])
        rows = qwen35.prefill_rows([lens[i] for i in present], 0, slots, fresh, torch.device("cpu"))
        proj = gdn_decode_proj(cfg, sum(lens), dtype, seed=step)
        index = (rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep)
        weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
        want = qwen35.gdn_prefill_reference(cfg, proj, conv, state, *index, *weights)
        got = gdn_prefill.gdn_prefill(proj, kernel_conv, kernel_state, *index, *weights, block_v=block_v, num_warps=1)
        close(f"{name} step {step} out", got, want, 2e-4, half)
        close(f"{name} step {step} state", kernel_state[all_slots], state[all_slots], 2e-4, half)
        close(f"{name} step {step} conv", kernel_conv[all_slots], conv[all_slots], 1e-6)


def same(name, got, want):
    ok = torch.equal(got, want)
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: bit-equal {ok}", flush=True)


def snapshot_case(key_heads, repeat, key_dim, value_dim, taps, dtype, block_v=8):
    """Two steps of three sequences on slots 4, 0 and 6 with snapshots into
    other slots: two in one sequence (the first fewer tokens in than the
    convolution is wide), one a token before a sequence's end, and in the
    second step one a token into a sequence that continues. The step's
    output and the sequences' own states are the bits of the step without
    snapshots; a snapshot's slot holds the bits a step that stops there
    leaves in the sequence's slot."""
    name = f"snapshots heads={key_heads}x{repeat} dims={key_dim}/{value_dim} taps={taps} {dtype} cols={block_v}"
    cfg = gdn_config(key_heads, repeat, key_dim, value_dim, taps)
    conv_weight, a_log, dt_bias, norm_weight, conv, state = gdn_decode_inputs(cfg, 8, dtype)
    weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
    device = torch.device("cpu")
    steps = (
        ([9, 5, 12], [4, 0, 6], [True, False, True], [(0, 2, 1), (0, 8, 2), (2, 11, 3)]),
        ([4, 6], [4, 0], [False, False], [(1, 1, 5)]),
    )

    def launch(conv, state, proj, lens, slots, fresh, snapshots=None):
        slots_t, fresh_t = torch.tensor(slots), torch.tensor(fresh)
        rows = qwen35.prefill_rows(lens, 0, slots_t, fresh_t, device)
        plan = qwen35.prefill_waves(lens, 0, slots_t, fresh, snapshots, device) if snapshots else None
        return gdn_prefill.gdn_prefill(
            proj, conv, state, rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep, *weights,
            block_v=block_v, num_warps=1, **({"snapshots": plan} if plan else {}),
        )

    for step, (lens, slots, fresh, snapshots) in enumerate(steps):
        proj = gdn_decode_proj(cfg, sum(lens), dtype, seed=10 + step)
        plain_conv, plain_state = conv.clone(), state.clone()
        want = launch(plain_conv, plain_state, proj, lens, slots, fresh)
        cut_conv, cut_state = conv.clone(), state.clone()
        got = launch(cut_conv, cut_state, proj, lens, slots, fresh, snapshots)
        same(f"{name} step {step} out", got, want)
        same(f"{name} step {step} the sequences' states", cut_state[slots], plain_state[slots])
        same(f"{name} step {step} the sequences' conv states", cut_conv[slots], plain_conv[slots])
        for seq, tokens, slot in snapshots:
            start = sum(lens[:seq])
            head_conv, head_state = conv.clone(), state.clone()
            launch(head_conv, head_state, proj[start : start + tokens], [tokens], [slots[seq]], [fresh[seq]])
            same(f"{name} step {step} snapshot of {seq} after {tokens}: state", cut_state[slot], head_state[slots[seq]])
            same(f"{name} step {step} snapshot of {seq} after {tokens}: conv", cut_conv[slot], head_conv[slots[seq]])
        conv, state = plain_conv, plain_state  # the next step continues these


def model_snapshot_case():
    """A toy checkpoint's paged path with snapshots in a prefill step, the
    kernels against the reference operations: logits, and the states the
    snapshot slots hold."""
    with tempfile.TemporaryDirectory() as tmp:
        write_toy_checkpoint(Path(tmp) / "toy")
        model = qwen35.NanoQwen35ForCausalLM.from_pretrained(Path(tmp) / "toy", device="cpu", dtype="float32")
    vocab = TINY["vocab_size"]
    prompts = [[(5 * i + 7 * s + 2) % vocab for i in range(n)] for s, n in enumerate((19, 11, 6))]
    snapshots = [(1, 2, 5), (1, 12, 6), (2, 7, 7)]
    outputs = {}
    for backend in ("torch", "triton"):
        model.gdn_backend = model.gdn_prefill_backend = backend
        if backend == "triton":
            model.gdn_warps = qwen35.verified_gdn_warps(model.config, model.dtype, model.device)
            model.gdn_prefill_build = qwen35.verified_gdn_prefill_build(model.config, model.dtype, model.device)
        driver = PagedDriver(model, num_blocks=64, num_state_slots=8)
        driver.step([(0, prompts[0][:3]), (2, prompts[2][:2])])
        # A decode row first, then a sequence that starts here and one that continues.
        logits = driver.step([(2, prompts[2][2:3]), (0, prompts[0][3:]), (1, prompts[1])], snapshots=snapshots)
        states = [torch.stack([state[slot] for slot in (5, 6, 7)]) for state in driver.cache.recurrent_states]
        convs = [torch.stack([state[slot] for slot in (5, 6, 7)]) for state in driver.cache.conv_states]
        outputs[backend] = (logits, torch.stack(states), torch.stack(convs))
    for label, got, want in zip(("logits", "snapshot states", "snapshot conv states"), outputs["triton"], outputs["torch"]):
        close(f"model: snapshots, {label}", got, want, 2e-4)


def model_case():
    """tiny_qwen35.GROUPED_PREFILL through a toy checkpoint's paged path: the
    prefill kernels (and the decode kernel on the decode row beside them)
    against the same sequences one at a time through the reference
    operations."""
    with tempfile.TemporaryDirectory() as tmp:
        write_toy_checkpoint(Path(tmp) / "toy")
        model = qwen35.NanoQwen35ForCausalLM.from_pretrained(Path(tmp) / "toy", device="cpu", dtype="float32")
    model.gdn_backend = model.gdn_prefill_backend = "torch"
    model.gdn_prefill_together = False
    _, _, want = grouped_prefill(model, TINY["vocab_size"])
    # The checks a model makes on CUDA before it uses the kernels, here on
    # the interpreter: the first candidates pass.
    model.gdn_warps = qwen35.verified_gdn_warps(model.config, model.dtype, model.device)
    model.gdn_prefill_build = qwen35.verified_gdn_prefill_build(model.config, model.dtype, model.device)
    first = gdn_prefill.GDN_PREFILL_BUILDS[0]
    results.append(("model: the load-time check takes the first build", model.gdn_prefill_build == first))
    print(f"{'OK  ' if model.gdn_prefill_build == first else 'FAIL'} model: the load-time check chose {model.gdn_prefill_build}", flush=True)
    model.gdn_backend = model.gdn_prefill_backend = "triton"
    _, _, got = grouped_prefill(model, TINY["vocab_size"])
    for slot in want:
        close(f"model: prefill kernels, sequence {slot}", got[slot], want[slot], 2e-4)


def run(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Exception:
        traceback.print_exc()
        results.append((f"{fn.__name__}{args}", False))
        print(f"FAIL {fn.__name__}{args}: exception", flush=True)


STEPS = ([5, 1, 12, 2], [2, 3, 0, 1], [1, 70, 3, 0])  # the last: longer than a chunk of the reference
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    run(kernel_case, 2, 2, 8, 8, 4, dtype, STEPS)
run(kernel_case, 2, 2, 32, 32, 4, torch.bfloat16, STEPS[:2])
run(kernel_case, 2, 2, 128, 128, 4, torch.float32, ([3, 2], [1, 4]))  # the 9B model's heads
run(kernel_case, 2, 2, 128, 128, 4, torch.float32, ([3, 2], [1, 4]), block_v=32)
run(kernel_case, 3, 1, 12, 20, 4, torch.float32, STEPS[:2])  # not powers of two; the last columns' program is partly masked
run(kernel_case, 3, 1, 12, 20, 4, torch.float32, STEPS[:2], block_v=32)  # one program a head
run(kernel_case, 1, 3, 16, 8, 2, torch.float32, STEPS[:2])  # three value heads a key head; the shortest convolution
run(kernel_case, 2, 2, 8, 16, 3, torch.float32, STEPS[:2], block_v=16)
for dtype in (torch.float32, torch.bfloat16):
    run(snapshot_case, 2, 2, 8, 8, 4, dtype)
run(snapshot_case, 2, 2, 128, 128, 4, torch.float32)  # the 9B model's heads
run(snapshot_case, 3, 1, 12, 20, 4, torch.float32, block_v=32)
run(snapshot_case, 1, 3, 16, 8, 2, torch.float32)  # the shortest convolution: one input of state
run(model_case)
run(model_snapshot_case)

failed = [name for name, ok in results if not ok]
print(f"{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
