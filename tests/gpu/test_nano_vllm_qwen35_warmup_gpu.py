"""Serving Qwen3.5 compiles no Triton kernel once the engine has warmed up.

Run s16c: with the chunked rule (FLA) from 1,024 prompt tokens on, four
serving steps compiled kernels for 0.3 to 1.3 s each: a step of 5 prompts
after a decode row and one of 9 after 7 (the delta rule builds for 4 and 8
prompts on), and an FLA step after a decode row. The prompts' state slots
were a slice starting after the decode rows, 8 bytes into a 16-byte word
when there was an odd number of them: other variants than the ones built at
load (prefill_rows now copies them), and the warm-up's prompt steps had one
prompt of two tokens only (NanoQwen35ForCausalLM.warm_up_batches now adds a
step per build and the chunked rule's). After capture_graphs, bursts of short
prompts (up to 10 a step) and long ones (past the threshold), some sharing a
prefix the cache serves, arriving while others decode, must find every
kernel in Triton's in-memory cache: with the token-by-token rule only, with
FLA for every prompt step, and with FLA from 64 tokens on.
"""

import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from serving.nano_vllm.core import EngineCore, EngineRequest, load_model  # noqa: E402
from serving.nano_vllm.qwen35 import GDN_CHUNK_ENV  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from test_nano_vllm_qwen35_gpu import SIZES, _config, checkpoint  # noqa: E402,F401
from test_nano_vllm_warmup import _TritonCompiles  # noqa: E402


def _requests(count, seed=0):
    rng = random.Random(seed)
    shared = [rng.randrange(1, SIZES["vocab_size"]) for _ in range(48)]  # three blocks the cache can serve
    requests = []
    for index in range(count):
        kind = rng.random()
        if kind < 0.6:  # short: many of them in one step
            prompt = [rng.randrange(1, SIZES["vocab_size"]) for _ in range(rng.randrange(3, 20))]
        elif kind < 0.8:  # long: past the chunked rule's threshold
            prompt = [rng.randrange(1, SIZES["vocab_size"]) for _ in range(rng.randrange(70, 150))]
        else:  # a cached prefix and a short tail
            prompt = shared + [rng.randrange(1, SIZES["vocab_size"]) for _ in range(rng.randrange(2, 30))]
        sampling = SamplingOptions(max_tokens=rng.randrange(2, 14), temperature=0.0, ignore_eos=True)
        requests.append(EngineRequest(index, prompt, sampling))
    return requests


@pytest.mark.parametrize("chunk", ["off", "0", "64"])
def test_no_kernel_compiles_after_warm_up(checkpoint, monkeypatch, chunk):  # noqa: F811
    monkeypatch.setenv(GDN_CHUNK_ENV, chunk)
    config = _config(
        checkpoint, dtype="bfloat16", num_kvcache_blocks=512, max_num_seqs=16, max_num_batched_tokens=160,
        max_model_len=512, cuda_graph_max_bs=8,
    )
    core = EngineCore(config, load_model(config))
    model = core.model_runner.model
    assert (model.gdn_chunk_build is not None) == (chunk != "off")
    assert model.gdn_prefill_tiers and model.gdn_rule_tiers  # builds by the number of prompts to reach
    core.capture_graphs()

    steps_seen = []
    run = core.model_runner.forward

    def forward(seqs, is_prefill, *args, **kwargs):
        prompts = [seq for seq in seqs if seq.is_prefill] if is_prefill else []
        steps_seen.append((len(seqs) - len(prompts), len(prompts), sum(seq.num_scheduled_tokens for seq in prompts)))
        return run(seqs, is_prefill, *args, **kwargs)

    core.model_runner.forward = forward
    rng = random.Random(1)
    pending = _requests(96)
    with _TritonCompiles() as compiles:
        # First the shapes run s16c compiled in, for certain (random arrivals
        # fill the step budget before a step has 8 prompts, run s16d): three
        # requests decoding, then 9 prompts at once, 5, and one past the
        # chunked rule's threshold, each done in its prompt step (one token),
        # so three decode rows (odd) stay beside each.
        vocab = SIZES["vocab_size"]
        for index in range(3):
            core.add_request(EngineRequest(
                1000 + index, [7 + index] * 5, SamplingOptions(max_tokens=60, temperature=0.0, ignore_eos=True)
            ))
        bursts = [[[11 + i] * 4 for i in range(9)], [[31 + i] * 4 for i in range(5)], [[(53 * i) % vocab for i in range(100)]]]
        request_id = 2000
        for step in range(30):
            if step >= 4 and step % 4 == 0 and bursts:
                for prompt in bursts.pop(0):
                    core.add_request(EngineRequest(
                        request_id, prompt, SamplingOptions(max_tokens=1, temperature=0.0, ignore_eos=True)
                    ))
                    request_id += 1
            for output in core.step():
                assert output.error is None, output.error
        steps = 0
        while pending or core.has_work():
            if pending and steps % 2 == 0:  # bursts while others decode
                for _ in range(rng.randrange(1, 11)):
                    if pending:
                        core.add_request(pending.pop(0))
            for output in core.step():
                assert output.error is None, output.error
            steps += 1
            assert steps < 5000
    assert compiles.kernels == [], compiles.kernels
    # The workload reached what run s16c compiled in: 4 to 7 prompts and 8 or
    # more after an odd number of decode rows, and long prompt steps after one.
    odd = [(prompts, tokens) for rows, prompts, tokens in steps_seen if rows % 2 and prompts]
    assert any(4 <= prompts < 8 for prompts, _ in odd), steps_seen
    assert any(prompts >= 8 for prompts, _ in odd), steps_seen
    assert any(tokens >= 64 for _, tokens in odd), steps_seen


def test_state_snapshots_compile_nothing_after_warm_up(checkpoint):  # noqa: F811
    """With a state checkpoint every 32 tokens, long prompts' steps copy
    states partway through (metadata.state_snapshots: kernels/gdn_prefill.py's
    copy_slots), which no warm-up batch does; new_paged_cache builds that
    kernel. Run q4q: it compiled in the first serving step with a snapshot."""
    config = _config(
        checkpoint, dtype="bfloat16", num_kvcache_blocks=512, max_num_seqs=16, max_num_batched_tokens=160,
        max_model_len=512, cuda_graph_max_bs=8, state_checkpoint_interval=32,
    )
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    runner = core.model_runner
    plan = runner._plan_checkpoints
    snapshots = []

    def planned(seqs, metadata):
        copies = plan(seqs, metadata)
        snapshots.append(len(metadata.state_snapshots or ()))
        return copies

    runner._plan_checkpoints = planned
    rng = random.Random(2)
    pending = _requests(48, seed=2)
    with _TritonCompiles() as compiles:
        steps = 0
        while pending or core.has_work():
            if pending and steps % 2 == 0:  # arrivals while others decode
                for _ in range(rng.randrange(1, 5)):
                    if pending:
                        core.add_request(pending.pop(0))
            for output in core.step():
                assert output.error is None, output.error
            steps += 1
            assert steps < 5000
    assert compiles.kernels == [], compiles.kernels
    assert sum(snapshots) > 0, "no step copied states partway through its prompts"
