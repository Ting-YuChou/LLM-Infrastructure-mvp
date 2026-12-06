"""GPU checks for Qwen3.5's two-stage lm_head (K5, kernels/two_stage_head.py):
at the 9B head's size its greedy logits are the bf16 head's (kernels/linear.py's
GEMV) bit for bit at the candidates with the same argmax, in a CUDA graph as
eagerly; through the engine, captured as before serving, its tokens are the
bf16 head's, greedy and sampled, with and without a drafter.

Run on Colab by `benchmarks/qwen35/run_qwen35.sh` (tests step); on a machine
without CUDA every test here is skipped.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "unit"))
sys.path.insert(0, str(Path(__file__).parent))

from test_nano_vllm_qwen35_gpu import SIZES, _config, _ids  # noqa: E402
from test_nano_vllm_qwen35_spec_gpu import DRAFTER, _run  # noqa: E402
from tiny_qwen35 import write_toy_checkpoint  # noqa: E402

from serving.nano_vllm.core import EngineCore, EngineRequest, load_model  # noqa: E402
from serving.nano_vllm.kernels import linear as kernel_linear  # noqa: E402
from serving.nano_vllm.kernels.two_stage_head import (  # noqa: E402
    MAX_ROWS,
    TwoStageHead,
    check_inputs,
    check_two_stage_head,
)
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402

VOCAB, HIDDEN = 248_320, 4096  # the 9B head


def _head_weight(vocab=VOCAB, hidden=HIDDEN, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scale = torch.rand(vocab, 1, generator=generator, device="cuda") * 0.03 + 0.01
    return (torch.randn(vocab, hidden, generator=generator, device="cuda") * scale).to(torch.bfloat16)


def _full(weight):
    return lambda x: kernel_linear(x, weight, backend="triton")


def _same(logits, expected):
    """Bits equal at the candidates, the same argmax."""
    kept = logits != -float("inf")
    return torch.equal(logits[kept].view(torch.int16), expected[kept].view(torch.int16)) and torch.equal(
        logits.argmax(dim=-1), expected.argmax(dim=-1)
    )


@pytest.fixture(scope="module")
def head():
    weight = _head_weight()
    head = TwoStageHead(weight)
    yield head
    del head, weight
    torch.cuda.empty_cache()


def test_the_9b_head_matches_the_bf16_gemv(head):
    assert head.split_k == 1  # the bf16 head's GEMV on the A100: no split of K at this vocab
    full = _full(head.weight)
    assert check_two_stage_head(head, full) is None
    temperature = torch.zeros(MAX_ROWS, device="cuda")
    candidate_rows = 0
    for seed in range(8):
        for rows in (16, 3):
            x = check_inputs(head.weight, rows, 100 + seed)
            logits = head(x, temperature, full)
            counts = head.count[:rows]
            assert _same(logits, full(x)), (seed, rows, counts.tolist())
            candidate_rows += int((counts <= head.capacity).sum())
    assert candidate_rows > 0


def test_tied_rows_past_the_capacity_take_the_full_head():
    weight = _head_weight(vocab=40_000)
    weight[1000:1400] = weight[3]  # 401 equal rows: all candidates of a row that points at them
    head = TwoStageHead(weight)
    full = _full(weight)
    x = check_inputs(weight, 4, 1)
    x[1] = (weight[3].float() * 200).to(torch.bfloat16)
    logits = head(x, torch.zeros(MAX_ROWS, device="cuda"), full)
    assert int(head.count[1]) > head.capacity
    assert torch.equal(logits.view(torch.int16), full(x).view(torch.int16))


def test_the_head_in_a_cuda_graph_is_the_eager_head(head):
    """One capture, replays with other inputs and settings: greedy rows of a
    clear winner, a noise row, a sampled row; each replay's logits are the
    eager call's (the launches reset their counters for the next call)."""
    full = _full(head.weight)
    x = torch.zeros(MAX_ROWS, HIDDEN, dtype=torch.bfloat16, device="cuda")
    temperature = torch.zeros(MAX_ROWS, device="cuda")
    head(x, temperature, full)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = head(x, temperature, full)
    for seed, sampled in ((0, None), (1, None), (2, 5), (3, None)):
        x.copy_(check_inputs(head.weight, MAX_ROWS, 200 + seed))
        temperature.zero_()
        if sampled is not None:
            temperature[sampled] = 0.8
        graph.replay()
        eager = head(x, temperature, full)
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16)), seed
        assert _same(out, full(x))


# --- through the engine --------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_head_gpu") / "toy"
    write_toy_checkpoint(path, **SIZES)
    return path


@pytest.fixture(scope="module")
def drafter(tmp_path_factory):
    from test_nano_vllm_dflash import _drafter_state, _save_checkpoint

    path = tmp_path_factory.mktemp("qwen35_head_gpu_drafter") / "drafter"
    return str(_save_checkpoint(path, DRAFTER, _drafter_state(DRAFTER, seed=2)))


def _engine(checkpoint, **overrides):
    config = _config(checkpoint, dtype="bfloat16", **overrides)
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    return core


def _count_launches(core):
    launches = []
    head = core.model.head2
    launch = head._launch

    def counted(x, temperature):
        logits = launch(x, temperature)
        launches.append(x.shape[0])
        return logits

    head._launch = counted
    return launches


def _sampled(core, prompts, temperatures, max_tokens=24):
    for index, (prompt, temperature) in enumerate(zip(prompts, temperatures)):
        core.add_request(EngineRequest(index, prompt, SamplingOptions(max_tokens=max_tokens, temperature=temperature)))
    tokens = {index: [] for index in range(len(prompts))}
    while core.has_work():
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
    return [tokens[index] for index in range(len(prompts))]


@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_engine_tokens_with_two_stage_are_the_bf16_heads(checkpoint, drafter, async_scheduling, speculative):
    """bf16 engines with the bf16 head (lm_head_quant none) and with the
    default (auto: the two-stage head on CUDA), captured as before serving
    (decode graphs; with a drafter the cycle graphs): the same greedy
    tokens, then the same sampled ones (same seed) for greedy and sampled
    requests together. The kernels passed their check at load and ran in
    the graphs' steps."""
    settings = dict(async_scheduling=async_scheduling)
    if speculative:
        settings.update(speculative_model=drafter, num_speculative_tokens=3)
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    bf16 = _engine(checkpoint, lm_head_quant="none", **settings)
    assert bf16.model.head2 is None and not bf16.model_runner._stage_first
    expected = _run(bf16, prompts, 32, arrivals=[0, 0, 4])
    expected_sampled = _sampled(bf16, prompts, [0.0, 0.8, 1.0])
    del bf16
    core = _engine(checkpoint, **settings)
    assert core.model.lm_head_quant == "two_stage" and core.model.head2 is not None
    assert core.model_runner._stage_first
    launches = _count_launches(core)
    assert _run(core, prompts, 32, arrivals=[0, 0, 4]) == expected
    assert _sampled(core, prompts, [0.0, 0.8, 1.0]) == expected_sampled
    # Eager steps (prompt rows) call the head from Python; the graphs' steps
    # replay it, so at least the prompt steps show here.
    assert launches
    if speculative:
        assert core.stats()["spec_num_drafts"] > 0
