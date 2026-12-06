"""Qwen3.5's two-stage lm_head (K5, kernels/two_stage_head.py): the int8
pass's bounds hold, the candidates hold the bf16 head's greedy token, rows
that sample or keep too many candidates get every logit, and through the
engine the tokens are the bf16 head's, greedy and sampled.

The kernels themselves run under the Triton interpreter
(benchmarks/qwen35/interp/interp_head.py) and on the GPU
(tests/gpu/test_nano_vllm_qwen35_spec_gpu.py)."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_qwen35 import write_toy_checkpoint  # noqa: E402

from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.kernels.two_stage_head import TwoStageHead, check_inputs, check_two_stage_head  # noqa: E402
from serving.nano_vllm.sampling import Sampler, SamplingOptions  # noqa: E402

INF = float("inf")


def _head_weight(vocab=3000, hidden=256, seed=0, dtype=torch.bfloat16):
    generator = torch.Generator().manual_seed(seed)
    # Rows of different norms, like a trained head's.
    scale = torch.rand(vocab, 1, generator=generator) * 0.05 + 0.005
    return (torch.randn(vocab, hidden, generator=generator) * scale).to(dtype)


def _full(weight):
    """A bf16 head: fp32 products of the bf16 values, rounded once."""
    return lambda x: (x.float() @ weight.float().T).to(weight.dtype)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_bound_holds_and_keeps_every_row_of_the_maximum(seed):
    weight = _head_weight(seed=seed)
    head = TwoStageHead(weight)
    x = check_inputs(weight, 16, seed)
    exact = x.double() @ weight.double().T
    coarse = (x.double() @ head.qweight.double().T) * head.scales.double()
    radius = x.double().norm(dim=-1, keepdim=True) * head.bounds.double()
    assert bool(((exact - coarse).abs() <= radius).all())
    keep = head.keep(x)
    logits = exact.to(torch.bfloat16)  # the bf16 head's logits, from the exact sums
    top = logits.float().max(dim=-1, keepdim=True).values
    assert bool(keep[logits.float() == top].all())  # every row equal to the maximum is a candidate
    # The candidates are few where a row has a winner, but not all rows have one.
    counts = keep.sum(dim=-1)
    assert int(counts.min()) >= 1 and int(counts[:-1].min()) < 50


def test_greedy_rows_keep_the_candidates_logits_and_sampled_rows_all():
    weight = _head_weight()
    head = TwoStageHead(weight)
    full = _full(weight)
    assert check_two_stage_head(head, full) is None
    x = check_inputs(weight, 6, 3)
    expected = full(x)
    temperature = torch.zeros(16)
    logits = head(x, temperature, full)
    kept = logits != -INF
    assert torch.equal(logits[kept], expected[kept])
    assert torch.equal(logits.float().argmax(dim=-1), expected.float().argmax(dim=-1))
    assert int(kept.sum(dim=-1).max()) < weight.shape[0]
    temperature[2] = 0.7  # one row samples: every row gets every logit
    assert torch.equal(head(x, temperature, full), expected)
    temperature.zero_()
    temperature[6] = 0.7  # past the call's rows: ignored
    assert not torch.equal(head(x, temperature, full), expected)


def test_too_many_candidates_or_no_finite_bound_take_the_full_head():
    weight = _head_weight(vocab=400)
    weight[100:200] = weight[7]  # a hundred equal rows: they tie, all are candidates
    head = TwoStageHead(weight, capacity=64)
    full = _full(weight)
    x = (weight[7].float() * 50).to(weight.dtype).repeat(2, 1)
    temperature = torch.zeros(16)
    assert torch.equal(head(x, temperature, full), full(x))
    x = check_inputs(weight, 3, 0)
    x[1, 5] = float("nan")
    assert torch.equal(head(x, temperature, full).isnan(), full(x).isnan())


def test_the_head_checks_its_arguments():
    weight = _head_weight(vocab=100)
    with pytest.raises(ValueError):
        TwoStageHead(weight, capacity=40)
    with pytest.raises(ValueError):
        TwoStageHead(weight[None])
    head = TwoStageHead(weight)
    with pytest.raises(ValueError):
        head(torch.zeros(17, 256, dtype=weight.dtype), torch.zeros(17), _full(weight))
    assert head.nbytes() == 100 * 256 + 100 * 8 + 16 * 100 * 4 + 16 * head.capacity * 4


def test_the_config_takes_two_stage_and_llama_refuses_it():
    assert NanoVLLMConfig(model_name="x", lm_head_quant="two_stage").lm_head_quant == "two_stage"
    with pytest.raises(ValueError):
        NanoVLLMConfig(model_name="x", lm_head_quant="int4")
    from serving.nano_vllm.model import resolve_lm_head_quant

    with pytest.raises(ValueError):
        resolve_lm_head_quant("two_stage", "none")


def test_auto_is_two_stage_where_it_can_match_the_bf16_head(monkeypatch):
    import serving.nano_vllm.qwen35 as qwen35

    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    monkeypatch.setattr(qwen35, "TWO_STAGE_KERNELS", True)
    resolve = qwen35.resolve_lm_head_quant
    assert resolve("auto", cuda, "triton", torch.bfloat16) == "two_stage"
    assert resolve("auto", cuda, "triton", torch.float16) == "two_stage"
    assert resolve("auto", cuda, "triton", torch.float32) == "none"  # the head is cuBLAS (F.linear) in fp32
    assert resolve("auto", cuda, "torch", torch.bfloat16) == "none"
    assert resolve("auto", cpu, "triton", torch.bfloat16) == "none"
    assert resolve("none", cuda, "triton", torch.bfloat16) == "none"
    assert resolve("two_stage", cpu, "torch", torch.float32) == "two_stage"  # asked for: the reference path
    with pytest.raises(NotImplementedError):
        resolve("int8", cuda, "triton", torch.bfloat16)
    monkeypatch.setattr(qwen35, "TWO_STAGE_KERNELS", False)
    assert resolve("auto", cuda, "triton", torch.bfloat16) == "none"


# --- through the engine ------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35head") / "toy"
    write_toy_checkpoint(path)
    return path


def _core(checkpoint, **overrides):
    from test_nano_vllm_qwen35_engine import _config

    from serving.nano_vllm.core import EngineCore, load_model

    config = _config(checkpoint, **overrides)
    return EngineCore(config, load_model(config))


def _count_calls(model):
    """Wrap the model's two-stage head: per call, the candidates of each row."""
    calls = []
    head = model.head2
    reference = head.reference

    def counted(x, temperature, full):
        logits = reference(x, temperature, full)
        calls.append((logits != -INF).sum(dim=-1).tolist())
        return logits

    head.reference = counted
    return calls


def test_the_model_binds_a_runners_temperatures_only_with_two_stage(checkpoint):
    core = _core(checkpoint)
    assert core.model.head2 is None and core.model.head_temperature is None
    assert not core.model_runner._stage_first
    core = _core(checkpoint, lm_head_quant="two_stage")
    model, runner = core.model, core.model_runner
    assert model.head2 is not None and runner._stage_first
    assert model.head_temperature.data_ptr() == runner.sampler.params[Sampler.TEMPERATURE].data_ptr()
    # The static path keeps the bf16 head.
    calls = _count_calls(model)
    model.forward(torch.tensor([[1, 2, 3]]), model.new_cache(1, 8))
    assert calls == []


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_engine_greedy_tokens_with_two_stage_are_the_static_paths(checkpoint, async_scheduling):
    from test_nano_vllm_qwen35_engine import _greedy, _prompts, _run

    core = _core(checkpoint, lm_head_quant="two_stage", async_scheduling=async_scheduling, max_num_batched_tokens=8)
    calls = _count_calls(core.model)
    prompts = _prompts(4)
    expected = [_greedy(core.model, prompt, 16) for prompt in prompts]
    assert _run(core, prompts, 16, arrivals=[0, 0, 3, 7]) == expected
    vocab = core.model.config.vocab_size
    assert calls and any(count < vocab for counts in calls for count in counts)


def test_engine_with_a_drafter_and_two_stage_gives_the_static_paths_tokens(checkpoint, tmp_path):
    from test_nano_vllm_qwen35_engine import _greedy, _prompts, _run
    from test_nano_vllm_qwen35_spec import _drafter_path

    core = _core(
        checkpoint, lm_head_quant="two_stage", max_num_batched_tokens=8,
        speculative_model=_drafter_path(tmp_path), num_speculative_tokens=3,
    )
    calls = _count_calls(core.model)
    prompts = _prompts(3)
    expected = [_greedy(core.model, prompt, 16) for prompt in prompts]
    assert _run(core, prompts, 16, arrivals=[0, 2, 5]) == expected
    assert core.stats()["spec_num_drafts"] > 0 and calls


def _sampled_run(core, prompts, temperatures, max_tokens=12):
    from serving.nano_vllm.core import EngineRequest

    for index, (prompt, temperature) in enumerate(zip(prompts, temperatures)):
        options = SamplingOptions(max_tokens=max_tokens, temperature=temperature, top_p=0.9, top_k=-1)
        core.add_request(EngineRequest(index, prompt, options))
    tokens = {index: [] for index in range(len(prompts))}
    while core.has_work():
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
    return [tokens[index] for index in range(len(prompts))]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_sampled_requests_get_the_full_heads_tokens_and_the_head_sees_each_steps_rows(checkpoint, async_scheduling):
    """Greedy and sampled requests together: the tokens are those of the
    engine without the two-stage head (same seed), and every call of the
    head saw the temperatures of its own step's rows, staged before the
    forward pass (the draw after it reads the same)."""
    from test_nano_vllm_qwen35_engine import _prompts

    prompts = _prompts(4)
    temperatures = [0.0, 0.8, 0.0, 1.2]
    expected = _sampled_run(_core(checkpoint, async_scheduling=async_scheduling), prompts, temperatures)
    core = _core(checkpoint, lm_head_quant="two_stage", async_scheduling=async_scheduling)
    model, sampler = core.model, core.model_runner.sampler
    seen, drawn = [], []
    head = model._head

    def recording_head(x):
        seen.append(model.head_temperature[: x.shape[0]].tolist())
        return head(x)

    draw = sampler.draw

    def recording_draw(logits, out, flags=(True, True, True)):
        drawn.append(sampler.params[Sampler.TEMPERATURE, : logits.shape[0]].view(torch.float32).tolist())
        return draw(logits, out, flags)

    model._head = recording_head
    sampler.draw = recording_draw
    assert _sampled_run(core, prompts, temperatures) == expected
    assert seen == drawn and any(t > 0 for row in seen for t in row)
