"""Where the engine core holds tokens and requests back (Q4n):
config.first_tokens_first, send_collected_early (EngineCore.output_sink) and
drain_after_collect. None of them changes a token; each changes when one goes
out or when a request joins a step."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors.torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.core import EngineRequest  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from test_nano_vllm_dflash import TINY_CONFIG  # noqa: E402
from test_nano_vllm_engine_batching import GREEDY  # noqa: E402
from test_nano_vllm_model import _save_tiny_hf_llama  # noqa: E402
from test_nano_vllm_spec_exact import PROMPTS, _drafter_path  # noqa: E402
from test_nano_vllm_spec_graph import MAX_TOKENS, _core, _run  # noqa: E402
from test_nano_vllm_spec_policy import _graph_core, _scripted  # noqa: E402

SAMPLING = SamplingOptions(max_tokens=MAX_TOKENS, **GREEDY)


@pytest.fixture
def target(tmp_path):
    return _save_tiny_hf_llama(
        tmp_path / "target",
        vocab_size=TINY_CONFIG["vocab_size"],
        hidden_size=TINY_CONFIG["hidden_size"],
        intermediate_size=64,
        num_hidden_layers=TINY_CONFIG["num_target_layers"],
    )


def _spec_core(path, tmp_path, budget=8, **overrides):
    """Cycles as graphs (on the CPU: run from their static buffers); with a
    budget of 8 tokens, prompts in chunks next to decode rows."""
    return _graph_core(
        path, graphs=4, speculative_model=_drafter_path(tmp_path, 0), max_num_batched_tokens=budget, **overrides
    )


def _drive(core, prompts, arrive_every=3, on_step=None):
    """Like test_nano_vllm_spec_graph._run, but every output in the order the
    frontend gets it: each core.step()'s list (and whatever the core's
    output_sink took during it, put there by the sink) as one entry."""
    steps: list[list] = []
    pending = list(enumerate(prompts))
    count = 0
    while pending or core.has_work():
        if pending and count % arrive_every == 0:
            req_id, prompt = pending.pop(0)
            core.add_request(EngineRequest(req_id, list(prompt), SAMPLING))
        steps.append([])
        if on_step is not None:
            on_step(count, steps[-1])
        steps[-1].extend(core.step())
        count += 1
    return steps


def _streams(steps, requests):
    streams = {index: [] for index in range(requests)}
    for outputs in steps:
        for output in outputs:
            assert output.error is None, output.error
            if output.token_id is not None:
                streams[output.req_id].append(output.token_id)
    return [streams[index] for index in range(requests)]


def _first_token_places(steps):
    """For each step with a first token and another request's token: whether
    every first token came before every other token."""
    seen, places = set(), []
    for outputs in steps:
        firsts = [index for index, output in enumerate(outputs) if output.req_id not in seen]
        others = [index for index, output in enumerate(outputs) if output.req_id in seen]
        seen.update(output.req_id for output in outputs)
        if firsts and others:
            places.append(max(firsts) < min(others))
    return places


@pytest.mark.parametrize("drafter", [False, True])
def test_first_tokens_come_first_and_the_tokens_stay(tmp_path, target, drafter):
    """A step lists its decode rows before its prompt rows: without the
    setting a prompt's first token comes after the decode rows' tokens (a
    cycle's several per row); with it, before them."""
    _, path = target
    prompts = list(PROMPTS.values()) * 2
    expected, _ = _run(_core(path), prompts)

    def run(first):
        core = _spec_core(path, tmp_path, first_tokens_first=first) if drafter else _core(
            path, max_num_batched_tokens=8, first_tokens_first=first
        )
        return _drive(core, prompts)

    before, after = run(False), run(True)
    assert _streams(before, len(prompts)) == _streams(after, len(prompts)) == expected
    assert False in _first_token_places(before)
    assert _first_token_places(after) and all(_first_token_places(after))


def test_tokens_collected_before_a_launch_go_out_before_it(tmp_path, target):
    """EngineCore.output_sink: the tokens a step collects before its launch
    (a cycle after a plain step, a plain step after a cycle) go to the sink
    before that launch; the step returns the rest. The streams are the same."""
    _, path = target
    prompts = list(PROMPTS.values())
    expected, _ = _run(_core(path), prompts)
    core = _scripted(_spec_core(path, tmp_path), [1, 3, 3, 1, 4, 2])
    state = {"launched": False, "outputs": None, "sunk": 0}
    launch = core.model_runner.launch

    def spy_launch(*args, **kwargs):
        state["launched"] = True
        return launch(*args, **kwargs)

    def sink(outputs):
        assert not state["launched"] and outputs
        state["outputs"].extend(outputs)
        state["sunk"] += 1

    def on_step(_count, outputs):
        state["launched"], state["outputs"] = False, outputs

    core.model_runner.launch = spy_launch
    core.output_sink = sink
    steps = _drive(core, prompts, on_step=on_step)
    assert _streams(steps, len(prompts)) == expected
    assert state["sunk"] > 0


@pytest.mark.parametrize("drain", [False, True])
def test_requests_that_came_during_the_wait_join_the_step(tmp_path, target, drain):
    """A request that comes while a step waits for the step in flight (the
    test adds it during that collect, as the core process's pipe reader
    would): with drain_after_collect the step launched next has its prompt,
    without it the step after. The streams are the same."""
    _, path = target
    prompts = list(PROMPTS.values())
    expected, _ = _run(_core(path), prompts)
    # A budget the late prompt always fits in: only the drain decides its step.
    core = _scripted(_spec_core(path, tmp_path, budget=64, drain_after_collect=drain), [3, 1, 3, 4, 1, 2])
    late = EngineRequest(len(prompts) - 1, list(prompts[-1]), SAMPLING)
    state = {"launched": False, "step": 0, "added": None, "first_launch": None}
    launch, collect = core.model_runner.launch, core.model_runner.collect

    def spy_launch(seqs, *args, **kwargs):
        state["launched"] = True
        if state["first_launch"] is None and any(seq.seq_id == late.req_id for seq in seqs):
            state["first_launch"] = state["step"]
        return launch(seqs, *args, **kwargs)

    def spy_collect(handle):
        tokens = collect(handle)
        # A collect before this step's launch, with sequences decoding.
        if state["added"] is None and not state["launched"] and core.scheduler.running:
            core.add_request(late)
            state["added"] = state["step"]
        return tokens

    def on_step(count, _outputs):
        state["launched"], state["step"] = False, count

    core.model_runner.launch, core.model_runner.collect = spy_launch, spy_collect
    steps = _drive(core, prompts[:-1], arrive_every=1, on_step=on_step)
    assert state["added"] is not None
    assert state["first_launch"] == state["added"] + (0 if drain else 1)
    assert _streams(steps, len(prompts)) == expected


SETTINGS = ("first_tokens_first", "send_collected_early", "drain_after_collect")


def test_the_settings(monkeypatch):
    """None (the default) is the model's own; the environment can set each."""
    config = NanoVLLMConfig(model_name="m")
    assert [getattr(config, name) for name in SETTINGS] == [None] * 3
    assert [getattr(NanoVLLMConfig.from_yaml(None), name) for name in SETTINGS] == [None] * 3
    for value, expected in (("true", True), ("false", False), ("none", None)):
        for name in SETTINGS:
            monkeypatch.setenv(name.upper(), value)
        assert [getattr(NanoVLLMConfig.from_yaml(None), name) for name in SETTINGS] == [expected] * 3


def test_llama_keeps_them_off_unless_set(target):
    _, path = target
    assert [getattr(_core(path), name) for name in SETTINGS] == [False] * 3
    core = _core(path, **dict.fromkeys(SETTINGS, True))
    assert [getattr(core, name) for name in SETTINGS] == [True] * 3
