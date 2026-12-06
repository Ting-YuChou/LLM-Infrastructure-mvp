"""Qwen3.5 through the engine core: state slots follow KV blocks, and what
the scheduler does to a sequence (chunked prefill, mixed steps, overlapped
steps, preemption) leaves its tokens those of an undisturbed greedy decode."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_qwen35 import write_toy_checkpoint  # noqa: E402

from serving.nano_vllm.block_manager import BlockManager  # noqa: E402
from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.core import EngineCore, EngineRequest, load_model, size_kv_cache  # noqa: E402
from serving.nano_vllm.model import NanoLlamaForCausalLM  # noqa: E402
from serving.nano_vllm.qwen35 import HybridPagedCache, NanoQwen35ForCausalLM  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.sequence import Sequence  # noqa: E402
from serving.nano_vllm.state_pool import StatePool  # noqa: E402

GREEDY = dict(temperature=0.0, top_p=1.0, top_k=-1)


def _config(path, **overrides):
    settings = dict(
        model_name=str(path),
        device="cpu",
        kvcache_block_size=4,
        num_kvcache_blocks=64,
        max_num_seqs=4,
        max_num_batched_tokens=16,
        max_model_len=256,
        attention_backend="torch",
        linear_backend="torch",
        eager_load=False,
    )
    return NanoVLLMConfig(**{**settings, **overrides})


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35") / "toy"
    write_toy_checkpoint(path)
    return path


def _prompts(count, length=9):
    generator = torch.Generator().manual_seed(11)
    return [torch.randint(0, 40, (length + 3 * i,), generator=generator).tolist() for i in range(count)]


def _greedy(model, prompt, max_tokens):
    """The static path, one sequence, nothing else running."""
    cache = model.new_cache(1, len(prompt) + max_tokens)
    logits = model.forward(torch.tensor([prompt]), cache)
    tokens = []
    for step in range(max_tokens):
        tokens.append(int(logits[0, -1].argmax()))
        if step + 1 < max_tokens:
            logits = model.forward(torch.tensor([[tokens[-1]]]), cache, start_pos=len(prompt) + step)
    return tokens


def _run(core, prompts, max_tokens, arrivals=None):
    """Tokens per request; request i is added before step ``arrivals[i]``."""
    arrivals = arrivals or [0] * len(prompts)
    tokens = {index: [] for index in range(len(prompts))}
    finished = set()
    step = 0
    while len(finished) < len(prompts):
        for index, prompt in enumerate(prompts):
            if arrivals[index] == step:
                core.add_request(EngineRequest(index, prompt, SamplingOptions(max_tokens=max_tokens, **GREEDY)))
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
            if output.finished:
                finished.add(output.req_id)
        step += 1
        assert step < 2000, "the engine stopped making progress"
    while core.has_work():  # an overlapped step still in flight
        core.step()
    return [tokens[index] for index in range(len(prompts))]


def test_load_model_picks_the_class_from_the_checkpoint(checkpoint, tmp_path):
    assert isinstance(load_model(_config(checkpoint)), NanoQwen35ForCausalLM)
    assert NanoLlamaForCausalLM is not NanoQwen35ForCausalLM
    with pytest.raises(FileNotFoundError):  # not a Qwen3.5 directory: the Llama loader's error
        load_model(_config(tmp_path / "missing"))


def test_engine_gives_the_model_a_state_pool_and_no_prefix_cache_without_checkpoints(checkpoint):
    for settings in (dict(enable_prefix_cache=False), dict(num_state_checkpoints=0)):
        config = _config(checkpoint, **settings)
        core = EngineCore(config, load_model(config))
        assert isinstance(core.block_manager, StatePool)
        assert not core.block_manager.enable_prefix_cache
        assert isinstance(core.paged_cache, HybridPagedCache)
        assert core.paged_cache.num_state_slots == config.max_num_seqs
        assert len(core.paged_cache.keys) == 1
        assert core.stats()["state_slots"] == 4 and core.stats()["state_slots_used"] == 0
        assert core.stats()["state_checkpoints"] == 0


def test_kv_sizing_on_cpu_is_the_default(checkpoint):
    config = _config(checkpoint, num_kvcache_blocks=0)
    assert size_kv_cache(config, load_model(config)) == 1024


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("scheduling", ["mixed", "prefill_first"])
def test_engine_tokens_are_the_static_paths(checkpoint, scheduling, async_scheduling):
    """Four requests arriving at different steps: prompts longer than the
    step's token budget prefill in chunks, beside the decodes of the others."""
    config = _config(checkpoint, scheduling=scheduling, async_scheduling=async_scheduling,
                     max_num_batched_tokens=8)
    core = EngineCore(config, load_model(config))
    prompts = _prompts(4)
    expected = [_greedy(core.model, prompt, 20) for prompt in prompts]
    assert _run(core, prompts, 20, arrivals=[0, 0, 3, 7]) == expected
    assert core.block_manager.num_free_state_slots == 4
    assert core.block_manager.num_free_blocks == core.block_manager.num_blocks


def test_the_engine_extends_a_short_rope_table_to_its_max_model_len(checkpoint):
    """A model loaded for 16 positions under an engine of 256 (nano_q35.py
    loads one model for engines of several lengths): the table grows before
    any step, and tokens past position 16 are those of a model loaded for
    256. Without it the positions past the table read out of bounds (Q7a's
    offline decode at 8k-32k)."""
    config = _config(checkpoint)
    short = NanoQwen35ForCausalLM.from_pretrained(
        checkpoint, device="cpu", attention_backend="torch", linear_backend="torch", max_model_len=16
    )
    assert short.rope_cos.shape[0] == 16
    core = EngineCore(config, short)
    assert short.rope_cos.shape[0] >= config.max_model_len
    assert short.rope_sin.shape[0] == short.rope_cos.shape[0]
    full = load_model(config)
    assert torch.equal(short.rope_cos, full.rope_cos) and torch.equal(short.rope_sin, full.rope_sin)
    prompts = _prompts(2, length=13)
    expected = [_greedy(full, prompt, 12) for prompt in prompts]  # positions up to 37
    assert _run(core, prompts, 12) == expected


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_the_step_trace_records_every_request_and_step(checkpoint, tmp_path, monkeypatch, async_scheduling):
    """NANO_STEP_TRACE: a line per request taken in, step launched (with its
    decode rows and prompt chunks) and step collected; the tokens are the
    same as without it, and without it nothing is written."""
    import json

    config = _config(checkpoint, async_scheduling=async_scheduling, max_num_batched_tokens=8)
    prompts = _prompts(4)
    untraced = _run(EngineCore(config, load_model(config)), prompts, 6, arrivals=[0, 0, 3, 7])
    path = tmp_path / "trace.jsonl"
    monkeypatch.setenv("NANO_STEP_TRACE", str(path))
    core = EngineCore(config, load_model(config))
    assert _run(core, prompts, 6, arrivals=[0, 0, 3, 7]) == untraced
    events = [json.loads(line) for line in path.read_text().splitlines()]
    adds = [e for e in events if e["ev"] == "add"]
    assert [(e["req"], e["prompt"]) for e in adds] == [(i, len(p)) for i, p in enumerate(prompts)]
    launches = {e["step"]: e for e in events if e["ev"] == "launch"}
    collected = [e["step"] for e in events if e["ev"] == "collect"]
    assert sorted(collected) == sorted(launches)  # each step collected once
    for i, prompt in enumerate(prompts):
        chunks = [chunk for step in sorted(launches) for chunk in launches[step]["chunks"] if chunk[0] == i]
        assert sum(chunk[2] for chunk in chunks) == len(prompt)  # the prompt in order, chunk by chunk
        assert [chunk[1] for chunk in chunks] == [sum(c[2] for c in chunks[:k]) for k in range(len(chunks))]
    assert sum(e["decode"] for e in launches.values()) == 4 * 5  # every token after the first
    assert all(e["started"] <= e["t"] for e in launches.values())
    monkeypatch.delenv("NANO_STEP_TRACE")
    path.unlink()
    _run(EngineCore(config, load_model(config)), prompts[:1], 2)
    assert not path.exists()


def test_the_python_profile_of_prompt_steps(checkpoint, tmp_path, monkeypatch):
    """NANO_PYTHON_PROFILE: cProfile's statistics of the launches of prompt
    steps, small ones and larger ones in files of their own; the same tokens."""
    import pstats

    from serving.nano_vllm import core as core_module

    config = _config(checkpoint, max_num_batched_tokens=8)
    prompts = _prompts(4)
    plain = _run(EngineCore(config, load_model(config)), prompts, 4, arrivals=[0, 0, 3, 7])
    path = tmp_path / "launch.prof"
    monkeypatch.setenv(core_module.PYTHON_PROFILE_ENV, str(path))
    monkeypatch.setattr(core_module, "PYTHON_PROFILE_DUMP_EVERY", 1)
    monkeypatch.setattr(core_module, "PYTHON_PROFILE_SMALL", 4)  # the 8-token steps count as large
    assert _run(EngineCore(config, load_model(config)), prompts, 4, arrivals=[0, 0, 3, 7]) == plain
    for name in (path, Path(str(path) + ".large")):
        stats = pstats.Stats(str(name))
        assert any(function == "forward_batch" for _, _, function in stats.stats), name


def test_the_profile_window_starts_after_enough_requests_and_stops_steps_later(checkpoint, monkeypatch):
    """NANO_PROFILE_WINDOW=after:count: cudaProfilerStart at the first step
    after `after` requests came in, cudaProfilerStop `count` steps later,
    once each; the tokens are the same as without it."""
    import torch

    config = _config(checkpoint, async_scheduling=True, max_num_batched_tokens=8)
    prompts = _prompts(4)
    plain = _run(EngineCore(config, load_model(config)), prompts, 6, arrivals=[0, 0, 3, 7])
    calls = []
    monkeypatch.setattr(torch.cuda.profiler, "start", lambda: calls.append(("start", core._step_count)))
    monkeypatch.setattr(torch.cuda.profiler, "stop", lambda: calls.append(("stop", core._step_count)))
    monkeypatch.setenv("NANO_PROFILE_WINDOW", "3:4")
    core = EngineCore(config, load_model(config))
    assert _run(core, prompts, 6, arrivals=[0, 0, 3, 7]) == plain
    (_, first), (_, last) = calls
    assert [name for name, _ in calls] == ["start", "stop"] and last == first + 4
    assert first == 5  # the third request is taken in during step 4, after its check


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_more_requests_than_state_slots_wait_for_one(checkpoint, async_scheduling):
    config = _config(checkpoint, max_num_seqs=2, async_scheduling=async_scheduling)
    core = EngineCore(config, load_model(config))
    prompts = _prompts(5, length=5)
    expected = [_greedy(core.model, prompt, 6) for prompt in prompts]
    assert _run(core, prompts, 6) == expected
    assert core.block_manager.num_free_state_slots == 2


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("scheduling", ["mixed", "prefill_first"])
def test_preempted_sequences_recompute_their_state(checkpoint, scheduling, async_scheduling):
    """10 blocks of 4 slots for three requests growing to 9 + 16 tokens and
    more: decodes preempt, the victim gives up its state slot, and its
    recompute from position 0 rebuilds the state, tokens generated so far
    included."""
    config = _config(checkpoint, num_kvcache_blocks=10, scheduling=scheduling,
                     async_scheduling=async_scheduling, max_num_batched_tokens=8)
    core = EngineCore(config, load_model(config))
    preempted = []
    preempt = core.scheduler.preempt
    core.scheduler.preempt = lambda seq: (preempted.append(seq.seq_id), preempt(seq))[1]
    prompts = _prompts(3)
    expected = [_greedy(core.model, prompt, 16) for prompt in prompts]
    assert _run(core, prompts, 16) == expected
    assert preempted
    assert core.stats()["num_preemptions"] == len(preempted)
    assert core.block_manager.num_free_state_slots == 4
    assert core.block_manager.num_free_blocks == core.block_manager.num_blocks


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("max_batch", [4, 2])
def test_decode_graphs_give_the_static_paths_tokens(checkpoint, max_batch, async_scheduling):
    """Decode steps through the decode graphs' static buffers (on the CPU a
    "graph" is that step run eagerly, from the buffers): every row's state
    slot comes from them, three sequences in a graph of four leave a padded
    row on the null state slot, and with graphs of two rows at most the steps
    of three run outside the graphs."""
    config = _config(checkpoint, async_scheduling=async_scheduling)
    core = EngineCore(config, load_model(config))
    runner = core.model_runner
    runner.capture_decode_graphs(max_batch=max_batch, max_model_len=config.max_model_len)
    assert runner._graphs.longs.shape == (6, max_batch)
    replays = []
    replay = runner._replay
    runner._replay = lambda seqs, bucket, *rest: (replays.append((len(seqs), bucket)), replay(seqs, bucket, *rest))[1]
    prompts = _prompts(3)
    expected = [_greedy(core.model, prompt, 20) for prompt in prompts]
    assert _run(core, prompts, 20, arrivals=[0, 0, 6]) == expected
    if max_batch == 4:
        assert (3, 4) in replays and (2, 2) in replays
    else:
        assert {rows for rows, _ in replays} == {1, 2}
    assert core.block_manager.num_free_state_slots == 4


def test_decode_graphs_of_an_attention_only_model_have_no_state_row():
    """The sixth row of the graphs' buffers is the hybrid model's alone: a
    cache without state slots gets the buffers it always had, and its model
    no state slots."""
    from types import SimpleNamespace

    from serving.nano_vllm.kv_cache import PagedKVCache
    from serving.nano_vllm.model_runner import ModelRunner

    seen = []

    def forward_batch(input_ids, positions, cache, metadata):
        seen.append(metadata.state_slots)
        return torch.zeros(input_ids.numel(), 8)

    device = torch.device("cpu")
    model = SimpleNamespace(device=device, forward_batch=forward_batch)
    cache = PagedKVCache(
        num_layers=1, num_blocks=8, block_size=4, num_key_value_heads=1, head_dim=4,
        dtype=torch.float32, device=device,
    )
    manager = BlockManager(num_blocks=8, block_size=4, enable_prefix_cache=False)
    runner = ModelRunner(model, cache, manager, max_rows=4)
    runner.capture_decode_graphs(max_batch=4, max_model_len=16)
    assert runner._graphs.longs.shape == (5, 4)
    assert seen and all(slots is None for slots in seen)


def test_abort_releases_the_state_slot(checkpoint):
    config = _config(checkpoint)
    core = EngineCore(config, load_model(config))
    core.add_request(EngineRequest(0, _prompts(1)[0], SamplingOptions(max_tokens=50, **GREEDY)))
    for _ in range(3):
        core.step()
    assert core.block_manager.num_free_state_slots == 3
    core.abort_requests([0])
    while core.has_work():
        core.step()
    assert core.block_manager.num_free_state_slots == 4


# --- the pool on its own ---------------------------------------------------


def _seq(tokens=6):
    return Sequence(list(range(1, tokens + 1)), SamplingOptions(max_tokens=4))


def test_state_pool_assigns_and_reuses_slots():
    Sequence.block_size = 4
    pool = StatePool(BlockManager(num_blocks=16, block_size=4, enable_prefix_cache=False), 2)
    a, b, c = _seq(), _seq(), _seq()
    assert pool.can_allocate(a) == 0
    pool.allocate(a)
    pool.allocate(b)
    assert (a.state_slot, b.state_slot) == (0, 1)
    assert pool.can_allocate(c) == -1  # blocks are free, slots are not
    with pytest.raises(RuntimeError, match="state slot"):
        pool.allocate(c)
    assert not c.block_table
    pool.deallocate(a)
    pool.deallocate(a)  # the scheduler may release a finished sequence twice
    assert a.state_slot == -1 and pool.num_free_state_slots == 1
    pool.allocate(c)
    assert c.state_slot == 0
    assert pool.num_blocks == 16 and pool.block_size == 4  # the wrapped manager's


def test_state_pool_refuses_a_prefix_cache_without_checkpoints():
    with pytest.raises(ValueError, match="prefix cache"):
        StatePool(BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=True), 2)
    assert StatePool(BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=True), 2, 3).num_checkpoints == 3
    # Checkpoints are of no use to a manager that caches nothing.
    assert StatePool(BlockManager(num_blocks=4, block_size=4, enable_prefix_cache=False), 2, 3).num_checkpoints == 0
