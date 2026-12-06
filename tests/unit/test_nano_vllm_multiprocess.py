"""engine.multiprocess: the engine core in a spawned process, end to end on CPU.

A tiny real Llama and tokenizer are saved to disk; the core process loads the
model, the test process keeps the tokenizer, detokenization and HTTP.
"""

import asyncio
import json
import sys
import time
from contextlib import aclosing
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_llama import build_tiny_llama, build_tiny_tokenizer, real_transformers_available  # noqa: E402

if not real_transformers_available():  # pragma: no cover - stubbed transformers
    pytest.skip("needs the real transformers stack", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.engine import NanoLlamaEngine  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from serving.nano_vllm.server import NanoVLLMServer  # noqa: E402

GREEDY = SamplingOptions(max_tokens=6, temperature=0.0, ignore_eos=True)
PROMPTS = ["explain tests they catch regressions", "write good code", "hi"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_llama")
    tokenizer = build_tiny_tokenizer()
    build_tiny_llama(len(tokenizer)).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def _config(model_dir, multiprocess, **overrides):
    values = dict(
        model_name=str(model_dir),
        device="cpu",
        attention_backend="torch",
        linear_backend="torch",
        use_triton=False,
        max_model_len=64,
        max_new_tokens=16,
        kvcache_block_size=4,
        num_kvcache_blocks=64,
        max_num_seqs=4,
        max_num_batched_tokens=8,
        multiprocess=multiprocess,
        eager_load=True,
        enable_metrics=True,
    )
    values.update(overrides)
    return NanoVLLMConfig(**values)


async def _generate_all(engine):
    try:
        return await asyncio.gather(*(engine.generate_async(p, GREEDY) for p in PROMPTS))
    finally:
        await engine.shutdown()


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_core_process_matches_the_in_process_engine(model_dir, async_scheduling):
    expected = []
    for multiprocess in (False, True):
        engine = NanoLlamaEngine(
            _config(model_dir, multiprocess, async_scheduling=async_scheduling and multiprocess)
        )
        engine.initialize()
        assert engine.fast_stream_output is False  # Llama's own (config.fast_stream_output None)
        results = asyncio.run(_generate_all(engine))
        expected.append([(r.token_ids, r.text, r.finish_reason) for r in results])
        if multiprocess:
            assert engine.core is None and engine.model is None  # all in the child
            assert not engine._core_process.process.is_alive()  # shut down
    assert expected[0] == expected[1]
    assert all(len(ids) == 6 for ids, _, _ in expected[1])


@pytest.mark.parametrize("prefix_cache", [False, True])
def test_core_process_serves_the_hybrid_model_as_the_in_process_engine(tmp_path, prefix_cache):
    """Qwen3.5's hybrid model (state slots, state checkpoints with the prefix
    cache) behind the core process: the same tokens and text as in process."""
    from tiny_qwen35 import write_toy_checkpoint

    write_toy_checkpoint(tmp_path)
    build_tiny_tokenizer().save_pretrained(tmp_path)
    prompts = PROMPTS + [PROMPTS[0] + " write good code"]  # shares a prefix with the first
    results = []
    for multiprocess in (False, True):
        config = _config(tmp_path, multiprocess, async_scheduling=True, enable_prefix_cache=prefix_cache,
                         num_state_checkpoints=4 if prefix_cache else 0)
        engine = NanoLlamaEngine(config)
        engine.initialize()
        # Qwen3.5's own fast_stream_output (off since Q7l), from the core process's ready message too.
        assert engine.fast_stream_output is False and engine._backend_decode is None

        async def run():
            try:
                first = await engine.generate_async(prompts[0], GREEDY)  # cached before the rest arrive
                rest = await asyncio.gather(*(engine.generate_async(p, GREEDY) for p in prompts[1:]))
                return [first, *rest]
            finally:
                await engine.shutdown()

        results.append([(r.token_ids, r.text, r.finish_reason) for r in asyncio.run(run())])
    assert results[0] == results[1]
    assert all(len(ids) == 6 for ids, _, _ in results[1])


def test_fast_stream_output_streams_the_hybrid_models_text_as_before(tmp_path):
    """config.fast_stream_output on and off in
    the core process: the same tokens, text and streamed deltas."""
    from tiny_qwen35 import write_toy_checkpoint

    write_toy_checkpoint(tmp_path)
    build_tiny_tokenizer().save_pretrained(tmp_path)
    results = []
    for fast in (False, True):
        engine = NanoLlamaEngine(_config(tmp_path, True, async_scheduling=True, fast_stream_output=fast))
        engine.initialize()
        assert engine.fast_stream_output is fast

        async def run():
            try:
                outputs = []
                for prompt in PROMPTS:
                    async with aclosing(engine.generate_stream_async(prompt, GREEDY)) as stream:
                        outputs.append([(o.text, o.token_ids, o.finish_reason) async for o in stream])
                return outputs
            finally:
                await engine.shutdown()

        results.append(asyncio.run(run()))
    assert results[0] == results[1]
    assert all(len(r) >= 6 for r in results[1])


@pytest.mark.parametrize("reader", [False, True])
def test_core_process_with_a_pipe_reader_matches_the_in_process_engine(model_dir, reader):
    """config.core_reader_thread and tokenize_in_thread: the same tokens and text."""
    expected = []
    for multiprocess in (False, True):
        config = _config(model_dir, multiprocess, async_scheduling=multiprocess,
                         core_reader_thread=reader and multiprocess, tokenize_in_thread=reader)
        engine = NanoLlamaEngine(config)
        engine.initialize()

        async def run():
            try:
                seqs = [await engine.prepare_request_async(p, GREEDY) for p in PROMPTS]
                assert [s.prompt_token_ids for s in seqs] == [engine.prepare_request(p, GREEDY).prompt_token_ids for p in PROMPTS]
                return await asyncio.gather(*(engine.generate_async(p, GREEDY) for p in PROMPTS))
            finally:
                await engine.shutdown()

        expected.append([(r.token_ids, r.text, r.finish_reason) for r in asyncio.run(run())])
        if multiprocess:
            assert not engine._core_process.process.is_alive()  # the shutdown went through the reader
    assert expected[0] == expected[1]


@pytest.mark.parametrize("reader", [False, True])
def test_core_process_with_the_latency_settings_matches_and_traces(model_dir, tmp_path, monkeypatch, reader):
    """first_tokens_first, send_collected_early and drain_after_collect in
    the core process: the same tokens and text as in process. The step trace
    has each request's way in (submitted, inbox, add) and each outputs
    message's way out (the core's send, the frontend's message, dispatch)."""
    expected = []
    path = tmp_path / "trace.jsonl"
    for multiprocess in (False, True):
        settings = dict(first_tokens_first=True, send_collected_early=True, drain_after_collect=True)
        config = _config(model_dir, multiprocess, async_scheduling=multiprocess,
                         core_reader_thread=reader and multiprocess, **(settings if multiprocess else {}))
        if multiprocess:
            monkeypatch.setenv("NANO_STEP_TRACE", str(path))
        engine = NanoLlamaEngine(config)
        engine.initialize()
        expected.append([(r.token_ids, r.text, r.finish_reason) for r in asyncio.run(_generate_all(engine))])
    assert expected[0] == expected[1]
    core = [json.loads(line) for line in path.read_text().splitlines()]
    frontend = [json.loads(line) for line in Path(str(path) + ".frontend").read_text().splitlines()]
    times = {}
    for event in core + frontend:
        if event["ev"] in ("submitted", "inbox", "add"):
            times.setdefault(event["req"], {})[event["ev"]] = event["t"]
    assert len(times) == len(PROMPTS)
    assert all(t["submitted"] <= t["inbox"] <= t["add"] for t in times.values())
    sends = [e for e in core if e["ev"] == "send"]
    messages = [e for e in frontend if e["ev"] == "message"]
    dispatches = [e for e in frontend if e["ev"] == "dispatch"]
    assert 0 < len(dispatches) <= len(messages) <= len(sends)
    assert [e["n"] for e in dispatches] == [e["n"] for e in messages[: len(dispatches)]]
    assert [e["n"] for e in messages] == [e["n"] for e in sends[: len(messages)]]
    # After each dispatch, once the event loop has streamed its tokens.
    streamed = [e for e in frontend if e["ev"] == "streamed"]
    assert len(dispatches) - 1 <= len(streamed) <= len(dispatches)
    assert [e["n"] for e in streamed] == [e["n"] for e in dispatches[: len(streamed)]]
    assert all(s["t"] >= d["t"] for s, d in zip(streamed, dispatches))


@pytest.mark.parametrize("reader", [False, True])
def test_core_process_aborts_closed_streams_and_reports_stats(model_dir, reader):
    engine = NanoLlamaEngine(_config(model_dir, True, max_new_tokens=60, core_reader_thread=reader))
    engine.initialize()

    async def scenario():
        try:
            seq = engine.prepare_request(PROMPTS[0], SamplingOptions(max_tokens=50, temperature=0.0, ignore_eos=True))
            async with aclosing(engine.stream_request(seq)) as stream:
                await stream.__anext__()
                await stream.__anext__()
            assert seq.finish_reason == "abort"
            # The core sends its stats when it goes idle again.
            deadline = time.monotonic() + 10
            while engine.stats().get("num_running", 1) or engine.stats().get("kv_blocks_used", 1):
                assert time.monotonic() < deadline, engine.stats()
                await asyncio.sleep(0.02)
            return await engine.generate_async(PROMPTS[1], GREEDY)
        finally:
            await engine.shutdown()

    result = asyncio.run(scenario())
    assert len(result.token_ids) == 6
    assert engine.stats()["prefix_query_tokens"] > 0


@pytest.mark.parametrize("threads", [False, True])
def test_server_streams_through_the_core_process(model_dir, threads):
    server = NanoVLLMServer(_config(model_dir, True, core_reader_thread=threads, tokenize_in_thread=threads,
                                    tokenize_batch=threads))
    body = {"prompt": PROMPTS[0], "max_tokens": 5, "temperature": 0.0, "stream": True,
            "ignore_eos": True, "stream_options": {"include_usage": True}}
    with TestClient(server.app) as client:
        assert client.get("/ready").json()["status"] == "ready"
        response = client.post("/v1/completions", json=body)
        payloads = [
            json.loads(line[len("data: "):])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        assert client.post("/start_profile").status_code == 200  # forwarded to the core
        assert client.post("/stop_profile").status_code == 200
    assert payloads[-1]["usage"]["completion_tokens"] == 5
    assert payloads[-2]["choices"][0]["finish_reason"] == "length"
    assert not server.engine._core_process.process.is_alive()
