"""config.tokenize_batch (Q4o): the tokenizer
thread encodes every prompt waiting for it in one call. The ids are those of
one prompt at a time; a prompt that gives no tokens fails alone; a request
that goes away holds up no other."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_llama import build_tiny_llama, build_tiny_tokenizer, real_transformers_available  # noqa: E402

if not real_transformers_available():  # pragma: no cover - stubbed transformers
    pytest.skip("needs the real transformers stack", allow_module_level=True)

from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.engine import InvalidRequestError, NanoLlamaEngine  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402

SAMPLING = SamplingOptions(max_tokens=4, temperature=0.0)
PROMPTS = ["explain tests they catch regressions", "write good code", "hi", "good tests catch code regressions"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_llama_tokenize")
    tokenizer = build_tiny_tokenizer()
    build_tiny_llama(len(tokenizer)).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def _engine(model_dir, **overrides) -> NanoLlamaEngine:
    config = NanoVLLMConfig(**{
        **dict(
            model_name=str(model_dir), device="cpu", attention_backend="torch", linear_backend="torch",
            use_triton=False, max_model_len=64, max_new_tokens=8, kvcache_block_size=4, num_kvcache_blocks=64,
            max_num_seqs=4, max_num_batched_tokens=8, tokenize_in_thread=True, tokenize_batch=True,
        ),
        **overrides,
    })
    engine = NanoLlamaEngine(config)
    engine.initialize()
    return engine


def _spy_batches(engine) -> list[int]:
    sizes: list[int] = []
    encode_batch = engine._encode_batch

    def spy(prompts):
        sizes.append(len(prompts))
        return encode_batch(prompts)

    engine._encode_batch = spy
    return sizes


def test_prompts_waiting_together_go_in_one_batch_with_the_same_ids(model_dir, tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    monkeypatch.setenv("NANO_STEP_TRACE", str(path))
    engine = _engine(model_dir)
    sizes = _spy_batches(engine)

    async def run():
        try:
            together = await asyncio.gather(*(engine.prepare_request_async(p, SAMPLING) for p in PROMPTS))
            alone = await engine.prepare_request_async(PROMPTS[0], SAMPLING)
            return together, alone
        finally:
            await engine.shutdown()

    together, alone = asyncio.run(run())
    expected = [engine.prepare_request(p, SAMPLING).prompt_token_ids for p in PROMPTS]
    assert [seq.prompt_token_ids for seq in together] == expected
    assert alone.prompt_token_ids == expected[0]
    assert sizes == [len(PROMPTS), 1]
    events = [json.loads(line) for line in Path(str(path) + ".frontend").read_text().splitlines()]
    threaded = [e for e in events if e["ev"] == "tokenized" and "encode" in e]
    assert [e["batch"] for e in threaded] == [len(PROMPTS)] * len(PROMPTS) + [1]
    assert all(e["received"] <= e["encode"][0] <= e["encode"][1] <= e["t"] for e in threaded)


def test_a_prompt_without_tokens_fails_alone(model_dir):
    engine = _engine(model_dir)
    prompts = ["hi", "", "write good code"]

    async def run():
        try:
            return await asyncio.gather(
                *(engine.prepare_request_async(p, SAMPLING) for p in prompts), return_exceptions=True
            )
        finally:
            await engine.shutdown()

    first, empty, last = asyncio.run(run())
    assert isinstance(empty, InvalidRequestError)
    assert first.prompt_token_ids == engine.prepare_request("hi", SAMPLING).prompt_token_ids
    assert last.prompt_token_ids == engine.prepare_request("write good code", SAMPLING).prompt_token_ids


def test_a_request_that_goes_away_holds_up_no_other(model_dir):
    engine = _engine(model_dir)
    sizes = _spy_batches(engine)

    async def run():
        try:
            tasks = [asyncio.ensure_future(engine.prepare_request_async(p, SAMPLING)) for p in PROMPTS]
            await asyncio.sleep(0)  # each prompt waits for the batch
            tasks[1].cancel()
            return await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await engine.shutdown()

    results = asyncio.run(run())
    assert isinstance(results[1], asyncio.CancelledError)
    for index in (0, 2, 3):
        assert results[index].prompt_token_ids == engine.prepare_request(PROMPTS[index], SAMPLING).prompt_token_ids
    assert sizes == [len(PROMPTS)]


def test_without_it_the_thread_takes_one_prompt_at_a_time(model_dir):
    engine = _engine(model_dir, tokenize_batch=False)
    sizes = _spy_batches(engine)

    async def run():
        try:
            return await asyncio.gather(*(engine.prepare_request_async(p, SAMPLING) for p in PROMPTS))
        finally:
            await engine.shutdown()

    seqs = asyncio.run(run())
    assert [seq.prompt_token_ids for seq in seqs] == [engine.prepare_request(p, SAMPLING).prompt_token_ids for p in PROMPTS]
    assert sizes == []


def test_the_setting(monkeypatch):
    assert NanoVLLMConfig(model_name="m").tokenize_batch is False
    monkeypatch.setenv("TOKENIZE_BATCH", "true")
    assert NanoVLLMConfig.from_yaml(None).tokenize_batch is True
