"""config.fast_stream_output: the frontend
streams with less work a token and the same results.

- _backend_decode takes a fast tokenizer's backend decode only when it decodes
  the probe as the tokenizer's own decode does;
- _BackendDetokenizer gives IncrementalDetokenizer's deltas and flush with a
  byte-level BPE (as Qwen and Llama 3), a SentencePiece-like BPE (Metaspace,
  byte fallback) and a word-level tokenizer, on encoded text and random ids;
- _OutputProcessor with drop_sent gives the same deltas, stop and finish;
- the server's SSE body is byte for byte the same with the setting on and off
  (completions and chat, with usage), and a cut-off stream's token estimate too;
- the setting: None is the model's own (off for every model since Q7l), env.
"""

import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_llama import build_tiny_tokenizer, real_transformers_available  # noqa: E402

if not real_transformers_available():  # pragma: no cover - stubbed transformers
    pytest.skip("needs the real transformers stack", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from serving.nano_vllm import server as server_module  # noqa: E402
from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.engine import (  # noqa: E402
    IncrementalDetokenizer,
    StreamOutput,
    _backend_decode,
    _BackendDetokenizer,
    _OutputProcessor,
)
from serving.nano_vllm.server import NanoVLLMServer, _StreamState  # noqa: E402

CORPUS = [
    "The quick brown fox jumps over the lazy dog. " * 3,
    "def add(a, b):\n    return a + b  # sum\n\nprint(add(1, 2))\n",
    "Let x = 3. Then x^2 = 9, so the answer is \\boxed{9}.",
    "你好，世界。今天天气很好。我们来解一道数学题。",
    "Привет, мир! Как дела? Всё хорошо.",
    "Emoji: 👋🏽 👨‍👩‍👧 🇹🇼 ✅ and “quotes” — ‘done’ … ok",
    "<think>\nFirst, simplify.\n</think>\n\nThe result is 42.",
]
TEXTS = CORPUS + [
    "こんにちは、元気ですか？ 안녕하세요 🙂 مرحبا",  # scripts the training text lacks
    "Mixed: 1/2 + 1/3 = 5/6; e^{iπ} + 1 = 0\t\tend\r\n",
    "STOP here: a STOP, then </answer> and more text after it.",
]


def _byte_level_tokenizer():
    """A byte-level BPE (Qwen's and Llama 3's kind) with special and added tokens."""
    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=700,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator(CORPUS, trainer)
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>")
    tokenizer.add_tokens(["<think>", "</think>"])  # added but not special, as in Qwen3.5
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    return tokenizer


def _sentencepiece_like_tokenizer():
    """A Metaspace BPE with byte fallback and Llama 2's decoder: characters the
    vocabulary lacks come out as several byte tokens."""
    import json

    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    trainer_backend = Tokenizer(models.BPE(unk_token="<unk>"))
    trainer_backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first")
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", "<s>", "</s>"], show_progress=False)
    trainer_backend.train_from_iterator(CORPUS[:3], trainer)
    model = json.loads(trainer_backend.to_str())["model"]
    vocab = dict(model["vocab"])
    merges = [tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1)) for m in model["merges"]]
    for byte in range(256):
        vocab.setdefault(f"<0x{byte:02X}>", len(vocab))
    backend = Tokenizer(models.BPE(vocab, merges, unk_token="<unk>", byte_fallback=True))
    backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first")
    backend.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)]
    )
    backend.add_special_tokens(["<unk>", "<s>", "</s>"])
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    )


@pytest.fixture(scope="module", params=["byte_level", "sentencepiece", "word_level"])
def tokenizer(request):
    if request.param == "byte_level":
        return _byte_level_tokenizer()
    if request.param == "sentencepiece":
        return _sentencepiece_like_tokenizer()
    return build_tiny_tokenizer()


def _streams(tokenizer, seed=0):
    """(prompt ids, completion ids): encoded texts, the texts with special and
    added tokens in them, random ids, and a stream cut inside a character."""
    rng = random.Random(seed)
    encode = lambda text: list(tokenizer(text, add_special_tokens=False)["input_ids"])  # noqa: E731
    extra = sorted(set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder))
    vocab = len(tokenizer)
    prompt = encode("Question: what is the answer?")
    out = [(prompt, encode(text)) for text in TEXTS]
    for text in TEXTS[:4]:
        ids = encode(text)
        for _ in range(3):
            ids.insert(rng.randrange(len(ids) + 1), rng.choice(extra))
        out.append((prompt, ids))
    out += [([rng.randrange(vocab) for _ in range(rng.randrange(0, 8))], [rng.randrange(vocab) for _ in range(200)])
            for _ in range(20)]
    cut = encode("ok 👨‍👩‍👧")
    out.append((prompt, cut[:-1]))  # ends inside the emoji: flush gives what is left
    out.append(([], encode(TEXTS[3])))  # no prompt context
    return out


def test_the_backend_decode_is_taken_when_it_decodes_as_the_tokenizer(tokenizer):
    assert _backend_decode(tokenizer) is not None


def test_the_backend_decode_is_not_taken_when_the_tokenizer_decodes_otherwise(tokenizer):
    class Shouting(type(tokenizer)):
        def decode(self, token_ids, **kwargs):
            return super().decode(token_ids, **kwargs).upper()

    shouting = Shouting(tokenizer_object=tokenizer.backend_tokenizer)
    assert _backend_decode(shouting) is None

    class NoBackend:  # the engine tests' byte and list tokenizers
        def decode(self, token_ids, **kwargs):
            return ""

    assert _backend_decode(NoBackend()) is None


def test_the_probe_checks_a_spread_of_many_added_tokens():
    """Thousands of reserved tokens: the probe checks 512 of them, from one end
    of the added tokens to the other, so starting stays quick."""
    tokenizer = _byte_level_tokenizer()
    tokenizer.add_tokens([f"<reserved_{i}>" for i in range(2000)])
    reserved = set(tokenizer.convert_tokens_to_ids([f"<reserved_{i}>" for i in range(2000)]))
    seen = set()

    class Recording(type(tokenizer)):
        def decode(self, token_ids, **kwargs):
            seen.update(token_ids)
            return super().decode(token_ids, **kwargs)

    assert _backend_decode(Recording(tokenizer_object=tokenizer.backend_tokenizer)) is not None
    checked = sorted(seen & reserved)
    assert 500 <= len(checked) <= 512
    assert checked[-1] - checked[0] > 1900


def test_the_backend_detokenizer_gives_the_same_deltas(tokenizer):
    decode = _backend_decode(tokenizer)
    held = 0  # tokens whose text waits for the rest of a character
    for prompt, ids in _streams(tokenizer):
        old = IncrementalDetokenizer(tokenizer, prompt)
        new = _BackendDetokenizer(tokenizer, prompt, decode)
        deltas = [old.add(t) for t in ids]
        assert [new.add(t) for t in ids] == deltas
        assert new.flush() == old.flush()
        held += deltas.count("")
    if tokenizer.backend_tokenizer.decoder is not None:  # byte-level and byte fallback
        assert held > 0


@pytest.mark.parametrize("stop", [[], ["STOP"], ["\n\n", "</answer>"], ["ST", "STOP here"], ["。", "🙂"]])
def test_dropping_sent_text_gives_the_same_stream(tokenizer, stop):
    decode = _backend_decode(tokenizer)
    rng = random.Random(len(stop))
    for prompt, ids in _streams(tokenizer):
        old = _OutputProcessor(tokenizer, prompt, stop)
        new = _OutputProcessor(tokenizer, prompt, stop, backend_decode=decode, drop_sent=True)
        streamed = [[], []]
        for token in ids:
            if old.finished:
                break
            old.add_token(token)
            new.add_token(token)
            assert new.finished == old.finished
            if rng.random() < 0.7:  # deltas taken every token or every few
                streamed[0].append(old.take_delta())
                streamed[1].append(new.take_delta())
                assert streamed[1][-1] == streamed[0][-1]
        old.finish("length")
        new.finish("length")
        assert new.take_delta() == old.take_delta()
        assert new.finish_reason == old.finish_reason
        assert new.token_ids == old.token_ids
        assert len(new.text) <= max(len(m) for m in stop or [""])  # nothing already taken is kept


class _Engine:
    """prepare_request / stream_request with set texts, tricky for JSON."""

    TEXTS = ["Hello", ", \"quoted\"", " back\\slash", "\nnew line\t", " 你好 👋🏽", " ", "</script>", "",
             "\x01\x1f", " done"]

    def __init__(self, fast):
        self.initialized = True
        self.fast_stream_output = fast

    def initialize(self):
        self.initialized = True

    def prepare_request(self, prompt, sampling):
        return {"prompt": prompt}

    async def stream_request(self, seq, cut=None):
        for index, text in enumerate(self.TEXTS):
            yield StreamOutput(text=text, token_ids=[index], completion_tokens=index + 1)
        yield StreamOutput(text="", finished=True, finish_reason="length", prompt_tokens=3,
                           completion_tokens=len(self.TEXTS))


def _server(fast):
    return NanoVLLMServer(
        NanoVLLMConfig(served_model_name="nano \"test\" 模型", model_name="/tmp/not-used", eager_load=False,
                       enable_metrics=False),
        engine=_Engine(fast),
    )


@pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("usage", [False, True])
def test_the_sse_body_is_the_same_bytes(monkeypatch, endpoint, usage):
    monkeypatch.setattr(server_module.time, "time", lambda: 1700000000.123)
    body = {"max_tokens": 16, "stream": True}
    if usage:
        body["stream_options"] = {"include_usage": True}
    if endpoint == "/v1/completions":
        body["prompt"] = "hi"
    else:
        body["messages"] = [{"role": "user", "content": "hi"}]
    payloads = []  # the dicts dumped a stream: every chunk's, or with the setting a few
    dump = NanoVLLMServer._format_sse_payload
    monkeypatch.setattr(NanoVLLMServer, "_format_sse_payload",
                        lambda self, payload: payloads.append(payload) or dump(self, payload))
    streams, dumped = [], []
    for fast in (False, True):
        payloads.clear()
        with TestClient(_server(fast).app) as client:
            streams.append(client.post(endpoint, json=body).content)
        dumped.append(len(payloads))
    assert streams[1] == streams[0]
    # A chunk a token (an empty text too: the token was streamed), the final chunk, usage, [DONE].
    assert streams[0].count(b"data: ") == len(_Engine.TEXTS) + 2 + usage
    chat = endpoint.endswith("chat/completions")
    assert dumped == [len(_Engine.TEXTS) + 1 + usage, 1 + chat + 1 + usage]  # the template, chat's first chunk


def test_a_cut_off_stream_counts_the_same_tokens():
    old, new = _StreamState(), _StreamState()
    for text in _Engine.TEXTS:
        old.text += text
        new.pieces.append(text)
    assert new.streamed_text() == old.streamed_text() == "".join(_Engine.TEXTS)
    server = _server(True)
    assert server._stream_usage(new, "hi") == server._stream_usage(old, "hi")


def test_the_setting_is_the_models_own_unless_set(monkeypatch):
    from serving.nano_vllm.core import _model_default
    from serving.nano_vllm.model import NanoLlamaForCausalLM
    from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM

    assert NanoVLLMConfig.from_yaml(None).fast_stream_output is None
    assert _model_default(None, NanoQwen35ForCausalLM, "fast_stream_output") is False  # since Q7l
    assert _model_default(None, NanoLlamaForCausalLM, "fast_stream_output") is False
    assert _model_default(True, NanoQwen35ForCausalLM, "fast_stream_output") is True
    monkeypatch.setenv("FAST_STREAM_OUTPUT", "false")
    assert NanoVLLMConfig.from_yaml(None).fast_stream_output is False
    monkeypatch.setenv("FAST_STREAM_OUTPUT", "true")
    assert NanoVLLMConfig.from_yaml(None).fast_stream_output is True
