"""The chat_template option of the nano server (added for Qwen3.5; the
default keeps the "role: content" prompt)."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.server import ChatMessage, NanoVLLMServer  # noqa: E402


class TemplateTokenizer:
    chat_template = "{{ a template }}"
    bos_token = "<s>"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        self.calls.append((messages, tokenize, add_generation_prompt, enable_thinking))
        turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return "<s>" + turns + "<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n\n")


class Engine:
    initialized = True

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer


MESSAGES = [ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content="hi")]


def _server(tokenizer, **overrides):
    return NanoVLLMServer(NanoVLLMConfig(eager_load=False, **overrides), engine=Engine(tokenizer))


def test_default_chat_prompt_is_the_legacy_one():
    tokenizer = TemplateTokenizer()
    assert NanoVLLMConfig().chat_template == "legacy"
    assert _server(tokenizer)._format_chat_prompt(MESSAGES) == "system: be brief\nuser: hi\nassistant:"
    assert not tokenizer.calls


def test_auto_uses_the_tokenizers_template_without_its_bos():
    tokenizer = TemplateTokenizer()
    prompt = _server(tokenizer, chat_template="auto")._format_chat_prompt(MESSAGES)
    assert prompt == (
        "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert tokenizer.calls == [(
        [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}], False, True, False,
    )]


def test_auto_passes_enable_thinking():
    tokenizer = TemplateTokenizer()
    prompt = _server(tokenizer, chat_template="auto", chat_enable_thinking=True)._format_chat_prompt(MESSAGES)
    assert prompt.endswith("<|im_start|>assistant\n")


def test_auto_without_a_template_falls_back_to_legacy():
    class Plain:
        chat_template = None

    for tokenizer in (Plain(), None):
        prompt = _server(tokenizer, chat_template="auto")._format_chat_prompt(MESSAGES)
        assert prompt == "system: be brief\nuser: hi\nassistant:"


def test_chat_template_is_validated_and_read_from_the_environment(monkeypatch):
    with pytest.raises(ValueError, match="chat_template"):
        NanoVLLMConfig(chat_template="chatml")
    monkeypatch.setenv("CHAT_TEMPLATE", "auto")
    monkeypatch.setenv("CHAT_ENABLE_THINKING", "true")
    config = NanoVLLMConfig.from_yaml(None)
    assert config.chat_template == "auto" and config.chat_enable_thinking is True


def test_the_serving_options_of_the_qwen_line_come_from_the_environment(monkeypatch):
    """S17/S18: the core's pipe reader, the tokenize thread and the backlog
    budget, off unless set; the backlog budget sizes the largest step."""
    config = NanoVLLMConfig.from_yaml(None)
    assert not config.core_reader_thread and not config.tokenize_in_thread
    assert config.backlog_prefill_tokens == 0 and config.max_step_tokens == config.max_num_batched_tokens
    monkeypatch.setenv("ENGINE_CORE_READER_THREAD", "true")
    monkeypatch.setenv("TOKENIZE_IN_THREAD", "true")
    monkeypatch.setenv("MAX_NUM_BATCHED_TOKENS", "1536")
    monkeypatch.setenv("BACKLOG_PREFILL_TOKENS", "16384")
    monkeypatch.setenv("BACKLOG_MAX_NUM_BATCHED_TOKENS", "8192")
    config = NanoVLLMConfig.from_yaml(None)
    assert config.core_reader_thread and config.tokenize_in_thread
    assert (config.backlog_prefill_tokens, config.backlog_max_num_batched_tokens) == (16384, 8192)
    assert config.max_step_tokens == 8192
    monkeypatch.setenv("BACKLOG_PREFILL_TOKENS", "0")
    assert NanoVLLMConfig.from_yaml(None).max_step_tokens == 1536


def test_a_request_may_ask_for_more_tokens_only_when_the_environment_says_so():
    """Q7's long outputs: max_tokens stays at most 4096 by default; REQUEST_MAX_TOKENS,
    read when server.py is imported (a fresh interpreter here), raises the limit."""
    import os
    import subprocess

    from pydantic import ValidationError

    from serving.nano_vllm.server import REQUEST_MAX_TOKENS, ChatCompletionRequest, CompletionRequest

    if "REQUEST_MAX_TOKENS" not in os.environ:
        assert REQUEST_MAX_TOKENS == 4096
        CompletionRequest(prompt="p", max_tokens=4096)
        for request in (
            lambda: CompletionRequest(prompt="p", max_tokens=4097),
            lambda: ChatCompletionRequest(messages=[ChatMessage(role="user", content="p")], max_tokens=4097),
        ):
            with pytest.raises(ValidationError):
                request()
    src = str(Path(__file__).parent.parent.parent / "src")
    code = (
        f"import sys; sys.path.insert(0, {src!r})\n"
        "from serving.nano_vllm.server import ChatCompletionRequest, ChatMessage, CompletionRequest\n"
        "CompletionRequest(prompt='p', max_tokens=16384)\n"
        "ChatCompletionRequest(messages=[ChatMessage(role='user', content='p')], max_tokens=16384)\n"
        "try:\n"
        "    CompletionRequest(prompt='p', max_tokens=16385)\n"
        "except Exception:\n"
        "    print('limited')\n"
    )
    env = {**os.environ, "REQUEST_MAX_TOKENS": "16384"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "limited"
