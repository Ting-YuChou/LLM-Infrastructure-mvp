"""compile_log.py: a warning for every Triton compile once the engine serves,
only when NANO_LOG_COMPILES asks for it; Triton's own hooks stand in for a
fake module here (the GPU run exercises the real ones)."""

import logging
import sys
import types
from pathlib import Path

import pytest

# The nano_vllm package imports numpy and torch.
pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from serving.nano_vllm import compile_log  # noqa: E402


@pytest.fixture
def fake_triton(monkeypatch):
    runtime = types.SimpleNamespace(jit_cache_hook=None, jit_post_compile_hook=None)
    module = types.ModuleType("triton")
    module.knobs = types.SimpleNamespace(runtime=runtime)
    monkeypatch.setitem(sys.modules, "triton", module)
    monkeypatch.setattr(compile_log, "_installed", False)
    return runtime


def test_nothing_is_installed_unless_asked(fake_triton, monkeypatch):
    monkeypatch.delenv(compile_log.COMPILE_LOG_ENV, raising=False)
    assert compile_log.log_compiles_from_now() is False
    assert fake_triton.jit_cache_hook is None and fake_triton.jit_post_compile_hook is None


def test_each_compile_is_logged_and_earlier_hooks_still_run(fake_triton, monkeypatch, caplog):
    monkeypatch.setenv(compile_log.COMPILE_LOG_ENV, "1")
    seen = []
    fake_triton.jit_cache_hook = lambda **kwargs: seen.append("before") or False
    fake_triton.jit_post_compile_hook = lambda **kwargs: seen.append("after")
    assert compile_log.log_compiles_from_now() is True
    assert compile_log.log_compiles_from_now() is True  # once a process
    fn = types.SimpleNamespace(name="_gdn_prefill_rule_kernel")
    with caplog.at_level(logging.WARNING, logger=compile_log.__name__):
        assert fake_triton.jit_cache_hook(key=(), repr="kernel(slots: *i64)", fn=fn) is False  # still compiles
        fake_triton.jit_post_compile_hook(key=(), repr="kernel(slots: *i64)", fn=fn)
    assert seen == ["before", "after"]
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "_gdn_prefill_rule_kernel" in message and "slots: *i64" in message


def test_without_triton_nothing_happens(monkeypatch):
    monkeypatch.setenv(compile_log.COMPILE_LOG_ENV, "1")
    monkeypatch.setattr(compile_log, "_installed", False)
    monkeypatch.setitem(sys.modules, "triton", None)  # import fails
    assert compile_log.log_compiles_from_now() is False
