"""config.core_reader_thread: the core process's loop with a thread reading the
pipe (core._serve_with_reader). While a step runs, requests far past the OS
pipe's buffer (64 KB on Linux, a few kilobytes more on macOS) still go in
without the frontend waiting; utility calls and the shutdown run between steps."""

import multiprocessing
import sys
import threading
from collections import deque
from pathlib import Path

import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from serving.nano_vllm import core as core_module  # noqa: E402
from serving.nano_vllm.core import EngineRequest, RequestOutput  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402

PROMPT_TOKENS = 5000  # about 25 KB pickled: three fill a Linux pipe
REQUESTS = 24


class _SlowCore:
    """Stands in for EngineCore: its first step waits until the test lets it go."""

    def __init__(self):
        self._inbox = deque()
        self.release = threading.Event()
        self.stepping = threading.Event()
        self.steps = 0

    def add_request(self, request):
        self._inbox.append(("add", request))

    def abort_requests(self, req_ids):
        self._inbox.append(("abort", req_ids))

    def has_work(self):
        return bool(self._inbox)

    def step(self):
        self.steps += 1
        self.stepping.set()
        self.release.wait(30)
        outputs = []
        while self._inbox:
            kind, payload = self._inbox.popleft()
            if kind == "add":
                outputs.append(RequestOutput(payload.req_id, token_id=7, finish_reason="length"))
        return outputs

    def stats(self):
        return {"steps": self.steps}

    def _trace_event(self, event, **fields):
        pass


def test_requests_go_in_while_a_step_runs_and_utilities_run_between_steps():
    inbox, to_core = multiprocessing.Pipe(duplex=False)
    from_core, outbox = multiprocessing.Pipe(duplex=False)
    core = _SlowCore()
    loop = threading.Thread(target=core_module._serve_with_reader, args=(core, inbox, outbox), daemon=True)
    loop.start()
    sampling = SamplingOptions(max_tokens=1)
    to_core.send(("add", EngineRequest(0, [1] * PROMPT_TOKENS, sampling)))
    assert core.stepping.wait(10)  # the first step is running and holds on
    sent = threading.Event()

    def frontend():
        for req_id in range(1, REQUESTS):
            to_core.send(("add", EngineRequest(req_id, [100_000 + req_id] * PROMPT_TOKENS, sampling)))
        to_core.send(("utility", 0, "stats"))
        sent.set()

    threading.Thread(target=frontend, daemon=True).start()
    # Far more than the pipe holds, all sent while the step still runs.
    assert sent.wait(10)
    assert core.steps == 1
    core.release.set()
    finished, utility = set(), None
    while len(finished) < REQUESTS or utility is None:
        assert from_core.poll(10)
        message = from_core.recv()
        if message[0] == "outputs":
            finished.update(output.req_id for output in message[1])
        elif message[0] == "utility":
            utility = message[2]
    assert finished == set(range(REQUESTS))
    assert utility["steps"] >= 1
    to_core.send(("shutdown",))
    loop.join(10)
    assert not loop.is_alive()


class _EarlyCore(_SlowCore):
    """Hands its first output to output_sink in the middle of a step (as
    EngineCore does with tokens it collects before its launch), the rest when
    the step ends."""

    output_sink = None

    def step(self):
        self.steps += 1
        outputs = []
        while self._inbox:
            kind, payload = self._inbox.popleft()
            if kind == "add":
                self.output_sink([RequestOutput(payload.req_id, token_id=5)])
                outputs.append(RequestOutput(payload.req_id, token_id=6, finish_reason="length"))
        return outputs


def test_tokens_a_step_hands_over_early_go_out_before_its_own():
    """send_collected_early: the sink's message reaches the frontend before
    the step's own, each a whole ("outputs", ...) message."""
    inbox, to_core = multiprocessing.Pipe(duplex=False)
    from_core, outbox = multiprocessing.Pipe(duplex=False)
    core = _EarlyCore()
    core.output_sink = lambda outputs: core_module._send_outputs(core, outbox, outputs, None, early=True)
    loop = threading.Thread(target=core_module._serve_with_reader, args=(core, inbox, outbox), daemon=True)
    loop.start()
    to_core.send(("add", EngineRequest(3, [1, 2], SamplingOptions(max_tokens=2))))
    tokens = []
    while len(tokens) < 2:
        assert from_core.poll(10)
        message = from_core.recv()
        assert message[0] == "outputs"
        tokens += [output.token_id for output in message[1]]
    assert tokens == [5, 6]
    to_core.send(("shutdown",))
    loop.join(10)
    assert not loop.is_alive()


def test_the_loop_ends_when_the_frontend_goes_away():
    inbox, to_core = multiprocessing.Pipe(duplex=False)
    _, outbox = multiprocessing.Pipe(duplex=False)
    loop = threading.Thread(target=core_module._serve_with_reader, args=(_SlowCore(), inbox, outbox), daemon=True)
    loop.start()
    to_core.close()  # EOF on the core's end
    loop.join(10)
    assert not loop.is_alive()
