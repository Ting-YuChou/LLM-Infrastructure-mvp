"""Q7's long-output helpers: benchmarks/qwen35/make_long_workloads.py with
made-up MATH rows and a whitespace tokenizer, and long_positions.py on made-up
detailed results."""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks" / "qwen35"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


workloads = _load("make_long_workloads")
positions = _load("long_positions")


class _Tokenizer:
    """A token per whitespace-separated word; Qwen3.5's chat template."""

    bos_token = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        tail = "" if enable_thinking else "<think>\n\n</think>\n\n"
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n{tail}"

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=text.split())


def test_the_hardest_problems_keep_their_order_and_get_the_instruction():
    rows = [
        {"problem": " p1 ", "level": 5},
        {"problem": "p2", "level": 4},
        {"problem": "p3", "level": "Level 5"},
        {"problem": "p4", "level": "5"},
    ]
    texts = workloads.hardest(rows)
    assert texts == [f"{p}\n{workloads.INSTRUCTION}" for p in ("p1", "p3", "p4")]


def test_the_levels_and_the_warm_up_get_disjoint_problems():
    texts = [f"t{i}" for i in range(10)]
    files = workloads.split(texts, levels={1: 2, 16: 3}, warmup=4)
    assert files == {
        "math_think_c1.jsonl": ["t0", "t1"],
        "math_think_c16.jsonl": ["t2", "t3", "t4"],
        "warmup.jsonl": ["t5", "t6", "t7", "t8"],
    }
    with pytest.raises(ValueError):
        workloads.split(texts[:8], levels={1: 2, 16: 3}, warmup=4)


def test_every_file_is_rendered_with_thinking_on(tmp_path):
    files = workloads.split([f"problem {i} words" for i in range(6)], levels={1: 1, 16: 2}, warmup=3)
    manifest = workloads.write_files(_Tokenizer(), tmp_path, files)
    lines = (tmp_path / "math_think_c16.jsonl").read_text().splitlines()
    prompts = [json.loads(line)["prompt"] for line in lines]
    assert len(prompts) == 2 and all(p.endswith("<|im_start|>assistant\n") for p in prompts)
    assert "</think>" not in prompts[0]  # thinking stays on: no empty think block
    assert manifest["files"]["math_think_c1.jsonl"]["prompts"] == 1
    assert json.loads((tmp_path / "manifest.json").read_text())["files"]["warmup.jsonl"]["thinking"] is True


def _result():
    """Two requests: one token a chunk (8 tokens: the first, then 7 chunks), and three a
    chunk (7 tokens: the first, then 2 chunks)."""
    return {
        "output_lens": [8, 7, 5],
        "input_lens": [3, 3, 3],
        "ttfts": [0.1, 0.2, 0.0],
        "latencies": [1.0, 1.0, 0.0],
        "start_times": [0.0, 0.5, 0.9],
        "itls": [[0.01] * 3 + [0.02] * 4, [0.06, 0.12], []],  # the third failed: no chunks
        "generated_texts": ["a" * 100, "b" * 100, ""],
        "errors": ["", "", "timeout"],
    }


def test_latencies_go_to_the_buckets_their_positions_start_in():
    summary = positions.summarize(_result(), buckets=(0, 4, 16), window=4)
    assert summary["requests"] == 2 and summary["output_tokens"] == 15
    assert summary["positions"] == "estimated"  # the second request sends 3 tokens a chunk
    first, second = summary["per_request"]
    assert first["per_chunk"] == 1.0 and second["per_chunk"] == 3.0
    # Request 1: chunks start at positions 1..7 (1, 2, 3 in [0, 4), 4..7 in [4, 16)).
    # Request 2: chunks start at 1 and 4.
    low, high = summary["buckets"]
    assert (low["from"], low["to"], low["tokens"]) == (0, 4, 3 + 3)
    assert high["tokens"] == 4 + 3
    assert low["ms_per_token"] == pytest.approx((0.03 + 0.06) / 6 * 1e3, abs=1e-3)  # rounded to 1 us
    assert high["ms_per_token"] == pytest.approx((0.08 + 0.12) / 7 * 1e3, abs=1e-3)
    assert first["ms_per_token_by_window"] == [10.0, 20.0]  # windows of 4 positions: 1-3, 4-7
    assert low["chunk_ms_p50"] == pytest.approx(10.0)


def test_one_token_a_chunk_counts_as_exact_positions():
    result = {"output_lens": [5], "itls": [[0.01] * 4]}
    assert positions.summarize(result)["positions"] == "exact"


def test_the_raw_file_becomes_a_summary_and_a_compact_copy(tmp_path):
    raw = tmp_path / "nano_w4_c1.raw.json"
    raw.write_text(json.dumps(_result()))
    done = subprocess.run(
        [sys.executable, str(BENCH / "long_positions.py"), str(raw), "--label", "nano_w4_c1", "--buckets", "0,4,16"],
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("Q35_POSITIONS ")
    assert not raw.exists()
    summary = json.loads((tmp_path / "nano_w4_c1.positions.json").read_text())
    assert summary["label"] == "nano_w4_c1" and len(summary["buckets"]) == 2
    with gzip.open(tmp_path / "nano_w4_c1.itls.json.gz", "rt") as f:
        kept = json.load(f)
    assert "generated_texts" not in kept and kept["errors"] == ["timeout"]
    assert kept["itls"][1] == [0.06, 0.12]
