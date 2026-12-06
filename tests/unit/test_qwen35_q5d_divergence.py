"""Q5d's fork analysis: benchmarks/qwen35/q5d_divergence.py on made-up runs."""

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


D = _load("q5d_divergence")
workloads = _load("make_eval_workloads")


class _Tokenizer:
    """A token per whitespace-separated word; Qwen3.5's chat template, thinking off or on."""

    bos_token = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n{tail}"

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=text.split())


def test_the_exact_test_of_equal_chances():
    assert D.multinomial_exact([5, 5, 5]) == pytest.approx(1.0)
    assert D.multinomial_exact([0, 0, 6]) == pytest.approx(3 / 3**6)  # the three all-in-one-cell outcomes
    assert D.multinomial_exact([4, 1, 3]) == pytest.approx(D.multinomial_exact([3, 4, 1]))
    assert D.multinomial_exact([0, 0, 0]) == 1.0


def test_forks_count_tokens_before_the_first_difference():
    f = D.forks(["abcd", "same", "xy"], ["abXd", "same", "xyz"], [4, 2, 2])
    assert (f["texts"], f["identical"], f["forked"]) == (3, 1, 2)
    assert f["first"] == [2.0, 2.0]  # "abcd" parts at character 2 of 4 (2 tokens); "xy" ends where "xyz" goes on
    assert f["tokens_a_fork"] == pytest.approx((2 + 2 + 2) / 2)  # the identical text's 2 tokens count too
    assert D.forks(["a"], ["a"], [5])["tokens_a_fork"] is None
    assert D.normal_gap(21) == 9  # |b - c| = 11 is the first with p < 0.05
    assert D.normal_gap(0) == 0


def _result(texts, input_lens, output_lens=None):
    return {"generated_texts": texts, "input_lens": input_lens, "output_lens": output_lens or [10] * len(texts)}


def test_the_command_reports_patterns_splits_and_reruns(tmp_path):
    results = tmp_path / "results"
    run = results / "q5d-20261205-000000-colab"
    tests = [("Natalia sold 48 clips. How many?", "#### 72"), ("Weng earns $12 an hour.", "#### 10"),
             ("A big question?", "#### 1,000")]
    workloads.write_files(_Tokenizer(), run / "workloads" / "eval", tests, ["warm one"])
    tokens = json.loads((run / "workloads" / "eval" / "answers.json").read_text())["files"]
    prompt_tokens = tokens["gsm8k_eval_c64.jsonl"]["prompt_tokens"]
    (run / "serve").mkdir()
    outputs = {"vllm_q5d": ["\\boxed{72}", "so it is \\boxed{10}", "\\boxed{1000}"],
               "nano_q5d": ["\\boxed{72}", "so it was \\boxed{11}", "\\boxed{1000}"],
               "nano_q5d_int8": ["\\boxed{72}", "so it is \\boxed{10}", "\\boxed{1000}"]}
    for server, texts in outputs.items():
        with gzip.open(run / "serve" / f"{server}_gsm8k_eval_c64.itls.json.gz", "wt") as f:
            json.dump(_result(texts, prompt_tokens, [3, 5, 3]), f)
    for name, label, texts in (("s1-a", "vllm_w4a", ["a b", "c d"]), ("s2-b", "vllm_w4a", ["a b", "c e"]),
                               ("s3-c", "nano_w4a", ["a b", "c d"])):
        (results / name / "serve").mkdir(parents=True)
        (results / name / "serve" / f"{label}_w2b.raw.json").write_text(json.dumps(_result(texts, [4, 4])))
    out = run / "q5d_divergence.md"
    done = subprocess.run([sys.executable, str(BENCH / "q5d_divergence.py"), str(run), "--out", str(out)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    text = out.read_text()
    assert "| right, wrong, right | 1 |" in text and "| right, right, right | 2 |" in text
    # Problem 1: "so it is" against "so it was" parts at character 6 of 19, in 5 tokens: token 1.6, shown as 2.
    assert "| 1 | 10 | 10 (boxed, 5 tokens) | 11 (boxed, 5 tokens) | right | 2 | vLLM bf16 |" in text
    assert "| the engines: nano bf16 against vLLM bf16 | 2 / 3 | 1 |" in text
    assert "| vllm - vllm | 1 | 0.50 / 0.50 / 0.50 |" in text
    assert "| s1:vllm_w4a | s2:vllm_w4a | 1 / 2 |" in text
