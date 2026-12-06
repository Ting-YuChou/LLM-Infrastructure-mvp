"""Q5d's GSM8K accuracy helpers: benchmarks/qwen35/make_eval_workloads.py with made-up
problems and a whitespace tokenizer, gsm8k_score.py on made-up outputs, q5d_table.py on a made-up run."""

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


workloads = _load("make_eval_workloads")
G = _load("gsm8k_score")


class _Tokenizer:
    """A token per whitespace-separated word; Qwen3.5's chat template, thinking off or on."""

    bos_token = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n{tail}"

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=text.split())


TESTS = [
    ("Natalia sold 48 clips. How many?", "She sold 48/2 = <<48/2=24>>24.\n#### 72"),
    (" Weng earns $12 an hour. ", "12/60 = $<<12/60=0.2>>0.2 a minute.\n#### 10"),
    ("A big question with more words in it?", "Work.\n#### 1,000"),
]


def _write(tmp_path):
    return workloads.write_files(_Tokenizer(), tmp_path, TESTS, ["warm one", "warm two"])


def test_a_reference_is_the_text_after_its_last_marks():
    assert workloads.reference("Work.\n#### 1,000 ") == "1,000"
    with pytest.raises(ValueError):
        workloads.reference("no final answer")
    with pytest.raises(ValueError):
        workloads.reference("work ####  ")


def test_both_files_hold_every_problem_in_order_and_answers_repeat_their_prompt_tokens(tmp_path):
    manifest = _write(tmp_path)
    answers = json.loads((tmp_path / "answers.json").read_text())
    assert answers["answers"] == ["72", "10", "1,000"]
    for name, thinking in (("gsm8k_eval_c64.jsonl", False), ("gsm8k_eval_think_c64.jsonl", True)):
        prompts = [json.loads(line)["prompt"] for line in (tmp_path / name).read_text().splitlines()]
        assert len(prompts) == 3 and manifest["files"][name]["thinking"] is thinking
        assert prompts[1].startswith("<|im_start|>user\nWeng earns $12 an hour.\n" + workloads.INSTRUCTION)
        assert prompts[0].endswith("<think>\n" if thinking else "</think>\n\n")
        info = answers["files"][name]
        assert info["thinking"] is thinking
        assert info["prompt_tokens"] == [len(p.split()) for p in prompts]
        assert manifest["files"][name]["tokens_max"] == max(info["prompt_tokens"])
    warm = [json.loads(line)["prompt"] for line in (tmp_path / "warmup.jsonl").read_text().splitlines()]
    assert len(warm) == 2 and warm[0].endswith("</think>\n\n")  # the warm-up thinks off
    assert manifest["answers"]["problems"] == 3


@pytest.mark.parametrize("text, value", [
    ("18", 18.0),
    ("\\$1,234.00", 1234.0),
    ("18 \\text{ dollars}", 18.0),
    ("\\text{\\textbf{42}}", 42.0),
    ("x = 5", 5.0),
    ("2 \\times 3 = 6", 6.0),
    ("\\frac{3}{4}", 0.75),
    ("-\\dfrac{1}{2}", -0.5),
    ("25\\%", 25.0),
    ("1{,}000", 1000.0),
    ("1\\,000", 1000.0),
    ("−12", -12.0),
    ("\\text{no}", None),
])
def test_a_final_answer_becomes_its_number(text, value):
    assert G.to_number(text) == value


def test_the_last_complete_box_counts():
    assert G.last_boxed("first \\boxed{1} then \\boxed{\\frac{1}{2}} end") == "\\frac{1}{2}"
    assert G.last_boxed("\\boxed{7} and a cut \\boxed{8") == "7"  # an unclosed box: the one before it
    assert G.last_boxed("\\fbox{9}") == "9"
    assert G.last_boxed("no box") is None


def test_thinking_answers_come_from_after_the_reasoning():
    closed = "maybe \\boxed{3}? no.</think>\n\nThe answer is \\boxed{4}."
    assert G.extract(closed, thinking=True) == (4.0, "boxed")
    unclosed = "reasoning ... \\boxed{3} and then it ran out"
    assert G.extract(unclosed, thinking=True) == (None, "none")  # it never answered
    assert G.extract(unclosed, thinking=False) == (3.0, "boxed")
    assert G.extract("So she has 1,250 left.", thinking=False) == (1250.0, "last_number")
    assert G.extract("\\boxed{\\text{none}} but 12 apples", thinking=False) == (12.0, "last_number")
    assert G.extract("no digits", thinking=False) == (None, "none")


def _result(texts, input_lens, output_lens=None):
    return {"generated_texts": texts, "input_lens": input_lens,
            "output_lens": output_lens or [10] * len(texts)}


def test_scores_check_the_order_count_cut_outputs_and_failures():
    answers = ["72", "10", "1,000"]
    result = _result(["\\boxed{72}", "it is 11", ""], [5, 6, 7], [100, 2048, 0])
    scored = G.score(result, answers, [5, 6, 7], thinking=False, max_tokens=2048)
    t = scored["totals"]
    assert [r["correct"] for r in scored["rows"]] == [True, False, False]
    assert (t["correct"], t["boxed"], t["last_number"], t["none"], t["failed"]) == (1, 1, 1, 1, 1)
    assert (t["truncated"], t["truncated_correct"], t["unclosed"]) == (1, 0, None)
    assert t["accuracy"] == pytest.approx(1 / 3)
    lo, hi = t["ci95"]
    assert lo < 1 / 3 < hi
    with pytest.raises(ValueError, match="order"):
        G.score(result, answers, [5, 7, 6], thinking=False)
    with pytest.raises(ValueError, match="3 outputs for 2"):
        G.score(result, answers[:2], None, thinking=False)
    assert G.score(_result(["\\boxed{1000.0}"], [1]), ["1,000"], [1], thinking=False)["rows"][0]["correct"]


def test_unclosed_reasoning_is_counted_with_thinking_on():
    result = _result(["a</think>\\boxed{72}", "still thinking 10"], [1, 2])
    t = G.score(result, ["72", "10"], [1, 2], thinking=True)["totals"]
    assert (t["correct"], t["unclosed"], t["none"]) == (1, 1, 1)


def test_mcnemar_exact_and_the_paired_interval():
    assert G.mcnemar(0, 0) == 1.0
    assert G.mcnemar(5, 5) == 1.0
    assert G.mcnemar(1, 9) == pytest.approx(2 * 11 / 1024)  # 2 * (C(10,0) + C(10,1)) / 2^10
    assert G.mcnemar(9, 1) == G.mcnemar(1, 9)
    assert 0 < G.mcnemar(600, 719) < 0.002  # big counts stay exact (no float underflow)

    def rows(flags):
        return [{"correct": f, "value": 1.0 if f else 2.0} for f in flags]

    a = rows([True] * 8 + [False] * 2)
    b = rows([True] * 7 + [False, True, True])
    r = G.paired(a, b)
    assert (r["a_only"], r["b_only"]) == (1, 2)
    assert r["diff"] == pytest.approx(0.1)
    lo, hi = r["ci95"]
    assert lo < 0.1 < hi
    assert r["same_answer"] == 7
    assert G.first_difference("abcd", "abXd") == 2 and G.first_difference("ab", "ab") is None
    assert G.first_difference("ab", "abc") == 2


def test_the_command_writes_a_score_file_and_a_line(tmp_path):
    _write(tmp_path)
    tokens = json.loads((tmp_path / "answers.json").read_text())["files"]["gsm8k_eval_c64.jsonl"]["prompt_tokens"]
    kept = tmp_path / "nano_q5d_gsm8k_eval_c64.itls.json.gz"
    with gzip.open(kept, "wt") as f:
        json.dump(_result(["\\boxed{72}", "\\boxed{10}", "\\boxed{999}"], tokens), f)
    out = tmp_path / "score.json"
    done = subprocess.run(
        [sys.executable, str(BENCH / "gsm8k_score.py"), str(kept), "--answers", str(tmp_path / "answers.json"),
         "--file", "gsm8k_eval_c64.jsonl", "--max-tokens", "2048", "--out", str(out)],
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    line = json.loads(done.stdout.removeprefix("Q35_GSM8K "))
    assert line["label"] == "nano_q5d_gsm8k_eval_c64" and line["correct"] == 2
    assert json.loads(out.read_text())["totals"]["max_tokens"] == 2048


def test_the_table_scores_a_run_and_judges_the_gate(tmp_path):
    run = tmp_path / "q5d-run"
    _write(run / "workloads" / "eval")
    serve = run / "serve"
    serve.mkdir(parents=True)
    tokens = json.loads((run / "workloads" / "eval" / "answers.json").read_text())["files"]
    outputs = {"vllm_q5d": ["\\boxed{72}", "\\boxed{10}", "\\boxed{1000}"],
               "nano_q5d": ["\\boxed{72}", "\\boxed{10}", "\\boxed{1000}"],
               "nano_q5d_int8": ["\\boxed{72}", "\\boxed{10}", "\\boxed{7}"]}
    for server, texts in outputs.items():
        with gzip.open(serve / f"{server}_gsm8k_eval_c64.itls.json.gz", "wt") as f:
            json.dump(_result(texts, tokens["gsm8k_eval_c64.jsonl"]["prompt_tokens"]), f)
        (serve / f"{server}_gsm8k_eval_c64.json").write_text(json.dumps({"completed": 3, "failed": 0}))
    done = subprocess.run([sys.executable, str(BENCH / "q5d_table.py"), str(run), "--out", str(run / "t.md")],
                          capture_output=True, text=True, timeout=60, cwd=BENCH)
    assert done.returncode == 0, done.stderr
    text = (run / "t.md").read_text()
    assert "| nano int8 | 66.67 |" in text and "| vLLM bf16 | 100.00 |" in text
    # One problem of three lost: -33.33 pp, more than the gate allows.
    assert "nano int8 - vLLM bf16 = -33.33 pp" in text and "**fail**" in text
    assert "#2: reference 1,000, vLLM bf16 1000 (boxed, 10 tokens), nano int8 7 (boxed" in text
    assert "gsm8k_eval_think" not in text.split("## The gate")[0]  # no thinking run: no thinking table
