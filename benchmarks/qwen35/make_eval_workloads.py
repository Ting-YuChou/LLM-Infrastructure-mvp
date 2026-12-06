#!/usr/bin/env python3
"""GSM8K answer accuracy for Q5d (run_qwen35.sh's gsm8keval workloads).

Every problem of GSM8K's test split (openai/gsm8k "main", 1,319), with Qwen's math
instruction after it ("Please reason step by step, and put your final answer
within \\boxed{}.", make_long_workloads.INSTRUCTION). Rendered with Qwen3.5's chat
template (make_spec_workloads.render) and sent with --skip-chat-template, so every
server tokenizes the same text. gsm8k_score.py scores the servers' outputs (kept
by long_positions.py --keep-texts) against answers.json.

Files (one {"prompt": ...} per line, `vllm bench serve --dataset-name custom`):
- gsm8k_eval_c64.jsonl: every test problem in the dataset's order, thinking off;
- gsm8k_eval_think_c64.jsonl: the same problems, thinking on;
- answers.json: each problem's reference answer (its text after "####"), in the
  files' order, and per file its thinking setting and each prompt's tokens (a
  result's input_lens must repeat them: the check that its outputs are in the
  file's order);
- warmup.jsonl: WARMUP_PROMPTS train questions, thinking off, so the warm-up
  prefills none of the test prompts;
- manifest.json.

  python make_eval_workloads.py --model <target dir> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_long_workloads import INSTRUCTION  # noqa: E402
from make_spec_workloads import gsm8k_train, render  # noqa: E402

SOURCE = "openai/gsm8k main, test split"
LEVEL = 64  # the concurrency the files are sent at (run_qwen35.sh's spec_level: <dataset>_c<level>.jsonl)
DATASETS = {"gsm8k_eval": False, "gsm8k_eval_think": True}  # file prefix: thinking
WARMUP_PROMPTS = 64  # one batch of c=64


def gsm8k_test() -> list[tuple[str, str]]:
    from datasets import load_dataset

    return [(row["question"], row["answer"]) for row in load_dataset("openai/gsm8k", "main", split="test")]


def reference(answer: str) -> str:
    """A GSM8K answer's final number: its text after the last "####"."""
    _, mark, final = answer.rpartition("####")
    if not mark or not final.strip():
        raise ValueError(f"no final answer after '####' in {answer[-80:]!r}")
    return final.strip()


def problem(question: str) -> str:
    return f"{question.strip()}\n{INSTRUCTION}"


def write_files(tokenizer, out: Path, tests: list[tuple[str, str]], warmup: list[str]) -> dict:
    """The prompt files, answers.json and manifest.json in ``out``; returns the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"template": "qwen3.5 chat, enable_thinking per file", "source": SOURCE,
                "instruction": INSTRUCTION, "files": {}}
    answers = {"source": SOURCE, "answers": [reference(answer) for _, answer in tests], "files": {}}

    def write(name: str, texts: list[str], thinking: bool) -> list[int]:
        prompts = [render(tokenizer, text, thinking) for text in texts]
        body = "".join(json.dumps({"prompt": prompt}) + "\n" for prompt in prompts)
        (out / name).write_text(body)
        # vllm bench serve's input_lens count the same way: the tokenizer's ids with its special tokens.
        lengths = [len(tokenizer(prompt, add_special_tokens=True).input_ids) for prompt in prompts]
        manifest["files"][name] = {
            "prompts": len(prompts),
            "thinking": thinking,
            "tokens_min": min(lengths),
            "tokens_median": int(statistics.median(lengths)),
            "tokens_max": max(lengths),
            "sha256": hashlib.sha256(body.encode()).hexdigest(),
        }
        return lengths

    texts = [problem(question) for question, _ in tests]
    for dataset, thinking in DATASETS.items():
        name = f"{dataset}_c{LEVEL}.jsonl"
        answers["files"][name] = {"thinking": thinking, "prompt_tokens": write(name, texts, thinking)}
    write("warmup.jsonl", [problem(question) for question in warmup], thinking=False)
    body = json.dumps(answers)
    (out / "answers.json").write_text(body)
    manifest["answers"] = {"problems": len(answers["answers"]), "sha256": hashlib.sha256(body.encode()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="target model dir (its tokenizer)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    warmup = [question for question, _ in gsm8k_train()[:WARMUP_PROMPTS]]
    manifest = write_files(tokenizer, args.out, gsm8k_test(), warmup)
    print(f"Q35_WORKLOAD answers.json: {manifest['answers']['problems']} reference answers")
    for name, info in manifest["files"].items():
        print(
            f"Q35_WORKLOAD {name}: {info['prompts']} prompts, thinking {info['thinking']}, "
            f"{info['tokens_min']}/{info['tokens_median']}/{info['tokens_max']} tokens (min/median/max)"
        )


if __name__ == "__main__":
    main()
