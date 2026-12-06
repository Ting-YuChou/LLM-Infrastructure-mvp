#!/usr/bin/env python3
"""Long-reasoning prompts for Q7 (run_qwen35.sh's think workload).

The spec workloads stop at 256 output tokens and stay under 2,800 tokens in all;
these let a request think for thousands of tokens. MATH-500's level-5 problems
(HuggingFaceH4/MATH-500, the hardest fifth of the MATH test split's sample) with
thinking on, as Qwen's math prompt asks: the problem, then "Please reason step by
step, and put your final answer within \\boxed{}." Rendered with Qwen3.5's chat
template (make_spec_workloads.render), sent with --skip-chat-template, so every
server tokenizes the same text.

Files (one {"prompt": ...} per line, `vllm bench serve --dataset-name custom`):
math_think_c1.jsonl (LEVELS[1] problems) and math_think_c16.jsonl (LEVELS[16]
others), in the dataset's order; warmup.jsonl holds further problems (a few
tokens each in the warm-up, so its thinking never gets long); manifest.json.

  python make_long_workloads.py --model <target dir> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_spec_workloads import render  # noqa: E402

DATASET = "math_think"
LEVELS = {1: 4, 16: 32}  # problems per concurrency level: c=1 4, c=16 two per client
WARMUP_PROMPTS = 16
MATH_LEVEL = 5
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def math_problems() -> list[dict]:
    from datasets import load_dataset

    return [dict(row) for row in load_dataset("HuggingFaceH4/MATH-500", split="test")]


def level_of(row: dict) -> int:
    """A row's level: MATH-500 stores 1-5, the MATH dataset itself "Level 1".."Level 5"."""
    return int(str(row.get("level", "")).removeprefix("Level").strip() or 0)


def hardest(rows: list[dict], level: int = MATH_LEVEL) -> list[str]:
    """The problems of one level, in the dataset's order, each with Qwen's math instruction."""
    return [f"{row['problem'].strip()}\n{INSTRUCTION}" for row in rows if level_of(row) == level]


def split(texts: list[str], levels: dict[int, int] = LEVELS, warmup: int = WARMUP_PROMPTS) -> dict[str, list[str]]:
    """Disjoint slices: each level's problems, then the warm-up's."""
    wanted = sum(levels.values()) + warmup
    if len(texts) < wanted:
        raise ValueError(f"{len(texts)} problems, the levels and the warm-up need {wanted}")
    out, start = {}, 0
    for level, count in levels.items():
        out[f"{DATASET}_c{level}.jsonl"] = texts[start : start + count]
        start += count
    out["warmup.jsonl"] = texts[start : start + warmup]
    return out


def write_files(tokenizer, out: Path, files: dict[str, list[str]]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"template": "qwen3.5 chat, enable_thinking=True", "source": f"HuggingFaceH4/MATH-500 level {MATH_LEVEL}",
                "instruction": INSTRUCTION, "files": {}}
    for name, texts in files.items():
        prompts = [render(tokenizer, text, thinking=True) for text in texts]
        body = "".join(json.dumps({"prompt": prompt}) + "\n" for prompt in prompts)
        (out / name).write_text(body)
        lengths = [len(tokenizer(prompt, add_special_tokens=True).input_ids) for prompt in prompts]
        manifest["files"][name] = {
            "prompts": len(prompts),
            "thinking": True,
            "tokens_min": min(lengths),
            "tokens_median": int(statistics.median(lengths)),
            "tokens_max": max(lengths),
            "sha256": hashlib.sha256(body.encode()).hexdigest(),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="target model dir (its tokenizer)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    manifest = write_files(tokenizer, args.out, split(hardest(math_problems())))
    for name, info in manifest["files"].items():
        print(
            f"Q35_WORKLOAD {name}: {info['prompts']} prompts, thinking {info['thinking']}, "
            f"{info['tokens_min']}/{info['tokens_median']}/{info['tokens_max']} tokens (min/median/max)"
        )


if __name__ == "__main__":
    main()
