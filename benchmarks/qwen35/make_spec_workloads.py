#!/usr/bin/env python3
"""Real-prompt workloads for Q4's speculative decoding (run_qwen35.sh's spec workloads).

A drafter's acceptance only shows on text it can predict, so these replace the
random-token prompts of the other workloads. The datasets and their readers are
Phase 3's (benchmarks/phase3/make_workloads.py, copied here because a run of this
line uploads benchmarks/qwen35 only): Alpaca instructions, HumanEval functions,
GSM8K questions and CNN/DailyMail articles to summarize (1,000-2,500 tokens),
rendered with Qwen3.5's chat template instead of Llama's.

Thinking is off (enable_thinking=False, the setting every other workload of this
line serves), except in gsm8k_think: GSM8K with thinking on, the setting the
DFlash drafter's card reports.

Two datasets share long prefixes, for speculative decoding next to the prefix
cache (the specpc workload), each prefix at least FEWSHOT_TOKENS / DOCQA_TOKENS[0]
tokens: vLLM's prefix cache of this hybrid model caches whole blocks of 576
tokens, nano's state checkpoints every 1,024 tokens of a long prompt, so shorter
shared prefixes hit in neither.
- fewshot: GSM8K test questions after one set of worked GSM8K train examples
  (a shared few-shot prompt, as a system prompt is).
- docqa: documents of consecutive CNN/DailyMail articles (each shorter than
  any of "long", so no article is in both; the test split has 2 articles of
  2,600-3,600 tokens) joined until a document has DOCQA_TOKENS tokens, as a
  retrieval step hands over several passages; each document with several
  questions after it, in rounds: every document's first question, then every
  document's second, ..., so a document's later questions come after its first
  one was prefilled (a few users asking about their documents).

Each concurrency level of a dataset gets its own slice (<dataset>_c<level>.jsonl,
one {"prompt": ...} per line, the format of `vllm bench serve --dataset-name
custom` with --skip-chat-template), so a level's prompts were not prefilled by an
earlier level, except where a dataset is too small (HumanEval's 164 problems: its
c=64 file is all of them). Qwen3.5's tokenizer adds no BOS, so the rendered text
is what every server tokenizes. warmup.jsonl holds Alpaca prompts no level uses.

  python make_spec_workloads.py --model <target dir> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

# Prompts per concurrency level (4 requests per client, at least 24).
LEVELS = {
    "alpaca": {1: 24, 4: 24, 16: 64, 64: 256},
    "humaneval": {1: 24, 4: 24, 16: 64, 64: 164},
    "gsm8k": {1: 24, 16: 64},
    "long": {1: 24, 16: 64},
    "gsm8k_think": {1: 24, 16: 64},
    "fewshot": {1: 24, 16: 64, 64: 256},
    "docqa": {1: 24, 16: 64, 64: 256},
}
WARMUP_PROMPTS = 16
LONG_TOKENS = (1000, 2500)  # article lengths kept for "long"
FEWSHOT_TOKENS = 2048  # the shared worked examples: the fewest examples with at least this many tokens
DOCQA_TOKENS = 2600  # a docqa document: articles shorter than LONG_TOKENS[0], joined until this many tokens
# Questions a document gets, in order; a level of n prompts asks the first n / documents of them.
DOCQA_QUESTIONS = (
    "Summarize the articles above in three sentences.",
    "Write a headline for each of the articles above.",
    "List the people named in the articles above and what each of them did.",
    "What is the main event each article above reports, and where and when did it happen?",
    "Which of the articles above matters most to a general reader, and why?",
    "List the numbers mentioned in the articles above and what each one counts.",
    "Write a short social media post that shares the articles above.",
    "What questions do the articles above leave unanswered?",
)
DOCQA_DOCUMENTS = {1: 6, 16: 16, 64: 32}  # documents per level; prompts / documents questions each


def alpaca() -> list[str]:
    from datasets import load_dataset

    rows = load_dataset("tatsu-lab/alpaca", split="train")
    return [row["instruction"] for row in rows.select(range(4000)) if not row["input"].strip()]


def gsm8k() -> list[str]:
    from datasets import load_dataset

    return [row["question"] for row in load_dataset("openai/gsm8k", "main", split="test")]


def gsm8k_train() -> list[tuple[str, str]]:
    from datasets import load_dataset

    return [(row["question"], row["answer"]) for row in load_dataset("openai/gsm8k", "main", split="train")]


def worked(answer: str) -> str:
    """A GSM8K answer without its calculator notes, its final number spelled out."""
    work, _, final = re.sub(r"<<[^>]*>>", "", answer).rpartition("####")
    return f"{work.strip()}\nThe answer is {final.strip()}."


def fewshot_prefix(tokenizer, examples: list[tuple[str, str]]) -> tuple[str, int, int]:
    """The worked examples every fewshot prompt starts with: the fewest of
    ``examples`` with at least FEWSHOT_TOKENS tokens, how many, and their tokens."""
    text = "Solve the math problem at the end. Here are worked examples of the format to follow."
    for count, (question, answer) in enumerate(examples, start=1):
        text += f"\n\nQuestion: {question}\nAnswer: {worked(answer)}"
        tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
        if tokens >= FEWSHOT_TOKENS:
            return text, count, tokens
    raise ValueError(f"{len(examples)} examples have fewer than {FEWSHOT_TOKENS} tokens")


def fewshot(prefix: str, questions: list[str]) -> list[str]:
    return [f"{prefix}\n\nNow solve this one.\n\nQuestion: {question}" for question in questions]


def humaneval() -> list[str]:
    from datasets import load_dataset

    rows = load_dataset("openai/openai_humaneval", split="test")
    return [
        "Complete the following Python function.\n\n```python\n" + row["prompt"].rstrip() + "\n```"
        for row in rows
    ]


def long_articles(tokenizer, wanted: int) -> list[str]:
    from datasets import load_dataset

    rows = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    texts = []
    for row in rows:
        tokens = len(tokenizer(row["article"], add_special_tokens=False).input_ids)
        if LONG_TOKENS[0] <= tokens <= LONG_TOKENS[1]:
            texts.append("Summarize the following news article in three sentences.\n\n" + row["article"])
        if len(texts) == wanted:
            break
    return texts


def documents(tokenizer, wanted: int) -> list[str]:
    """``wanted`` documents, each of consecutive CNN/DailyMail test articles
    shorter than LONG_TOKENS[0] tokens joined until they have DOCQA_TOKENS."""
    from datasets import load_dataset

    out, parts, tokens = [], [], 0
    for row in load_dataset("abisee/cnn_dailymail", "3.0.0", split="test"):
        count = len(tokenizer(row["article"], add_special_tokens=False).input_ids)
        if count >= LONG_TOKENS[0]:
            continue
        parts.append(row["article"])
        tokens += count
        if tokens >= DOCQA_TOKENS:
            out.append("\n\n".join(f"Article {i}:\n{text}" for i, text in enumerate(parts, start=1)))
            parts, tokens = [], 0
            if len(out) == wanted:
                return out
    raise ValueError(f"{len(out)} documents of {DOCQA_TOKENS} tokens, {wanted} wanted")


def docqa(texts: list[str], count: int) -> list[str]:
    """``count`` prompts over ``texts``: each document's first question, then each one's second, ..."""
    asked = count // len(texts)
    if asked * len(texts) != count or asked > len(DOCQA_QUESTIONS):
        raise ValueError(f"{count} prompts over {len(texts)} documents")
    return [f"{text}\n\n{DOCQA_QUESTIONS[j]}" for j in range(asked) for text in texts]


def render(tokenizer, text: str, thinking: bool = False) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    if tokenizer.bos_token and prompt.startswith(tokenizer.bos_token):
        raise ValueError("the rendered prompt starts with a BOS token; every server would add another")
    return prompt


def slices(name: str, prompts: list[str]) -> dict[int, list[str]]:
    """Disjoint slices per level while the prompts last; a level that would
    run past the end takes the first prompts instead (it overlaps earlier ones)."""
    out, start = {}, 0
    for level, count in LEVELS[name].items():
        if start + count > len(prompts):
            if count > len(prompts):
                raise ValueError(f"{name} has {len(prompts)} prompts, level {level} needs {count}")
            out[level] = prompts[:count]
        else:
            out[level] = prompts[start : start + count]
            start += count
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="target model dir (its tokenizer)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    questions = gsm8k()
    plain = sum(LEVELS["gsm8k"].values())
    sources = {
        "alpaca": alpaca(),
        "humaneval": humaneval(),
        "gsm8k": questions[:plain],
        "long": long_articles(tokenizer, sum(LEVELS["long"].values())),
        "gsm8k_think": questions[plain:],  # other questions: no prefix shared with gsm8k's files
    }
    # GSM8K test questions neither gsm8k nor gsm8k_think holds, after worked train examples.
    asked = plain + sum(LEVELS["gsm8k_think"].values())
    prefix, shots, prefix_tokens = fewshot_prefix(tokenizer, gsm8k_train())
    sources["fewshot"] = fewshot(prefix, questions[asked : asked + sum(LEVELS["fewshot"].values())])
    docs = documents(tokenizer, sum(DOCQA_DOCUMENTS.values()))
    manifest = {
        "template": "qwen3.5 chat, enable_thinking per file",
        "fewshot": {"examples": shots, "tokens": prefix_tokens},
        "files": {},
    }

    def write(name: str, texts: list[str], thinking: bool) -> None:
        prompts = [render(tokenizer, text, thinking) for text in texts]
        body = "".join(json.dumps({"prompt": prompt}) + "\n" for prompt in prompts)
        (args.out / name).write_text(body)
        lengths = [len(tokenizer(prompt, add_special_tokens=True).input_ids) for prompt in prompts]
        manifest["files"][name] = {
            "prompts": len(prompts),
            "thinking": thinking,
            "tokens_min": min(lengths),
            "tokens_median": int(statistics.median(lengths)),
            "tokens_max": max(lengths),
            "sha256": hashlib.sha256(body.encode()).hexdigest(),
        }

    for name, texts in sources.items():
        for level, chunk in slices(name, texts).items():
            write(f"{name}_c{level}.jsonl", chunk, thinking=name.endswith("_think"))
    start = 0
    for level, count in DOCQA_DOCUMENTS.items():  # each level its own documents
        write(f"docqa_c{level}.jsonl", docqa(docs[start : start + count], LEVELS["docqa"][level]), False)
        start += count
    used = sum(LEVELS["alpaca"].values())
    write("warmup.jsonl", sources["alpaca"][used : used + WARMUP_PROMPTS], thinking=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Q35_WORKLOAD fewshot's shared examples: {shots}, {prefix_tokens} tokens")
    for name, info in manifest["files"].items():
        print(
            f"Q35_WORKLOAD {name}: {info['prompts']} prompts, thinking {info['thinking']}, "
            f"{info['tokens_min']}/{info['tokens_median']}/{info['tokens_max']} tokens (min/median/max)"
        )


if __name__ == "__main__":
    main()
