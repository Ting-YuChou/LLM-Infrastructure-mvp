#!/usr/bin/env python3
"""GSM8K answer accuracy from one server's outputs (Q5d).

Reads a compact result kept with its texts (long_positions.py --keep-texts:
<label>.itls.json.gz with generated_texts, output_lens and input_lens, in the
order the prompts were sent) and make_eval_workloads.py's answers.json.

- The order: the result's input_lens must equal the file's prompt tokens, one by
  one, or nothing is scored (outputs matched to the wrong problems).
- The reply: with thinking on, the text after the output's last "</think>"; an
  output that never closes its reasoning (it ran out of tokens) has no reply. With
  thinking off, the whole text.
- The answer: the reply's last \\boxed{...} ("boxed"); without one, its last number
  ("last_number", as lm-eval's flexible GSM8K match); neither: "none". A boxed
  answer's number: LaTeX (\\text, \\$, \\%, thousands separators) dropped, after its
  last "=", its last number, or a \\frac{a}{b}.
- Correct: that number equals the reference's (the text after "####") to 1e-6.

Paired comparisons of two servers on the same problems use McNemar's exact test
(the problems only one of the two got right) and a 95% interval for the accuracy
difference from the same counts.

  python gsm8k_score.py serve/nano_q5d_gsm8k_eval_c64.itls.json.gz --answers answers.json \\
      --file gsm8k_eval_c64.jsonl --max-tokens 2048 [--out serve/nano_q5d_gsm8k_eval_c64.score.json]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import statistics
from pathlib import Path

THINK_END = "</think>"
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
LOOSE_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")  # a reply's numbers, thousands separators included
FRAC = re.compile(r"(-?)\\[dt]?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}")
WRAPPERS = re.compile(r"\\(?:text|textbf|mathrm|mathbf|mbox)\{([^{}]*)\}")


def reply(text: str, thinking: bool) -> str:
    """What the answer is read from: the text after the reasoning (see the module's doc)."""
    if THINK_END in text:
        return text.rpartition(THINK_END)[2]
    return "" if thinking else text


def last_boxed(text: str) -> str | None:
    """The contents of the last complete \\boxed{...} (or \\fbox{...}), its braces balanced."""
    starts = sorted(m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    for start in reversed(starts):
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i]
    return None


def clean(text: str) -> str:
    """LaTeX and signs a number may come with: wrappers, dollars, percents, separators."""
    for _ in range(3):  # nested wrappers, inside out
        text = WRAPPERS.sub(r"\1", text)
    text = text.replace("\u2212", "-").replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    text = text.replace("{,}", "").replace("\\,", "").replace("\\!", "").replace("\\ ", " ")
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # 1,234,567 -> 1234567


def to_number(text: str) -> float | None:
    """The number a final answer states, None without one."""
    text = clean(text).rpartition("=")[2]
    frac = FRAC.search(text)
    if frac and not NUMBER.search(FRAC.sub("", text)):
        sign, top, bottom = frac.groups()
        value = float(top) / float(bottom) if float(bottom) else None
        return -value if sign and value is not None else value
    found = NUMBER.findall(text)
    return float(found[-1]) if found else None


def last_number(text: str) -> float | None:
    found = LOOSE_NUMBER.findall(text.replace("\u2212", "-"))
    return float(found[-1].replace(",", "")) if found else None


def extract(text: str, thinking: bool) -> tuple[float | None, str]:
    """(the answer's number, how it was found: boxed, last_number or none)."""
    body = reply(text, thinking)
    boxed = last_boxed(body)
    if boxed is not None:
        value = to_number(boxed)
        if value is not None:
            return value, "boxed"
    value = last_number(body)
    return (value, "last_number") if value is not None else (None, "none")


def same(value: float | None, reference: float) -> bool:
    return value is not None and abs(value - reference) <= 1e-6 * max(1.0, abs(reference))


def score(result: dict, answers: list[str], prompt_tokens: list[int] | None, thinking: bool,
          max_tokens: int | None = None) -> dict:
    """Every problem's answer and whether it is right, and the totals."""
    texts = result.get("generated_texts")
    if texts is None:
        raise ValueError("the result keeps no texts (long_positions.py --keep-texts)")
    if len(texts) != len(answers):
        raise ValueError(f"{len(texts)} outputs for {len(answers)} problems")
    lens = result.get("input_lens")
    if prompt_tokens is not None:
        wrong = [i for i, (a, b) in enumerate(zip(lens or [], prompt_tokens)) if a != b]
        if lens is None or len(lens) != len(prompt_tokens) or wrong:
            first = wrong[0] if wrong else None
            raise ValueError(f"the outputs are not in the file's order (input_lens differ first at {first})")
    outs = result.get("output_lens") or [0] * len(texts)
    rows = []
    for i, (text, reference, out) in enumerate(zip(texts, answers, outs)):
        value, how = extract(text, thinking)
        rows.append({
            "index": i,
            "reference": reference,
            "value": value,
            "how": how,
            "correct": same(value, to_number(reference)),
            "output_len": out,
            "failed": out == 0 and not text,
            "truncated": bool(max_tokens) and out >= max_tokens,
            "closed": THINK_END in text if thinking else None,
        })
    n = len(rows)
    right = sum(r["correct"] for r in rows)
    totals = {
        "problems": n,
        "correct": right,
        "accuracy": right / n if n else None,
        "ci95": wilson(right, n),
        "boxed": sum(r["how"] == "boxed" for r in rows),
        "last_number": sum(r["how"] == "last_number" for r in rows),
        "none": sum(r["how"] == "none" for r in rows),
        "failed": sum(r["failed"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows) if max_tokens else None,
        "truncated_correct": sum(r["truncated"] and r["correct"] for r in rows) if max_tokens else None,
        "unclosed": sum(r["closed"] is False for r in rows) if thinking else None,
        "output_tokens": sum(outs),
        "output_len_median": statistics.median(outs) if outs else None,
        "max_tokens": max_tokens,
        "thinking": thinking,
    }
    return {"totals": totals, "rows": rows}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson's 95% interval for a proportion k / n."""
    if not n:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def mcnemar(b: int, c: int) -> float:
    """McNemar's exact two-sided p: b and c, the problems only one side got right, split as a fair coin's."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired(a: list[dict], b: list[dict]) -> dict:
    """Server b against server a on the same problems: accuracies, b - a with its 95% interval, McNemar's p,
    how often their answers agree and how often their texts are the same."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} problems against {len(b)}")
    n = len(a)
    a_only = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    b_only = sum(y["correct"] and not x["correct"] for x, y in zip(a, b))
    diff = (b_only - a_only) / n
    var = max(0.0, (a_only + b_only) - (b_only - a_only) ** 2 / n) / n**2
    half = 1.96 * math.sqrt(var)
    agree = sum((x["value"] is None and y["value"] is None)
                or (x["value"] is not None and same(y["value"], x["value"])) for x, y in zip(a, b))
    return {
        "problems": n,
        "a_accuracy": sum(x["correct"] for x in a) / n,
        "b_accuracy": sum(y["correct"] for y in b) / n,
        "diff": diff,
        "ci95": (diff - half, diff + half),
        "a_only": a_only,
        "b_only": b_only,
        "p": mcnemar(a_only, b_only),
        "same_answer": agree,
    }


def first_difference(x: str, y: str) -> int | None:
    """The first character two texts differ at, None when they are the same."""
    if x == y:
        return None
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return i
    return min(len(x), len(y))


def read_result(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("result", type=Path, help="<label>.itls.json.gz (long_positions.py --keep-texts)")
    parser.add_argument("--answers", type=Path, required=True, help="make_eval_workloads.py's answers.json")
    parser.add_argument("--file", required=True, help="the prompt file the result answered, e.g. gsm8k_eval_c64.jsonl")
    parser.add_argument("--max-tokens", type=int, help="the requests' output cap: outputs this long were cut")
    parser.add_argument("--out", type=Path, help="write the totals and every problem's row here")
    args = parser.parse_args()
    answers = json.loads(args.answers.read_text())
    info = answers["files"][args.file]
    scored = score(read_result(args.result), answers["answers"], info["prompt_tokens"], info["thinking"],
                   args.max_tokens)
    label = args.result.name.removesuffix(".gz").removesuffix(".json").removesuffix(".itls")
    if args.out:
        args.out.write_text(json.dumps({"label": label, "file": args.file, **scored}))
    totals = scored["totals"]
    line = {"label": label, **{k: totals[k] for k in ("problems", "correct", "boxed", "last_number", "none",
                                                      "failed", "truncated", "unclosed", "output_tokens")}}
    line["accuracy"] = round(totals["accuracy"], 4) if totals["accuracy"] is not None else None
    print("Q35_GSM8K " + json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
