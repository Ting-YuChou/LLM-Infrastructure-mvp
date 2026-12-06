#!/usr/bin/env python3
"""Why nano bf16 and vLLM bf16 part on GSM8K: where their greedy texts fork, how many forks
change a score, and how often vLLM forks from itself when the same prompts run again.

From one Q5d run (the files q5d_table.py reads):
  - the three servers' right/wrong patterns, with exact tests that none of them is the odd one out more
    often than chance;
  - for each pair: identical texts, the first fork's position in tokens (each text's tokens over its
    characters), one fork every N tokens (tokens generated before a fork, over forks), how many forked
    texts changed the score, and the largest gap two equally good servers show 95% of the time;
  - the problems vLLM bf16 and nano bf16 split, and the outputs that ran to the cap, paired.
From every run that kept W2b's texts (serve/<label>_w2b.raw.json: random-token prompts, seed 0, greedy,
--ignore-eos, 128 tokens, c=16): the same fork numbers for every two runs, by engine pair. vLLM against
vLLM (one version, the same arguments) is what a rerun alone changes.

  python q5d_divergence.py results/q5d-...-colab [--results results] [--out results/q5d-...-colab/q5d_divergence.md]
"""

from __future__ import annotations

import argparse
import itertools
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gsm8k_score as G  # noqa: E402
from q5d_table import PAIRS, SERVERS, number, score_all  # noqa: E402
from q7_table import fmt, read  # noqa: E402

W2B_TOKENS = 128  # run_qwen35.sh's w2b: 128 output tokens with --ignore-eos
ALPHA = 0.05
SPLIT = ("vllm_q5d", "nano_q5d")  # the pair whose problems are listed one by one


def multinomial_exact(counts) -> float:
    """Exact p of counts under equal cell probabilities: the chance of an outcome no more likely."""
    n, k = sum(counts), len(counts)

    def prob(cells):
        return math.factorial(n) / math.prod(math.factorial(c) for c in cells) / k**n

    observed = prob(counts) * (1 + 1e-9)
    total = 0.0
    for head in itertools.product(range(n + 1), repeat=k - 1):
        cells = (*head, n - sum(head))
        if cells[-1] >= 0 and prob(cells) <= observed:
            total += prob(cells)
    return min(1.0, total)


def forks(texts_a, texts_b, tokens_a) -> dict:
    """Where two runs' texts first differ, in tokens of a (a's tokens over its characters)."""
    identical, first, before = 0, [], 0.0
    for a, b, tokens in zip(texts_a, texts_b, tokens_a):
        at = G.first_difference(a, b)
        if at is None:
            identical += 1
            before += tokens
            continue
        position = at * tokens / max(1, len(a))
        first.append(position)
        before += position
    return {"texts": identical + len(first), "identical": identical, "forked": len(first), "first": first,
            "tokens_a_fork": before / len(first) if first else None}


def normal_gap(discordant: int) -> int:
    """The largest |b - c| two equally good servers show with this many split problems (two-sided 95%)."""
    largest = discordant % 2
    for gap in range(discordant % 2, discordant + 1, 2):
        b = (discordant - gap) // 2
        if G.mcnemar(b, discordant - b) < ALPHA:
            break
        largest = gap
    return largest


def answer(row: dict, cap: int) -> str:
    cut = ", at the cap" if row["output_len"] >= cap else ""
    return f"{number(row['value'])} ({row['how']}, {row['output_len']} tokens{cut})"


def q5d(run: Path) -> list[str]:
    servers = score_all(run).get("gsm8k_eval", {})
    missing = [name for server, name in SERVERS.items() if "rows" not in servers.get(server, {})]
    if missing:
        return [f"No scored gsm8k_eval_c64 for {', '.join(missing)}.", ""]
    order, names = list(SERVERS), list(SERVERS.values())
    rows = {s: servers[s]["rows"] for s in order}
    texts = {s: servers[s]["texts"] for s in order}
    tokens = {s: [r["output_len"] for r in rows[s]] for s in order}
    caps = {s: servers[s]["totals"]["max_tokens"] for s in order}
    problems = len(rows[order[0]])
    patterns = Counter(tuple(int(rows[s][k]["correct"]) for s in order) for k in range(problems))

    out = [f"## GSM8K (thinking off): {problems} problems, greedy, c=64", "",
           f"| right or wrong ({', '.join(names)}) | problems |", "|---|---|"]
    for pattern, count in patterns.most_common():
        out.append(f"| {', '.join('right' if x else 'wrong' for x in pattern)} | {count} |")
    alone_wrong = [patterns[tuple(int(j != i) for j in range(len(order)))] for i in range(len(order))]
    alone_right = [patterns[tuple(int(j == i) for j in range(len(order)))] for i in range(len(order))]
    nano_both, vllm_alone = patterns[(0, 1, 1)], patterns[(1, 0, 0)]
    out += ["",
            f"- the only one wrong ({', '.join(names)}): {alone_wrong}, exact p {multinomial_exact(alone_wrong):.3f} "
            "against equal chances",
            f"- the only one right: {alone_right}, exact p {multinomial_exact(alone_right):.3f}",
            f"- both nano runs against vLLM bf16 (the engine, whichever cache): nano right on {nano_both}, "
            f"vLLM right on {vllm_alone}, p {G.mcnemar(nano_both, vllm_alone):.3f}", ""]

    out += ["| b against a | identical texts | forked | first fork, tokens p25 / p50 / p75 | one fork every (tokens) "
            "| forks that changed the score | b - a | largest gap 95% of equal pairs show |", "|---|" + "---|" * 7]
    for a, b, what in PAIRS:
        f = forks(texts[a], texts[b], tokens[a])
        a_only = sum(x["correct"] and not y["correct"] for x, y in zip(rows[a], rows[b]))
        b_only = sum(y["correct"] and not x["correct"] for x, y in zip(rows[a], rows[b]))
        changed = a_only + b_only
        q = statistics.quantiles(f["first"], n=4) if len(f["first"]) > 1 else [None] * 3
        gap = normal_gap(changed)
        share = 100 * changed / f["forked"] if f["forked"] else None
        out.append(
            f"| {what} | {f['identical']} / {f['texts']} | {f['forked']} | {fmt(q[0], 0)} / {fmt(q[1], 0)} / "
            f"{fmt(q[2], 0)} | {fmt(f['tokens_a_fork'], 0)} | {changed} ({fmt(share, 1)}%) | {b_only - a_only:+d} "
            f"({100 * (b_only - a_only) / problems:+.2f} pp, p {G.mcnemar(a_only, b_only):.3f}) | ±{gap} "
            f"({100 * gap / problems:.2f} pp) |")

    a, b = SPLIT
    out += ["", f"**The problems {SERVERS[a]} and {SERVERS[b]} split** (fork: the first token their texts differ at, "
            f"in {SERVERS[a]}'s tokens)", "",
            f"| # | reference | {SERVERS[a]} | {SERVERS[b]} | {names[2]} | fork at token | right |", "|---|" + "---|" * 6]
    lost = {a: [], b: []}
    for k, (x, y) in enumerate(zip(rows[a], rows[b])):
        if x["correct"] == y["correct"]:
            continue
        lost[b if x["correct"] else a].append(k)
        at = G.first_difference(texts[a][k], texts[b][k])
        position = None if at is None else at * tokens[a][k] / max(1, len(texts[a][k]))
        out.append(f"| {k} | {x['reference']} | {answer(x, caps[a])} | {answer(y, caps[b])} | "
                   f"{'right' if rows[order[2]][k]['correct'] else 'wrong'} | {fmt(position, 0)} | "
                   f"{SERVERS[a] if x['correct'] else SERVERS[b]} |")
    cut = {s: {k for k in range(problems) if tokens[s][k] >= caps[s]} for s in order}
    out += ["",
            f"- lost: {SERVERS[a]} {len(lost[a])} ({sum(k in cut[a] for k in lost[a])} at the cap), "
            f"{SERVERS[b]} {len(lost[b])} ({sum(k in cut[b] for k in lost[b])} at the cap)",
            "- at the cap: " + ", ".join(f"{SERVERS[s]} {len(cut[s])}" for s in order)
            + f"; only {SERVERS[b]} {len(cut[b] - cut[a])}, only {SERVERS[a]} {len(cut[a] - cut[b])}, "
            f"p {G.mcnemar(len(cut[b] - cut[a]), len(cut[a] - cut[b])):.3f}", ""]
    return out


def w2b(results: Path) -> list[str]:
    kept = {}
    for path in sorted(results.glob("*/serve/*_w2b.raw.json")):
        result = read(path) or {}
        if any(result.get("generated_texts") or []):
            label = path.name.removesuffix("_w2b.raw.json")
            kept[f"{path.parts[-3].split('-')[0]}:{label}"] = (label.split("_")[0], result)
    if len(kept) < 2:
        return ["Fewer than two W2b runs kept their texts.", ""]
    inputs = next(iter(kept.values()))[1].get("input_lens")
    other = [key for key, (_, result) in kept.items() if result.get("input_lens") != inputs]
    same = {key: value for key, value in kept.items() if key not in other}
    groups, vllm = {}, []
    for (ka, (ea, ra)), (kb, (eb, rb)) in itertools.combinations(same.items(), 2):
        f = forks(ra["generated_texts"], rb["generated_texts"], [W2B_TOKENS] * len(ra["generated_texts"]))
        groups.setdefault(" - ".join(sorted((ea, eb))), []).append((f["identical"] / f["texts"], f["tokens_a_fork"]))
        if ea == eb == "vllm":
            vllm.append((ka, kb, f))

    def spread(values, digits):
        values = [float(v) for v in values if v is not None]
        if not values:
            return "—"
        return " / ".join(fmt(v, digits) for v in (min(values), statistics.median(values), max(values)))

    out = [f"## W2b texts kept by {len(same)} runs (random-token prompts, seed 0, greedy, --ignore-eos, "
           f"{W2B_TOKENS} tokens, c=16)", "",
           "| engines | pairs of runs | identical texts, share min / median / max | one fork every (tokens) "
           "min / median / max |", "|---|---|---|---|"]
    for engines, values in sorted(groups.items()):
        out.append(f"| {engines} | {len(values)} | {spread([v[0] for v in values], 2)} | "
                   f"{spread([v[1] for v in values], 0)} |")
    if other:
        out += ["", f"- left out (other prompts): {', '.join(other)}"]
    if vllm:
        out += ["", "| vLLM run | vLLM run | identical texts | one fork every (tokens) |", "|---|---|---|---|"]
        out += [f"| {ka} | {kb} | {f['identical']} / {f['texts']} | {fmt(f['tokens_a_fork'], 0)} |" for ka, kb, f in vllm]
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a Q5d run directory")
    parser.add_argument("--results", type=Path, help="the results directory with the W2b runs (default: the run's)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Where the greedy texts fork: {args.run.name}", ""]
    lines += q5d(args.run) + w2b(args.results or args.run.parent)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
