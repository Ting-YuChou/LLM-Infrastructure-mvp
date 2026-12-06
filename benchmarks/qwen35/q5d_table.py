#!/usr/bin/env python3
"""Q5d's tables from one run directory: GSM8K answer accuracy of nano's int8 KV cache
against vLLM's bf16 cache (the T2 comparison), nano's bf16 cache as the control.

Every server answers all 1,319 GSM8K test problems, greedy, at c=64 (gsm8k_eval_c64: thinking off;
gsm8k_eval_think_c64: thinking on, when the run had it). The scores are recomputed here from the kept
texts (serve/<server>_<dataset>_c64.itls.json.gz) with gsm8k_score.py, against the run's own copy of
answers.json (workloads/eval/); the cap each request had comes from the VM's score file.

  python q5d_table.py results/q5d-...-colab [--out results/q5d-...-colab/q5d_tables.md]
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import gsm8k_score as G
from q7_table import fmt, read

SERVERS = {"vllm_q5d": "vLLM bf16", "nano_q5d": "nano bf16", "nano_q5d_int8": "nano int8"}
DATASETS = {"gsm8k_eval": "thinking off", "gsm8k_eval_think": "thinking on"}
CAPS = {"gsm8k_eval": 2048, "gsm8k_eval_think": 8192}  # run_qwen35.sh's defaults, when a score file is missing
PAIRS = (  # (a, b, what b - a measures)
    ("vllm_q5d", "nano_q5d_int8", "the T2 gate: nano int8 against vLLM bf16"),
    ("vllm_q5d", "nano_q5d", "the engines: nano bf16 against vLLM bf16"),
    ("nano_q5d", "nano_q5d_int8", "the cache alone: nano int8 against nano bf16"),
)
GATE_PP = 1.0  # nano int8 may trail vLLM bf16 by at most this many points, and not significantly
GATE_P = 0.05
EXAMPLES = 6  # problems listed where the gate's two servers part


def pp(value):
    return None if value is None else 100 * value


def number(value):
    """An extracted answer as it would be written: 1000, 7.5, or a dash for none."""
    if value is None:
        return "—"
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def score_all(run: Path) -> dict:
    """{dataset: {server: scored}} for every result the run kept."""
    answers = read(run / "workloads" / "eval" / "answers.json")
    if not answers:
        return {}
    found = {}
    for dataset in DATASETS:
        name = f"{dataset}_c64.jsonl"
        info = answers["files"].get(name)
        if not info:
            continue
        for server in SERVERS:
            path = run / "serve" / f"{server}_{dataset}_c64.itls.json.gz"
            if not path.exists():
                continue
            kept = read(run / "serve" / f"{server}_{dataset}_c64.score.json") or {}
            cap = (kept.get("totals") or {}).get("max_tokens") or CAPS[dataset]
            result = G.read_result(path)
            try:
                scored = G.score(result, answers["answers"], info["prompt_tokens"], info["thinking"], cap)
            except ValueError as e:
                scored = {"error": str(e)}
            scored["texts"] = result.get("generated_texts") or []
            found.setdefault(dataset, {})[server] = scored
    return found


def accuracy(dataset: str, servers: dict) -> list[str]:
    out = [f"**{dataset}_c64** ({DATASETS[dataset]})", "",
           "| server | accuracy % | 95% CI | correct | boxed | last number | no answer | at the cap | right at the cap "
           "| reasoning unclosed | failed | output tokens | median output |",
           "|---|" + "---|" * 12]
    for server, name in SERVERS.items():
        scored = servers.get(server)
        if not scored:
            out.append(f"| {name} | no result |" + " |" * 11)
            continue
        if "error" in scored:
            out.append(f"| {name} | not scored: {scored['error']} |" + " |" * 11)
            continue
        t = scored["totals"]
        lo, hi = t["ci95"]
        out.append(
            f"| {name} | {fmt(pp(t['accuracy']))} | {fmt(pp(lo))}-{fmt(pp(hi))} | {t['correct']} / {t['problems']} | "
            f"{t['boxed']} | {t['last_number']} | {t['none']} | {fmt(t['truncated'])} | {fmt(t['truncated_correct'])} | "
            f"{fmt(t['unclosed'])} | {t['failed']} | {t['output_tokens']:,} | {fmt(t['output_len_median'], 0)} |"
        )
    return out + [""]


def pairs(servers: dict) -> list[str]:
    out = ["| b against a | a % | b % | b - a (pp) | 95% CI (pp) | only a right | only b right | McNemar p "
           "| same answer | same text | first difference (chars, median) |", "|---|" + "---|" * 10]
    for a, b, what in PAIRS:
        sa, sb = servers.get(a), servers.get(b)
        if not sa or not sb or "error" in sa or "error" in sb:
            out.append(f"| {what} | missing |" + " |" * 9)
            continue
        r = G.paired(sa["rows"], sb["rows"])
        firsts = [G.first_difference(x, y) for x, y in zip(sa["texts"], sb["texts"])]
        parted = [f for f in firsts if f is not None]
        lo, hi = r["ci95"]
        out.append(
            f"| {what} | {fmt(pp(r['a_accuracy']))} | {fmt(pp(r['b_accuracy']))} | {pp(r['diff']):+.2f} | "
            f"{pp(lo):+.2f} to {pp(hi):+.2f} | {r['a_only']} | {r['b_only']} | {r['p']:.3f} | "
            f"{r['same_answer']} / {r['problems']} | {len(firsts) - len(parted)} / {len(firsts)} | "
            f"{fmt(statistics.median(parted) if parted else None, 0)} |"
        )
    return out + [""]


def gate(dataset: str, servers: dict) -> list[str]:
    a, b = servers.get("vllm_q5d"), servers.get("nano_q5d_int8")
    if not a or not b or "error" in a or "error" in b:
        return [f"- {dataset}: the gate needs vLLM bf16 and nano int8", ""]
    r = G.paired(a["rows"], b["rows"])
    lower = r["diff"] < 0
    ok = r["diff"] >= -GATE_PP / 100 and not (lower and r["p"] < GATE_P)
    out = [f"- {dataset}: nano int8 - vLLM bf16 = {pp(r['diff']):+.2f} pp (95% CI {pp(r['ci95'][0]):+.2f} to "
           f"{pp(r['ci95'][1]):+.2f}), McNemar p = {r['p']:.3f}: **{'pass' if ok else 'fail'}** (at most "
           f"{GATE_PP:.1f} pp lower, and not significantly lower at p < {GATE_P})"]
    control = servers.get("nano_q5d")
    if control and "error" not in control:
        e = G.paired(a["rows"], control["rows"])
        out.append(f"  - the engines alone (nano bf16 - vLLM bf16): {pp(e['diff']):+.2f} pp, p = {e['p']:.3f}")
    parted = [(x, y) for x, y in zip(a["rows"], b["rows"]) if x["correct"] != y["correct"]]
    if parted:
        out.append(f"  - problems only one of them got right (first {min(EXAMPLES, len(parted))} of {len(parted)}):")
        for x, y in parted[:EXAMPLES]:
            out.append(f"    - #{x['index']}: reference {x['reference']}, vLLM bf16 {number(x['value'])} ({x['how']}, "
                       f"{x['output_len']} tokens), nano int8 {number(y['value'])} ({y['how']}, {y['output_len']} tokens)")
    return out + [""]


def runs(run: Path, found: dict) -> list[str]:
    out = ["## The runs (vllm bench serve)", "", "| server | workload | completed | failed | duration s | output tok/s "
           "| E2EL p50 ms | startup s |", "|---|---|---|---|---|---|---|---|"]
    for dataset in found:
        for server, name in SERVERS.items():
            result = read(run / "serve" / f"{server}_{dataset}_c64.json")
            startup = (read(run / "serve" / f"{server}_startup.json") or {}).get("startup_s")
            if result:
                out.append(f"| {name} | {dataset}_c64 | {fmt(result.get('completed'))} | {fmt(result.get('failed'))} | "
                           f"{fmt(result.get('duration'), 0)} | {fmt(result.get('output_throughput'), 0)} | "
                           f"{fmt(result.get('median_e2el_ms'), 0)} | {fmt(startup)} |")
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    found = score_all(args.run)
    lines = [f"# Q5d tables: {args.run.name}", ""]
    if not found:
        lines.append("No scored results (workloads/eval/answers.json or serve/*_c64.itls.json.gz missing).")
    else:
        lines += ["## Accuracy (greedy, c=64, every GSM8K test problem)", ""]
        for dataset, servers in found.items():
            lines += accuracy(dataset, servers)
        lines += ["## Paired comparisons (the same problems; McNemar's exact test on the problems only one got right)", ""]
        for dataset, servers in found.items():
            lines += [f"**{dataset}_c64**", ""] + pairs(servers)
        lines += ["## The gate", ""]
        for dataset, servers in found.items():
            lines += gate(dataset, servers)
        lines += runs(args.run, found)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
