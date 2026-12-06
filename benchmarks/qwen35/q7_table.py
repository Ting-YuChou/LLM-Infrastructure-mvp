#!/usr/bin/env python3
"""Q7a's tables from one run directory: long-context offline decode, the W4 long
outputs (every metric, ms a token by output position, preemptions), the long-context checks,
and every cell where nano loses.

  python q7_table.py results/q7a-...-colab [--out results/q7a-...-colab/q7a_tables.md]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

METRICS = [  # key, label, higher is better
    ("output_throughput", "tok/s", True),
    ("median_ttft_ms", "TTFT p50", False),
    ("p99_ttft_ms", "TTFT p99", False),
    ("median_tpot_ms", "TPOT p50", False),
    ("p99_itl_ms", "ITL p99", False),
    ("mean_e2el_ms", "E2EL mean", False),
]
NANO = ("nano_q7", "nano_q7_ck16")
OPPONENTS = ("vllm_q7", "sglang_q7")
LEVELS = ("w4_c1", "w4_c16", "w4_c64")


def read(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def fmt(value, digits=2):
    if value is None:
        return "—"
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}"
    return str(value)


def worse(nano, other, higher):
    """How much worse nano is than ``other`` (0 when as good or better)."""
    if nano is None or other is None:
        return 0.0
    return max(0.0, other / nano - 1) if higher else max(0.0, nano / other - 1)


def offline(run: Path, note: str = "") -> list[str]:
    nano = read(run / "offline" / "nano_w4a.json") or []
    vllm = read(run / "offline" / "vllm_w4a.json") or []
    key = lambda r: (r.get("batch"), r.get("input_len"))  # noqa: E731
    theirs = {key(r): r for r in vllm}
    out = ["## Offline decode at long contexts (w4a, async, ms a step)", "",
           "| batch | prompt | nano mean | nano p50 | vLLM mean | vLLM p50 | vLLM steps | nano / vLLM (p50) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in nano:
        v = theirs.get(key(r), {})
        np50, vp50 = r.get("decode_ms_p50"), v.get("decode_ms_p50")
        ratio = f"{np50 / vp50:.2f}" if np50 and vp50 else "—"
        error = r.get("error") or v.get("error")
        out.append(
            f"| {r['batch']} | {r['input_len']} | {fmt(r.get('decode_ms_per_step'))} | {fmt(np50)} | "
            f"{fmt(v.get('decode_ms_per_step'))} | {fmt(vp50)} | {v.get('decode_steps', '—')} | {ratio} |"
            + (f" error: {str(error)[:80]}" if error else "")
        )
    return out + (["", f"**Note:** {note}"] if note else []) + [""]


def counter(path: Path, name: str):
    """A Prometheus counter's value summed over its label sets."""
    try:
        text = path.read_text()
    except OSError:
        return None
    values = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}(?:{{[^}}]*}})? ([0-9.e+-]+)$", text, re.M)]
    return sum(values) if values else None


def preemptions(run: Path, server: str, level: str):
    serve = run / "serve"
    before, after = read(serve / f"{server}_{level}_before.stats.json"), read(serve / f"{server}_{level}_after.stats.json")
    if after and "num_preemptions" in after:
        return int(after["num_preemptions"] - (before or {}).get("num_preemptions", 0))
    b = counter(serve / f"{server}_{level}_before.metrics.txt", "vllm:num_preemptions_total")
    a = counter(serve / f"{server}_{level}_after.metrics.txt", "vllm:num_preemptions_total")
    if a is not None:
        return int(a - (b or 0))
    return None


def sglang_retractions(run: Path) -> int | None:
    """Requests SGLang retracted: the sum of #retracted_reqs over its "KV cache pool is full" lines
    (the server_args line also names retraction settings, so lines that only mention it do not count)."""
    log = run / "logs" / "sglang_q7_server.log"
    try:
        text = log.read_text(errors="replace")
    except OSError:
        return None
    return sum(int(m.group(1)) for m in re.finditer(r"#retracted_reqs: (\d+)", text))


def serving(run: Path) -> tuple[list[str], list[tuple]]:
    serve = run / "serve"
    out = ["## W4: long outputs (1,024-token prompts, --ignore-eos, greedy)", "",
           "Each cell: nano / nano ckpt16 (c64 only) / vLLM / SGLang. **Bold**: the best opponent beats nano's best.", "",
           "| level | " + " | ".join(label for _, label, _ in METRICS) + " | preemptions |",
           "|---|" + "---|" * (len(METRICS) + 1)]
    losses = []
    for level in LEVELS:
        rows = {s: read(serve / f"{s}_{level}.json") for s in NANO + OPPONENTS}
        if not any(rows.values()):
            continue
        cells = []
        for key, label, higher in METRICS:
            values = {s: (r or {}).get(key) for s, r in rows.items()}
            mine = [v for s, v in values.items() if s in NANO and v is not None]
            theirs = {s: v for s, v in values.items() if s in OPPONENTS and v is not None}
            best_mine = (max if higher else min)(mine) if mine else None
            best_who, best_theirs = ((max if higher else min)(theirs.items(), key=lambda kv: kv[1])
                                     if theirs else (None, None))
            bad = worse(best_mine, best_theirs, higher)
            if bad > 0:
                losses.append(("nano's best", level, label, best_mine, best_theirs, best_who, bad,
                               rows[best_who], rows["nano_q7"] or {}))
            default = values.get("nano_q7")
            bad_default = worse(default, best_theirs, higher)
            if bad_default > 0 and default != best_mine:  # the same loss is listed once
                losses.append(("nano default", level, label, default, best_theirs, best_who, bad_default,
                               rows[best_who], rows["nano_q7"] or {}))
            text = " / ".join(fmt(values[s]) for s in NANO + OPPONENTS)
            cells.append(f"**{text}**" if bad > 0 else text)
        pre = " / ".join(str(preemptions(run, s, level)) if rows[s] else "—" for s in NANO + OPPONENTS[:1])
        out.append(f"| {level.removeprefix('w4_')} | " + " | ".join(cells) + f" | {pre} (nano, ck16, vLLM) |")
    retract = sglang_retractions(run)
    out += ["", f"Requests SGLang retracted (its log's #retracted_reqs, all levels): {retract if retract is not None else '—'}", ""]
    return out, losses


def positions(run: Path) -> list[str]:
    serve = run / "serve"
    out = ["## W4: ms a token by output position (long_positions.py)", ""]
    for level in LEVELS:
        found = {s: read(serve / f"{s}_{level}.positions.json") for s in NANO + OPPONENTS}
        found = {s: p for s, p in found.items() if p}
        if not found:
            continue
        edges = sorted({(b["from"], b["to"]) for p in found.values() for b in p["buckets"]})
        out += [f"**{level}**", "", "| server | positions | " + " | ".join(f"{lo}-{hi}" for lo, hi in edges) + " |",
                "|---|---|" + "---|" * len(edges)]
        for s, p in found.items():
            by = {(b["from"], b["to"]): b["ms_per_token"] for b in p["buckets"]}
            out.append(f"| {s} | {p['positions']} | " + " | ".join(fmt(by.get(e), 3) for e in edges) + " |")
        out.append("")
    return out


def longctx(run: Path) -> list[str]:
    out = ["## Positions past 8,192 (nano_q35.py longctx; vLLM on the same chunks)", ""]
    for d in sorted((run / "quality").glob("long*")):
        rows = read(d / "quality.json") or []
        nano = read(d / "nano_w4a_longctx.json") or {}
        out += [f"**{d.name}**", "", "| label | ppl | top-1 agreement | ppl by position |", "|---|---|---|---|"]
        for r in rows:
            by = ", ".join(f"{b['from']}-{b['to']}: {b['ppl']:.3f}" for b in r.get("ppl_by_position", []))
            agree = f"{r['top1_agreement'] * 100:.2f}% vs {r['top1_agreement_vs']}" if "top1_agreement" in r else "reference"
            out.append(f"| {r['label']} | {r['ppl']:.4f} | {agree} | {by} |")
        if nano:
            out += ["", f"- nano: the last {nano.get('tail')} positions as decode steps against prompt batches: top-1 "
                    f"{fmt(nano.get('decode_vs_prefill_top1'), 4)} of {nano.get('decode_vs_prefill_positions')}, "
                    f"max abs logit diff {fmt(nano.get('decode_vs_prefill_max_abs_logit_diff'), 3)}, "
                    f"mean {fmt(nano.get('decode_vs_prefill_mean_abs_logit_diff'), 4)}, "
                    f"KL {fmt(nano.get('decode_vs_prefill_kl'), 6)}",
                    f"- nano: greedy after a {nano.get('greedy_prompt_tokens')}-token prompt, decode graphs against "
                    f"eager: {nano.get('greedy_graphs_same_as_eager')} of {nano.get('greedy_tokens')} tokens the same"]
        out.append("")
    return out


def loss_table(losses: list[tuple]) -> list[str]:
    out = ["## Every W4 loss (nano's best server, and nano's default where it is not the best, against the best opponent)",
           "", "| nano | level | metric | nano | opponent | who | worse by | winner's tok/s, TTFT p50 (nano default's) |",
           "|---|---|---|---|---|---|---|---|"]
    for who_mine, level, label, mine, theirs, who, bad, winner, default in losses:
        cost = (f"{fmt(winner.get('output_throughput'), 0)}, {fmt(winner.get('median_ttft_ms'), 0)} "
                f"({fmt(default.get('output_throughput'), 0)}, {fmt(default.get('median_ttft_ms'), 0)})")
        out.append(f"| {who_mine} | {level.removeprefix('w4_')} | {label} | {fmt(mine)} | {fmt(theirs)} | {who} | "
                   f"{bad * 100:.1f}% | {cost} |")
    if not losses:
        out.append("| — | — | none | | | | | |")
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--offline-note", default="", help="a line under the offline table (rows known to be invalid)")
    args = parser.parse_args()
    serve_rows, losses = serving(args.run)
    lines = [f"# Q7 tables: {args.run.name}", ""] + offline(args.run, args.offline_note) + serve_rows + positions(args.run)
    lines += loss_table(losses) + longctx(args.run)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
