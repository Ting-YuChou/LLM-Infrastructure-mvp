#!/usr/bin/env python3
"""Q7b's tables from one run directory: long reasoning (MATH-500 level 5, thinking on,
greedy, stops at EOS, at most 16,384 tokens), nano against the opponents without drafters and with
them, each metric against the best opponent of its group, and every cell where nano loses.

  python q7b_table.py results/q7b-...-colab [--out results/q7b-...-colab/q7b_tables.md]

The outputs stop at EOS, so the servers' outputs part somewhere and their lengths differ: tok/s and
the ms a token by position compare speed, E2EL also depends on how long each server's answers ran.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from pathlib import Path

from q7_table import METRICS, counter, fmt, read, worse
from summarize import speculation

GROUPS = {  # group: (nano's servers, the opponents)
    "no drafter": (("nano_q7t",), ("vllm_q7t", "sglang_q7t")),
    "drafter": (("nano_q7ts", "nano_q7ts_ck16"), ("vllm_q7t_df15", "vllm_q7t_df7", "vllm_q7t_mtp2", "sglang_q7t_nextn")),
}
DEFAULT = {"no drafter": "nano_q7t", "drafter": "nano_q7ts"}
LEVELS = ("math_think_c1", "math_think_c16")
CAP = 16384


def details(serve: Path, server: str, level: str) -> dict:
    path = serve / f"{server}_{level}.itls.json.gz"
    try:
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def lengths(info: dict) -> str:
    out = info.get("output_lens") or []
    if not out:
        return "—"
    capped = sum(n >= CAP for n in out)
    return f"{min(out):,} / {statistics.median(out):,.0f} / {max(out):,} ({capped} at {CAP:,})"


def preemptions(serve: Path, server: str, level: str):
    before = read(serve / f"{server}_{level}_before.stats.json")
    after = read(serve / f"{server}_{level}_after.stats.json")
    if after and "num_preemptions" in after:
        return int(after["num_preemptions"] - (before or {}).get("num_preemptions", 0))
    b = counter(serve / f"{server}_{level}_before.metrics.txt", "vllm:num_preemptions_total")
    a = counter(serve / f"{server}_{level}_after.metrics.txt", "vllm:num_preemptions_total")
    return int(a - (b or 0)) if a is not None else None


def accept(run: Path, server: str, level: str) -> str:
    info = speculation(run, {"engine": server, "run": level})
    return fmt(info["accept_length"]) if info else "—"


def group_table(run: Path, group: str) -> tuple[list[str], list[tuple]]:
    serve = run / "serve"
    mine, theirs = GROUPS[group]
    present = [s for s in mine + theirs if any((serve / f"{s}_{lv}.json").exists() for lv in LEVELS)]
    out = [f"## {group.capitalize()}", "",
           "| level | server | " + " | ".join(label for _, label, _ in METRICS)
           + " | output tokens | lengths min / median / max | accept length | preemptions |",
           "|---|---|" + "---|" * (len(METRICS) + 4)]
    losses = []
    for level in LEVELS:
        rows = {s: read(serve / f"{s}_{level}.json") for s in present}
        rows = {s: r for s, r in rows.items() if r}
        if not rows:
            continue
        best = {}
        for key, label, higher in METRICS:
            values = {s: r.get(key) for s, r in rows.items() if r.get(key) is not None}
            ours = {s: v for s, v in values.items() if s in mine}
            others = {s: v for s, v in values.items() if s in theirs}
            pick = max if higher else min
            best_mine = pick(ours.values()) if ours else None
            who, best_theirs = pick(others.items(), key=lambda kv: kv[1]) if others else (None, None)
            best[key] = (best_mine, best_theirs)
            bad = worse(best_mine, best_theirs, higher)
            if bad > 0:
                losses.append((group, "nano's best", level, label, best_mine, best_theirs, who, bad))
            default = values.get(DEFAULT[group])
            bad_default = worse(default, best_theirs, higher)
            if bad_default > 0 and default != best_mine:
                losses.append((group, "nano default", level, label, default, best_theirs, who, bad_default))
        for s, r in rows.items():
            cells = []
            for key, _, higher in METRICS:
                value = r.get(key)
                best_mine, best_theirs = best[key]
                mark = s in mine and value is not None and value == best_mine and worse(value, best_theirs, higher) == 0
                cells.append(f"**{fmt(value)}**" if mark else fmt(value))
            info = details(serve, s, level)
            out.append(f"| {level.removeprefix('math_think_')} | {s} | " + " | ".join(cells)
                       + f" | {fmt(r.get('total_output_tokens'))} | {lengths(info)} | {accept(run, s, level)} | "
                       f"{fmt(preemptions(serve, s, level))} |")
    return out + ["", "**Bold**: nano's best of the group, as good as or better than every opponent of the group.", ""], losses


def positions(run: Path) -> list[str]:
    serve = run / "serve"
    out = ["## ms a token by output position (long_positions.py; estimated: chunks of several tokens)", ""]
    servers = [s for mine, theirs in GROUPS.values() for s in mine + theirs]
    for level in LEVELS:
        found = {s: read(serve / f"{s}_{level}.positions.json") for s in servers}
        found = {s: p for s, p in found.items() if p}
        if not found:
            continue
        edges = sorted({(b["from"], b["to"]) for p in found.values() for b in p["buckets"]})
        out += [f"**{level}**", "", "| server | positions | tokens a chunk | " + " | ".join(f"{lo}-{hi}" for lo, hi in edges) + " |",
                "|---|---|---|" + "---|" * len(edges)]
        for s, p in found.items():
            by = {(b["from"], b["to"]): b for b in p["buckets"]}
            cells = [f"{by[e]['ms_per_token']:.3f} ({by[e]['tokens']:,})" if e in by else "—" for e in edges]
            out.append(f"| {s} | {p['positions']} | {fmt(p.get('tokens_per_chunk'))} | " + " | ".join(cells) + " |")
        out += ["", "Each cell: ms a token (the tokens in that bucket, all requests).", ""]
    return out


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def divergence(run: Path) -> list[str]:
    """Where two servers' greedy outputs part, in characters of the same request's text."""
    serve = run / "serve"
    pairs = [("nano_q7t", "vllm_q7t"), ("nano_q7t", "nano_q7ts"), ("vllm_q7t", "vllm_q7t_df15"),
             ("nano_q7ts", "vllm_q7t_df15"), ("nano_q7t", "sglang_q7t")]
    out = ["## Where greedy outputs part (characters of the same request's text)", "",
           "| level | servers | requests | identical | common prefix min / median / max (characters) | "
           "lengths of the first (characters, median) |", "|---|---|---|---|---|---|"]
    for level in LEVELS:
        for a, b in pairs:
            ta = details(serve, a, level).get("generated_texts") or []
            tb = details(serve, b, level).get("generated_texts") or []
            if not ta or not tb or len(ta) != len(tb):
                continue
            prefixes = [common_prefix(x, y) for x, y in zip(ta, tb)]
            same = sum(x == y for x, y in zip(ta, tb))
            out.append(f"| {level.removeprefix('math_think_')} | {a} / {b} | {len(ta)} | {same} | "
                       f"{min(prefixes):,} / {statistics.median(prefixes):,.0f} / {max(prefixes):,} | "
                       f"{statistics.median(len(x) for x in ta):,.0f} |")
    return out + [""]


def loss_table(losses: list[tuple]) -> list[str]:
    out = ["## Every loss (nano's best server of a group, and its default where it is not the best)", "",
           "| group | nano | level | metric | nano | opponent | who | worse by |", "|---|---|---|---|---|---|---|---|"]
    for group, who_mine, level, label, mine, theirs, who, bad in losses:
        out.append(f"| {group} | {who_mine} | {level.removeprefix('math_think_')} | {label} | {fmt(mine)} | "
                   f"{fmt(theirs)} | {who} | {bad * 100:.1f}% |")
    if not losses:
        out.append("| — | — | — | none | | | | |")
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7b tables: {args.run.name}", ""]
    losses = []
    for group in GROUPS:
        rows, lost = group_table(args.run, group)
        lines += rows
        losses += lost
    lines += loss_table(losses) + positions(args.run) + divergence(args.run)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
