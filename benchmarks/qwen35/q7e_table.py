#!/usr/bin/env python3
"""Q7e's tables from one run directory: nano with its state checkpoints in slots of their
own (nano_q7e_slots, the default) against checkpoints in KV blocks (nano_q7e_kv,
state_checkpoint_memory kv), on one VM: each server's memory at startup, W4 c64 (every metric,
preemptions, the checkpoints' counters, ms a token by output position) and W2b (every metric,
prefix hits, checkpoints), the GPU tests, and the checks.

  python q7e_table.py results/q7e-...-colab [--out results/q7e-...-colab/q7e_tables.md]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from q7_table import METRICS, fmt, preemptions, read

SLOTS, KV = "nano_q7e_slots", "nano_q7e_kv"
SERVERS = (SLOTS, KV)
# Q7a on another VM, W4 c64: nano ckpt16 and vLLM.
Q7A = {
    "nano ckpt16 (Q7a)": {"output_throughput": 2934.0, "median_ttft_ms": 2687.0, "p99_ttft_ms": 5257.0,
                          "median_tpot_ms": 21.46, "p99_itl_ms": 27.68, "mean_e2el_ms": 178400.0},
    "vLLM (Q7a)": {"output_throughput": 2745.0, "median_ttft_ms": 3107.0, "p99_ttft_ms": 5976.0,
                   "median_tpot_ms": 22.91, "p99_itl_ms": 29.03, "mean_e2el_ms": 190700.0},
}
COUNTERS = (  # /stats key, label
    ("num_preemptions", "preemptions"),
    ("prefix_hit_tokens", "prefix hit tokens"),
    ("recompute_query_tokens", "tokens recomputed (queried)"),
    ("state_checkpoints_written", "checkpoints written"),
    ("state_checkpoint_hits", "checkpoint hits"),
    ("state_checkpoints_evicted", "checkpoints evicted"),
)


def memory(run: Path) -> list[str]:
    out = ["## Memory at startup (each server's log)", ""]
    pattern = re.compile(r"nano-vLLM (state pool|KV cache|state checkpoints in KV blocks): (.*)")
    for server in SERVERS:
        try:
            text = (run / "serve" / f"{server}_facts.txt").read_text(errors="replace")
        except OSError:
            continue
        out.append(f"**{server}**")
        out += [f"- {m.group(1)}: {m.group(2)}" for m in pattern.finditer(text)]
        out.append("")
    return out


def stats_delta(run: Path, server: str, label: str) -> dict:
    serve = run / "serve"
    before = read(serve / f"{server}_{label}_before.stats.json") or {}
    after = read(serve / f"{server}_{label}_after.stats.json") or {}
    delta = {key: after[key] - before.get(key, 0) for key, _ in COUNTERS if key in after}
    for key in ("state_checkpoint_blocks", "state_checkpoints_used", "state_checkpoints", "kv_blocks_total"):
        if key in after:
            delta[f"{key} after"] = after[key]
    return delta


def workload(run: Path, label: str, stats_label: str, title: str, reference: dict | None = None) -> list[str]:
    serve = run / "serve"
    rows = {server: read(serve / f"{server}_{label}.json") for server in SERVERS}
    if not any(rows.values()):
        return [f"## {title}", "", "no results", ""]
    header = " | ".join(name for _, name, _ in METRICS)
    out = [f"## {title}", "", f"| server | {header} | output tokens |", "|---|" + "---|" * (len(METRICS) + 1)]
    for server, result in rows.items():
        if result:
            cells = " | ".join(fmt(result.get(key)) for key, _, _ in METRICS)
            out.append(f"| {server} | {cells} | {fmt(result.get('total_output_tokens'))} |")
    if all(rows.values()):
        ratios = []
        for key, _, higher in METRICS:
            a, b = rows[SLOTS].get(key), rows[KV].get(key)
            ratios.append(f"{b / a:.3f}" if a and b else "—")
        out.append("| kv / slots | " + " | ".join(ratios) + " | |")
    for name, result in (reference or {}).items():
        out.append(f"| {name} | " + " | ".join(fmt(result.get(key)) for key, _, _ in METRICS) + " | |")
    out += ["", "| server | " + " | ".join(name for _, name in COUNTERS) + " | checkpoint blocks after | "
            "checkpoints after (most) |", "|---|" + "---|" * (len(COUNTERS) + 2)]
    for server in SERVERS:
        delta = stats_delta(run, server, stats_label)
        if not delta:
            continue
        cells = " | ".join(fmt(delta.get(key)) for key, _ in COUNTERS)
        out.append(f"| {server} | {cells} | {fmt(delta.get('state_checkpoint_blocks after'))} | "
                   f"{fmt(delta.get('state_checkpoints_used after'))} ({fmt(delta.get('state_checkpoints after'))}) |")
    return out + [""]


def by_position(run: Path) -> list[str]:
    serve = run / "serve"
    found = {server: read(serve / f"{server}_w4_c64.positions.json") for server in SERVERS}
    found = {server: p for server, p in found.items() if p}
    if not found:
        return []
    edges = sorted({(b["from"], b["to"]) for p in found.values() for b in p["buckets"]})
    out = ["## W4 c64: ms a token by output position (long_positions.py)", "",
           "| server | " + " | ".join(f"{lo}-{hi}" for lo, hi in edges) + " |", "|---|" + "---|" * len(edges)]
    for server, p in found.items():
        by = {(b["from"], b["to"]): b["ms_per_token"] for b in p["buckets"]}
        out.append(f"| {server} | " + " | ".join(fmt(by.get(e), 3) for e in edges) + " |")
    return out + [""]


def tests(run: Path) -> list[str]:
    try:
        lines = (run / "tests" / "pytest.log").read_text(errors="replace").strip().splitlines()
    except OSError:
        return ["## GPU tests", "", "no tests/pytest.log", ""]
    return ["## GPU tests (tests/gpu/test_nano_vllm_qwen35_prefix_gpu.py)", "", f"`{lines[-1]}`", ""]


def checks(run: Path) -> list[str]:
    serve = run / "serve"
    w4 = {server: read(serve / f"{server}_w4_c64.json") or {} for server in SERVERS}
    w2b = {server: read(serve / f"{server}_w2b.json") or {} for server in SERVERS}
    kv_pre = preemptions(run, KV, "w4_c64")
    hits = {server: stats_delta(run, server, "w2b").get("state_checkpoint_hits") for server in SERVERS}
    out = ["## checks", ""]
    out.append(f"- W4 c64, kv preemptions: {kv_pre} (wanted 0); slots: {preemptions(run, SLOTS, 'w4_c64')}")
    tok, itl = w4[KV].get("output_throughput"), w4[KV].get("p99_itl_ms")
    out.append(f"- W4 c64, kv tok/s {fmt(tok)} and ITL p99 {fmt(itl)} against Q7a's ckpt16 2,934 and 27.68 (another VM)")
    for key, name, higher in METRICS:
        a, b = w2b[SLOTS].get(key), w2b[KV].get(key)
        if a and b:
            change = b / a - 1 if higher else a / b - 1  # positive: kv better
            out.append(f"- W2b {name}: slots {fmt(a)}, kv {fmt(b)} ({change:+.1%} for kv)")
    out.append(f"- W2b checkpoint hits: slots {hits[SLOTS]}, kv {hits[KV]}")
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7e tables: {args.run.name}", ""]
    lines += memory(args.run)
    lines += workload(args.run, "w4_c64", "w4_c64", "W4 c64 (64 prompts of 1,024 random tokens, 8,192 out)", Q7A)
    lines += by_position(args.run)
    lines += workload(args.run, "w2b", "w2b", "W2b (48 prefixes of 4,096 + 256 own, 128 out, c16)")
    lines += tests(args.run)
    lines += checks(args.run)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
