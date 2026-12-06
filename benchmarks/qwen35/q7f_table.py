#!/usr/bin/env python3
"""Q7f's tables from one run directory: long outputs at c64 (W4 c64: 64 random 1,024-token
prompts, 8,192 tokens each, --ignore-eos, greedy, no drafter) on one VM, nano with its defaults
(state checkpoints in KV blocks since Q7e; nano_q7f) against vLLM (vllm_q7f), both at max model
length 20,480: each server's memory and startup, every metric with preemptions, ms a token by
output position, nano's checkpoint counters (the copies it skipped among them), the same workload
from other VMs for scale, and the checks.

  python q7f_table.py results/q7f-...-colab [--out results/q7f-...-colab/q7f_tables.md]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from q7_table import METRICS, fmt, preemptions, read

NANO, VLLM = "nano_q7f", "vllm_q7f"
SERVERS = (NANO, VLLM)
LEVEL = "w4_c64"
RESULTS = Path(__file__).parent / "results"
# The same workload on other VMs, for scale: (run, server, label).
OTHERS = (
    ("q7a-20261129-054740-colab", "nano_q7_ck16", "nano ckpt16 (Q7a)"),
    ("q7a-20261129-054740-colab", "vllm_q7", "vLLM (Q7a)"),
    ("q7e-20261130-030446-colab", "nano_q7e_kv", "nano kv (Q7e)"),
)
COUNTERS = (  # nano's /stats key, label
    ("state_checkpoints_written", "checkpoints written"),
    ("state_checkpoint_hits", "checkpoint hits"),
    ("state_checkpoints_evicted", "checkpoints evicted"),
    ("state_checkpoints_skipped_no_staging", "skipped: no staging slot"),
    ("state_checkpoints_skipped_no_room", "skipped: no room"),
    ("recompute_query_tokens", "tokens recomputed (queried)"),
)
FACTS = re.compile(
    r"nano-vLLM (state pool|KV cache|state checkpoints in KV blocks): (.*)"
    r"|(Available KV cache memory: .*)|(GPU KV cache size: .*)"
)


def memory(run: Path) -> list[str]:
    out = ["## Memory and startup (each server's log)", ""]
    for server in SERVERS:
        try:
            text = (run / "serve" / f"{server}_facts.txt").read_text(errors="replace")
        except OSError:
            continue
        startup = (read(run / "serve" / f"{server}_startup.json") or {}).get("startup_s")
        out.append(f"**{server}** (startup {fmt(startup)} s)")
        for m in FACTS.finditer(text):
            out.append(f"- {m.group(1)}: {m.group(2)}" if m.group(1) else f"- {(m.group(3) or m.group(4)).strip()}")
        out.append("")
    return out


def ratio(nano, vllm):
    return nano / vllm if nano and vllm else None


def serving(run: Path) -> list[str]:
    serve = run / "serve"
    rows = {s: read(serve / f"{s}_{LEVEL}.json") or {} for s in SERVERS}
    header = " | ".join(label for _, label, _ in METRICS)
    out = ["## W4 c64 on one VM", "", f"| server | {header} | preemptions |", "|---|" + "---|" * (len(METRICS) + 1)]
    for s in SERVERS:
        cells = " | ".join(fmt(rows[s].get(key)) for key, _, _ in METRICS)
        out.append(f"| {s} | {cells} | {fmt(preemptions(run, s, LEVEL))} |")
    cells = " | ".join(fmt(ratio(rows[NANO].get(key), rows[VLLM].get(key)), 3) for key, _, _ in METRICS)
    out.append(f"| nano ÷ vLLM | {cells} | |")
    out += ["", "The same workload on other VMs, for scale:", "", f"| server | {header} | preemptions |",
            "|---|" + "---|" * (len(METRICS) + 1)]
    for name, server, label in OTHERS:
        result = read(RESULTS / name / "serve" / f"{server}_{LEVEL}.json")
        if result:
            cells = " | ".join(fmt(result.get(key)) for key, _, _ in METRICS)
            out.append(f"| {label} | {cells} | {fmt(preemptions(RESULTS / name, server, LEVEL))} |")
    return out + [""]


def positions(run: Path) -> list[str]:
    found = {s: read(run / "serve" / f"{s}_{LEVEL}.positions.json") for s in SERVERS}
    found = {s: p for s, p in found.items() if p}
    if not found:
        return []
    edges = sorted({(b["from"], b["to"]) for p in found.values() for b in p["buckets"]})
    out = ["## ms a token by output position (long_positions.py)", "",
           "| server | positions | " + " | ".join(f"{lo}-{hi}" for lo, hi in edges) + " |",
           "|---|---|" + "---|" * len(edges)]
    by = {s: {(b["from"], b["to"]): b["ms_per_token"] for b in p["buckets"]} for s, p in found.items()}
    for s, p in found.items():
        out.append(f"| {s} | {p['positions']} | " + " | ".join(fmt(by[s].get(e), 3) for e in edges) + " |")
    if len(found) == 2:
        out.append("| nano ÷ vLLM | | " + " | ".join(fmt(ratio(by[NANO].get(e), by[VLLM].get(e)), 3) for e in edges) + " |")
    return out + [""]


def counters(run: Path) -> list[str]:
    serve = run / "serve"
    before = read(serve / f"{NANO}_{LEVEL}_before.stats.json") or {}
    after = read(serve / f"{NANO}_{LEVEL}_after.stats.json") or {}
    if not after:
        return []
    out = ["## nano's counters around W4 c64 (/stats)", "", "| counter | during W4 c64 |", "|---|---|"]
    for key, label in COUNTERS:
        if key in after:
            out.append(f"| {label} | {fmt(after[key] - before.get(key, 0))} |")
    for key in ("state_checkpoints_used", "state_checkpoints", "state_checkpoint_blocks"):
        if key in after:
            out.append(f"| {key} after | {fmt(after[key])} |")
    return out + [""]


def checks(run: Path) -> list[str]:
    serve = run / "serve"
    nano, vllm = read(serve / f"{NANO}_{LEVEL}.json") or {}, read(serve / f"{VLLM}_{LEVEL}.json") or {}
    out = ["## checks (nano against vLLM on the same VM; positive: nano better)", ""]
    losses = []
    for key, label, higher in METRICS:
        a, b = nano.get(key), vllm.get(key)
        if not a or not b:
            out.append(f"- {label}: —")
            continue
        better = a / b - 1 if higher else b / a - 1
        out.append(f"- {label}: nano {fmt(a)}, vLLM {fmt(b)} ({better:+.1%})")
        if better < 0:
            losses.append(f"{label} {better:+.1%}")
    out += ["", "- nano wins every metric" if not losses else "- nano loses " + ", ".join(losses),
            f"- preemptions: nano {fmt(preemptions(run, NANO, LEVEL))}, vLLM {fmt(preemptions(run, VLLM, LEVEL))}"]
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7f tables: {args.run.name}", ""]
    lines += memory(args.run) + serving(args.run) + positions(args.run) + counters(args.run) + checks(args.run)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
