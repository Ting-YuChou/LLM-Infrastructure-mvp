#!/usr/bin/env python3
"""Q5c's tables from one run directory: the 8-bit KV cache in serving, one VM.

- nano without a drafter, the KV in bf16 (nano_q5c) against int8 codes (nano_q5c_int8, Q5b's codec):
  W4 at c16 (16 x 16,384 tokens out) and c64 (64 x 8,192), then W2b.
- nano with the drafter (dflash15+dw4+dq128+dh4), the long reasoning at c16 (math_think_c16):
  nano_q5c_df against nano_q5c_df_int8.
- vLLM 0.34 with its int8 KV cache (int8_per_token_head, the Triton backend; vllm_q5c_int8pth) on W4 c64,
  against nano on this VM and against vLLM's bf16 cache on Q7f's VM (nano's bf16 on both VMs anchors the
  difference between them).

  python q5c_table.py results/q5c-...-colab [--out results/q5c-...-colab/q5c_tables.md]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from q7_table import METRICS, fmt, preemptions, read
from q7c_table import accept, by_position
from q7e_table import COUNTERS, stats_delta

BF16, INT8 = "nano_q5c", "nano_q5c_int8"
DF_BF16, DF_INT8 = "nano_q5c_df", "nano_q5c_df_int8"
VLLM_INT8 = "vllm_q5c_int8pth"
SERVERS = (BF16, INT8, DF_INT8, DF_BF16, VLLM_INT8)
W4_LEVELS = ("w4_c16", "w4_c64")
THINK = "math_think_c16"
RESULTS = Path(__file__).parent / "results"
Q7F = RESULTS / "q7f-20261130-163026-colab"  # W4 c64 on another VM: nano (bf16 KV) and vLLM (bf16 KV)
Q7F_NANO, Q7F_VLLM = "nano_q7f", "vllm_q7f"
# The time model's projection before the run (no drafter): tok/s int8 / bf16.
MODEL = {"w4_c64": "+19-20%", "w4_c16": "+13-17%"}
FACTS = re.compile(
    r"nano-vLLM (state pool|KV cache|state checkpoints in KV blocks): (.*)"
    r"|(Available KV cache memory: .*)|(GPU KV cache size: .*)|(Using \S+ attention backend.*)"
)


def ratio(a, b):
    return a / b if a and b else None


def memory(run: Path) -> list[str]:
    out = ["## Memory and startup (each server's log)", ""]
    for server in SERVERS:
        try:
            text = (run / "serve" / f"{server}_facts.txt").read_text(errors="replace")
        except OSError:
            text = ""
        log = run / "logs" / f"{server}_server.log"
        log_text = log.read_text(errors="replace") if log.exists() else ""
        if server.startswith("vllm"):
            text += "\n" + log_text
        startup = (read(run / "serve" / f"{server}_startup.json") or {}).get("startup_s")
        lines = []
        if server.startswith("nano") and log_text:
            # compile_log.py (NANO_LOG_COMPILES=1): a warning for each Triton kernel compiled after the warm-up.
            late = re.findall(r"Triton compiled (\S+) after the warm-up", log_text)
            lines.append(f"- Triton compiles after the warm-up: {len(late)}"
                         + (f" ({', '.join(sorted(set(late))[:6])})" if late else ""))
        for m in FACTS.finditer(text):
            line = f"- {m.group(1)}: {m.group(2)}" if m.group(1) else f"- {next(g for g in m.groups()[2:] if g).strip()}"
            if line not in lines:
                lines.append(line)
        if startup is None and not lines:
            out += [f"**{server}**: no startup record (did not start?)", ""]
            continue
        out += [f"**{server}** (startup {fmt(startup)} s)", *lines, ""]
    return out


def ab_rows(run: Path, a: str, b: str, label: str, stats: bool = True) -> list[str]:
    """Every metric of one workload for servers a (bf16) and b (int8), with b / a."""
    serve = run / "serve"
    ra, rb = read(serve / f"{a}_{label}.json"), read(serve / f"{b}_{label}.json")
    header = " | ".join(name for _, name, _ in METRICS)
    out = [f"| server | {header} | output tokens | preemptions |", "|---|" + "---|" * (len(METRICS) + 2)]
    for server, result in ((a, ra), (b, rb)):
        if result:
            cells = " | ".join(fmt(result.get(key)) for key, _, _ in METRICS)
            pre = preemptions(run, server, label) if stats else None
            out.append(f"| {server} | {cells} | {fmt(result.get('total_output_tokens'))} | {fmt(pre)} |")
        else:
            out.append(f"| {server} | no result |" + " |" * (len(METRICS) + 1))
    if ra and rb:
        cells = " | ".join(fmt(ratio(rb.get(key), ra.get(key)), 3) for key, _, _ in METRICS)
        out.append(f"| int8 / bf16 | {cells} | | |")
    return out


def w4(run: Path) -> list[str]:
    out = ["## W4 without a drafter: bf16 KV against int8 (1,024-token prompts, --ignore-eos, greedy)", ""]
    for level in W4_LEVELS:
        out += [f"**{level}** (time model: tok/s {MODEL[level]})", ""]
        out += ab_rows(run, BF16, INT8, level) + [""]
    return out


def positions(run: Path) -> list[str]:
    out = ["## W4: ms a token by output position (long_positions.py)", ""]
    for level in W4_LEVELS:
        found = {s: read(run / "serve" / f"{s}_{level}.positions.json") for s in (BF16, INT8)}
        found = {s: p for s, p in found.items() if p}
        if not found:
            continue
        edges = sorted({(b["from"], b["to"]) for p in found.values() for b in p["buckets"]})
        by = {s: {(b["from"], b["to"]): b["ms_per_token"] for b in p["buckets"]} for s, p in found.items()}
        out += [f"**{level}**", "", "| server | " + " | ".join(f"{lo}-{hi}" for lo, hi in edges) + " |",
                "|---|" + "---|" * len(edges)]
        for s in found:
            out.append(f"| {s} | " + " | ".join(fmt(by[s].get(e), 3) for e in edges) + " |")
        if len(found) == 2:
            out.append("| int8 / bf16 | " + " | ".join(fmt(ratio(by[INT8].get(e), by[BF16].get(e)), 3)
                                                     for e in edges) + " |")
        out.append("")
    return out


def w2b(run: Path) -> list[str]:
    out = ["## W2b (48 prefixes of 4,096 + 256 own, 128 out, c16)", ""]
    out += ab_rows(run, BF16, INT8, "w2b") + [""]
    out += ["| server | " + " | ".join(name for _, name in COUNTERS) + " | checkpoint blocks after | "
            "checkpoints after (most) |", "|---|" + "---|" * (len(COUNTERS) + 2)]
    for server in (BF16, INT8):
        delta = stats_delta(run, server, "w2b")
        if delta:
            cells = " | ".join(fmt(delta.get(key)) for key, _ in COUNTERS)
            out.append(f"| {server} | {cells} | {fmt(delta.get('state_checkpoint_blocks after'))} | "
                       f"{fmt(delta.get('state_checkpoints_used after'))} ({fmt(delta.get('state_checkpoints after'))}) |")
    return out + [""]


def think(run: Path) -> list[str]:
    out = ["## Long reasoning at c16 with the drafter (math_think_c16: MATH-500 level 5, thinking on, greedy, "
           "up to 16,384 tokens)", ""]
    out += ab_rows(run, DF_BF16, DF_INT8, THINK, stats=False)
    out += ["", f"accept length: bf16 {fmt(accept(run, DF_BF16, THINK))}, int8 {fmt(accept(run, DF_INT8, THINK))}", ""]
    out += [line.replace("off", "bf16").replace(" on ", " int8 ") for line in by_position(run, on=DF_INT8, off=DF_BF16)
            if "math_think_c1**" not in line]
    return out


def vllm_t2(run: Path) -> list[str]:
    """W4 c64: nano bf16 and int8 and vLLM int8 on this VM; nano and vLLM bf16 on Q7f's VM."""
    level = "w4_c64"
    here = {s: read(run / "serve" / f"{s}_{level}.json") for s in (BF16, INT8, VLLM_INT8)}
    there = {s: read(Q7F / "serve" / f"{s}_{level}.json") for s in (Q7F_NANO, Q7F_VLLM)}
    header = " | ".join(name for _, name, _ in METRICS)
    out = ["## T2 against vLLM: W4 c64", "", f"| server | {header} | preemptions |",
           "|---|" + "---|" * (len(METRICS) + 1)]
    for name, result, where, server in (
        ("nano bf16 (this VM)", here[BF16], run, BF16), ("nano int8 (this VM)", here[INT8], run, INT8),
        ("vLLM int8_per_token_head (this VM)", here[VLLM_INT8], run, VLLM_INT8),
        ("nano bf16 (Q7f's VM)", there[Q7F_NANO], Q7F, Q7F_NANO), ("vLLM bf16 (Q7f's VM)", there[Q7F_VLLM], Q7F, Q7F_VLLM),
    ):
        if result:
            cells = " | ".join(fmt(result.get(key)) for key, _, _ in METRICS)
            out.append(f"| {name} | {cells} | {fmt(preemptions(where, server, level))} |")
        else:
            out.append(f"| {name} | no result |" + " |" * len(METRICS))
    tok = {k: (v or {}).get("output_throughput") for k, v in {**here, **there}.items()}
    anchor = ratio(tok[BF16], tok[Q7F_NANO])
    out += ["", f"- VM anchor: nano bf16 here / on Q7f's VM = {fmt(anchor, 3)}."]
    if tok[VLLM_INT8] and tok[Q7F_VLLM]:
        gain = tok[VLLM_INT8] / tok[Q7F_VLLM]
        out.append(f"- vLLM int8 / vLLM bf16 (Q7f's VM): {gain:.3f}"
                   + (f"; scaled by the anchor: {gain / anchor:.3f}" if anchor else ""))
    if tok[INT8] and tok[VLLM_INT8]:
        out.append(f"- nano int8 / vLLM int8 (this VM): {tok[INT8] / tok[VLLM_INT8]:.3f}")
    if tok[INT8] and tok[BF16]:
        out.append(f"- nano int8 / nano bf16 (this VM): {tok[INT8] / tok[BF16]:.3f}")
    return out + [""]


def checks(run: Path) -> list[str]:
    serve = run / "serve"
    out = ["## Checks (positive: int8 better)", ""]
    for a, b, label in ((BF16, INT8, "w4_c16"), (BF16, INT8, "w4_c64"), (BF16, INT8, "w2b"),
                        (DF_BF16, DF_INT8, THINK)):
        ra, rb = read(serve / f"{a}_{label}.json"), read(serve / f"{b}_{label}.json")
        if not ra or not rb:
            out.append(f"- {label}: missing ({a}: {'yes' if ra else 'no'}, {b}: {'yes' if rb else 'no'})")
            continue
        parts = []
        for key, name, higher in METRICS:
            x, y = ra.get(key), rb.get(key)
            if x and y:
                parts.append(f"{name} {(y / x - 1) if higher else (x / y - 1):+.1%}")
        out.append(f"- {label}: " + ", ".join(parts))
    here = {s: read(serve / f"{s}_w4_c64.json") or {} for s in (INT8, VLLM_INT8)}
    if here[INT8] and here[VLLM_INT8]:
        parts = []
        for key, name, higher in METRICS:
            x, y = here[VLLM_INT8].get(key), here[INT8].get(key)
            if x and y:
                parts.append(f"{name} {(y / x - 1) if higher else (x / y - 1):+.1%}")
        out.append("- W4 c64, nano int8 against vLLM int8 (positive: nano better): " + ", ".join(parts))
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q5c tables: {args.run.name}", ""]
    lines += (memory(args.run) + w4(args.run) + positions(args.run) + w2b(args.run) + think(args.run)
              + vllm_t2(args.run) + checks(args.run))
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
