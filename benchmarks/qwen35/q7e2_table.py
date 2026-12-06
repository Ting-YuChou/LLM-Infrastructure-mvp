#!/usr/bin/env python3
"""Q7e2's tables from one run directory: nano with the drafter (dflash15+dw4+dq128+dh4),
its state checkpoints in slots of their own (nano_q7e2_dslots, ckslots: the default before Q7e)
against checkpoints in KV blocks (nano_q7e2_dkv, the default since Q7e), on one VM: each server's
memory at startup, Q6's shared-prefix workloads from c=16 up (specpchi: fewshot and docqa at c16
and c64) with every metric, the acceptance and the prefix and checkpoint counters, the GPU tests,
and the checks.

  python q7e2_table.py results/q7e2-...-colab [--out results/q7e2-...-colab/q7e2_tables.md]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from q7_table import METRICS, fmt, preemptions, read
from q7c_table import accept
from q7e_table import COUNTERS, stats_delta

SLOTS, KV = "nano_q7e2_dslots", "nano_q7e2_dkv"
SERVERS = (SLOTS, KV)
LEVELS = ("fewshot_c16", "fewshot_c64", "docqa_c16", "docqa_c64")
# Q6, another VM: the same drafter server with checkpoint slots.
Q6_RUN, Q6_SERVER = Path(__file__).parent / "results" / "q6-20261128-012931-colab", "nano_q6s"
NOISE = 0.02  # a change smaller than this is called a tie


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


def change(a, b, higher: bool):
    """kv's change against slots, positive when kv is better."""
    if not a or not b:
        return None
    return b / a - 1 if higher else a / b - 1


def summary(run: Path) -> list[str]:
    serve = run / "serve"
    header = " | ".join(f"{name} slots | {name} kv" for _, name, _ in METRICS)
    out = ["## specpchi, slots against kv (same VM)", "",
           f"| workload | {header} | kv tok/s / slots | accept slots | accept kv | output tokens slots / kv |",
           "|---|" + "---|" * (2 * len(METRICS) + 4)]
    for label in LEVELS:
        a, b = read(serve / f"{SLOTS}_{label}.json"), read(serve / f"{KV}_{label}.json")
        if not a and not b:
            continue
        a, b = a or {}, b or {}
        cells = " | ".join(f"{fmt(a.get(key))} | {fmt(b.get(key))}" for key, _, _ in METRICS)
        ratio = change(a.get("output_throughput"), b.get("output_throughput"), True)
        out.append(
            f"| {label} | {cells} | {fmt(None if ratio is None else 1 + ratio, 3)} | "
            f"{fmt(accept(run, SLOTS, label))} | {fmt(accept(run, KV, label))} | "
            f"{fmt(a.get('total_output_tokens'))} / {fmt(b.get('total_output_tokens'))} |"
        )
    q6 = Q6_RUN / "serve"
    if q6.is_dir():
        out += ["", f"Q6's {Q6_SERVER} (another VM, checkpoint slots), for scale:", "",
                "| workload | " + " | ".join(name for _, name, _ in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
        for label in LEVELS:
            result = read(q6 / f"{Q6_SERVER}_{label}.json")
            if result:
                out.append(f"| {label} | " + " | ".join(fmt(result.get(key)) for key, _, _ in METRICS) + " |")
    return out + [""]


def counters(run: Path) -> list[str]:
    out = ["## Counters around each workload (/stats)", "",
           "| workload | server | preemptions | " + " | ".join(name for _, name in COUNTERS[1:])
           + " | checkpoint blocks after | checkpoints after (most) |",
           "|---|---|---|" + "---|" * (len(COUNTERS) + 1)]
    for label in LEVELS:
        for server in SERVERS:
            delta = stats_delta(run, server, label)
            if not delta:
                continue
            cells = " | ".join(fmt(delta.get(key)) for key, _ in COUNTERS[1:])
            out.append(
                f"| {label} | {server} | {fmt(preemptions(run, server, label))} | {cells} | "
                f"{fmt(delta.get('state_checkpoint_blocks after'))} | "
                f"{fmt(delta.get('state_checkpoints_used after'))} ({fmt(delta.get('state_checkpoints after'))}) |"
            )
    return out + [""]


def tests(run: Path) -> list[str]:
    try:
        lines = (run / "tests" / "pytest.log").read_text(errors="replace").strip().splitlines()
    except OSError:
        return ["## GPU tests", "", "no tests/pytest.log", ""]
    bad = [line for line in lines if line.startswith(("FAILED", "ERROR", "SKIPPED"))]
    return ["## GPU tests (the Qwen engine tests under the kv default, the spec file's engine tests)", "",
            f"`{lines[-1]}`", ""] + [f"- `{line}`" for line in bad] + [""]


def checks(run: Path) -> list[str]:
    serve = run / "serve"
    out = ["## checks (kv against slots; positive: kv better, |change| < 2%: a tie)", ""]
    losses = []
    for label in LEVELS:
        a, b = read(serve / f"{SLOTS}_{label}.json") or {}, read(serve / f"{KV}_{label}.json") or {}
        parts = []
        for key, name, higher in METRICS:
            c = change(a.get(key), b.get(key), higher)
            if c is None:
                continue
            parts.append(f"{name} {c:+.1%}")
            if key == "output_throughput" and c < -NOISE:
                losses.append(f"{label} tok/s {c:+.1%}")
        hits = [stats_delta(run, server, label).get("state_checkpoint_hits") for server in SERVERS]
        pre = [preemptions(run, server, label) for server in SERVERS]
        out.append(f"- {label}: " + ", ".join(parts) + f"; checkpoint hits slots {fmt(hits[0])}, kv {fmt(hits[1])}; "
                   f"preemptions slots {fmt(pre[0])}, kv {fmt(pre[1])}")
    out.append("")
    out.append("- tok/s: " + ("kv within 2% of slots or better in every cell" if not losses
                              else "kv loses " + ", ".join(losses)))
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7e2 tables: {args.run.name}", ""]
    lines += memory(args.run)
    lines += summary(args.run)
    lines += counters(args.run)
    lines += tests(args.run)
    lines += checks(args.run)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
