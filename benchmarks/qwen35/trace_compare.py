#!/usr/bin/env python3
"""Two servers' step traces side by side, workload by workload: where their TTFTs differ.

    python trace_compare.py A_trace.jsonl B_trace.jsonl [--names warmup,alpaca_c1,...] > compare.md

Each file is nano's step trace (NANO_STEP_TRACE, core.py; its frontend's events in <file>.frontend)
of a server that ran the same workloads in the same order; step_trace.py splits each into
sessions, one per workload, and the n-th sessions are compared. Per workload and server:

- TTFT at the frontend (mean / p50 / p90) and its parts: tokenizing and the way to the core, the
  wait in the core's queue (from the request's arrival there to the launch of its first prompt
  step), its prompt's steps (that launch to the collect of the step with its last chunk), and
  the first token's way back to the frontend;
- with the events traces have from Q4n on (the frontend's submitted, message and dispatch, the
  core's inbox and send), those parts finer: tokenizing (the tokenizer thread and the event loop
  taking the prompt back), the frontend's way to its send, the pipe to the core's reader, the
  core's call in progress (requests join at the start of the next); from Q4o on tokenizing split
  into the wait for the tokenizer thread, its encode (and the prompts in that batch) and the way
  back to the event loop; then on the way back the
  tokens held in the core (collected to sent: a step that collects before its launch sends at
  its end without send_collected_early), the pipe to the frontend's reader, the wait for the
  event loop, and the dispatch to the request's first token (the requests woken before it);
- the steps that ran prompt chunks, by kind: prompt rows alone, next to plain decode rows (Q1),
  next to a speculative cycle of verify length Q (Q2 and up); how many, their mean decode rows,
  prompt tokens and milliseconds (launch to collect, the GPU's wait for the step before
  included), and the host's milliseconds to launch them;
- the steps without prompt rows, by Q: how many and their mean time from one collect to the next;
- how much the prompts waited together: prompts that ran over more than one step, prompt steps
  launched with two or more prompts waiting (with fill_prefill_budget the second one takes the
  budget's rest and finishes a step later), and arrivals within 30 ms of the one before.
"""

from __future__ import annotations

import argparse
import bisect
import statistics
from pathlib import Path

import step_trace


def pct(values: list[float], q: float) -> float:
    return step_trace.pct(values, q)


def triple(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{statistics.fmean(values):.1f} / {pct(values, 0.5):.1f} / {pct(values, 0.9):.1f}"


def step_kind(launch: dict) -> str:
    """prompt (prompt rows alone), Q1 (with plain decode rows), Q<n> (with a cycle)."""
    if not launch["decode"]:
        return "prompt"
    return f"Q{launch.get('draft', 0) + 1}"


def analyze(core: list[dict], frontend: list[dict]) -> dict:
    launches = {e["step"]: e for e in core if e["ev"] == "launch"}
    collected = {e["step"]: e["t"] for e in core if e["ev"] == "collect" and e.get("step") in launches}
    adds = {e["req"]: e for e in core if e["ev"] == "add"}
    received = {e["req"]: e for e in frontend if e["ev"] == "tokenized"}
    first_token = {e["req"]: e["t"] for e in frontend if e["ev"] == "first_token"}
    submitted = {e["req"]: e["t"] for e in frontend if e["ev"] == "submitted"}
    inbox = {e["req"]: e["t"] for e in core if e["ev"] == "inbox"}
    sends = sorted((e for e in core if e["ev"] == "send"), key=lambda e: e["t"])
    send_times = [e["t"] for e in sends]
    chunks: dict[int, list[int]] = {}
    for step in sorted(launches):
        for req, _first, _count in launches[step]["chunks"]:
            chunks.setdefault(req, []).append(step)
    requests = []
    for req, add in adds.items():
        steps = chunks.get(req)
        if not steps or steps[-1] not in collected:
            continue
        first, last = launches[steps[0]], steps[-1]
        row = {
            "req": req,
            "chunks": len(steps),
            "queue": (first["started"] - add["t"]) * 1e3,
            "prefill": (collected[last] - first["started"]) * 1e3,
            "kind": step_kind(launches[last]),
        }
        if req in received:
            row["tokenize"] = (add["t"] - received[req]["received"]) * 1e3
            if req in first_token:
                row["ttft"] = (first_token[req] - received[req]["received"]) * 1e3
            thread = received[req].get("encode")  # traces from Q4o on: the tokenizer thread's run
            if thread is not None:
                row["tok_queue"] = (thread[0] - received[req]["received"]) * 1e3
                row["tok_run"] = (thread[1] - thread[0]) * 1e3
                row["tok_back"] = (received[req]["t"] - thread[1]) * 1e3
                row["tok_batch"] = received[req].get("batch", 1)
            if req in submitted and req in inbox:
                encoded = received[req]["t"]
                row["encode"] = (encoded - received[req]["received"]) * 1e3
                row["to_send"] = (submitted[req] - encoded) * 1e3
                row["pipe_in"] = (inbox[req] - submitted[req]) * 1e3
                row["call"] = (add["t"] - inbox[req]) * 1e3
        if req in first_token:
            row["back"] = (first_token[req] - collected[last]) * 1e3
            # The first send after the collect carries the token (load() put the frontend's
            # message and dispatch times on it).
            index = bisect.bisect_left(send_times, collected[last])
            send = sends[index] if index < len(sends) else None
            if send is not None and send.get("dispatch") is not None:
                row["hold"] = (send["t"] - collected[last]) * 1e3
                row["pipe_out"] = (send["message"] - send["t"]) * 1e3
                row["loop"] = (send["dispatch"] - send["message"]) * 1e3
                row["wake"] = (first_token[req] - send["dispatch"]) * 1e3
        requests.append(row)
    # Prompts waiting together: per prompt step, the requests that had arrived and whose last
    # chunk had not launched yet; and arrivals within 30 ms of the one before.
    last_launch = {req: launches[steps[-1]]["started"] for req, steps in chunks.items()}
    backlog = sum(
        1 for step in launches.values() if step["chunks"]
        and sum(1 for req, add in adds.items() if add["t"] <= step["started"] <= last_launch.get(req, float("inf"))) >= 2
    )
    times = sorted(add["t"] for add in adds.values())
    close = sum(1 for x, y in zip(times, times[1:]) if y - x < 0.030)
    prompt_steps: dict[str, dict] = {}
    decode_steps: dict[str, list[float]] = {}
    previous = None
    for step in sorted(collected, key=collected.get):
        launch = launches[step]
        tokens = sum(chunk[2] for chunk in launch["chunks"])
        kind = step_kind(launch)
        if tokens:
            entry = prompt_steps.setdefault(kind, {"n": 0, "decode": 0, "tokens": 0, "ms": [], "host": []})
            entry["n"] += 1
            entry["decode"] += launch["decode"]
            entry["tokens"] += tokens
            entry["ms"].append((collected[step] - launch["started"]) * 1e3)
            entry["host"].append((launch["t"] - launch["started"]) * 1e3)
        elif previous is not None:
            decode_steps.setdefault(kind, []).append((collected[step] - previous) * 1e3)
        previous = collected[step]
    return {"requests": requests, "prompt_steps": prompt_steps, "decode_steps": decode_steps,
            "backlog": backlog, "close": close, "arrivals": len(times)}


def kind_order(kind: str) -> tuple[int, int]:
    return (0, 0) if kind == "prompt" else (1, int(kind[1:]))


def compare(name: str, a: dict, b: dict, labels: tuple[str, str]) -> list[str]:
    out = [f"### {name}", ""]
    out += [f"Requests ({len(a['requests'])} / {len(b['requests'])}), ms mean / p50 / p90:", "",
            f"| part | {labels[0]} | {labels[1]} | mean diff |", "|---|---|---|---|"]
    for key, title in (("ttft", "TTFT"), ("tokenize", "tokenize + to the core"), ("queue", "queue"),
                       ("prefill", "prompt's steps"), ("back", "token back")):
        va = [r[key] for r in a["requests"] if key in r]
        vb = [r[key] for r in b["requests"] if key in r]
        diff = f"{statistics.fmean(vb) - statistics.fmean(va):+.1f}" if va and vb else "-"
        out.append(f"| {title} | {triple(va)} | {triple(vb)} | {diff} |")
    finer = (("encode", "tokenize (thread, loop back)"), ("tok_queue", "- waiting for the tokenizer thread"),
             ("tok_run", "- the thread's encode (its batch)"), ("tok_batch", "- prompts in that batch"),
             ("tok_back", "- back on the event loop"), ("to_send", "to the frontend's send"),
             ("pipe_in", "pipe to the core"), ("call", "core's call in progress"), ("queue", "queue"),
             ("prefill", "prompt's steps"), ("hold", "held in the core"), ("pipe_out", "pipe to the frontend"),
             ("loop", "event loop wait"), ("wake", "dispatch to first token"))
    if any("to_send" in r or "hold" in r for r in a["requests"] + b["requests"]):
        out += ["", "Finer parts (traces from Q4n on), ms mean / p50 / p90:", "",
                f"| part | {labels[0]} | {labels[1]} | mean diff |", "|---|---|---|---|"]
        for key, title in finer:
            va = [r[key] for r in a["requests"] if key in r]
            vb = [r[key] for r in b["requests"] if key in r]
            diff = f"{statistics.fmean(vb) - statistics.fmean(va):+.1f}" if va and vb else "-"
            out.append(f"| {title} | {triple(va)} | {triple(vb)} | {diff} |")
    for side, result in zip(labels, (a, b)):
        counts: dict[str, int] = {}
        for r in result["requests"]:
            counts[r["kind"]] = counts.get(r["kind"], 0) + 1
        chunks = statistics.fmean(r["chunks"] for r in result["requests"]) if result["requests"] else 0
        split = sum(1 for r in result["requests"] if r["chunks"] > 1)
        listed = ", ".join(f"{k} {counts[k]}" for k in sorted(counts, key=kind_order))
        out.append(f"\n{side}: the step that finished each prompt: {listed}; chunks per prompt {chunks:.2f} "
                   f"({split} prompts over more than one step); prompt steps with 2+ prompts waiting "
                   f"{result['backlog']}; arrivals within 30 ms of the one before {result['close']} "
                   f"of {result['arrivals']}.")
    out += ["", "Steps with prompt chunks:", "",
            f"| kind | {labels[0]}: steps, decode rows, prompt tokens, ms, host ms "
            f"| {labels[1]}: steps, decode rows, prompt tokens, ms, host ms |", "|---|---|---|"]
    kinds = sorted(set(a["prompt_steps"]) | set(b["prompt_steps"]), key=kind_order)

    def cell(entry: dict | None) -> str:
        if not entry:
            return "-"
        n = entry["n"]
        return (f"{n}, {entry['decode'] / n:.1f}, {entry['tokens'] / n:.0f}, "
                f"{statistics.fmean(entry['ms']):.1f}, {statistics.fmean(entry['host']):.1f}")

    for kind in kinds:
        out.append(f"| {kind} | {cell(a['prompt_steps'].get(kind))} | {cell(b['prompt_steps'].get(kind))} |")
    out += ["", "Steps without prompt rows (collect to collect):", "",
            f"| Q | {labels[0]}: steps, mean ms | {labels[1]}: steps, mean ms |", "|---|---|---|"]
    for kind in sorted(set(a["decode_steps"]) | set(b["decode_steps"]), key=kind_order):
        cells = []
        for result in (a, b):
            values = result["decode_steps"].get(kind, [])
            cells.append(f"{len(values)}, {statistics.fmean(values):.1f}" if values else "-")
        out.append(f"| {kind} | {cells[0]} | {cells[1]} |")
    out.append("")
    return out


def load(path: Path, gap: float) -> list[dict]:
    core = step_trace.read(path)
    frontend = step_trace.read(path.with_name(path.name + ".frontend"))
    # The pipe keeps order: the n-th outputs message the core sends is the n-th the frontend's
    # reader takes and the n-th it dispatches.
    messages = [e["t"] for e in frontend if e["ev"] == "message"]
    dispatches = [e["t"] for e in frontend if e["ev"] == "dispatch"]
    for index, send in enumerate(e for e in core if e["ev"] == "send"):
        send["message"] = messages[index] if index < len(messages) else None
        send["dispatch"] = dispatches[index] if index < len(dispatches) else None
    results = []
    for session in step_trace.sessions(core, gap):
        lo, hi = session[0]["t"], session[-1]["t"]
        results.append(analyze(session, [e for e in frontend if lo - 60 <= e["t"] <= hi + 60]))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--names", default="", help="comma-separated workload names, one per session")
    parser.add_argument("--gap", type=float, default=2.0, help="seconds of nothing that end a session")
    args = parser.parse_args()
    a, b = load(args.a, args.gap), load(args.b, args.gap)
    names = [n for n in args.names.split(",") if n]
    labels = (args.a.name.removesuffix("_trace.jsonl"), args.b.name.removesuffix("_trace.jsonl"))
    print(f"## Step traces: {labels[0]} against {labels[1]}", "")
    if len(a) != len(b):
        print(f"{len(a)} sessions against {len(b)}: compared in order up to the shorter.", "")
    for index, (left, right) in enumerate(zip(a, b)):
        name = names[index] if index < len(names) else f"session {index}"
        print("\n".join(compare(name, left, right, labels)))


if __name__ == "__main__":
    main()
