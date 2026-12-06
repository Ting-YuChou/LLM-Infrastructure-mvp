#!/usr/bin/env python3
"""Where a served workload's time went, from nano's step trace (NANO_STEP_TRACE, core.py).

    python step_trace.py <label>_trace.jsonl [--session -1] [--out trace.json] > trace.md

The core's file has a line per request taken in ("add"), step launched ("launch": when the
host began and finished launching it, its decode rows and prompt chunks) and step collected
("collect"); the frontend's (<file>.frontend) has when a prompt arrived and was tokenized and
when its first token reached the frontend. A pause of more than --gap seconds with nothing
running splits the file into sessions, one per workload the server ran; --session picks one
(-1: the last).

For the session: its steps by kind, with the time from one step's tokens to the next's (with
async scheduling a step runs on the GPU while the host launches the next, so these add up to
the session's time) and the host's time to launch each; and each request's way from the
frontend to its first token: tokenizing, waiting in the core's queue, its prompt's steps, and
the token's way back. A request whose first chunk starts past 0 found a cached prefix.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

KINDS = ((0, "decode only"), (256, "prompt rows 1-256"), (896, "257-896"), (2048, "897-2,048"), (1 << 30, "past 2,048"))


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sessions(events: list[dict], gap: float) -> list[list[dict]]:
    out, current, busy_until = [], [], None
    for event in sorted(events, key=lambda e: e["t"]):
        if current and busy_until is not None and event["t"] - busy_until > gap and event["ev"] == "add":
            out.append(current)
            current = []
        current.append(event)
        if event["ev"] in ("collect", "launch", "add"):
            busy_until = event["t"]
    if current:
        out.append(current)
    return out


def kind(tokens: int) -> str:
    return next(name for limit, name in KINDS if tokens <= limit)


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def analyze(core: list[dict], frontend: list[dict]) -> dict:
    launches = {e["step"]: e for e in core if e["ev"] == "launch"}
    collects = sorted((e for e in core if e["ev"] == "collect" and e.get("step") in launches), key=lambda e: e["t"])
    adds = {e["req"]: e for e in core if e["ev"] == "add"}
    start = min(e["t"] for e in core)
    end = max(e["t"] for e in core)
    steps: dict[str, dict] = {}
    previous = None
    for collect in collects:
        launch = launches[collect["step"]]
        tokens = sum(chunk[2] for chunk in launch["chunks"])
        name = kind(tokens)
        entry = steps.setdefault(name, {"steps": 0, "seconds": 0.0, "launch_ms": [], "prompt_tokens": 0, "decode_rows": 0})
        entry["steps"] += 1
        entry["seconds"] += collect["t"] - (previous if previous is not None else launch["started"])
        entry["launch_ms"].append((launch["t"] - launch["started"]) * 1e3)
        entry["prompt_tokens"] += tokens
        entry["decode_rows"] += launch["decode"]
        previous = collect["t"]
    # Each request: its chunks' steps, the collect of the one that finished its prompt.
    collected_at = {e["step"]: e["t"] for e in collects}
    chunks: dict[int, list[tuple[int, int, int]]] = {}
    for step, launch in sorted(launches.items()):
        for req, first, count in launch["chunks"]:
            chunks.setdefault(req, []).append((step, first, count))
    received = {e["req"]: e for e in frontend if e["ev"] == "tokenized"}
    first_token = {e["req"]: e["t"] for e in frontend if e["ev"] == "first_token"}
    requests = []
    for req, add in adds.items():
        if req not in chunks:
            continue
        own = chunks[req]
        prompt_done = own[-1][0]
        if prompt_done not in collected_at:
            continue
        row = {
            "req": req,
            "prompt": add["prompt"],
            "cached": own[0][1],
            "steps": len(own),
            "queue_ms": (launches[own[0][0]]["started"] - add["t"]) * 1e3,
            "prefill_ms": (collected_at[prompt_done] - launches[own[0][0]]["started"]) * 1e3,
        }
        if req in received:
            row["tokenize_ms"] = (received[req]["t"] - received[req]["received"]) * 1e3
            row["to_core_ms"] = (add["t"] - received[req]["t"]) * 1e3
        if req in first_token:
            row["back_ms"] = (first_token[req] - collected_at[prompt_done]) * 1e3
            if req in received:
                row["ttft_ms"] = (first_token[req] - received[req]["received"]) * 1e3
        requests.append(row)
    return {"seconds": end - start, "steps": steps, "requests": requests}


def report(result: dict) -> list[str]:
    out = [f"Session: {result['seconds']:.2f} s from its first request to its last step.", ""]
    out += ["| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |",
            "|---|---|---|---|---|---|---|---|"]
    total = sum(entry["seconds"] for entry in result["steps"].values()) or 1.0
    for _, name in KINDS:
        entry = result["steps"].get(name)
        if not entry:
            continue
        out.append(
            f"| {name} | {entry['steps']} | {entry['seconds']:.2f} | {100 * entry['seconds'] / total:.0f}% | "
            f"{1e3 * entry['seconds'] / entry['steps']:.1f} | {pct(entry['launch_ms'], 0.5):.1f} / {pct(entry['launch_ms'], 0.9):.1f} | "
            f"{entry['prompt_tokens']:,} | {entry['decode_rows'] / entry['steps']:.1f} |"
        )
    out += ["", "Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.", "",
            "| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |",
            "|---|---|---|---|---|---|---|---|---|"]
    for label, rows in (("hit", [r for r in result["requests"] if r["cached"]]), ("miss", [r for r in result["requests"] if not r["cached"]])):
        if not rows:
            continue

        def cell(key: str) -> str:
            values = [r[key] for r in rows if key in r]
            return "-" if not values else f"{statistics.fmean(values):.1f} / {pct(values, 0.5):.1f} / {pct(values, 0.9):.1f}"

        out.append(
            f"| {label} | {len(rows)} | {cell('tokenize_ms')} | {cell('to_core_ms')} | {cell('queue_ms')} | "
            f"{statistics.fmean(r['steps'] for r in rows):.1f} | {cell('prefill_ms')} | {cell('back_ms')} | {cell('ttft_ms')} |"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", type=Path)
    parser.add_argument("--session", type=int, default=-1)
    parser.add_argument("--gap", type=float, default=2.0, help="seconds of nothing that end a session")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    core = read(args.trace)
    frontend = read(args.trace.with_name(args.trace.name + ".frontend"))
    parts = sessions(core, args.gap)
    print(f"## Step trace: {args.trace.name}", "")
    print(f"{len(parts)} sessions: " + ", ".join(f"{len(p)} events" for p in parts) + f"; session {args.session} below.", "")
    session = parts[args.session]
    lo, hi = session[0]["t"], session[-1]["t"]
    result = analyze(session, [e for e in frontend if lo - 60 <= e["t"] <= hi + 60])
    print("\n".join(report(result)))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
