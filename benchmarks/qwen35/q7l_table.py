#!/usr/bin/env python3
"""Q7l: config.fast_stream_output on (nano_q7l_on, Qwen's default) against off
(nano_q7l_off), from one run on one VM.

    python q7l_table.py results/<q7l run> > q7l.md

- humrep (humaneval at c=16 and c=64, several rounds each): each round's TTFT p50, E2EL p50, TPOT
  p50, ITL p99 and output tok/s; the rounds' mean and its standard error, by setting;
- think16 (long reasoning at c=16): the same from its one run, and the client's chunk gaps by
  output position (long_positions.py);
- the frontend's step trace (its .frontend file), by workload:
  - for each core message, the event loop's time from "dispatch" to "streamed" (the requests it
    woke have streamed their tokens), whole and per output, and from "message" (the reader thread
    got it) to "dispatch" (the loop got to it);
  - for each new request, whether its handler started ("received") right after a message's tokens
    were streamed (it had waited for them), and how long after that message's dispatch;
  - TTFT at the frontend: "received" to "first_token", and split with the core's trace
    (step_trace.analyze): tokenizing, the way to the core, its queue, the prompt's steps, back;
  - each humrep round's cost a message's output.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
import sys
from pathlib import Path

ARMS = (("on", "nano_q7l_on"), ("off", "nano_q7l_off"))
BENCH = (
    ("TTFT p50", "median_ttft_ms", 1),
    ("TTFT p99", "p99_ttft_ms", 1),
    ("E2EL p50", "median_e2el_ms", 0),
    ("TPOT p50", "median_tpot_ms", 2),
    ("ITL p99", "p99_itl_ms", 1),
    ("tok/s", "output_throughput", 0),
)
# A new request counts as having waited for a message's tokens when its handler started within
# this long after they were streamed.
AFTER_BURST_S = 0.002
GAP_S = 1.5  # a pause this long between frontend events splits workloads (bench runs)
KINDS = {16: "warm-up", 64: "humaneval c16", 164: "humaneval c64", 32: "think c16"}


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else math.nan


def mean_se(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    if len(values) == 1:
        return values[0], math.nan
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def fmt(value: float, digits: int = 1) -> str:
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:,.{digits}f}"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def rounds(serve: Path, name: str, c: int) -> list[dict]:
    out, r = [], 1
    while (path := serve / f"{name}_humaneval_c{c}_r{r}.json").exists():
        out.append(json.loads(path.read_text()))
        r += 1
    return out


def humrep_tables(serve: Path) -> list[str]:
    lines = ["## humrep: humaneval, rounds of c=16 and c=64", ""]
    data = {(arm, c): rounds(serve, name, c) for arm, name in ARMS for c in (16, 64)}
    if not any(data.values()):
        return lines + ["(no humrep results)", ""]
    lines += [
        "Mean of the rounds ± its standard error (ms; tok/s for throughput); on − off and its standard error.",
        "",
        "| c | metric | on | off | on − off |",
        "|---|---|---|---|---|",
    ]
    for c in (16, 64):
        for title, key, digits in BENCH:
            on = mean_se([d[key] for d in data["on", c]])
            off = mean_se([d[key] for d in data["off", c]])
            diff = on[0] - off[0]
            se = math.sqrt((on[1] if not math.isnan(on[1]) else 0) ** 2 + (off[1] if not math.isnan(off[1]) else 0) ** 2)
            lines.append(
                f"| {c} | {title} | {fmt(on[0], digits)} ± {fmt(on[1], digits)} | {fmt(off[0], digits)} ± "
                f"{fmt(off[1], digits)} | {diff:+,.{digits}f} ± {fmt(se, digits)} |"
            )
    lines += ["", "Each round's TTFT p50 (ms), in the order they ran:", "", "| c | on | off |", "|---|---|---|"]
    for c in (16, 64):
        on = ", ".join(fmt(d["median_ttft_ms"]) for d in data["on", c])
        off = ", ".join(fmt(d["median_ttft_ms"]) for d in data["off", c])
        lines.append(f"| {c} | {on} | {off} |")
    lines += ["", f"Rounds: on {len(data['on', 16])} + {len(data['on', 64])}, off {len(data['off', 16])} + {len(data['off', 64])}.", ""]
    return lines


def think_table(serve: Path) -> list[str]:
    lines = ["## think16: long reasoning at c=16", ""]
    runs = {arm: load(serve / f"{name}_math_think_c16.json") for arm, name in ARMS}
    if not any(runs.values()):
        return lines + ["(no think16 results)", ""]
    lines += ["| metric | on | off | on / off |", "|---|---|---|---|"]
    for title, key, digits in BENCH:
        on, off = (runs[arm][key] if runs[arm] else math.nan for arm in ("on", "off"))
        lines.append(f"| {title} | {fmt(on, digits)} | {fmt(off, digits)} | {fmt(on / off if off else math.nan, 3)} |")
    positions = {arm: load(serve / f"{name}_math_think_c16.positions.json") for arm, name in ARMS}
    if all(positions.values()):
        lines += [
            "",
            "The client's chunk gaps by output position (ms; p50 is a gap inside one message's tokens):",
            "",
            "| positions | on p50 | off p50 | on p90 | off p90 | on p99 | off p99 |",
            "|---|---|---|---|---|---|---|",
        ]
        off_buckets = {(b["from"], b["to"]): b for b in positions["off"]["buckets"]}
        for b in positions["on"]["buckets"]:
            o = off_buckets.get((b["from"], b["to"]))
            if o is None:
                continue
            lines.append(
                f"| {b['from']:,}–{b['to']:,} | {b['chunk_ms_p50']:.3f} | {o['chunk_ms_p50']:.3f} | {b['chunk_ms_p90']:.1f} | "
                f"{o['chunk_ms_p90']:.1f} | {b['chunk_ms_p99']:.1f} | {o['chunk_ms_p99']:.1f} |"
            )
    return lines + [""]


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return sorted((json.loads(line) for line in path.read_text().splitlines() if line.strip()), key=lambda e: e["t"])


def split(events: list[dict]) -> list[list[dict]]:
    out, current = [], []
    for event in events:
        if current and event["t"] - current[-1]["t"] > GAP_S:
            out.append(current)
            current = []
        current.append(event)
    if current:
        out.append(current)
    return out


def workload(events: list[dict]) -> dict:
    """One workload's frontend events: messages and new requests."""
    by = lambda name: [e for e in events if e["ev"] == name]  # noqa: E731
    messages, dispatches, streamed = by("message"), by("dispatch"), by("streamed")
    bursts = [
        (d["n"], s["t"] - d["t"]) for d, s in zip(dispatches, streamed) if d["n"] == s["n"] and s["t"] >= d["t"]
    ]
    lag = [d["t"] - m["t"] for m, d in zip(messages, dispatches) if d["t"] >= m["t"]]
    ends = sorted(s["t"] for s in streamed)
    starts = {s["t"]: d["t"] for d, s in zip(dispatches, streamed)}
    waited, frontend_ttft = [], []
    first = {e["req"]: e["t"] for e in by("first_token")}
    for e in by("tokenized"):
        received = e["received"]
        i = bisect.bisect_right(ends, received) - 1
        if i >= 0 and received - ends[i] <= AFTER_BURST_S and ends[i] in starts:
            waited.append(received - starts[ends[i]])
        if e["req"] in first:
            frontend_ttft.append(first[e["req"]] - received)
    return {
        "requests": len(by("tokenized")),
        "bursts": bursts,
        "lag": lag,
        "waited": waited,
        "frontend_ttft": frontend_ttft,
        "start": events[0]["t"],
        "end": events[-1]["t"],
    }


def trace_tables(serve: Path) -> list[str]:
    lines = ["## The frontend's step trace", ""]
    kinds: dict[tuple[str, str], list[dict]] = {}
    for arm, name in ARMS:
        events = read_events(serve / f"{name}_trace.jsonl.frontend")
        for part in split(events):
            w = workload(part)
            kinds.setdefault((arm, KINDS.get(w["requests"], f"{w['requests']} requests")), []).append(w)
    if not kinds:
        return lines + ["(no trace)", ""]
    lines += [
        "Pooled over a workload's runs. A message's time: dispatch to streamed (ms), and per output (µs, the sum over",
        "the sum of outputs). Lag: the reader thread's message to its dispatch on the loop. Waited: new requests whose",
        f"handler started within {AFTER_BURST_S * 1e3:.0f} ms after a message's tokens were streamed, and how long after",
        "that message's dispatch (ms). TTFT at the frontend: received to first token (ms).",
        "",
        "| workload | setting | runs | messages | outputs p50 | time p50 | p90 | max | µs/output | lag p50 | p90 | waited | p50 | p90 | frontend TTFT p50 | p90 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = ["warm-up", "humaneval c16", "humaneval c64", "think c16"]
    names = sorted({k for _, k in kinds}, key=lambda k: (order.index(k) if k in order else len(order), k))
    for kind in names:
        for arm in ("on", "off"):
            runs = kinds.get((arm, kind))
            if not runs:
                continue
            bursts = [b for w in runs for b in w["bursts"]]
            times = [t * 1e3 for _, t in bursts]
            outputs = sum(n for n, _ in bursts)
            per_output = sum(t for _, t in bursts) / outputs * 1e6 if outputs else math.nan
            lag = [x * 1e3 for w in runs for x in w["lag"]]
            waited = [x * 1e3 for w in runs for x in w["waited"]]
            requests = sum(w["requests"] for w in runs)
            ttft = [x * 1e3 for w in runs for x in w["frontend_ttft"]]
            lines.append(
                f"| {kind} | {arm} | {len(runs)} | {len(bursts):,} | {fmt(pct([n for n, _ in bursts], 0.5), 0)} | "
                f"{fmt(pct(times, 0.5), 2)} | {fmt(pct(times, 0.9), 2)} | {fmt(max(times) if times else math.nan, 1)} | "
                f"{fmt(per_output, 1)} | {fmt(pct(lag, 0.5), 2)} | {fmt(pct(lag, 0.9), 2)} | {len(waited)}/{requests} | "
                f"{fmt(pct(waited, 0.5), 1)} | {fmt(pct(waited, 0.9), 1)} | {fmt(pct(ttft, 0.5), 1)} | {fmt(pct(ttft, 0.9), 1)} |"
            )
    # Long outputs: a message's time per output by how far into the run it came (its requests
    # start together, so later is further into longer outputs).
    rows = think_by_time(serve, (0, 10, 30, 60, 90, 1e9))
    if rows:
        lines += ["", "think c16: µs per output by seconds into the run:", "", "| seconds | on | off |", "|---|---|---|", *rows]
    return lines + [""]


def think_by_time(serve: Path, edges: tuple[float, ...]) -> list[str]:
    rows: dict[tuple[float, float], dict[str, float]] = {}
    for arm, name in ARMS:
        events = read_events(serve / f"{name}_trace.jsonl.frontend")
        parts = [p for p in split(events) if sum(e["ev"] == "tokenized" for e in p) == 32]
        if not parts:
            return []
        part = parts[-1]
        start = part[0]["t"]
        dispatches = [e for e in part if e["ev"] == "dispatch"]
        streamed = [e for e in part if e["ev"] == "streamed"]
        for lo, hi in zip(edges, edges[1:]):
            sel = [
                (d["n"], s["t"] - d["t"])
                for d, s in zip(dispatches, streamed)
                if d["n"] == s["n"] and lo <= d["t"] - start < hi and d["n"]
            ]
            outputs = sum(n for n, _ in sel)
            rows.setdefault((lo, hi), {})[arm] = sum(t for _, t in sel) / outputs * 1e6 if outputs else math.nan
    return [
        f"| {lo:.0f}–{'end' if hi > 1e8 else f'{hi:.0f}'} | {fmt(v.get('on', math.nan))} | {fmt(v.get('off', math.nan))} |"
        for (lo, hi), v in rows.items()
    ]


def rounds_table(serve: Path) -> list[str]:
    """Each humrep round's message cost: µs per output (p50, p90) and the share of messages
    above 50 µs per output, messages of 50 outputs or more."""
    lines = [
        "Each humrep round's messages of 50 outputs or more: µs per output p50 / p90, and the share above 50 µs:",
        "",
        "| setting | c=16 rounds | c=64 rounds |",
        "|---|---|---|",
    ]
    for arm, name in ARMS:
        cells = {64: [], 164: []}
        for part in split(read_events(serve / f"{name}_trace.jsonl.frontend")):
            n = sum(e["ev"] == "tokenized" for e in part)
            if n not in cells:
                continue
            dispatches = [e for e in part if e["ev"] == "dispatch"]
            streamed = [e for e in part if e["ev"] == "streamed"]
            per = [(s["t"] - d["t"]) / d["n"] * 1e6 for d, s in zip(dispatches, streamed) if d["n"] >= 50 and d["n"] == s["n"]]
            if per:
                slow = sum(p > 50 for p in per) / len(per)
                cells[n].append(f"{statistics.median(per):.0f}/{pct(per, 0.9):.0f} ({slow:.0%})")
        lines.append(f"| {arm} | {', '.join(cells[64])} | {', '.join(cells[164])} |")
    return lines + [""]


def ttft_parts(serve: Path) -> list[str]:
    """TTFT at the frontend split by the step trace (step_trace.analyze): tokenizing, the way to
    the core (to its scheduler's add), the queue there, the prompt's steps, the token's way back."""
    import step_trace  # noqa: PLC0415 - this directory's module, imported where it runs

    keys = ("tokenize_ms", "to_core_ms", "queue_ms", "prefill_ms", "back_ms", "ttft_ms")
    lines = [
        "TTFT at the frontend, split (ms, p50 of each part over the workload's requests; the parts' p50s need",
        "not add up to the TTFT's):",
        "",
        "| workload | setting | requests | tokenize | to the core | queue | prompt's steps | back | TTFT at the frontend |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows: dict[tuple[str, str], list[dict]] = {}
    for arm, name in ARMS:
        core = step_trace.read(serve / f"{name}_trace.jsonl")
        for part in split(read_events(serve / f"{name}_trace.jsonl.frontend")):
            kind = KINDS.get(sum(e["ev"] == "tokenized" for e in part))
            window = [e for e in core if part[0]["t"] - 0.5 <= e["t"] <= part[-1]["t"] + 0.5]
            if kind is None or kind == "warm-up" or not window:
                continue
            rows.setdefault((kind, arm), []).extend(step_trace.analyze(window, part)["requests"])
    for kind in ("humaneval c16", "humaneval c64", "think c16"):
        for arm in ("on", "off"):
            requests = rows.get((kind, arm))
            if not requests:
                continue
            cells = [fmt(pct([r[k] for r in requests if k in r], 0.5)) for k in keys]
            lines.append(f"| {kind} | {arm} | {len(requests)} | " + " | ".join(cells) + " |")
    return lines + [""]


def server_lines(run: Path) -> list[str]:
    lines = ["## The servers' own lines", ""]
    for _, name in ARMS:
        log = run / "logs" / f"{name}_server.log"
        if not log.exists():
            lines.append(f"- {name}: no log")
            continue
        text = log.read_text(errors="replace").splitlines()
        keep = [line.strip() for line in text if "event loop:" in line or "fast stream output" in line]
        compiles = sum("compiled" in line.lower() and "warn" in line.lower() for line in text)
        lines.append(f"- {name}: " + "; ".join(keep or ["(no event loop or fast stream line)"]) + f"; compile warnings {compiles}")
    return lines + [""]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    serve = args.run / "serve"
    out = [f"# Q7l: fast_stream_output on and off ({args.run.name})", ""]
    out += server_lines(args.run) + humrep_tables(serve) + think_table(serve) + trace_tables(serve)
    if (serve / f"{ARMS[0][1]}_trace.jsonl.frontend").exists():
        out += rounds_table(serve) + ttft_parts(serve)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
