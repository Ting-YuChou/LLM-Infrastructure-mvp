#!/usr/bin/env python3
"""Inter-token latency by output position, from a detailed `vllm bench serve` result (Q7).

A long output's decode steps grow slower as its context grows (the attention
layers read 32 KiB of KV a token of context), and a drafter's acceptance may
change past its sliding window. The result's percentiles mix every position;
this splits each request's latencies by where in its output they fall.

The benchmark keeps, per request, the output's token count and one latency per
streamed chunk (`itls`, seconds), not the tokens of each chunk. nano streams a
token a chunk, speculative steps included, so its positions are exact; a server
that sends a step's tokens in one chunk (vLLM and SGLang with a drafter) gets
positions estimated as if every chunk of the request carried the same number of
tokens ("per_chunk" in the output: the request's mean; 1.0 means exact).

Writes <label>.positions.json next to the result: for each bucket of output
positions (--buckets, default 0,2048,4096,8192,16384,32768), the tokens in it,
the mean time per token (the chunks' latencies over their tokens), the chunks'
latency percentiles; each request's time per token in windows of --window
tokens; and the totals. The raw file (<label>.raw.json, every request's text
and latencies) is replaced by <label>.itls.json.gz: the latencies rounded to
10 us, the texts only with --keep-texts (think's real outputs: where two
servers' greedy outputs part).

  python long_positions.py serve/nano_q7_w4_c16.raw.json --label nano_q7_w4_c16
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from bisect import bisect_right
from pathlib import Path

DEFAULT_BUCKETS = (0, 2048, 4096, 8192, 16384, 32768)


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def chunk_positions(output_len: int, chunks: int) -> tuple[float, list[float]]:
    """(tokens a chunk, the output position each chunk starts at): the first
    token comes with the TTFT, the other output_len - 1 in `chunks` chunks."""
    per_chunk = (output_len - 1) / chunks
    return per_chunk, [1 + per_chunk * k for k in range(chunks)]


def summarize(result: dict, buckets: tuple[int, ...] = DEFAULT_BUCKETS, window: int = 1024) -> dict:
    edges = list(buckets)
    stats = [{"from": lo, "to": hi, "tokens": 0.0, "seconds": 0.0, "itls": []} for lo, hi in zip(edges, edges[1:])]
    requests = []
    for output_len, itls in zip(result.get("output_lens", []), result.get("itls", [])):
        if not itls or output_len < 2:
            continue
        per_chunk, starts = chunk_positions(output_len, len(itls))
        windows: dict[int, list[float]] = {}
        for start, itl in zip(starts, itls):
            index = bisect_right(edges, start) - 1
            if 0 <= index < len(stats):
                bucket = stats[index]
                bucket["tokens"] += per_chunk
                bucket["seconds"] += itl
                bucket["itls"].append(itl)
            spent = windows.setdefault(int(start // window), [0.0, 0.0])
            spent[0] += itl
            spent[1] += per_chunk
        requests.append({
            "output_len": output_len,
            "chunks": len(itls),
            "per_chunk": round(per_chunk, 3),
            "ms_per_token_by_window": [round(spent[0] / spent[1] * 1e3, 3) for _, spent in sorted(windows.items())],
        })
    table = []
    for bucket in stats:
        if not bucket["itls"]:
            continue
        ms = [itl * 1e3 for itl in bucket["itls"]]
        table.append({
            "from": bucket["from"],
            "to": bucket["to"],
            "tokens": round(bucket["tokens"]),
            "ms_per_token": round(bucket["seconds"] / bucket["tokens"] * 1e3, 3),
            "chunk_ms_p50": round(percentile(ms, 50), 3),
            "chunk_ms_p90": round(percentile(ms, 90), 3),
            "chunk_ms_p99": round(percentile(ms, 99), 3),
        })
    per_chunk = [r["per_chunk"] for r in requests]
    return {
        "requests": len(requests),
        "output_tokens": sum(r["output_len"] for r in requests),
        "output_len_min": min((r["output_len"] for r in requests), default=0),
        "output_len_max": max((r["output_len"] for r in requests), default=0),
        "tokens_per_chunk": round(sum(per_chunk) / len(per_chunk), 3) if per_chunk else None,
        "positions": "exact" if per_chunk and max(abs(p - 1) for p in per_chunk) < 0.02 else "estimated",
        "window": window,
        "buckets": table,
        "per_request": requests,
    }


def compact(result: dict, texts: bool = False) -> dict:
    """What the positions came from: latencies to 10 us, the texts only with ``texts``."""
    keep = {key: result[key] for key in ("output_lens", "input_lens", "start_times") if key in result}
    keep["ttfts"] = [round(t, 5) for t in result.get("ttfts", [])]
    keep["latencies"] = [round(t, 5) for t in result.get("latencies", [])]
    keep["itls"] = [[round(t, 5) for t in itls] for itls in result.get("itls", [])]
    keep["errors"] = [e for e in result.get("errors", []) if e]
    if texts:
        keep["generated_texts"] = result.get("generated_texts", [])
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw", type=Path, help="<label>.raw.json (serve_summary.py --keep-raw)")
    parser.add_argument("--label", required=True)
    parser.add_argument("--buckets", default=",".join(map(str, DEFAULT_BUCKETS)))
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--keep-raw", action="store_true", help="leave the raw file in place")
    parser.add_argument("--keep-texts", action="store_true", help="the outputs' texts go into the compact copy")
    args = parser.parse_args()
    result = json.loads(args.raw.read_text())
    buckets = tuple(int(b) for b in args.buckets.split(","))
    summary = {"label": args.label, **summarize(result, buckets, args.window)}
    base = args.raw.name.removesuffix(".raw.json")
    (args.raw.parent / f"{base}.positions.json").write_text(json.dumps(summary, indent=1))
    with gzip.open(args.raw.parent / f"{base}.itls.json.gz", "wt") as out:
        json.dump(compact(result, args.keep_texts), out)
    if not args.keep_raw:
        args.raw.unlink()
    line = {key: summary[key] for key in ("label", "requests", "output_tokens", "tokens_per_chunk", "positions")}
    line["ms_per_token"] = {f"{b['from']}-{b['to']}": b["ms_per_token"] for b in summary["buckets"]}
    print("Q35_POSITIONS " + json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
