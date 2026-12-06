#!/usr/bin/env python3
"""summary.md of a run of this line: the tagged lines of its step logs as tables.

  python summarize.py <run dir> [console.log ...]

Reads logs/*.log and the console for "Q35_OFFLINE {json}" (vllm_offline_q35.py,
nano_q35.py decode), "Q35_SERVE {json}" (phase 0's serve_summary.py),
"Q35_QUALITY {json}", "Q35_PARITY {json}" and "Q35_PREFILL {json}"
(nano_q35.py) and "Q35_KBENCH {json}", "Q35_KCHUNKS {json}", "Q35_KPREFILL {json}",
"Q35_KW4 {json}", "Q35_KATTN {json}", "Q35_KDRAFT {json}", "Q35_KVERIFY {json}" and "Q35_KBLOCK {json}" (kbench_qwen35.py) lines,
plus status.tsv, tests/pytest.log,
serve/*_facts.txt, and for speculative decoding serve/*.metrics.txt around each workload and
serve/*.accept.txt (the accept lengths SGLang logged).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import step_trace

TAGS = (
    "Q35_OFFLINE", "Q35_SERVE", "Q35_QUALITY", "Q35_PARITY", "Q35_KBENCH", "Q35_KCHUNKS", "Q35_KPREFILL", "Q35_KW4",
    "Q35_PREFILL", "Q35_KATTN", "Q35_KMMA", "Q35_KDRAFT", "Q35_KVERIFY", "Q35_KBLOCK", "Q35_HEAD", "Q35_HEAD2",
    "Q35_POSITIONS", "Q35_LONGCTX",
)


def tagged(run: Path, consoles: list[Path]) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {tag: [] for tag in TAGS}
    seen = set()
    # bench_serve prints its summary line to the console, not to the step's log.
    for log in sorted((run / "logs").glob("*.log")) + [p for p in [run / "console.log", *consoles] if p.exists()]:
        for line in log.read_text(errors="replace").splitlines():
            for tag in TAGS:
                if line.startswith(tag + " {") and line not in seen:
                    seen.add(line)
                    try:
                        rows[tag].append(json.loads(line[len(tag) + 1 :]))
                    except ValueError:
                        pass
    return rows


def fmt(value, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def prefill_stages(r: dict) -> list[str]:
    """A prefill row's timed pass as exclusive milliseconds: the GEMMs, the
    Gated DeltaNet layers' pieces (what the delta rule takes: convolution,
    norms and gates; the rule itself with its output norm in the kernels, the
    chunked rule in the operations; the rest), the attention layers without
    their GEMMs and norms, the norms and residual adds, and what is left of
    the pass. Last, of the GEMMs' time, what dequantizing 4-bit weights took,
    and of the attention layers', the attention kernel itself (rows since K6a)."""
    ms = {path: stage["ms"] for path, stage in r["stages"].items()}
    get = lambda path: ms.get("forward/" + path, 0.0)  # noqa: E731
    linear = sum(value for path, value in ms.items() if path.endswith("/linear"))
    dequantize = sum(value for path, value in ms.items() if path.endswith("/linear/dequantize"))
    inputs = get("gdn/conv") + get("gdn/inputs") + get("gdn/kernel_inputs")
    rule = get("gdn/chunks") + get("gdn/kernel_rule")
    gdn_rest = get("gdn") - get("gdn/linear") - inputs - rule
    attention = get("attention") - get("attention/linear") - get("attention/norm")
    norms = get("add_norm") + get("norm") + get("attention/norm")
    mlp = get("mlp") - get("mlp/linear")
    named = linear + inputs + rule + gdn_rest + attention + norms + mlp
    values = [linear, inputs, rule, gdn_rest, attention, norms, mlp, r["staged_s"] * 1e3 - named, dequantize]
    kernel = ms.get("forward/attention/paged_attention")
    return [fmt(float(value), 0) for value in values] + ["-" if kernel is None else fmt(float(kernel), 0)]


def prefill_variant(r: dict) -> str:
    """How the row's sequences went through the Gated DeltaNet layers (K7a's
    rows say only whether they went in groups)."""
    variant = r.get("variant") or ("groups" if r["together"] else "single")
    variant += " " + ":".join(str(v) for v in r["build"]) if r.get("build") else ""
    if r.get("w4_large"):  # the 4-bit products past that many rows through gemm_w4g32_large
        variant += f", large past {r['w4_large']['max_rows']} rows ({r['w4_large']['ahead']} ahead)"
    if r.get("rule_tiers"):  # the delta rule's CUDA build from that many sequences a step on
        variant += ", " + " ".join(
            f"{fewest}+ {':'.join(str(v) for v in build) if build else 'triton'}" for fewest, build in r["rule_tiers"]
        )
    return variant


def prefix_cache_rows(run: Path) -> list[str]:
    """A row per workload of a nano server with state checkpoints: what its
    /stats counted between the snapshots around the workload."""
    out = []
    for after_path in sorted((run / "serve").glob("*_after.stats.json")):
        before_path = after_path.with_name(after_path.name.replace("_after.", "_before."))
        try:
            after = json.loads(after_path.read_text())
            before = json.loads(before_path.read_text())
        except (OSError, ValueError):
            continue
        if not after.get("state_checkpoints"):
            continue
        delta = {key: after.get(key, 0) - before.get(key, 0) for key in (
            "prefix_query_tokens", "prefix_hit_tokens", "state_checkpoint_hits", "state_checkpoints_written",
            "state_checkpoints_evicted",
        )}
        query = delta["prefix_query_tokens"]
        out.append(
            f"| {after_path.name.removesuffix('_after.stats.json')} | {query} | {delta['prefix_hit_tokens']} | "
            f"{fmt(100 * delta['prefix_hit_tokens'] / query, 1) + '%' if query else 'n/a'} | "
            f"{delta['state_checkpoint_hits']} | {delta['state_checkpoints_written']} | "
            f"{delta['state_checkpoints_evicted']} | {after.get('state_checkpoints_used')} / {after['state_checkpoints']} |"
        )
    return out


def vllm_prefix_rows(run: Path) -> list[str]:
    """A row per workload of a vLLM server whose prefix cache was asked: the
    prompt tokens it looked up and found between the /metrics snapshots around
    the workload (vllm:prefix_cache_queries_total, vllm:prefix_cache_hits_total)."""
    out = []
    for after_path in sorted((run / "serve").glob("vllm*_after.metrics.txt")):
        before = counters(after_path.with_name(after_path.name.replace("_after.", "_before.")))
        after = counters(after_path)

        def delta(name: str) -> float:
            return sum(v for k, v in after.items() if k.split("{")[0] == name) - sum(
                v for k, v in before.items() if k.split("{")[0] == name)

        query, hits = delta("vllm:prefix_cache_queries_total"), delta("vllm:prefix_cache_hits_total")
        if query > 0:
            out.append(f"| {after_path.name.removesuffix('_after.metrics.txt')} | {query:.0f} | {hits:.0f} | "
                       f"{fmt(100 * hits / query, 1)}% |")
    return out


def counters(path: Path) -> dict[str, float]:
    """A /metrics snapshot's samples, keyed by name and labels."""
    values: dict[str, float] = defaultdict(float)
    if not path.exists():
        return values
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)$", line.strip())
        if m and not line.startswith("#"):
            values[m.group(1) + (m.group(2) or "")] += float(m.group(3))
    return values


def speculation(run: Path, row: dict) -> dict | None:
    """What a server's speculative decoding did during one workload: vLLM's
    draft counters between the /metrics snapshots around it, or the mean of
    the accept lengths SGLang's decode log lines printed meanwhile (one per
    log interval, not weighted by tokens)."""
    stem = f"{row['engine']}_{row['run']}"
    accept_log = run / "serve" / f"{stem}.accept.txt"
    if accept_log.exists():
        lengths = [float(x) for x in re.findall(r"accept len: ([0-9.]+)", accept_log.read_text())]
        if lengths:
            return {"accept_length": sum(lengths) / len(lengths), "drafts": None, "by_position": None,
                    "source": f"log, {len(lengths)} lines"}
    # nano: the engine's counters in /stats around the workload; a cycle per
    # sequence and step, and the verify lengths its policy chose (1: plain).
    stats_after = run / "serve" / f"{stem}_after.stats.json"
    if stats_after.exists():
        after_stats = json.loads(stats_after.read_text())
        stats_before = run / "serve" / f"{stem}_before.stats.json"
        before_stats = json.loads(stats_before.read_text()) if stats_before.exists() else {}
        cycles = after_stats.get("spec_num_drafts", 0) - before_stats.get("spec_num_drafts", 0)
        if cycles > 0:
            accepted = after_stats.get("spec_num_accepted_tokens", 0) - before_stats.get("spec_num_accepted_tokens", 0)
            lengths = {
                int(key.rsplit("_", 1)[1]): value - before_stats.get(key, 0)
                for key, value in after_stats.items() if key.startswith("spec_rows_len_")
            }
            mix = " ".join(f"Q{length}:{rows}" for length, rows in sorted(lengths.items(), reverse=True) if rows)
            return {"accept_length": 1 + accepted / cycles, "drafts": int(cycles), "by_position": None,
                    "source": "stats", "lengths": mix}
    before = counters(run / "serve" / f"{stem}_before.metrics.txt")
    after = counters(run / "serve" / f"{stem}_after.metrics.txt")
    # Counters only: each has a "_created" gauge too (a timestamp), under the same labels.
    delta = {name: after[name] - before.get(name, 0.0) for name in after if name.split("{")[0].endswith("_total")}
    drafts = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_drafts"))
    if drafts <= 0:
        return None
    accepted = sum(
        v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_accepted_tokens") and "per_pos" not in k
    )
    by_position = {}
    for name, value in delta.items():
        m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos[^{]*\{.*position="(\d+)"', name)
        if m:
            by_position[int(m.group(1))] = value / drafts
    return {"accept_length": 1 + accepted / drafts, "drafts": int(drafts),
            "by_position": [by_position[k] for k in sorted(by_position)], "source": "metrics"}


def speculation_rows(run: Path, serve_rows: list[dict]) -> list[str]:
    """Q4: each workload's tokens/s, ITL and accept length per server, and the
    tokens/s over the same engine's server without a drafter (the first row of
    that workload whose label starts with the same engine name and counted no drafts)."""
    spec = {id(r): speculation(run, r) for r in serve_rows}
    if not any(spec.values()):
        return []
    plain: dict[tuple[str, str], dict] = {}
    for r in serve_rows:
        if spec[id(r)] is None:
            plain.setdefault((r["engine"].split("_")[0], r["run"]), r)
    out = [
        "## Speculative decoding", "",
        "Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same "
        "engine's server without a drafter on the same workload. By position: the share of drafts "
        "whose token at that depth was accepted; for nano instead its decode rows by the verify length "
        "its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.", "",
        "| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(serve_rows, key=lambda r: (r["run"], r["engine"])):
        info = spec[id(r)]
        base = plain.get((r["engine"].split("_")[0], r["run"]))
        speedup = (
            f"{r['out_tok_s'] / base['out_tok_s']:.2f}x"
            if base and base is not r and r.get("out_tok_s") and base.get("out_tok_s") else "-"
        )
        positions = " ".join(f"{p:.2f}" for p in info["by_position"][:8]) if info and info["by_position"] else "-"
        if info and info.get("lengths"):  # nano: decode rows by verify length instead
            positions = info["lengths"]
        out.append(
            f"| {r['run']} | {r['engine']} | {fmt(r.get('out_tok_s'), 1)} | {speedup} | {fmt(r.get('itl_p50_ms'))} | "
            f"{fmt(r.get('tpot_p50_ms'))} | {fmt(r.get('ttft_p50_ms'), 1)} | "
            f"{fmt(info['accept_length']) if info else '-'} | "
            f"{(info['drafts'] if info['drafts'] is not None else info['source']) if info else '-'} | {positions} |"
        )
    return out + [""]


def w4_tables(rows: list[dict]) -> list[str]:
    """kbench_qwen35.py w4: a projection's call by batch, then a decode step's 128 calls."""
    calls = [r for r in rows if "shape" in r]
    steps = [r for r in rows if "step_ms" in r]
    out = ["## W4A16 products alone (us a call, replayed as a CUDA graph)", ""]
    out += [
        "nano: the kernel as the model launches it; best tile: the fastest of the tiles built for the rows, at one "
        "or two blocks per SM; Marlin: vLLM's on the same codes and scales.",
        "",
        "| projection | rows | nano | its tile | best tile | (us) | Marlin | nano / Marlin | dequantize + cuBLAS | "
        "cuBLAS on bf16 | nano GB/s | of 1555 | against Marlin: max diff / rms | same bits |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in calls:
        if "error" in r:
            out.append(f"| {r['shape']} | {r['rows']} | error: {r['error'][:100]} |" + " |" * 11)
            continue
        us = r["us"]
        tiles = {impl: value for impl, value in us.items() if impl.startswith("nano ")}
        marlin = us.get("marlin")
        cells = [
            fmt(us.get("nano"), 1),
            r.get("auto_tile", "-"),
            r.get("best_tile", "-"),
            fmt(min(tiles.values()), 1) if tiles else "-",
            fmt(marlin, 1) if marlin else "- " + r.get("marlin_error", "")[:60],
            fmt(us["nano"] / marlin, 3) if marlin and "nano" in us else "-",
            fmt(us["dequantize + cublas"], 1),
            fmt(us["cublas bf16"], 1),
            fmt(r.get("nano_gb_per_s"), 0),
            f"{r['share_of_bandwidth'] * 100:.0f}%" if "share_of_bandwidth" in r else "-",
            fmt(r.get("marlin_max_diff_of_rms"), 4),
            f"{r['marlin_same_bits'] * 100:.1f}%" if "marlin_same_bits" in r else "-",
        ]
        out.append(f"| {r['shape']} ({r['n']}{'+' + str(r['dense']) if r['dense'] else ''} x {r['k']}) | {r['rows']} | " + " | ".join(cells) + " |")
    large = [r for r in calls if "us" in r and "large" in r["us"]]
    if large:
        out += [
            "",
            "The kernel of prefill-sized batches (csrc/w4a16_g32_large.cu), us a call. large: as w4g32_linear "
            "launches it (its chunks of rows, the loads two tiles ahead, at most large_x_bytes of x a launch); other "
            "budgets of x: where they launch otherwise (unlimited: up to eight chunks a launch); nano: gemm_w4g32 in "
            "as many launches as the rows take.",
            "",
            "| projection | rows | launches (rows, chunk) | large | loads 1 ahead | other budgets of x | other chunks | nano | "
            "dequantize + cuBLAS | cuBLAS on bf16 | large / dequantize + cuBLAS | large TFLOPS | cuBLAS TFLOPS | "
            "against cuBLAS: max diff / rms | same bits |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in large:
            us = r["us"]
            others = ", ".join(
                f"{impl.removeprefix('large chunk ')}: {fmt(value, 1)}"
                for impl, value in us.items() if impl.startswith("large chunk ")
            )
            budgets = ", ".join(
                f"{impl.removeprefix('large x ')}: {fmt(value, 1)}" for impl, value in us.items() if impl.startswith("large x ")
            )
            cells = [
                " ".join(f"{part}/{chunk}" for part, chunk in r["large_launches"]),
                fmt(us["large"], 1),
                fmt(us.get("large ahead 1"), 1),
                budgets or "-",
                others or "-",
                fmt(us.get("nano"), 1),
                fmt(us["dequantize + cublas"], 1),
                fmt(us["cublas bf16"], 1),
                fmt(us["large"] / us["dequantize + cublas"], 3),
                fmt(r.get("large_tflops"), 0),
                fmt(r.get("cublas_tflops"), 0),
                fmt(r.get("large_max_diff_of_rms"), 4),
                f"{r['large_same_bits'] * 100:.1f}%" if "large_same_bits" in r else "-",
            ]
            out.append(f"| {r['shape']} ({r['n']}{'+' + str(r['dense']) if r['dense'] else ''} x {r['k']}) | {r['rows']} | " + " | ".join(cells) + " |")
    if steps:
        out += ["", "A step's 128 products (ms):", ""]
        out += [
            "| rows | nano | best tiles | Marlin | nano / Marlin | dequantize + cuBLAS | cuBLAS on bf16 | large | "
            "best large | large / dequantize + cuBLAS | large / Marlin |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in steps:
            ms = r["step_ms"]
            ratio = fmt(ms["nano"] / ms["marlin"], 3) if ms.get("nano") and ms.get("marlin") else "-"
            big = ms.get("large")
            out.append(
                f"| {r['rows']} | {fmt(ms.get('nano'), 3)} | {fmt(ms.get('best tile'), 3)} | {fmt(ms.get('marlin'), 3)} | "
                f"{ratio} | {fmt(ms.get('dequantize + cublas'), 3)} | {fmt(ms.get('cublas bf16'), 3)} | "
                f"{fmt(big, 3)} | {fmt(ms.get('best large'), 3)} | "
                f"{fmt(big / ms['dequantize + cublas'], 3) if big and ms.get('dequantize + cublas') else '-'} | "
                f"{fmt(big / ms['marlin'], 3) if big and ms.get('marlin') else '-'} |"
            )
    return out + [""]


def mma_tables(rows: list[dict]) -> list[str]:
    """kbench_qwen35.py mma: TFLOPS of an mma-only loop by warps an SM is given."""
    out = [
        "## Tensor cores alone (an mma-only loop, TFLOPS of the device; bf16 peak 312)", "",
        "Rows: accumulators a thread (registers: 155-159 / 91-95 / 59-64 at 32 / 16 / 8, so an SM holds 12 / 20 / 32 warps) and "
        "integer instructions after each mma. Columns: warps an SM is given; past what it holds, blocks wait.", "",
    ]
    warps = sorted({r["warps_per_sm"] for r in rows})
    out += ["| accumulators | instructions after an mma | " + " | ".join(str(w) for w in warps) + " |",
            "|---|---|" + "---|" * len(warps)]
    for acc, fill in sorted({(r["acc"], r["fill"]) for r in rows}, reverse=True):
        cells = {r["warps_per_sm"]: r for r in rows if (r["acc"], r["fill"]) == (acc, fill)}
        out.append(
            f"| {acc} | {fill} | "
            + " | ".join(fmt(cells[w].get("tflops"), 0) if w in cells and "error" not in cells[w] else "-" for w in warps)
            + " |"
        )
    return out + [""]


def draft_tables(rows: list[dict]) -> list[str]:
    """kbench_qwen35.py draft: the drafter's products, dense against quantized, by row count."""
    out = [
        "## The DFlash drafter's products alone (us; six layers' projections, fc, the head; CUDA graphs)", "",
        "x: the quantized copy's time over the dense weight's (below 1: the copy is faster). A draft of B sequences "
        "and Q tokens runs its layers at B x Q rows and its head at B x (Q - 1); fc runs on the tokens a step verified.", "",
        "| rows | layers bf16 | layers 4-bit | x | fc bf16 | fc 4-bit | x | head bf16 | head 8-bit | x | head 4-bit | x |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def ratio(r, group, form):
        dense, quantized = r.get(f"{group}_dense_us"), r.get(f"{group}_{form}_us")
        return fmt(quantized / dense, 2) if dense and quantized else "-"

    for r in rows:
        out.append(
            f"| {r['rows']} | {fmt(r.get('layers_dense_us'), 0)} | {fmt(r.get('layers_w4a16_us'), 0)} | "
            f"{ratio(r, 'layers', 'w4a16')} | {fmt(r.get('fc_dense_us'), 0)} | {fmt(r.get('fc_w4a16_us'), 0)} | "
            f"{ratio(r, 'fc', 'w4a16')} | {fmt(r.get('head_dense_us'), 0)} | {fmt(r.get('head_w8a16_us'), 0)} | "
            f"{ratio(r, 'head', 'w8a16')} | {fmt(r.get('head_w4a16_us'), 0)} | {ratio(r, 'head', 'w4a16')} |"
        )
    errors = [(r["rows"], key, value) for r in rows for key, value in r.items() if key.endswith("_error")]
    out += [f"- {rows_} rows, {key[:-6]}: {value}" for rows_, key, value in errors]
    return out + [""]


def verify_tables(rows: list[dict]) -> list[str]:
    """kbench_qwen35.py verify: us a layer of the verify and the commit (every
    token) by sequences and block, per build (split columns : warps; the
    chunk kernels' with a c and their dot precision)."""

    def key(r):
        return r.get("chunk", False), r["split"], r["num_warps"], r.get("dot")

    def name(build):
        chunk, split, warps, dot = build
        columns = "whole" if split == 0 else split
        return f"c{columns}:{warps}:{dot}" if chunk else f"{columns}:{warps}"

    builds = list(dict.fromkeys(key(r) for r in rows))
    names = [name(build) for build in builds]
    out = [
        "## Gated DeltaNet verify and commit (us a layer; 24 layers' launches as one CUDA graph)", "",
        "Builds: value columns a program (whole: a program per key head) : warps; c: the chunk kernels (Q4e) and "
        "their tl.dot precision. Each cell verify / commit.", "",
        "| sequences | block | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names),
    ]
    for shape in dict.fromkeys((r["sequences"], r["block"]) for r in rows if "sequences" in r):
        cells = []
        for build in builds:
            r = next((r for r in rows if (r["sequences"], r["block"]) == shape and key(r) == build), {})
            if r.get("check") is not True:
                cells.append("check failed" if r else "-")
            elif "error" in r:
                cells.append("error")
            else:
                cells.append(f"{fmt(r.get('verify_us_per_layer'), 1)} / {fmt(r.get('commit_us_per_layer'), 1)}")
        out.append(f"| {shape[0]} | {shape[1]} | " + " | ".join(cells) + " |")
    failed = {name(key(r)): r["check"] for r in rows if r.get("check") is not True}
    out += [f"- check of {build}: {check}" for build, check in failed.items()]
    return out + [""]


def head_tables(rows: list[dict]) -> list[str]:
    """nano_q35.py head (K5's go / no-go): the vocab rows a provable bound
    keeps per position for each coarse copy of the lm_head, then the
    products alone by row count."""
    formats = [r for r in rows if "format" in r]
    times = [r for r in rows if "rows" in r]
    out = [
        "## Two-stage lm_head: vocab rows the bound keeps per position (K5)", "",
        "| copy | GB | positions | p50 | p90 | p99 | p99.9 | max | > 256 | > 1024 | > 4096 | token dropped | "
        "bound used at the token p50 / max | ‖W − W'‖ / ‖W‖ p50 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in formats:
        share = r["share_over"]
        out.append(
            f"| {r['format']} | {r['coarse_gb']} | {r['positions']} | {r['kept_p50']} | {r['kept_p90']} | {r['kept_p99']} | "
            f"{r['kept_p999']} | {r['kept_max']} | {share['256'] * 100:.2f}% | {share['1024'] * 100:.2f}% | "
            f"{share['4096'] * 100:.2f}% | {r['token_dropped']} | {fmt(r['bound_use_at_token_p50'], 3)} / "
            f"{fmt(r['bound_use_at_token_max'], 3)} | {fmt(r['residual_over_row_norm_p50'], 4)} |"
        )
    if times:
        names = [key for key in times[0] if key.endswith("_ms")]
        out += ["", "The head's product alone (ms, a CUDA graph replay):", "",
                "| rows | " + " | ".join(name[:-3] for name in names) + " |", "|---|" + "---|" * len(names)]
        out += [f"| {r['rows']} | " + " | ".join(fmt(r.get(name), 3) for name in names) + " |" for r in times]
    return out + [""]


def head2_tables(rows: list[dict]) -> list[str]:
    """nano_q35.py head2 (K5's gate): the two-stage head's kernels against
    the bf16 head on real inputs, then both heads' times."""
    out = [
        "## Two-stage lm_head against the bf16 head (K5's gate, kernels/two_stage_head.py)", "",
        "| split | positions | load check | argmax differs | candidate bits differ | candidates p50 | p90 | p99 | "
        "p99.9 | max | past capacity | GB more |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r['split']} | {r['positions']} | {r['check']} | {r['token_mismatch']} | {r['candidate_bit_mismatch']} | "
            f"{r['kept_p50']} | {r['kept_p90']} | {r['kept_p99']} | {r['kept_p999']} | {r['kept_max']} | "
            f"{r['over_capacity']} (capacity {r['capacity']}) | {r['extra_gb']} |"
        )
    timed = [r for r in rows if "bf16_ms_16" in r]
    if timed:
        out += ["", "The heads alone on real inputs (ms, a CUDA graph replay; sampled: one row samples, the full head):", "",
                "| rows | bf16 | two-stage | two-stage, a row sampled |", "|---|---|---|---|"]
        for r in timed:
            for count in (1, 16):
                out.append(
                    f"| {count} | {fmt(r.get(f'bf16_ms_{count}'), 3)} | {fmt(r.get(f'two_stage_ms_{count}'), 3)} | "
                    f"{fmt(r.get(f'sampled_ms_{count}'), 3)} |"
                )
    return out + [""]


def attention_tables(rows: list[dict]) -> list[str]:
    """kbench_qwen35.py attention: each launch setting's check, then the 8
    layers' launches of a step per shape and setting."""
    checks = [r for r in rows if "config" in r]
    shapes = [r for r in rows if "sequences" in r]
    out = ["## The prefill attention kernel alone (16 heads on 4, 256 wide; 8 layers' launches as one CUDA graph)", ""]
    out += ["| setting | query rows | context tokens | num_warps | num_stages | matches the reference | check, s |", "|---|---|---|---|---|---|---|"]
    for r in checks:
        launch = r["launch"]
        out.append(
            f"| {r['config']} | {launch['block_m']} | {launch['block_n']} | {launch['num_warps']} | {launch['num_stages']} | "
            f"{r['matches']} | {r.get('check_s', '-')} |"
        )
    names = [r["config"] for r in checks if r["matches"] is True]
    out += ["", "ms a step (8 layers) per setting; the fastest in TFLOPS (4 flops a token pair, head and channel)", ""]
    out += [
        "| sequences | new tokens | cached before them | TFLOP | " + " | ".join(names) + " | fastest | TFLOPS |",
        "|---|---|---|---|" + "---|" * (len(names) + 2),
    ]
    for r in shapes:
        head = f"| {r['sequences']} | {r['tokens']} | {r['cached']} | {fmt(r['tflop'], 3)} |"
        if "error" in r:
            out.append(f"{head} error: {r['error'][:80]} |" + " |" * (len(names) + 1))
            continue
        cells = [fmt(r["ms_step"].get(name), 3) if isinstance(r["ms_step"].get(name), float) else "failed" for name in names]
        out.append(f"{head} " + " | ".join(cells) + f" | {r.get('best', '-')} | {fmt(r.get('best_tflops'), 1)} |")
    return out + [""]


def block_tables(rows: list[dict]) -> list[str]:
    """kbench_qwen35.py block: a step's block attention layers per part and shape, ms by launch."""
    out = []
    for part in dict.fromkeys(r["part"] for r in rows):
        mine = [r for r in rows if r["part"] == part]
        names = list(dict.fromkeys(name for r in mine for name in r["ms_step"]))
        layers = mine[0]["layers"]
        out += [f"## The speculative step's block attention alone: the {part}'s {layers} layers as one CUDA graph", "",
                "ms a step by launch (config/order; batch: the grid as it has always launched, rows: rows_first); "
                "KV MB: what the layers have to read once; GB/s: that over the fastest time", "",
                "| sequences | block | context | KV MB | " + " | ".join(names) + " | fastest | GB/s | largest diff |",
                "|---|---|---|---|" + "---|" * (len(names) + 3)]
        for r in mine:
            head = f"| {r['sequences']} | {r['block']} | {r['context']}{' spread' if r['spread'] else ''} | {fmt(r.get('kv_mb'), 1)} |"
            if "error" in r:
                out.append(f"{head} error: {r['error'][:80]} |" + " |" * (len(names) + 2))
                continue
            cells = [fmt(r["ms_step"].get(name), 3) if isinstance(r["ms_step"].get(name), float) else "failed" for name in names]
            best = r.get("best")
            diff = max(r["max_diff"].values()) if r.get("max_diff") else None
            out.append(f"{head} " + " | ".join(cells) + f" | {best or '-'} | {fmt((r.get('gbps') or {}).get(best), 0)} | "
                       f"{fmt(diff, 4)} |")
        out.append("")
    return out


def main() -> None:
    run = Path(sys.argv[1])
    rows = tagged(run, [Path(p) for p in sys.argv[2:]])
    out = [f"# Run {run.name}", ""]
    status = run / "status.tsv"
    if status.exists():
        out += ["## Steps", "", "| step | exit | seconds |", "|---|---|---|"]
        out += ["| " + " | ".join(line.split("\t")) + " |" for line in status.read_text().splitlines()]
        out.append("")
    tests = run / "tests" / "pytest.log"
    if tests.exists():
        lines = tests.read_text(errors="replace").splitlines()
        bad = [line for line in lines if line.startswith(("FAILED", "ERROR", "SKIPPED"))]
        out += ["## Tests on the GPU", "", "```text", *bad[:60], *lines[-1:], "```", ""]
    for r in rows["Q35_PARITY"]:
        against = "its own dequantized weights (the hf keys read: that reference)" if r.get("reference") == "dequant" else "transformers"
        out += [f"## nano_vllm against {against}", "", "| | |", "|---|---|"]
        out += [f"| {key} | {fmt(value, 6) if isinstance(value, float) else value} |" for key, value in r.items()]
        out.append("")
    if rows["Q35_KBENCH"]:
        out += ["## Kernels alone (24 layers' launches as one CUDA graph)", ""]
        out += ["| kernel | batch | num_warps | ms/step | us/launch | state GB/s | of 1555 GB/s |", "|---|---|---|---|---|---|---|"]
        for r in rows["Q35_KBENCH"]:
            if "error" in r:
                out.append(f"| {r['kernel']} | {r['batch']} | {r['num_warps']} | error: {r['error'][:80]} | | | |")
                continue
            warps = f"{r['num_warps']}{' (default)' if r.get('default') else ''}"
            out.append(
                f"| {r['kernel']} | {r['batch']} | {warps} | {fmt(r['ms_per_step'], 3)} | {fmt(r['us_per_launch'], 1)} | "
                f"{fmt(r['state_gb_per_s'], 0)} | {r['share_of_bandwidth'] * 100:.0f}% |"
            )
        out.append("")
    if rows["Q35_KPREFILL"]:
        checks = [r for r in rows["Q35_KPREFILL"] if r.get("kernel") == "gdn_prefill" and "columns" in r]
        shapes = [r for r in rows["Q35_KPREFILL"] if "sequences" in r]
        out += ["## The Gated DeltaNet prefill kernels alone (one layer, eager)", ""]
        out += ["| value columns a program | num_warps | matches the reference, fp32 | bf16 |", "|---|---|---|---|"]
        out += [f"| {r['columns']} | {r['num_warps']} | {r['matches_fp32']} | {r['matches_bf16']} |" for r in checks]
        rules = [r for r in rows["Q35_KPREFILL"] if r.get("kernel") == "gdn_rule"]
        if rules:
            out += ["", "The delta rule's CUDA kernel:", ""]
            out += [
                "| state rows a thread | computing warps | moving warps | tokens a slot | matches the reference, fp32 | bf16 |",
                "|---|---|---|---|---|---|",
            ]
            out += [
                f"| {r['rows']} | {r['num_warps']} | {r['movers']} | {r['slot_tokens']} | {r['matches_fp32']} | "
                f"{r['matches_bf16']} |"
                for r in rules
            ]
        chunk_checks = [r for r in rows["Q35_KPREFILL"] if r.get("kernel") == "gdn_chunk"]
        if chunk_checks:
            out += ["", "The chunked rule (kernels/gdn_chunk.py):", ""]
            out += [
                "| value columns a scan program | prep warps | scan warps | precision | scan stages "
                "| matches the reference, fp32 | bf16 |",
                "|---|---|---|---|---|---|---|",
            ]
            out += [
                f"| {r['build']} (kernels/fla_gdn.py) | | | | | {r['matches_fp32']} | {r['matches_bf16']} |"
                if "build" in r else
                f"| {r['columns']} | {r['prep_warps']} | {r['scan_warps']} | {r['precision']} | "
                f"{r.get('scan_stages', 3)} | {r['matches_fp32']} | {r['matches_bf16']} |"
                for r in chunk_checks
            ]

        def build_order(build):
            # The Triton builds (columns:warps), the CUDA ones ("cuda rows:warps:movers:tokens"), the chunked
            # ones ("chunk columns:warps:warps:precision:stages"), then vLLM's FLA.
            kind = next((i for i, p in enumerate(("cuda ", "chunk ", "fla")) if build.startswith(p)), -1)
            return (kind + 1, build)

        builds = sorted({build for r in shapes for build in r.get("rule_ms", {})}, key=build_order)
        out += [
            "",
            "ms: the inputs' launches, the output norm's, then the rule's (with its output norm) per build "
            "(columns:warps; cuda rows:warps:movers:tokens; chunk columns:prep warps:scan warps:precision:stages; "
            "fla (vLLM): vLLM's chunk_gated_delta_rule, without the output norm)",
            "",
        ]
        out += [
            "| sequences | tokens | inputs | norm | " + " | ".join(builds) + " |", "|---|---|---|---|" + "---|" * len(builds)
        ]
        for r in shapes:
            if "error" in r:
                out.append(f"| {r['sequences']} | {r['tokens']} | error: {r['error'][:80]} | |" + " |" * len(builds))
                continue
            cells = [fmt(r["rule_ms"].get(build), 3) for build in builds]
            out.append(
                f"| {r['sequences']} | {r['tokens']} | {fmt(r['inputs_ms'], 3)} | {fmt(r.get('norm_ms'), 3)} | "
                + " | ".join(cells) + " |"
            )
        diffs = [(r, name, d) for r in shapes for key in ("chunk_vs_rule", "fla_vs_rule")
                 for name, d in ((r.get(key) or {}).items() if key == "chunk_vs_rule" else
                                 ([("fla (vLLM)", r[key])] if key in r else []))]
        if diffs:
            out += ["", "Against the token-by-token rule from the same states (relative to the mean magnitude):", ""]
            out += ["| sequences | tokens | build | output mean | output max | state mean | state max |",
                    "|---|---|---|---|---|---|---|"]
            out += [
                f"| {r['sequences']} | {r['tokens']} | {name} | {d.get('out_mean', '')} | {d.get('out_max', '')} | "
                f"{d.get('state_mean', '')} | {d.get('state_max', '')} |"
                for r, name, d in diffs
            ]
        out.append("")
    if rows["Q35_KW4"]:
        out += w4_tables(rows["Q35_KW4"])
    if rows["Q35_KMMA"]:
        out += mma_tables(rows["Q35_KMMA"])
    if rows["Q35_KATTN"]:
        out += attention_tables(rows["Q35_KATTN"])
    if rows["Q35_KDRAFT"]:
        out += draft_tables(rows["Q35_KDRAFT"])
    if rows["Q35_KVERIFY"]:
        out += verify_tables(rows["Q35_KVERIFY"])
    if rows["Q35_KBLOCK"]:
        out += block_tables(rows["Q35_KBLOCK"])
    if rows["Q35_HEAD"]:
        out += head_tables(rows["Q35_HEAD"])
    if rows["Q35_HEAD2"]:
        out += head2_tables(rows["Q35_HEAD2"])
    if rows["Q35_KCHUNKS"]:
        out += ["## One Gated DeltaNet layer's prefill, piece by piece (eager PyTorch operations, ms)", ""]
        out += [
            "| sequences | tokens | conv1d | conv as taps | (max diff) | gdn_inputs | gdn_chunks | with TF32 | (max diff, relative) | two solves | one solve |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows["Q35_KCHUNKS"]:
            if "error" in r:
                out.append(f"| {r['sequences']} | {r['tokens']} | error: {r['error'][:80]} | | | | | | | | |")
                continue
            keys = (
                "conv1d_ms", "conv_taps_ms", "conv_taps_max_diff", "inputs_ms", "chunks_ms", "chunks_tf32_ms",
                "chunks_tf32_max_diff", "two_solves_ms", "one_solve_ms",
            )
            out.append(f"| {r['sequences']} | {r['tokens']} | " + " | ".join(fmt(r.get(key), 3) for key in keys) + " |")
        out.append("")
    # The console repeats these rows without their stages; the step's log has them whole.
    rows["Q35_PREFILL"] = [r for r in rows["Q35_PREFILL"] if "stages" in r or "error" in r]
    if rows["Q35_PREFILL"]:
        out += ["## Prefill (engine steps, one output token a prompt)", ""]
        out += [
            "| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows["Q35_PREFILL"]:
            head = f"| {r['label']} | {r['batch']} | {r['input_len']} | {r['max_num_batched_tokens']} | {prefill_variant(r)} |"
            if "error" in r:
                out.append(f"{head} error: {r['error'][:80]} | | | |")
                continue
            out.append(f"{head} {fmt(r['prefill_s'], 3)} | {fmt(r['tokens_per_s'], 0)} | {r['steps']} | {r['kv_blocks']} |")
        out += ["", "The same rows' timed pass (every stage between synchronizes), exclusive ms:", ""]
        out += [
            "| label | prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass | of the GEMMs: dequantizing | of the attention: its kernel |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows["Q35_PREFILL"]:
            if "error" not in r:
                out.append(
                    f"| {r['label']} | {r['batch']} | {r['input_len']} | {r['max_num_batched_tokens']} | {prefill_variant(r)} | "
                    + " | ".join(prefill_stages(r)) + " |"
                )
        out.append("")
    if rows["Q35_OFFLINE"]:
        out += ["## Offline decode (engine steps)", ""]
        out += ["| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |", "|---|---|---|---|---|---|---|---|"]
        for r in rows["Q35_OFFLINE"]:
            if "error" in r:
                out.append(f"| {r['label']} | {r['model']} | {r['batch']} | {r['input_len']}/{r['output_len']} | error: {r['error'][:80]} | | | |")
                continue
            method = r["method"]
            if r.get("graph_replay_ms") is not None:
                method += f"; the graph alone {fmt(r['graph_replay_ms'])} ms"
                if r.get("graph_replay_inputs") == "the last step's":
                    method += " (on its last step's inputs: mostly padding rows)"
            if r.get("host_ms_per_step") is not None:
                method += f"; the host's own work {fmt(r['host_ms_per_step'])} ms a step"
            out.append(
                f"| {r['label']} | {r['model']} | {r['batch']} | {r['input_len']}/{r['output_len']} | "
                f"{fmt(r['decode_ms_per_step'])} | {fmt(r.get('decode_ms_p50'))} | {fmt(r['decode_tok_per_s'], 0)} | {method} |"
            )
        out.append("")
    if rows["Q35_SERVE"]:
        out += ["## Serving", ""]
        out += [
            "| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows["Q35_SERVE"]:
            out.append(
                f"| {r['engine']} | {r['run']} | {r['ok']} | {fmt(r.get('out_tok_s'), 1)} | "
                + " | ".join(
                    fmt(r.get(key))
                    for key in ("ttft_p50_ms", "ttft_p99_ms", "itl_p50_ms", "itl_p99_ms", "tpot_p50_ms", "e2el_p50_ms")
                )
                + " |"
            )
        out.append("")
    if rows["Q35_POSITIONS"]:
        # Q7's long outputs (long_positions.py): ms a token by where in the output it falls.
        edges = sorted({key for r in rows["Q35_POSITIONS"] for key in r["ms_per_token"]},
                       key=lambda key: int(key.split("-")[0]))
        out += ["## Long outputs: ms a token by output position (long_positions.py)", ""]
        out += ["| result | requests | output tokens | tokens a chunk | positions | " + " | ".join(edges) + " |",
                "|---|---|---|---|---|" + "---|" * len(edges)]
        for r in rows["Q35_POSITIONS"]:
            out.append(
                f"| {r['label']} | {r['requests']} | {r['output_tokens']} | {fmt(r['tokens_per_chunk'])} | "
                f"{r['positions']} | " + " | ".join(fmt(r["ms_per_token"].get(key), 3) for key in edges) + " |"
            )
        out.append("")
    if rows["Q35_LONGCTX"]:
        out += ["## Positions past 8,192 (nano_q35.py longctx)", ""]
        out += ["| checkpoint | length | chunks | ppl | ppl by position | decode vs prompt batches: top-1 | "
                "max abs logit diff | KL | greedy, graphs vs eager: same tokens |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in rows["Q35_LONGCTX"]:
            buckets = ", ".join(f"{b['from']}-{b['to']}: {b['ppl']:.3f}" for b in r.get("ppl_by_position", []))
            out.append(
                f"| {r['model']} | {r['length']} | {r['chunks']} | {fmt(r['ppl'], 3)} | {buckets} | "
                f"{fmt(r.get('decode_vs_prefill_top1'), 4)} | {fmt(r.get('decode_vs_prefill_max_abs_logit_diff'), 3)} | "
                f"{fmt(r.get('decode_vs_prefill_kl'), 6)} | "
                f"{r.get('greedy_graphs_same_as_eager', '-')} / {r.get('greedy_tokens', '-')} |"
            )
        out.append("")
    traces = sorted((run / "serve").glob("*_trace.jsonl")) if (run / "serve").is_dir() else []
    for path in traces:
        core = step_trace.read(path)
        frontend = step_trace.read(path.with_name(path.name + ".frontend"))
        parts = step_trace.sessions(core, 2.0)
        out += [f"## nano's step trace: {path.name.removesuffix('_trace.jsonl')} ({len(parts)} sessions, one per workload)", ""]
        for index, session in enumerate(parts):
            lo, hi = session[0]["t"], session[-1]["t"]
            result = step_trace.analyze(session, [e for e in frontend if lo - 60 <= e["t"] <= hi + 60])
            out += [f"### Session {index}", "", *step_trace.report(result), ""]
    for path in sorted((run / "nsys").glob("*_steps.md")) if (run / "nsys").is_dir() else []:
        out += path.read_text().replace("## GPU idle", "## nsys: GPU idle", 1).splitlines() + [""]
    if (run / "ncu" / "gdn_verify.md").is_file():  # run_qwen35.sh's Q35_NCU_TARGET=verify (verify_ncu.py)
        out += (run / "ncu" / "gdn_verify.md").read_text().splitlines() + [""]
    out += speculation_rows(run, rows["Q35_SERVE"])
    caches = prefix_cache_rows(run)
    if caches:
        out += [
            "## nano's prefix cache over each workload (/stats before and after)", "",
            "| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |",
            "|---|---|---|---|---|---|---|---|", *caches, "",
        ]
    vllm_caches = vllm_prefix_rows(run)
    if vllm_caches:
        out += [
            "## vLLM's prefix cache over each workload (/metrics before and after)", "",
            "| server and workload | prompt tokens | from the cache | share |", "|---|---|---|---|", *vllm_caches, "",
        ]
    if rows["Q35_QUALITY"]:
        out += ["## Quality (wikitext-2, teacher forced)", "", "| label | checkpoint | perplexity | top-1 agreement |", "|---|---|---|---|"]
        for r in rows["Q35_QUALITY"]:
            agreement = f"{r['top1_agreement'] * 100:.2f}% vs {r['top1_agreement_vs']}" if "top1_agreement" in r else "reference"
            out.append(f"| {r['label']} | {r['model']} | {r['ppl']:.3f} | {agreement} |")
        out.append("")
    facts = sorted((run / "serve").glob("*_facts.txt")) if (run / "serve").is_dir() else []
    if facts:
        out += ["## What each server logged", ""]
        for path in facts:
            out += [f"### {path.name.removesuffix('_facts.txt')}", "", "```text", path.read_text(errors="replace").strip()[:3000], "```", ""]
    (run / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
