#!/usr/bin/env python3
"""Where the GPU waits in a served workload, from an nsys capture of nano's engine steps.

    python nsys_steps.py run.sqlite --trace <label>_trace.jsonl [--dump events.json.gz] > steps.md
    python nsys_steps.py --events events.json.gz --trace <label>_trace.jsonl > steps.md

The capture is a window of steps (NANO_PROFILE_WINDOW, core.py) with NANO_NVTX=1: each step is
an NVTX range engine_step_<n> on the core's thread, with ranges inside it for its host phases
(schedule, prepare, forward, pieces, replay, collect, postprocess...). With async scheduling a
step launches its own work and then collects the previous step's tokens. Every kernel, copy and
memset on the GPU belongs to the CUDA call that issued it (its correlation id), so to the step
in whose range that call was made; the step trace (NANO_STEP_TRACE, the same step numbers) says
what each step held: decode rows only, or prompt rows (how many, in the step_trace.py buckets),
and whether it drafted (a speculative cycle: its kind starts with "spec ").

The report:
- the GPU's time in the window: busy (any kernel, copy or memset running) and idle, the idle
  time in gaps by size;
- each idle gap of 10 us or more given to the step whose work the GPU ran next (it was waiting
  for that step's launch) and to the host phase the core's thread was in at the middle of the gap;
- per kind of step: its decode rows, the host's time to launch it, the time inside CUDA launch
  calls (a call that waits for room in the launch queue takes long; one that does not takes some
  us), the time in calls that make the host wait (synchronize, blocking copies,
  cudaMalloc/cudaFree), its GPU time, and the GPU's idle time while it was being launched;
- per kind of step, its GPU time by kernel family (GROUPS);
- the CUDA calls on the core's thread with the most time, and each kind's kernels with the most.

--dump writes the events this needs (a few tens of MB gzipped) so they can be analyzed again
without the SQLite export; the first --skip steps of the window are left out (the profiler
starting up).
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

KINDS = ((0, "decode only"), (256, "prompt rows 1-256"), (896, "257-896"), (2048, "897-2,048"), (1 << 30, "past 2,048"))
# A speculative step (its launch drafted: a cycle, with prompt rows or not) is its kind with this before it.
SPEC = "spec "
# Kernel families for the per-kind table, the first pattern that matches a kernel's name wins. cuBLAS runs
# the bf16 drafter past speculative_quant_max_rows, the target head past 16 rows and prefill-sized 4-bit
# products after their dequantize; _gemv_kernel is the bf16 GEMV of the head and of a bf16 drafter.
GROUPS = (
    ("GDN verify / commit", re.compile(r"_gdn_(verify|commit|gated_norm|conv_shift)")),
    ("GDN decode", re.compile(r"_gdn_decode")),
    ("GDN prefill", re.compile(r"gdn_rule|_gdn_prefill|_gdn_chunk|_fla_")),
    ("target 4-bit products", re.compile(r"w4g32|dequantize_w4|_dense_gemm")),
    ("drafter 4-bit products", re.compile(r"w4a16_tiled")),
    ("two-stage head", re.compile(r"^_(coarse|select|exact|prepare|full)_kernel")),
    ("bf16 GEMV", re.compile(r"_gemv_kernel")),
    ("cuBLAS", re.compile(r"gemm|xmma|cutlass|splitKreduce")),
    ("attention", re.compile(r"_paged_|_norm_rope|_qk_norm_rope|_sigmoid_gate")),
    ("norms, SiLU", re.compile(r"rms_norm|silu")),
    ("sampler", re.compile(r"^sample_")),
    ("copies, memsets", re.compile(r"^memcpy|^memset")),
)
LAUNCHES =("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch")
# Calls that can make the host wait for the GPU or for the driver.
WAITS = re.compile(r"Synchronize|^cudaMemcpy$|^cudaMemcpy2D$|^cudaMemset$|^cudaMalloc$|^cudaFree$|^cudaHostAlloc|"
                   r"^cudaMallocHost|^cudaFreeHost|^cuMemAlloc|^cuMemFree|^cuMemcpyDtoH$|^cuMemcpyHtoD$|^cuStreamSynchronize")
COPY_KINDS = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
GAP_SIZES = ((20e3, "< 20 us"), (100e3, "20-100 us"), (1e6, "0.1-1 ms"), (10e6, "1-10 ms"), (float("inf"), ">= 10 ms"))
STEP = re.compile(r"engine_step_(\d+)$")
SMALL_GAP = 10_000  # ns: a gap shorter than this is the GPU going from one kernel to the next


# --- events -------------------------------------------------------------------------------------
def _has(db: sqlite3.Connection, table: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def load_sqlite(path: Path) -> dict:
    """nvtx [start, end, text, tid], apis [start, end, name, correlation, tid], gpu [start, end, correlation, name]."""
    db = sqlite3.connect(str(path))
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    nvtx = []
    if _has(db, "NVTX_EVENTS"):
        cols = {row[1] for row in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
        text_id = "textId" if "textId" in cols else "NULL"
        for start, end, text, tid, gtid in db.execute(
            f"SELECT start, end, text, {text_id}, globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"
        ):
            nvtx.append([start, end, text if text is not None else strings.get(tid, ""), gtid])
    apis = []
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if _has(db, table):
            for start, end, name, corr, gtid in db.execute(
                f"SELECT start, end, nameId, correlationId, globalTid FROM {table}"
            ):
                apis.append([start, end, re.sub(r"_v\d+$", "", strings.get(name, "?")), corr, gtid])
    gpu = []
    if _has(db, "CUPTI_ACTIVITY_KIND_KERNEL"):
        for start, end, corr, name in db.execute(
            "SELECT start, end, correlationId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            gpu.append([start, end, corr, strings.get(name, "?")])
    if _has(db, "CUPTI_ACTIVITY_KIND_MEMCPY"):
        for start, end, corr, kind in db.execute("SELECT start, end, correlationId, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
            gpu.append([start, end, corr, f"memcpy {COPY_KINDS.get(kind, kind)}"])
    if _has(db, "CUPTI_ACTIVITY_KIND_MEMSET"):
        for start, end, corr in db.execute("SELECT start, end, correlationId FROM CUPTI_ACTIVITY_KIND_MEMSET"):
            gpu.append([start, end, corr, "memset"])
    db.close()
    return {"nvtx": nvtx, "apis": apis, "gpu": gpu}


def load_trace(path: Path | None) -> dict[int, dict]:
    """The step trace's launch events by step."""
    if path is None or not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            event = json.loads(line)
            if event.get("ev") == "launch":
                out[event["step"]] = event
    return out


def kind_of(launch: dict | None) -> str:
    if launch is None:
        return "no launch"
    tokens = sum(chunk[2] for chunk in launch["chunks"])
    name = next(name for limit, name in KINDS if tokens <= limit)
    return SPEC + name if launch.get("draft") else name


def group_of(kernel: str) -> str:
    return next((name for name, pattern in GROUPS if pattern.search(kernel)), "other")


# --- analysis -----------------------------------------------------------------------------------
def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(s, e) for s, e in out]


def overlap(busy: list[tuple[int, int]], starts: list[int], lo: int, hi: int) -> int:
    """Busy time inside [lo, hi) (busy merged and sorted, starts its start times)."""
    total = 0
    i = max(0, bisect.bisect_right(starts, lo) - 1)
    while i < len(busy) and busy[i][0] < hi:
        total += max(0, min(busy[i][1], hi) - max(busy[i][0], lo))
        i += 1
    return total


def analyze(events: dict, trace: dict[int, dict], skip: int = 20) -> dict:
    nvtx = events["nvtx"]
    steps = []
    for start, end, text, tid in nvtx:
        match = STEP.match(text or "")
        if match:
            steps.append((int(match.group(1)), start, end, tid))
    if not steps:
        raise SystemExit("no engine_step_<n> NVTX ranges: was the server run with NANO_NVTX=1?")
    steps.sort(key=lambda s: s[1])
    core_tid = steps[0][3]
    steps = [s for s in steps if s[3] == core_tid][skip:]
    if not steps:
        raise SystemExit("no steps left after --skip")
    lo, hi = steps[0][1], steps[-1][2]
    step_starts = [s[1] for s in steps]

    def step_at(t: int) -> int | None:
        i = bisect.bisect_right(step_starts, t) - 1
        return i if i >= 0 and t < steps[i][2] else None

    # The core thread's host phases inside steps (innermost range at a time: the shortest covering it).
    phases = sorted((s, e, text) for s, e, text, tid in nvtx if tid == core_tid and not STEP.match(text or "") and e > lo and s < hi)
    phase_starts = [p[0] for p in phases]
    longest_phase = max((e - s for s, e, _ in phases), default=0)

    def phase_at(t: int) -> str:
        i = bisect.bisect_right(phase_starts, t)
        best = None
        for s, e, text in reversed(phases[bisect.bisect_left(phase_starts, t - longest_phase):i]):
            if s <= t < e and (best is None or e - s < best[1] - best[0]):
                best = (s, e, text)
        if best is not None:
            return best[2]
        return "in a step, no phase" if step_at(t) is not None else "between steps"

    # Each step: its CUDA calls, the launch part (before its collect), its GPU work.
    per = [{"step": n, "kind": kind_of(trace.get(n)), "decode": (trace.get(n) or {}).get("decode"),
            "start": s, "end": e, "collect_at": e,
            "launch_calls": 0, "launch_ns": 0, "longest_launch_ns": 0, "slow_launches": 0,
            "wait_ns": defaultdict(int), "gpu": [], "phases": defaultdict(int)} for n, s, e, _ in steps]
    for s, e, text in phases:
        index = step_at(s)
        if index is not None:
            per[index]["phases"][text] += e - s
            if text == "collect":
                per[index]["collect_at"] = min(per[index]["collect_at"], s)
    owner: dict[int, int] = {}
    api_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for s, e, name, corr, tid in events["apis"]:
        if tid != core_tid or not lo <= s < hi:
            continue
        index = step_at(s)
        totals = api_totals[name]
        totals[0] += 1
        totals[1] += e - s
        totals[2] = max(totals[2], e - s)
        if index is None:
            continue
        owner[corr] = index
        entry = per[index]
        in_launch = s < entry["collect_at"]
        if name in LAUNCHES and in_launch:
            entry["launch_calls"] += 1
            entry["launch_ns"] += e - s
            entry["longest_launch_ns"] = max(entry["longest_launch_ns"], e - s)
            entry["slow_launches"] += (e - s) > 20_000
        elif WAITS.search(name):
            entry["wait_ns"][("launch: " if in_launch else "collect: ") + name] += e - s
    gpu = sorted((s, e, corr, name) for s, e, corr, name in events["gpu"] if e > lo and s < hi)
    for s, e, corr, name in gpu:
        index = owner.get(corr)
        if index is not None:
            per[index]["gpu"].append((s, e, name))

    busy = merge([(max(s, lo), min(e, hi)) for s, e, _, _ in gpu])
    busy_starts = [b[0] for b in busy]
    busy_ns = sum(e - s for s, e in busy)
    # Idle gaps: before each busy interval (and after the last one, to hi).
    gaps = []
    previous = lo
    for s, e in busy:
        if s > previous:
            gaps.append((previous, s))
        previous = max(previous, e)
    if hi > previous:
        gaps.append((previous, hi))
    first_gpu = {}
    for s, e, corr, _ in gpu:
        index = owner.get(corr)
        if index is not None and corr not in first_gpu:
            first_gpu[corr] = s
    next_work = sorted((s, owner[corr]) for corr, s in first_gpu.items())
    next_starts = [t for t, _ in next_work]
    gap_rows = []
    for s, e in gaps:
        if e - s < SMALL_GAP:
            gap_rows.append({"ns": e - s, "waited_for": "-", "phase": "gaps < 10 us (kernel to kernel)"})
            continue
        i = bisect.bisect_left(next_starts, e)
        waited_for = per[next_work[i][1]]["kind"] if i < len(next_work) else "nothing (window end)"
        gap_rows.append({"ns": e - s, "waited_for": waited_for, "phase": phase_at((s + e) // 2)})

    sizes = {name: [0, 0] for _, name in GAP_SIZES}
    for gap in gap_rows:
        name = next(n for limit, n in GAP_SIZES if gap["ns"] < limit)
        sizes[name][0] += 1
        sizes[name][1] += gap["ns"]
    by_wait: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for gap in gap_rows:
        cell = by_wait[(gap["waited_for"], gap["phase"])]
        cell[0] += 1
        cell[1] += gap["ns"]

    kinds: dict[str, dict] = {}
    for entry in per:
        k = kinds.setdefault(entry["kind"], defaultdict(list))
        launch_end = entry["collect_at"]
        k["host_launch_ms"].append((launch_end - entry["start"]) / 1e6)
        k["step_ms"].append((entry["end"] - entry["start"]) / 1e6)
        k["launch_calls"].append(entry["launch_calls"])
        k["launch_api_ms"].append(entry["launch_ns"] / 1e6)
        k["longest_launch_us"].append(entry["longest_launch_ns"] / 1e3)
        k["slow_launches"].append(entry["slow_launches"])
        k["wait_ms"].append(sum(entry["wait_ns"].values()) / 1e6)
        own = merge([(s, e) for s, e, _ in entry["gpu"]])
        k["gpu_busy_ms"].append(sum(e - s for s, e in own) / 1e6)
        k["idle_while_launching_ms"].append(
            ((launch_end - entry["start"]) - overlap(busy, busy_starts, entry["start"], launch_end)) / 1e6)
        if entry["decode"] is not None:
            k["decode_rows"].append(entry["decode"])
        for name, ns in entry["wait_ns"].items():
            k["waits"].append((name, ns))
        for s, e, name in entry["gpu"]:
            k["kernels"].append((name, e - s))
            k["groups"].append((group_of(name), e - s))
        for name, ns in entry["phases"].items():
            k["phases"].append((name, ns))
    return {
        "window": {"steps": len(steps), "first_step": steps[0][0], "last_step": steps[-1][0],
                   "wall_ms": (hi - lo) / 1e6, "busy_ms": busy_ns / 1e6, "idle_ms": (hi - lo - busy_ns) / 1e6},
        "gap_sizes": sizes,
        "idle_by_wait": {f"{w} | {p}": v for (w, p), v in by_wait.items()},
        "kinds": kinds,
        "apis": dict(api_totals),
    }


# --- report -------------------------------------------------------------------------------------
def group_totals(pairs: list[tuple[str, int]]) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for name, ns in pairs:
        totals[name] += ns
    return dict(totals)


def _top(pairs: list[tuple[str, int]], count: int) -> list[tuple[str, int, int]]:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for name, ns in pairs:
        totals[name][0] += 1
        totals[name][1] += ns
    return sorted(((n, c, t) for n, (c, t) in totals.items()), key=lambda r: -r[2])[:count]


def report(result: dict) -> list[str]:
    w = result["window"]
    out = [f"Window: steps {w['first_step']}-{w['last_step']} ({w['steps']}), {w['wall_ms']:.1f} ms; GPU busy "
           f"{w['busy_ms']:.1f} ms ({100 * w['busy_ms'] / w['wall_ms']:.1f}%), idle {w['idle_ms']:.1f} ms.", "",
           "| idle gap | gaps | ms |", "|---|---|---|"]
    for _, name in GAP_SIZES:
        count, ns = result["gap_sizes"][name]
        out.append(f"| {name} | {count} | {ns / 1e6:.1f} |")
    out += ["", "Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us "
            "and more; the shorter ones in one row):", "", "| waited for | host phase | gaps | ms |", "|---|---|---|---|"]
    for key, (count, ns) in sorted(result["idle_by_wait"].items(), key=lambda kv: -kv[1][1])[:20]:
        waited, phase = key.split(" | ", 1)
        out.append(f"| {waited} | {phase} | {count} | {ns / 1e6:.1f} |")
    out += ["", "Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step; "
            f"\"{SPEC}\": the step drafted, a speculative cycle; own GPU: the work its calls issued, so a graph "
            "that chains several cycles counts in the step that launched it):", "",
            "| step | count | decode rows | step ms | host launch ms | in launch calls ms | calls | longest call us | "
            "calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = [prefix + name for _, name in KINDS for prefix in ("", SPEC)] + ["no launch"]
    for name in order:
        k = result["kinds"].get(name)
        if not k:
            continue

        def cell(key: str, fmt: str = ".1f") -> str:
            values = k.get(key) or []
            return f"{pct(values, 0.5):{fmt}} / {pct(values, 0.9):{fmt}}" if values else "-"

        out.append(
            f"| {name} | {len(k['step_ms'])} | {cell('decode_rows', '.0f')} | {cell('step_ms')} | {cell('host_launch_ms')} | "
            f"{cell('launch_api_ms')} | {cell('launch_calls', '.0f')} | {cell('longest_launch_us', '.0f')} | "
            f"{cell('slow_launches', '.0f')} | {cell('wait_ms', '.2f')} | {cell('gpu_busy_ms')} | "
            f"{cell('idle_while_launching_ms')} ({sum(k['idle_while_launching_ms']):.0f}) |"
        )
    out += ["", "GPU time by kernel family, ms a step of each kind (all of the kind's GPU time over its steps), "
            "and the family's share of it:", "",
            "| step | GPU ms a step | " + " | ".join(name for name, _ in GROUPS) + " | other |",
            "|---|---|" + "---|" * (len(GROUPS) + 1)]
    for name in order:
        k = result["kinds"].get(name)
        if not k or not k.get("groups"):
            continue
        steps = len(k["step_ms"])
        totals = group_totals(k["groups"])
        whole = sum(totals.values())
        cells = [f"{totals[g] / steps / 1e6:.2f} ({100 * totals[g] / whole:.0f}%)" if totals.get(g) else "-"
                 for g in [n for n, _ in GROUPS] + ["other"]]
        out.append(f"| {name} | {whole / steps / 1e6:.2f} | " + " | ".join(cells) + " |")
    for name in order:
        k = result["kinds"].get(name)
        if not k:
            continue
        steps = len(k["step_ms"])
        out += ["", f"**{name}**: per step, ms", "", "| host phase | ms | | calls that wait | ms | | kernel (top 12) | ms |",
                "|---|---|---|---|---|---|---|---|"]
        phases, waits, kernels = _top(k["phases"], 8), _top(k["waits"], 8), _top(k["kernels"], 12)
        rows = max(len(phases), len(waits), len(kernels))
        for i in range(rows):
            p = f"{phases[i][0]} | {phases[i][2] / steps / 1e6:.2f}" if i < len(phases) else " | "
            wt = f"{waits[i][0]} | {waits[i][2] / steps / 1e6:.3f}" if i < len(waits) else " | "
            kn = f"{kernels[i][0][:48]} | {kernels[i][2] / steps / 1e6:.3f}" if i < len(kernels) else " | "
            out.append(f"| {p} | | {wt} | | {kn} |")
    out += ["", "CUDA calls on the core's thread, by total time:", "", "| call | count | total ms | longest ms |",
            "|---|---|---|---|"]
    for name, (count, total, longest) in sorted(result["apis"].items(), key=lambda kv: -kv[1][1])[:15]:
        out.append(f"| {name} | {count} | {total / 1e6:.1f} | {longest / 1e6:.2f} |")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sqlite", type=Path, nargs="?")
    parser.add_argument("--events", type=Path, help="a --dump file instead of the SQLite export")
    parser.add_argument("--trace", type=Path, help="the step trace (NANO_STEP_TRACE) of the same server")
    parser.add_argument("--skip", type=int, default=20)
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.events:
        with gzip.open(args.events, "rt") as f:
            events = json.load(f)
    elif args.sqlite:
        events = load_sqlite(args.sqlite)
    else:
        parser.error("give the SQLite export or --events")
    if args.dump:
        with gzip.open(args.dump, "wt") as f:
            json.dump(events, f)
    result = analyze(events, load_trace(args.trace), args.skip)
    name = (args.sqlite or args.events).name
    print(f"## GPU idle and host launches: {name}", "")
    print("\n".join(report(result)))
    if args.out:
        slim = {key: value for key, value in result.items() if key != "kinds"}
        slim["kinds"] = {
            name: {**{key: values for key, values in k.items() if key not in ("kernels", "waits", "phases", "groups")},
                   "group_ms": {g: ns / 1e6 for g, ns in group_totals(k.get("groups", [])).items()}}
            for name, k in result["kinds"].items()
        }
        args.out.write_text(json.dumps(slim, indent=1))


if __name__ == "__main__":
    main()
