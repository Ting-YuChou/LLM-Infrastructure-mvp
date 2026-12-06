#!/usr/bin/env python3
"""Q5a's tables from one run directory: the 8-bit KV cache's kernels (kernels/kv_pairs.py, codecs
fp8 and int8) against the bf16 ones on the A100, and the gate agreed before the run.

  python q5a_table.py results/q5a-...-colab [--out results/q5a-...-colab/q5a_tables.md]

From kbench/kv8.json (kbench_qwen35.py kv8: 8 layers as one CUDA graph, every variant timed in three passes, in
order, reversed and rotated by half). The gate compares a variant with bf16 within each pass and takes the median
of the passes' ratios (the smallest time of each variant can mix passes). The tables take each
variant's fastest pass over bf16's instead (in run q5a a stretch of 15-25% slower passes covered
most variants of some shapes but not bf16, so their ratios within a pass were off); * marks a shape with a
variant whose passes differ by more than 5%. "model" is a codec's launch from the tables in kernels/kv_pairs.py;
"best" its fastest tile. err is a
kernel's output against its reference (the same codes dequantized, fp32 math) over the reference's size, so it
holds the kernel's own error, not the codec's. From tests/pytest.log: the GPU tests' last line and failures.

Gate: decode at 64 sequences x 4,096 tokens at least 35% faster than bf16 (ratio <= 0.65) with a
codec's model launch, and verify not slower than bf16 at any shape (median ratio <= 1.02: 2% is kbench's noise
between passes), and err <= 0.02 everywhere for that codec.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

GATE_SHAPE = "64:4096"
GATE_RATIO, VERIFY_RATIO, ERR_LIMIT = 0.65, 1.02, 0.02
CODECS = ("fp8", "int8")


def pass_ratios(row: dict, name: str) -> list[float]:
    """The variant's time over bf16's in each pass both have."""
    mine, base = row.get("ms_passes", {}).get(name, []), row.get("ms_passes", {}).get("bf16", [])
    return [m / b for m, b in zip(mine, base) if b]


def median_ratio(row: dict, name: str) -> float | None:
    ratios = pass_ratios(row, name)
    return statistics.median(ratios) if ratios else None


def fastest_ratio(row: dict, name: str) -> float | None:
    """The variant's fastest pass over bf16's."""
    mine, base = row.get("ms_passes", {}).get(name, []), row.get("ms_passes", {}).get("bf16", [])
    return min(mine) / min(base) if mine and base and min(base) else None


def uneven(row: dict) -> bool:
    """A variant's passes more than 5% apart."""
    return any(min(v) and max(v) / min(v) > 1.05 for v in row.get("ms_passes", {}).values() if v)


def best_tile(row: dict, codec: str, ratio=fastest_ratio) -> tuple[str | None, float | None]:
    names = [n for n in row.get("ms_passes", {}) if n.split("/")[0] == codec and ratio(row, n) is not None]
    if not names:
        return None, None
    name = min(names, key=lambda n: ratio(row, n))
    return name.split("/", 1)[1], ratio(row, name)


def fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def bf16_ms(row: dict) -> float | None:
    passes = row.get("ms_passes", {}).get("bf16", [])
    return min(passes) if passes else None


def attention_table(rows: list[dict], part: str) -> list[str]:
    lines = [
        f"### {part}",
        "",
        "| shape | KV MB bf16 → 8-bit | bf16 ms | fp8.py | fp8 model | fp8 best (tile) | int8 model | int8 best (tile) "
        "| err fp8 / int8 (max) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if row.get("part") != part:
            continue
        if "error" in row:
            lines.append(f"| {row['shape']} | error: {row['error'][:120]} |||||||| ")
            continue
        kv = row.get("kv_mb", {})
        cells = [row["shape"] + (" \\*" if uneven(row) else ""), f"{kv.get('bf16', '—')} → {kv.get('8-bit', '—')}",
                 fmt(bf16_ms(row), 3), fmt(fastest_ratio(row, "fp8.py"))]
        errs = []
        for codec in CODECS:
            tile, ratio = best_tile(row, codec)
            cells += [fmt(fastest_ratio(row, f"{codec}/model")), f"{fmt(ratio)} ({tile})" if tile else "—"]
            codec_errs = [v for k, v in row.get("err", {}).items() if k.split("/")[0] == codec]
            errs.append(fmt(max(codec_errs), 4) if codec_errs else "—")
        failed = [k for k, v in row.get("ms_step", {}).items() if isinstance(v, str)]
        cells.append(" / ".join(errs) + (f"; failed: {', '.join(failed)}" if failed else ""))
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def write_table(rows: list[dict]) -> list[str]:
    lines = ["### write (qk_norm_rope of 8 layers)", "", "| tokens | bf16 ms | fp8 | int8 |", "|---|---|---|---|"]
    for row in rows:
        if row.get("part") != "write":
            continue
        if "error" in row:
            lines.append(f"| {row['shape']} | error: {row['error'][:120]} | | |")
            continue
        lines.append(f"| {row['shape']} | {fmt(bf16_ms(row), 4)} | {fmt(fastest_ratio(row, 'fp8'))} | "
                     f"{fmt(fastest_ratio(row, 'int8'))} |")
    return lines + [""]


def gate(rows: list[dict]) -> list[str]:
    lines = ["### gate", ""]
    decode = next((r for r in rows if r.get("part") == "decode" and r.get("shape") == GATE_SHAPE), None)
    verify = [r for r in rows if r.get("part") == "verify" and "error" not in r]
    for codec in CODECS:
        name = f"{codec}/model"
        notes, ok = [], True
        if decode is None or "error" in decode:
            notes.append(f"decode {GATE_SHAPE}: no row")
            ok = False
        else:
            ratios = pass_ratios(decode, name)
            tile, best = best_tile(decode, codec, median_ratio)
            passed = bool(ratios) and statistics.median(ratios) <= GATE_RATIO
            ok &= passed
            notes.append(f"decode {GATE_SHAPE}: model {', '.join(f'{r:.3f}' for r in ratios)} by pass "
                         f"({'≤' if passed else '>'} {GATE_RATIO}); best tile {tile} {fmt(best)}")
        slow = []
        for row in verify:
            ratio = median_ratio(row, name)
            if ratio is None or ratio > VERIFY_RATIO:
                slow.append(f"{row['shape']} {fmt(ratio)}")
        ok &= not slow
        worst = max((median_ratio(r, name) or 0.0 for r in verify), default=None)
        notes.append(f"verify: worst model ratio {fmt(worst)}" + (f"; slower: {', '.join(slow)}" if slow else ""))
        errs = [v for r in rows for k, v in r.get("err", {}).items() if k.split("/")[0] == codec]
        big = [e for e in errs if e > ERR_LIMIT]
        ok &= bool(errs) and not big
        notes.append(f"err: max {fmt(max(errs) if errs else None, 4)} over {len(errs)} checks"
                     + (f", {len(big)} above {ERR_LIMIT}" if big else ""))
        lines.append(f"- **{codec}: {'pass' if ok else 'FAIL'}** — " + "; ".join(notes))
    return lines + [""]


def tests(run: Path) -> list[str]:
    log = run / "tests" / "pytest.log"
    if not log.exists():
        return ["### GPU tests", "", "no tests/pytest.log", ""]
    text = log.read_text(errors="replace").splitlines()
    summary = [line for line in text if " passed" in line or " failed" in line or " error" in line][-1:]
    failures = [line for line in text if line.startswith(("FAILED", "ERROR", "SKIPPED"))]
    return ["### GPU tests", "", *(f"- {line}" for line in summary + failures), ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.run / "kbench" / "kv8.json").read_text())
    lines = [f"## Q5a tables ({args.run.name})", "", *gate(rows), *tests(args.run)]
    lines += ["Tables: a variant's fastest pass over bf16's (<1 is faster); * a shape with a variant whose passes "
              "differ by more than 5%. The gate: ratios within each pass, their median.", ""]
    for part in ("decode", "verify", "prefill"):
        lines += attention_table(rows, part)
    lines += write_table(rows)
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
