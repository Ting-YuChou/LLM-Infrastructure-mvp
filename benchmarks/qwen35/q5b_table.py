#!/usr/bin/env python3
"""Q5b's tables from one run directory: the 8-bit KV cache's quality (kernels/kv_pairs.py, codecs
fp8 and int8) against the bf16 cache on the same engine and against vLLM, and the kernels' tables again.

  python q5b_table.py results/q5b-...-colab [--out results/q5b-...-colab/q5b_tables.md]

- quality/quality.json (run_qwen35.sh quality, keys "w4a pagedw4a pagedw4a:fp8 pagedw4a:int8"): wikitext-2,
  131,008 positions of the W4A16 checkpoint, vLLM first (its row is the top-1 reference of the others), then
  nano's paged path with the KV in bf16, fp8 and int8; quality/top1/<label>.pt for the agreement between nano's
  runs.
- quality/long<length>/ (longctx, Q35_LONGCTX_KV "auto fp8 int8", no vLLM): the same through positions past
  8,192; its quality.json's top-1 is against the bf16 cache (written first).
- kbench/kv8.json: q5a_table.py's gate and tables (kernels/kv_pairs.py's launch tables are the "model").
- Against vLLM's bf16 cache (the opponent's best setting on the A100): wikitext from this run; the long
  contexts against Q7a's vLLM run on the same chunks (its nano bf16 tokens are this run's).
- tests/pytest.log: the GPU tests' last line and failures.

Gates: T1's numbers are perplexity within 0.1% of vLLM's on the same checkpoint and top-1
agreement with vLLM >= 98.58%; T2's adoption is perplexity at most 0.3% above the bf16 cache's and top-1
agreement >= 97.5% (with the bf16 cache on the same engine, so the cache alone differs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q5a_table  # noqa: E402

T1_PPL, T1_TOP1 = 0.1, 98.58
T2_PPL, T2_TOP1 = 0.3, 97.5
BASE, VLLM = "paged_w4a", "vllm_w4a"
CODEC_LABELS = {"bf16": BASE, "fp8": f"{BASE}_kvfp8", "int8": f"{BASE}_kvint8"}
LONG_LABELS = {"bf16": "nano_w4a", "fp8": "nano_w4a_kvfp8", "int8": "nano_w4a_kvint8"}
# vLLM's long-context run (Q7a) on the chunks Q5b's longctx used.
Q7A = Path(__file__).resolve().parent / "results" / "q7a-20261129-054740-colab"


def agreement_files(pa: Path, pb: Path) -> float | None:
    """The share of positions (%) where the top-1 tokens of two files agree."""
    try:
        import torch
    except ImportError:
        return None
    if not (pa.exists() and pb.exists()):
        return None
    ta, tb = torch.load(pa), torch.load(pb)
    if ta.shape != tb.shape:
        return None
    return float((ta == tb).float().mean()) * 100


def agreement(top1_dir: Path, a: str, b: str) -> float | None:
    """The share of positions (%) where two runs' top-1 tokens agree."""
    return agreement_files(top1_dir / f"{a}.pt", top1_dir / f"{b}.pt")


def same_chunks(a: Path, b: Path) -> bool | None:
    try:
        import torch
    except ImportError:
        return None
    if not (a.exists() and b.exists()):
        return None
    return bool(torch.equal(torch.load(a), torch.load(b)))


def pct(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else (a / b - 1) * 100


def fmt(value: float | None, digits: int = 3, sign: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def quality(run: Path) -> list[str]:
    path = run / "quality" / "quality.json"
    if not path.exists():
        return ["### wikitext-2 (131,008 positions)", "", "no quality/quality.json", ""]
    rows = {r["label"]: r for r in json.loads(path.read_text())}
    vllm, base = rows.get(VLLM), rows.get(BASE)
    lines = [
        "### wikitext-2 (W4A16 checkpoint)",
        "",
        "| KV | label | ppl | vs vLLM | vs bf16 KV | top-1 vs vLLM | top-1 vs bf16 KV | decode-tail ppl | tail vs bf16 KV | T1 numbers | T2 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    if vllm:
        lines.append(f"| (vLLM) | {VLLM} | {fmt(vllm['ppl'])} | reference | | reference | | | | | |")
    for codec, label in CODEC_LABELS.items():
        row = rows.get(label)
        if row is None:
            lines.append(f"| {codec} | {label} | missing |||||||||")
            continue
        vs_vllm = pct(row["ppl"], vllm["ppl"]) if vllm else None
        vs_base = pct(row["ppl"], base["ppl"]) if base and label != BASE else None
        top_vllm = row.get("top1_agreement") * 100 if row.get("top1_agreement_vs") == VLLM else None
        top_base = agreement(run / "quality" / "top1", label, BASE) if label != BASE else None
        tail_base = pct(row.get("tail_ppl"), base.get("tail_ppl")) if base and label != BASE else None
        t1 = (vs_vllm is not None and top_vllm is not None and abs(vs_vllm) <= T1_PPL and top_vllm >= T1_TOP1)
        t2 = (label != BASE and vs_base is not None and top_base is not None and vs_base <= T2_PPL
              and top_base >= T2_TOP1)
        lines.append(
            f"| {codec} | {label} | {fmt(row['ppl'])} | {fmt(vs_vllm, 2, True)}% | "
            f"{fmt(vs_base, 2, True) + '%' if vs_base is not None else '—'} | {fmt(top_vllm, 2)}% | "
            f"{fmt(top_base, 2) + '%' if top_base is not None else '—'} | {fmt(row.get('tail_ppl'))} | "
            f"{fmt(tail_base, 2, True) + '%' if tail_base is not None else '—'} | {'pass' if t1 else 'no'} | "
            f"{'pass' if t2 else ('—' if label == BASE else 'no')} |"
        )
    fp8, int8 = CODEC_LABELS["fp8"], CODEC_LABELS["int8"]
    both = agreement(run / "quality" / "top1", fp8, int8)
    lines += ["", f"fp8 vs int8 top-1: {fmt(both, 2)}%. T1 numbers: |ppl vs vLLM| <= {T1_PPL}% and top-1 vs vLLM "
              f">= {T1_TOP1}%; T2: ppl vs bf16 KV <= +{T2_PPL}% and top-1 vs bf16 KV >= {T2_TOP1}%.", ""]
    return lines


def long_context(run: Path) -> list[str]:
    lines = []
    for folder in sorted((run / "quality").glob("long*"), key=lambda p: int(p.name[4:]) if p.name[4:].isdigit() else 0):
        rows = {}
        for path in folder.glob("*_longctx.json"):
            rows[path.name[: -len("_longctx.json")]] = json.loads(path.read_text())
        table = {r["label"]: r for r in json.loads((folder / "quality.json").read_text())} \
            if (folder / "quality.json").exists() else {}
        base = rows.get("nano_w4a")
        if not rows:
            continue
        buckets = [f"{b['from']}-{b['to']}" for b in (base or next(iter(rows.values())))["ppl_by_position"]]
        lines += [
            f"### {folder.name}: positions to {folder.name[4:]} (nano's serving paths)",
            "",
            "| KV | ppl | vs bf16 KV | top-1 vs bf16 KV | " + " | ".join(f"ppl {b}" for b in buckets)
            + " | decode vs prefill top-1 | graphs = eager |",
            "|---|---|---|---|" + "---|" * len(buckets) + "---|---|",
        ]
        for codec, label in (("bf16", "nano_w4a"), ("fp8", "nano_w4a_kvfp8"), ("int8", "nano_w4a_kvint8")):
            row = rows.get(label)
            if row is None:
                lines.append(f"| {codec} | missing |")
                continue
            vs = pct(row["ppl"], base["ppl"]) if base and label != "nano_w4a" else None
            top = table.get(label, {}).get("top1_agreement")
            cells = [codec, fmt(row["ppl"]), f"{fmt(vs, 2, True)}%" if vs is not None else "—",
                     f"{top * 100:.2f}%" if top is not None and label != "nano_w4a" else "—"]
            for i, bucket in enumerate(row["ppl_by_position"]):
                mine = bucket["ppl"]
                ref = base["ppl_by_position"][i]["ppl"] if base and label != "nano_w4a" else None
                cells.append(fmt(mine, 3) + (f" ({fmt(pct(mine, ref), 2, True)}%)" if ref else ""))
            graphs = f"{row.get('greedy_graphs_same_as_eager')}/{row.get('greedy_tokens')}"
            cells += [f"{row.get('decode_vs_prefill_top1', 0) * 100:.2f}%", graphs]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return lines or ["### long context", "", "no quality/long*/", ""]


def against_vllm(run: Path, q7a: Path = Q7A) -> list[str]:
    """Each KV cache of nano against vLLM's bf16 cache: wikitext from this run, where vLLM ran first; the long
    contexts against q7a's vLLM run on the same chunks."""
    lines = ["### against vLLM's bf16 cache", "",
             "| context | KV | ppl | vs vLLM bf16 | top-1 vs vLLM bf16 |", "|---|---|---|---|---|"]
    path = run / "quality" / "quality.json"
    rows = {r["label"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    if VLLM in rows:
        vllm = rows[VLLM]["ppl"]
        lines.append(f"| wikitext 2k | vLLM bf16 | {fmt(vllm)} | — | — |")
        for codec, label in CODEC_LABELS.items():
            if label in rows:
                top = agreement(run / "quality" / "top1", label, VLLM)
                lines.append(f"| wikitext 2k | {codec} | {fmt(rows[label]['ppl'])} | "
                             f"{fmt(pct(rows[label]['ppl'], vllm), 2, True)}% | {fmt(top, 2)}% |")
    notes = []
    for length in (16384, 32768):
        mine, theirs = run / "quality" / f"long{length}", q7a / "quality" / f"long{length}"
        if not (mine / "quality.json").exists() or not (theirs / "quality.json").exists():
            continue
        vllm_row = {r["label"]: r for r in json.loads((theirs / "quality.json").read_text())}.get(VLLM)
        if vllm_row is None:
            continue
        if same_chunks(mine / "chunks.pt", theirs / "chunks.pt") is False:
            notes.append(f"long{length}: the chunks differ from {q7a.name}'s, not compared.")
            continue
        lines.append(f"| {length // 1024}k | vLLM bf16 ({q7a.name.split('-')[0]}) | {fmt(vllm_row['ppl'])} | — | — |")
        for codec, label in LONG_LABELS.items():
            path = mine / f"{label}_longctx.json"
            if not path.exists():
                continue
            ppl = json.loads(path.read_text())["ppl"]
            top = agreement_files(mine / "top1" / f"{label}.pt", theirs / "top1" / f"{VLLM}.pt")
            lines.append(f"| {length // 1024}k | {codec} | {fmt(ppl)} | {fmt(pct(ppl, vllm_row['ppl']), 2, True)}% | "
                         f"{fmt(top, 2)}% |")
    return lines + ["", *notes, f"T1's numbers: |ppl vs vLLM| <= {T1_PPL}% and top-1 vs vLLM >= {T1_TOP1}%.", ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"## Q5b tables ({args.run.name})", "", *quality(args.run), *long_context(args.run),
             *against_vllm(args.run), *q5a_table.tests(args.run)]
    kbench = args.run / "kbench" / "kv8.json"
    if kbench.exists():
        rows = json.loads(kbench.read_text())
        lines += ["## kernels again (kbench kv8; model = kv_pairs.py's tables)", "", *q5a_table.gate(rows)]
        lines += ["Tables: a variant's fastest pass over bf16's (<1 is faster); * a shape with a variant whose "
                  "passes differ by more than 5%.", ""]
        for part in ("decode", "verify", "prefill"):
            lines += q5a_table.attention_table(rows, part)
        lines += q5a_table.write_table(rows)
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
