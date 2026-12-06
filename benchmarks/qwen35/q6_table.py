#!/usr/bin/env python3
"""Q6's scoreboard from one run's serve/*.json: per cell and metric, nano's best of its servers
against the opponents' best of theirs (and nano's default server alone).

  python q6_table.py <results dir> --nano nano_q6s,nano_q6sp --default nano_q6s \
      --vs vllm_q6s,vllm_q6s_mtp1,...,sglang_q6s_nextn [--cells alpaca_c1,...]
"""
import argparse
import json
import math
from pathlib import Path

METRICS = [  # key, label, better
    ("output_throughput", "tok/s", max),
    ("median_ttft_ms", "TTFT p50", min),
    ("p99_ttft_ms", "TTFT p99", min),
    ("median_tpot_ms", "TPOT p50", min),
    ("p99_itl_ms", "ITL p99", min),
    ("mean_e2el_ms", "E2EL mean", min),
]


def load(out: Path, label: str, cell: str):
    path = out / "serve" / f"{label}_{cell}.json"
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--nano", required=True)
    p.add_argument("--default", required=True)
    p.add_argument("--vs", required=True)
    p.add_argument("--cells", default="")
    p.add_argument("--metrics", default="output_throughput,median_ttft_ms")
    a = p.parse_args()
    nano, vs = a.nano.split(","), a.vs.split(",")
    cells = a.cells.split(",") if a.cells else sorted({
        f.name[len(lab) + 1:-5] for lab in nano for f in (a.out / "serve").glob(f"{lab}_*.json")
        if not f.name.endswith((".stats.json", ".raw.json")) and "_before" not in f.name and "_after" not in f.name
    })
    keys = a.metrics.split(",")
    wins = {k: [0, 0, 0] for k in keys}  # nano best wins, nano default wins, cells
    for key, name, better in METRICS:
        if key not in keys:
            continue
        print(f"\n### {name}\n")
        print("| cell | nano best (server) | nano default | opponents' best (server) | best / opp | default / opp |")
        print("|---|---|---|---|---|---|")
        for cell in cells:
            ours = {lab: load(a.out, lab, cell) for lab in nano}
            theirs = {lab: load(a.out, lab, cell) for lab in vs}
            ours = {k: v[key] for k, v in ours.items() if v and v.get(key) is not None}
            theirs = {k: v[key] for k, v in theirs.items() if v and v.get(key) is not None}
            if not ours or not theirs:
                continue
            ob = better(ours, key=ours.get)
            tb = better(theirs, key=theirs.get)
            d = ours.get(a.default)
            ratio = ours[ob] / theirs[tb]
            dr = d / theirs[tb] if d is not None else math.nan
            win = (ratio >= 1) if better is max else (ratio <= 1)
            dwin = (dr >= 1) if better is max else (dr <= 1)
            wins[key][0] += win
            wins[key][1] += dwin
            wins[key][2] += 1
            print(f"| {cell} | {ours[ob]:,.1f} ({ob}) | {'-' if d is None else f'{d:,.1f}'} | {theirs[tb]:,.1f} ({tb}) | "
                  f"{ratio:.2f}{'' if win else ' LOSE'} | {dr:.2f}{'' if dwin else ' LOSE'} |")
    print("\n| metric | nano best wins | nano default wins | cells |\n|---|---|---|---|")
    for key, name, _ in METRICS:
        if key in wins:
            print(f"| {name} | {wins[key][0]} | {wins[key][1]} | {wins[key][2]} |")


main()
