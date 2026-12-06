"""benchmarks/qwen35/verify_ncu.py on a made-up ncu raw page, and kbench_qwen35.verify_cases."""

from __future__ import annotations

import csv
import importlib.util
import io
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks" / "qwen35"


def _load(name: str):
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))  # verify_ncu imports gemm_ncu from beside it
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_ncu = _load("verify_ncu")
STATE = 16 * 32 * 128 * 128 * 4  # 16 sequences' fp32 states of one layer
PLAN = [
    {"shape": "16x4", "sequences": 16, "block": 4, "build": "whole heads, 4 warps", "call": "verify",
     "kernels": ["_gdn_verify_kernel"], "state_bytes": STATE},
    {"shape": "16x4", "sequences": 16, "block": 4, "build": "whole heads, 4 warps", "call": "commit",
     "kernels": ["_gdn_commit_kernel"], "state_bytes": 2 * STATE},
]
HEADER = ["ID", "Kernel Name", "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
          "launch__occupancy_limit_registers", "launch__occupancy_limit_warps", "launch__registers_per_thread",
          "sm__maximum_warps_per_active_cycle_pct", "sm__warps_active.avg.pct_of_peak_sustained_active",
          "smsp__sass_inst_executed_op_local_ld.sum",
          "smsp__average_warp_latency_issue_stalled_long_scoreboard_per_issue_active.ratio"]
UNITS = ["", "", "usecond", "Mbyte", "Mbyte", "block", "block", "register/thread", "%", "%", "inst", "ratio"]


def _raw(path: Path) -> None:
    out = io.StringIO()
    out.write("==PROF== Disconnected\n")
    writer = csv.writer(out, quoting=csv.QUOTE_ALL)
    writer.writerow(HEADER)
    writer.writerow(UNITS)
    writer.writerow(["0", "_gdn_verify_kernel", "100", "30", "0.5", "2", "16", "255", "12.5", "11", "1,000", "3.5"])
    writer.writerow(["1", "vectorized_elementwise_kernel", "2", "0", "0", "16", "16", "16", "100", "50", "0", "0.1"])
    writer.writerow(["2", "_gdn_commit_kernel", "50", "33.6", "33.6", "4", "16", "128", "25", "20", "0", "1.0"])
    path.write_text(out.getvalue())


def test_rows_are_named_by_the_plan_and_rated_against_their_state_bytes(tmp_path):
    raw = tmp_path / "raw.csv"
    _raw(raw)
    rows = verify_ncu.read_rows(raw, verify_ncu.VERIFY_COLUMNS)
    assert rows[0]["dram_read_bytes"] == pytest.approx(30e6) and rows[0]["local_ld"] == 1000
    labels = verify_ncu.label(rows, PLAN)
    assert [label and label["call"] for label in labels] == ["verify", None, "commit"]
    assert verify_ncu.binding_limit(rows[0]) == "registers (2)"
    text = "\n".join(verify_ncu.table(rows, labels))
    # 33.6 MB in 100 us: 336 GB/s, 22% of 1,555; DRAM counted 30.5 MB.
    assert "| 0 | 16x4 | verify | whole heads, 4 warps | _gdn_verify_kernel | 100.0 | 33.6 | 336 | 22% | 30.5 |" in text
    assert "| 2 | 16x4 | commit | whole heads, 4 warps | _gdn_commit_kernel | 50.0 | 67.1 | 1,342 | 86% | 67.2 |" in text
    assert "(not in the plan)" in text
    assert "long_scoreboard 3.50" in text


def test_verify_cases_pick_the_models_kernels():
    """The kernels the model's CUDA-graph cycles take (qwen35.gdn_verify_splits,
    Q4t's table), or a table's given."""
    pytest.importorskip("torch")  # kbench_qwen35 imports it
    kbench = _load("kbench_qwen35")
    cases = {f"{c['sequences']}:{c['block']}": c for c in kbench.verify_cases("1:16,1:2,2:16,4:6,16:6,64:10,64:2")}
    assert cases["1:16"]["chunk"] and cases["1:16"]["split"] == 32
    assert cases["1:16"]["verify_kernels"] == ["_gdn_verify_chunk_kernel", "_gdn_gated_norm_kernel"]
    assert cases["2:16"]["chunk"]
    # Past the chunk entries' min_block: split up to two sequences.
    assert not cases["1:2"]["chunk"] and not cases["1:2"]["prep"] and cases["1:2"]["split"] == 32
    assert cases["1:2"]["commit_kernels"] == ["_gdn_commit_split_kernel", "_gdn_conv_shift_kernel"]
    for shape in ("4:6", "16:6", "64:2", "64:10"):  # prep
        assert cases[shape]["prep"] and not cases[shape]["chunk"] and cases[shape]["split"] == 32
        assert cases[shape]["verify_kernels"] == [
            "_gdn_verify_prep_kernel", "_gdn_verify_walk_kernel", "_gdn_gated_norm_kernel"
        ]
        assert cases[shape]["commit_kernels"] == [
            "_gdn_commit_prep_kernel", "_gdn_commit_walk_kernel", "_gdn_conv_shift_kernel"
        ]
    whole = kbench.verify_cases("16:6", splits=())[0]  # past every entry: the whole heads
    assert (whole["split"], whole["chunk"], whole["prep"]) == (0, False, False)
    assert whole["verify_kernels"] == ["_gdn_verify_kernel"] and whole["commit_kernels"] == ["_gdn_commit_kernel"]
