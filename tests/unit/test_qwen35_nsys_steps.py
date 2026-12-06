"""benchmarks/qwen35/nsys_steps.py on a small made-up nsys export."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "qwen35" / "nsys_steps.py"
spec = importlib.util.spec_from_file_location("nsys_steps", SCRIPT)
nsys_steps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nsys_steps)

US = 1000  # ns
CORE, OTHER = 7, 8


def _export(path: Path) -> None:
    """Step 1 (decode): one graph launch, kernel 120-480 us, a collect that waits.
    Step 2 (1,000 prompt rows): a fast launch (kernel 1,020-1,500 us), a launch
    that waits 590 us for the queue (kernel 1,600-2,500 us), then its collect."""
    db = sqlite3.connect(str(path))
    db.executescript(
        """
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER, globalTid INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER, globalTid INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, correlationId INTEGER, shortName INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, correlationId INTEGER, copyKind INTEGER);
        """
    )
    names = {1: "cudaGraphLaunch_v10000", 2: "cudaStreamSynchronize_v3020", 3: "cudaLaunchKernel_v7000",
             10: "decode_graph_kernel", 11: "gemm_w4g32", 12: "cublas_gemm"}
    db.executemany("INSERT INTO StringIds VALUES (?, ?)", names.items())
    nvtx = [(0, 1000, "engine_step_1"), (0, 100, "prepare"), (500, 900, "collect"),
            (1000, 3000, "engine_step_2"), (2600, 2990, "collect")]
    db.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL, ?)", [(s * US, e * US, t, CORE) for s, e, t in nvtx])
    db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 'publish', NULL, ?)", (10 * US, 2000 * US, OTHER))
    apis = [(100, 110, 1, 1), (500, 890, 2, 2), (1000, 1010, 3, 3), (1010, 1600, 3, 4), (2600, 2980, 2, 5)]
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)",
                   [(s * US, e * US, n, c, CORE) for s, e, n, c in apis])
    kernels = [(120, 480, 1, 10), (1020, 1500, 3, 11), (1600, 2500, 4, 12)]
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", [(s * US, e * US, c, n) for s, e, c, n in kernels])
    db.commit()
    db.close()


@pytest.fixture
def events(tmp_path):
    path = tmp_path / "run.sqlite"
    _export(path)
    return nsys_steps.load_sqlite(path)


TRACE = {1: {"step": 1, "chunks": [], "decode": 4}, 2: {"step": 2, "chunks": [[9, 0, 1000]], "decode": 4}}


def test_idle_gaps_go_to_the_step_the_gpu_waited_for_and_the_hosts_phase(events):
    result = nsys_steps.analyze(events, TRACE, skip=0)
    window = result["window"]
    assert (window["wall_ms"], window["busy_ms"]) == pytest.approx((3.0, 1.74))
    idle = {key: ns / 1e3 for key, (_, ns) in result["idle_by_wait"].items()}
    assert idle == pytest.approx({
        "decode only | prepare": 120,  # before the graph's kernel
        "897-2,048 | collect": 540,  # step 1 collecting, step 2 not launched yet
        "897-2,048 | in a step, no phase": 100,  # the second launch waiting for the queue
        "nothing (window end) | collect": 500,
    })
    assert sum(count for count, _ in result["gap_sizes"].values()) == 4


def test_each_kind_has_its_launch_calls_waits_and_gpu_time(events):
    kinds = nsys_steps.analyze(events, TRACE, skip=0)["kinds"]
    prompt = kinds["897-2,048"]
    assert prompt["host_launch_ms"] == pytest.approx([1.6])
    assert prompt["launch_api_ms"] == pytest.approx([0.6])
    assert prompt["longest_launch_us"] == pytest.approx([590])
    assert prompt["slow_launches"] == [1]
    assert prompt["gpu_busy_ms"] == pytest.approx([1.38])
    assert prompt["idle_while_launching_ms"] == pytest.approx([0.22])
    assert dict(prompt["waits"]) == {"collect: cudaStreamSynchronize": 380 * US}
    decode = kinds["decode only"]
    assert decode["launch_calls"] == [1] and decode["wait_ms"] == pytest.approx([0.39])
    assert "\n".join(nsys_steps.report(nsys_steps.analyze(events, TRACE, skip=0)))  # renders


def test_drafting_steps_are_kinds_of_their_own_with_their_kernel_families(events):
    trace = {1: {"step": 1, "chunks": [], "decode": 4, "draft": 15},
             2: {"step": 2, "chunks": [[9, 0, 1000]], "decode": 4, "draft": 0}}
    result = nsys_steps.analyze(events, trace, skip=0)
    kinds = result["kinds"]
    assert set(kinds) == {"spec decode only", "897-2,048"}
    assert kinds["spec decode only"]["decode_rows"] == [4]
    assert nsys_steps.group_totals(kinds["spec decode only"]["groups"]) == {"other": 360 * US}
    assert nsys_steps.group_totals(kinds["897-2,048"]["groups"]) == {"target 4-bit products": 480 * US, "cuBLAS": 900 * US}
    text = "\n".join(nsys_steps.report(result))
    assert "| spec decode only | 1 | 4 / 4 | 1.0 / 1.0 |" in text
    assert "| 897-2,048 | 1.38 | - | - | - | 0.48 (35%) | - | - | - | 0.90 (65%) |" in text


def test_kernel_families_take_the_first_pattern_that_matches():
    assert nsys_steps.group_of("_gdn_verify_chunk_kernel") == "GDN verify / commit"
    assert nsys_steps.group_of("_gdn_decode_kernel") == "GDN decode"
    assert nsys_steps.group_of("_fla_states_kernel") == "GDN prefill"
    assert nsys_steps.group_of("gemm_w4g32_kernel") == "target 4-bit products"
    assert nsys_steps.group_of("gemm_w4a16_tiled_kernel") == "drafter 4-bit products"
    assert nsys_steps.group_of("ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn") == "cuBLAS"
    assert nsys_steps.group_of("_coarse_kernel") == "two-stage head"
    assert nsys_steps.group_of("memcpy HtoD") == "copies, memsets"
    assert nsys_steps.group_of("vectorized_elementwise_kernel") == "other"


def test_the_dump_gives_the_same_result(events, tmp_path):
    dump = tmp_path / "events.json.gz"
    with gzip.open(dump, "wt") as f:
        json.dump(events, f)
    with gzip.open(dump, "rt") as f:
        again = json.load(f)
    assert nsys_steps.analyze(again, TRACE, skip=0)["window"] == nsys_steps.analyze(events, TRACE, skip=0)["window"]
