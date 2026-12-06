"""The delta rule's CUDA kernel (kernels/gdn_rule.py, csrc/gdn_rule.cu) as far
as a CPU sees it: which builds exist, how a launch sizes its shared memory, the
check at load, and which steps of the paged path ask for it. The kernel itself
runs on the GPU (tests/gpu) and, as source, in benchmarks/qwen35/emu."""

import logging
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_qwen35 import gdn_config, grouped_prefill, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels.gdn_prefill import GDN_PREFILL_BUILDS  # noqa: E402
from serving.nano_vllm.kernels.gdn_rule import (  # noqa: E402
    GDN_RULE_BUILDS,
    GDN_RULE_MIN_TOKENS,
    gdn_rule_columns,
    gdn_rule_smem_bytes,
    gdn_rule_supported,
    gdn_rule_tokens,
)
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM, gdn_prefill_reference  # noqa: E402

A100 = {"sm_count": 108, "smem": 163 * 1024}
HEADS_9B = {"key_head_dim": 128, "value_head_dim": 128, "value_heads": 32}


def test_the_builds_a_sweep_starts_from_exist_at_the_9b_heads():
    assert all(gdn_rule_supported(128, build) for build in GDN_RULE_BUILDS)
    assert len(set(GDN_RULE_BUILDS)) == len(GDN_RULE_BUILDS)


@pytest.mark.parametrize(
    "key_head_dim,build,supported",
    [
        (128, (32, 1, 1, 8), True),
        (64, (64, 4, 2, 1), True),  # one thread a column
        (512, (16, 1, 1, 8), True),  # 32 threads a column: a warp is one column
        (128, (8, 1, 1, 8), False),  # no kernel for 8 rows a thread
        (128, (128, 1, 1, 8), False),
        (96, (32, 1, 1, 8), False),  # the threads of a column are a power of two
        (1024, (16, 1, 1, 8), False),  # a column would not fit a warp
        (32, (64, 1, 1, 8), False),  # more rows a thread than the head has
        (128, (32, 3, 1, 8), False),  # a block's columns are a power of two
        (128, (32, 1, 0, 8), False),  # nothing would move the data
        (128, (32, 4, 5, 8), False),  # more warps than a block may have
        (128, (32, 1, 1, 0), False),
    ],
)
def test_a_build_exists_for_some_head_sizes_only(key_head_dim, build, supported):
    assert gdn_rule_supported(key_head_dim, build) is supported


def test_a_blocks_columns_and_shared_memory():
    assert gdn_rule_columns(128, 32, 1) == 8 and gdn_rule_columns(128, 16, 2) == 8
    assert gdn_rule_columns(128, 64, 4) == 64 and gdn_rule_columns(64, 64, 1) == 32
    # Two slots; a token is q and k of a key head, four floats of gates, v of the block's columns.
    assert gdn_rule_smem_bytes(128, 8, 1) == 2 * 4 * (256 + 4 + 8)
    assert gdn_rule_smem_bytes(128, 16, 16) == 2 * 4 * 16 * (256 + 4 + 16)
    assert gdn_rule_smem_bytes(64, 2, 3) == 2 * 4 * 404  # 402 floats, to a multiple of four


@pytest.mark.parametrize(
    "build,sequences,tokens",
    [
        ((32, 1, 1, 8), 1, 8),  # 512 blocks, five an SM: fifteen tokens would fit
        ((32, 1, 1, 16), 1, 15),
        ((32, 1, 1, 16), 2, 7),  # ten blocks an SM
        ((32, 1, 1, 16), 4, 4),
        ((32, 1, 1, 16), 8, 16),  # under GDN_RULE_MIN_TOKENS a block: in rounds, the build's own
        ((32, 2, 1, 16), 1, 16),  # 256 blocks, three an SM
        ((32, 4, 1, 16), 4, 14),  # 512 blocks of 32 columns
        ((64, 2, 1, 200), 1, 35),  # 128 blocks, two an SM
        ((64, 4, 1, 200), 1, 64),  # 64 blocks, one an SM: what a block may ask for
    ],
)
def test_a_launch_takes_fewer_tokens_a_slot_when_that_lets_its_blocks_run_at_once(build, sequences, tokens):
    assert gdn_rule_tokens(build, sequences=sequences, **HEADS_9B, **A100) == tokens
    assert tokens >= GDN_RULE_MIN_TOKENS or tokens == build[3]


def test_a_slot_always_holds_a_token():
    assert gdn_rule_tokens((32, 1, 1, 8), sequences=1, **HEADS_9B, sm_count=108, smem=1024) == 1


def _reference_stand_in(config, broken, launches):
    """gdn_prefill's signature, the reference's operations; a launch with a
    rule build named in ``broken`` goes wrong that way."""

    def stand_in(
        proj, conv_states, recurrent_states, token_seqs, starts, lens, slots, *rest, block_v=None, num_warps=None,
        rule=None,
    ):
        launches.append((block_v, num_warps, rule))
        out = gdn_prefill_reference(config, proj, conv_states, recurrent_states, token_seqs, starts, lens, slots, *rest)
        fault = broken.get(rule)
        if fault == "raises":
            raise RuntimeError("the device refused the launch")
        if fault == "output":
            out = out * 1.5
        if fault == "state":
            recurrent_states[slots[0], 0, 0] += 0.5
        return out

    return stand_in


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_rule_build_is_checked_against_the_reference(monkeypatch, caplog, dtype):
    config = gdn_config(2, 2, 16, 8)
    broken, launches = {}, []
    monkeypatch.setattr(qwen35, "gdn_prefill", _reference_stand_in(config, broken, launches))
    monkeypatch.setattr(qwen35, "load_cuda_extension", lambda name: object())
    monkeypatch.setattr(qwen35, "_VERIFIED_GDN_RULE", {})
    cpu = torch.device("cpu")
    build, other = (16, 1, 1, 8), (16, 2, 1, 4)
    assert qwen35.verified_gdn_rule_build(config, dtype, cpu, build) is True
    # The other launches of the step are the first Triton build's; the rule is the one asked about.
    assert launches and set(launches) == {(*GDN_PREFILL_BUILDS[0], build)}
    count = len(launches)
    assert qwen35.verified_gdn_rule_build(config, dtype, cpu, build) is True and len(launches) == count  # remembered
    for fault in ("output", "state", "raises"):
        broken.clear()
        broken[build] = fault
        monkeypatch.setattr(qwen35, "_VERIFIED_GDN_RULE", {})
        with caplog.at_level(logging.WARNING):
            assert qwen35.verified_gdn_rule_build(config, dtype, cpu, build) is False, fault
        assert qwen35.verified_gdn_rule_build(config, dtype, cpu, other) is True, fault


def test_a_rule_build_the_kernel_lacks_or_cannot_compile_is_not_used(monkeypatch, caplog):
    config = gdn_config(2, 2, 16, 8)
    launches = []
    monkeypatch.setattr(qwen35, "gdn_prefill", _reference_stand_in(config, {}, launches))
    monkeypatch.setattr(qwen35, "_VERIFIED_GDN_RULE", {})
    cpu = torch.device("cpu")
    built = []
    monkeypatch.setattr(qwen35, "load_cuda_extension", lambda name: built.append(name))  # None: no compiler
    with caplog.at_level(logging.WARNING):
        assert qwen35.verified_gdn_rule_build(config, torch.float32, cpu, (16, 1, 1, 8)) is False
        assert "could not be built" in caplog.text
        # 32 rows a thread at 16-wide key heads: nothing is compiled for it.
        assert qwen35.verified_gdn_rule_build(config, torch.float32, cpu, (32, 1, 1, 8)) is False
    assert built == ["gdn_rule"] and not launches


def _toy(tmp_path):
    write_toy_checkpoint(tmp_path / "toy")
    return NanoQwen35ForCausalLM.from_pretrained(tmp_path / "toy", device="cpu", attention_backend="torch")


def test_the_tables_tiers_are_builds_the_kernel_has_and_a_cpu_model_takes_none(tmp_path):
    fewest = [count for count, _ in qwen35.GDN_RULE_TIERS]
    assert fewest == sorted(set(fewest))
    assert all(build is None or gdn_rule_supported(128, build) for _, build in qwen35.GDN_RULE_TIERS)
    assert _toy(tmp_path).gdn_rule_tiers == ()  # the kernels are for CUDA


def test_prefill_steps_take_the_rule_build_of_their_tier(tmp_path, monkeypatch):
    """A step's prefill sequences pick the delta rule's kernel: the CUDA
    build of the last tier they reach, the Triton kernel where that tier is
    None or no tier is reached; the Triton build (the other launches') by its
    own tiers either way. The stand-in is the reference, so the logits are
    the static path's."""
    model = _toy(tmp_path)
    seen = []
    reference_group = qwen35.gdn_prefill_group

    def stand_in(
        proj, conv_states, recurrent_states, token_seqs, starts, lens, slots, keep, conv_weight, a_log, dt_bias,
        norm_weight, eps, out=None, block_v=None, num_warps=None, rule="absent", buffers=None, checked=False,
    ):
        seen.append((lens.shape[0], (block_v, num_warps), rule))
        monkeypatch.setattr(qwen35, "gdn_prefill_group", reference_group)
        out[:] = gdn_prefill_reference(
            model.config, proj, conv_states, recurrent_states, token_seqs, starts, lens, slots, keep, conv_weight,
            a_log, dt_bias, norm_weight, eps,
        )
        monkeypatch.setattr(qwen35, "gdn_prefill_group", None)
        return out

    model.gdn_prefill_build = (16, 2)
    model.gdn_prefill_tiers = ((8, (32, 1)),)
    monkeypatch.setattr(qwen35, "gdn_prefill", stand_in)
    monkeypatch.setattr(qwen35, "gdn_prefill_group", None)
    layers = len(model.config.linear_layers)
    # The batches' prefill sequences: five, then eight (beside a decode row).
    cases = (
        ((), ["absent", "absent"]),
        (((1, (32, 1, 1, 8)),), [(32, 1, 1, 8), (32, 1, 1, 8)]),
        (((1, (32, 1, 1, 8)), (6, None)), [(32, 1, 1, 8), "absent"]),
        (((6, (64, 2, 1, 16)),), ["absent", (64, 2, 1, 16)]),
        (((1, (32, 1, 1, 8)), (5, (16, 2, 1, 16)), (8, (64, 2, 1, 16))), [(16, 2, 1, 16), (64, 2, 1, 16)]),
    )
    expected = None
    for tiers, rules in cases:
        seen.clear()
        model.gdn_rule_tiers = tiers
        _, prompts, logits = grouped_prefill(model, model.config.vocab_size)
        assert seen == [(5, (16, 2), rules[0])] * layers + [(8, (32, 1), rules[1])] * layers, tiers
        if expected is None:
            expected = logits
        for slot in prompts:
            assert torch.equal(logits[slot], expected[slot])
