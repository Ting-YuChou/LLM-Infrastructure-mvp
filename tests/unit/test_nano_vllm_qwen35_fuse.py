"""The small kernels of Qwen3.5's paged path (kernels/gated_attention.py,
kernels/dense_rows.py) on the CPU: their references against the operations
they replace, and how qwen35.py reaches them. The kernels themselves run in
benchmarks/qwen35/interp/interp_fuse.py and tests/gpu."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_qwen35 import PagedDriver as Paged, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.kernels.dense_rows as dense_module  # noqa: E402
import serving.nano_vllm.kernels.gated_attention as gated  # noqa: E402
import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.kernels import rope_cos_sin  # noqa: E402
from serving.nano_vllm.kernels.dense_rows import dense_rows  # noqa: E402
from serving.nano_vllm.kernels.gated_attention import (  # noqa: E402
    apply_partial_rope,
    qk_norm_rope,
    qk_norm_rope_reference,
    sigmoid_gate,
    sigmoid_gate_reference,
)
from serving.nano_vllm.qwen35 import NanoQwen35ForCausalLM  # noqa: E402

HEADS, KV_HEADS, HEAD_DIM, ROTARY = 4, 2, 16, 4


def _load(path, **kwargs):
    return NanoQwen35ForCausalLM.from_pretrained(path, device="cpu", attention_backend="torch", **kwargs)


def _attention_case(dtype, tokens=5, extra=0, seed=0):
    """A projection, the norms' scales, the tables, positions, slots and two empty caches."""
    generator = torch.Generator().manual_seed(seed)
    proj = (torch.randn(tokens, (2 * HEADS + 2 * KV_HEADS) * HEAD_DIM + extra, generator=generator) * 2).to(dtype)
    scales = 1 + 0.3 * torch.randn(2, HEAD_DIM, generator=generator)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, ROTARY, 2, dtype=torch.float32) / ROTARY))
    cos, sin = rope_cos_sin(inv_freq, 32, dtype)
    positions = torch.randperm(32, generator=generator)[:tokens]
    slots = torch.randperm(12, generator=generator)[:tokens]
    caches = [torch.zeros(3, 4, KV_HEADS, HEAD_DIM, dtype=dtype) for _ in range(2)]
    return proj, scales, cos, sin, positions, slots, caches


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qk_norm_rope_reference_is_the_layers_operations(dtype):
    """The queries and the cache after the write are what qwen35.py's
    attention layer computed one operation at a time: per-head norms, the
    rotation of the first rotary dimensions, an indexed write of keys and
    values. Columns of the projection past the layer's are ignored."""
    proj, scales, cos, sin, positions, slots, (keys, values) = _attention_case(dtype, extra=3)
    q_size, kv_size = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    query = proj[:, : 2 * q_size].reshape(-1, HEADS, 2 * HEAD_DIM)[..., :HEAD_DIM]
    key = proj[:, 2 * q_size : 2 * q_size + kv_size].reshape(-1, KV_HEADS, HEAD_DIM)
    value = proj[:, 2 * q_size + kv_size : 2 * q_size + 2 * kv_size].reshape(-1, KV_HEADS, HEAD_DIM)
    row_cos, row_sin = cos[positions].unsqueeze(1), sin[positions].unsqueeze(1)
    expected = apply_partial_rope(qwen35.zero_centered_rms_norm(query, scales[0], 1e-6), row_cos, row_sin)
    expected_key = apply_partial_rope(qwen35.zero_centered_rms_norm(key, scales[1], 1e-6), row_cos, row_sin)

    got = qk_norm_rope_reference(proj, scales, cos, sin, positions, slots, keys, values, HEADS, 1e-6)
    assert got.shape == (5, HEADS, HEAD_DIM) and got.dtype == dtype
    assert torch.equal(got, expected)
    assert torch.equal(keys.view(-1, KV_HEADS, HEAD_DIM)[slots], expected_key)
    assert torch.equal(values.view(-1, KV_HEADS, HEAD_DIM)[slots], value)
    untouched = torch.ones(12, dtype=torch.bool)
    untouched[slots] = False
    assert not keys.view(12, -1)[untouched].any() and not values.view(12, -1)[untouched].any()
    # The dimensions past the rotary ones are the norm's output as it is.
    assert torch.equal(got[..., ROTARY:], qwen35.zero_centered_rms_norm(query, scales[0], 1e-6)[..., ROTARY:])

    # No CUDA here: asking for the kernel gives the reference.
    again = [torch.zeros_like(keys), torch.zeros_like(values)]
    assert torch.equal(qk_norm_rope(proj, scales, cos, sin, positions, slots, *again, HEADS, 1e-6, use_triton=True), got)
    assert torch.equal(again[0], keys) and torch.equal(again[1], values)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sigmoid_gate_reference_is_the_layers_operations(dtype):
    proj, *_ = _attention_case(dtype, extra=3)
    attn = torch.randn(5, HEADS, HEAD_DIM, generator=torch.Generator().manual_seed(1)).to(dtype)
    gate = proj[:, : 2 * HEADS * HEAD_DIM].reshape(5, HEADS, 2 * HEAD_DIM).chunk(2, dim=-1)[1]
    expected = attn.reshape(5, -1) * torch.sigmoid(gate.reshape(5, -1))
    assert torch.equal(sigmoid_gate_reference(attn, proj), expected)
    assert torch.equal(sigmoid_gate(attn, proj, use_triton=True), expected)


def test_the_attention_kernels_check_their_arguments_before_launching(monkeypatch):
    monkeypatch.setattr(gated, "gated_attention_available", lambda proj, head_dim: True)
    proj, scales, cos, sin, positions, slots, (keys, values) = _attention_case(torch.float32)

    def run(**changed):
        args = dict(proj=proj, scales=scales, cos=cos, sin=sin, positions=positions, slots=slots,
                    key_cache=keys, value_cache=values)
        args.update(changed)
        return qk_norm_rope(*args.values(), HEADS, 1e-6, use_triton=True)

    with pytest.raises(ValueError, match="proj must be"):
        run(proj=proj[:, :-1])
    with pytest.raises(ValueError, match="proj must be"):
        run(proj=proj[:, ::2])
    with pytest.raises(ValueError, match="scales must be"):
        run(scales=scales.double())
    with pytest.raises(ValueError, match="scales must be"):
        run(scales=scales[:1])
    with pytest.raises(ValueError, match="even rotary"):
        run(cos=cos[:, :3], sin=sin[:, :3])
    with pytest.raises(ValueError, match="tables of proj's dtype"):
        run(cos=cos.double(), sin=sin.double())
    with pytest.raises(ValueError, match="one entry per token"):
        run(slots=slots[:-1])
    with pytest.raises(ValueError, match="int64"):
        run(positions=positions.int())
    with pytest.raises(ValueError, match="KV caches"):
        run(value_cache=values.double())
    assert run(proj=proj[:0], positions=positions[:0], slots=slots[:0]).shape == (0, HEADS, HEAD_DIM)

    attn = torch.randn(5, HEADS, HEAD_DIM)
    with pytest.raises(ValueError, match="proj must be"):
        sigmoid_gate(attn, proj[:, : 2 * HEADS * HEAD_DIM - 1], use_triton=True)
    with pytest.raises(ValueError, match="one row per row"):
        sigmoid_gate(attn[:4], proj, use_triton=True)
    with pytest.raises(ValueError, match="one row per row"):
        sigmoid_gate(attn.double(), proj, use_triton=True)
    assert sigmoid_gate(attn[:0], proj[:0], use_triton=True).shape == (0, HEADS * HEAD_DIM)


def test_dense_rows_fill_their_columns_of_a_wider_output(monkeypatch):
    torch.manual_seed(0)
    x, weight = torch.randn(3, 24), torch.randn(5, 24)
    out = torch.full((3, 9), 7.0)
    assert dense_rows(x, weight, out[:, 4:], use_triton=True) is not None
    assert torch.equal(out[:, 4:], x @ weight.T) and bool((out[:, :4] == 7).all())
    with pytest.raises(ValueError, match="do not match"):
        dense_rows(x, weight, out[:, 3:])
    with pytest.raises(ValueError, match="do not match"):
        dense_rows(x[:, :-1], weight, out[:, 4:])
    # What the kernel refuses, checked before it launches.
    monkeypatch.setattr(dense_module, "dense_rows_available", lambda x: True)
    with pytest.raises(ValueError, match="one dtype"):
        dense_rows(x, weight.double(), out[:, 4:], use_triton=True)
    with pytest.raises(ValueError, match="contiguous"):
        dense_rows(x, weight, torch.zeros(3, 10)[:, ::2], use_triton=True)


def test_the_kernels_take_few_rows_only():
    """Without CUDA nothing is taken; the row limit is the kernel's own."""
    assert not dense_module.dense_rows_available(torch.zeros(4, 8))
    assert not gated.gated_attention_available(torch.zeros(4, 8), 16)
    assert dense_module.WIDE_ROWS <= dense_module.DENSE_ROWS_MAX_ROWS


def _steps(model, vocab=40):
    """A prefill step, a mixed step and three decode steps of three sequences; all their logits."""
    prompts = [[(7 * i + 3 * s + 1) % vocab for i in range(n)] for s, n in enumerate((14, 9, 12))]
    driver = Paged(model, num_blocks=32, num_state_slots=3)
    parts = [driver.step([(2, prompts[0][:8]), (0, prompts[1][:5])])]
    parts.append(driver.step([(2, prompts[0][8:9]), (0, prompts[1][5:6]), (1, prompts[2])]))
    parts += [driver.step([(2, [prompts[0][9 + step]]), (0, [prompts[1][6 + step]])], all_logits=False) for step in range(3)]
    return torch.cat(parts), driver.cache


def test_attention_layers_reach_the_kernels_through_their_interface(tmp_path, monkeypatch):
    """With ``fuse_backend`` "triton" and the attention kernels among the
    checked ones, an attention layer is its projection, one call for the
    queries and the cache write, the attention, one call for the gate and the
    output projection: no per-head norm and no table lookup of its own. The
    logits and the KV cache are the reference path's bit for bit (no CUDA
    here: the calls compute the reference)."""
    write_toy_checkpoint(tmp_path / "toy")
    model = _load(tmp_path / "toy")
    assert model.fuse_backend == "triton" and model.fused == frozenset()
    assert _load(tmp_path / "toy", use_triton=False).fuse_backend == "torch"
    config = model.config
    expected, expected_cache = _steps(model)

    calls = []

    def recording_inputs(proj, scales, cos, sin, positions, slots, key_cache, value_cache, num_heads, eps, use_triton=False):
        calls.append(("inputs", proj.shape[0], tuple(scales.shape), cos.shape[0], use_triton))
        assert positions.shape == slots.shape == (proj.shape[0],)
        return qk_norm_rope(proj, scales, cos, sin, positions, slots, key_cache, value_cache, num_heads, eps, use_triton)

    def recording_gate(attn, proj, use_triton=False):
        calls.append(("gate", tuple(attn.shape), use_triton))
        return sigmoid_gate(attn, proj, use_triton)

    def recording_norm(x, scale, eps, use_triton=False):
        calls.append(("norm", tuple(x.shape)))
        return original_norm(x, scale, eps, use_triton)

    original_norm = qwen35.scaled_rms_norm
    monkeypatch.setattr(qwen35, "qk_norm_rope", recording_inputs)
    monkeypatch.setattr(qwen35, "sigmoid_gate", recording_gate)
    monkeypatch.setattr(qwen35, "scaled_rms_norm", recording_norm)

    model.fused = frozenset({"attention"})
    logits, cache = _steps(model)
    assert torch.equal(logits, expected)  # the same operations in the same order
    for layer in range(model.num_kv_layers):
        assert torch.equal(cache.keys[layer], expected_cache.keys[layer])
        assert torch.equal(cache.values[layer], expected_cache.values[layer])
    attention_layers = len(config.attention_layers)
    tokens = [13, 14, 2, 2, 2]  # per step
    inputs = [call for call in calls if call[0] == "inputs"]
    gates = [call for call in calls if call[0] == "gate"]
    assert [call[1] for call in inputs] == [n for n in tokens for _ in range(attention_layers)]
    assert all(call[2] == (2, config.head_dim) and call[3] == model.rope_cos.shape[0] and call[4] for call in inputs)
    assert [call[1] for call in gates] == [
        (n, config.num_attention_heads, config.head_dim) for n in tokens for _ in range(attention_layers)
    ]
    # The only norm left outside the fused calls is the embeddings'.
    assert [call[1] for call in calls if call[0] == "norm"] == [(n, config.hidden_size) for n in tokens]

    for off in (dict(fuse_backend="torch"), dict(fused=frozenset({"dense"}))):
        calls.clear()
        model.fuse_backend, model.fused = "triton", frozenset({"attention"})
        for name, value in off.items():
            setattr(model, name, value)
        logits, _ = _steps(model)
        assert torch.equal(logits, expected)
        assert not [call for call in calls if call[0] in ("inputs", "gate")]


def test_dense_rows_of_a_packed_projection_ask_for_the_kernel(tmp_path, monkeypatch):
    """Only a 4-bit projection with BF16 rows stacked under it (a Gated
    DeltaNet layer's input projection) asks for the dense kernel, and only
    when it is among the checked ones."""
    write_toy_checkpoint(tmp_path / "packed", packed=True)
    model = _load(tmp_path / "packed")
    asked = []
    original = qwen35.w4g32_linear

    def recording(x, weight, **kwargs):
        asked.append((weight.dense is not None, kwargs))
        return original(x, weight, **kwargs)

    monkeypatch.setattr(qwen35, "w4g32_linear", recording)
    expected, _ = _steps(model, vocab=model.config.vocab_size)
    assert asked and not any(kwargs for _, kwargs in asked)
    asked.clear()
    model.fused = frozenset({"dense"})
    logits, _ = _steps(model, vocab=model.config.vocab_size)
    assert torch.equal(logits, expected)
    assert {dense for dense, _ in asked} == {True, False}
    assert all(kwargs == ({"dense_kernel": True} if dense else {}) for dense, kwargs in asked)
    asked.clear()
    model.fuse_backend = "torch"
    _steps(model, vocab=model.config.vocab_size)
    assert not any(kwargs for _, kwargs in asked)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_small_kernels_are_checked_against_their_references(tmp_path, monkeypatch, dtype):
    """verified_fusions names the kernels that reproduce their references:
    a kernel that returns something else, or raises, is left out; so is one
    the model has no use for."""
    write_toy_checkpoint(tmp_path / "toy")
    config = _load(tmp_path / "toy").config
    device = torch.device("cpu")
    dense = ((8, 32),)
    monkeypatch.setattr(qwen35, "_VERIFIED_FUSIONS", {})
    assert qwen35.verified_fusions(config, dtype, device, dense) == {"attention", "dense"}
    assert qwen35.verified_fusions(config, dtype, device) == {"attention"}

    def wrong_gate(attn, proj, use_triton=False):
        return sigmoid_gate_reference(attn, proj).flip(0)

    def wrong_keys(proj, scales, cos, sin, positions, slots, key_cache, value_cache, num_heads, eps, use_triton=False):
        return qk_norm_rope_reference(proj, scales, cos, sin, positions, slots.flip(0), key_cache, value_cache, num_heads, eps)

    def raising(*args, **kwargs):
        raise RuntimeError("no build")

    def wrong_dense(x, weight, out, use_triton=False):
        return out.copy_(x @ weight.T + 1)

    for name, stand_in, left in (
        ("sigmoid_gate", wrong_gate, {"dense"}),
        ("qk_norm_rope", wrong_keys, {"dense"}),
        ("qk_norm_rope", raising, {"dense"}),
        ("dense_rows", wrong_dense, {"attention"}),
        ("dense_rows", raising, {"attention"}),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(qwen35, "_VERIFIED_FUSIONS", {})
            patch.setattr(qwen35, name, stand_in)
            assert qwen35.verified_fusions(config, dtype, device, dense) == left, (name, stand_in.__name__)

    # One check per process and combination.
    monkeypatch.setattr(qwen35, "_VERIFIED_FUSIONS", {})
    first = qwen35.verified_fusions(config, dtype, device, dense)
    monkeypatch.setattr(qwen35, "qk_norm_rope", raising)
    assert qwen35.verified_fusions(config, dtype, device, dense) is first


def test_a_step_of_decode_rows_skips_the_lookups_it_does_not_need(tmp_path, monkeypatch):
    """The logits of a decode-only step are every row's: the same values with
    or without the row lookup (all_logits) a prefill step needs."""
    write_toy_checkpoint(tmp_path / "toy")
    model = _load(tmp_path / "toy")
    driver = Paged(model, num_blocks=32, num_state_slots=2)
    driver.step([(0, [1, 2, 3]), (1, [4, 5])])
    other = Paged(model, num_blocks=32, num_state_slots=2)
    other.step([(0, [1, 2, 3]), (1, [4, 5])])
    assert torch.equal(driver.step([(0, [6]), (1, [7])], all_logits=True), other.step([(0, [6]), (1, [7])], all_logits=False))


# --- the prefill attention kernel's launch settings -------------------------------


def test_the_prefill_attention_check_runs_the_kernels_interface(tmp_path):
    """Three sequences, two of them after cached tokens, against the reference
    (no CUDA here: the call computes the reference, so the check passes)."""
    write_toy_checkpoint(tmp_path / "toy")
    config = _load(tmp_path / "toy").config
    for dtype in (torch.float32, torch.bfloat16):
        assert qwen35.attention_prefill_matches(config, dtype, torch.device("cpu")) is True
        launch = {"block_m": 64, "block_n": 32, "num_warps": 8, "num_stages": 2}
        assert qwen35.attention_prefill_matches(config, dtype, torch.device("cpu"), launch) is True


def test_a_models_prefill_attention_settings_are_its_tables_entry_once_checked(tmp_path, monkeypatch):
    write_toy_checkpoint(tmp_path / "toy")
    config = _load(tmp_path / "toy").config
    launch = {"block_m": 64, "block_n": 32, "num_warps": 8, "num_stages": 2}
    cuda, bf16 = torch.device("cuda", 0), torch.bfloat16
    checked = []

    def check(config, dtype, device, settings):
        checked.append(settings)
        return True

    monkeypatch.setattr(qwen35, "attention_prefill_matches", check)
    monkeypatch.setattr(qwen35, "_VERIFIED_ATTENTION_PREFILL", {})
    # Without an entry for the layout: the kernel's own settings, nothing to check.
    monkeypatch.setattr(qwen35, "ATTENTION_PREFILL_CONFIGS", {("a100", config.head_dim * 2): launch})
    assert qwen35.verified_attention_prefill_config(config, bf16, cuda, profile="a100") is None
    monkeypatch.setattr(qwen35, "ATTENTION_PREFILL_CONFIGS", {("a100", config.head_dim): launch})
    assert qwen35.verified_attention_prefill_config(config, bf16, cuda, profile="sm120") is None
    assert qwen35.verified_attention_prefill_config(config, torch.float32, cuda, profile="a100") is None
    assert qwen35.verified_attention_prefill_config(config, bf16, torch.device("cpu"), profile="a100") is None
    assert not checked
    # With one: checked once, then remembered; a copy, so the table stays as it is.
    first = qwen35.verified_attention_prefill_config(config, bf16, cuda, profile="a100")
    assert first == launch and first is not launch
    assert qwen35.verified_attention_prefill_config(config, bf16, cuda, profile="a100") is first
    assert checked == [launch]


@pytest.mark.parametrize("outcome", ["differs", "raises"])
def test_prefill_attention_settings_that_fail_their_check_are_not_used(tmp_path, monkeypatch, outcome, caplog):
    write_toy_checkpoint(tmp_path / "toy")
    config = _load(tmp_path / "toy").config
    launch = {"block_m": 64, "block_n": 32, "num_warps": 8, "num_stages": 2}

    def check(config, dtype, device, settings):
        if outcome == "raises":
            raise RuntimeError("out of resource: shared memory")
        return False

    monkeypatch.setattr(qwen35, "attention_prefill_matches", check)
    monkeypatch.setattr(qwen35, "_VERIFIED_ATTENTION_PREFILL", {})
    monkeypatch.setattr(qwen35, "ATTENTION_PREFILL_CONFIGS", {("a100", config.head_dim): launch})
    with caplog.at_level("WARNING"):
        assert qwen35.verified_attention_prefill_config(config, torch.bfloat16, torch.device("cuda", 0), profile="a100") is None
    assert "prefill attention kernel" in caplog.text


def test_prefill_rows_take_the_models_attention_settings(tmp_path, monkeypatch):
    """A step with prefill rows hands the model's settings to the prefill
    kernel (on its own and after a step's decode rows); a step of decode rows
    never asks for them. "auto" is resolved on first use: off CUDA, the
    kernel's own."""
    write_toy_checkpoint(tmp_path / "toy")
    model = _load(tmp_path / "toy")
    assert model.attention_prefill_config == "auto"
    expected, _ = _steps(model)
    seen = []
    original = qwen35.paged_prefill_attention

    def recording(*args, config=None, **kwargs):
        seen.append(config)
        return original(*args, config=config, **kwargs)

    monkeypatch.setattr(qwen35, "paged_prefill_attention", recording)
    logits, _ = _steps(model)  # the reference attention: no settings to resolve
    assert torch.equal(logits, expected)
    assert seen and set(map(str, seen)) == {"None"} and model.attention_prefill_config == "auto"

    seen.clear()
    model.attention_backend = "triton"
    logits, _ = _steps(model)
    assert torch.equal(logits, expected)
    assert model.attention_prefill_config is None and set(map(str, seen)) == {"None"}

    seen.clear()
    launch = {"block_m": 64, "block_n": 32, "num_warps": 8, "num_stages": 2}
    model.attention_prefill_config = launch
    logits, _ = _steps(model)
    assert torch.equal(logits, expected)
    # Two steps with prefill rows (the second after decode rows), per attention layer.
    assert len(seen) == 2 * model.num_kv_layers and all(config is launch for config in seen)
