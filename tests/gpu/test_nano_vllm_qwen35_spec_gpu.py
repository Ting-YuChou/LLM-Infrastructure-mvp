"""GPU checks for speculative decoding on Qwen3.5 (Q4): kernels/gdn_verify.py's
verify and commit kernels at the 9B model's Gated DeltaNet sizes, and the
engine with a DFlash drafter on CUDA, its cycles captured as CUDA graphs.

Run on Colab by `benchmarks/qwen35/run_qwen35.sh` (tests step); on a machine
without CUDA every test here is skipped.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "unit"))
sys.path.insert(0, str(Path(__file__).parent))

from test_nano_vllm_qwen35_gpu import SIZES, _config, _greedy, _ids, _load  # noqa: E402
from tiny_qwen35 import gdn_config, write_toy_checkpoint  # noqa: E402

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.core import EngineCore, EngineRequest, load_model  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402

# A drafter at the toy target's sizes (hidden 256, vocab 512), the 9B
# drafter's shape otherwise: grouped heads, sliding-window layers, its
# dflash_config holding the block size.
DRAFTER = {
    "architectures": ["DFlashDraftModel"],
    "attention_bias": False,
    "dflash_config": {"block_size": 8, "mask_token_id": 5, "target_layer_ids": [0, 2]},
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": SIZES["hidden_size"],
    "intermediate_size": 512,
    "layer_types": ["sliding_attention", "full_attention"],
    "model_type": "qwen3",
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "num_target_layers": SIZES["num_hidden_layers"],
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "sliding_window": 4096,
    "use_sliding_window": True,
    "vocab_size": SIZES["vocab_size"],
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35_spec_gpu") / "toy"
    write_toy_checkpoint(path, **SIZES)
    return path


@pytest.fixture(scope="module")
def drafter(tmp_path_factory):
    from test_nano_vllm_dflash import _drafter_state, _save_checkpoint

    path = tmp_path_factory.mktemp("qwen35_spec_gpu_drafter") / "drafter"
    return str(_save_checkpoint(path, DRAFTER, _drafter_state(DRAFTER, seed=2)))


@pytest.mark.parametrize("split", [0, 16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_verify_kernels_match_the_references_at_the_9b_sizes(dtype, split):
    """The whole-head kernels (split 0) and the split ones (Q4d)."""
    config = gdn_config(16, 2, 128, 128, 4)
    warps = qwen35.verified_gdn_warps(config, dtype, torch.device("cuda"))
    assert warps is not None
    assert qwen35.gdn_verify_kernels_match(config, dtype, torch.device("cuda"), warps, split)


@pytest.mark.parametrize("warps", [4, 8])
@pytest.mark.parametrize("split", [0, 16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunk_verify_kernels_match_the_references_at_the_9b_sizes(dtype, split, warps):
    """The chunk kernels (Q4e), whole heads (0) and value-column slices."""
    config = gdn_config(16, 2, 128, 128, 4)
    assert qwen35.gdn_verify_kernels_match(config, dtype, torch.device("cuda"), warps, split, chunk=True)


@pytest.mark.parametrize("split, warps", [(16, 4), (32, 4), (32, 8), (64, 8), (0, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prep_verify_kernels_match_the_references_at_the_9b_sizes(dtype, split, warps):
    """The prep kernels (B1): each token's inputs once, then the walk in
    value-column slices (0: whole heads)."""
    config = gdn_config(16, 2, 128, 128, 4)
    assert qwen35.gdn_verify_kernels_match(config, dtype, torch.device("cuda"), warps, split, prep=True)


def _run(core, prompts, max_tokens, arrivals):
    tokens = {index: [] for index in range(len(prompts))}
    finished, step = set(), 0
    while len(finished) < len(prompts):
        for index, prompt in enumerate(prompts):
            if step == arrivals[index]:
                core.add_request(EngineRequest(index, prompt, SamplingOptions(max_tokens=max_tokens, temperature=0.0)))
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
            if output.finished:
                finished.add(output.req_id)
        step += 1
        assert step < 1000
    while core.has_work():
        core.step()
    return [tokens[index] for index in range(len(prompts))]


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("policy", ["fixed", "adaptive"])
def test_engine_with_a_drafter_generates_the_static_paths_tokens(checkpoint, drafter, async_scheduling, policy):
    """The engine with its default kernels and a DFlash drafter, warmed up
    and captured as before serving (decode graphs, cycle graphs), three
    requests, one arriving late and prefilling in chunks beside the others'
    verify rows: the static path's greedy tokens. The verify and commit
    kernels passed their check and ran."""
    config = _config(
        checkpoint, async_scheduling=async_scheduling, speculative_model=drafter, num_speculative_tokens=7,
        speculative_policy=policy, speculative_verify_lens=(1, 2, 4),
    )
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    model = core.model_runner.model
    assert model.gdn_verify_warps == model.gdn_warps == 4
    assert model.gdn_verify_splits == qwen35.GDN_VERIFY_SPLITS  # every entry passed its check
    assert model.gdn_verify_splits_eager == qwen35.GDN_VERIFY_SPLITS_EAGER
    assert core.model_runner._spec is not None and core.model_runner._spec.graphs
    calls = {"verify": 0, "commit": 0, "split": 0}
    verify, commit = qwen35.gdn_verify, qwen35.gdn_commit

    def counted(name, fn):
        def wrapped(*args, **kwargs):
            calls[name] += 1
            calls["split"] += kwargs.get("split", 0) > 0 or kwargs.get("chunk", False)
            return fn(*args, **kwargs)
        return wrapped

    reference = _load(checkpoint)
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    expected = [_greedy(reference, prompt, 32) for prompt in prompts]
    qwen35.gdn_verify, qwen35.gdn_commit = counted("verify", verify), counted("commit", commit)
    try:
        got = _run(core, prompts, 32, arrivals=[0, 0, 4])
    finally:
        qwen35.gdn_verify, qwen35.gdn_commit = verify, commit
    assert got == expected
    # The eager cycles (steps with prompt rows) called the kernels split or
    # chunk: the eager table's entries up to four sequences hold every step's.
    assert calls["split"] == calls["verify"] + calls["commit"]
    assert core.stats()["spec_num_drafts"] > 0
    assert core.block_manager.num_free_state_slots == 4


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_engine_with_the_block_launch_generates_the_static_paths_tokens(checkpoint, drafter, async_scheduling):
    """speculative_block_launch with the cycles
    captured as CUDA graphs: the drafter's block attention takes block_r 64
    over its tier (the toy target's 64-wide heads keep the verify rows on the
    kernel's tiers; the long-context tests run the 9B's), and four requests
    get the static path's greedy tokens."""
    import serving.nano_vllm.dflash as dflash

    config = _config(
        checkpoint, async_scheduling=async_scheduling, speculative_model=drafter, num_speculative_tokens=7,
        speculative_block_launch=True,
    )
    core = EngineCore(config, load_model(config))
    assert core.model.verify_launch_tuned is True
    assert core.proposer.drafter.block_launch == qwen35.DRAFTER_BLOCK_LAUNCH
    launches = []
    attention = dflash.paged_block_attention

    def spied(*args, **kwargs):
        launches.append(kwargs.get("config"))
        return attention(*args, **kwargs)

    dflash.paged_block_attention = spied
    try:
        core.capture_graphs()
        reference = _load(checkpoint)
        prompts = [_ids(40, 31), _ids(9, 32), _ids(75, 33), _ids(20, 34)]
        expected = [_greedy(reference, prompt, 32) for prompt in prompts]
        got = _run(core, prompts, 32, arrivals=[0, 0, 0, 3])
    finally:
        dflash.paged_block_attention = attention
    assert got == expected
    assert launches and all(launch is not None and launch["block_r"] == 64 for launch in launches)
    assert core.stats()["spec_num_drafts"] > 0


@pytest.mark.parametrize("memory", ["slots", "kv"])
def test_prefix_cache_hits_with_a_drafter_on_cuda(checkpoint, drafter, memory):
    """Q7e: state checkpoints with a drafter, in state slots or in KV blocks
    (then the target's and the drafter's bytes of them), cycles captured as
    CUDA graphs: the same prompts again start from checkpoints, and both
    rounds give the static path's greedy tokens."""
    config = _config(
        checkpoint, speculative_model=drafter, num_speculative_tokens=7, num_kvcache_blocks=160,
        num_state_checkpoints=4, state_checkpoint_interval=32, state_checkpoint_memory=memory,
    )
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    if memory == "kv":
        assert core.proposer.cache.kv is not None and core.block_manager.checkpoint_blocks > 0
    reference = _load(checkpoint)
    prompts = [_ids(70, 21), _ids(45, 22)]
    expected = [_greedy(reference, prompt, 24) for prompt in prompts]
    assert _run(core, prompts, 24, arrivals=[0, 0]) == expected
    hits = core.block_manager.checkpoint_hits
    assert _run(core, prompts, 24, arrivals=[0, 0]) == expected
    assert core.block_manager.checkpoint_hits >= hits + 2
    assert core.stats()["spec_num_drafts"] > 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_engine_with_chunk_verify_kernels_generates_the_static_paths_tokens(
    checkpoint, drafter, async_scheduling, monkeypatch
):
    """NANO_GDN_VERIFY_SPLITS naming the chunk kernels (Q4e): split value
    columns up to two sequences, whole heads with 8 warps past them, both
    checked at load; the eager and captured cycles take them, and the
    tokens are the static path's."""
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "2:c32,64:c128:8")
    config = _config(
        checkpoint, async_scheduling=async_scheduling, speculative_model=drafter, num_speculative_tokens=7,
        speculative_verify_lens=(1, 2, 4),
    )
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    model = core.model_runner.model
    assert model.gdn_verify_splits == (qwen35.VerifySplit(2, 32, True), qwen35.VerifySplit(64, 128, True, 8))
    chunks = []
    verify = qwen35.gdn_verify

    def counted(*args, **kwargs):
        chunks.append((kwargs["chunk"], kwargs["split"], kwargs["num_warps"]))
        return verify(*args, **kwargs)

    reference = _load(checkpoint)
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    expected = [_greedy(reference, prompt, 32) for prompt in prompts]
    qwen35.gdn_verify = counted
    try:
        got = _run(core, prompts, 32, arrivals=[0, 0, 4])
    finally:
        qwen35.gdn_verify = verify
    assert got == expected
    assert chunks and all(chunk for chunk, _, _ in chunks)
    assert {(split, warps) for _, split, warps in chunks} <= {(32, 4), (128, 8)}
    assert core.stats()["spec_num_drafts"] > 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_engine_with_prep_verify_kernels_generates_the_static_paths_tokens(
    checkpoint, drafter, async_scheduling, monkeypatch
):
    """NANO_GDN_VERIFY_SPLITS naming the prep kernels (B1): 16 columns a
    program up to two sequences, 32 with 8 warps past them, both checked at
    load; the eager and captured cycles take them for verify and commit,
    and the tokens are the static path's."""
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "2:p16,64:p32:8")
    config = _config(
        checkpoint, async_scheduling=async_scheduling, speculative_model=drafter, num_speculative_tokens=7,
        speculative_verify_lens=(1, 2, 4),
    )
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    model = core.model_runner.model
    assert model.gdn_verify_splits == (
        qwen35.VerifySplit(2, 16, prep=True), qwen35.VerifySplit(64, 32, False, 8, 0, True)
    )
    picks = []
    verify, commit = qwen35.gdn_verify, qwen35.gdn_commit

    def counted(fn):
        def wrapped(*args, **kwargs):
            picks.append((fn.__name__, kwargs["prep"], kwargs["split"], kwargs["num_warps"]))
            return fn(*args, **kwargs)
        return wrapped

    reference = _load(checkpoint)
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    expected = [_greedy(reference, prompt, 32) for prompt in prompts]
    qwen35.gdn_verify, qwen35.gdn_commit = counted(verify), counted(commit)
    try:
        got = _run(core, prompts, 32, arrivals=[0, 0, 4])
    finally:
        qwen35.gdn_verify, qwen35.gdn_commit = verify, commit
    assert got == expected
    assert {name for name, _, _, _ in picks} == {"gdn_verify", "gdn_commit"}
    assert all(prep for _, prep, _, _ in picks)
    assert {(split, warps) for _, _, split, warps in picks} <= {(16, 4), (32, 8)}
    assert core.stats()["spec_num_drafts"] > 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_engine_takes_the_graph_table_in_its_cycles_and_the_eager_one_elsewhere(
    checkpoint, drafter, async_scheduling, monkeypatch
):
    """Q4t: NANO_GDN_VERIFY_SPLITS sets the CUDA-graph cycles' table (prep,
    32 columns, here for every step) and NANO_GDN_VERIFY_SPLITS_EAGER the
    eager steps' (split, 32 columns): the capture of the cycles (with the
    eager runs that compile them) picks prep, the warm-up and the eager
    steps while serving pick split, and the tokens are the static path's."""
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_ENV, "64:p32")
    monkeypatch.setenv(qwen35.GDN_VERIFY_SPLITS_EAGER_ENV, "64:32")
    config = _config(
        checkpoint, async_scheduling=async_scheduling, speculative_model=drafter, num_speculative_tokens=7,
        speculative_verify_lens=(1, 2, 4),
    )
    core = EngineCore(config, load_model(config))
    model = core.model_runner.model
    assert model.gdn_verify_splits == (qwen35.VerifySplit(64, 32, prep=True),)
    assert model.gdn_verify_splits_eager == (qwen35.VerifySplit(64, 32),)
    reference = _load(checkpoint)
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    expected = [_greedy(reference, prompt, 32) for prompt in prompts]
    picks = []
    verify, commit = qwen35.gdn_verify, qwen35.gdn_commit

    def counted(fn):
        def wrapped(*args, **kwargs):
            picks.append((model.graph_verify, kwargs["prep"], kwargs["split"]))
            return fn(*args, **kwargs)
        return wrapped

    qwen35.gdn_verify, qwen35.gdn_commit = counted(verify), counted(commit)
    try:
        core.capture_graphs()
        captured = len(picks)
        assert core.model_runner._spec is not None and core.model_runner._spec.graphs
        got = _run(core, prompts, 32, arrivals=[0, 0, 4])
    finally:
        qwen35.gdn_verify, qwen35.gdn_commit = verify, commit
    assert got == expected
    assert model.graph_verify is False
    graph = {(prep, split) for in_graph, prep, split in picks if in_graph}
    eager = {(prep, split) for in_graph, prep, split in picks if not in_graph}
    assert graph == {(True, 32)} and eager == {(False, 32)}
    # Serving replays the captured cycles; only eager steps pick, eagerly.
    assert not any(in_graph for in_graph, _, _ in picks[captured:])
    assert core.stats()["spec_num_drafts"] > 0


# The 9B drafter's projections (q, k and v, o, gate and up, down, fc) and the head it shares.
DRAFT_SHAPES = {
    "q": (4096, 4096), "kv": (2048, 4096), "gate_up": (24576, 4096), "down": (4096, 12288), "fc": (4096, 32768),
    "head": (248320, 4096),
}


@pytest.mark.parametrize(
    "name,mode", [(name, "w4a16") for name in DRAFT_SHAPES] + [("head", "w8a16")]  # only the head has an 8-bit copy
)
def test_quantized_draft_products_at_the_9b_sizes(name, mode):
    """dflash.quantize_rows' weights through kernels.linear, as the drafter
    calls them, for the rows a quantized copy serves: the product of x and
    the weight rounded back, in bf16. The head is quantized in chunks."""
    from serving.nano_vllm.dflash import quantize_rows
    from serving.nano_vllm.kernels import dequantize_w4a16, dequantize_w8a16, linear

    n, k = DRAFT_SHAPES[name]
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = (torch.randn(n, k, generator=generator, device="cuda") * k**-0.5).to(torch.bfloat16)
    quantized = quantize_rows(weight, mode)
    del weight
    dense = (dequantize_w4a16 if mode == "w4a16" else dequantize_w8a16)(quantized, torch.bfloat16).float()
    if mode == "w4a16":
        from serving.nano_vllm.kernels.w4a16 import w4a16_workspace

        w4a16_workspace(torch.device("cuda"), n)
    for rows in (1, 4, 15, 16, 32, 60, 64):
        x = torch.randn(rows, k, generator=generator, device="cuda").to(torch.bfloat16)
        got = linear(x, quantized, backend="triton").float()
        want = x.float() @ dense.T
        error = (got - want).abs().max().item()
        assert error <= 2e-2 * want.abs().max().item() + 1e-2, (rows, error)


@pytest.mark.parametrize("head_quant", ["w8a16", "w4a16"])
def test_engine_with_a_quantized_drafter_generates_the_static_paths_tokens(checkpoint, drafter, head_quant):
    """The drafter in 4 bits up to 8 rows (dense past them) with a quantized
    head, cycles captured as CUDA graphs, async scheduling: the static
    path's greedy tokens."""
    from serving.nano_vllm.dflash import SizedWeight

    config = _config(
        checkpoint, speculative_model=drafter, num_speculative_tokens=7, speculative_verify_lens=(1, 2, 4),
        speculative_weight_quant="w4a16", speculative_quant_max_rows=8, speculative_head_quant=head_quant,
    )
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    head = core.proposer.drafter.head
    assert isinstance(head, SizedWeight) and head.max_rows == 8
    reference = _load(checkpoint)
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    expected = [_greedy(reference, prompt, 32) for prompt in prompts]
    assert _run(core, prompts, 32, arrivals=[0, 0, 4]) == expected
    assert core.stats()["spec_num_drafts"] > 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_accepted_drafts_inside_the_cycle_graphs(checkpoint, async_scheduling):
    """An oracle right about most positions (spec graph tests' _Oracle):
    cycles accept several drafts inside the captured cycle graphs, chained
    behind one another with async scheduling, and the tokens stay the static
    path's, so every commit left the states the accepted tokens' decode
    steps would."""
    from test_nano_vllm_spec_graph import _Oracle

    reference = _load(checkpoint)
    prompt = _ids(33, 11)
    expected = _greedy(reference, prompt, 40)
    config = _config(checkpoint, async_scheduling=async_scheduling, speculative_policy="fixed")
    oracle = _Oracle(prompt + expected, num_draft_tokens=3, wrong_every=5)
    oracle.expected = oracle.expected.cuda()  # indexed by the cycle's positions, on the device
    core = EngineCore(config, load_model(config), proposer=oracle)
    core.capture_graphs()
    replays = {"graph": 0, "chained": 0}
    replay = core.model_runner._replay_spec

    def spy(seqs, bucket, slot, block, chain=None):
        replays["graph"] += 1
        replays["chained"] += chain is not None
        return replay(seqs, bucket, slot, block, chain)

    core.model_runner._replay_spec = spy
    got = _run(core, [prompt] * 3, 40, arrivals=[0, 0, 0])
    assert got == [expected] * 3
    assert replays["graph"] > 0 and (replays["chained"] > 0) == async_scheduling
    stats = core.stats()
    assert stats["spec_num_accepted_tokens"] > stats["spec_num_drafts"]


# --- sampled requests -----------------------------------------------------------
# The spec workloads' sampled settings (the model card's non-thinking ones). A token
# is drawn with noise that depends only on (seed, sequence, position), so the tokens
# are the same with and without a drafter (spec.py).

SAMPLED = dict(temperature=0.7, top_p=0.8)


def _generate(core, prompts, options, arrivals):
    tokens = {index: [] for index in range(len(prompts))}
    step = 0
    while step <= max(arrivals) or core.has_work():
        for index, prompt in enumerate(prompts):
            if step == arrivals[index]:
                core.add_request(EngineRequest(index, prompt, options[index]))
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
        step += 1
        assert step < 2000
    return [tokens[index] for index in range(len(prompts))]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_sampled_tokens_with_a_drafter_are_the_tokens_without(checkpoint, drafter, async_scheduling):
    """Captured as before serving (decode graphs; with the drafter cycle
    graphs too), the adaptive policy: two sampled requests and a greedy one,
    one arriving late and prefilling beside the others' verify rows, get the
    tokens of the engine without a drafter."""
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    options = [SamplingOptions(max_tokens=32, **SAMPLED), SamplingOptions(max_tokens=32, temperature=0.0),
               SamplingOptions(max_tokens=32, **SAMPLED)]
    plain_config = _config(checkpoint, async_scheduling=async_scheduling)
    plain = EngineCore(plain_config, load_model(plain_config))
    plain.capture_graphs()
    expected = _generate(plain, prompts, options, arrivals=[0, 0, 4])
    del plain
    config = _config(
        checkpoint, async_scheduling=async_scheduling, speculative_model=drafter, num_speculative_tokens=7,
        speculative_verify_lens=(1, 2, 4),
    )
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    assert core.model_runner._spec is not None and core.model_runner._spec.graphs
    assert _generate(core, prompts, options, arrivals=[0, 0, 4]) == expected
    assert core.stats()["spec_num_drafts"] > 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_accepted_drafts_of_a_sampled_request_inside_the_cycle_graphs(checkpoint, async_scheduling):
    """An oracle right about most positions of the sampled continuation:
    cycles inside the captured graphs accept several drafts, and the tokens
    stay the ones sampled without a drafter."""
    from test_nano_vllm_spec_graph import _Oracle

    prompt = _ids(33, 11)
    options = [SamplingOptions(max_tokens=40, **SAMPLED)]
    plain_config = _config(checkpoint, async_scheduling=async_scheduling)
    plain = EngineCore(plain_config, load_model(plain_config))
    plain.capture_graphs()
    (expected,) = _generate(plain, [prompt], options, arrivals=[0])
    del plain
    config = _config(checkpoint, async_scheduling=async_scheduling, speculative_policy="fixed")
    oracle = _Oracle(prompt + expected, num_draft_tokens=3, wrong_every=5)
    oracle.expected = oracle.expected.cuda()
    core = EngineCore(config, load_model(config), proposer=oracle)
    core.capture_graphs()
    assert _generate(core, [prompt], options, arrivals=[0]) == [expected]
    stats = core.stats()
    assert stats["spec_num_accepted_tokens"] > stats["spec_num_drafts"]

